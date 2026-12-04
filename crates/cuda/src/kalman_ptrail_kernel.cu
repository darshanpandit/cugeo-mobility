// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Self-contained NVRTC binary64 kernels for sequential speed-outlier filtering,
// constant-velocity Kalman-RTS trajectory smoothing, and PTRAIL kinematic features.
// Coordinate modes: 0 = PlanarMetres, 1 = Wgs84Sphere (R = 6371008.8 m), 2 = Wgs84Ellipsoid (WGS 84 Vincenty).

#ifndef CUGEO_MOBILITY_GEODESY_CUH
#define WGS84_MEAN_RADIUS_M 6371008.8
#define DEG_TO_RAD 0.01745329251994329576923690768489
#define RAD_TO_DEG 57.295779513082320876798154814105
__device__ double cugeo_mob_pos_inf();
__device__ bool cugeo_mob_isfinite(double v);
__device__ double cugeo_mob_dist_m(int mode, double x1, double y1, double x2, double y2);
__device__ double cugeo_mob_bearing_deg(int mode, double x1, double y1, double x2, double y2);
#endif

#define KP_MIN_KALMAN_DT_S 1.0e-6
#define KP_INIT_VEL_MIN_DT_S 1.0e-3
#define KP_INIT_VEL_PRIOR_SCALE 1000.0

namespace {

__device__ __forceinline__ double kp_span_s(long long t_lo, long long t_hi) {
    unsigned long long diff = (unsigned long long)t_hi - (unsigned long long)t_lo;
    return (double)diff * 1.0e-9;
}

__device__ __forceinline__ void kp_to_enu(
    int mode,
    double lon0_deg,
    double lat0_deg,
    double cos_lat0,
    double rx,
    double ry,
    double* out_east,
    double* out_north
) {
    if (mode == 0) {
        *out_east = rx;
        *out_north = ry;
        return;
    }
    double dlon = rx - lon0_deg;
    if (dlon > 180.0) {
        dlon -= 360.0;
    } else if (dlon < -180.0) {
        dlon += 360.0;
    }
    double dlat = ry - lat0_deg;
    *out_east = WGS84_MEAN_RADIUS_M * (dlon * DEG_TO_RAD) * cos_lat0;
    *out_north = WGS84_MEAN_RADIUS_M * (dlat * DEG_TO_RAD);
}

__device__ __forceinline__ void kp_from_enu(
    int mode,
    double lon0_deg,
    double lat0_deg,
    double cos_lat0,
    double east,
    double north,
    double* out_x,
    double* out_y
) {
    if (mode == 0) {
        *out_x = east;
        *out_y = north;
        return;
    }
    double lat_deg = lat0_deg + (north / WGS84_MEAN_RADIUS_M) * RAD_TO_DEG;
    if (lat_deg < -90.0) lat_deg = -90.0;
    if (lat_deg > 90.0) lat_deg = 90.0;

    double lon_deg = (fabs(cos_lat0) > 1.0e-12)
        ? (lon0_deg + (east / (WGS84_MEAN_RADIUS_M * cos_lat0)) * RAD_TO_DEG)
        : lon0_deg;
    if (lon_deg > 180.0 || lon_deg < -180.0) {
        double m = fmod(lon_deg + 180.0, 360.0);
        if (m < 0.0) m += 360.0;
        lon_deg = m - 180.0;
    }
    *out_x = lon_deg;
    *out_y = lat_deg;
}

} // namespace

/// Sequential speed-teleport outlier cleaner (1 thread per CSR trajectory).
///
/// Anchors each non-empty trajectory at `start` (`keep_mask[start] = 1`) and retains ping `p`
/// iff `(dt == 0.0 && dist == 0.0) || (dt > 0.0 && dist / dt <= max_speed_mps)` measured from `last_kept`.
extern "C" __global__ void clean_speed_outliers_csr_f64(
    int num_trajs,
    int mode,
    double max_speed_mps,
    const long long* __restrict__ offsets,
    const double* __restrict__ x,
    const double* __restrict__ y,
    const long long* __restrict__ t_ns,
    unsigned char* __restrict__ keep_mask
) {
    int ti = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ti >= num_trajs) return;

    long long start = offsets[ti];
    long long end = offsets[ti + 1];
    if (end <= start) return;

    keep_mask[start] = 1;
    long long last_kept = start;
    for (long long p = start + 1; p < end; ++p) {
        double dist = cugeo_mob_dist_m(mode, x[last_kept], y[last_kept], x[p], y[p]);
        double dt = kp_span_s(t_ns[last_kept], t_ns[p]);
        bool valid = (dt == 0.0 && dist == 0.0) || (dt > 0.0 && (dist / dt) <= max_speed_mps);
        if (valid) {
            keep_mask[p] = 1;
            last_kept = p;
        } else {
            keep_mask[p] = 0;
        }
    }
}

/// Decoupled 1D+1D constant-velocity Linear Kalman Filter + Rauch-Tung-Striebel backward smoother
/// over segmented CSR trajectories (1 thread per trajectory, caller-owned `O(N)` workspace).
extern "C" __global__ void kalman_rts_cv_csr_f64(
    int num_trajs,
    int mode,
    double measurement_sigma_m,
    double process_accel_sigma_mps2,
    const long long* __restrict__ offsets,
    const double* __restrict__ x,
    const double* __restrict__ y,
    const long long* __restrict__ t_ns,
    double* __restrict__ ws_x,
    double* __restrict__ ws_vx,
    double* __restrict__ ws_y,
    double* __restrict__ ws_vy,
    double* __restrict__ ws_p00,
    double* __restrict__ ws_p01,
    double* __restrict__ ws_p11,
    double* __restrict__ out_x,
    double* __restrict__ out_y
) {
    int ti = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ti >= num_trajs) return;

    long long start = offsets[ti];
    long long end = offsets[ti + 1];
    long long len = end - start;
    if (len <= 0) return;
    if (len == 1) {
        out_x[start] = x[start];
        out_y[start] = y[start];
        return;
    }

    double lon0 = x[start];
    double lat0 = y[start];
    double cos_lat0 = (mode != 0) ? cos(lat0 * DEG_TO_RAD) : 1.0;

    double zx0 = 0.0;
    double zy0 = 0.0;
    double zx1 = 0.0;
    double zy1 = 0.0;
    kp_to_enu(mode, lon0, lat0, cos_lat0, x[start], y[start], &zx0, &zy0);
    kp_to_enu(mode, lon0, lat0, cos_lat0, x[start + 1], y[start + 1], &zx1, &zy1);

    double r_var = measurement_sigma_m * measurement_sigma_m;
    double q_var = process_accel_sigma_mps2 * process_accel_sigma_mps2;
    double raw_dt1 = kp_span_s(t_ns[start], t_ns[start + 1]);

    double fx = zx0;
    double fy = zy0;
    double fvx = 0.0;
    double fvy = 0.0;
    double p00 = r_var;
    double p01 = 0.0;
    double p11 = 0.0;
    if (raw_dt1 >= KP_INIT_VEL_MIN_DT_S) {
        fvx = (zx1 - zx0) / raw_dt1;
        fvy = (zy1 - zy0) / raw_dt1;
        p11 = KP_INIT_VEL_PRIOR_SCALE * (r_var / (raw_dt1 * raw_dt1) + q_var * raw_dt1 * raw_dt1);
    } else {
        p11 = KP_INIT_VEL_PRIOR_SCALE * (r_var + q_var);
    }

    ws_x[start] = fx;
    ws_vx[start] = fvx;
    ws_y[start] = fy;
    ws_vy[start] = fvy;
    ws_p00[start] = p00;
    ws_p01[start] = p01;
    ws_p11[start] = p11;

    for (long long p = start + 1; p < end; ++p) {
        double dt_raw = kp_span_s(t_ns[p - 1], t_ns[p]);
        double dt = (dt_raw > KP_MIN_KALMAN_DT_S) ? dt_raw : KP_MIN_KALMAN_DT_S;
        double dt2 = dt * dt;
        double dt3 = dt2 * dt;
        double dt4 = dt2 * dt2;

        double q00 = 0.25 * q_var * dt4;
        double q01 = 0.5 * q_var * dt3;
        double q11 = q_var * dt2;

        double px_pred = fx + dt * fvx;
        double pvx_pred = fvx;
        double py_pred = fy + dt * fvy;
        double pvy_pred = fvy;

        double pp00 = p00 + 2.0 * dt * p01 + dt2 * p11 + q00;
        double pp01 = p01 + dt * p11 + q01;
        double pp11 = p11 + q11;

        double zx = 0.0;
        double zy = 0.0;
        kp_to_enu(mode, lon0, lat0, cos_lat0, x[p], y[p], &zx, &zy);

        double s = pp00 + r_var;
        double inv_s = 1.0 / s;
        double k0 = pp00 * inv_s;
        double k1 = pp01 * inv_s;
        double alpha = r_var * inv_s;

        double innov_x = zx - px_pred;
        double innov_y = zy - py_pred;
        fx = px_pred + k0 * innov_x;
        fvx = pvx_pred + k1 * innov_x;
        fy = py_pred + k0 * innov_y;
        fvy = pvy_pred + k1 * innov_y;

        p00 = alpha * pp00;
        p01 = alpha * pp01;
        double next_p11 = pp11 - k1 * pp01;
        p11 = (next_p11 > 0.0) ? next_p11 : 0.0;

        ws_x[p] = fx;
        ws_vx[p] = fvx;
        ws_y[p] = fy;
        ws_vy[p] = fvy;
        ws_p00[p] = p00;
        ws_p01[p] = p01;
        ws_p11[p] = p11;
    }

    double sx = fx;
    double svx = fvx;
    double sy = fy;
    double svy = fvy;
    kp_from_enu(mode, lon0, lat0, cos_lat0, sx, sy, &out_x[end - 1], &out_y[end - 1]);

    for (long long p = end - 2; p >= start; --p) {
        double cur_fx = ws_x[p];
        double cur_fvx = ws_vx[p];
        double cur_fy = ws_y[p];
        double cur_fvy = ws_vy[p];
        double cur_p00 = ws_p00[p];
        double cur_p01 = ws_p01[p];
        double cur_p11 = ws_p11[p];

        double dt_raw = kp_span_s(t_ns[p], t_ns[p + 1]);
        double dt = (dt_raw > KP_MIN_KALMAN_DT_S) ? dt_raw : KP_MIN_KALMAN_DT_S;
        double dt2 = dt * dt;
        double dt3 = dt2 * dt;
        double dt4 = dt2 * dt2;

        double q00 = 0.25 * q_var * dt4;
        double q01 = 0.5 * q_var * dt3;
        double q11 = q_var * dt2;

        double px_pred = cur_fx + dt * cur_fvx;
        double pvx_pred = cur_fvx;
        double py_pred = cur_fy + dt * cur_fvy;
        double pvy_pred = cur_fvy;

        double pp00 = cur_p00 + 2.0 * dt * cur_p01 + dt2 * cur_p11 + q00;
        double pp01 = cur_p01 + dt * cur_p11 + q01;
        double pp11 = cur_p11 + q11;

        double det = pp00 * pp11 - pp01 * pp01;
        if (det > 0.0) {
            double inv_det = 1.0 / det;
            double c00 = cur_p00 + dt * cur_p01;
            double c01 = cur_p01;
            double c10 = cur_p01 + dt * cur_p11;
            double c11 = cur_p11;

            double g00 = (c00 * pp11 - c01 * pp01) * inv_det;
            double g01 = (-c00 * pp01 + c01 * pp00) * inv_det;
            double g10 = (c10 * pp11 - c11 * pp01) * inv_det;
            double g11 = (-c10 * pp01 + c11 * pp00) * inv_det;

            double dx = sx - px_pred;
            double dvx = svx - pvx_pred;
            double dy = sy - py_pred;
            double dvy = svy - pvy_pred;

            sx = cur_fx + g00 * dx + g01 * dvx;
            svx = cur_fvx + g10 * dx + g11 * dvx;
            sy = cur_fy + g00 * dy + g01 * dvy;
            svy = cur_fvy + g10 * dy + g11 * dvy;
        } else {
            sx = cur_fx;
            svx = cur_fvx;
            sy = cur_fy;
            svy = cur_fvy;
        }

        kp_from_enu(mode, lon0, lat0, cos_lat0, sx, sy, &out_x[p], &out_y[p]);
    }
}

/// Higher-order PTRAIL trajectory features (jerk, signed turn angle, bearing rate, straightness index)
/// computed in a single `O(N)` streaming pass per CSR trajectory.
extern "C" __global__ void ptrail_features_csr_f64(
    int num_trajs,
    int mode,
    const long long* __restrict__ offsets,
    const double* __restrict__ x,
    const double* __restrict__ y,
    const long long* __restrict__ t_ns,
    double* __restrict__ jerk_mps3,
    double* __restrict__ turn_angle_deg,
    double* __restrict__ bearing_rate_dps,
    double* __restrict__ straightness_index
) {
    int ti = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ti >= num_trajs) return;

    long long start = offsets[ti];
    long long end = offsets[ti + 1];
    long long len = end - start;
    if (len <= 0) {
        straightness_index[ti] = 0.0;
        return;
    }

    jerk_mps3[start] = 0.0;
    turn_angle_deg[start] = 0.0;
    bearing_rate_dps[start] = 0.0;
    if (len == 1) {
        straightness_index[ti] = 1.0;
        return;
    }

    const double pinf = cugeo_mob_pos_inf();
    double d1 = cugeo_mob_dist_m(mode, x[start], y[start], x[start + 1], y[start + 1]);
    double dt1 = kp_span_s(t_ns[start], t_ns[start + 1]);
    double sp_prev = (dt1 > 0.0) ? (d1 / dt1) : ((d1 > 0.0) ? pinf : 0.0);
    double br_prev = cugeo_mob_bearing_deg(mode, x[start], y[start], x[start + 1], y[start + 1]);
    double ac_prev = 0.0;
    double sum_d = d1;

    jerk_mps3[start + 1] = 0.0;
    turn_angle_deg[start + 1] = 0.0;
    bearing_rate_dps[start + 1] = 0.0;

    for (long long p = start + 2; p < end; ++p) {
        double d = cugeo_mob_dist_m(mode, x[p - 1], y[p - 1], x[p], y[p]);
        double dt = kp_span_s(t_ns[p - 1], t_ns[p]);
        double sp_cur = (dt > 0.0) ? (d / dt) : ((d > 0.0) ? pinf : 0.0);
        double br_cur = cugeo_mob_bearing_deg(mode, x[p - 1], y[p - 1], x[p], y[p]);
        double ac_cur = (dt > 0.0 && cugeo_mob_isfinite(sp_cur) && cugeo_mob_isfinite(sp_prev))
            ? ((sp_cur - sp_prev) / dt)
            : 0.0;

        jerk_mps3[p] = (dt > 0.0) ? ((ac_cur - ac_prev) / dt) : 0.0;

        double raw_diff = br_cur - br_prev + 540.0;
        double rem = fmod(raw_diff, 360.0);
        if (rem < 0.0) rem += 360.0;
        double turn = rem - 180.0;
        turn_angle_deg[p] = turn;
        bearing_rate_dps[p] = (dt > 0.0) ? (turn / dt) : 0.0;

        sum_d += d;
        sp_prev = sp_cur;
        br_prev = br_cur;
        ac_prev = ac_cur;
    }

    if (sum_d <= 0.0) {
        straightness_index[ti] = 1.0;
    } else {
        double net_d = cugeo_mob_dist_m(mode, x[start], y[start], x[end - 1], y[end - 1]);
        double si = net_d / sum_d;
        if (si < 0.0) si = 0.0;
        if (si > 1.0) si = 1.0;
        straightness_index[ti] = si;
    }
}
