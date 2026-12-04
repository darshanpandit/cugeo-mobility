// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Self-contained NVRTC binary64 geodetic primitives and segmented CSR trajectory kernels.
// Coordinate modes: 0 = PlanarMetres, 1 = Wgs84Sphere (R = 6371008.8 m), 2 = Wgs84Ellipsoid (WGS 84 Vincenty).

#ifndef CUGEO_MOBILITY_GEODESY_CUH
#define CUGEO_MOBILITY_GEODESY_CUH

#define WGS84_MEAN_RADIUS_M 6371008.8
#define WGS84_SEMI_MAJOR_M 6378137.0
#define WGS84_FLATTENING (1.0 / 298.257223563)
#define DEG_TO_RAD 0.01745329251994329576923690768489
#define RAD_TO_DEG 57.295779513082320876798154814105

__device__ __forceinline__ double cugeo_mob_pos_inf() {
    union {
        unsigned long long u;
        double d;
    } bits = {0x7ff0000000000000ULL};
    return bits.d;
}

__device__ __forceinline__ double cugeo_mob_neg_inf() {
    union {
        unsigned long long u;
        double d;
    } bits = {0xfff0000000000000ULL};
    return bits.d;
}

__device__ __forceinline__ double cugeo_mob_quiet_nan() {
    union {
        unsigned long long u;
        double d;
    } bits = {0x7ff8000000000000ULL};
    return bits.d;
}

__device__ __forceinline__ bool cugeo_mob_isfinite(double v) {
    union {
        double d;
        unsigned long long u;
    } bits = {v};
    return ((bits.u >> 52) & 0x7ffULL) != 0x7ffULL;
}

__device__ __forceinline__ double cugeo_mob_haversine_m(
    double lon1_deg,
    double lat1_deg,
    double lon2_deg,
    double lat2_deg
) {
    double dlat = (lat2_deg - lat1_deg) * DEG_TO_RAD;
    double dlon = (lon2_deg - lon1_deg) * DEG_TO_RAD;
    double rlat1 = lat1_deg * DEG_TO_RAD;
    double rlat2 = lat2_deg * DEG_TO_RAD;
    double s1 = sin(0.5 * dlat);
    double s2 = sin(0.5 * dlon);
    double a = s1 * s1 + cos(rlat1) * cos(rlat2) * s2 * s2;
    if (a < 0.0) a = 0.0;
    if (a > 1.0) a = 1.0;
    return 2.0 * WGS84_MEAN_RADIUS_M * asin(sqrt(a));
}

__device__ __forceinline__ double cugeo_mob_vincenty_wgs84_m(
    double lon1_deg,
    double lat1_deg,
    double lon2_deg,
    double lat2_deg
) {
    if (lon1_deg == lon2_deg && lat1_deg == lat2_deg) {
        return 0.0;
    }
    const double a = WGS84_SEMI_MAJOR_M;
    const double f = WGS84_FLATTENING;
    const double b = (1.0 - f) * a;

    double u1 = atan((1.0 - f) * tan(lat1_deg * DEG_TO_RAD));
    double u2 = atan((1.0 - f) * tan(lat2_deg * DEG_TO_RAD));
    double sin_u1 = sin(u1);
    double cos_u1 = cos(u1);
    double sin_u2 = sin(u2);
    double cos_u2 = cos(u2);
    double l = (lon2_deg - lon1_deg) * DEG_TO_RAD;

    double lambda = l;
    for (int iter = 0; iter < 64; ++iter) {
        double sin_lam = sin(lambda);
        double cos_lam = cos(lambda);
        double t1 = cos_u2 * sin_lam;
        double t2 = cos_u1 * sin_u2 - sin_u1 * cos_u2 * cos_lam;
        double sin_sigma = sqrt(t1 * t1 + t2 * t2);
        if (sin_sigma == 0.0) {
            return 0.0;
        }
        double cos_sigma = sin_u1 * sin_u2 + cos_u1 * cos_u2 * cos_lam;
        double sigma = atan2(sin_sigma, cos_sigma);
        double sin_alpha = cos_u1 * cos_u2 * sin_lam / sin_sigma;
        double cos2_alpha = 1.0 - sin_alpha * sin_alpha;
        double cos_2sigma_m = (fabs(cos2_alpha) < 1.0e-15)
            ? 0.0
            : (cos_sigma - 2.0 * sin_u1 * sin_u2 / cos2_alpha);
        double c = (f / 16.0) * cos2_alpha * (4.0 + f * (4.0 - 3.0 * cos2_alpha));
        double prev = lambda;
        lambda = l + (1.0 - c) * f * sin_alpha * (
            sigma + c * sin_sigma * (
                cos_2sigma_m + c * cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m)
            )
        );
        if (fabs(lambda - prev) <= 1.0e-12) {
            double u_sq = cos2_alpha * (a * a - b * b) / (b * b);
            double big_a = 1.0 + u_sq / 16384.0 * (
                4096.0 + u_sq * (-768.0 + u_sq * (320.0 - 175.0 * u_sq))
            );
            double big_b = u_sq / 1024.0 * (
                256.0 + u_sq * (-128.0 + u_sq * (74.0 - 47.0 * u_sq))
            );
            double d_sigma = big_b * sin_sigma * (
                cos_2sigma_m + 0.25 * big_b * (
                    cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m)
                    - (big_b / 6.0) * cos_2sigma_m
                        * (-3.0 + 4.0 * sin_sigma * sin_sigma)
                        * (-3.0 + 4.0 * cos_2sigma_m * cos_2sigma_m)
                )
            );
            return b * big_a * (sigma - d_sigma);
        }
    }
    return cugeo_mob_haversine_m(lon1_deg, lat1_deg, lon2_deg, lat2_deg);
}

__device__ __forceinline__ double cugeo_mob_dist_m(
    int mode,
    double x1,
    double y1,
    double x2,
    double y2
) {
    if (mode == 0) {
        return hypot(x2 - x1, y2 - y1);
    }
    if (mode == 2) {
        return cugeo_mob_vincenty_wgs84_m(x1, y1, x2, y2);
    }
    return cugeo_mob_haversine_m(x1, y1, x2, y2);
}

__device__ __forceinline__ double cugeo_mob_bearing_deg(
    int mode,
    double x1,
    double y1,
    double x2,
    double y2
) {
    if (x1 == x2 && y1 == y2) return 0.0;
    double deg;
    if (mode == 0) {
        deg = atan2(x2 - x1, y2 - y1) * RAD_TO_DEG;
    } else {
        double dlon = (x2 - x1) * DEG_TO_RAD;
        double lat1 = y1 * DEG_TO_RAD;
        double lat2 = y2 * DEG_TO_RAD;
        double yy = sin(dlon) * cos(lat2);
        double xx = cos(lat1) * sin(lat2) - sin(lat1) * cos(lat2) * cos(dlon);
        deg = atan2(yy, xx) * RAD_TO_DEG;
    }
    deg = fmod(deg, 360.0);
    return (deg < 0.0) ? (deg + 360.0) : deg;
}

#endif // CUGEO_MOBILITY_GEODESY_CUH

extern "C" __global__ void kinematics_csr_f64(
    int num_trajs,
    int mode,
    const long long* __restrict__ offsets,
    const double* __restrict__ x,
    const double* __restrict__ y,
    const long long* __restrict__ t_ns,
    double* __restrict__ step_dist_m,
    double* __restrict__ dt_s,
    double* __restrict__ speed_mps,
    double* __restrict__ accel_mps2,
    double* __restrict__ bearing_deg_out,
    double* __restrict__ total_length_m,
    double* __restrict__ duration_s
) {
    int ti = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ti >= num_trajs) return;

    long long start = offsets[ti];
    long long end = offsets[ti + 1];
    long long len = end - start;
    if (len <= 0) {
        total_length_m[ti] = 0.0;
        duration_s[ti] = 0.0;
        return;
    }

    step_dist_m[start] = 0.0;
    dt_s[start] = 0.0;
    speed_mps[start] = 0.0;
    accel_mps2[start] = 0.0;
    bearing_deg_out[start] = 0.0;

    const double pinf = cugeo_mob_pos_inf();
    double sum_d = 0.0;
    for (long long p = start + 1; p < end; ++p) {
        double d = cugeo_mob_dist_m(mode, x[p - 1], y[p - 1], x[p], y[p]);
        double dt = (double)(t_ns[p] - t_ns[p - 1]) * 1.0e-9;
        double sp = (dt > 0.0) ? (d / dt) : ((d > 0.0) ? pinf : 0.0);
        step_dist_m[p] = d;
        dt_s[p] = dt;
        speed_mps[p] = sp;
        bearing_deg_out[p] = cugeo_mob_bearing_deg(mode, x[p - 1], y[p - 1], x[p], y[p]);
        sum_d += d;
    }
    if (len >= 2) {
        speed_mps[start] = speed_mps[start + 1];
        bearing_deg_out[start] = bearing_deg_out[start + 1];
        for (long long p = start + 1; p < end; ++p) {
            double dt = dt_s[p];
            double sp_cur = speed_mps[p];
            double sp_prev = speed_mps[p - 1];
            if (dt > 0.0 && cugeo_mob_isfinite(sp_cur) && cugeo_mob_isfinite(sp_prev)) {
                accel_mps2[p] = (sp_cur - sp_prev) / dt;
            } else {
                accel_mps2[p] = 0.0;
            }
        }
        duration_s[ti] = (double)(t_ns[end - 1] - t_ns[start]) * 1.0e-9;
    } else {
        duration_s[ti] = 0.0;
    }
    total_length_m[ti] = sum_d;
}

extern "C" __global__ void gyration_csr_f64(
    int num_trajs,
    int mode,
    const long long* __restrict__ offsets,
    const double* __restrict__ x,
    const double* __restrict__ y,
    double* __restrict__ out_rg_m
) {
    int ti = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ti >= num_trajs) return;

    long long start = offsets[ti];
    long long end = offsets[ti + 1];
    long long n = end - start;
    if (n <= 1) {
        out_rg_m[ti] = 0.0;
        return;
    }

    double sx = 0.0;
    double sy = 0.0;
    for (long long p = start; p < end; ++p) {
        sx += x[p];
        sy += y[p];
    }
    double cx = sx / (double)n;
    double cy = sy / (double)n;

    double sum_sq = 0.0;
    for (long long p = start; p < end; ++p) {
        double d = cugeo_mob_dist_m(mode, x[p], y[p], cx, cy);
        sum_sq += d * d;
    }
    out_rg_m[ti] = sqrt(sum_sq / (double)n);
}

extern "C" __global__ void simplify_csr_f64(
    int num_trajs,
    int mode,
    int method, // 0 = DouglasPeucker, 1 = TopDownTimeRatio
    double tolerance_m,
    const long long* __restrict__ offsets,
    const double* __restrict__ x,
    const double* __restrict__ y,
    const long long* __restrict__ t_ns,
    unsigned char* __restrict__ keep_mask
) {
    int ti = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ti >= num_trajs) return;

    long long start_base = offsets[ti];
    long long end_base = offsets[ti + 1];
    long long n = end_base - start_base;
    if (n <= 0) return;
    if (n <= 2) {
        for (long long p = start_base; p < end_base; ++p) keep_mask[p] = 1;
        return;
    }
    for (long long p = start_base; p < end_base; ++p) keep_mask[p] = 0;
    keep_mask[start_base] = 1;
    keep_mask[end_base - 1] = 1;

    // Pushing only intervals of length > 1 with the larger sub-interval below the smaller
    // bounds active stack depth to <= ceil(log2(n)) <= 63 for all 64-bit n.
    long long stack_lo[64];
    long long stack_hi[64];
    int sp = 0;
    stack_lo[sp] = 0;
    stack_hi[sp] = n - 1;
    sp++;

    while (sp > 0) {
        sp--;
        long long lo = stack_lo[sp];
        long long hi = stack_hi[sp];
        if (hi <= lo + 1) continue;

        double x1 = x[start_base + lo];
        double y1 = y[start_base + lo];
        long long t1 = t_ns[start_base + lo];
        double x2 = x[start_base + hi];
        double y2 = y[start_base + hi];
        long long t2 = t_ns[start_base + hi];

        double max_err = -1.0;
        long long split_idx = lo;

        for (long long k = lo + 1; k < hi; ++k) {
            double px = x[start_base + k];
            double py = y[start_base + k];
            long long pt = t_ns[start_base + k];
            double err = 0.0;

            if (method == 1) {
                double dt_tot = (double)(t2 - t1);
                if (dt_tot <= 0.0) {
                    err = cugeo_mob_dist_m(mode, px, py, x1, y1);
                } else {
                    double r = (double)(pt - t1) / dt_tot;
                    if (r < 0.0) r = 0.0;
                    if (r > 1.0) r = 1.0;
                    err = cugeo_mob_dist_m(mode, px, py, x1 + r * (x2 - x1), y1 + r * (y2 - y1));
                }
            } else {
                double lpx = px, lpy = py, lax = x1, lay = y1, lbx = x2, lby = y2;
                if (mode != 0) {
                    double cos_lat = cos(y1 * DEG_TO_RAD);
                    lax = 0.0;
                    lay = 0.0;
                    lpx = WGS84_MEAN_RADIUS_M * ((px - x1) * DEG_TO_RAD) * cos_lat;
                    lpy = WGS84_MEAN_RADIUS_M * ((py - y1) * DEG_TO_RAD);
                    lbx = WGS84_MEAN_RADIUS_M * ((x2 - x1) * DEG_TO_RAD) * cos_lat;
                    lby = WGS84_MEAN_RADIUS_M * ((y2 - y1) * DEG_TO_RAD);
                }
                double dx = lbx - lax;
                double dy = lby - lay;
                double norm_sq = dx * dx + dy * dy;
                if (norm_sq <= 1.0e-24) {
                    err = hypot(lpx - lax, lpy - lay);
                } else {
                    double u = ((lpx - lax) * dx + (lpy - lay) * dy) / norm_sq;
                    if (u < 0.0) u = 0.0;
                    if (u > 1.0) u = 1.0;
                    err = hypot(lpx - (lax + u * dx), lpy - (lay + u * dy));
                }
            }
            if (err > max_err) {
                max_err = err;
                split_idx = k;
            }
        }

        if (max_err > tolerance_m) {
            keep_mask[start_base + split_idx] = 1;
            long long left_len = split_idx - lo;
            long long right_len = hi - split_idx;
            bool push_left = (left_len > 1);
            bool push_right = (right_len > 1);
            if (push_left && push_right) {
                if (left_len >= right_len) {
                    if (sp < 64) {
                        stack_lo[sp] = lo;
                        stack_hi[sp] = split_idx;
                        sp++;
                    }
                    if (sp < 64) {
                        stack_lo[sp] = split_idx;
                        stack_hi[sp] = hi;
                        sp++;
                    }
                } else {
                    if (sp < 64) {
                        stack_lo[sp] = split_idx;
                        stack_hi[sp] = hi;
                        sp++;
                    }
                    if (sp < 64) {
                        stack_lo[sp] = lo;
                        stack_hi[sp] = split_idx;
                        sp++;
                    }
                }
            } else if (push_left) {
                if (sp < 64) {
                    stack_lo[sp] = lo;
                    stack_hi[sp] = split_idx;
                    sp++;
                }
            } else if (push_right) {
                if (sp < 64) {
                    stack_lo[sp] = split_idx;
                    stack_hi[sp] = hi;
                    sp++;
                }
            }
        }
    }
}

extern "C" __global__ void count_kept_per_traj_csr(
    int num_trajs,
    const long long* __restrict__ offsets,
    const unsigned char* __restrict__ keep_mask,
    long long* __restrict__ out_counts
) {
    int ti = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ti >= num_trajs) return;
    long long start = offsets[ti];
    long long end = offsets[ti + 1];
    long long c = 0;
    for (long long p = start; p < end; ++p) {
        if (keep_mask[p] != 0) {
            ++c;
        }
    }
    out_counts[ti] = c;
}

extern "C" __global__ void exclusive_scan_i64(
    int num_items,
    const long long* __restrict__ counts,
    long long* __restrict__ out_offsets
) {
    __shared__ long long sh_vals[256];
    if (blockIdx.x != 0u) return;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    if (bdim > 256) bdim = 256;
    if (tid >= bdim) return;

    if (num_items <= 0) {
        if (tid == 0) {
            out_offsets[0] = 0LL;
        }
        return;
    }

    long long carry = 0LL;
    for (int base = 0; base < num_items; base += bdim) {
        int idx = base + tid;
        long long v = (idx < num_items) ? counts[idx] : 0LL;
        sh_vals[tid] = v;
        __syncthreads();

        for (int offset = 1; offset < bdim; offset <<= 1) {
            long long add = (tid >= offset) ? sh_vals[tid - offset] : 0LL;
            __syncthreads();
            sh_vals[tid] += add;
            __syncthreads();
        }

        if (idx < num_items) {
            out_offsets[idx] = carry + (sh_vals[tid] - v);
        }
        long long chunk_sum = sh_vals[bdim - 1];
        __syncthreads();
        carry += chunk_sum;
    }
    if (tid == 0) {
        out_offsets[num_items] = carry;
    }
}

extern "C" __global__ void scatter_kept_csr_f64(
    int num_trajs,
    const long long* __restrict__ old_offsets,
    const unsigned char* __restrict__ keep_mask,
    const double* __restrict__ old_x,
    const double* __restrict__ old_y,
    const long long* __restrict__ old_t_ns,
    const long long* __restrict__ new_offsets,
    double* __restrict__ new_x,
    double* __restrict__ new_y,
    long long* __restrict__ new_t_ns
) {
    int ti = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ti >= num_trajs) return;
    long long start = old_offsets[ti];
    long long end = old_offsets[ti + 1];
    long long dst = new_offsets[ti];
    for (long long p = start; p < end; ++p) {
        if (keep_mask[p] != 0) {
            new_x[dst] = old_x[p];
            new_y[dst] = old_y[p];
            new_t_ns[dst] = old_t_ns[p];
            ++dst;
        }
    }
}
