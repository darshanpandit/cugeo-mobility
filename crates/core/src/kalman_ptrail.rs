// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sequential speed-outlier filtering, constant-velocity Kalman-RTS trajectory smoothing,
//! and higher-order PTRAIL kinematic features.
//!
//! Contracts:
//! - Units: distances in metres, timestamps in `i64` nanoseconds, speeds in `m/s`, accelerations in `m/s^2`,
//!   jerk in `m/s^3`, bearings in `[0, 360)` degrees, signed turn angles in `[-180, 180]` degrees,
//!   bearing rates in `deg/s`, and straightness index in `[0, 1]`.
//! - Empty and singleton behavior: `0`-point tracks remain `0`-point CSR segments (`straightness_index = 0.0`);
//!   `1`-point tracks pass through unchanged in `clean_speed_outliers` and `smooth_kalman_rts`
//!   (`straightness_index = 1.0`).
//! - Duplicate timestamps (`dt_s == 0.0`): `clean_speed_outliers` keeps coincident duplicates (`dist == 0.0`)
//!   and rejects non-zero spatial jumps; `smooth_kalman_rts` floors prediction step to `1e-6 s` to keep
//!   process/predicted covariances strictly positive-definite; `compute_ptrail_features` emits `0.0`
//!   for `jerk_mps3` and `bearing_rate_dps`.
//! - Error codes: non-finite or `<= 0.0` thresholds/sigmas return `ErrorCode::NonPositiveThreshold`
//!   (`RefusalClass::InvalidInput`).

use crate::buffer::{TrajectoryBuffer, TrajectorySlice};
use crate::error::{ErrorCode, MobilityError, Result};
use crate::geodesy::{bearing_deg, distance_m, CoordMode, WGS84_MEAN_RADIUS_M};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const MIN_KALMAN_DT_S: f64 = 1.0e-6;
const INIT_VEL_MIN_DT_S: f64 = 1.0e-3;
const INIT_VEL_PRIOR_SCALE: f64 = 1000.0;

/// Higher-order point-wise (`len == N`) and per-trajectory (`len == M`) PTRAIL features.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PtrailFeatures {
    /// Rate of change of scalar acceleration `(accel_mps2[i] - accel_mps2[i - 1]) / dt_s[i]` (`len == N`).
    pub jerk_mps3: Vec<f64>,
    /// Signed shortest turn angle in `[-180, 180]` degrees (`0.0` on the first two pings of each track; `len == N`).
    pub turn_angle_deg: Vec<f64>,
    /// Signed angular velocity `turn_angle_deg[i] / dt_s[i]` in degrees per second (`len == N`).
    pub bearing_rate_dps: Vec<f64>,
    /// Ratio of net end-to-end displacement to total path length in `[0, 1]` (`len == M`).
    pub straightness_index: Vec<f64>,
}

#[inline]
fn span_seconds(t_lo: i64, t_hi: i64) -> f64 {
    ((t_hi as u64).wrapping_sub(t_lo as u64)) as f64 * 1.0e-9
}

#[inline]
fn to_tangent_enu(
    mode: CoordMode,
    lon0_deg: f64,
    lat0_deg: f64,
    cos_lat0: f64,
    x: f64,
    y: f64,
) -> (f64, f64) {
    match mode {
        CoordMode::PlanarMetres => (x, y),
        CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => {
            let mut dlon = x - lon0_deg;
            if dlon > 180.0 {
                dlon -= 360.0;
            } else if dlon < -180.0 {
                dlon += 360.0;
            }
            let dlat = y - lat0_deg;
            let east = WGS84_MEAN_RADIUS_M * dlon.to_radians() * cos_lat0;
            let north = WGS84_MEAN_RADIUS_M * dlat.to_radians();
            (east, north)
        }
    }
}

#[inline]
fn from_tangent_enu(
    mode: CoordMode,
    lon0_deg: f64,
    lat0_deg: f64,
    cos_lat0: f64,
    east: f64,
    north: f64,
) -> (f64, f64) {
    match mode {
        CoordMode::PlanarMetres => (east, north),
        CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => {
            let lat_deg =
                (lat0_deg + (north / WGS84_MEAN_RADIUS_M).to_degrees()).clamp(-90.0, 90.0);
            let mut lon_deg = if cos_lat0.abs() > 1.0e-12 {
                lon0_deg + (east / (WGS84_MEAN_RADIUS_M * cos_lat0)).to_degrees()
            } else {
                lon0_deg
            };
            if !(-180.0..=180.0).contains(&lon_deg) {
                lon_deg = (lon_deg + 180.0).rem_euclid(360.0) - 180.0;
            }
            (lon_deg, lat_deg)
        }
    }
}

fn clean_slice_mask(slice: TrajectorySlice<'_>, mode: CoordMode, max_speed_mps: f64) -> Vec<bool> {
    let len = slice.len();
    if len == 0 {
        return Vec::new();
    }
    let mut keep = vec![false; len];
    keep[0] = true;
    let mut last_kept = 0usize;
    for i in 1..len {
        let dist = distance_m(
            mode,
            slice.x[last_kept],
            slice.y[last_kept],
            slice.x[i],
            slice.y[i],
        );
        let dt = span_seconds(slice.t_ns[last_kept], slice.t_ns[i]);
        let valid = (dt == 0.0 && dist == 0.0) || (dt > 0.0 && (dist / dt) <= max_speed_mps);
        if valid {
            keep[i] = true;
            last_kept = i;
        }
    }
    keep
}

/// Filter GPS speed-teleport outliers sequentially from the last accepted ping per trajectory.
///
/// Anchors each non-empty trajectory at index `0` and retains ping `i` iff `(dt == 0 && dist == 0)`
/// or `(dt > 0 && dist / dt <= max_speed_mps)` relative to `last_kept`, returning `(cleaned_buffer, keep_mask)`.
/// Returns `ErrorCode::NonPositiveThreshold` when `max_speed_mps` is non-finite or `<= 0.0`.
pub fn clean_speed_outliers(
    buf: &TrajectoryBuffer,
    max_speed_mps: f64,
) -> Result<(TrajectoryBuffer, Vec<bool>)> {
    if !max_speed_mps.is_finite() || max_speed_mps <= 0.0 {
        return Err(MobilityError::new(
            ErrorCode::NonPositiveThreshold,
            "max_speed_mps must be finite and strictly positive",
        ));
    }

    let m = buf.num_trajectories();
    let mode = buf.coord_mode();
    let masks: Vec<Vec<bool>> = (0..m)
        .into_par_iter()
        .map(|ti| clean_slice_mask(buf.trajectory(ti), mode, max_speed_mps))
        .collect();

    let mut flat_mask = Vec::with_capacity(buf.num_points());
    let mut offsets = Vec::with_capacity(m + 1);
    offsets.push(0_i64);
    let mut sx = Vec::with_capacity(buf.num_points());
    let mut sy = Vec::with_capacity(buf.num_points());
    let mut st = Vec::with_capacity(buf.num_points());

    for (ti, mask) in masks.into_iter().enumerate() {
        let slice = buf.trajectory(ti);
        for (i, &kept) in mask.iter().enumerate() {
            if kept {
                sx.push(slice.x[i]);
                sy.push(slice.y[i]);
                st.push(slice.t_ns[i]);
            }
        }
        flat_mask.extend_from_slice(&mask);
        offsets.push(sx.len() as i64);
    }

    let cleaned = TrajectoryBuffer::new(
        offsets,
        sx,
        sy,
        st,
        Some(buf.traj_ids().to_vec()),
        mode,
    )?;
    Ok((cleaned, flat_mask))
}

fn smooth_slice_kalman_rts(
    slice: TrajectorySlice<'_>,
    mode: CoordMode,
    r_var: f64,
    q_var: f64,
) -> (Vec<f64>, Vec<f64>) {
    let len = slice.len();
    if len == 0 {
        return (Vec::new(), Vec::new());
    }
    if len == 1 {
        return (vec![slice.x[0]], vec![slice.y[0]]);
    }

    let lon0 = slice.x[0];
    let lat0 = slice.y[0];
    let cos_lat0 = match mode {
        CoordMode::PlanarMetres => 1.0,
        CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => lat0.to_radians().cos(),
    };

    let mut ws_x = vec![0.0; len];
    let mut ws_vx = vec![0.0; len];
    let mut ws_y = vec![0.0; len];
    let mut ws_vy = vec![0.0; len];
    let mut ws_p00 = vec![0.0; len];
    let mut ws_p01 = vec![0.0; len];
    let mut ws_p11 = vec![0.0; len];

    let (zx0, zy0) = to_tangent_enu(mode, lon0, lat0, cos_lat0, slice.x[0], slice.y[0]);
    let (zx1, zy1) = to_tangent_enu(mode, lon0, lat0, cos_lat0, slice.x[1], slice.y[1]);
    let raw_dt1 = span_seconds(slice.t_ns[0], slice.t_ns[1]);

    let mut fx = zx0;
    let mut fy = zy0;
    let (mut fvx, mut fvy, mut p11) = if raw_dt1 >= INIT_VEL_MIN_DT_S {
        (
            (zx1 - zx0) / raw_dt1,
            (zy1 - zy0) / raw_dt1,
            INIT_VEL_PRIOR_SCALE * (r_var / (raw_dt1 * raw_dt1) + q_var * raw_dt1 * raw_dt1),
        )
    } else {
        (0.0, 0.0, INIT_VEL_PRIOR_SCALE * (r_var + q_var))
    };
    let mut p00 = r_var;
    let mut p01 = 0.0;

    ws_x[0] = fx;
    ws_vx[0] = fvx;
    ws_y[0] = fy;
    ws_vy[0] = fvy;
    ws_p00[0] = p00;
    ws_p01[0] = p01;
    ws_p11[0] = p11;

    for k in 1..len {
        let dt_raw = span_seconds(slice.t_ns[k - 1], slice.t_ns[k]);
        let dt = if dt_raw > MIN_KALMAN_DT_S {
            dt_raw
        } else {
            MIN_KALMAN_DT_S
        };
        let dt2 = dt * dt;
        let dt3 = dt2 * dt;
        let dt4 = dt2 * dt2;

        let q00 = 0.25 * q_var * dt4;
        let q01 = 0.5 * q_var * dt3;
        let q11 = q_var * dt2;

        let px_pred = fx + dt * fvx;
        let pvx_pred = fvx;
        let py_pred = fy + dt * fvy;
        let pvy_pred = fvy;

        let pp00 = p00 + 2.0 * dt * p01 + dt2 * p11 + q00;
        let pp01 = p01 + dt * p11 + q01;
        let pp11 = p11 + q11;

        let (zx, zy) = to_tangent_enu(mode, lon0, lat0, cos_lat0, slice.x[k], slice.y[k]);

        let s = pp00 + r_var;
        let inv_s = 1.0 / s;
        let k0 = pp00 * inv_s;
        let k1 = pp01 * inv_s;
        let alpha = r_var * inv_s;

        let innov_x = zx - px_pred;
        let innov_y = zy - py_pred;
        fx = px_pred + k0 * innov_x;
        fvx = pvx_pred + k1 * innov_x;
        fy = py_pred + k0 * innov_y;
        fvy = pvy_pred + k1 * innov_y;

        p00 = alpha * pp00;
        p01 = alpha * pp01;
        let next_p11 = pp11 - k1 * pp01;
        p11 = if next_p11 > 0.0 { next_p11 } else { 0.0 };

        ws_x[k] = fx;
        ws_vx[k] = fvx;
        ws_y[k] = fy;
        ws_vy[k] = fvy;
        ws_p00[k] = p00;
        ws_p01[k] = p01;
        ws_p11[k] = p11;
    }

    let mut out_x = vec![0.0; len];
    let mut out_y = vec![0.0; len];
    let mut sx = fx;
    let mut svx = fvx;
    let mut sy = fy;
    let mut svy = fvy;
    let (tx, ty) = from_tangent_enu(mode, lon0, lat0, cos_lat0, sx, sy);
    out_x[len - 1] = tx;
    out_y[len - 1] = ty;

    for k in (0..(len - 1)).rev() {
        let cur_fx = ws_x[k];
        let cur_fvx = ws_vx[k];
        let cur_fy = ws_y[k];
        let cur_fvy = ws_vy[k];
        let cur_p00 = ws_p00[k];
        let cur_p01 = ws_p01[k];
        let cur_p11 = ws_p11[k];

        let dt_raw = span_seconds(slice.t_ns[k], slice.t_ns[k + 1]);
        let dt = if dt_raw > MIN_KALMAN_DT_S {
            dt_raw
        } else {
            MIN_KALMAN_DT_S
        };
        let dt2 = dt * dt;
        let dt3 = dt2 * dt;
        let dt4 = dt2 * dt2;

        let q00 = 0.25 * q_var * dt4;
        let q01 = 0.5 * q_var * dt3;
        let q11 = q_var * dt2;

        let px_pred = cur_fx + dt * cur_fvx;
        let pvx_pred = cur_fvx;
        let py_pred = cur_fy + dt * cur_fvy;
        let pvy_pred = cur_fvy;

        let pp00 = cur_p00 + 2.0 * dt * cur_p01 + dt2 * cur_p11 + q00;
        let pp01 = cur_p01 + dt * cur_p11 + q01;
        let pp11 = cur_p11 + q11;

        let det = pp00 * pp11 - pp01 * pp01;
        if det > 0.0 {
            let inv_det = 1.0 / det;
            let c00 = cur_p00 + dt * cur_p01;
            let c01 = cur_p01;
            let c10 = cur_p01 + dt * cur_p11;
            let c11 = cur_p11;

            let g00 = (c00 * pp11 - c01 * pp01) * inv_det;
            let g01 = (-c00 * pp01 + c01 * pp00) * inv_det;
            let g10 = (c10 * pp11 - c11 * pp01) * inv_det;
            let g11 = (-c10 * pp01 + c11 * pp00) * inv_det;

            let dx = sx - px_pred;
            let dvx = svx - pvx_pred;
            let dy = sy - py_pred;
            let dvy = svy - pvy_pred;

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

        let (ox, oy) = from_tangent_enu(mode, lon0, lat0, cos_lat0, sx, sy);
        out_x[k] = ox;
        out_y[k] = oy;
    }

    (out_x, out_y)
}

/// Smooth trajectories with a decoupled 1D+1D constant-velocity Linear Kalman Filter and
/// Rauch-Tung-Striebel (RTS) backward smoother in `binary64` (`O(N)` time and space).
///
/// Projects geographic modes (`Wgs84Sphere`, `Wgs84Ellipsoid`) onto a per-trajectory local tangent
/// East-North plane anchored at `(x[0], y[0])` and inverts back to `(lon, lat)` after RTS smoothing.
/// Returns `ErrorCode::NonPositiveThreshold` when `measurement_sigma_m` or `process_accel_sigma_mps2`
/// is non-finite or `<= 0.0`.
pub fn smooth_kalman_rts(
    buf: &TrajectoryBuffer,
    measurement_sigma_m: f64,
    process_accel_sigma_mps2: f64,
) -> Result<TrajectoryBuffer> {
    if !measurement_sigma_m.is_finite() || measurement_sigma_m <= 0.0 {
        return Err(MobilityError::new(
            ErrorCode::NonPositiveThreshold,
            "measurement_sigma_m must be finite and strictly positive",
        ));
    }
    if !process_accel_sigma_mps2.is_finite() || process_accel_sigma_mps2 <= 0.0 {
        return Err(MobilityError::new(
            ErrorCode::NonPositiveThreshold,
            "process_accel_sigma_mps2 must be finite and strictly positive",
        ));
    }

    let m = buf.num_trajectories();
    let n = buf.num_points();
    let mode = buf.coord_mode();
    let r_var = measurement_sigma_m * measurement_sigma_m;
    let q_var = process_accel_sigma_mps2 * process_accel_sigma_mps2;

    let smoothed_chunks: Vec<(usize, usize, Vec<f64>, Vec<f64>)> = (0..m)
        .into_par_iter()
        .map(|ti| {
            let start = buf.traj_offsets()[ti] as usize;
            let end = buf.traj_offsets()[ti + 1] as usize;
            let (sx, sy) = smooth_slice_kalman_rts(buf.trajectory(ti), mode, r_var, q_var);
            (start, end, sx, sy)
        })
        .collect();

    let mut out_x = vec![0.0; n];
    let mut out_y = vec![0.0; n];
    for (start, end, sx, sy) in smoothed_chunks {
        out_x[start..end].copy_from_slice(&sx);
        out_y[start..end].copy_from_slice(&sy);
    }

    TrajectoryBuffer::new(
        buf.traj_offsets().to_vec(),
        out_x,
        out_y,
        buf.t_ns().to_vec(),
        Some(buf.traj_ids().to_vec()),
        mode,
    )
}

/// Compute PTRAIL jerk, signed turn angle, bearing rate, and per-trajectory straightness index in `O(N)` time.
pub fn compute_ptrail_features(buf: &TrajectoryBuffer) -> PtrailFeatures {
    let n = buf.num_points();
    let m = buf.num_trajectories();
    let mode = buf.coord_mode();

    struct TrajPtrailChunk {
        start: usize,
        end: usize,
        jerk: Vec<f64>,
        turn: Vec<f64>,
        brate: Vec<f64>,
        straightness: f64,
    }

    let chunks: Vec<TrajPtrailChunk> = (0..m)
        .into_par_iter()
        .map(|ti| {
            let slice = buf.trajectory(ti);
            let len = slice.len();
            let start = buf.traj_offsets()[ti] as usize;
            let end = buf.traj_offsets()[ti + 1] as usize;
            let mut jerk = vec![0.0; len];
            let mut turn = vec![0.0; len];
            let mut brate = vec![0.0; len];

            if len == 0 {
                return TrajPtrailChunk {
                    start,
                    end,
                    jerk,
                    turn,
                    brate,
                    straightness: 0.0,
                };
            }
            if len == 1 {
                return TrajPtrailChunk {
                    start,
                    end,
                    jerk,
                    turn,
                    brate,
                    straightness: 1.0,
                };
            }

            let d1 = distance_m(mode, slice.x[0], slice.y[0], slice.x[1], slice.y[1]);
            let dt1 = span_seconds(slice.t_ns[0], slice.t_ns[1]);
            let mut sp_prev = if dt1 > 0.0 {
                d1 / dt1
            } else if d1 > 0.0 {
                f64::INFINITY
            } else {
                0.0
            };
            let mut br_prev = bearing_deg(mode, slice.x[0], slice.y[0], slice.x[1], slice.y[1]);
            let mut ac_prev = 0.0;
            let mut sum_d = d1;

            for i in 2..len {
                let d = distance_m(
                    mode,
                    slice.x[i - 1],
                    slice.y[i - 1],
                    slice.x[i],
                    slice.y[i],
                );
                let dt = span_seconds(slice.t_ns[i - 1], slice.t_ns[i]);
                let sp_cur = if dt > 0.0 {
                    d / dt
                } else if d > 0.0 {
                    f64::INFINITY
                } else {
                    0.0
                };
                let br_cur = bearing_deg(
                    mode,
                    slice.x[i - 1],
                    slice.y[i - 1],
                    slice.x[i],
                    slice.y[i],
                );
                let ac_cur = if dt > 0.0 && sp_cur.is_finite() && sp_prev.is_finite() {
                    (sp_cur - sp_prev) / dt
                } else {
                    0.0
                };

                jerk[i] = if dt > 0.0 {
                    (ac_cur - ac_prev) / dt
                } else {
                    0.0
                };

                let turn_deg = (br_cur - br_prev + 540.0).rem_euclid(360.0) - 180.0;
                turn[i] = turn_deg;
                brate[i] = if dt > 0.0 { turn_deg / dt } else { 0.0 };

                sum_d += d;
                sp_prev = sp_cur;
                br_prev = br_cur;
                ac_prev = ac_cur;
            }

            let straightness = if sum_d <= 0.0 {
                1.0
            } else {
                let net_d = distance_m(
                    mode,
                    slice.x[0],
                    slice.y[0],
                    slice.x[len - 1],
                    slice.y[len - 1],
                );
                (net_d / sum_d).clamp(0.0, 1.0)
            };

            TrajPtrailChunk {
                start,
                end,
                jerk,
                turn,
                brate,
                straightness,
            }
        })
        .collect();

    let mut jerk_mps3 = vec![0.0; n];
    let mut turn_angle_deg = vec![0.0; n];
    let mut bearing_rate_dps = vec![0.0; n];
    let mut straightness_index = vec![0.0; m];

    for (ti, chunk) in chunks.into_iter().enumerate() {
        jerk_mps3[chunk.start..chunk.end].copy_from_slice(&chunk.jerk);
        turn_angle_deg[chunk.start..chunk.end].copy_from_slice(&chunk.turn);
        bearing_rate_dps[chunk.start..chunk.end].copy_from_slice(&chunk.brate);
        straightness_index[ti] = chunk.straightness;
    }

    PtrailFeatures {
        jerk_mps3,
        turn_angle_deg,
        bearing_rate_dps,
        straightness_index,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RefusalClass;
    use crate::kinematics::compute_kinematics;
    use std::f64::consts::PI;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gaussian_pair(state: &mut u64) -> (f64, f64) {
        let u1 = ((splitmix64(state) >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64));
        let u2 = ((splitmix64(state) >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64));
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        (r * theta.cos(), r * theta.sin())
    }

    #[test]
    fn threshold_validation_rejects_non_positive_and_non_finite_parameters() {
        let buf = TrajectoryBuffer::new(
            vec![0, 2],
            vec![0.0, 10.0],
            vec![0.0, 0.0],
            vec![0, 1_000_000_000],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap();

        for bad in [0.0, -1.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = clean_speed_outliers(&buf, bad).unwrap_err();
            assert_eq!(err.code, ErrorCode::NonPositiveThreshold);
            assert_eq!(err.refusal_class, RefusalClass::InvalidInput);

            let err_m = smooth_kalman_rts(&buf, bad, 0.5).unwrap_err();
            assert_eq!(err_m.code, ErrorCode::NonPositiveThreshold);
            assert_eq!(err_m.refusal_class, RefusalClass::InvalidInput);

            let err_q = smooth_kalman_rts(&buf, 5.0, bad).unwrap_err();
            assert_eq!(err_q.code, ErrorCode::NonPositiveThreshold);
            assert_eq!(err_q.refusal_class, RefusalClass::InvalidInput);
        }
    }

    #[test]
    fn clean_speed_outliers_drops_multi_point_teleport_spike_and_recovers() {
        let sec = 1_000_000_000_i64;
        // Track 0: empty.
        // Track 1: 10 m/s eastward motion with a 2-point teleport spike at indices 2 and 3,
        //          returning to x = 40 m at t = 4 s (exact 10 m/s from last_kept = index 1 at x = 10, t = 1 s),
        //          plus a zero-displacement duplicate timestamp at index 6 (kept) and non-zero jump at dt = 0 (dropped).
        let buf = TrajectoryBuffer::new(
            vec![0, 0, 8],
            vec![0.0, 10.0, 5000.0, 5010.0, 40.0, 50.0, 50.0, 55.0],
            vec![0.0, 0.0, 5000.0, 5005.0, 0.0, 0.0, 0.0, 0.0],
            vec![
                0,
                sec,
                2 * sec,
                3 * sec,
                4 * sec,
                5 * sec,
                5 * sec,
                5 * sec,
            ],
            Some(vec![101, 202]),
            CoordMode::PlanarMetres,
        )
        .unwrap();

        let (cleaned, mask) = clean_speed_outliers(&buf, 10.0).unwrap();
        assert_eq!(
            mask,
            vec![true, true, false, false, true, true, true, false]
        );
        assert_eq!(cleaned.num_trajectories(), 2);
        assert_eq!(cleaned.traj_ids(), &[101, 202]);
        assert_eq!(cleaned.traj_offsets(), &[0, 0, 5]);
        assert_eq!(cleaned.x(), &[0.0, 10.0, 40.0, 50.0, 50.0]);
        assert_eq!(
            cleaned.t_ns(),
            &[0, sec, 4 * sec, 5 * sec, 5 * sec]
        );
    }

    #[test]
    fn smooth_kalman_rts_reduces_planar_and_wgs84_gps_rmse_by_over_50_percent() {
        let sec = 1_000_000_000_i64;
        let n = 160usize;
        let sigma_z = 6.0_f64;
        let mut rng = 0x1234_5678_9abc_def0_u64;

        // Track 0: noisy sinusoidal curve; Track 1: noisy constant-velocity line; Track 2: singleton; Track 3: empty.
        let mut true_x = Vec::with_capacity(2 * n + 1);
        let mut true_y = Vec::with_capacity(2 * n + 1);
        let mut noisy_x = Vec::with_capacity(2 * n + 1);
        let mut noisy_y = Vec::with_capacity(2 * n + 1);
        let mut t_ns = Vec::with_capacity(2 * n + 1);

        for i in 0..n {
            let t = i as f64;
            let gx = 12.0 * t;
            let gy = 40.0 * (0.04 * t).sin();
            let (nx, ny) = gaussian_pair(&mut rng);
            true_x.push(gx);
            true_y.push(gy);
            noisy_x.push(gx + sigma_z * nx);
            noisy_y.push(gy + sigma_z * ny);
            // Include a duplicate timestamp mid-track to verify SPD floor stability.
            let ts = if i > 80 { (i - 1) as i64 * sec } else { i as i64 * sec };
            if i == 80 {
                true_x[i] = true_x[i - 1];
                true_y[i] = true_y[i - 1];
                noisy_x[i] = true_x[i] + sigma_z * nx;
                noisy_y[i] = true_y[i] + sigma_z * ny;
            }
            t_ns.push(ts);
        }
        for i in 0..n {
            let t = i as f64;
            let gx = -200.0 + 8.5 * t;
            let gy = 150.0 - 4.25 * t;
            let (nx, ny) = gaussian_pair(&mut rng);
            true_x.push(gx);
            true_y.push(gy);
            noisy_x.push(gx + sigma_z * nx);
            noisy_y.push(gy + sigma_z * ny);
            t_ns.push(i as i64 * sec);
        }
        true_x.push(42.0);
        true_y.push(-17.0);
        noisy_x.push(42.0);
        noisy_y.push(-17.0);
        t_ns.push(10 * sec);

        let offsets = vec![0, n as i64, (2 * n) as i64, (2 * n + 1) as i64, (2 * n + 1) as i64];
        let planar_buf = TrajectoryBuffer::new(
            offsets.clone(),
            noisy_x.clone(),
            noisy_y.clone(),
            t_ns.clone(),
            Some(vec![10, 20, 30, 40]),
            CoordMode::PlanarMetres,
        )
        .unwrap();

        let smoothed_planar = smooth_kalman_rts(&planar_buf, sigma_z, 0.2).unwrap();
        assert_eq!(smoothed_planar.traj_ids(), &[10, 20, 30, 40]);
        assert_eq!(smoothed_planar.x()[2 * n], 42.0);
        assert_eq!(smoothed_planar.y()[2 * n], -17.0);

        let raw_rmse_sin = ((0..n)
            .map(|i| (noisy_x[i] - true_x[i]).powi(2) + (noisy_y[i] - true_y[i]).powi(2))
            .sum::<f64>()
            / n as f64)
            .sqrt();
        let smooth_rmse_sin = ((0..n)
            .map(|i| {
                (smoothed_planar.x()[i] - true_x[i]).powi(2)
                    + (smoothed_planar.y()[i] - true_y[i]).powi(2)
            })
            .sum::<f64>()
            / n as f64)
            .sqrt();
        assert!(
            smooth_rmse_sin < 0.45 * raw_rmse_sin,
            "planar sinusoidal RMSE did not drop >50%: raw={raw_rmse_sin}, smooth={smooth_rmse_sin}"
        );

        let raw_rmse_lin = ((n..(2 * n))
            .map(|i| (noisy_x[i] - true_x[i]).powi(2) + (noisy_y[i] - true_y[i]).powi(2))
            .sum::<f64>()
            / n as f64)
            .sqrt();
        let smooth_rmse_lin = ((n..(2 * n))
            .map(|i| {
                (smoothed_planar.x()[i] - true_x[i]).powi(2)
                    + (smoothed_planar.y()[i] - true_y[i]).powi(2)
            })
            .sum::<f64>()
            / n as f64)
            .sqrt();
        assert!(
            smooth_rmse_lin < 0.45 * raw_rmse_lin,
            "planar linear RMSE did not drop >50%: raw={raw_rmse_lin}, smooth={smooth_rmse_lin}"
        );

        // Noiseless constant-velocity track remains invariant under CV Kalman-RTS.
        let exact_cv = TrajectoryBuffer::new(
            vec![0, 5],
            vec![10.0, 25.0, 55.0, 70.0, 115.0],
            vec![-5.0, 5.0, 25.0, 35.0, 65.0],
            vec![0, sec, 3 * sec, 4 * sec, 7 * sec],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap();
        let smoothed_cv = smooth_kalman_rts(&exact_cv, 5.0, 0.25).unwrap();
        for i in 0..5 {
            assert!((smoothed_cv.x()[i] - exact_cv.x()[i]).abs() < 1e-11);
            assert!((smoothed_cv.y()[i] - exact_cv.y()[i]).abs() < 1e-11);
        }

        // Geographic modes (`Wgs84Sphere` and `Wgs84Ellipsoid`) around Zurich (47.3769 N, 8.5417 E).
        let lon0 = 8.5417_f64;
        let lat0 = 47.3769_f64;
        let cos_lat0 = lat0.to_radians().cos();
        let mut true_lon = Vec::with_capacity(n);
        let mut true_lat = Vec::with_capacity(n);
        let mut noisy_lon = Vec::with_capacity(n);
        let mut noisy_lat = Vec::with_capacity(n);
        let mut geo_t = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64;
            let east_true = 10.0 * t;
            let north_true = 35.0 * (0.04 * t).sin();
            let (nx, ny) = gaussian_pair(&mut rng);
            let east_noisy = east_true + sigma_z * nx;
            let north_noisy = north_true + sigma_z * ny;

            true_lon.push(lon0 + (east_true / (WGS84_MEAN_RADIUS_M * cos_lat0)).to_degrees());
            true_lat.push(lat0 + (north_true / WGS84_MEAN_RADIUS_M).to_degrees());
            noisy_lon.push(lon0 + (east_noisy / (WGS84_MEAN_RADIUS_M * cos_lat0)).to_degrees());
            noisy_lat.push(lat0 + (north_noisy / WGS84_MEAN_RADIUS_M).to_degrees());
            geo_t.push(i as i64 * sec);
        }

        for mode in [CoordMode::Wgs84Sphere, CoordMode::Wgs84Ellipsoid] {
            let geo_buf = TrajectoryBuffer::new(
                vec![0, n as i64],
                noisy_lon.clone(),
                noisy_lat.clone(),
                geo_t.clone(),
                None,
                mode,
            )
            .unwrap();
            let smoothed_geo = smooth_kalman_rts(&geo_buf, sigma_z, 0.2).unwrap();
            let raw_geo_rmse = ((0..n)
                .map(|i| {
                    distance_m(mode, noisy_lon[i], noisy_lat[i], true_lon[i], true_lat[i]).powi(2)
                })
                .sum::<f64>()
                / n as f64)
                .sqrt();
            let smooth_geo_rmse = ((0..n)
                .map(|i| {
                    distance_m(
                        mode,
                        smoothed_geo.x()[i],
                        smoothed_geo.y()[i],
                        true_lon[i],
                        true_lat[i],
                    )
                    .powi(2)
                })
                .sum::<f64>()
                / n as f64)
                .sqrt();
            assert!(
                smooth_geo_rmse < 0.45 * raw_geo_rmse,
                "{mode:?} geodesic RMSE did not drop >50%: raw={raw_geo_rmse}, smooth={smooth_geo_rmse}"
            );
        }
    }

    #[test]
    fn compute_ptrail_features_matches_cubic_jerk_right_turn_and_semicircle_straightness() {
        let sec = 1_000_000_000_i64;

        // 1. Analytical cubic position `x(t) = t^3` (`j = 6 m/s^3`) for t = 0, 1, 2, 3, 4 s.
        let cubic_buf = TrajectoryBuffer::new(
            vec![0, 5],
            vec![0.0, 1.0, 8.0, 27.0, 64.0],
            vec![0.0; 5],
            vec![0, sec, 2 * sec, 3 * sec, 4 * sec],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap();
        let cubic_pt = compute_ptrail_features(&cubic_buf);
        assert_eq!(cubic_pt.jerk_mps3[0], 0.0);
        assert_eq!(cubic_pt.jerk_mps3[1], 0.0);
        for (i, &j) in cubic_pt.jerk_mps3.iter().enumerate().take(5).skip(2) {
            assert!((j - 6.0).abs() < 1e-12, "jerk[{i}] = {j}");
        }
        assert!((cubic_pt.straightness_index[0] - 1.0).abs() < 1e-12);

        // 2. 90-deg right turn (North -> East over dt = 2 s -> +45 deg/s) followed by 90-deg left turn (East -> North over dt = 4 s -> -22.5 deg/s).
        let turn_buf = TrajectoryBuffer::new(
            vec![0, 4],
            vec![0.0, 0.0, 20.0, 20.0],
            vec![0.0, 10.0, 10.0, 30.0],
            vec![0, sec, 3 * sec, 7 * sec],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap();
        let turn_pt = compute_ptrail_features(&turn_buf);
        assert_eq!(turn_pt.turn_angle_deg[0], 0.0);
        assert_eq!(turn_pt.turn_angle_deg[1], 0.0);
        assert!((turn_pt.turn_angle_deg[2] - 90.0).abs() < 1e-12);
        assert!((turn_pt.bearing_rate_dps[2] - 45.0).abs() < 1e-12);
        assert!((turn_pt.turn_angle_deg[3] - (-90.0)).abs() < 1e-12);
        assert!((turn_pt.bearing_rate_dps[3] - (-22.5)).abs() < 1e-12);

        // 3. Semicircle of radius R = 100 m sampled over 2000 segments -> straightness_index = 2 / pi.
        //    Also include an empty track (`0.0`) and a stationary 2-point track (`1.0`).
        let segs = 2000usize;
        let radius = 100.0_f64;
        let mut sx = Vec::with_capacity(segs + 3);
        let mut sy = Vec::with_capacity(segs + 3);
        let mut st = Vec::with_capacity(segs + 3);
        for k in 0..=segs {
            let theta = PI * (k as f64) / (segs as f64);
            sx.push(radius * theta.cos());
            sy.push(radius * theta.sin());
            st.push(k as i64 * sec);
        }
        sx.extend_from_slice(&[5.0, 5.0]);
        sy.extend_from_slice(&[5.0, 5.0]);
        st.extend_from_slice(&[0, sec]);

        let semi_buf = TrajectoryBuffer::new(
            vec![0, 0, (segs + 1) as i64, (segs + 3) as i64],
            sx,
            sy,
            st,
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap();
        let semi_pt = compute_ptrail_features(&semi_buf);
        assert_eq!(semi_pt.straightness_index[0], 0.0);
        assert!((semi_pt.straightness_index[1] - (2.0 / PI)).abs() < 1e-6);
        assert_eq!(semi_pt.straightness_index[2], 1.0);

        // Verify point-wise parity against `compute_kinematics` outputs.
        let kin = compute_kinematics(&semi_buf);
        for ti in 0..semi_buf.num_trajectories() {
            let s = semi_buf.traj_offsets()[ti] as usize;
            let e = semi_buf.traj_offsets()[ti + 1] as usize;
            for i in s..e {
                let expected_jerk = if i >= s + 2 && kin.dt_s[i] > 0.0 {
                    (kin.accel_mps2[i] - kin.accel_mps2[i - 1]) / kin.dt_s[i]
                } else {
                    0.0
                };
                let expected_turn = if i >= s + 2 {
                    (kin.bearing_deg[i] - kin.bearing_deg[i - 1] + 540.0).rem_euclid(360.0) - 180.0
                } else {
                    0.0
                };
                let expected_brate = if i >= s + 2 && kin.dt_s[i] > 0.0 {
                    expected_turn / kin.dt_s[i]
                } else {
                    0.0
                };
                assert!((semi_pt.jerk_mps3[i] - expected_jerk).abs() < 1e-12);
                assert!((semi_pt.turn_angle_deg[i] - expected_turn).abs() < 1e-12);
                assert!((semi_pt.bearing_rate_dps[i] - expected_brate).abs() < 1e-12);
            }
        }
    }
}
