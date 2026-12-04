// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Iterative stack-based trajectory generalization: Douglas-Peucker and Top-Down Time-Ratio (TDTR).
//!
//! Uses an explicit interval stack per trajectory so million-vertex trajectories never overflow the call stack,
//! mirroring the fixed-stack state machine executed by `cugeo-mobility-cuda` on GPU shared/local memory.

use crate::buffer::{TrajectoryBuffer, TrajectorySlice};
use crate::error::{ErrorCode, MobilityError, Result};
use crate::geodesy::{distance_m, to_local_enu_m, CoordMode};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimplifyMethod {
    /// Spatial perpendicular distance to segment `[start, end]`.
    DouglasPeucker,
    /// Synchronous spatio-temporal residual (`MovingPandas.TopDownTimeRatioGeneralizer`).
    TopDownTimeRatio,
}

#[inline]
fn point_segment_perp_m(mode: CoordMode, x: f64, y: f64, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    let (px, py, ax, ay, bx, by) = match mode {
        CoordMode::PlanarMetres => (x, y, x1, y1, x2, y2),
        CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => {
            let (px, py) = to_local_enu_m(x1, y1, x, y);
            let (bx, by) = to_local_enu_m(x1, y1, x2, y2);
            (px, py, 0.0, 0.0, bx, by)
        }
    };
    let dx = bx - ax;
    let dy = by - ay;
    let norm_sq = dx * dx + dy * dy;
    if norm_sq <= 1e-24 {
        return (px - ax).hypot(py - ay);
    }
    let u = (((px - ax) * dx + (py - ay) * dy) / norm_sq).clamp(0.0, 1.0);
    let proj_x = ax + u * dx;
    let proj_y = ay + u * dy;
    (px - proj_x).hypot(py - proj_y)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn point_synchronous_dist_m(
    mode: CoordMode,
    x: f64,
    y: f64,
    t: i64,
    x1: f64,
    y1: f64,
    t1: i64,
    x2: f64,
    y2: f64,
    t2: i64,
) -> f64 {
    let dt_total = (t2 - t1) as f64;
    if dt_total <= 0.0 {
        return distance_m(mode, x, y, x1, y1);
    }
    let ratio = ((t - t1) as f64 / dt_total).clamp(0.0, 1.0);
    let interp_x = x1 + ratio * (x2 - x1);
    let interp_y = y1 + ratio * (y2 - y1);
    distance_m(mode, x, y, interp_x, interp_y)
}

fn simplify_slice_mask(slice: TrajectorySlice<'_>, mode: CoordMode, tolerance_m: f64, method: SimplifyMethod) -> Vec<bool> {
    let n = slice.len();
    if n <= 2 {
        return vec![true; n];
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;

    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(64);
    stack.push((0, n - 1));

    while let Some((start, end)) = stack.pop() {
        if end <= start + 1 {
            continue;
        }
        let mut max_err = -1.0_f64;
        let mut split_idx = start;
        for idx in (start + 1)..end {
            let err = match method {
                SimplifyMethod::DouglasPeucker => point_segment_perp_m(
                    mode,
                    slice.x[idx],
                    slice.y[idx],
                    slice.x[start],
                    slice.y[start],
                    slice.x[end],
                    slice.y[end],
                ),
                SimplifyMethod::TopDownTimeRatio => point_synchronous_dist_m(
                    mode,
                    slice.x[idx],
                    slice.y[idx],
                    slice.t_ns[idx],
                    slice.x[start],
                    slice.y[start],
                    slice.t_ns[start],
                    slice.x[end],
                    slice.y[end],
                    slice.t_ns[end],
                ),
            };
            if err > max_err {
                max_err = err;
                split_idx = idx;
            }
        }
        if max_err > tolerance_m {
            keep[split_idx] = true;
            stack.push((split_idx, end));
            stack.push((start, split_idx));
        }
    }
    keep
}

/// Simplify all trajectories in `buf` in parallel, returning `(simplified_buffer, kept_point_mask)`.
pub fn simplify_trajectories(
    buf: &TrajectoryBuffer,
    tolerance_m: f64,
    method: SimplifyMethod,
) -> Result<(TrajectoryBuffer, Vec<bool>)> {
    if !tolerance_m.is_finite() || tolerance_m < 0.0 {
        return Err(MobilityError::new(
            ErrorCode::NonPositiveThreshold,
            "tolerance_m must be finite and >= 0",
        ));
    }
    let m = buf.num_trajectories();
    let mode = buf.coord_mode();
    let masks: Vec<Vec<bool>> = (0..m)
        .into_par_iter()
        .map(|ti| simplify_slice_mask(buf.trajectory(ti), mode, tolerance_m, method))
        .collect();

    let mut flat_mask = Vec::with_capacity(buf.num_points());
    let mut offsets = Vec::with_capacity(m + 1);
    offsets.push(0_i64);
    let mut sx = Vec::new();
    let mut sy = Vec::new();
    let mut st = Vec::new();

    for (ti, mask) in masks.into_iter().enumerate() {
        let slice = buf.trajectory(ti);
        for (i, &k) in mask.iter().enumerate() {
            if k {
                sx.push(slice.x[i]);
                sy.push(slice.y[i]);
                st.push(slice.t_ns[i]);
            }
        }
        flat_mask.extend_from_slice(&mask);
        offsets.push(sx.len() as i64);
    }

    let simplified = TrajectoryBuffer::new(
        offsets,
        sx,
        sy,
        st,
        Some(buf.traj_ids().to_vec()),
        mode,
    )?;
    Ok((simplified, flat_mask))
}
