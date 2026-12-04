// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Linear-time sliding-window stay-point detection (`trackintel` `generate_staypoints`, `method='sliding'`).
//!
//! Contract:
//! - Given anchor `start` and cursor `curr > start`, an optional `max_gap_ns` resets `start = curr`
//!   whenever `t_ns[curr] - t_ns[curr - 1] > max_gap_ns`.
//! - When `distance_m(p_start, p_curr) >= dist_threshold_m`, emit a stay-point over `[start, curr)`
//!   if `t_ns[curr] - t_ns[start] >= min_duration_ns` with arithmetic centroid `(mean_x, mean_y)`,
//!   `started_at_ns = t_ns[start]`, and `finished_at_ns = t_ns[curr]`, then advance `start = curr`.
//! - At trajectory end with `include_last = true`, emit a trailing stay-point over `[start, len)` if
//!   `t_ns[len - 1] - t_ns[start] >= min_duration_ns` with `finished_at_ns = t_ns[len - 1]`.

use crate::buffer::TrajectoryBuffer;
use crate::error::{ErrorCode, MobilityError, Result};
use crate::geodesy::distance_m;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StayPoint {
    pub traj_id: i64,
    pub x: f64,
    pub y: f64,
    pub started_at_ns: i64,
    pub finished_at_ns: i64,
    pub point_count: usize,
    pub start_offset: usize,
    pub end_offset: usize,
}

/// Extract stay-points in parallel across all trajectories in `buf` without an observation-gap threshold.
pub fn detect_staypoints(
    buf: &TrajectoryBuffer,
    dist_threshold_m: f64,
    min_duration_ns: i64,
    include_last: bool,
) -> Result<Vec<StayPoint>> {
    detect_staypoints_with_gap(buf, dist_threshold_m, min_duration_ns, None, include_last)
}

/// Extract stay-points in parallel across all trajectories in `buf` in `O(N)` time, resetting the
/// sliding anchor whenever consecutive pings exceed `max_gap_ns`.
///
/// Errors:
/// - `ErrorCode::NonPositiveThreshold` if `dist_threshold_m` is non-finite or `<= 0`, `min_duration_ns <= 0`,
///   or `max_gap_ns` is `Some(g)` with `g <= 0`.
pub fn detect_staypoints_with_gap(
    buf: &TrajectoryBuffer,
    dist_threshold_m: f64,
    min_duration_ns: i64,
    max_gap_ns: Option<i64>,
    include_last: bool,
) -> Result<Vec<StayPoint>> {
    if !dist_threshold_m.is_finite() || dist_threshold_m <= 0.0 {
        return Err(MobilityError::new(
            ErrorCode::NonPositiveThreshold,
            "dist_threshold_m must be finite and positive",
        ));
    }
    if min_duration_ns <= 0 {
        return Err(MobilityError::new(
            ErrorCode::NonPositiveThreshold,
            "min_duration_ns must be strictly positive",
        ));
    }
    if let Some(gap_ns) = max_gap_ns {
        if gap_ns <= 0 {
            return Err(MobilityError::new(
                ErrorCode::NonPositiveThreshold,
                "max_gap_ns must be strictly positive",
            ));
        }
    }

    let min_dur = min_duration_ns as u64;
    let gap_limit = max_gap_ns.map(|g| g as u64);
    let mode = buf.coord_mode();

    let nested: Vec<Vec<StayPoint>> = (0..buf.num_trajectories())
        .into_par_iter()
        .map(|ti| {
            let slice = buf.trajectory(ti);
            let n = slice.len();
            if n < 2 {
                return Vec::new();
            }
            let base = buf.traj_offsets()[ti] as usize;
            let mut out = Vec::new();
            let mut start = 0usize;
            let mut curr = 1usize;

            while curr < n {
                if let Some(gap_ns) = gap_limit {
                    if slice.t_ns[curr].abs_diff(slice.t_ns[curr - 1]) > gap_ns {
                        start = curr;
                        curr += 1;
                        continue;
                    }
                }
                let d = distance_m(mode, slice.x[start], slice.y[start], slice.x[curr], slice.y[curr]);
                if d >= dist_threshold_m {
                    if slice.t_ns[curr].abs_diff(slice.t_ns[start]) >= min_dur {
                        let count = curr - start;
                        let sum_x: f64 = slice.x[start..curr].iter().sum();
                        let sum_y: f64 = slice.y[start..curr].iter().sum();
                        out.push(StayPoint {
                            traj_id: slice.traj_id,
                            x: sum_x / count as f64,
                            y: sum_y / count as f64,
                            started_at_ns: slice.t_ns[start],
                            finished_at_ns: slice.t_ns[curr],
                            point_count: count,
                            start_offset: base + start,
                            end_offset: base + curr,
                        });
                    }
                    start = curr;
                }
                curr += 1;
            }

            if include_last && start < n && slice.t_ns[n - 1].abs_diff(slice.t_ns[start]) >= min_dur {
                let count = n - start;
                let sum_x: f64 = slice.x[start..n].iter().sum();
                let sum_y: f64 = slice.y[start..n].iter().sum();
                out.push(StayPoint {
                    traj_id: slice.traj_id,
                    x: sum_x / count as f64,
                    y: sum_y / count as f64,
                    started_at_ns: slice.t_ns[start],
                    finished_at_ns: slice.t_ns[n - 1],
                    point_count: count,
                    start_offset: base + start,
                    end_offset: base + n,
                });
            }
            out
        })
        .collect();

    Ok(nested.into_iter().flatten().collect())
}
