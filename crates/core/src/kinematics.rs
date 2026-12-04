// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parallel segmented kinematics and observation-gap / speed splitters.
//!
//! Conventions matching MovingPandas (`add_speed`, `add_distance`, `add_direction`):
//! - Point `0` of each trajectory receives `step_dist_m = 0.0`, `dt_s = 0.0`, `speed_mps = 0.0`,
//!   `accel_mps2 = 0.0`, and `bearing_deg` equal to the first non-zero segment's bearing (or `0.0` for 1-point tracks).
//! - Duplicate timestamps (`dt_s == 0.0`) yield `speed_mps = f64::INFINITY` if `step_dist_m > 0.0`, else `0.0`.

use crate::buffer::TrajectoryBuffer;
use crate::error::{ErrorCode, MobilityError, Result};
use crate::geodesy::{bearing_deg, distance_m};
use rayon::prelude::*;

/// Point-wise kinematic columns aligned 1:1 with `TrajectoryBuffer` points (`len == N`),
/// plus per-trajectory summary totals (`len == M`).
#[derive(Debug, Clone, PartialEq)]
pub struct KinematicsResult {
    pub step_dist_m: Vec<f64>,
    pub dt_s: Vec<f64>,
    pub speed_mps: Vec<f64>,
    pub accel_mps2: Vec<f64>,
    pub bearing_deg: Vec<f64>,
    pub total_length_m: Vec<f64>,
    pub duration_s: Vec<f64>,
}

/// Compute per-point kinematics and per-trajectory length/duration across all trajectories in parallel.
pub fn compute_kinematics(buf: &TrajectoryBuffer) -> KinematicsResult {
    let n = buf.num_points();
    let m = buf.num_trajectories();
    let mode = buf.coord_mode();

    let mut step_dist_m = vec![0.0; n];
    let mut dt_s = vec![0.0; n];
    let mut speed_mps = vec![0.0; n];
    let mut accel_mps2 = vec![0.0; n];
    let mut bearing = vec![0.0; n];
    let mut total_length_m = vec![0.0; m];
    let mut duration_s = vec![0.0; m];

    struct TrajKinematicsChunk {
        start: usize,
        end: usize,
        d: Vec<f64>,
        dt: Vec<f64>,
        sp: Vec<f64>,
        ac: Vec<f64>,
        br: Vec<f64>,
        sum_d: f64,
        dur: f64,
    }

    let per_traj: Vec<TrajKinematicsChunk> = (0..m)
        .into_par_iter()
        .map(|ti| {
            let slice = buf.trajectory(ti);
            let len = slice.len();
            let start = buf.traj_offsets()[ti] as usize;
            let end = buf.traj_offsets()[ti + 1] as usize;
            let mut d = vec![0.0; len];
            let mut dt = vec![0.0; len];
            let mut sp = vec![0.0; len];
            let mut ac = vec![0.0; len];
            let mut br = vec![0.0; len];
            let mut sum_d = 0.0;
            for i in 1..len {
                let dist = distance_m(mode, slice.x[i - 1], slice.y[i - 1], slice.x[i], slice.y[i]);
                let delta_s = (slice.t_ns[i] - slice.t_ns[i - 1]) as f64 * 1e-9;
                let v = if delta_s > 0.0 {
                    dist / delta_s
                } else if dist > 0.0 {
                    f64::INFINITY
                } else {
                    0.0
                };
                d[i] = dist;
                dt[i] = delta_s;
                sp[i] = v;
                br[i] = bearing_deg(mode, slice.x[i - 1], slice.y[i - 1], slice.x[i], slice.y[i]);
                sum_d += dist;
            }
            if len >= 2 {
                br[0] = br[1];
                sp[0] = sp[1];
                for i in 1..len {
                    ac[i] = if dt[i] > 0.0 && sp[i].is_finite() && sp[i - 1].is_finite() {
                        (sp[i] - sp[i - 1]) / dt[i]
                    } else {
                        0.0
                    };
                }
            }
            let dur = if len >= 2 {
                (slice.t_ns[len - 1] - slice.t_ns[0]) as f64 * 1e-9
            } else {
                0.0
            };
            TrajKinematicsChunk {
                start,
                end,
                d,
                dt,
                sp,
                ac,
                br,
                sum_d,
                dur,
            }
        })
        .collect();

    for (ti, chunk) in per_traj.into_iter().enumerate() {
        step_dist_m[chunk.start..chunk.end].copy_from_slice(&chunk.d);
        dt_s[chunk.start..chunk.end].copy_from_slice(&chunk.dt);
        speed_mps[chunk.start..chunk.end].copy_from_slice(&chunk.sp);
        accel_mps2[chunk.start..chunk.end].copy_from_slice(&chunk.ac);
        bearing[chunk.start..chunk.end].copy_from_slice(&chunk.br);
        total_length_m[ti] = chunk.sum_d;
        duration_s[ti] = chunk.dur;
    }

    KinematicsResult {
        step_dist_m,
        dt_s,
        speed_mps,
        accel_mps2,
        bearing_deg: bearing,
        total_length_m,
        duration_s,
    }
}

/// Split trajectories wherever consecutive timestamps exceed `max_gap_ns` (`MovingPandas.ObservationGapSplitter`),
/// discarding sub-trajectories with fewer than `min_points` pings.
pub fn split_by_observation_gap(
    buf: &TrajectoryBuffer,
    max_gap_ns: i64,
    min_points: usize,
) -> Result<TrajectoryBuffer> {
    if max_gap_ns <= 0 {
        return Err(MobilityError::new(
            ErrorCode::NonPositiveThreshold,
            "max_gap_ns must be strictly positive",
        ));
    }
    let min_pts = min_points.max(1);
    let mut new_offsets = vec![0_i64];
    let mut new_x = Vec::with_capacity(buf.num_points());
    let mut new_y = Vec::with_capacity(buf.num_points());
    let mut new_t = Vec::with_capacity(buf.num_points());
    let mut new_ids = Vec::new();
    let mut next_id = 0_i64;

    for ti in 0..buf.num_trajectories() {
        let slice = buf.trajectory(ti);
        if slice.is_empty() {
            continue;
        }
        let mut seg_start = 0usize;
        for i in 1..=slice.len() {
            let is_break = i == slice.len() || (slice.t_ns[i] - slice.t_ns[i - 1]) > max_gap_ns;
            if is_break {
                let seg_len = i - seg_start;
                if seg_len >= min_pts {
                    new_x.extend_from_slice(&slice.x[seg_start..i]);
                    new_y.extend_from_slice(&slice.y[seg_start..i]);
                    new_t.extend_from_slice(&slice.t_ns[seg_start..i]);
                    new_offsets.push(new_x.len() as i64);
                    new_ids.push(next_id);
                    next_id += 1;
                }
                seg_start = i;
            }
        }
    }

    TrajectoryBuffer::new(new_offsets, new_x, new_y, new_t, Some(new_ids), buf.coord_mode())
}
