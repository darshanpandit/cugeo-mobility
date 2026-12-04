// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Extended individual mobility measures and doubly-constrained Sinkhorn-Knopp Gravity flows (`scikit-mobility` authority).
//!
//! Contracts:
//! - Distances are returned in metres under `CoordMode`; inter-event waiting times are returned in seconds.
//! - Discrete location frequency rankings tie-break deterministically by smallest `loc_id`.
//! - Empty (`0`-point) trajectories emit `0.0` for `k_radius_of_gyration_m` and `max_distance_from_home_m`,
//!   and `(-1, NaN, NaN)` for `home_locations`.
//! - Doubly-constrained Gravity solves $T_{ij} = A_i O_i B_j D_j f(d_{ij})$ ($i \ne j$) via Iterative
//!   Proportional Fitting in $O(L)$ auxiliary memory using the kilometre deterrence convention of
//!   `gravity_flows_singly_constrained`.

use crate::buffer::TrajectoryBuffer;
use crate::error::{ErrorCode, MobilityError, Result};
use crate::geodesy::{distance_m, CoordMode};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

const NS_PER_DAY: i64 = 86_400_000_000_000;
const NS_PER_HOUR: i64 = 3_600_000_000_000;

fn validate_csr_offsets(traj_offsets: &[i64]) -> Result<(usize, usize)> {
    if traj_offsets.is_empty() {
        return Err(MobilityError::new(
            ErrorCode::EmptyOffsets,
            "traj_offsets must contain at least [0]",
        ));
    }
    if traj_offsets[0] != 0 {
        return Err(MobilityError::new(
            ErrorCode::NonMonotonicOffsets,
            "traj_offsets[0] must equal 0",
        ));
    }
    for w in traj_offsets.windows(2) {
        if w[1] < w[0] {
            return Err(MobilityError::new(
                ErrorCode::NonMonotonicOffsets,
                "traj_offsets must be monotonically non-decreasing",
            ));
        }
    }
    let m = traj_offsets.len() - 1;
    let n = *traj_offsets.last().unwrap() as usize;
    Ok((m, n))
}

fn validate_coords(mode: CoordMode, x: &[f64], y: &[f64]) -> Result<()> {
    let check_lat = matches!(mode, CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid);
    for i in 0..x.len() {
        if !x[i].is_finite() || !y[i].is_finite() {
            return Err(MobilityError::new(
                ErrorCode::NonFiniteCoordinate,
                format!("non-finite coordinate at index {i}"),
            ));
        }
        if check_lat && !(-90.0..=90.0).contains(&y[i]) {
            return Err(MobilityError::new(
                ErrorCode::OutOfDomainGeodetic,
                format!("latitude {} outside [-90, 90] at index {i}", y[i]),
            ));
        }
    }
    Ok(())
}

fn validate_finite_xy(x: &[f64], y: &[f64]) -> Result<()> {
    for i in 0..x.len() {
        if !x[i].is_finite() || !y[i].is_finite() {
            return Err(MobilityError::new(
                ErrorCode::NonFiniteCoordinate,
                format!("non-finite coordinate at index {i}"),
            ));
        }
    }
    Ok(())
}

#[inline]
fn is_night_utc(ts_ns: i64, start_night_hour: u8, end_night_hour: u8) -> bool {
    let hour = (ts_ns.rem_euclid(NS_PER_DAY) / NS_PER_HOUR) as u8;
    if start_night_hour <= end_night_hour {
        hour >= start_night_hour && hour < end_night_hour
    } else {
        hour >= start_night_hour || hour < end_night_hour
    }
}

#[inline]
fn home_for_slice(
    x: &[f64],
    y: &[f64],
    t_ns: &[i64],
    loc_ids: &[i64],
    start_night_hour: u8,
    end_night_hour: u8,
) -> (i64, f64, f64) {
    let n = x.len();
    if n == 0 {
        return (-1, f64::NAN, f64::NAN);
    }

    let mut stats: HashMap<i64, (usize, f64, f64)> = HashMap::new();
    for i in 0..n {
        if is_night_utc(t_ns[i], start_night_hour, end_night_hour) {
            let entry = stats.entry(loc_ids[i]).or_insert((0, 0.0, 0.0));
            entry.0 += 1;
            entry.1 += x[i];
            entry.2 += y[i];
        }
    }

    if stats.is_empty() {
        for i in 0..n {
            let entry = stats.entry(loc_ids[i]).or_insert((0, 0.0, 0.0));
            entry.0 += 1;
            entry.1 += x[i];
            entry.2 += y[i];
        }
    }

    let mut best_loc = i64::MAX;
    let mut best_cnt = 0usize;
    let mut best_sx = 0.0;
    let mut best_sy = 0.0;
    for (loc, (cnt, sx, sy)) in stats {
        if cnt > best_cnt || (cnt == best_cnt && loc < best_loc) {
            best_loc = loc;
            best_cnt = cnt;
            best_sx = sx;
            best_sy = sy;
        }
    }
    let inv = 1.0 / best_cnt as f64;
    (best_loc, best_sx * inv, best_sy * inv)
}

/// Compute each trajectory's $k$-radius of gyration in metres (`scikit-mobility.measures.individual.k_radius_of_gyration`).
///
/// Ranks distinct `loc_ids` per trajectory by visit count descending (tie-broken by smaller `loc_id`),
/// retains all pings belonging to the top-`k` locations, and computes their RMS distance around the
/// retained pings' center of mass. Empty or 1-ping selections emit `0.0`.
///
/// Errors:
/// - `ErrorCode::InvalidParameter` if `k == 0`.
/// - `ErrorCode::EmptyOffsets`, `ErrorCode::NonMonotonicOffsets`, `ErrorCode::LengthMismatch`,
///   `ErrorCode::NonFiniteCoordinate`, or `ErrorCode::OutOfDomainGeodetic` on malformed CSR inputs.
pub fn k_radius_of_gyration_m(
    mode: CoordMode,
    traj_offsets: &[i64],
    x: &[f64],
    y: &[f64],
    loc_ids: &[i64],
    k: usize,
) -> Result<Vec<f64>> {
    if k == 0 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "k must be >= 1 for k_radius_of_gyration_m",
        ));
    }
    let (m, n) = validate_csr_offsets(traj_offsets)?;
    if x.len() != n || y.len() != n || loc_ids.len() != n {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            "x, y, and loc_ids must match final traj_offsets entry",
        ));
    }
    validate_coords(mode, x, y)?;

    let out = (0..m)
        .into_par_iter()
        .map(|ti| {
            let start = traj_offsets[ti] as usize;
            let end = traj_offsets[ti + 1] as usize;
            let len = end - start;
            if len <= 1 {
                return 0.0;
            }
            let xs = &x[start..end];
            let ys = &y[start..end];
            let ls = &loc_ids[start..end];

            let mut counts: HashMap<i64, usize> = HashMap::new();
            for &lid in ls {
                *counts.entry(lid).or_insert(0) += 1;
            }

            if k >= counts.len() {
                let cx = xs.iter().sum::<f64>() / len as f64;
                let cy = ys.iter().sum::<f64>() / len as f64;
                let sum_sq: f64 = (0..len)
                    .map(|i| {
                        let d = distance_m(mode, xs[i], ys[i], cx, cy);
                        d * d
                    })
                    .sum();
                return (sum_sq / len as f64).sqrt();
            }

            let mut ranked: Vec<(i64, usize)> = counts.into_iter().collect();
            ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let top_set: HashSet<i64> = ranked.into_iter().take(k).map(|(lid, _)| lid).collect();

            let mut sx = 0.0;
            let mut sy = 0.0;
            let mut kept_n = 0usize;
            for i in 0..len {
                if top_set.contains(&ls[i]) {
                    sx += xs[i];
                    sy += ys[i];
                    kept_n += 1;
                }
            }
            if kept_n <= 1 {
                return 0.0;
            }
            let cx = sx / kept_n as f64;
            let cy = sy / kept_n as f64;
            let mut sum_sq = 0.0;
            for i in 0..len {
                if top_set.contains(&ls[i]) {
                    let d = distance_m(mode, xs[i], ys[i], cx, cy);
                    sum_sq += d * d;
                }
            }
            (sum_sq / kept_n as f64).sqrt()
        })
        .collect();

    Ok(out)
}

/// Identify each trajectory's nighttime home location `(loc_id, mean_x, mean_y)` (`scikit-mobility.measures.individual.home_location`).
///
/// Selects the most-visited `loc_id` during `[start_night_hour, end_night_hour)` UTC (supporting midnight
/// wrap-around when `start_night_hour > end_night_hour`), falling back to the overall most-visited `loc_id`
/// when a trajectory has zero nighttime pings, tie-breaking by smallest `loc_id`. `mean_x` and `mean_y`
/// average the nighttime pings of `loc_id` (or all pings of `loc_id` on fallback). Empty trajectories
/// return `(-1, NaN, NaN)`.
///
/// Errors:
/// - `ErrorCode::InvalidParameter` if `start_night_hour >= 24` or `end_night_hour >= 24`.
/// - `ErrorCode::EmptyOffsets`, `ErrorCode::NonMonotonicOffsets`, `ErrorCode::LengthMismatch`,
///   or `ErrorCode::NonFiniteCoordinate` on malformed CSR inputs.
pub fn home_locations(
    traj_offsets: &[i64],
    x: &[f64],
    y: &[f64],
    t_ns: &[i64],
    loc_ids: &[i64],
    start_night_hour: u8,
    end_night_hour: u8,
) -> Result<Vec<(i64, f64, f64)>> {
    if start_night_hour >= 24 || end_night_hour >= 24 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "start_night_hour and end_night_hour must be in 0..24",
        ));
    }
    let (m, n) = validate_csr_offsets(traj_offsets)?;
    if x.len() != n || y.len() != n || t_ns.len() != n || loc_ids.len() != n {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            "x, y, t_ns, and loc_ids must match final traj_offsets entry",
        ));
    }
    validate_finite_xy(x, y)?;

    let out = (0..m)
        .into_par_iter()
        .map(|ti| {
            let start = traj_offsets[ti] as usize;
            let end = traj_offsets[ti + 1] as usize;
            home_for_slice(
                &x[start..end],
                &y[start..end],
                &t_ns[start..end],
                &loc_ids[start..end],
                start_night_hour,
                end_night_hour,
            )
        })
        .collect();

    Ok(out)
}

/// Compute each trajectory's maximum distance in metres from its nighttime home location (`scikit-mobility.measures.individual.max_distance_from_home`).
///
/// Empty or single-point trajectories emit `0.0`.
///
/// Errors:
/// - `ErrorCode::InvalidParameter` if `start_night_hour >= 24` or `end_night_hour >= 24`.
/// - `ErrorCode::EmptyOffsets`, `ErrorCode::NonMonotonicOffsets`, `ErrorCode::LengthMismatch`,
///   `ErrorCode::NonFiniteCoordinate`, or `ErrorCode::OutOfDomainGeodetic` on malformed CSR inputs.
#[allow(clippy::too_many_arguments)]
pub fn max_distance_from_home_m(
    mode: CoordMode,
    traj_offsets: &[i64],
    x: &[f64],
    y: &[f64],
    t_ns: &[i64],
    loc_ids: &[i64],
    start_night_hour: u8,
    end_night_hour: u8,
) -> Result<Vec<f64>> {
    if start_night_hour >= 24 || end_night_hour >= 24 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "start_night_hour and end_night_hour must be in 0..24",
        ));
    }
    let (m, n) = validate_csr_offsets(traj_offsets)?;
    if x.len() != n || y.len() != n || t_ns.len() != n || loc_ids.len() != n {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            "x, y, t_ns, and loc_ids must match final traj_offsets entry",
        ));
    }
    validate_coords(mode, x, y)?;

    let out = (0..m)
        .into_par_iter()
        .map(|ti| {
            let start = traj_offsets[ti] as usize;
            let end = traj_offsets[ti + 1] as usize;
            if end - start <= 1 {
                return 0.0;
            }
            let xs = &x[start..end];
            let ys = &y[start..end];
            let (_, hx, hy) = home_for_slice(
                xs,
                ys,
                &t_ns[start..end],
                &loc_ids[start..end],
                start_night_hour,
                end_night_hour,
            );
            let mut max_d = 0.0_f64;
            for i in 0..xs.len() {
                let d = distance_m(mode, hx, hy, xs[i], ys[i]);
                if d > max_d {
                    max_d = d;
                }
            }
            max_d
        })
        .collect();

    Ok(out)
}

/// Compute consecutive jump displacements (in metres) and inter-event waiting times (in seconds)
/// for all steps `(start + 1)..end` concatenated in trajectory order across `buf`.
pub fn jump_lengths_and_waiting_times(buf: &TrajectoryBuffer) -> (Vec<f64>, Vec<f64>) {
    let m = buf.num_trajectories();
    let mode = buf.coord_mode();
    let offsets = buf.traj_offsets();

    let mut total_steps = 0usize;
    for ti in 0..m {
        let len = (offsets[ti + 1] - offsets[ti]) as usize;
        total_steps += len.saturating_sub(1);
    }
    if total_steps == 0 {
        return (Vec::new(), Vec::new());
    }

    let chunks: Vec<(Vec<f64>, Vec<f64>)> = (0..m)
        .into_par_iter()
        .map(|ti| {
            let s = buf.trajectory(ti);
            let len = s.len();
            if len <= 1 {
                return (Vec::new(), Vec::new());
            }
            let mut d_vec = Vec::with_capacity(len - 1);
            let mut dt_vec = Vec::with_capacity(len - 1);
            for i in 1..len {
                d_vec.push(distance_m(mode, s.x[i - 1], s.y[i - 1], s.x[i], s.y[i]));
                dt_vec.push((s.t_ns[i] - s.t_ns[i - 1]) as f64 * 1e-9);
            }
            (d_vec, dt_vec)
        })
        .collect();

    let mut jumps = Vec::with_capacity(total_steps);
    let mut waits = Vec::with_capacity(total_steps);
    for (dj, dw) in chunks {
        jumps.extend_from_slice(&dj);
        waits.extend_from_slice(&dw);
    }
    (jumps, waits)
}

#[inline]
fn gravity_deterrence(
    mode: CoordMode,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    deterrence_beta: f64,
    power_law: bool,
) -> f64 {
    let d_km = (distance_m(mode, x1, y1, x2, y2) * 1e-3).max(1e-6);
    if power_law {
        d_km.powf(-deterrence_beta)
    } else {
        (-deterrence_beta * d_km).exp()
    }
}

/// Doubly-constrained Gravity model solved via Sinkhorn-Knopp Iterative Proportional Fitting:
/// $T_{ij} = A_i O_i B_j D_j f(d_{ij})$ ($i \ne j$) matching origin `outflows` ($O_i$) and
/// destination `inflows` ($D_j$) within relative tolerance `tol` (or up to `max_iters` iterations).
///
/// Deterrence $f(d_{ij})$ uses $d_{\text{km}} = \max(10^{-3} d_m(i, j), 10^{-6})$ with
/// $d_{\text{km}}^{-\beta}$ (`power_law = true`) or $\exp(-\beta d_{\text{km}})$ (`power_law = false`).
///
/// Errors:
/// - `ErrorCode::LengthMismatch` if `tile_x`, `tile_y`, `outflows`, and `inflows` differ in length.
/// - `ErrorCode::NonFiniteCoordinate` or `ErrorCode::OutOfDomainGeodetic` on invalid tile coordinates.
/// - `ErrorCode::InvalidParameter` if `max_iters == 0`, `tol <= 0` or non-finite, `deterrence_beta` or
///   `min_flow` is non-finite, `outflows`/`inflows` contain negative or non-finite values,
///   `sum(O) <= 0`, `|sum(O) - sum(D)| > 1e-6 * sum(O)`, or zero-diagonal marginals violate Hall feasibility.
#[allow(clippy::too_many_arguments)]
pub fn gravity_flows_doubly_constrained(
    mode: CoordMode,
    tile_x: &[f64],
    tile_y: &[f64],
    outflows: &[f64],
    inflows: &[f64],
    deterrence_beta: f64,
    power_law: bool,
    max_iters: usize,
    tol: f64,
    min_flow: f64,
) -> Result<Vec<(usize, usize, f64)>> {
    let l = tile_x.len();
    if tile_y.len() != l || outflows.len() != l || inflows.len() != l {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            "tile_x, tile_y, outflows, and inflows must have identical length",
        ));
    }
    validate_coords(mode, tile_x, tile_y)?;

    if max_iters == 0 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "max_iters must be >= 1",
        ));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "tol must be finite and > 0.0",
        ));
    }
    if !deterrence_beta.is_finite() || !min_flow.is_finite() {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "deterrence_beta and min_flow must be finite",
        ));
    }
    if outflows.iter().any(|&o| !o.is_finite() || o < 0.0)
        || inflows.iter().any(|&d| !d.is_finite() || d < 0.0)
    {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "outflows and inflows must be finite and non-negative",
        ));
    }

    let sum_o: f64 = outflows.iter().sum();
    let sum_d: f64 = inflows.iter().sum();
    if !sum_o.is_finite() || sum_o <= 0.0 || !sum_d.is_finite() || sum_d <= 0.0 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "sum(outflows) must be finite and > 0.0",
        ));
    }
    if (sum_o - sum_d).abs() > 1e-6 * sum_o {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "|sum(outflows) - sum(inflows)| must not exceed 1e-6 * sum(outflows)",
        ));
    }
    if l < 2 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "zero-diagonal doubly-constrained gravity requires at least 2 tiles when sum(outflows) > 0",
        ));
    }

    // Hall feasibility on K_{L,L} minus diagonal: O_k <= sum_{j != k} D_j <=> O_k + D_k <= S.
    let mean_total = 0.5 * (sum_o + sum_d);
    let hall_cap = mean_total * (1.0 + 1e-6);
    for k in 0..l {
        if outflows[k] + inflows[k] > hall_cap {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                format!("zero-diagonal marginals infeasible at tile {k}: O_k + D_k exceeds total flow"),
            ));
        }
    }

    let mut a = vec![0.0_f64; l];
    let mut b: Vec<f64> = inflows
        .iter()
        .map(|&dj| if dj > 0.0 { 1.0 } else { 0.0 })
        .collect();

    let compute_row_denoms = |b_cur: &[f64]| -> Vec<f64> {
        (0..l)
            .into_par_iter()
            .map(|i| {
                if outflows[i] <= 0.0 {
                    return 0.0;
                }
                let xi = tile_x[i];
                let yi = tile_y[i];
                let mut denom = 0.0;
                for j in 0..l {
                    let dj = inflows[j];
                    let bj = b_cur[j];
                    if j != i && dj > 0.0 && bj > 0.0 {
                        let bd = bj * dj;
                        let det = gravity_deterrence(
                            mode,
                            xi,
                            yi,
                            tile_x[j],
                            tile_y[j],
                            deterrence_beta,
                            power_law,
                        );
                        let term = bd * det;
                        if term.is_finite() && term > 0.0 {
                            denom += term;
                        }
                    }
                }
                denom
            })
            .collect()
    };

    let compute_col_step = |a_cur: &[f64]| -> Vec<f64> {
        (0..l)
            .into_par_iter()
            .map(|j| {
                if inflows[j] <= 0.0 {
                    return 0.0;
                }
                let xj = tile_x[j];
                let yj = tile_y[j];
                let mut denom = 0.0;
                for i in 0..l {
                    let oi = outflows[i];
                    let ai = a_cur[i];
                    if i != j && oi > 0.0 && ai > 0.0 {
                        let ao = ai * oi;
                        let det = gravity_deterrence(
                            mode,
                            tile_x[i],
                            tile_y[i],
                            xj,
                            yj,
                            deterrence_beta,
                            power_law,
                        );
                        let term = ao * det;
                        if term.is_finite() && term > 0.0 {
                            denom += term;
                        }
                    }
                }
                if denom.is_finite() && denom > 0.0 {
                    1.0 / denom
                } else {
                    0.0
                }
            })
            .collect()
    };

    let mut row_denoms = compute_row_denoms(&b);
    for i in 0..l {
        if outflows[i] > 0.0 {
            let d = row_denoms[i];
            if !d.is_finite() || d <= 0.0 {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    format!("origin tile {i} has zero reachable destination deterrence weight"),
                ));
            }
            a[i] = 1.0 / d;
        }
    }
    b = compute_col_step(&a);
    for j in 0..l {
        if inflows[j] > 0.0 && (!b[j].is_finite() || b[j] <= 0.0) {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                format!("destination tile {j} has zero reachable origin deterrence weight"),
            ));
        }
    }

    for _ in 1..max_iters {
        row_denoms = compute_row_denoms(&b);
        let mut max_row_rel_err = 0.0_f64;
        for i in 0..l {
            if outflows[i] > 0.0 {
                let d = row_denoms[i];
                if !d.is_finite() || d <= 0.0 {
                    return Err(MobilityError::new(
                        ErrorCode::InvalidParameter,
                        format!("Sinkhorn row denominator degenerated at tile {i}"),
                    ));
                }
                let rel = (a[i] * d - 1.0).abs();
                if rel > max_row_rel_err {
                    max_row_rel_err = rel;
                }
            }
        }
        if max_row_rel_err <= tol {
            break;
        }
        for i in 0..l {
            if outflows[i] > 0.0 {
                a[i] = 1.0 / row_denoms[i];
            }
        }
        b = compute_col_step(&a);
        for j in 0..l {
            if inflows[j] > 0.0 && (!b[j].is_finite() || b[j] <= 0.0) {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    format!("Sinkhorn column denominator degenerated at tile {j}"),
                ));
            }
        }
    }

    let rows: Vec<Vec<(usize, usize, f64)>> = (0..l)
        .into_par_iter()
        .map(|i| {
            let oi = outflows[i];
            let ai = a[i];
            if oi <= 0.0 || ai <= 0.0 {
                return Vec::new();
            }
            let ao = ai * oi;
            let xi = tile_x[i];
            let yi = tile_y[i];
            let mut row_out = Vec::new();
            for j in 0..l {
                if j == i || inflows[j] <= 0.0 || b[j] <= 0.0 {
                    continue;
                }
                let bd = b[j] * inflows[j];
                let det = gravity_deterrence(
                    mode,
                    xi,
                    yi,
                    tile_x[j],
                    tile_y[j],
                    deterrence_beta,
                    power_law,
                );
                if det.is_finite() && det > 0.0 {
                    let flow = (ao * bd) * det;
                    if flow.is_finite() && flow >= min_flow {
                        row_out.push((i, j, flow));
                    }
                }
            }
            row_out
        })
        .collect();

    Ok(rows.into_iter().flatten().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skmob::radius_of_gyration_m;

    const SEC_NS: i64 = 1_000_000_000;
    const HOUR_NS: i64 = 3_600 * SEC_NS;
    const DAY_NS: i64 = 24 * HOUR_NS;

    #[test]
    fn k_gyration_verifies_k1_zero_k_ge_s_equality_tie_breaks_and_commuter_ratio() {
        // User 0 (2-returner commuter):
        //   4 visits at Home (0, 0) [loc 1], 4 visits at Work (1000, 0) [loc 2],
        //   1 visit at North (0, 1200) [loc 3], 1 visit at South (0, -1200) [loc 4].
        // User 1 (tie-breaking):
        //   2 visits at loc 50 (0, 0) and 2 visits at loc 10 (300, 400); k=1 picks loc 10 -> 0.0 on exact center.
        // User 2: empty trajectory -> 0.0.
        // User 3: singleton trajectory -> 0.0.
        let offsets = vec![0, 10, 14, 14, 15];
        let x = vec![
            0.0, 0.0, 0.0, 0.0, 1000.0, 1000.0, 1000.0, 1000.0, 0.0, 0.0, // User 0
            0.0, 0.0, 300.0, 300.0, // User 1
            42.0,  // User 3
        ];
        let y = vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1200.0, -1200.0, // User 0
            0.0, 0.0, 400.0, 400.0, // User 1
            24.0,  // User 3
        ];
        let t_ns: Vec<i64> = (0..15).map(|i| i * SEC_NS).collect();
        let loc_ids = vec![
            1, 1, 1, 1, 2, 2, 2, 2, 3, 4, // User 0 (S = 4)
            50, 50, 10, 10, // User 1 (tied counts = 2)
            7,              // User 3
        ];

        // k = 0 must refuse with InvalidParameter.
        let err = k_radius_of_gyration_m(CoordMode::PlanarMetres, &offsets, &x, &y, &loc_ids, 0).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);

        // k = 1 on exact tile centers yields 0.0 for every trajectory.
        let krg1 = k_radius_of_gyration_m(CoordMode::PlanarMetres, &offsets, &x, &y, &loc_ids, 1).unwrap();
        assert_eq!(krg1, vec![0.0, 0.0, 0.0, 0.0]);

        // k = 2 on User 0 selects {1, 2} (8 pings, centroid (500, 0), every distance = 500 m) -> r_g^(2) = 500.0 m.
        // On User 1 selects {10, 50} (centroid (150, 200), distance = 250 m) -> 250.0 m.
        let krg2 = k_radius_of_gyration_m(CoordMode::PlanarMetres, &offsets, &x, &y, &loc_ids, 2).unwrap();
        assert!((krg2[0] - 500.0).abs() < 1e-12);
        assert!((krg2[1] - 250.0).abs() < 1e-12);
        assert_eq!(krg2[2], 0.0);
        assert_eq!(krg2[3], 0.0);

        // k >= S equals total radius_of_gyration_m across all trajectories.
        let buf = TrajectoryBuffer::new(offsets.clone(), x.clone(), y.clone(), t_ns, None, CoordMode::PlanarMetres)
            .unwrap();
        let rg = radius_of_gyration_m(&buf);
        for k_all in [4, 10] {
            let krg_all =
                k_radius_of_gyration_m(CoordMode::PlanarMetres, &offsets, &x, &y, &loc_ids, k_all).unwrap();
            for i in 0..rg.len() {
                assert!((krg_all[i] - rg[i]).abs() < 1e-12);
            }
        }

        // Exact commuter returner ratio r_g^(2) / r_g = 500 / sqrt(528_000).
        let expected_rg0 = 528_000.0_f64.sqrt();
        assert!((rg[0] - expected_rg0).abs() < 1e-12);
        let s2_ratio = krg2[0] / rg[0];
        assert!((s2_ratio - (500.0 / expected_rg0)).abs() < 1e-12);

        // Deterministic tie-break verification with intra-location spread:
        // loc 50 has spread 10 m, loc 10 has spread 30 m; equal visit counts (2 each) -> k=1 must pick loc 10 (30 m).
        let tie_krg = k_radius_of_gyration_m(
            CoordMode::PlanarMetres,
            &[0, 4],
            &[0.0, 20.0, 100.0, 160.0],
            &[0.0, 0.0, 0.0, 0.0],
            &[50, 50, 10, 10],
            1,
        )
        .unwrap();
        assert!((tie_krg[0] - 30.0).abs() < 1e-12);

        // Geodetic Wgs84Ellipsoid parity when k >= S.
        let geo_offsets = vec![0, 4];
        let geo_lon = vec![-73.985, -73.985, -73.955, -73.920];
        let geo_lat = vec![40.748, 40.748, 40.782, 40.730];
        let geo_t = vec![0, SEC_NS, 2 * SEC_NS, 3 * SEC_NS];
        let geo_locs = vec![10, 10, 20, 30];
        let geo_buf = TrajectoryBuffer::new(
            geo_offsets.clone(),
            geo_lon.clone(),
            geo_lat.clone(),
            geo_t,
            None,
            CoordMode::Wgs84Ellipsoid,
        )
        .unwrap();
        let geo_rg = radius_of_gyration_m(&geo_buf);
        let geo_krg3 = k_radius_of_gyration_m(
            CoordMode::Wgs84Ellipsoid,
            &geo_offsets,
            &geo_lon,
            &geo_lat,
            &geo_locs,
            3,
        )
        .unwrap();
        assert!((geo_krg3[0] - geo_rg[0]).abs() < 1e-12);
    }

    #[test]
    fn nighttime_home_wrap_around_fallback_and_max_distance_from_home() {
        // User 0: Work (loc 200 at (3000, 4000)) visited 4 times in daytime [06:00, 21:59];
        //         Home (loc 100 around (10, 20)) visited 3 times in nighttime [22:00, 06:00) -> Home = loc 100, (10, 20).
        //         Max distance from (10, 20) to (3010, 4020) = hypot(3000, 4000) = 5000.0 m.
        // User 1: Zero nighttime pings; tied daytime visits (2 at loc 9, 2 at loc 3) -> fallback picks smallest loc 3.
        // User 2: Empty trajectory -> (-1, NaN, NaN) and max_dist = 0.0.
        // User 3: Pre-1970 negative epoch timestamp at 23:00 UTC (-1 * HOUR_NS) -> nighttime loc 77.
        let offsets = vec![0, 7, 11, 11, 13];
        let x = vec![
            3010.0, 3010.0, 8.0, 12.0, 10.0, 3010.0, 3010.0, // User 0
            500.0, 500.0, 100.0, 100.0, // User 1
            -50.0, 200.0, // User 3
        ];
        let y = vec![
            4020.0, 4020.0, 19.0, 21.0, 20.0, 4020.0, 4020.0, // User 0
            0.0, 0.0, 0.0, 0.0, // User 1
            -25.0, 0.0, // User 3
        ];
        let t_ns = vec![
            21 * HOUR_NS + 3599 * SEC_NS, // 21:59:59 (day)
            6 * HOUR_NS,                  // 06:00:00 (day)
            22 * HOUR_NS,                 // 22:00:00 (night)
            DAY_NS + 15 * 60 * SEC_NS,    // 00:15:00 (night)
            DAY_NS + 5 * HOUR_NS + 3599 * SEC_NS, // 05:59:59 (night)
            DAY_NS + 12 * HOUR_NS,        // 12:00:00 (day)
            DAY_NS + 18 * HOUR_NS,        // 18:00:00 (day)
            10 * HOUR_NS,
            11 * HOUR_NS,
            14 * HOUR_NS,
            15 * HOUR_NS,
            -HOUR_NS,      // 1969-12-31 23:00:00 UTC (night)
            12 * HOUR_NS,  // 1970-01-01 12:00:00 UTC (day)
        ];
        let loc_ids = vec![
            200, 200, 100, 100, 100, 200, 200, // User 0
            9, 9, 3, 3, // User 1
            77, 88, // User 3
        ];

        let homes = home_locations(&offsets, &x, &y, &t_ns, &loc_ids, 22, 6).unwrap();
        assert_eq!(homes[0].0, 100);
        assert!((homes[0].1 - 10.0).abs() < 1e-12);
        assert!((homes[0].2 - 20.0).abs() < 1e-12);

        assert_eq!(homes[1].0, 3);
        assert!((homes[1].1 - 100.0).abs() < 1e-12);
        assert!((homes[1].2 - 0.0).abs() < 1e-12);

        assert_eq!(homes[2].0, -1);
        assert!(homes[2].1.is_nan());
        assert!(homes[2].2.is_nan());

        assert_eq!(homes[3].0, 77);
        assert!((homes[3].1 - (-50.0)).abs() < 1e-12);
        assert!((homes[3].2 - (-25.0)).abs() < 1e-12);

        let max_d = max_distance_from_home_m(
            CoordMode::PlanarMetres,
            &offsets,
            &x,
            &y,
            &t_ns,
            &loc_ids,
            22,
            6,
        )
        .unwrap();
        assert!((max_d[0] - 5000.0).abs() < 1e-12);
        assert!((max_d[1] - 400.0).abs() < 1e-12);
        assert_eq!(max_d[2], 0.0);
        assert!((max_d[3] - 250.0_f64.hypot(25.0)).abs() < 1e-12);

        // Non-wrap-around night window [1, 5) excludes 22:00 and 05:59:59, keeping only 00:15? No, [0, 2) keeps 00:15!
        let homes_non_wrap = home_locations(&offsets, &x, &y, &t_ns, &loc_ids, 0, 2).unwrap();
        assert_eq!(homes_non_wrap[0].0, 100);
        assert!((homes_non_wrap[0].1 - 12.0).abs() < 1e-12);
        assert!((homes_non_wrap[0].2 - 21.0).abs() < 1e-12);

        // Invalid night hours >= 24 must return InvalidParameter.
        assert_eq!(
            home_locations(&offsets, &x, &y, &t_ns, &loc_ids, 24, 6).unwrap_err().code,
            ErrorCode::InvalidParameter
        );
        assert_eq!(
            max_distance_from_home_m(CoordMode::PlanarMetres, &offsets, &x, &y, &t_ns, &loc_ids, 22, 24)
                .unwrap_err()
                .code,
            ErrorCode::InvalidParameter
        );
    }

    #[test]
    fn jump_lengths_and_waiting_times_concatenate_steps_without_boundary_leakage() {
        // Traj 0: empty
        // Traj 1: singleton
        // Traj 2: (0,0)@0s -> (3,4)@2.5s -> (3,14)@10s  [jumps: 5m, 10m; waits: 2.5s, 7.5s]
        // Traj 3: (100,100)@50s -> (108,115)@50.5s      [jump: 17m; wait: 0.5s]
        let buf = TrajectoryBuffer::new(
            vec![0, 0, 1, 4, 6],
            vec![999.0, 0.0, 3.0, 3.0, 100.0, 108.0],
            vec![999.0, 0.0, 4.0, 14.0, 100.0, 115.0],
            vec![
                0,
                0,
                2_500_000_000,
                10_000_000_000,
                50_000_000_000,
                50_500_000_000,
            ],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap();

        let (jumps, waits) = jump_lengths_and_waiting_times(&buf);
        assert_eq!(jumps.len(), 3);
        assert_eq!(waits.len(), 3);
        assert!((jumps[0] - 5.0).abs() < 1e-12);
        assert!((jumps[1] - 10.0).abs() < 1e-12);
        assert!((jumps[2] - 17.0).abs() < 1e-12);
        assert!((waits[0] - 2.5).abs() < 1e-12);
        assert!((waits[1] - 7.5).abs() < 1e-12);
        assert!((waits[2] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn doubly_constrained_sinkhorn_gravity_conserves_row_and_column_marginals() {
        // 5-tile planar layout including an inactive tile (tile 4 has 0 outflow, positive inflow;
        // total outflow = 1000.0, total inflow = 1000.0).
        let tile_x = [0.0, 2_500.0, 6_000.0, 1_500.0, 4_000.0];
        let tile_y = [0.0, 1_000.0, -2_000.0, 5_000.0, 3_500.0];
        let outflows = [320.0, 280.0, 250.0, 150.0, 0.0];
        let inflows = [180.0, 240.0, 210.0, 170.0, 200.0];
        let tol = 1e-11;

        for (power_law, beta) in [(true, 1.6), (false, 0.25)] {
            let flows = gravity_flows_doubly_constrained(
                CoordMode::PlanarMetres,
                &tile_x,
                &tile_y,
                &outflows,
                &inflows,
                beta,
                power_law,
                500,
                tol,
                0.0,
            )
            .unwrap();

            let mut row_sums = [0.0_f64; 5];
            let mut col_sums = [0.0_f64; 5];
            for &(i, j, f) in &flows {
                assert_ne!(i, j, "zero-diagonal constraint violated");
                assert!(f.is_finite() && f > 0.0);
                row_sums[i] += f;
                col_sums[j] += f;
            }
            for k in 0..5 {
                let row_bound = tol * outflows[k].max(1.0);
                let col_bound = tol * inflows[k].max(1.0);
                assert!(
                    (row_sums[k] - outflows[k]).abs() <= row_bound,
                    "row {k} sum {} != {} (power_law={power_law})",
                    row_sums[k],
                    outflows[k]
                );
                assert!(
                    (col_sums[k] - inflows[k]).abs() <= col_bound,
                    "col {k} sum {} != {} (power_law={power_law})",
                    col_sums[k],
                    inflows[k]
                );
            }
        }

        // Geodetic Wgs84Ellipsoid 4-city Sinkhorn marginal conservation + min_flow threshold check.
        let lon = [-74.0060, -73.9442, -73.8648, -74.0776];
        let lat = [40.7128, 40.6782, 40.8448, 40.7282];
        let city_o = [400.0, 300.0, 200.0, 100.0];
        let city_d = [250.0, 350.0, 150.0, 250.0];
        let geo_flows = gravity_flows_doubly_constrained(
            CoordMode::Wgs84Ellipsoid,
            &lon,
            &lat,
            &city_o,
            &city_d,
            1.2,
            true,
            500,
            1e-11,
            0.0,
        )
        .unwrap();
        assert_eq!(geo_flows.len(), 12);
        let mut g_row = [0.0_f64; 4];
        let mut g_col = [0.0_f64; 4];
        for &(i, j, f) in &geo_flows {
            assert_ne!(i, j);
            g_row[i] += f;
            g_col[j] += f;
        }
        for k in 0..4 {
            assert!((g_row[k] - city_o[k]).abs() <= 1e-11 * city_o[k]);
            assert!((g_col[k] - city_d[k]).abs() <= 1e-11 * city_d[k]);
        }

        let filtered = gravity_flows_doubly_constrained(
            CoordMode::Wgs84Ellipsoid,
            &lon,
            &lat,
            &city_o,
            &city_d,
            1.2,
            true,
            500,
            1e-11,
            80.0,
        )
        .unwrap();
        assert!(filtered.iter().all(|&(_, _, f)| f >= 80.0));
        assert!(filtered.len() < geo_flows.len());

        // Validation guards: sum(O) <= 0, unbalanced sums, max_iters == 0, tol <= 0, Hall violation.
        assert_eq!(
            gravity_flows_doubly_constrained(
                CoordMode::PlanarMetres,
                &[0.0, 1000.0],
                &[0.0, 0.0],
                &[0.0, 0.0],
                &[0.0, 0.0],
                1.0,
                true,
                100,
                1e-8,
                0.0,
            )
            .unwrap_err()
            .code,
            ErrorCode::InvalidParameter
        );
        assert_eq!(
            gravity_flows_doubly_constrained(
                CoordMode::PlanarMetres,
                &[0.0, 1000.0],
                &[0.0, 0.0],
                &[100.0, 100.0],
                &[100.0, 100.001],
                1.0,
                true,
                100,
                1e-8,
                0.0,
            )
            .unwrap_err()
            .code,
            ErrorCode::InvalidParameter
        );
        assert_eq!(
            gravity_flows_doubly_constrained(
                CoordMode::PlanarMetres,
                &[0.0, 1000.0],
                &[0.0, 0.0],
                &[100.0, 100.0],
                &[100.0, 100.0],
                1.0,
                true,
                0,
                1e-8,
                0.0,
            )
            .unwrap_err()
            .code,
            ErrorCode::InvalidParameter
        );
        assert_eq!(
            gravity_flows_doubly_constrained(
                CoordMode::PlanarMetres,
                &[0.0, 1000.0],
                &[0.0, 0.0],
                &[100.0, 100.0],
                &[100.0, 100.0],
                1.0,
                true,
                10,
                0.0,
                0.0,
            )
            .unwrap_err()
            .code,
            ErrorCode::InvalidParameter
        );
        // Zero-diagonal Hall violation: O_0 + D_0 = 160 > 100.
        assert_eq!(
            gravity_flows_doubly_constrained(
                CoordMode::PlanarMetres,
                &[0.0, 1000.0],
                &[0.0, 0.0],
                &[80.0, 20.0],
                &[80.0, 20.0],
                1.0,
                true,
                100,
                1e-8,
                0.0,
            )
            .unwrap_err()
            .code,
            ErrorCode::InvalidParameter
        );
    }
}
