// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Individual and collective human mobility measures and spatial flow models (`scikit-mobility` authority).

use crate::buffer::TrajectoryBuffer;
use crate::error::{ErrorCode, MobilityError, Result};
use crate::geodesy::{distance_m, CoordMode};
use rayon::prelude::*;
use std::collections::HashMap;

/// Compute the RMS radius of gyration (in metres) around each trajectory's center of mass;
/// empty or 1-point trajectories yield `0.0`.
pub fn radius_of_gyration_m(buf: &TrajectoryBuffer) -> Vec<f64> {
    let mode = buf.coord_mode();
    (0..buf.num_trajectories())
        .into_par_iter()
        .map(|ti| {
            let s = buf.trajectory(ti);
            let n = s.len();
            if n <= 1 {
                return 0.0;
            }
            let cx = s.x.iter().sum::<f64>() / n as f64;
            let cy = s.y.iter().sum::<f64>() / n as f64;
            let sum_sq: f64 = (0..n)
                .map(|i| {
                    let d = distance_m(mode, s.x[i], s.y[i], cx, cy);
                    d * d
                })
                .sum();
            (sum_sq / n as f64).sqrt()
        })
        .collect()
}

/// Random entropy `log2(N_distinct)` and temporal-uncorrelated Shannon entropy `-sum(p_i log2 p_i)`
/// over discrete location IDs segmented by `seq_offsets`.
pub fn location_entropies(seq_offsets: &[i64], loc_ids: &[i64]) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    if seq_offsets.is_empty() || seq_offsets[0] != 0 {
        return Err(MobilityError::new(
            ErrorCode::EmptyOffsets,
            "seq_offsets must start with 0",
        ));
    }
    for w in seq_offsets.windows(2) {
        if w[1] < w[0] {
            return Err(MobilityError::new(
                ErrorCode::NonMonotonicOffsets,
                "seq_offsets must be monotonic",
            ));
        }
    }
    if *seq_offsets.last().unwrap() as usize != loc_ids.len() {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            "seq_offsets end must equal loc_ids length",
        ));
    }

    let m = seq_offsets.len() - 1;
    let triples: Vec<(f64, f64, f64)> = (0..m)
        .into_par_iter()
        .map(|u| {
            let seq = &loc_ids[seq_offsets[u] as usize..seq_offsets[u + 1] as usize];
            let n = seq.len();
            if n <= 1 {
                return (0.0, 0.0, 0.0);
            }
            let mut counts: HashMap<i64, usize> = HashMap::new();
            for &loc in seq {
                *counts.entry(loc).or_insert(0) += 1;
            }
            let r_ent = (counts.len() as f64).log2();
            let inv_n = 1.0 / n as f64;
            let unc_ent: f64 = counts
                .values()
                .map(|&c| {
                    let p = c as f64 * inv_n;
                    -p * p.log2()
                })
                .sum();
            let real_ent = lempel_ziv_entropy(seq);
            (r_ent, unc_ent, real_ent)
        })
        .collect();

    let mut rand_e = Vec::with_capacity(m);
    let mut unc_e = Vec::with_capacity(m);
    let mut real_e = Vec::with_capacity(m);
    for (r, u, rl) in triples {
        rand_e.push(r);
        unc_e.push(u);
        real_e.push(rl);
    }
    Ok((rand_e, unc_e, real_e))
}

/// Kontoyiannis / Song-Qu-Blumm-Barabási Lempel-Ziv estimator of real mobility entropy in bits:
/// `(n * log2(n)) / sum_lambda`, matching the `log2` bit unit of `random_entropy`, `uncorrelated_entropy`,
/// and `scikit-mobility.measures.individual.real_entropy` (while avoiding upstream `skmob==1.3.1` boundary truncation).
fn lempel_ziv_entropy(seq: &[i64]) -> f64 {
    let n = seq.len();
    if n <= 1 {
        return 0.0;
    }
    let mut sum_lambda = 1usize;
    for i in 1..n {
        let max_k = n - i;
        let mut best_match = 0usize;
        for j in 0..i {
            let mut k = 0usize;
            while k < max_k && j + k < i && seq[j + k] == seq[i + k] {
                k += 1;
            }
            if k > best_match {
                best_match = k;
            }
        }
        sum_lambda += best_match + 1;
    }
    (n as f64 * (n as f64).log2()) / sum_lambda as f64
}

/// Radiation collective migration flow matrix (Simini et al., 2012) computed in parallel per origin tile
/// without materializing an `O(L^2)` intermediate distance matrix.
///
/// Equidistant destinations share shell mass `M_tie = sum_{d(i,q)==d(i,j)} m_q` so total outflow telescopes
/// to `outflows[i]` (`T_ij = outflows[i] / (1 - m_i / M) * (m_i * m_j) / ((m_i + s_ij) * (m_i + M_tie + s_ij))`).
pub fn radiation_flows(
    mode: CoordMode,
    tile_x: &[f64],
    tile_y: &[f64],
    relevance: &[f64],
    outflows: &[f64],
    min_flow: f64,
) -> Result<Vec<(usize, usize, f64)>> {
    let l = tile_x.len();
    if tile_y.len() != l || relevance.len() != l || outflows.len() != l {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            "tile_x, tile_y, relevance, and outflows must have identical length",
        ));
    }
    let total_mass: f64 = relevance.iter().sum();
    if total_mass <= 0.0 || relevance.iter().any(|&m| !m.is_finite() || m < 0.0) {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "relevance values must be finite, non-negative, and have positive sum",
        ));
    }

    let rows: Vec<Vec<(usize, usize, f64)>> = (0..l)
        .into_par_iter()
        .map(|i| {
            let m_i = relevance[i];
            let o_i = outflows[i];
            if m_i <= 0.0 || o_i <= 0.0 || m_i >= total_mass {
                return Vec::new();
            }
            let norm = o_i / (1.0 - m_i / total_mass);
            let mut neighbors: Vec<(f64, usize)> = (0..l)
                .filter(|&j| j != i && relevance[j] > 0.0)
                .map(|j| (distance_m(mode, tile_x[i], tile_y[i], tile_x[j], tile_y[j]), j))
                .collect();
            neighbors.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut out = Vec::new();
            let mut running_s = 0.0_f64;
            let mut k = 0usize;
            while k < neighbors.len() {
                let d_cur = neighbors[k].0;
                let mut tie_end = k + 1;
                while tie_end < neighbors.len() && neighbors[tie_end].0 == d_cur {
                    tie_end += 1;
                }
                let s_ij = running_s;
                let tie_mass: f64 = neighbors[k..tie_end].iter().map(|&(_, j)| relevance[j]).sum();
                let denom = (m_i + s_ij) * (m_i + tie_mass + s_ij);
                if denom > 0.0 {
                    for &(_, j) in &neighbors[k..tie_end] {
                        let m_j = relevance[j];
                        let flow = norm * (m_i * m_j) / denom;
                        if flow >= min_flow {
                            out.push((i, j, flow));
                        }
                    }
                }
                running_s += tie_mass;
                k = tie_end;
            }
            out
        })
        .collect();

    Ok(rows.into_iter().flatten().collect())
}

/// Singly-constrained Gravity model (`T_ij = outflows[i] * (m_j^dest_exp * f(d_ij)) / sum_{k != i} (m_k^dest_exp * f(d_ik))`)
/// using power-law deterrence `d_ij^(-beta)` for `power_law = true` or exponential `exp(-beta * d_ij)` otherwise.
#[allow(clippy::too_many_arguments)]
pub fn gravity_flows_singly_constrained(
    mode: CoordMode,
    tile_x: &[f64],
    tile_y: &[f64],
    relevance: &[f64],
    outflows: &[f64],
    dest_exp: f64,
    deterrence_beta: f64,
    power_law: bool,
    min_flow: f64,
) -> Result<Vec<(usize, usize, f64)>> {
    let l = tile_x.len();
    if tile_y.len() != l || relevance.len() != l || outflows.len() != l {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            "tile_x, tile_y, relevance, and outflows must have identical length",
        ));
    }

    let rows: Vec<Vec<(usize, usize, f64)>> = (0..l)
        .into_par_iter()
        .map(|i| {
            let o_i = outflows[i];
            if o_i <= 0.0 {
                return Vec::new();
            }
            let mut weights: Vec<(usize, f64)> = Vec::with_capacity(l.saturating_sub(1));
            let mut sum_w = 0.0;
            for j in 0..l {
                if j == i || relevance[j] <= 0.0 {
                    continue;
                }
                let d_km = (distance_m(mode, tile_x[i], tile_y[i], tile_x[j], tile_y[j]) * 1e-3).max(1e-6);
                let det = if power_law {
                    d_km.powf(-deterrence_beta)
                } else {
                    (-deterrence_beta * d_km).exp()
                };
                let w = relevance[j].powf(dest_exp) * det;
                if w.is_finite() && w > 0.0 {
                    sum_w += w;
                    weights.push((j, w));
                }
            }
            if sum_w <= 0.0 {
                return Vec::new();
            }
            weights
                .into_iter()
                .filter_map(|(j, w)| {
                    let flow = o_i * (w / sum_w);
                    (flow >= min_flow).then_some((i, j, flow))
                })
                .collect()
        })
        .collect();

    Ok(rows.into_iter().flatten().collect())
}
