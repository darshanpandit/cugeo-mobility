// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Counter-based Philox-4x32-10 RNG and parallel Exploration and Preferential Return (Density-EPR) synthesis.
//!
//! Reference authority: `scikit-mobility` (`DensityEPR` / `SpatialEPR`, Song et al. 2010, Pappalardo et al. 2015).
//! Counter layout `counter = [step_lo, step_hi, agent_lo, stream + agent_hi]`, `key = [seed_lo, seed_hi]`
//! matches `epr_philox_simulate_f64` in `cugeo-mobility-cuda` so host and device trajectories share stateless streams.

use crate::buffer::TrajectoryBuffer;
use crate::error::{ErrorCode, MobilityError, Result};
use crate::geodesy::{distance_m, CoordMode};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const PHILOX_M4X32_0: u32 = 0xD251_1F53;
const PHILOX_M4X32_1: u32 = 0xCD9E_8D57;
const PHILOX_W32_0: u32 = 0x9E37_79B9;
const PHILOX_W32_1: u32 = 0xBB67_AE85;

/// Evaluate the 10-round Philox-4x32 counter bijection (Salmon et al., SC11 / Random123).
#[inline]
pub fn philox4x32_10(mut counter: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let p0 = (PHILOX_M4X32_0 as u64) * (counter[0] as u64);
        let p1 = (PHILOX_M4X32_1 as u64) * (counter[2] as u64);
        let hi0 = (p0 >> 32) as u32;
        let lo0 = p0 as u32;
        let hi1 = (p1 >> 32) as u32;
        let lo1 = p1 as u32;

        counter = [
            hi1 ^ counter[1] ^ key[0],
            lo1,
            hi0 ^ counter[3] ^ key[1],
            lo0,
        ];
        key[0] = key[0].wrapping_add(PHILOX_W32_0);
        key[1] = key[1].wrapping_add(PHILOX_W32_1);
    }
    counter
}

/// Map 64 random bits onto an open-interval `(0.0, 1.0)` binary64 value with 53-bit odd-mantissa resolution.
#[inline]
pub fn philox_u64_to_unit_f64(bits: u64) -> f64 {
    // Odd significand in [1, 2^53 - 1] multiplied by exact 2^-53 stays strictly inside (0.0, 1.0) without rounding.
    const INV_TWO_POW_53: f64 = 1.0 / 9_007_199_254_740_992.0;
    (((bits >> 11) | 1) as f64) * INV_TWO_POW_53
}

/// Stateless pair of independent `(0.0, 1.0)` uniforms for `(seed, agent_id, step, stream)`.
#[inline]
pub fn philox_pair_f64(seed: u64, agent_id: u64, step: u64, stream: u32) -> (f64, f64) {
    let ctr = [
        step as u32,
        (step >> 32) as u32,
        agent_id as u32,
        stream.wrapping_add((agent_id >> 32) as u32),
    ];
    let key = [seed as u32, (seed >> 32) as u32];
    let out = philox4x32_10(ctr, key);
    let w0 = ((out[1] as u64) << 32) | (out[0] as u64);
    let w1 = ((out[3] as u64) << 32) | (out[2] as u64);
    (philox_u64_to_unit_f64(w0), philox_u64_to_unit_f64(w1))
}

/// Parameters governing Density-EPR / Spatial-EPR individual trajectory synthesis.
///
/// - `rho`: exploration propensity in `(0, 1]`; `P_new(S) = min(1, rho * S^(-gamma))`.
/// - `gamma`: exploration decay exponent (`> 0`).
/// - `beta`: truncated Pareto waiting-time tail exponent (`> 0`), `P(dt) ~ dt^(-1 - beta)`.
/// - `tau_min_s`: minimum dwell time in seconds (`> 0`).
/// - `max_wait_s`: maximum dwell time truncation in seconds (`>= tau_min_s`).
/// - `spatial_exp`: exploration distance-decay exponent (`>= 0`), weighting unvisited tile `j` by `relevance[j] * d(i, j)^(-spatial_exp)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EprParams {
    pub rho: f64,
    pub gamma: f64,
    pub beta: f64,
    pub tau_min_s: f64,
    pub max_wait_s: f64,
    pub spatial_exp: f64,
}

impl Default for EprParams {
    fn default() -> Self {
        Self {
            rho: 0.6,
            gamma: 0.21,
            beta: 0.8,
            tau_min_s: 1_200.0,
            max_wait_s: 86_400.0,
            spatial_exp: 2.0,
        }
    }
}

impl EprParams {
    /// Validate mathematical domain constraints; rejects violations with `ErrorCode::InvalidParameter`.
    pub fn validate(&self) -> Result<()> {
        if !self.rho.is_finite() || self.rho <= 0.0 || self.rho > 1.0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "EprParams.rho must be finite and in (0.0, 1.0]",
            ));
        }
        if !self.gamma.is_finite() || self.gamma <= 0.0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "EprParams.gamma must be finite and > 0.0",
            ));
        }
        if !self.beta.is_finite() || self.beta <= 0.0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "EprParams.beta must be finite and > 0.0",
            ));
        }
        if !self.tau_min_s.is_finite() || self.tau_min_s <= 0.0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "EprParams.tau_min_s must be finite and > 0.0",
            ));
        }
        if !self.max_wait_s.is_finite() || self.max_wait_s < self.tau_min_s {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "EprParams.max_wait_s must be finite and >= tau_min_s",
            ));
        }
        if !self.spatial_exp.is_finite() || self.spatial_exp < 0.0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "EprParams.spatial_exp must be finite and >= 0.0",
            ));
        }
        Ok(())
    }
}

#[inline]
fn sample_truncated_pareto_s(u: f64, beta: f64, tau_min_s: f64, max_wait_s: f64) -> f64 {
    if max_wait_s <= tau_min_s {
        return tau_min_s;
    }
    let ratio_pow = (max_wait_s / tau_min_s).powf(-beta);
    let base = 1.0 - u * (1.0 - ratio_pow);
    (tau_min_s * base.powf(-1.0 / beta)).clamp(tau_min_s, max_wait_s)
}

/// Synthesize `num_agents` independent Density-EPR trajectories over `(tile_x, tile_y, relevance)` across `[t_start_ns, t_end_ns]`.
///
/// Each agent starts at `t_start_ns` on a tile drawn proportional to `relevance`, then iterates truncated
/// Pareto dwell times and Exploration (`P_new = min(1, rho * S^(-gamma))`) vs Preferential Return steps
/// until the next arrival would exceed `t_end_ns`. Deterministic across thread counts for fixed `seed`.
///
/// Errors:
/// - `ErrorCode::LengthMismatch` if `tile_x`, `tile_y`, and `relevance` differ in length.
/// - `ErrorCode::NonFiniteCoordinate` or `ErrorCode::OutOfDomainGeodetic` on invalid tile coordinates.
/// - `ErrorCode::InvalidParameter` on invalid `EprParams`, `t_end_ns < t_start_ns`, empty tiles, or non-positive relevance mass.
#[allow(clippy::too_many_arguments)]
pub fn generate_epr_trajectories(
    mode: CoordMode,
    tile_x: &[f64],
    tile_y: &[f64],
    relevance: &[f64],
    num_agents: usize,
    t_start_ns: i64,
    t_end_ns: i64,
    params: &EprParams,
    seed: u64,
) -> Result<TrajectoryBuffer> {
    params.validate()?;
    if t_end_ns < t_start_ns {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "t_end_ns must be >= t_start_ns",
        ));
    }

    let l = tile_x.len();
    if tile_y.len() != l || relevance.len() != l {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            "tile_x, tile_y, and relevance must have identical length",
        ));
    }
    if l == 0 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "tessellation must contain at least one tile",
        ));
    }

    let check_lat = matches!(mode, CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid);
    for i in 0..l {
        if !tile_x[i].is_finite() || !tile_y[i].is_finite() {
            return Err(MobilityError::new(
                ErrorCode::NonFiniteCoordinate,
                format!("non-finite tile coordinate at index {i}"),
            ));
        }
        if check_lat && !(-90.0..=90.0).contains(&tile_y[i]) {
            return Err(MobilityError::new(
                ErrorCode::OutOfDomainGeodetic,
                format!("tile latitude {} outside [-90, 90] at index {i}", tile_y[i]),
            ));
        }
    }

    let mut rel_cum = Vec::with_capacity(l);
    let mut total_mass = 0.0_f64;
    let mut num_valid_tiles = 0usize;
    let mut last_valid_tile = 0usize;
    for (i, &m) in relevance.iter().enumerate() {
        if !m.is_finite() || m < 0.0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "relevance values must be finite and non-negative",
            ));
        }
        if m > 0.0 {
            num_valid_tiles += 1;
            last_valid_tile = i;
        }
        total_mass += m;
        rel_cum.push(total_mass);
    }
    if total_mass <= 0.0 || num_valid_tiles == 0 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "relevance sum must be strictly positive",
        ));
    }

    if num_agents == 0 {
        return TrajectoryBuffer::new(vec![0], vec![], vec![], vec![], Some(vec![]), mode);
    }

    let bitset_words = l.div_ceil(64);
    let tracks: Vec<(Vec<usize>, Vec<i64>)> = (0..num_agents)
        .into_par_iter()
        .map(|agent_idx| {
            let agent_id = agent_idx as u64;
            let mut visited_bits = vec![0_u64; bitset_words];
            let mut hist_tiles = Vec::new();
            let mut hist_t = Vec::new();

            let (u_init, _) = philox_pair_f64(seed, agent_id, 0, 0);
            let init_thresh = u_init * total_mass;
            let mut cur = rel_cum.partition_point(|&c| c <= init_thresh);
            if cur >= l || relevance[cur] <= 0.0 {
                cur = last_valid_tile;
            }

            visited_bits[cur >> 6] |= 1_u64 << (cur & 63);
            let mut s_distinct = 1usize;
            let mut t_cur = t_start_ns;
            hist_tiles.push(cur);
            hist_t.push(t_cur);

            let mut step = 1_u64;
            loop {
                let (u_wait, u_mode) = philox_pair_f64(seed, agent_id, step, 0);
                let dt_s = sample_truncated_pareto_s(
                    u_wait,
                    params.beta,
                    params.tau_min_s,
                    params.max_wait_s,
                );
                let rem_ns = t_end_ns.abs_diff(t_cur);
                let dt_ns_f = dt_s * 1.0e9 + 0.5;
                // Guard u64 cast against >= 2^64 overflow when max_wait_s is huge.
                const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0;
                if !dt_ns_f.is_finite() || dt_ns_f >= TWO_POW_64 {
                    break;
                }
                let dt_ns = (dt_ns_f as u64).max(1);
                if dt_ns > rem_ns {
                    break;
                }
                t_cur = t_cur.wrapping_add_unsigned(dt_ns);

                let (u_dest, _) = philox_pair_f64(seed, agent_id, step, 1);
                let p_new = (params.rho * (s_distinct as f64).powf(-params.gamma)).min(1.0);
                let explore = (s_distinct < num_valid_tiles) && (u_mode < p_new);

                let next_tile = if explore {
                    let mut sum_w = 0.0_f64;
                    let mut fallback_j = cur;
                    let cx = tile_x[cur];
                    let cy = tile_y[cur];
                    for j in 0..l {
                        if relevance[j] <= 0.0
                            || ((visited_bits[j >> 6] >> (j & 63)) & 1_u64) != 0
                        {
                            continue;
                        }
                        let mut w = relevance[j];
                        if params.spatial_exp > 0.0 {
                            let d_m = distance_m(mode, cx, cy, tile_x[j], tile_y[j]).max(1.0e-3);
                            w *= d_m.powf(-params.spatial_exp);
                        }
                        if w.is_finite() && w > 0.0 {
                            sum_w += w;
                            fallback_j = j;
                        }
                    }

                    if sum_w > 0.0 {
                        let thresh = u_dest * sum_w;
                        let mut cum = 0.0_f64;
                        let mut chosen = fallback_j;
                        for j in 0..l {
                            if relevance[j] <= 0.0
                                || ((visited_bits[j >> 6] >> (j & 63)) & 1_u64) != 0
                            {
                                continue;
                            }
                            let mut w = relevance[j];
                            if params.spatial_exp > 0.0 {
                                let d_m =
                                    distance_m(mode, cx, cy, tile_x[j], tile_y[j]).max(1.0e-3);
                                w *= d_m.powf(-params.spatial_exp);
                            }
                            if w.is_finite() && w > 0.0 {
                                cum += w;
                                if cum > thresh {
                                    chosen = j;
                                    break;
                                }
                            }
                        }
                        visited_bits[chosen >> 6] |= 1_u64 << (chosen & 63);
                        s_distinct += 1;
                        chosen
                    } else {
                        cur
                    }
                } else if s_distinct <= 1 {
                    cur
                } else {
                    let non_cur = hist_tiles.iter().filter(|&&tid| tid != cur).count();
                    if non_cur == 0 {
                        cur
                    } else {
                        let target = ((u_dest * non_cur as f64) as usize).min(non_cur - 1);
                        hist_tiles
                            .iter()
                            .copied()
                            .filter(|&tid| tid != cur)
                            .nth(target)
                            .unwrap_or(cur)
                    }
                };

                cur = next_tile;
                hist_tiles.push(cur);
                hist_t.push(t_cur);
                step += 1;
            }

            (hist_tiles, hist_t)
        })
        .collect();

    let total_pts: usize = tracks.iter().map(|(tiles, _)| tiles.len()).sum();
    let mut offsets = Vec::with_capacity(num_agents + 1);
    offsets.push(0_i64);
    let mut out_x = Vec::with_capacity(total_pts);
    let mut out_y = Vec::with_capacity(total_pts);
    let mut out_t = Vec::with_capacity(total_pts);

    for (tiles, ts) in tracks {
        for &tid in &tiles {
            out_x.push(tile_x[tid]);
            out_y.push(tile_y[tid]);
        }
        out_t.extend_from_slice(&ts);
        offsets.push(out_x.len() as i64);
    }

    let traj_ids: Vec<i64> = (0..num_agents as i64).collect();
    TrajectoryBuffer::new(offsets, out_x, out_y, out_t, Some(traj_ids), mode)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RefusalClass;
    use std::collections::{HashMap, HashSet};

    #[test]
    fn philox4x32_10_matches_random123_kat_and_unit_bounds() {
        // Published Salmon et al. (SC11) Random123 known-answer vectors for philox4x32_R<10>.
        assert_eq!(
            philox4x32_10([0, 0, 0, 0], [0, 0]),
            [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
        );
        assert_eq!(
            philox4x32_10([0xffff_ffff; 4], [0xffff_ffff; 2]),
            [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]
        );

        // Open-interval (0, 1) exactness on boundary bit patterns.
        let u_lo = philox_u64_to_unit_f64(0);
        let u_hi = philox_u64_to_unit_f64(u64::MAX);
        assert!(u_lo > 0.0 && u_lo < 1.0);
        assert!(u_hi > 0.0 && u_hi < 1.0);
        assert!(u_lo < u_hi);

        let (a0, a1) = philox_pair_f64(12345, 7, 42, 0);
        let (b0, b1) = philox_pair_f64(12345, 7, 42, 0);
        let (c0, _) = philox_pair_f64(12345, 7, 43, 0);
        assert_eq!((a0, a1), (b0, b1));
        assert_ne!(a0, c0);
    }

    #[test]
    fn epr_validation_rejects_invalid_parameters_and_domains_by_code() {
        let x = [0.0, 1000.0];
        let y = [0.0, 1000.0];
        let rel = [10.0, 20.0];
        let base = EprParams::default();

        let bad_cases = [
            EprParams { rho: 0.0, ..base },
            EprParams { rho: 1.01, ..base },
            EprParams { rho: f64::NAN, ..base },
            EprParams { gamma: 0.0, ..base },
            EprParams { gamma: -0.5, ..base },
            EprParams { beta: 0.0, ..base },
            EprParams { tau_min_s: 0.0, ..base },
            EprParams { max_wait_s: 100.0, tau_min_s: 200.0, ..base },
            EprParams { spatial_exp: -0.1, ..base },
        ];
        for bad in &bad_cases {
            let err = generate_epr_trajectories(
                CoordMode::PlanarMetres,
                &x,
                &y,
                &rel,
                4,
                0,
                10_000_000_000,
                bad,
                1,
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidParameter);
            assert_eq!(err.refusal_class, RefusalClass::InvalidInput);
        }

        // Reversed simulation window.
        let err = generate_epr_trajectories(
            CoordMode::PlanarMetres,
            &x,
            &y,
            &rel,
            4,
            100,
            50,
            &base,
            1,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);

        // Zero total relevance mass and negative relevance.
        let err = generate_epr_trajectories(
            CoordMode::PlanarMetres,
            &x,
            &y,
            &[0.0, 0.0],
            4,
            0,
            1000,
            &base,
            1,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);

        let err = generate_epr_trajectories(
            CoordMode::PlanarMetres,
            &x,
            &y,
            &[-1.0, 5.0],
            4,
            0,
            1000,
            &base,
            1,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);

        // Slice length mismatch.
        let err = generate_epr_trajectories(
            CoordMode::PlanarMetres,
            &x,
            &[0.0],
            &rel,
            4,
            0,
            1000,
            &base,
            1,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::LengthMismatch);

        // Out-of-domain WGS84 latitude.
        let err = generate_epr_trajectories(
            CoordMode::Wgs84Sphere,
            &[0.0, 1.0],
            &[0.0, 92.0],
            &rel,
            4,
            0,
            1000,
            &base,
            1,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::OutOfDomainGeodetic);
    }

    #[test]
    fn epr_visitation_scaling_and_preferential_return_follow_theory() {
        // Tier: merge (256 tiles on a 16x16 grid, 128 agents, fixed dwell = 60s so every agent takes exact step count n = 101).
        let mut tx = Vec::with_capacity(256);
        let mut ty = Vec::with_capacity(256);
        let mut rel = Vec::with_capacity(256);
        for gx in 0..16 {
            for gy in 0..16 {
                tx.push(gx as f64 * 500.0);
                ty.push(gy as f64 * 500.0);
                rel.push(1.0 + ((gx + gy) % 5) as f64);
            }
        }

        let sec = 1_000_000_000_i64;
        let t_end = 100 * 60 * sec;

        // Low gamma (0.20 -> S(n) ~ n^(1/1.20) = n^0.83) vs high gamma (1.50 -> S(n) ~ n^(1/2.50) = n^0.40).
        let low_gamma = EprParams {
            rho: 0.6,
            gamma: 0.20,
            beta: 0.8,
            tau_min_s: 60.0,
            max_wait_s: 60.0,
            spatial_exp: 1.5,
        };
        let high_gamma = EprParams {
            gamma: 1.50,
            ..low_gamma
        };

        let buf_low = generate_epr_trajectories(
            CoordMode::PlanarMetres,
            &tx,
            &ty,
            &rel,
            128,
            0,
            t_end,
            &low_gamma,
            2026,
        )
        .unwrap();
        let buf_high = generate_epr_trajectories(
            CoordMode::PlanarMetres,
            &tx,
            &ty,
            &rel,
            128,
            0,
            t_end,
            &high_gamma,
            2026,
        )
        .unwrap();

        let mean_distinct = |buf: &TrajectoryBuffer| -> f64 {
            let mut sum_s = 0usize;
            for a in 0..buf.num_trajectories() {
                let sl = buf.trajectory(a);
                assert_eq!(sl.len(), 101);
                let uniq: HashSet<(u64, u64)> = (0..sl.len())
                    .map(|i| (sl.x[i].to_bits(), sl.y[i].to_bits()))
                    .collect();
                sum_s += uniq.len();
            }
            sum_s as f64 / buf.num_trajectories() as f64
        };

        let s_low = mean_distinct(&buf_low);
        let s_high = mean_distinct(&buf_high);
        // Sublinear growth (1 < S(n) < n) and strong monotonic separation with gamma.
        assert!(s_low > 15.0 && s_low < 80.0, "unexpected low-gamma S(n)={s_low}");
        assert!(s_high > 2.5 && s_high < 12.0, "unexpected high-gamma S(n)={s_high}");
        assert!(s_low > 2.5 * s_high);

        // Verify preferential return concentrates visits heavily onto top-2 locations under high_gamma.
        let mut top2_share_sum = 0.0;
        for a in 0..buf_high.num_trajectories() {
            let sl = buf_high.trajectory(a);
            let mut counts: HashMap<(u64, u64), usize> = HashMap::new();
            for i in 0..sl.len() {
                *counts.entry((sl.x[i].to_bits(), sl.y[i].to_bits())).or_insert(0) += 1;
            }
            let mut freqs: Vec<usize> = counts.into_values().collect();
            freqs.sort_unstable_by(|a, b| b.cmp(a));
            let top2: usize = freqs.iter().take(2).sum();
            top2_share_sum += top2 as f64 / sl.len() as f64;
        }
        let mean_top2_share = top2_share_sum / buf_high.num_trajectories() as f64;
        assert!(
            mean_top2_share > 0.45,
            "preferential return should concentrate visits in top-2 locations, got {mean_top2_share}"
        );
    }

    #[test]
    fn epr_determinism_spatial_decay_and_edge_shapes() {
        // Empty agent count returns valid empty CSR buffer.
        let empty = generate_epr_trajectories(
            CoordMode::Wgs84Sphere,
            &[-73.98, -73.97],
            &[40.75, 40.76],
            &[1.0, 2.0],
            0,
            0,
            3_600_000_000_000,
            &EprParams::default(),
            99,
        )
        .unwrap();
        assert_eq!(empty.num_trajectories(), 0);
        assert_eq!(empty.num_points(), 0);
        assert_eq!(empty.traj_offsets(), &[0]);

        // Zero-duration window [t, t] produces exactly 1 initial ping per agent at t.
        let instant = generate_epr_trajectories(
            CoordMode::Wgs84Sphere,
            &[-73.98, -73.97],
            &[40.75, 40.76],
            &[1.0, 2.0],
            8,
            5_000_000_000,
            5_000_000_000,
            &EprParams::default(),
            99,
        )
        .unwrap();
        assert_eq!(instant.num_trajectories(), 8);
        assert_eq!(instant.num_points(), 8);
        assert!(instant.t_ns().iter().all(|&t| t == 5_000_000_000));

        // Exact repeatability across parallel invocations and sensitivity to seed.
        let tx: Vec<f64> = (0..20).map(|i| -74.0 + i as f64 * 0.01).collect();
        let ty: Vec<f64> = (0..20).map(|i| 40.7 + i as f64 * 0.01).collect();
        let rel: Vec<f64> = (0..20).map(|i| (i + 1) as f64 * 10.0).collect();
        let params = EprParams {
            rho: 0.7,
            gamma: 0.3,
            beta: 0.9,
            tau_min_s: 300.0,
            max_wait_s: 7_200.0,
            spatial_exp: 2.0,
        };
        let run1 = generate_epr_trajectories(
            CoordMode::Wgs84Sphere,
            &tx,
            &ty,
            &rel,
            64,
            0,
            86_400_000_000_000,
            &params,
            777,
        )
        .unwrap();
        let run2 = generate_epr_trajectories(
            CoordMode::Wgs84Sphere,
            &tx,
            &ty,
            &rel,
            64,
            0,
            86_400_000_000_000,
            &params,
            777,
        )
        .unwrap();
        let run3 = generate_epr_trajectories(
            CoordMode::Wgs84Sphere,
            &tx,
            &ty,
            &rel,
            64,
            0,
            86_400_000_000_000,
            &params,
            778,
        )
        .unwrap();
        assert_eq!(run1, run2);
        assert_ne!(run1, run3);
    }
}
