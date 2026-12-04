// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trackintel transport hierarchy: `Triplegs`, multi-user DBSCAN `Locations`, and activity-delimited `Trips`.
//!
//! Contract:
//! - `generate_triplegs` / `generate_triplegs_with_gap` extract maximal contiguous movement
//!   sub-trajectories strictly outside `[sp.start_offset .. sp.end_offset)` within each input
//!   trajectory (splitting across `> max_gap_ns` when specified), retaining segments with
//!   `>= min_points.max(2)` pings and preserving each segment's parent `traj_id`.
//! - `cluster_staypoints_dbscan` clusters stay-points under `CoordMode` distance (`<= epsilon_m`)
//!   with inclusive-of-self core threshold `neighbor_count >= min_samples`. Connected core components
//!   receive canonical `location_id`s `0, 1, ...` ordered by smallest member index; non-core border
//!   points join the core component with minimum root core index among core neighbors within `<= epsilon_m`,
//!   and isolated non-core points receive `-1`. Centroids use arithmetic `(mean_x, mean_y)` in
//!   `PlanarMetres` and circular longitude mean `atan2(mean_sin_lon, mean_cos_lon)` in WGS 84 modes.
//! - `generate_trips` partitions chronologically ordered per-trajectory stay-points into origin-destination
//!   trips delimited by activity stay-points (`finished_at_ns - started_at_ns >= activity_min_duration_ns`),
//!   absorbing intermediate non-activity stops into `tripleg_count` and breaking chains across gaps `> max_gap_ns`.

use crate::buffer::TrajectoryBuffer;
use crate::error::{ErrorCode, MobilityError, Result};
use crate::geodesy::{
    distance_m, CoordMode, WGS84_FLATTENING, WGS84_SEMI_MAJOR_M,
};
use crate::staypoints::StayPoint;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

/// Minimum meridional radius of curvature `a * (1 - e^2)` on the WGS 84 ellipsoid in metres,
/// bounding both `Wgs84Sphere` (`6_371_008.8 m`) and `Wgs84Ellipsoid` geodesic arc lengths from below.
const MIN_GEODETIC_RADIUS_M: f64 =
    WGS84_SEMI_MAJOR_M * (1.0 - WGS84_FLATTENING) * (1.0 - WGS84_FLATTENING);

/// Aggregated spatial cluster of stay-points (`trackintel` `Locations`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocationCluster {
    pub location_id: i64,
    pub center_x: f64,
    pub center_y: f64,
    pub staypoint_count: usize,
}

/// Origin-destination movement chain between consecutive activity stay-points (`trackintel` `Trips`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TripRecord {
    pub trip_id: i64,
    pub traj_id: i64,
    pub origin_staypoint_idx: Option<usize>,
    pub destination_staypoint_idx: Option<usize>,
    pub started_at_ns: i64,
    pub finished_at_ns: i64,
    pub tripleg_count: usize,
}

/// Extract continuous movement segments strictly outside `[sp.start_offset .. sp.end_offset)`
/// within each trajectory of `buf` (`max_gap_ns` disabled), retaining segments with at least
/// `min_points.max(2)` pings and preserving parent `traj_id`s.
///
/// Errors:
/// - `ErrorCode::InvalidParameter` if any `StayPoint` offset interval satisfies
///   `start_offset > end_offset` or `end_offset > buf.num_points()`.
pub fn generate_triplegs(
    buf: &TrajectoryBuffer,
    staypoints: &[StayPoint],
    min_points: usize,
) -> Result<TrajectoryBuffer> {
    generate_triplegs_with_gap(buf, staypoints, None, min_points)
}

/// Extract continuous movement segments strictly outside `[sp.start_offset .. sp.end_offset)`
/// within each trajectory of `buf`, splitting movement runs across consecutive timestamp gaps
/// strictly exceeding `max_gap_ns`, retaining segments with `>= min_points.max(2)` pings, and
/// preserving each segment's parent `traj_id`.
///
/// Errors:
/// - `ErrorCode::NonPositiveThreshold` if `max_gap_ns` is `Some(g)` with `g <= 0`.
/// - `ErrorCode::InvalidParameter` if any `StayPoint` offset interval satisfies
///   `start_offset > end_offset` or `end_offset > buf.num_points()`.
pub fn generate_triplegs_with_gap(
    buf: &TrajectoryBuffer,
    staypoints: &[StayPoint],
    max_gap_ns: Option<i64>,
    min_points: usize,
) -> Result<TrajectoryBuffer> {
    let gap_limit = match max_gap_ns {
        Some(g) if g <= 0 => {
            return Err(MobilityError::new(
                ErrorCode::NonPositiveThreshold,
                "max_gap_ns must be positive when specified",
            ));
        }
        Some(g) => g,
        None => -1,
    };

    let n = buf.num_points();
    for (idx, sp) in staypoints.iter().enumerate() {
        if sp.start_offset > sp.end_offset || sp.end_offset > n {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                format!(
                    "staypoint {idx} offset range [{}..{}) out of bounds for buffer of {n} points",
                    sp.start_offset, sp.end_offset
                ),
            ));
        }
    }

    let mut is_stay = vec![false; n];
    for sp in staypoints {
        is_stay[sp.start_offset..sp.end_offset].fill(true);
    }

    let min_pts = min_points.max(2);
    let offsets = buf.traj_offsets();
    let traj_ids = buf.traj_ids();
    let x = buf.x();
    let y = buf.y();
    let t_ns = buf.t_ns();

    let mut out_offsets = vec![0_i64];
    let mut out_x = Vec::new();
    let mut out_y = Vec::new();
    let mut out_t = Vec::new();
    let mut out_ids = Vec::new();

    for ti in 0..buf.num_trajectories() {
        let traj_start = offsets[ti] as usize;
        let traj_end = offsets[ti + 1] as usize;
        let parent_id = traj_ids[ti];
        let mut cur = traj_start;
        while cur < traj_end {
            if is_stay[cur] {
                cur += 1;
                continue;
            }
            let seg_start = cur;
            cur += 1;
            while cur < traj_end && !is_stay[cur] {
                if gap_limit > 0 && (t_ns[cur] - t_ns[cur - 1]) > gap_limit {
                    break;
                }
                cur += 1;
            }
            if cur - seg_start >= min_pts {
                out_x.extend_from_slice(&x[seg_start..cur]);
                out_y.extend_from_slice(&y[seg_start..cur]);
                out_t.extend_from_slice(&t_ns[seg_start..cur]);
                out_offsets.push(out_x.len() as i64);
                out_ids.push(parent_id);
            }
        }
    }

    TrajectoryBuffer::new(out_offsets, out_x, out_y, out_t, Some(out_ids), buf.coord_mode())
}

#[derive(Clone)]
enum SpatialIndex {
    PlanarGrid {
        min_x: f64,
        min_y: f64,
        cell_m: f64,
        buckets: HashMap<(i64, i64), Vec<usize>>,
    },
    GeodeticGrid {
        cell_lat_deg: f64,
        max_row: i64,
        epsilon_m: f64,
        buckets: HashMap<(i64, i64), Vec<usize>>,
    },
    SortedX {
        order: Vec<usize>,
        x_sorted: Vec<f64>,
        band_x: f64,
    },
}

#[inline]
fn geodetic_lon_buckets_for_row(row: i64, cell_lat_deg: f64, epsilon_m: f64) -> i64 {
    if cell_lat_deg >= 90.0 {
        return 1;
    }
    let lo_deg = (-90.0 + (row - 1) as f64 * cell_lat_deg).clamp(-90.0, 90.0);
    let hi_deg = (-90.0 + (row + 2) as f64 * cell_lat_deg).clamp(-90.0, 90.0);
    let max_abs_lat = lo_deg.abs().max(hi_deg.abs());
    if max_abs_lat >= 89.0 {
        return 1;
    }
    let cos_lat = max_abs_lat.to_radians().cos();
    let sin_half_dlon_bound = epsilon_m / (2.0 * MIN_GEODETIC_RADIUS_M * cos_lat);
    if sin_half_dlon_bound >= 0.99 {
        return 1;
    }
    let max_dlon_deg = 2.0 * sin_half_dlon_bound.asin().to_degrees() * 1.01;
    if max_dlon_deg >= 120.0 || max_dlon_deg <= 0.0 {
        return 1;
    }
    let nx = (360.0 / max_dlon_deg).floor() as i64;
    nx.max(1)
}

#[inline]
fn geodetic_lon_bucket(lon_deg: f64, nx: i64) -> i64 {
    if nx <= 1 {
        return 0;
    }
    let norm = lon_deg.rem_euclid(360.0);
    (((norm / 360.0) * nx as f64).floor() as i64).rem_euclid(nx)
}

impl SpatialIndex {
    fn build(mode: CoordMode, staypoints: &[StayPoint], epsilon_m: f64, indices: &[usize]) -> Self {
        match mode {
            CoordMode::PlanarMetres => {
                let mut min_x = f64::INFINITY;
                let mut max_x = f64::NEG_INFINITY;
                let mut min_y = f64::INFINITY;
                let mut max_y = f64::NEG_INFINITY;
                for &i in indices {
                    let sp = &staypoints[i];
                    min_x = min_x.min(sp.x);
                    max_x = max_x.max(sp.x);
                    min_y = min_y.min(sp.y);
                    max_y = max_y.max(sp.y);
                }
                let cell_m = epsilon_m * 1.01;
                let span_x = (max_x - min_x) / cell_m;
                let span_y = (max_y - min_y) / cell_m;
                if cell_m > 0.0 && span_x.is_finite() && span_y.is_finite() && span_x <= 1.0e12 && span_y <= 1.0e12 {
                    let mut buckets: HashMap<(i64, i64), Vec<usize>> =
                        HashMap::with_capacity(indices.len());
                    for &i in indices {
                        let cx = ((staypoints[i].x - min_x) / cell_m).floor() as i64;
                        let cy = ((staypoints[i].y - min_y) / cell_m).floor() as i64;
                        buckets.entry((cx, cy)).or_default().push(i);
                    }
                    Self::PlanarGrid {
                        min_x,
                        min_y,
                        cell_m,
                        buckets,
                    }
                } else {
                    let mut order = indices.to_vec();
                    order.sort_by(|&a, &b| staypoints[a].x.total_cmp(&staypoints[b].x));
                    let x_sorted = order.iter().map(|&i| staypoints[i].x).collect();
                    Self::SortedX {
                        order,
                        x_sorted,
                        band_x: epsilon_m,
                    }
                }
            }
            CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => {
                let cell_lat_deg = (epsilon_m / MIN_GEODETIC_RADIUS_M).to_degrees() * 1.01;
                if cell_lat_deg >= 1.0e-10 {
                    let max_row = if cell_lat_deg >= 180.0 {
                        0
                    } else {
                        (180.0 / cell_lat_deg).floor() as i64
                    };
                    let mut buckets: HashMap<(i64, i64), Vec<usize>> =
                        HashMap::with_capacity(indices.len());
                    for &i in indices {
                        let sp = &staypoints[i];
                        let cy = if cell_lat_deg >= 180.0 {
                            0
                        } else {
                            (((sp.y + 90.0) / cell_lat_deg).floor() as i64).clamp(0, max_row)
                        };
                        let nx = geodetic_lon_buckets_for_row(cy, cell_lat_deg, epsilon_m);
                        let cx = geodetic_lon_bucket(sp.x, nx);
                        buckets.entry((cx, cy)).or_default().push(i);
                    }
                    Self::GeodeticGrid {
                        cell_lat_deg,
                        max_row,
                        epsilon_m,
                        buckets,
                    }
                } else {
                    let mut order = indices.to_vec();
                    order.sort_by(|&a, &b| staypoints[a].y.total_cmp(&staypoints[b].y));
                    let x_sorted = order.iter().map(|&i| staypoints[i].y).collect();
                    Self::SortedX {
                        order,
                        x_sorted,
                        band_x: cell_lat_deg.max(1.0e-15),
                    }
                }
            }
        }
    }

    fn visit_candidates(&self, staypoints: &[StayPoint], q: usize, mut f: impl FnMut(usize) -> bool) {
        let sp = &staypoints[q];
        match self {
            Self::PlanarGrid {
                min_x,
                min_y,
                cell_m,
                buckets,
            } => {
                let cx = ((sp.x - *min_x) / *cell_m).floor() as i64;
                let cy = ((sp.y - *min_y) / *cell_m).floor() as i64;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(cell) = buckets.get(&(cx + dx, cy + dy)) {
                            for &cand in cell {
                                if !f(cand) {
                                    return;
                                }
                            }
                        }
                    }
                }
            }
            Self::GeodeticGrid {
                cell_lat_deg,
                max_row,
                epsilon_m,
                buckets,
            } => {
                let cy = if *cell_lat_deg >= 180.0 {
                    0
                } else {
                    (((sp.y + 90.0) / *cell_lat_deg).floor() as i64).clamp(0, *max_row)
                };
                let lo_row = (cy - 1).max(0);
                let hi_row = (cy + 1).min(*max_row);
                for ry in lo_row..=hi_row {
                    let nx = geodetic_lon_buckets_for_row(ry, *cell_lat_deg, *epsilon_m);
                    let cx = geodetic_lon_bucket(sp.x, nx);
                    let mut cols = [0_i64; 3];
                    let num_cols = if nx <= 3 {
                        for (c, slot) in cols.iter_mut().enumerate().take(nx as usize) {
                            *slot = c as i64;
                        }
                        nx as usize
                    } else {
                        cols[0] = (cx - 1).rem_euclid(nx);
                        cols[1] = cx;
                        cols[2] = (cx + 1).rem_euclid(nx);
                        3
                    };
                    for &rx in &cols[..num_cols] {
                        if let Some(cell) = buckets.get(&(rx, ry)) {
                            for &cand in cell {
                                if !f(cand) {
                                    return;
                                }
                            }
                        }
                    }
                }
            }
            Self::SortedX {
                order,
                x_sorted,
                band_x,
            } => {
                let coord = if x_sorted.is_empty() {
                    return;
                } else if order[0] == q {
                    x_sorted[0]
                } else {
                    // `SortedX` stores x for extreme planar spans and y for sub-nanometre geodetic spans;
                    // identify axis from whether `x_sorted[0] == staypoints[order[0]].x`.
                    if x_sorted[0].to_bits() == staypoints[order[0]].x.to_bits() {
                        sp.x
                    } else {
                        sp.y
                    }
                };
                let lo = coord - *band_x;
                let hi = coord + *band_x;
                let start = x_sorted.partition_point(|&v| v < lo);
                for pos in start..x_sorted.len() {
                    if x_sorted[pos] > hi {
                        break;
                    }
                    if !f(order[pos]) {
                        return;
                    }
                }
            }
        }
    }

    fn drain_connected_core_neighbors(
        &mut self,
        mode: CoordMode,
        staypoints: &[StayPoint],
        u: usize,
        epsilon_m: f64,
        comp_label: &mut [i64],
        queue: &mut VecDeque<usize>,
    ) {
        let root = comp_label[u];
        let sp_u = &staypoints[u];
        match self {
            Self::PlanarGrid {
                min_x,
                min_y,
                cell_m,
                buckets,
            } => {
                let cx = ((sp_u.x - *min_x) / *cell_m).floor() as i64;
                let cy = ((sp_u.y - *min_y) / *cell_m).floor() as i64;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(cell) = buckets.get_mut(&(cx + dx, cy + dy)) {
                            let mut k = 0;
                            while k < cell.len() {
                                let v = cell[k];
                                if comp_label[v] >= 0 {
                                    cell.swap_remove(k);
                                } else if distance_m(mode, sp_u.x, sp_u.y, staypoints[v].x, staypoints[v].y)
                                    <= epsilon_m
                                {
                                    comp_label[v] = root;
                                    queue.push_back(v);
                                    cell.swap_remove(k);
                                } else {
                                    k += 1;
                                }
                            }
                        }
                    }
                }
            }
            Self::GeodeticGrid {
                cell_lat_deg,
                max_row,
                epsilon_m: eps_grid,
                buckets,
            } => {
                let cy = if *cell_lat_deg >= 180.0 {
                    0
                } else {
                    (((sp_u.y + 90.0) / *cell_lat_deg).floor() as i64).clamp(0, *max_row)
                };
                let lo_row = (cy - 1).max(0);
                let hi_row = (cy + 1).min(*max_row);
                for ry in lo_row..=hi_row {
                    let nx = geodetic_lon_buckets_for_row(ry, *cell_lat_deg, *eps_grid);
                    let cx = geodetic_lon_bucket(sp_u.x, nx);
                    let mut cols = [0_i64; 3];
                    let num_cols = if nx <= 3 {
                        for (c, slot) in cols.iter_mut().enumerate().take(nx as usize) {
                            *slot = c as i64;
                        }
                        nx as usize
                    } else {
                        cols[0] = (cx - 1).rem_euclid(nx);
                        cols[1] = cx;
                        cols[2] = (cx + 1).rem_euclid(nx);
                        3
                    };
                    for &rx in &cols[..num_cols] {
                        if let Some(cell) = buckets.get_mut(&(rx, ry)) {
                            let mut k = 0;
                            while k < cell.len() {
                                let v = cell[k];
                                if comp_label[v] >= 0 {
                                    cell.swap_remove(k);
                                } else if distance_m(mode, sp_u.x, sp_u.y, staypoints[v].x, staypoints[v].y)
                                    <= epsilon_m
                                {
                                    comp_label[v] = root;
                                    queue.push_back(v);
                                    cell.swap_remove(k);
                                } else {
                                    k += 1;
                                }
                            }
                        }
                    }
                }
            }
            Self::SortedX { .. } => {
                let mut discovered = Vec::new();
                self.visit_candidates(staypoints, u, |v| {
                    if comp_label[v] < 0
                        && distance_m(mode, sp_u.x, sp_u.y, staypoints[v].x, staypoints[v].y) <= epsilon_m
                    {
                        discovered.push(v);
                    }
                    true
                });
                for v in discovered {
                    comp_label[v] = root;
                    queue.push_back(v);
                }
            }
        }
    }
}

/// Cluster stay-points into canonical `LocationCluster`s via deterministic 2D spatial-grid DBSCAN.
///
/// Errors:
/// - `ErrorCode::NonPositiveThreshold` if `epsilon_m` is non-finite or `<= 0.0`.
/// - `ErrorCode::InvalidParameter` if `min_samples == 0`.
/// - `ErrorCode::NonFiniteCoordinate` if any stay-point coordinate is `NaN` or infinite.
/// - `ErrorCode::OutOfDomainGeodetic` if `mode` is geographic and any latitude lies outside `[-90, 90]`.
pub fn cluster_staypoints_dbscan(
    mode: CoordMode,
    staypoints: &[StayPoint],
    epsilon_m: f64,
    min_samples: usize,
) -> Result<(Vec<i64>, Vec<LocationCluster>)> {
    if !epsilon_m.is_finite() || epsilon_m <= 0.0 {
        return Err(MobilityError::new(
            ErrorCode::NonPositiveThreshold,
            "epsilon_m must be finite and positive",
        ));
    }
    if min_samples == 0 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "min_samples must be at least 1",
        ));
    }

    let n = staypoints.len();
    let check_lat = matches!(mode, CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid);
    for (idx, sp) in staypoints.iter().enumerate() {
        if !sp.x.is_finite() || !sp.y.is_finite() {
            return Err(MobilityError::new(
                ErrorCode::NonFiniteCoordinate,
                format!("non-finite staypoint coordinate at index {idx}"),
            ));
        }
        if check_lat && !(-90.0..=90.0).contains(&sp.y) {
            return Err(MobilityError::new(
                ErrorCode::OutOfDomainGeodetic,
                format!("latitude {} outside [-90, 90] at index {idx}", sp.y),
            ));
        }
    }

    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if min_samples > n {
        return Ok((vec![-1_i64; n], Vec::new()));
    }

    let all_indices: Vec<usize> = (0..n).collect();
    let all_grid = SpatialIndex::build(mode, staypoints, epsilon_m, &all_indices);

    // Stage 1: inclusive-of-self neighbor degree test with early stop at `min_samples`.
    let mut is_core = vec![false; n];
    let mut core_indices = Vec::new();
    for i in 0..n {
        if min_samples == 1 {
            is_core[i] = true;
            core_indices.push(i);
            continue;
        }
        let mut deg = 0usize;
        let xi = staypoints[i].x;
        let yi = staypoints[i].y;
        all_grid.visit_candidates(staypoints, i, |j| {
            if j == i || distance_m(mode, xi, yi, staypoints[j].x, staypoints[j].y) <= epsilon_m {
                deg += 1;
                if deg >= min_samples {
                    return false;
                }
            }
            true
        });
        if deg >= min_samples {
            is_core[i] = true;
            core_indices.push(i);
        }
    }

    if core_indices.is_empty() {
        return Ok((vec![-1_i64; n], Vec::new()));
    }

    // Stage 2: connected components over core-to-core `<= epsilon_m` edges, labeled by minimum core index.
    let core_grid = SpatialIndex::build(mode, staypoints, epsilon_m, &core_indices);
    let mut unvisited_core_grid = core_grid.clone();
    let mut comp_label = vec![-1_i64; n];
    let mut queue = VecDeque::new();

    for &root_idx in &core_indices {
        if comp_label[root_idx] >= 0 {
            continue;
        }
        let root = root_idx as i64;
        comp_label[root_idx] = root;
        queue.push_back(root_idx);
        while let Some(u) = queue.pop_front() {
            unvisited_core_grid.drain_connected_core_neighbors(
                mode,
                staypoints,
                u,
                epsilon_m,
                &mut comp_label,
                &mut queue,
            );
        }
    }

    // Stage 3: deterministic border assignment to minimum `comp_label[j]` among core neighbors within `<= epsilon_m`.
    for i in 0..n {
        if is_core[i] {
            continue;
        }
        let xi = staypoints[i].x;
        let yi = staypoints[i].y;
        let mut best_comp: i64 = -1;
        core_grid.visit_candidates(staypoints, i, |j| {
            let cj = comp_label[j];
            if (best_comp < 0 || cj < best_comp)
                && distance_m(mode, xi, yi, staypoints[j].x, staypoints[j].y) <= epsilon_m
            {
                best_comp = cj;
            }
            true
        });
        comp_label[i] = best_comp;
    }

    // Stage 4: canonical relabeling `0..K` ordered by smallest member index and mode-aware centroid reduction.
    canonicalize_dbscan_labels(mode, staypoints, &comp_label)
}

/// Relabel raw DBSCAN component labels (`< 0` = noise, `>= 0` = component key) into canonical
/// `location_id`s `0..K` ordered by smallest member stay-point index, computing `LocationCluster`
/// centroids with arithmetic `(mean_x, mean_y)` in `PlanarMetres` and circular longitude mean
/// `atan2(mean_sin_lon, mean_cos_lon)` in WGS 84 geodetic modes.
///
/// Errors:
/// - `ErrorCode::LengthMismatch` if `staypoints.len() != raw_comp_labels.len()`.
pub fn canonicalize_dbscan_labels(
    mode: CoordMode,
    staypoints: &[StayPoint],
    raw_comp_labels: &[i64],
) -> Result<(Vec<i64>, Vec<LocationCluster>)> {
    if staypoints.len() != raw_comp_labels.len() {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            format!(
                "staypoints length ({}) must match raw_comp_labels length ({})",
                staypoints.len(),
                raw_comp_labels.len()
            ),
        ));
    }

    let n = staypoints.len();
    let is_geodetic = matches!(mode, CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid);
    let mut dense_remap = vec![-1_i64; n];
    let mut sparse_remap: HashMap<i64, i64> = HashMap::new();
    let mut labels = vec![-1_i64; n];
    let mut sum_x_or_sin: Vec<f64> = Vec::new();
    let mut sum_cos: Vec<f64> = Vec::new();
    let mut sum_y: Vec<f64> = Vec::new();
    let mut counts: Vec<usize> = Vec::new();

    for (i, &raw) in raw_comp_labels.iter().enumerate() {
        if raw < 0 {
            continue;
        }
        let cid = if let Ok(idx) = usize::try_from(raw) {
            if idx < n {
                if dense_remap[idx] >= 0 {
                    dense_remap[idx]
                } else {
                    let next_cid = counts.len() as i64;
                    dense_remap[idx] = next_cid;
                    sum_x_or_sin.push(0.0);
                    if is_geodetic {
                        sum_cos.push(0.0);
                    }
                    sum_y.push(0.0);
                    counts.push(0);
                    next_cid
                }
            } else if let Some(&existing) = sparse_remap.get(&raw) {
                existing
            } else {
                let next_cid = counts.len() as i64;
                sparse_remap.insert(raw, next_cid);
                sum_x_or_sin.push(0.0);
                if is_geodetic {
                    sum_cos.push(0.0);
                }
                sum_y.push(0.0);
                counts.push(0);
                next_cid
            }
        } else {
            continue;
        };

        labels[i] = cid;
        let k = cid as usize;
        if is_geodetic {
            let lon_rad = staypoints[i].x.to_radians();
            let (s, c) = lon_rad.sin_cos();
            sum_x_or_sin[k] += s;
            sum_cos[k] += c;
        } else {
            sum_x_or_sin[k] += staypoints[i].x;
        }
        sum_y[k] += staypoints[i].y;
        counts[k] += 1;
    }

    let clusters = counts
        .into_iter()
        .enumerate()
        .map(|(k, count)| {
            let inv = 1.0 / (count as f64);
            let center_x = if is_geodetic {
                (sum_x_or_sin[k] * inv)
                    .atan2(sum_cos[k] * inv)
                    .to_degrees()
            } else {
                sum_x_or_sin[k] * inv
            };
            LocationCluster {
                location_id: k as i64,
                center_x,
                center_y: sum_y[k] * inv,
                staypoint_count: count,
            }
        })
        .collect();

    Ok((labels, clusters))
}

fn emit_chain_trips(
    traj_id: i64,
    staypoints: &[StayPoint],
    chain: &[usize],
    activity_min_dur: u64,
    next_trip_id: &mut i64,
    out: &mut Vec<TripRecord>,
) {
    if chain.len() < 2 {
        return;
    }
    let last_pos = chain.len() - 1;
    let activity_positions: Vec<usize> = (0..chain.len())
        .filter(|&pos| {
            let sp = &staypoints[chain[pos]];
            sp.finished_at_ns.abs_diff(sp.started_at_ns) >= activity_min_dur
        })
        .collect();

    if activity_positions.is_empty() {
        let trip_id = *next_trip_id;
        *next_trip_id += 1;
        out.push(TripRecord {
            trip_id,
            traj_id,
            origin_staypoint_idx: None,
            destination_staypoint_idx: None,
            started_at_ns: staypoints[chain[0]].started_at_ns,
            finished_at_ns: staypoints[chain[last_pos]].finished_at_ns,
            tripleg_count: last_pos,
        });
        return;
    }

    let first_act = activity_positions[0];
    if first_act > 0 {
        let trip_id = *next_trip_id;
        *next_trip_id += 1;
        out.push(TripRecord {
            trip_id,
            traj_id,
            origin_staypoint_idx: None,
            destination_staypoint_idx: Some(chain[first_act]),
            started_at_ns: staypoints[chain[0]].started_at_ns,
            finished_at_ns: staypoints[chain[first_act]].started_at_ns,
            tripleg_count: first_act,
        });
    }

    for win in activity_positions.windows(2) {
        let p_orig = win[0];
        let p_dest = win[1];
        let trip_id = *next_trip_id;
        *next_trip_id += 1;
        out.push(TripRecord {
            trip_id,
            traj_id,
            origin_staypoint_idx: Some(chain[p_orig]),
            destination_staypoint_idx: Some(chain[p_dest]),
            started_at_ns: staypoints[chain[p_orig]].finished_at_ns,
            finished_at_ns: staypoints[chain[p_dest]].started_at_ns,
            tripleg_count: p_dest - p_orig,
        });
    }

    let last_act = *activity_positions.last().unwrap();
    if last_act < last_pos {
        let trip_id = *next_trip_id;
        *next_trip_id += 1;
        out.push(TripRecord {
            trip_id,
            traj_id,
            origin_staypoint_idx: Some(chain[last_act]),
            destination_staypoint_idx: None,
            started_at_ns: staypoints[chain[last_act]].finished_at_ns,
            finished_at_ns: staypoints[chain[last_pos]].finished_at_ns,
            tripleg_count: last_pos - last_act,
        });
    }
}

/// Group per-trajectory stay-points into origin-destination `TripRecord`s delimited by activity stay-points
/// (`duration >= activity_min_duration_ns`), merging intermediate non-activity stops (`duration < activity_min_duration_ns`)
/// and breaking chains across inter-staypoint gaps `> max_gap_ns`.
///
/// Errors:
/// - `ErrorCode::NonPositiveThreshold` if `activity_min_duration_ns <= 0` or `max_gap_ns <= 0`.
/// - `ErrorCode::DecreasingTimestamp` if any stay-point has `finished_at_ns < started_at_ns` or if consecutive
///   stay-points within the same `traj_id` overlap (`next.started_at_ns < prev.finished_at_ns`).
pub fn generate_trips(
    staypoints: &[StayPoint],
    activity_min_duration_ns: i64,
    max_gap_ns: i64,
) -> Result<Vec<TripRecord>> {
    if activity_min_duration_ns <= 0 {
        return Err(MobilityError::new(
            ErrorCode::NonPositiveThreshold,
            "activity_min_duration_ns must be strictly positive",
        ));
    }
    if max_gap_ns <= 0 {
        return Err(MobilityError::new(
            ErrorCode::NonPositiveThreshold,
            "max_gap_ns must be strictly positive",
        ));
    }

    let mut group_order: Vec<i64> = Vec::new();
    let mut groups: HashMap<i64, Vec<usize>> = HashMap::new();
    for (idx, sp) in staypoints.iter().enumerate() {
        if sp.finished_at_ns < sp.started_at_ns {
            return Err(MobilityError::new(
                ErrorCode::DecreasingTimestamp,
                format!(
                    "staypoint {idx} has finished_at_ns ({}) < started_at_ns ({})",
                    sp.finished_at_ns, sp.started_at_ns
                ),
            ));
        }
        let entry = groups.entry(sp.traj_id).or_insert_with(|| {
            group_order.push(sp.traj_id);
            Vec::new()
        });
        if let Some(&prev_idx) = entry.last() {
            let prev_end = staypoints[prev_idx].finished_at_ns;
            if sp.started_at_ns < prev_end {
                return Err(MobilityError::new(
                    ErrorCode::DecreasingTimestamp,
                    format!(
                        "decreasing or overlapping staypoint in traj_id {} at index {idx}: {} < {prev_end}",
                        sp.traj_id, sp.started_at_ns
                    ),
                ));
            }
        }
        entry.push(idx);
    }

    let activity_min_dur = activity_min_duration_ns as u64;
    let gap_limit = max_gap_ns as u64;
    let mut trips = Vec::new();
    let mut next_trip_id = 0_i64;

    for traj_id in group_order {
        let indices = &groups[&traj_id];
        if indices.len() < 2 {
            continue;
        }
        let mut chain_start = 0usize;
        for k in 1..=indices.len() {
            let is_break = if k == indices.len() {
                true
            } else {
                let prev_end = staypoints[indices[k - 1]].finished_at_ns;
                let curr_start = staypoints[indices[k]].started_at_ns;
                curr_start.abs_diff(prev_end) > gap_limit
            };
            if is_break {
                emit_chain_trips(
                    traj_id,
                    staypoints,
                    &indices[chain_start..k],
                    activity_min_dur,
                    &mut next_trip_id,
                    &mut trips,
                );
                chain_start = k;
            }
        }
    }

    Ok(trips)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RefusalClass;
    use crate::staypoints::detect_staypoints;

    fn make_sp(
        traj_id: i64,
        x: f64,
        y: f64,
        started_at_ns: i64,
        finished_at_ns: i64,
        start_offset: usize,
        end_offset: usize,
    ) -> StayPoint {
        StayPoint {
            traj_id,
            x,
            y,
            started_at_ns,
            finished_at_ns,
            point_count: end_offset.saturating_sub(start_offset),
            start_offset,
            end_offset,
        }
    }

    /// Independent O(N^2) brute-force DBSCAN oracle with zero shared index state.
    fn brute_force_dbscan_oracle(
        mode: CoordMode,
        staypoints: &[StayPoint],
        epsilon_m: f64,
        min_samples: usize,
    ) -> (Vec<i64>, Vec<LocationCluster>) {
        let n = staypoints.len();
        let mut is_core = vec![false; n];
        for i in 0..n {
            let deg = (0..n)
                .filter(|&j| {
                    distance_m(mode, staypoints[i].x, staypoints[i].y, staypoints[j].x, staypoints[j].y)
                        <= epsilon_m
                })
                .count();
            is_core[i] = deg >= min_samples;
        }
        let mut comp: Vec<i64> = (0..n).map(|i| if is_core[i] { i as i64 } else { -1 }).collect();
        loop {
            let mut changed = false;
            let prev = comp.clone();
            for i in 0..n {
                if !is_core[i] {
                    continue;
                }
                for j in 0..n {
                    if is_core[j]
                        && prev[j] < comp[i]
                        && distance_m(
                            mode,
                            staypoints[i].x,
                            staypoints[i].y,
                            staypoints[j].x,
                            staypoints[j].y,
                        ) <= epsilon_m
                    {
                        comp[i] = prev[j];
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let core_comp = comp.clone();
        for i in 0..n {
            if is_core[i] {
                continue;
            }
            let mut best = -1_i64;
            for j in 0..n {
                if is_core[j]
                    && distance_m(
                        mode,
                        staypoints[i].x,
                        staypoints[i].y,
                        staypoints[j].x,
                        staypoints[j].y,
                    ) <= epsilon_m
                    && (best < 0 || core_comp[j] < best)
                {
                    best = core_comp[j];
                }
            }
            comp[i] = best;
        }

        let is_geodetic = matches!(mode, CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid);
        let mut map: HashMap<i64, usize> = HashMap::new();
        let mut labels = vec![-1_i64; n];
        let mut members: Vec<Vec<usize>> = Vec::new();
        for i in 0..n {
            if comp[i] < 0 {
                continue;
            }
            let cid = *map.entry(comp[i]).or_insert_with(|| {
                let id = members.len();
                members.push(Vec::new());
                id
            });
            labels[i] = cid as i64;
            members[cid].push(i);
        }
        let clusters = members
            .into_iter()
            .enumerate()
            .map(|(k, idxs)| {
                let count = idxs.len();
                let center_y = idxs.iter().map(|&i| staypoints[i].y).sum::<f64>() / (count as f64);
                let center_x = if is_geodetic {
                    let mean_sin = idxs
                        .iter()
                        .map(|&i| staypoints[i].x.to_radians().sin())
                        .sum::<f64>()
                        / (count as f64);
                    let mean_cos = idxs
                        .iter()
                        .map(|&i| staypoints[i].x.to_radians().cos())
                        .sum::<f64>()
                        / (count as f64);
                    mean_sin.atan2(mean_cos).to_degrees()
                } else {
                    idxs.iter().map(|&i| staypoints[i].x).sum::<f64>() / (count as f64)
                };
                LocationCluster {
                    location_id: k as i64,
                    center_x,
                    center_y,
                    staypoint_count: count,
                }
            })
            .collect();
        (labels, clusters)
    }

    #[test]
    fn generate_triplegs_extracts_exact_staypoint_complement_and_respects_csr_and_min_points() {
        // Tier: merge.
        let sec = 1_000_000_000_i64;
        // Traj 0 (offsets 0..8):
        //   [0..2) staypoint 0
        //   [2..5) 3-point movement segment -> kept at min_points <= 3
        //   [5..6) staypoint 1
        //   [6..8) 2-point movement segment -> kept at min_points <= 2, dropped at min_points = 3
        // Traj 1 (offsets 8..10):
        //   [8..9) 1-point movement segment adjacent to Traj 0's end (must NOT merge across trajectories!)
        //   [9..10) staypoint 2
        // Traj 2 (offsets 10..11): singleton trajectory with no staypoints (dropped because < 2 pings).
        let buf = TrajectoryBuffer::new(
            vec![0, 8, 10, 11],
            vec![0.0, 1.0, 10.0, 20.0, 30.0, 31.0, 40.0, 50.0, 60.0, 61.0, 70.0],
            vec![0.0; 11],
            (0..11).map(|k| k * sec).collect(),
            Some(vec![100, 200, 300]),
            CoordMode::PlanarMetres,
        )
        .unwrap();

        let sps = vec![
            make_sp(100, 0.5, 0.0, 0, sec, 0, 2),
            make_sp(100, 31.0, 0.0, 5 * sec, 5 * sec, 5, 6),
            make_sp(200, 61.0, 0.0, 9 * sec, 9 * sec, 9, 10),
        ];

        for min_pts in [0, 1, 2] {
            let tpls = generate_triplegs(&buf, &sps, min_pts).unwrap();
            assert_eq!(tpls.num_trajectories(), 2);
            assert_eq!(tpls.traj_offsets(), &[0, 3, 5]);
            assert_eq!(tpls.traj_ids(), &[100, 100]);
            assert_eq!(tpls.x(), &[10.0, 20.0, 30.0, 40.0, 50.0]);
            assert_eq!(tpls.t_ns(), &[2 * sec, 3 * sec, 4 * sec, 6 * sec, 7 * sec]);
        }

        let tpls_min3 = generate_triplegs(&buf, &sps, 3).unwrap();
        assert_eq!(tpls_min3.num_trajectories(), 1);
        assert_eq!(tpls_min3.traj_offsets(), &[0, 3]);
        assert_eq!(tpls_min3.traj_ids(), &[100]);
        assert_eq!(tpls_min3.x(), &[10.0, 20.0, 30.0]);

        // Gap-splitting inside a movement segment (`> max_gap_ns`) and non-positive threshold refusal.
        let gap_buf = TrajectoryBuffer::new(
            vec![0, 6],
            vec![0.0, 10.0, 20.0, 30.0, 40.0, 50.0],
            vec![0.0; 6],
            vec![0, sec, 2 * sec, 20 * sec, 21 * sec, 22 * sec],
            Some(vec![42]),
            CoordMode::PlanarMetres,
        )
        .unwrap();
        let unsplit_gap = generate_triplegs_with_gap(&gap_buf, &[], Some(18 * sec), 2).unwrap();
        assert_eq!(unsplit_gap.num_trajectories(), 1);
        assert_eq!(unsplit_gap.traj_ids(), &[42]);

        let split_gap = generate_triplegs_with_gap(&gap_buf, &[], Some(18 * sec - 1), 2).unwrap();
        assert_eq!(split_gap.num_trajectories(), 2);
        assert_eq!(split_gap.traj_offsets(), &[0, 3, 6]);
        assert_eq!(split_gap.traj_ids(), &[42, 42]);

        assert_eq!(
            generate_triplegs_with_gap(&gap_buf, &[], Some(0), 2)
                .unwrap_err()
                .code,
            ErrorCode::NonPositiveThreshold
        );

        // End-to-end integration with `detect_staypoints`: staypoint pings and tripleg pings are disjoint.
        let e2e_buf = TrajectoryBuffer::new(
            vec![0, 9],
            vec![0.0, 1.0, 0.5, 50.0, 100.0, 150.0, 200.0, 201.0, 200.5],
            vec![0.0; 9],
            vec![0, 100 * sec, 200 * sec, 210 * sec, 220 * sec, 230 * sec, 240 * sec, 350 * sec, 460 * sec],
            Some(vec![7]),
            CoordMode::PlanarMetres,
        )
        .unwrap();
        let detected = detect_staypoints(&e2e_buf, 10.0, 150 * sec, true).unwrap();
        assert_eq!(detected.len(), 2);
        assert_eq!((detected[0].start_offset, detected[0].end_offset), (0, 3));
        assert_eq!((detected[1].start_offset, detected[1].end_offset), (6, 9));

        let e2e_tpls = generate_triplegs(&e2e_buf, &detected, 2).unwrap();
        assert_eq!(e2e_tpls.num_trajectories(), 1);
        assert_eq!(e2e_tpls.traj_ids(), &[7]);
        assert_eq!(e2e_tpls.x(), &[50.0, 100.0, 150.0]);

        // Empty buffer and out-of-bounds offset validation.
        let empty_buf =
            TrajectoryBuffer::new(vec![0], vec![], vec![], vec![], None, CoordMode::PlanarMetres).unwrap();
        let empty_tpls = generate_triplegs(&empty_buf, &[], 2).unwrap();
        assert_eq!(empty_tpls.num_trajectories(), 0);
        assert_eq!(empty_tpls.num_points(), 0);

        let bad_sp = vec![make_sp(100, 0.0, 0.0, 0, sec, 3, 2)];
        assert_eq!(
            generate_triplegs(&buf, &bad_sp, 2).unwrap_err().code,
            ErrorCode::InvalidParameter
        );
        let oob_sp = vec![make_sp(100, 0.0, 0.0, 0, sec, 0, 12)];
        assert_eq!(
            generate_triplegs(&buf, &oob_sp, 2).unwrap_err().code,
            ErrorCode::InvalidParameter
        );
    }

    #[test]
    fn dbscan_enforces_exact_epsilon_min_samples_noise_and_border_tie_determinism() {
        // Tier: merge.
        // Reject invalid parameters by ErrorCode.
        for bad_eps in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let err = cluster_staypoints_dbscan(CoordMode::PlanarMetres, &[], bad_eps, 1).unwrap_err();
            assert_eq!(err.code, ErrorCode::NonPositiveThreshold);
            assert_eq!(err.refusal_class, RefusalClass::InvalidInput);
        }
        let err = cluster_staypoints_dbscan(CoordMode::PlanarMetres, &[], 10.0, 0).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);

        let nan_sp = [make_sp(0, f64::NAN, 0.0, 0, 1, 0, 1)];
        assert_eq!(
            cluster_staypoints_dbscan(CoordMode::PlanarMetres, &nan_sp, 10.0, 1)
                .unwrap_err()
                .code,
            ErrorCode::NonFiniteCoordinate
        );
        let bad_lat_sp = [make_sp(0, 8.54, -91.0, 0, 1, 0, 1)];
        assert_eq!(
            cluster_staypoints_dbscan(CoordMode::Wgs84Sphere, &bad_lat_sp, 10.0, 1)
                .unwrap_err()
                .code,
            ErrorCode::OutOfDomainGeodetic
        );

        let (empty_lbl, empty_cls) =
            cluster_staypoints_dbscan(CoordMode::PlanarMetres, &[], 10.0, 2).unwrap();
        assert!(empty_lbl.is_empty());
        assert!(empty_cls.is_empty());

        // Exact `d == epsilon_m` and `neighbor_count == min_samples` (inclusive of self) boundaries.
        let pair = vec![
            make_sp(0, 0.0, 0.0, 0, 10, 0, 1),
            make_sp(1, 6.0, 8.0, 0, 10, 0, 1), // exact Euclidean distance = 10.0 m
            make_sp(2, 100.0, 100.0, 0, 10, 0, 1), // isolated noise
        ];
        let (lbl_exact, cls_exact) =
            cluster_staypoints_dbscan(CoordMode::PlanarMetres, &pair, 10.0, 2).unwrap();
        assert_eq!(lbl_exact, vec![0, 0, -1]);
        assert_eq!(cls_exact.len(), 1);
        assert_eq!(cls_exact[0].location_id, 0);
        assert_eq!(cls_exact[0].staypoint_count, 2);
        assert!((cls_exact[0].center_x - 3.0).abs() < 1e-12);
        assert!((cls_exact[0].center_y - 4.0).abs() < 1e-12);

        // Shrinking epsilon by 1e-9 breaks `d <= epsilon_m`; raising min_samples to 3 drops core status.
        let (lbl_below_eps, cls_below_eps) =
            cluster_staypoints_dbscan(CoordMode::PlanarMetres, &pair, 10.0 - 1e-9, 2).unwrap();
        assert_eq!(lbl_below_eps, vec![-1, -1, -1]);
        assert!(cls_below_eps.is_empty());

        let (lbl_min3, cls_min3) =
            cluster_staypoints_dbscan(CoordMode::PlanarMetres, &pair, 10.0, 3).unwrap();
        assert_eq!(lbl_min3, vec![-1, -1, -1]);
        assert!(cls_min3.is_empty());

        // At `min_samples == 1`, every point is core (including isolated singleton).
        let (lbl_min1, cls_min1) =
            cluster_staypoints_dbscan(CoordMode::PlanarMetres, &pair, 10.0, 1).unwrap();
        assert_eq!(lbl_min1, vec![0, 0, 1]);
        assert_eq!(cls_min1.len(), 2);

        // Border-point tie determinism & canonical relabeling by smallest member index:
        // Index 0: border point at (0, 0) (`deg == 3 < min_samples = 4`).
        // Indices 1..=4: right cluster (`comp_label = 1`): index 1 at (+10, 0), indices 2..=4 at (+15, 0).
        // Indices 5..=8: left cluster (`comp_label = 5`): index 5 at (-10, 0), indices 6..=8 at (-15, 0).
        // Border point 0 is equidistant (10 m == epsilon_m) to core 1 (`comp_label = 1`) and core 5 (`comp_label = 5`),
        // so it deterministically joins `comp_label = 1`, giving members {0..=4} (`location_id = 0`) and {5..=8} (`location_id = 1`).
        let tied = vec![
            make_sp(0, 0.0, 0.0, 0, 1, 0, 1),
            make_sp(0, 10.0, 0.0, 0, 1, 0, 1),
            make_sp(0, 15.0, 0.0, 0, 1, 0, 1),
            make_sp(0, 15.0, 0.0, 0, 1, 0, 1),
            make_sp(0, 15.0, 0.0, 0, 1, 0, 1),
            make_sp(0, -10.0, 0.0, 0, 1, 0, 1),
            make_sp(0, -15.0, 0.0, 0, 1, 0, 1),
            make_sp(0, -15.0, 0.0, 0, 1, 0, 1),
            make_sp(0, -15.0, 0.0, 0, 1, 0, 1),
        ];
        let (lbl_tied, cls_tied) =
            cluster_staypoints_dbscan(CoordMode::PlanarMetres, &tied, 10.0, 4).unwrap();
        let (orc_lbl, orc_cls) =
            brute_force_dbscan_oracle(CoordMode::PlanarMetres, &tied, 10.0, 4);
        assert_eq!(lbl_tied, vec![0, 0, 0, 0, 0, 1, 1, 1, 1]);
        assert_eq!(lbl_tied, orc_lbl);
        assert_eq!(cls_tied, orc_cls);

        // Now attach border index 0 ONLY to the second core component `{5..=8}` (at x = -10.0), while `{1..=4}` sits at x = +12.0 (> 10.0):
        // `{0, 5, 6, 7, 8}` has smallest member index `0` -> receives canonical `location_id = 0`, and `{1..=4}` receives `location_id = 1`!
        let mut reordered = tied.clone();
        reordered[1].x = 12.0;
        let (lbl_reord, cls_reord) =
            cluster_staypoints_dbscan(CoordMode::PlanarMetres, &reordered, 10.0, 4).unwrap();
        let (orc_reord_lbl, orc_reord_cls) =
            brute_force_dbscan_oracle(CoordMode::PlanarMetres, &reordered, 10.0, 4);
        assert_eq!(lbl_reord, vec![0, 1, 1, 1, 1, 0, 0, 0, 0]);
        assert_eq!(lbl_reord, orc_reord_lbl);
        assert_eq!(cls_reord, orc_reord_cls);
    }

    #[test]
    fn dbscan_geodetic_modes_match_brute_force_oracle_across_zurich_and_antimeridian() {
        // Tier: merge.
        let geo_sps = vec![
            // Cluster across the +-180 antimeridian near Fiji (separation ~20 m)
            make_sp(1, 179.999_92, -16.800_00, 0, 10, 0, 1),
            make_sp(2, -179.999_92, -16.800_00, 0, 10, 0, 1),
            // Multi-hop chain in Zurich (~40 m steps)
            make_sp(1, 8.540_00, 47.376_90, 0, 10, 0, 1),
            make_sp(2, 8.540_45, 47.376_90, 0, 10, 0, 1),
            make_sp(3, 8.540_90, 47.376_90, 0, 10, 0, 1),
            // Border point ~55 m from `8.540_90` (within 60 m of index 4, > 60 m from index 3)
            make_sp(4, 8.541_62, 47.376_90, 0, 10, 0, 1),
            // Isolated noise in Bern
            make_sp(5, 7.447_40, 46.948_00, 0, 10, 0, 1),
        ];

        for mode in [CoordMode::Wgs84Sphere, CoordMode::Wgs84Ellipsoid] {
            let (labels, clusters) = cluster_staypoints_dbscan(mode, &geo_sps, 60.0, 2).unwrap();
            let (expected_labels, expected_clusters) =
                brute_force_dbscan_oracle(mode, &geo_sps, 60.0, 2);
            assert_eq!(labels, expected_labels, "label mismatch in {mode:?}");
            assert_eq!(clusters.len(), expected_clusters.len());
            for (got, exp) in clusters.iter().zip(expected_clusters.iter()) {
                assert_eq!(got.location_id, exp.location_id);
                assert_eq!(got.staypoint_count, exp.staypoint_count);
                assert!((got.center_x - exp.center_x).abs() < 1e-12);
                assert!((got.center_y - exp.center_y).abs() < 1e-12);
            }
            assert_eq!(labels, vec![0, 0, 1, 1, 1, 1, -1]);
            assert!(
                (clusters[0].center_x.abs() - 180.0).abs() < 1e-12,
                "Fiji antimeridian cluster center_x must wrap to +-180.0 deg, got {}",
                clusters[0].center_x
            );
        }
    }

    #[test]
    fn generate_trips_groups_transfer_stops_splits_on_activities_and_breaks_on_gaps() {
        // Tier: merge.
        let min = 60 * 1_000_000_000_i64;
        assert_eq!(
            generate_trips(&[], 0, 60 * min).unwrap_err().code,
            ErrorCode::NonPositiveThreshold
        );
        assert_eq!(
            generate_trips(&[], 15 * min, 0).unwrap_err().code,
            ErrorCode::NonPositiveThreshold
        );
        assert!(generate_trips(&[], 15 * min, 60 * min).unwrap().is_empty());

        let bad_dur = vec![make_sp(1, 0.0, 0.0, 10 * min, 5 * min, 0, 2)];
        assert_eq!(
            generate_trips(&bad_dur, 15 * min, 60 * min).unwrap_err().code,
            ErrorCode::DecreasingTimestamp
        );
        let bad_overlap = vec![
            make_sp(1, 0.0, 0.0, 0, 20 * min, 0, 2),
            make_sp(1, 10.0, 0.0, 19 * min, 40 * min, 2, 4),
        ];
        assert_eq!(
            generate_trips(&bad_overlap, 15 * min, 60 * min).unwrap_err().code,
            ErrorCode::DecreasingTimestamp
        );

        // User 1 (`activity_min = 15 min`, `max_gap = 60 min`):
        // idx 0: non-activity leading transfer [0, 5m] (`dur = 5m < 15m`)
        // idx 1: Home activity [15m, 100m] (`dur = 85m >= 15m`) -> Trip 0: None -> Some(1), [0, 15m], 1 tripleg
        // idx 2: Bus transfer [110m, 114m] (`dur = 4m < 15m`)
        // idx 3: Rail transfer [125m, 130m] (`dur = 5m < 15m`)
        // idx 4: Work activity [145m, 300m] (`dur = 155m >= 15m`) -> Trip 1: Some(1) -> Some(4), [100m, 145m], 3 triplegs
        // idx 5: Errand exact boundary [320m, 335m] (`dur == 15m == activity_min`) -> Trip 2: Some(4) -> Some(5), [300m, 320m], 1 tripleg
        // idx 6: Home activity across exact `max_gap` (`395m - 335m == 60m`) -> Trip 3: Some(5) -> Some(6), [335m, 395m], 1 tripleg
        // idx 7: Activity after `max_gap + 1ns` (`480m + 1ns - 420m == 60m + 1ns > max_gap`) -> broken, no trip 6->7!
        // idx 8: Trailing non-activity [510m, 515m] -> Trip 4: Some(7) -> None, [500m, 515m], 1 tripleg
        let sps = vec![
            make_sp(1, 0.0, 0.0, 0, 5 * min, 0, 2),
            make_sp(1, 100.0, 0.0, 15 * min, 100 * min, 3, 6),
            make_sp(1, 200.0, 0.0, 110 * min, 114 * min, 7, 9),
            make_sp(1, 300.0, 0.0, 125 * min, 130 * min, 10, 12),
            make_sp(1, 500.0, 0.0, 145 * min, 300 * min, 13, 18),
            make_sp(1, 600.0, 0.0, 320 * min, 335 * min, 19, 22),
            make_sp(1, 100.0, 0.0, 395 * min, 420 * min, 23, 26),
            make_sp(1, 800.0, 0.0, 480 * min + 1, 500 * min, 27, 30),
            make_sp(1, 900.0, 0.0, 510 * min, 515 * min, 31, 33),
            // User 2: two non-activity stops only -> 1 trip with None -> None
            make_sp(2, 0.0, 10.0, 0, 3 * min, 34, 36),
            make_sp(2, 50.0, 10.0, 10 * min, 14 * min, 37, 39),
        ];

        let trips = generate_trips(&sps, 15 * min, 60 * min).unwrap();
        assert_eq!(trips.len(), 6);

        assert_eq!(
            trips[0],
            TripRecord {
                trip_id: 0,
                traj_id: 1,
                origin_staypoint_idx: None,
                destination_staypoint_idx: Some(1),
                started_at_ns: 0,
                finished_at_ns: 15 * min,
                tripleg_count: 1,
            }
        );
        assert_eq!(
            trips[1],
            TripRecord {
                trip_id: 1,
                traj_id: 1,
                origin_staypoint_idx: Some(1),
                destination_staypoint_idx: Some(4),
                started_at_ns: 100 * min,
                finished_at_ns: 145 * min,
                tripleg_count: 3,
            }
        );
        assert_eq!(
            trips[2],
            TripRecord {
                trip_id: 2,
                traj_id: 1,
                origin_staypoint_idx: Some(4),
                destination_staypoint_idx: Some(5),
                started_at_ns: 300 * min,
                finished_at_ns: 320 * min,
                tripleg_count: 1,
            }
        );
        assert_eq!(
            trips[3],
            TripRecord {
                trip_id: 3,
                traj_id: 1,
                origin_staypoint_idx: Some(5),
                destination_staypoint_idx: Some(6),
                started_at_ns: 335 * min,
                finished_at_ns: 395 * min,
                tripleg_count: 1,
            }
        );
        assert_eq!(
            trips[4],
            TripRecord {
                trip_id: 4,
                traj_id: 1,
                origin_staypoint_idx: Some(7),
                destination_staypoint_idx: None,
                started_at_ns: 500 * min,
                finished_at_ns: 515 * min,
                tripleg_count: 1,
            }
        );
        assert_eq!(
            trips[5],
            TripRecord {
                trip_id: 5,
                traj_id: 2,
                origin_staypoint_idx: None,
                destination_staypoint_idx: None,
                started_at_ns: 0,
                finished_at_ns: 14 * min,
                tripleg_count: 1,
            }
        );

        // Raising `activity_min_duration_ns` by 1 ns demotes idx 5 (`dur == 15m`) into a transfer stop,
        // merging Trips 2 and 3 into a single `Some(4) -> Some(6)` trip with `tripleg_count == 2`.
        let merged = generate_trips(&sps, 15 * min + 1, 60 * min).unwrap();
        assert_eq!(merged.len(), 5);
        assert_eq!(merged[2].origin_staypoint_idx, Some(4));
        assert_eq!(merged[2].destination_staypoint_idx, Some(6));
        assert_eq!(merged[2].started_at_ns, 300 * min);
        assert_eq!(merged[2].finished_at_ns, 395 * min);
        assert_eq!(merged[2].tripleg_count, 2);
    }
}
