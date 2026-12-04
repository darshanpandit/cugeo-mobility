// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Uniform 2D CSR spatial hash grid index over `RoadNetworkCsr` road segments.
//!
//! Contracts:
//! - `RoadSpatialGridCsr` partitions the road network's coordinate bounding box into `nx * ny <= max_cells`
//!   axis-aligned cells (`nx >= 1`, `ny >= 1`) with `cell_offsets` of length `nx * ny + 1` and `cell_edge_ids`
//!   sorted strictly ascending within every cell.
//! - Query lookup converts `search_radius_m` into conservative coordinate query bounds (`PlanarMetres` directly;
//!   `Wgs84Sphere` and `Wgs84Ellipsoid` via conservative `(dlon_deg, dlat_deg)` envelopes matching
//!   `RoadNetworkCsr` admission), falling back to a full edge scan near geographic poles (`|lat| > 89.0`) or
//!   across the antimeridian (`|lon| + dlon_deg > 180.0`).
//! - `find_candidates_indexed` and `map_match_trajectories_indexed` deduplicate multi-cell segments in ascending
//!   `edge_id` order and return outputs identical in value, tie order, and IEEE-754 representation to
//!   `RoadNetworkCsr::find_candidates` and `map_match_trajectories`.

use crate::buffer::TrajectoryBuffer;
use crate::error::{ErrorCode, MobilityError, Result};
use crate::geodesy::{CoordMode, WGS84_MEAN_RADIUS_M};
use crate::mapmatch::{
    map_match_with_worker_scratch, CandidateMatch, MapMatchConfig, MapMatchResult, RoadNetworkCsr,
};
use serde::{Deserialize, Serialize};

/// Default upper bound on total spatial grid cells (`512 * 512 = 262_144`).
pub const DEFAULT_MAX_GRID_CELLS: usize = 512 * 512;

/// Flat CSR 2D uniform spatial grid index over `RoadNetworkCsr` directed edges.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoadSpatialGridCsr {
    coord_mode: CoordMode,
    num_edges: usize,
    origin_x: f64,
    origin_y: f64,
    cell_size_x: f64,
    cell_size_y: f64,
    nx: u32,
    ny: u32,
    fallback_full_scan: bool,
    cell_offsets: Vec<u32>,
    cell_edge_ids: Vec<u32>,
}

impl RoadSpatialGridCsr {
    /// Build a uniform 2D CSR spatial grid with `DEFAULT_MAX_GRID_CELLS` (`262_144`) maximum cells.
    #[inline]
    pub fn from_network(net: &RoadNetworkCsr, search_radius_m_hint: f64) -> Result<Self> {
        Self::build(net, search_radius_m_hint, DEFAULT_MAX_GRID_CELLS)
    }

    /// Build a uniform 2D CSR spatial grid bounding `nx * ny <= max_cells` and sorting edge IDs per cell.
    pub fn build(
        net: &RoadNetworkCsr,
        search_radius_m_hint: f64,
        max_cells: usize,
    ) -> Result<Self> {
        if !search_radius_m_hint.is_finite() || search_radius_m_hint <= 0.0 {
            return Err(MobilityError::new(
                ErrorCode::NonPositiveThreshold,
                "search_radius_m_hint must be finite and > 0",
            ));
        }
        if max_cells == 0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "max_cells must be >= 1",
            ));
        }

        let coord_mode = net.coord_mode();
        let num_edges = net.num_edges();
        let num_edges_u32 = u32::try_from(num_edges).map_err(|_| {
            MobilityError::new(
                ErrorCode::DeviceMemoryExhausted,
                format!("num_edges {num_edges} exceeds 32-bit spatial grid index range"),
            )
        })?;

        if num_edges == 0 {
            let (cs_x, cs_y) = match coord_mode {
                CoordMode::PlanarMetres => (search_radius_m_hint, search_radius_m_hint),
                CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => {
                    let dlat = ((search_radius_m_hint / WGS84_MEAN_RADIUS_M).to_degrees() * 1.02)
                        .max(1.0e-7);
                    (dlat, dlat)
                }
            };
            return Ok(Self {
                coord_mode,
                num_edges: 0,
                origin_x: 0.0,
                origin_y: 0.0,
                cell_size_x: cs_x,
                cell_size_y: cs_y,
                nx: 1,
                ny: 1,
                fallback_full_scan: false,
                cell_offsets: vec![0, 0],
                cell_edge_ids: Vec::new(),
            });
        }

        let is_geodetic = matches!(
            coord_mode,
            CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid
        );
        let x1 = net.x1();
        let y1 = net.y1();
        let x2 = net.x2();
        let y2 = net.y2();

        let mut net_min_x = f64::INFINITY;
        let mut net_max_x = f64::NEG_INFINITY;
        let mut net_min_y = f64::INFINITY;
        let mut net_max_y = f64::NEG_INFINITY;
        let mut needs_fallback = false;

        for eid in 0..num_edges {
            let ex0 = x1[eid].min(x2[eid]);
            let ex1 = x1[eid].max(x2[eid]);
            let ey0 = y1[eid].min(y2[eid]);
            let ey1 = y1[eid].max(y2[eid]);
            net_min_x = net_min_x.min(ex0);
            net_max_x = net_max_x.max(ex1);
            net_min_y = net_min_y.min(ey0);
            net_max_y = net_max_y.max(ey1);
            if is_geodetic && (ey0 < -89.0 || ey1 > 89.0 || (ex1 - ex0) > 180.0) {
                needs_fallback = true;
            }
        }

        let extent_x = net_max_x - net_min_x;
        let extent_y = net_max_y - net_min_y;
        if !extent_x.is_finite() || !extent_y.is_finite() || (is_geodetic && extent_x > 350.0) {
            needs_fallback = true;
        }

        if needs_fallback {
            let origin_x = if is_geodetic {
                net_min_x.min(-180.0)
            } else {
                net_min_x
            };
            let origin_y = if is_geodetic {
                net_min_y.min(-90.0)
            } else {
                net_min_y
            };
            let cell_size_x = if is_geodetic {
                (net_max_x.max(180.0) - origin_x).max(360.0) * (1.0 + 1.0e-9)
            } else {
                search_radius_m_hint.max(1.0)
            };
            let cell_size_y = if is_geodetic {
                (net_max_y.max(90.0) - origin_y).max(180.0) * (1.0 + 1.0e-9)
            } else {
                search_radius_m_hint.max(1.0)
            };
            let cell_edge_ids: Vec<u32> = (0..num_edges_u32).collect();
            return Ok(Self {
                coord_mode,
                num_edges,
                origin_x,
                origin_y,
                cell_size_x,
                cell_size_y,
                nx: 1,
                ny: 1,
                fallback_full_scan: true,
                cell_offsets: vec![0, num_edges_u32],
                cell_edge_ids,
            });
        }

        let effective_max_cells = max_cells.min((u32::MAX as usize) - 1);
        let extent_x = extent_x.max(0.0);
        let extent_y = extent_y.max(0.0);

        let (min_cell_x, min_cell_y) = match coord_mode {
            CoordMode::PlanarMetres => (search_radius_m_hint, search_radius_m_hint),
            CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => {
                let dlat =
                    ((search_radius_m_hint / WGS84_MEAN_RADIUS_M).to_degrees() * 1.02).max(1.0e-7);
                let max_abs_lat = net_min_y.abs().max(net_max_y.abs()).min(89.0);
                let cos_lat = max_abs_lat.to_radians().cos().max(0.05);
                let dlon = (dlat / cos_lat).max(1.0e-7);
                (dlon, dlat)
            }
        };

        let max_dim = (effective_max_cells as f64).sqrt().floor().max(1.0);
        let mut cell_size_x = min_cell_x.max(extent_x / max_dim);
        let mut cell_size_y = min_cell_y.max(extent_y / max_dim);

        let compute_dim = |extent: f64, cs: f64| -> usize {
            if extent <= 0.0 {
                1
            } else {
                let raw = (extent / cs).ceil();
                if raw >= effective_max_cells as f64 {
                    effective_max_cells
                } else {
                    (raw as usize).max(1)
                }
            }
        };

        let mut nx = compute_dim(extent_x, cell_size_x);
        let mut ny = compute_dim(extent_y, cell_size_y);

        while nx.saturating_mul(ny) > effective_max_cells {
            let ratio = ((nx as f64) * (ny as f64)) / (effective_max_cells as f64);
            let scale = ratio.sqrt().max(1.05);
            cell_size_x *= scale;
            cell_size_y *= scale;
            nx = compute_dim(extent_x, cell_size_x);
            ny = compute_dim(extent_y, cell_size_y);
        }

        let origin_x = net_min_x;
        let origin_y = net_min_y;
        // Pad upper grid boundary by a tiny relative margin so `net_max` strictly maps into `< nx` / `< ny`.
        if origin_x + (nx as f64) * cell_size_x <= net_max_x {
            let step = if extent_x > 0.0 {
                (extent_x / (nx as f64)) * (1.0 + 1.0e-9)
            } else {
                cell_size_x
            };
            cell_size_x = cell_size_x.max(step + 1.0e-12 * (1.0 + net_max_x.abs()));
        }
        if origin_y + (ny as f64) * cell_size_y <= net_max_y {
            let step = if extent_y > 0.0 {
                (extent_y / (ny as f64)) * (1.0 + 1.0e-9)
            } else {
                cell_size_y
            };
            cell_size_y = cell_size_y.max(step + 1.0e-12 * (1.0 + net_max_y.abs()));
        }

        let num_cells = nx * ny;
        let mut cell_counts = vec![0_u32; num_cells];
        for eid in 0..num_edges {
            let (cx0, cx1) =
                edge_axis_cell_span(x1[eid].min(x2[eid]), x1[eid].max(x2[eid]), origin_x, cell_size_x, nx);
            let (cy0, cy1) =
                edge_axis_cell_span(y1[eid].min(y2[eid]), y1[eid].max(y2[eid]), origin_y, cell_size_y, ny);
            for cy in cy0..=cy1 {
                let row_base = cy * nx;
                for cx in cx0..=cx1 {
                    let c = row_base + cx;
                    cell_counts[c] = cell_counts[c].checked_add(1).ok_or_else(|| {
                        MobilityError::new(
                            ErrorCode::DeviceMemoryExhausted,
                            "spatial grid cell edge count overflowed u32",
                        )
                    })?;
                }
            }
        }

        let mut cell_offsets = Vec::with_capacity(num_cells + 1);
        cell_offsets.push(0_u32);
        let mut running = 0_u64;
        for &cnt in &cell_counts {
            running += u64::from(cnt);
            let off_u32 = u32::try_from(running).map_err(|_| {
                MobilityError::new(
                    ErrorCode::DeviceMemoryExhausted,
                    format!("spatial grid total cell_edge_ids ({running}) exceeds 32-bit CSR range"),
                )
            })?;
            cell_offsets.push(off_u32);
        }

        let total_entries = running as usize;
        let mut write_cursor = cell_offsets[..num_cells].to_vec();
        let mut cell_edge_ids = vec![0_u32; total_entries];

        // Iterating `eid` strictly ascending populates every cell's slice in ascending order without post-sorting.
        for eid in 0..num_edges {
            let (cx0, cx1) =
                edge_axis_cell_span(x1[eid].min(x2[eid]), x1[eid].max(x2[eid]), origin_x, cell_size_x, nx);
            let (cy0, cy1) =
                edge_axis_cell_span(y1[eid].min(y2[eid]), y1[eid].max(y2[eid]), origin_y, cell_size_y, ny);
            let eid_u32 = eid as u32;
            for cy in cy0..=cy1 {
                let row_base = cy * nx;
                for cx in cx0..=cx1 {
                    let c = row_base + cx;
                    let slot = write_cursor[c] as usize;
                    cell_edge_ids[slot] = eid_u32;
                    write_cursor[c] += 1;
                }
            }
        }

        Ok(Self {
            coord_mode,
            num_edges,
            origin_x,
            origin_y,
            cell_size_x,
            cell_size_y,
            nx: nx as u32,
            ny: ny as u32,
            fallback_full_scan: false,
            cell_offsets,
            cell_edge_ids,
        })
    }

    #[inline]
    pub fn coord_mode(&self) -> CoordMode {
        self.coord_mode
    }

    #[inline]
    pub fn num_edges(&self) -> usize {
        self.num_edges
    }

    #[inline]
    pub fn origin_x(&self) -> f64 {
        self.origin_x
    }

    #[inline]
    pub fn origin_y(&self) -> f64 {
        self.origin_y
    }

    #[inline]
    pub fn cell_size_x(&self) -> f64 {
        self.cell_size_x
    }

    #[inline]
    pub fn cell_size_y(&self) -> f64 {
        self.cell_size_y
    }

    #[inline]
    pub fn nx(&self) -> u32 {
        self.nx
    }

    #[inline]
    pub fn ny(&self) -> u32 {
        self.ny
    }

    #[inline]
    pub fn num_cells(&self) -> usize {
        (self.nx as usize) * (self.ny as usize)
    }

    #[inline]
    pub fn fallback_full_scan(&self) -> bool {
        self.fallback_full_scan
    }

    #[inline]
    pub fn cell_offsets(&self) -> &[u32] {
        &self.cell_offsets
    }

    #[inline]
    pub fn cell_edge_ids(&self) -> &[u32] {
        &self.cell_edge_ids
    }

    /// Return the ascending slice of `edge_id`s overlapping cell `(cx, cy)`, or `&[]` if out of bounds.
    #[inline]
    pub fn cell_edges(&self, cx: u32, cy: u32) -> &[u32] {
        if cx >= self.nx || cy >= self.ny {
            return &[];
        }
        let idx = (cy as usize) * (self.nx as usize) + (cx as usize);
        let start = self.cell_offsets[idx] as usize;
        let end = self.cell_offsets[idx + 1] as usize;
        &self.cell_edge_ids[start..end]
    }
}

#[inline]
fn edge_axis_cell_span(
    min_v: f64,
    max_v: f64,
    origin: f64,
    cell_size: f64,
    dim: usize,
) -> (usize, usize) {
    let f0 = (min_v - origin) / cell_size;
    let f1 = (max_v - origin) / cell_size;
    let c0 = if f0 <= 0.0 {
        0
    } else if f0 >= (dim - 1) as f64 {
        dim - 1
    } else {
        f0.floor() as usize
    };
    let c1 = if f1 <= 0.0 {
        0
    } else if f1 >= (dim - 1) as f64 {
        dim - 1
    } else {
        f1.floor() as usize
    };
    (c0, c1.max(c0))
}

#[derive(Clone, Copy, Debug)]
enum GridQueryPlan {
    Empty,
    FullScan,
    Window {
        cx_min: u32,
        cx_max: u32,
        cy_min: u32,
        cy_max: u32,
    },
}

#[inline]
fn plan_grid_query(
    grid: &RoadSpatialGridCsr,
    px: f64,
    py: f64,
    search_radius_m: f64,
) -> GridQueryPlan {
    if grid.num_edges == 0
        || !px.is_finite()
        || !py.is_finite()
        || search_radius_m.is_nan()
        || search_radius_m < 0.0
    {
        return GridQueryPlan::Empty;
    }
    if !search_radius_m.is_finite()
        || grid.fallback_full_scan
        || grid.nx == 0
        || grid.ny == 0
        || !grid.origin_x.is_finite()
        || !grid.origin_y.is_finite()
        || !grid.cell_size_x.is_finite()
        || grid.cell_size_x <= 0.0
        || !grid.cell_size_y.is_finite()
        || grid.cell_size_y <= 0.0
    {
        return GridQueryPlan::FullScan;
    }

    let (rx_opt, ry) = match grid.coord_mode {
        CoordMode::PlanarMetres => (Some(search_radius_m), search_radius_m),
        CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => {
            if py.abs() > 89.0 {
                return GridQueryPlan::FullScan;
            }
            let dlat_deg = (search_radius_m / WGS84_MEAN_RADIUS_M).to_degrees() * 1.02;
            if !dlat_deg.is_finite() || dlat_deg >= 180.0 {
                return GridQueryPlan::FullScan;
            }
            if py.abs() >= 85.0 {
                (None, dlat_deg)
            } else {
                let cos_lat = py.to_radians().cos().max(0.05);
                let dlon_deg = dlat_deg / cos_lat;
                if !dlon_deg.is_finite()
                    || dlon_deg >= 180.0
                    || (px - dlon_deg) < -180.0
                    || (px + dlon_deg) > 180.0
                {
                    return GridQueryPlan::FullScan;
                }
                (Some(dlon_deg), dlat_deg)
            }
        }
    };

    // Guard ULP boundary discrepancies between `px +- r` and edge AABB cell boundaries.
    let pad_y = 1.0e-9 * (1.0 + py.abs() + ry);
    let fy_min = ((py - ry - pad_y - grid.origin_y) / grid.cell_size_y) - 1.0e-7;
    let fy_max = ((py + ry + pad_y - grid.origin_y) / grid.cell_size_y) + 1.0e-7;
    if fy_max < 0.0 || fy_min >= f64::from(grid.ny) {
        return GridQueryPlan::Empty;
    }
    let cy_min = if fy_min <= 0.0 {
        0
    } else if fy_min >= f64::from(grid.ny - 1) {
        grid.ny - 1
    } else {
        fy_min.floor() as u32
    };
    let cy_max = if fy_max >= f64::from(grid.ny - 1) {
        grid.ny - 1
    } else if fy_max <= 0.0 {
        0
    } else {
        (fy_max.floor() as u32).max(cy_min)
    };

    let (cx_min, cx_max) = match rx_opt {
        Some(rx) => {
            let pad_x = 1.0e-9 * (1.0 + px.abs() + rx);
            let fx_min = ((px - rx - pad_x - grid.origin_x) / grid.cell_size_x) - 1.0e-7;
            let fx_max = ((px + rx + pad_x - grid.origin_x) / grid.cell_size_x) + 1.0e-7;
            if fx_max < 0.0 || fx_min >= f64::from(grid.nx) {
                return GridQueryPlan::Empty;
            }
            let x0 = if fx_min <= 0.0 {
                0
            } else if fx_min >= f64::from(grid.nx - 1) {
                grid.nx - 1
            } else {
                fx_min.floor() as u32
            };
            let x1 = if fx_max >= f64::from(grid.nx - 1) {
                grid.nx - 1
            } else if fx_max <= 0.0 {
                0
            } else {
                (fx_max.floor() as u32).max(x0)
            };
            (x0, x1)
        }
        None => (0, grid.nx - 1),
    };

    GridQueryPlan::Window {
        cx_min,
        cx_max,
        cy_min,
        cy_max,
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn edge_bbox_may_intersect(
    mode: CoordMode,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    px: f64,
    py: f64,
    radius_m: f64,
) -> bool {
    let min_x = x1.min(x2);
    let max_x = x1.max(x2);
    let min_y = y1.min(y2);
    let max_y = y1.max(y2);
    match mode {
        CoordMode::PlanarMetres => {
            px >= min_x - radius_m
                && px <= max_x + radius_m
                && py >= min_y - radius_m
                && py <= max_y + radius_m
        }
        CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => {
            let dlat_deg = (radius_m / WGS84_MEAN_RADIUS_M).to_degrees() * 1.02;
            if py < min_y - dlat_deg || py > max_y + dlat_deg {
                return false;
            }
            if py.abs() < 85.0 {
                let cos_lat = py.to_radians().cos().max(0.05);
                let dlon_deg = dlat_deg / cos_lat;
                if px < min_x - dlon_deg || px > max_x + dlon_deg {
                    return false;
                }
            }
            true
        }
    }
}

#[inline]
fn evaluate_sorted_edge_slice(
    net: &RoadNetworkCsr,
    sorted_edge_ids: &[u32],
    px: f64,
    py: f64,
    search_radius_m: f64,
    sigma_z_m: f64,
    max_candidates: usize,
) -> Vec<CandidateMatch> {
    let mut best: Vec<CandidateMatch> = Vec::with_capacity(max_candidates.min(32));
    let mut radius_bound = search_radius_m;
    let mode = net.coord_mode();
    let x1 = net.x1();
    let y1 = net.y1();
    let x2 = net.x2();
    let y2 = net.y2();

    for &eid_u32 in sorted_edge_ids {
        let eid = eid_u32 as usize;
        if !edge_bbox_may_intersect(
            mode,
            x1[eid],
            y1[eid],
            x2[eid],
            y2[eid],
            px,
            py,
            radius_bound,
        ) {
            continue;
        }
        let cand = net.project_point_to_edge(eid, px, py, sigma_z_m);
        if cand.dist_perp_m > radius_bound {
            continue;
        }
        let pos = best.partition_point(|c| {
            c.dist_perp_m < cand.dist_perp_m
                || (c.dist_perp_m == cand.dist_perp_m && c.edge_id < cand.edge_id)
        });
        if pos < max_candidates {
            if best.len() == max_candidates {
                best.pop();
            }
            best.insert(pos, cand);
            if best.len() == max_candidates {
                radius_bound = best[max_candidates - 1].dist_perp_m;
            }
        }
    }
    best
}

/// Return up to `max_candidates` nearest segments within `search_radius_m` using `grid`, sorted by `(dist_perp_m, edge_id)`.
pub fn find_candidates_indexed(
    net: &RoadNetworkCsr,
    grid: &RoadSpatialGridCsr,
    px: f64,
    py: f64,
    search_radius_m: f64,
    sigma_z_m: f64,
    max_candidates: usize,
) -> Vec<CandidateMatch> {
    if max_candidates == 0 || net.num_edges() == 0 || search_radius_m < 0.0 || search_radius_m.is_nan() {
        return Vec::new();
    }
    if grid.coord_mode != net.coord_mode() || grid.num_edges != net.num_edges() {
        return net.find_candidates(px, py, max_candidates, search_radius_m, sigma_z_m);
    }

    match plan_grid_query(grid, px, py, search_radius_m) {
        GridQueryPlan::Empty => Vec::new(),
        GridQueryPlan::FullScan => {
            net.find_candidates(px, py, max_candidates, search_radius_m, sigma_z_m)
        }
        GridQueryPlan::Window {
            cx_min,
            cx_max,
            cy_min,
            cy_max,
        } => {
            if cx_min == cx_max && cy_min == cy_max {
                let slice = grid.cell_edges(cx_min, cy_min);
                return evaluate_sorted_edge_slice(
                    net,
                    slice,
                    px,
                    py,
                    search_radius_m,
                    sigma_z_m,
                    max_candidates,
                );
            }

            let nx_usize = grid.nx as usize;
            let mut total_slots = 0_usize;
            for cy in cy_min..=cy_max {
                let row_base = (cy as usize) * nx_usize;
                let start = grid.cell_offsets[row_base + (cx_min as usize)] as usize;
                let end = grid.cell_offsets[row_base + (cx_max as usize) + 1] as usize;
                total_slots += end - start;
            }
            if total_slots == 0 {
                return Vec::new();
            }
            if total_slots > net.num_edges() {
                return net.find_candidates(px, py, max_candidates, search_radius_m, sigma_z_m);
            }

            let mut dedup_edges = Vec::with_capacity(total_slots);
            for cy in cy_min..=cy_max {
                let row_base = (cy as usize) * nx_usize;
                let start = grid.cell_offsets[row_base + (cx_min as usize)] as usize;
                let end = grid.cell_offsets[row_base + (cx_max as usize) + 1] as usize;
                dedup_edges.extend_from_slice(&grid.cell_edge_ids[start..end]);
            }
            dedup_edges.sort_unstable();
            dedup_edges.dedup();

            evaluate_sorted_edge_slice(
                net,
                &dedup_edges,
                px,
                py,
                search_radius_m,
                sigma_z_m,
                max_candidates,
            )
        }
    }
}

/// Per-worker reusable generation-stamped workspace for multi-cell edge deduplication.
struct GridEdgeDedupScratch {
    edge_stamp: Vec<u32>,
    cur_edge_stamp: u32,
    dedup_edges: Vec<u32>,
}

impl GridEdgeDedupScratch {
    fn new(num_edges: usize) -> Self {
        Self {
            edge_stamp: vec![0; num_edges],
            cur_edge_stamp: 0,
            dedup_edges: Vec::with_capacity(64),
        }
    }

    #[inline]
    fn next_edge_generation(&mut self) {
        self.cur_edge_stamp = self.cur_edge_stamp.wrapping_add(1);
        if self.cur_edge_stamp == 0 {
            self.edge_stamp.fill(0);
            self.cur_edge_stamp = 1;
        }
        self.dedup_edges.clear();
    }
}

fn find_candidates_with_scratch(
    net: &RoadNetworkCsr,
    grid: &RoadSpatialGridCsr,
    scratch: &mut GridEdgeDedupScratch,
    px: f64,
    py: f64,
    cfg: &MapMatchConfig,
) -> Vec<CandidateMatch> {
    let search_radius_m = cfg.search_radius_m;
    let sigma_z_m = cfg.sigma_z_m;
    let max_candidates = cfg.max_candidates;
    if max_candidates == 0 || net.num_edges() == 0 || search_radius_m < 0.0 || search_radius_m.is_nan() {
        return Vec::new();
    }
    match plan_grid_query(grid, px, py, search_radius_m) {
        GridQueryPlan::Empty => Vec::new(),
        GridQueryPlan::FullScan => {
            net.find_candidates(px, py, max_candidates, search_radius_m, sigma_z_m)
        }
        GridQueryPlan::Window {
            cx_min,
            cx_max,
            cy_min,
            cy_max,
        } => {
            if cx_min == cx_max && cy_min == cy_max {
                let slice = grid.cell_edges(cx_min, cy_min);
                return evaluate_sorted_edge_slice(
                    net,
                    slice,
                    px,
                    py,
                    search_radius_m,
                    sigma_z_m,
                    max_candidates,
                );
            }

            let nx_usize = grid.nx as usize;
            let mut total_slots = 0_usize;
            for cy in cy_min..=cy_max {
                let row_base = (cy as usize) * nx_usize;
                let start = grid.cell_offsets[row_base + (cx_min as usize)] as usize;
                let end = grid.cell_offsets[row_base + (cx_max as usize) + 1] as usize;
                total_slots += end - start;
            }
            if total_slots == 0 {
                return Vec::new();
            }
            if total_slots > net.num_edges() {
                return net.find_candidates(px, py, max_candidates, search_radius_m, sigma_z_m);
            }

            scratch.next_edge_generation();
            let stamp = scratch.cur_edge_stamp;
            for cy in cy_min..=cy_max {
                let row_base = (cy as usize) * nx_usize;
                let start = grid.cell_offsets[row_base + (cx_min as usize)] as usize;
                let end = grid.cell_offsets[row_base + (cx_max as usize) + 1] as usize;
                for &eid in &grid.cell_edge_ids[start..end] {
                    let e_idx = eid as usize;
                    if scratch.edge_stamp[e_idx] != stamp {
                        scratch.edge_stamp[e_idx] = stamp;
                        scratch.dedup_edges.push(eid);
                    }
                }
            }
            scratch.dedup_edges.sort_unstable();

            evaluate_sorted_edge_slice(
                net,
                &scratch.dedup_edges,
                px,
                py,
                search_radius_m,
                sigma_z_m,
                max_candidates,
            )
        }
    }
}

/// Map-match all trajectories in `buf` onto `net` in parallel using `grid` for `O(1)` spatial candidate lookup.
pub fn map_match_trajectories_indexed(
    buf: &TrajectoryBuffer,
    net: &RoadNetworkCsr,
    grid: &RoadSpatialGridCsr,
    cfg: &MapMatchConfig,
) -> Result<MapMatchResult> {
    cfg.validate()?;
    if buf.coord_mode() != net.coord_mode() {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "TrajectoryBuffer and RoadNetworkCsr must share the same CoordMode",
        ));
    }
    if grid.coord_mode() != net.coord_mode() || grid.num_edges() != net.num_edges() {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "RoadSpatialGridCsr must match RoadNetworkCsr CoordMode and edge count",
        ));
    }

    map_match_with_worker_scratch(
        buf,
        net,
        cfg,
        || GridEdgeDedupScratch::new(net.num_edges()),
        |edge_scratch, px, py| find_candidates_with_scratch(net, grid, edge_scratch, px, py, cfg),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RefusalClass;
    use crate::mapmatch::{map_match_trajectories, RoadEdge};

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn next_f64_unit(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
        }

        fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next_f64_unit()
        }
    }

    /// Build a `25 x 25` intersection grid (`2,400` orthogonal bidirectional edges + `100` diagonal
    /// bidirectional arterials = `2,500` directed edges) in `PlanarMetres` or geographic `CoordMode`.
    fn build_25x25_road_network_2500_edges(mode: CoordMode) -> RoadNetworkCsr {
        let rows = 25_usize;
        let cols = 25_usize;
        let nid = |r: usize, c: usize| -> u32 { (r * cols + c) as u32 };
        let coord = |r: usize, c: usize| -> (f64, f64) {
            match mode {
                CoordMode::PlanarMetres => (c as f64 * 80.0, r as f64 * 80.0),
                CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => {
                    (-74.000 + (c as f64) * 0.0010, 40.730 + (r as f64) * 0.0008)
                }
            }
        };

        let mut edges = Vec::with_capacity(2_500);
        for r in 0..rows {
            for c in 0..cols {
                let u = nid(r, c);
                let (ux, uy) = coord(r, c);
                if c + 1 < cols {
                    let v = nid(r, c + 1);
                    let (vx, vy) = coord(r, c + 1);
                    edges.push(RoadEdge::from_coords(mode, u, v, ux, uy, vx, vy));
                    edges.push(RoadEdge::from_coords(mode, v, u, vx, vy, ux, uy));
                }
                if r + 1 < rows {
                    let v = nid(r + 1, c);
                    let (vx, vy) = coord(r + 1, c);
                    edges.push(RoadEdge::from_coords(mode, u, v, ux, uy, vx, vy));
                    edges.push(RoadEdge::from_coords(mode, v, u, vx, vy, ux, uy));
                }
            }
        }
        // Add 50 bidirectional diagonal boulevards (`100` directed edges -> `2,500` total edges).
        let mut diag_pairs = 0_usize;
        'outer: for r in 0..(rows - 1) {
            for c in 0..(cols - 1) {
                if (r * 7 + c * 3) % 11 == 0 {
                    let u = nid(r, c);
                    let v = nid(r + 1, c + 1);
                    let (ux, uy) = coord(r, c);
                    let (vx, vy) = coord(r + 1, c + 1);
                    edges.push(RoadEdge::from_coords(mode, u, v, ux, uy, vx, vy));
                    edges.push(RoadEdge::from_coords(mode, v, u, vx, vy, ux, uy));
                    diag_pairs += 1;
                    if diag_pairs == 50 {
                        break 'outer;
                    }
                }
            }
        }
        assert_eq!(edges.len(), 2_500);
        RoadNetworkCsr::new(rows * cols, edges, mode).unwrap()
    }

    fn assert_candidates_bit_identical(lhs: &[CandidateMatch], rhs: &[CandidateMatch]) {
        assert_eq!(lhs.len(), rhs.len(), "candidate count mismatch");
        for (idx, (a, b)) in lhs.iter().zip(rhs.iter()).enumerate() {
            assert_eq!(a.edge_id, b.edge_id, "edge_id mismatch at slot {idx}");
            assert_eq!(
                a.dist_perp_m.to_bits(),
                b.dist_perp_m.to_bits(),
                "dist_perp_m bit mismatch at slot {idx}: {} vs {}",
                a.dist_perp_m,
                b.dist_perp_m
            );
            assert_eq!(
                a.offset_m.to_bits(),
                b.offset_m.to_bits(),
                "offset_m bit mismatch at slot {idx}"
            );
            assert_eq!(
                a.snapped_x.to_bits(),
                b.snapped_x.to_bits(),
                "snapped_x bit mismatch at slot {idx}"
            );
            assert_eq!(
                a.snapped_y.to_bits(),
                b.snapped_y.to_bits(),
                "snapped_y bit mismatch at slot {idx}"
            );
            assert_eq!(
                a.log_emission.to_bits(),
                b.log_emission.to_bits(),
                "log_emission bit mismatch at slot {idx}"
            );
        }
    }

    fn assert_map_match_results_bit_identical(lhs: &MapMatchResult, rhs: &MapMatchResult) {
        assert_eq!(lhs.traj_offsets, rhs.traj_offsets);
        assert_eq!(lhs.matched_edge_ids, rhs.matched_edge_ids);
        assert_eq!(lhs.broken_transitions, rhs.broken_transitions);
        assert_eq!(lhs.snapped_x.len(), rhs.snapped_x.len());
        for i in 0..lhs.snapped_x.len() {
            if lhs.snapped_x[i].is_nan() {
                assert!(rhs.snapped_x[i].is_nan(), "expected NaN snapped_x at {i}");
            } else {
                assert_eq!(lhs.snapped_x[i].to_bits(), rhs.snapped_x[i].to_bits());
            }
            if lhs.snapped_y[i].is_nan() {
                assert!(rhs.snapped_y[i].is_nan(), "expected NaN snapped_y at {i}");
            } else {
                assert_eq!(lhs.snapped_y[i].to_bits(), rhs.snapped_y[i].to_bits());
            }
        }
        for i in 0..lhs.log_likelihood.len() {
            assert_eq!(
                lhs.log_likelihood[i].to_bits(),
                rhs.log_likelihood[i].to_bits(),
                "log_likelihood mismatch at trajectory {i}"
            );
        }
    }

    #[test]
    fn csr_grid_invariants_and_max_cells_cap_hold_from_urban_clips_to_countries() {
        let net = build_25x25_road_network_2500_edges(CoordMode::PlanarMetres);
        for max_cells in [1_usize, 7, 16, 64, 500, DEFAULT_MAX_GRID_CELLS] {
            let grid = RoadSpatialGridCsr::build(&net, 50.0, max_cells).unwrap();
            assert!(grid.num_cells() <= max_cells);
            assert_eq!(grid.cell_offsets().len(), grid.num_cells() + 1);
            assert_eq!(grid.cell_offsets()[0], 0);
            assert_eq!(
                *grid.cell_offsets().last().unwrap() as usize,
                grid.cell_edge_ids().len()
            );
            for cy in 0..grid.ny() {
                for cx in 0..grid.nx() {
                    let slice = grid.cell_edges(cx, cy);
                    for w in slice.windows(2) {
                        assert!(
                            w[0] < w[1],
                            "cell ({cx}, {cy}) edge IDs must be strictly ascending"
                        );
                    }
                }
            }
        }

        // Country-scale network (`1,200 km x 900 km`) with 50 m hint auto-scales cell size without exceeding `DEFAULT_MAX_GRID_CELLS`.
        let country_edges = vec![
            RoadEdge::from_coords(CoordMode::PlanarMetres, 0, 1, 0.0, 0.0, 1_000.0, 500.0),
            RoadEdge::from_coords(
                CoordMode::PlanarMetres,
                1,
                2,
                1_199_000.0,
                899_500.0,
                1_200_000.0,
                900_000.0,
            ),
        ];
        let country_net = RoadNetworkCsr::new(3, country_edges, CoordMode::PlanarMetres).unwrap();
        let country_grid = RoadSpatialGridCsr::from_network(&country_net, 50.0).unwrap();
        assert!(country_grid.num_cells() <= DEFAULT_MAX_GRID_CELLS);
        assert!(country_grid.cell_size_x() >= 1_200_000.0 / 512.0);
        assert!(country_grid.cell_size_y() >= 900_000.0 / 512.0);
    }

    #[test]
    fn planar_2500_edge_grid_matches_find_candidates_and_viterbi_bit_for_bit() {
        let net = build_25x25_road_network_2500_edges(CoordMode::PlanarMetres);
        let grid = RoadSpatialGridCsr::from_network(&net, 50.0).unwrap();
        let grid_coarse = RoadSpatialGridCsr::build(&net, 50.0, 36).unwrap();

        let mut rng = SplitMix64::new(0x5eed_cafe_d00d_f00d);
        for case_idx in 0..1_000_usize {
            let (px, py) = if case_idx < 50 {
                // Exact intersection and midpoint stress cases with multi-edge ties.
                let gx = ((case_idx % 25) as f64) * 80.0;
                let gy = (((case_idx / 2) % 25) as f64) * 80.0;
                (gx + ((case_idx % 3) as f64 - 1.0) * 40.0, gy)
            } else if case_idx < 100 {
                // Far-outside and boundary queries.
                (rng.range_f64(-500.0, 2_500.0), rng.range_f64(-500.0, 2_500.0))
            } else {
                (rng.range_f64(-80.0, 2_000.0), rng.range_f64(-80.0, 2_000.0))
            };
            let radius = [15.0, 50.0, 120.0, 300.0][case_idx % 4];
            let k = [1_usize, 4, 8, 24][case_idx % 4];
            let sigma = 4.07;

            let expected = net.find_candidates(px, py, k, radius, sigma);
            let actual = find_candidates_indexed(&net, &grid, px, py, radius, sigma, k);
            let actual_coarse =
                find_candidates_indexed(&net, &grid_coarse, px, py, radius, sigma, k);
            assert_candidates_bit_identical(&actual, &expected);
            assert_candidates_bit_identical(&actual_coarse, &expected);
        }

        // Multi-trajectory noisy traces including an empty track, unmatched outliers, and turns.
        let mut offsets = vec![0_i64, 0];
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let mut ts = Vec::new();
        for tr in 0..12_usize {
            let base_r = (tr % 20) + 1;
            let base_c = (tr * 2) % 18 + 1;
            for step in 0..15_usize {
                let (px, py) = if step == 7 && tr % 4 == 3 {
                    (-600.0, -600.0) // Unmatched outlier breaking the Viterbi sub-chain.
                } else if step < 8 {
                    (
                        (base_c as f64 * 80.0) + (step as f64 * 25.0) + rng.range_f64(-9.0, 9.0),
                        (base_r as f64 * 80.0) + rng.range_f64(-9.0, 9.0),
                    )
                } else {
                    (
                        (base_c as f64 * 80.0) + 175.0 + rng.range_f64(-9.0, 9.0),
                        (base_r as f64 * 80.0) + ((step - 7) as f64 * 25.0) + rng.range_f64(-9.0, 9.0),
                    )
                };
                xs.push(px);
                ys.push(py);
                ts.push((step as i64) * 2_000_000_000);
            }
            offsets.push(xs.len() as i64);
        }

        let buf = TrajectoryBuffer::new(offsets, xs, ys, ts, None, CoordMode::PlanarMetres).unwrap();
        let cfg = MapMatchConfig {
            sigma_z_m: 5.0,
            beta_m: 6.0,
            search_radius_m: 65.0,
            max_candidates: 8,
            max_detour_m: 400.0,
            max_settled_nodes: 128,
            reverse_tolerance_m: 1.5,
        };
        let expected_mm = map_match_trajectories(&buf, &net, &cfg).unwrap();
        let actual_mm = map_match_trajectories_indexed(&buf, &net, &grid, &cfg).unwrap();
        assert_map_match_results_bit_identical(&actual_mm, &expected_mm);
    }

    #[test]
    fn wgs84_2500_edge_grid_and_polar_antimeridian_fallbacks_preserve_exact_parity() {
        for mode in [CoordMode::Wgs84Sphere, CoordMode::Wgs84Ellipsoid] {
            let net = build_25x25_road_network_2500_edges(mode);
            let grid = RoadSpatialGridCsr::from_network(&net, 60.0).unwrap();
            assert!(!grid.fallback_full_scan());

            let mut rng = SplitMix64::new(0x9988_7766_5544_3322);
            for case_idx in 0..500_usize {
                let px = rng.range_f64(-74.003, -73.973);
                let py = rng.range_f64(40.728, 40.752);
                let radius = [25.0, 60.0, 140.0][case_idx % 3];
                let k = [1_usize, 6, 12][case_idx % 3];
                let expected = net.find_candidates(px, py, k, radius, 4.5);
                let actual = find_candidates_indexed(&net, &grid, px, py, radius, 4.5, k);
                assert_candidates_bit_identical(&actual, &expected);
            }

            let mut offsets = vec![0_i64];
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            let mut ts = Vec::new();
            for tr in 0..8_usize {
                let base_lon = -73.998 + (tr as f64) * 0.002;
                let base_lat = 40.732 + (tr as f64) * 0.0015;
                for step in 0..10_usize {
                    xs.push(base_lon + (step as f64) * 0.00025 + rng.range_f64(-0.00008, 0.00008));
                    ys.push(base_lat + rng.range_f64(-0.00008, 0.00008));
                    ts.push((step as i64) * 3_000_000_000);
                }
                offsets.push(xs.len() as i64);
            }
            let buf = TrajectoryBuffer::new(offsets, xs, ys, ts, None, mode).unwrap();
            let cfg = MapMatchConfig {
                search_radius_m: 75.0,
                max_candidates: 8,
                ..MapMatchConfig::default()
            };
            let expected_mm = map_match_trajectories(&buf, &net, &cfg).unwrap();
            let actual_mm = map_match_trajectories_indexed(&buf, &net, &grid, &cfg).unwrap();
            assert_map_match_results_bit_identical(&actual_mm, &expected_mm);
        }

        // High-latitude (`85..=89 deg` and `> 89 deg`) and antimeridian (`+-179.999 deg`) fallback verification.
        let polar_edges = vec![
            RoadEdge::from_coords(CoordMode::Wgs84Sphere, 0, 1, 10.0, 86.0, 10.02, 86.0),
            RoadEdge::from_coords(CoordMode::Wgs84Sphere, 1, 2, 10.02, 86.0, 10.02, 89.4),
        ];
        let polar_net = RoadNetworkCsr::new(3, polar_edges, CoordMode::Wgs84Sphere).unwrap();
        let polar_grid = RoadSpatialGridCsr::from_network(&polar_net, 80.0).unwrap();
        assert!(polar_grid.fallback_full_scan());
        for &(px, py) in &[(10.01, 86.0001), (10.02, 89.2), (-179.9999, 86.0)] {
            let expected = polar_net.find_candidates(px, py, 4, 200.0, 5.0);
            let actual = find_candidates_indexed(&polar_net, &polar_grid, px, py, 200.0, 5.0, 4);
            assert_candidates_bit_identical(&actual, &expected);
        }

        // Sub-polar network (`86 deg`, not triggering build-time fallback) queried in `85..=89 deg`, `> 89 deg`, and near `+-180 deg`.
        let high_lat_edges = vec![
            RoadEdge::from_coords(CoordMode::Wgs84Sphere, 0, 1, 179.998, 86.0, 179.999, 86.001),
            RoadEdge::from_coords(CoordMode::Wgs84Sphere, 1, 0, 179.999, 86.001, 179.998, 86.0),
        ];
        let high_lat_net = RoadNetworkCsr::new(2, high_lat_edges, CoordMode::Wgs84Sphere).unwrap();
        let high_lat_grid = RoadSpatialGridCsr::from_network(&high_lat_net, 80.0).unwrap();
        assert!(!high_lat_grid.fallback_full_scan());
        for &(px, py) in &[(179.9985, 86.0005), (179.9999, 84.0), (179.9985, 89.5)] {
            let expected = high_lat_net.find_candidates(px, py, 4, 500.0, 5.0);
            let actual =
                find_candidates_indexed(&high_lat_net, &high_lat_grid, px, py, 500.0, 5.0, 4);
            assert_candidates_bit_identical(&actual, &expected);
        }
    }

    #[test]
    fn validation_rejects_invalid_thresholds_zero_cells_and_mismatched_networks() {
        let empty_net = RoadNetworkCsr::new(1, vec![], CoordMode::PlanarMetres).unwrap();
        let empty_grid = RoadSpatialGridCsr::from_network(&empty_net, 25.0).unwrap();
        assert_eq!(empty_grid.num_cells(), 1);
        assert!(find_candidates_indexed(&empty_net, &empty_grid, 0.0, 0.0, 25.0, 4.0, 4).is_empty());

        for bad_hint in [0.0, -5.0, f64::NAN, f64::INFINITY] {
            let err = RoadSpatialGridCsr::from_network(&empty_net, bad_hint).unwrap_err();
            assert_eq!(err.code, ErrorCode::NonPositiveThreshold);
            assert_eq!(err.refusal_class, RefusalClass::InvalidInput);
        }

        let err = RoadSpatialGridCsr::build(&empty_net, 25.0, 0).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);
        assert_eq!(err.refusal_class, RefusalClass::InvalidInput);

        let one_edge_net = RoadNetworkCsr::new(
            2,
            vec![RoadEdge::from_coords(
                CoordMode::PlanarMetres,
                0,
                1,
                0.0,
                0.0,
                50.0,
                0.0,
            )],
            CoordMode::PlanarMetres,
        )
        .unwrap();
        let buf = TrajectoryBuffer::new(
            vec![0, 1],
            vec![10.0],
            vec![1.0],
            vec![0],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap();
        let err = map_match_trajectories_indexed(
            &buf,
            &one_edge_net,
            &empty_grid,
            &MapMatchConfig::default(),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);
        assert_eq!(err.refusal_class, RefusalClass::InvalidInput);
    }
}
