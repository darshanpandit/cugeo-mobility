// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host launch sizing, CSR spatial-grid admission, and `cuLaunchKernel` parameter builders for `spatial_grid_kernel.cu`.
//!
//! Contract:
//! - Units: `sigma_z_m` and `search_radius_m` in metres (`> 0`, finite); `origin_x`, `origin_y`,
//!   `cell_size_x`, and `cell_size_y` (`> 0`, finite) in the road network's `CoordMode`
//!   (`0 = PlanarMetres`, `1 = Wgs84Sphere`, `2 = Wgs84Ellipsoid`).
//! - Kernel register/local-array bounds: `max_candidates` in `1..=MM_MAX_CANDIDATES` (`32`) and
//!   `max_settled_nodes` in `1..=MM_MAX_DIJKSTRA_STATES` (`128`); valid configurations exceeding these
//!   bounds return `ErrorCode::InvalidParameter` with `RefusalClass::MissingCapability`.
//! - Spatial grid CSR layout: `nx >= 1`, `ny >= 1`, `cell_offsets` of length `nx * ny + 1` starting at `0`
//!   monotonically non-decreasing to `cell_edge_ids.len()`, with every `edge_id < net.num_edges()`.
//! - Launch geometry derives strictly from runtime `HardwareProperties` (`multiprocessor_count`).

use crate::mapmatch_gpu::{
    validate_map_match_inputs, MapMatchLaunchConfig, MM_MAX_CANDIDATES,
};
use crate::skmob_gpu::coord_mode_code;
use crate::{CuDevicePtr, CudaMobilityContext, DeviceBuffer, HardwareProperties};
use cugeo_mobility_core::spatial_grid::RoadSpatialGridCsr;
use cugeo_mobility_core::{
    CoordMode, ErrorCode, MapMatchConfig, MobilityError, Result, RoadNetworkCsr, TrajectoryBuffer,
};
use std::ffi::{c_int, c_uint, c_void};

/// Embedded headerless NVRTC source for the 2D CSR spatial grid HMM candidate emission kernel.
pub const SPATIAL_GRID_KERNEL_SRC: &str = include_str!("spatial_grid_kernel.cu");

/// Stage-1 thread-per-ping spatial-grid candidate projection and emission log-likelihood kernel symbol.
pub const FN_HMM_CANDIDATES_GRID_EMISSION: &str = "hmm_candidates_grid_emission_f64";

/// All NVRTC global entry points exported by `spatial_grid_kernel.cu`.
pub const SPATIAL_GRID_KERNEL_NAMES: [&str; 1] = [FN_HMM_CANDIDATES_GRID_EMISSION];

/// Maximum candidate segments per ping supported by thread-local storage in `spatial_grid_kernel.cu`.
pub const SG_MAX_CANDIDATES: usize = MM_MAX_CANDIDATES;

fn check_i32_extent(len: usize, label: &str) -> Result<c_int> {
    c_int::try_from(len).map_err(|_| {
        MobilityError::new(
            ErrorCode::DeviceMemoryExhausted,
            format!("{label} count {len} exceeds 32-bit kernel index range"),
        )
    })
}

/// Compute 1-thread-per-ping launch geometry for `hmm_candidates_grid_emission_f64` from `HardwareProperties`.
pub fn grid_candidates_launch_config(
    props: &HardwareProperties,
    num_points: usize,
) -> Result<MapMatchLaunchConfig> {
    let _ = check_i32_extent(num_points, "num_points")?;
    let block_dim_x = props.block_threads(num_points);
    let grid_dim_x = (num_points as c_uint).div_ceil(block_dim_x).max(1);
    Ok(MapMatchLaunchConfig {
        grid_dim_x,
        block_dim_x,
        shared_mem_bytes: 0,
    })
}

/// Validate `RoadSpatialGridCsr` invariants and compatibility with `RoadNetworkCsr`.
pub fn validate_spatial_grid(net: &RoadNetworkCsr, grid: &RoadSpatialGridCsr) -> Result<()> {
    if grid.coord_mode() != net.coord_mode() {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "RoadSpatialGridCsr and RoadNetworkCsr must share the same CoordMode",
        ));
    }
    if grid.num_edges() != net.num_edges() {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            format!(
                "RoadSpatialGridCsr edge count ({}) does not match RoadNetworkCsr ({})",
                grid.num_edges(),
                net.num_edges()
            ),
        ));
    }
    if grid.nx() == 0 || grid.ny() == 0 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "RoadSpatialGridCsr dimensions nx and ny must be >= 1",
        ));
    }
    if !grid.origin_x().is_finite() || !grid.origin_y().is_finite() {
        return Err(MobilityError::new(
            ErrorCode::NonFiniteCoordinate,
            "RoadSpatialGridCsr origin coordinates must be finite",
        ));
    }
    if !grid.cell_size_x().is_finite()
        || grid.cell_size_x() <= 0.0
        || !grid.cell_size_y().is_finite()
        || grid.cell_size_y() <= 0.0
    {
        return Err(MobilityError::new(
            ErrorCode::NonPositiveThreshold,
            "RoadSpatialGridCsr cell_size_x and cell_size_y must be finite and > 0",
        ));
    }

    let num_cells = (grid.nx() as usize)
        .checked_mul(grid.ny() as usize)
        .ok_or_else(|| {
            MobilityError::new(
                ErrorCode::DeviceMemoryExhausted,
                "spatial grid cell count nx * ny overflows usize",
            )
        })?;
    let expected_offsets = num_cells.checked_add(1).ok_or_else(|| {
        MobilityError::new(
            ErrorCode::DeviceMemoryExhausted,
            "spatial grid cell_offsets length overflows usize",
        )
    })?;

    let offsets = grid.cell_offsets();
    if offsets.len() != expected_offsets {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            format!(
                "cell_offsets length {} does not match nx * ny + 1 ({expected_offsets})",
                offsets.len()
            ),
        ));
    }
    if offsets[0] != 0 {
        return Err(MobilityError::new(
            ErrorCode::NonMonotonicOffsets,
            "cell_offsets[0] must equal 0",
        ));
    }
    for w in offsets.windows(2) {
        if w[1] < w[0] {
            return Err(MobilityError::new(
                ErrorCode::NonMonotonicOffsets,
                "cell_offsets must be monotonically non-decreasing",
            ));
        }
    }

    let edge_ids = grid.cell_edge_ids();
    let terminal = *offsets.last().unwrap() as usize;
    if terminal != edge_ids.len() {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            format!(
                "terminal cell_offset ({terminal}) does not match cell_edge_ids length ({})",
                edge_ids.len()
            ),
        ));
    }

    let num_edges = net.num_edges();
    for &eid in edge_ids {
        if (eid as usize) >= num_edges {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                format!("cell_edge_ids entry {eid} exceeds RoadNetworkCsr num_edges ({num_edges})"),
            ));
        }
    }

    Ok(())
}

/// Validate `TrajectoryBuffer`, `RoadNetworkCsr`, `RoadSpatialGridCsr`, and `MapMatchConfig` for GPU execution.
///
/// Returns the flat `[num_points * max_candidates]` candidate/backpointer workspace length.
pub fn validate_grid_map_match_inputs(
    buf: &TrajectoryBuffer,
    net: &RoadNetworkCsr,
    grid: &RoadSpatialGridCsr,
    cfg: &MapMatchConfig,
) -> Result<usize> {
    let workspace_len = validate_map_match_inputs(buf, net, cfg)?;
    validate_spatial_grid(net, grid)?;
    Ok(workspace_len)
}

/// GPU-resident CSR spatial grid buffers uploaded once per road network and reused across trajectory batches.
#[derive(Debug)]
pub struct DeviceRoadSpatialGrid {
    coord_mode: CoordMode,
    num_edges: usize,
    origin_x: f64,
    origin_y: f64,
    cell_size_x: f64,
    cell_size_y: f64,
    nx: u32,
    ny: u32,
    fallback_full_scan: bool,
    cell_offsets: DeviceBuffer<u32>,
    cell_edge_ids: DeviceBuffer<u32>,
}

impl DeviceRoadSpatialGrid {
    /// Validate `grid` against `net` and upload `cell_offsets` and `cell_edge_ids` onto `ctx`.
    pub fn upload(
        ctx: &CudaMobilityContext,
        net: &RoadNetworkCsr,
        grid: &RoadSpatialGridCsr,
    ) -> Result<Self> {
        validate_spatial_grid(net, grid)?;
        let cell_offsets = DeviceBuffer::upload(ctx, grid.cell_offsets())?;
        let cell_edge_ids = DeviceBuffer::upload(ctx, grid.cell_edge_ids())?;
        Ok(Self {
            coord_mode: grid.coord_mode(),
            num_edges: grid.num_edges(),
            origin_x: grid.origin_x(),
            origin_y: grid.origin_y(),
            cell_size_x: grid.cell_size_x(),
            cell_size_y: grid.cell_size_y(),
            nx: grid.nx(),
            ny: grid.ny(),
            fallback_full_scan: grid.fallback_full_scan(),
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
    pub fn fallback_full_scan(&self) -> bool {
        self.fallback_full_scan
    }

    #[inline]
    pub fn cell_offsets_dptr(&self) -> CuDevicePtr {
        self.cell_offsets.as_device_ptr()
    }

    #[inline]
    pub fn cell_edge_ids_dptr(&self) -> CuDevicePtr {
        self.cell_edge_ids.as_device_ptr()
    }
}

/// Owned `cuLaunchKernel` argument block for `hmm_candidates_grid_emission_f64`.
#[derive(Debug, Clone, Copy)]
pub struct GridCandidatesKernelArgs {
    pub num_points: c_int,
    pub num_edges: c_int,
    pub mode: c_int,
    pub max_candidates: c_int,
    pub search_radius_m: f64,
    pub sigma_z_m: f64,
    pub origin_x: f64,
    pub origin_y: f64,
    pub cell_size_x: f64,
    pub cell_size_y: f64,
    pub nx: c_uint,
    pub ny: c_uint,
    pub cell_offsets: CuDevicePtr,
    pub cell_edge_ids: CuDevicePtr,
    pub ping_x: CuDevicePtr,
    pub ping_y: CuDevicePtr,
    pub edge_x1: CuDevicePtr,
    pub edge_y1: CuDevicePtr,
    pub edge_x2: CuDevicePtr,
    pub edge_y2: CuDevicePtr,
    pub edge_len_m: CuDevicePtr,
    pub out_cand_count: CuDevicePtr,
    pub out_cand_edge: CuDevicePtr,
    pub out_cand_offset_m: CuDevicePtr,
    pub out_cand_snap_x: CuDevicePtr,
    pub out_cand_snap_y: CuDevicePtr,
    pub out_cand_log_emission: CuDevicePtr,
}

impl GridCandidatesKernelArgs {
    #[allow(clippy::too_many_arguments)]
    pub fn from_buffers(
        num_points: usize,
        num_edges: usize,
        mode: CoordMode,
        cfg: &MapMatchConfig,
        grid: &RoadSpatialGridCsr,
        cell_offsets: CuDevicePtr,
        cell_edge_ids: CuDevicePtr,
        ping_x: CuDevicePtr,
        ping_y: CuDevicePtr,
        edge_x1: CuDevicePtr,
        edge_y1: CuDevicePtr,
        edge_x2: CuDevicePtr,
        edge_y2: CuDevicePtr,
        edge_len_m: CuDevicePtr,
        out_cand_count: CuDevicePtr,
        out_cand_edge: CuDevicePtr,
        out_cand_offset_m: CuDevicePtr,
        out_cand_snap_x: CuDevicePtr,
        out_cand_snap_y: CuDevicePtr,
        out_cand_log_emission: CuDevicePtr,
    ) -> Self {
        Self {
            num_points: num_points as c_int,
            num_edges: num_edges as c_int,
            mode: coord_mode_code(mode),
            max_candidates: cfg.max_candidates as c_int,
            search_radius_m: cfg.search_radius_m,
            sigma_z_m: cfg.sigma_z_m,
            origin_x: grid.origin_x(),
            origin_y: grid.origin_y(),
            cell_size_x: grid.cell_size_x(),
            cell_size_y: grid.cell_size_y(),
            nx: grid.nx(),
            ny: grid.ny(),
            cell_offsets,
            cell_edge_ids,
            ping_x,
            ping_y,
            edge_x1,
            edge_y1,
            edge_x2,
            edge_y2,
            edge_len_m,
            out_cand_count,
            out_cand_edge,
            out_cand_offset_m,
            out_cand_snap_x,
            out_cand_snap_y,
            out_cand_log_emission,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_device_grid(
        num_points: usize,
        cfg: &MapMatchConfig,
        d_grid: &DeviceRoadSpatialGrid,
        ping_x: CuDevicePtr,
        ping_y: CuDevicePtr,
        edge_x1: CuDevicePtr,
        edge_y1: CuDevicePtr,
        edge_x2: CuDevicePtr,
        edge_y2: CuDevicePtr,
        edge_len_m: CuDevicePtr,
        out_cand_count: CuDevicePtr,
        out_cand_edge: CuDevicePtr,
        out_cand_offset_m: CuDevicePtr,
        out_cand_snap_x: CuDevicePtr,
        out_cand_snap_y: CuDevicePtr,
        out_cand_log_emission: CuDevicePtr,
    ) -> Self {
        Self {
            num_points: num_points as c_int,
            num_edges: d_grid.num_edges() as c_int,
            mode: coord_mode_code(d_grid.coord_mode()),
            max_candidates: cfg.max_candidates as c_int,
            search_radius_m: cfg.search_radius_m,
            sigma_z_m: cfg.sigma_z_m,
            origin_x: d_grid.origin_x(),
            origin_y: d_grid.origin_y(),
            cell_size_x: d_grid.cell_size_x(),
            cell_size_y: d_grid.cell_size_y(),
            nx: d_grid.nx(),
            ny: d_grid.ny(),
            cell_offsets: d_grid.cell_offsets_dptr(),
            cell_edge_ids: d_grid.cell_edge_ids_dptr(),
            ping_x,
            ping_y,
            edge_x1,
            edge_y1,
            edge_x2,
            edge_y2,
            edge_len_m,
            out_cand_count,
            out_cand_edge,
            out_cand_offset_m,
            out_cand_snap_x,
            out_cand_snap_y,
            out_cand_log_emission,
        }
    }

    /// Validate scalar grid bounds and non-null device pointers required by `hmm_candidates_grid_emission_f64`.
    pub fn validate(&self) -> Result<()> {
        if self.nx == 0 || self.ny == 0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "hmm_candidates_grid_emission_f64 requires nx >= 1 and ny >= 1",
            ));
        }
        if !self.origin_x.is_finite() || !self.origin_y.is_finite() {
            return Err(MobilityError::new(
                ErrorCode::NonFiniteCoordinate,
                "hmm_candidates_grid_emission_f64 requires finite origin_x and origin_y",
            ));
        }
        if !self.cell_size_x.is_finite()
            || self.cell_size_x <= 0.0
            || !self.cell_size_y.is_finite()
            || self.cell_size_y <= 0.0
        {
            return Err(MobilityError::new(
                ErrorCode::NonPositiveThreshold,
                "hmm_candidates_grid_emission_f64 requires finite positive cell_size_x and cell_size_y",
            ));
        }
        if self.num_points > 0
            && (self.cell_offsets == 0
                || self.ping_x == 0
                || self.ping_y == 0
                || self.out_cand_count == 0
                || self.out_cand_edge == 0
                || self.out_cand_offset_m == 0
                || self.out_cand_snap_x == 0
                || self.out_cand_snap_y == 0
                || self.out_cand_log_emission == 0)
        {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "hmm_candidates_grid_emission_f64 requires non-null cell_offsets, ping, and candidate output buffers",
            ));
        }
        if self.num_points > 0
            && self.num_edges > 0
            && (self.cell_edge_ids == 0
                || self.edge_x1 == 0
                || self.edge_y1 == 0
                || self.edge_x2 == 0
                || self.edge_y2 == 0
                || self.edge_len_m == 0)
        {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "hmm_candidates_grid_emission_f64 requires non-null cell_edge_ids and road segment geometry buffers",
            ));
        }
        Ok(())
    }

    pub fn as_kernel_params(&mut self) -> [*mut c_void; 27] {
        [
            &mut self.num_points as *mut _ as *mut c_void,
            &mut self.num_edges as *mut _ as *mut c_void,
            &mut self.mode as *mut _ as *mut c_void,
            &mut self.max_candidates as *mut _ as *mut c_void,
            &mut self.search_radius_m as *mut _ as *mut c_void,
            &mut self.sigma_z_m as *mut _ as *mut c_void,
            &mut self.origin_x as *mut _ as *mut c_void,
            &mut self.origin_y as *mut _ as *mut c_void,
            &mut self.cell_size_x as *mut _ as *mut c_void,
            &mut self.cell_size_y as *mut _ as *mut c_void,
            &mut self.nx as *mut _ as *mut c_void,
            &mut self.ny as *mut _ as *mut c_void,
            &mut self.cell_offsets as *mut _ as *mut c_void,
            &mut self.cell_edge_ids as *mut _ as *mut c_void,
            &mut self.ping_x as *mut _ as *mut c_void,
            &mut self.ping_y as *mut _ as *mut c_void,
            &mut self.edge_x1 as *mut _ as *mut c_void,
            &mut self.edge_y1 as *mut _ as *mut c_void,
            &mut self.edge_x2 as *mut _ as *mut c_void,
            &mut self.edge_y2 as *mut _ as *mut c_void,
            &mut self.edge_len_m as *mut _ as *mut c_void,
            &mut self.out_cand_count as *mut _ as *mut c_void,
            &mut self.out_cand_edge as *mut _ as *mut c_void,
            &mut self.out_cand_offset_m as *mut _ as *mut c_void,
            &mut self.out_cand_snap_x as *mut _ as *mut c_void,
            &mut self.out_cand_snap_y as *mut _ as *mut c_void,
            &mut self.out_cand_log_emission as *mut _ as *mut c_void,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mapmatch_gpu::MM_MAX_DIJKSTRA_STATES;
    use cugeo_mobility_core::{RefusalClass, RoadEdge};

    #[test]
    fn hardware_property_launch_sizing_scales_with_sm_count_and_checks_32bit_bounds() {
        let props_ws = HardwareProperties {
            device_ordinal: 0,
            compute_major: 8,
            compute_minor: 9,
            multiprocessor_count: 60,
            max_shared_mem_per_block: 49_152,
        };
        let props_dc = HardwareProperties {
            device_ordinal: 0,
            compute_major: 9,
            compute_minor: 0,
            multiprocessor_count: 132,
            max_shared_mem_per_block: 49_152,
        };

        let ws_small = grid_candidates_launch_config(&props_ws, 239).unwrap();
        assert_eq!(ws_small.block_dim_x, 64);
        assert_eq!(ws_small.grid_dim_x, 4);
        assert_eq!(ws_small.shared_mem_bytes, 0);

        let ws_large = grid_candidates_launch_config(&props_ws, 240).unwrap();
        assert_eq!(ws_large.block_dim_x, 128);
        assert_eq!(ws_large.grid_dim_x, 2);

        let dc_small = grid_candidates_launch_config(&props_dc, 527).unwrap();
        assert_eq!(dc_small.block_dim_x, 64);
        assert_eq!(dc_small.grid_dim_x, 9);

        let dc_large = grid_candidates_launch_config(&props_dc, 528).unwrap();
        assert_eq!(dc_large.block_dim_x, 128);
        assert_eq!(dc_large.grid_dim_x, 5);

        let zero_pts = grid_candidates_launch_config(&props_dc, 0).unwrap();
        assert_eq!(zero_pts.grid_dim_x, 1);

        let overflow = (i32::MAX as usize) + 1;
        let err = grid_candidates_launch_config(&props_ws, overflow).unwrap_err();
        assert_eq!(err.code, ErrorCode::DeviceMemoryExhausted);
        assert_eq!(err.refusal_class, RefusalClass::ResourceLimit);
    }

    #[test]
    fn grid_and_map_match_validation_enforces_contracts_and_refusal_classes() {
        let edges = vec![
            RoadEdge::from_coords(CoordMode::PlanarMetres, 0, 1, 0.0, 0.0, 100.0, 0.0),
            RoadEdge::from_coords(CoordMode::PlanarMetres, 1, 2, 100.0, 0.0, 100.0, 100.0),
        ];
        let net = RoadNetworkCsr::new(3, edges, CoordMode::PlanarMetres).unwrap();
        let grid = RoadSpatialGridCsr::from_network(&net, 50.0).unwrap();

        let buf = TrajectoryBuffer::new(
            vec![0, 3],
            vec![20.0, 80.0, 100.0],
            vec![1.0, -1.0, 45.0],
            vec![0, 1_000_000_000, 2_000_000_000],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap();

        let cap_cfg = MapMatchConfig {
            max_candidates: SG_MAX_CANDIDATES,
            max_settled_nodes: MM_MAX_DIJKSTRA_STATES,
            ..MapMatchConfig::default()
        };
        let ws = validate_grid_map_match_inputs(&buf, &net, &grid, &cap_cfg).unwrap();
        assert_eq!(ws, 3 * SG_MAX_CANDIDATES);

        // Exceeding GPU candidate cap returns `MissingCapability`.
        let over_cand = MapMatchConfig {
            max_candidates: SG_MAX_CANDIDATES + 1,
            ..MapMatchConfig::default()
        };
        let err = validate_grid_map_match_inputs(&buf, &net, &grid, &over_cand).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);
        assert_eq!(err.refusal_class, RefusalClass::MissingCapability);

        // Mismatched grid edge count returns `InvalidInput`.
        let single_edge_net = RoadNetworkCsr::new(
            2,
            vec![RoadEdge::from_coords(
                CoordMode::PlanarMetres,
                0,
                1,
                0.0,
                0.0,
                100.0,
                0.0,
            )],
            CoordMode::PlanarMetres,
        )
        .unwrap();
        let mismatched_grid = RoadSpatialGridCsr::from_network(&single_edge_net, 50.0).unwrap();
        let err = validate_grid_map_match_inputs(
            &buf,
            &net,
            &mismatched_grid,
            &MapMatchConfig::default(),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);
        assert_eq!(err.refusal_class, RefusalClass::InvalidInput);

        // Mismatched grid CoordMode returns `InvalidInput`.
        let wgs_net = RoadNetworkCsr::new(
            3,
            vec![
                RoadEdge::from_coords(CoordMode::Wgs84Sphere, 0, 1, -73.99, 40.75, -73.98, 40.75),
                RoadEdge::from_coords(CoordMode::Wgs84Sphere, 1, 2, -73.98, 40.75, -73.98, 40.76),
            ],
            CoordMode::Wgs84Sphere,
        )
        .unwrap();
        let wgs_grid = RoadSpatialGridCsr::from_network(&wgs_net, 50.0).unwrap();
        let err =
            validate_grid_map_match_inputs(&buf, &net, &wgs_grid, &MapMatchConfig::default())
                .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);
        assert_eq!(err.refusal_class, RefusalClass::InvalidInput);
    }

    #[test]
    fn nvrtc_symbols_headerless_guard_and_grid_kernel_arg_slot_abi() {
        for sym in SPATIAL_GRID_KERNEL_NAMES {
            let decl = format!("extern \"C\" __global__ void {sym}(");
            assert!(
                SPATIAL_GRID_KERNEL_SRC.contains(&decl),
                "missing kernel entry declaration {decl:?} in spatial_grid_kernel.cu"
            );
        }
        assert!(SPATIAL_GRID_KERNEL_SRC.contains("#define MM_MAX_CANDIDATES 32"));
        for line in SPATIAL_GRID_KERNEL_SRC.lines() {
            assert!(
                !line.trim_start().starts_with("#include"),
                "spatial_grid_kernel.cu must remain self-contained without #include directives"
            );
        }

        let net = RoadNetworkCsr::new(
            3,
            vec![
                RoadEdge::from_coords(
                    CoordMode::Wgs84Ellipsoid,
                    0,
                    1,
                    -73.990,
                    40.750,
                    -73.980,
                    40.750,
                ),
                RoadEdge::from_coords(
                    CoordMode::Wgs84Ellipsoid,
                    1,
                    2,
                    -73.980,
                    40.750,
                    -73.980,
                    40.760,
                ),
            ],
            CoordMode::Wgs84Ellipsoid,
        )
        .unwrap();
        let grid = RoadSpatialGridCsr::build(&net, 45.0, 256).unwrap();
        let cfg = MapMatchConfig {
            sigma_z_m: 4.25,
            search_radius_m: 65.5,
            max_candidates: 12,
            ..MapMatchConfig::default()
        };

        let expected_dptrs: [CuDevicePtr; 15] = [
            0x4000, 0x4100, 0x4200, 0x4300, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800, 0x4900, 0x4a00,
            0x4b00, 0x4c00, 0x4d00, 0x4e00,
        ];

        let mut args = GridCandidatesKernelArgs::from_buffers(
            19,
            net.num_edges(),
            CoordMode::Wgs84Ellipsoid,
            &cfg,
            &grid,
            expected_dptrs[0],
            expected_dptrs[1],
            expected_dptrs[2],
            expected_dptrs[3],
            expected_dptrs[4],
            expected_dptrs[5],
            expected_dptrs[6],
            expected_dptrs[7],
            expected_dptrs[8],
            expected_dptrs[9],
            expected_dptrs[10],
            expected_dptrs[11],
            expected_dptrs[12],
            expected_dptrs[13],
            expected_dptrs[14],
        );
        args.validate().unwrap();

        let params = args.as_kernel_params();
        assert_eq!(params.len(), 27);

        // Verify all 12 scalar slots (`0..12`).
        unsafe {
            assert_eq!(*(params[0] as *const c_int), 19);
            assert_eq!(*(params[1] as *const c_int), 2);
            assert_eq!(*(params[2] as *const c_int), 2); // Wgs84Ellipsoid
            assert_eq!(*(params[3] as *const c_int), 12);
            assert_eq!((*(params[4] as *const f64)).to_bits(), 65.5_f64.to_bits());
            assert_eq!((*(params[5] as *const f64)).to_bits(), 4.25_f64.to_bits());
            assert_eq!(
                (*(params[6] as *const f64)).to_bits(),
                grid.origin_x().to_bits()
            );
            assert_eq!(
                (*(params[7] as *const f64)).to_bits(),
                grid.origin_y().to_bits()
            );
            assert_eq!(
                (*(params[8] as *const f64)).to_bits(),
                grid.cell_size_x().to_bits()
            );
            assert_eq!(
                (*(params[9] as *const f64)).to_bits(),
                grid.cell_size_y().to_bits()
            );
            assert_eq!(*(params[10] as *const c_uint), grid.nx());
            assert_eq!(*(params[11] as *const c_uint), grid.ny());
        }

        // Verify all 15 device pointer slots (`12..27`).
        for (slot_offset, &expected) in expected_dptrs.iter().enumerate() {
            let slot = 12 + slot_offset;
            let actual = unsafe { *(params[slot] as *const CuDevicePtr) };
            assert_eq!(actual, expected, "GridCandidatesKernelArgs slot {slot}");
        }

        // Verify validation rejects null pointers and malformed scalar grid bounds.
        let mut bad_offsets = args;
        bad_offsets.cell_offsets = 0;
        assert_eq!(
            bad_offsets.validate().unwrap_err().code,
            ErrorCode::InvalidParameter
        );

        let mut bad_edge_ids = args;
        bad_edge_ids.cell_edge_ids = 0;
        assert_eq!(
            bad_edge_ids.validate().unwrap_err().code,
            ErrorCode::InvalidParameter
        );

        let mut bad_out = args;
        bad_out.out_cand_log_emission = 0;
        assert_eq!(
            bad_out.validate().unwrap_err().code,
            ErrorCode::InvalidParameter
        );

        let mut bad_nx = args;
        bad_nx.nx = 0;
        assert_eq!(
            bad_nx.validate().unwrap_err().code,
            ErrorCode::InvalidParameter
        );

        let mut bad_origin = args;
        bad_origin.origin_x = f64::NAN;
        assert_eq!(
            bad_origin.validate().unwrap_err().code,
            ErrorCode::NonFiniteCoordinate
        );

        let mut bad_cs = args;
        bad_cs.cell_size_y = 0.0;
        assert_eq!(
            bad_cs.validate().unwrap_err().code,
            ErrorCode::NonPositiveThreshold
        );

        // Empty network (`num_edges == 0`) permits `cell_edge_ids == 0` when `cell_offsets != 0`.
        let mut empty_edges_args = args;
        empty_edges_args.num_edges = 0;
        empty_edges_args.cell_edge_ids = 0;
        empty_edges_args.edge_x1 = 0;
        empty_edges_args.validate().unwrap();
    }
}
