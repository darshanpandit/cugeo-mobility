// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host launch sizing, input admission, and `cuLaunchKernel` parameter builders for `skmob_ext_kernel.cu`.
//!
//! Contract:
//! - Units: distances in metres under `CoordMode` (`0 = PlanarMetres`, `1 = Wgs84Sphere`, `2 = Wgs84Ellipsoid`);
//!   `start_night_hour` and `end_night_hour` in `0..24` UTC.
//! - Kernel register cap: `k` in `1..=SKMOB_EXT_MAX_TOP_K` (`32`); `k == 0` refuses with
//!   `ErrorCode::InvalidParameter` (`RefusalClass::InvalidInput`), whereas `k > SKMOB_EXT_MAX_TOP_K`
//!   refuses with `ErrorCode::InvalidParameter` (`RefusalClass::MissingCapability`).
//! - Sinkhorn-Knopp Gravity kernels stream `(tile_x, tile_y, scaled_marginal)` in dynamic shared-memory tiles
//!   of `tile_capacity` (`24 * tile_capacity` bytes) using `O(L)` global memory.
//! - Launch geometry derives strictly from runtime `HardwareProperties` (`multiprocessor_count`,
//!   `max_shared_mem_per_block`).

use crate::{
    skmob_gpu::{coord_mode_code, KernelLaunchConfig},
    CuDevicePtr, HardwareProperties,
};
use cugeo_mobility_core::{CoordMode, ErrorCode, MobilityError, RefusalClass, Result};
use std::ffi::{c_int, c_uint, c_void};

/// Embedded NVRTC source for extended `scikit-mobility` individual metrics and tiled Sinkhorn Gravity kernels.
pub const SKMOB_EXT_KERNEL_SRC: &str = include_str!("skmob_ext_kernel.cu");

/// Per-trajectory $k$-radius of gyration kernel symbol.
pub const FN_K_GYRATION_CSR: &str = "k_gyration_csr_f64";

/// Per-trajectory nighttime home location and maximum distance from home kernel symbol.
pub const FN_HOME_AND_MAX_DIST_CSR: &str = "home_and_max_dist_csr_f64";

/// Shared-memory tiled Sinkhorn-Knopp row scaling kernel symbol.
pub const FN_SINKHORN_GRAVITY_ROW_STEP: &str = "sinkhorn_gravity_row_step_f64";

/// Shared-memory tiled Sinkhorn-Knopp column scaling kernel symbol.
pub const FN_SINKHORN_GRAVITY_COL_STEP: &str = "sinkhorn_gravity_col_step_f64";

/// Shared-memory tiled Sinkhorn-Knopp sparse flow emission kernel symbol.
pub const FN_SINKHORN_GRAVITY_EMIT: &str = "sinkhorn_gravity_emit_f64";

/// All NVRTC global entry points exported by `skmob_ext_kernel.cu`.
pub const SKMOB_EXT_KERNEL_NAMES: [&str; 5] = [
    FN_K_GYRATION_CSR,
    FN_HOME_AND_MAX_DIST_CSR,
    FN_SINKHORN_GRAVITY_ROW_STEP,
    FN_SINKHORN_GRAVITY_COL_STEP,
    FN_SINKHORN_GRAVITY_EMIT,
];

/// Maximum `k` supported by thread-local top-`k` storage in `k_gyration_csr_f64`.
pub const SKMOB_EXT_MAX_TOP_K: usize = 32;

fn check_i32_extent(len: usize, label: &str) -> Result<c_int> {
    c_int::try_from(len).map_err(|_| {
        MobilityError::new(
            ErrorCode::DeviceMemoryExhausted,
            format!("{label} count {len} exceeds 32-bit kernel index range"),
        )
    })
}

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

/// Compute 1-thread-per-trajectory launch geometry for `k_gyration_csr_f64` from `HardwareProperties`.
pub fn k_gyration_launch_config(
    props: &HardwareProperties,
    num_trajs: usize,
) -> Result<KernelLaunchConfig> {
    let _ = check_i32_extent(num_trajs, "num_trajectories")?;
    let block_dim_x = props.block_threads(num_trajs);
    let grid_dim_x = (num_trajs as c_uint).div_ceil(block_dim_x).max(1);
    Ok(KernelLaunchConfig {
        grid_dim_x,
        block_dim_x,
        shared_mem_bytes: 0,
        tile_capacity: 0,
    })
}

/// Compute 1-thread-per-trajectory launch geometry for `home_and_max_dist_csr_f64` from `HardwareProperties`.
pub fn home_and_max_dist_launch_config(
    props: &HardwareProperties,
    num_trajs: usize,
) -> Result<KernelLaunchConfig> {
    k_gyration_launch_config(props, num_trajs)
}

/// Compute shared-memory tiled launch geometry for `sinkhorn_gravity_row_step_f64`,
/// `sinkhorn_gravity_col_step_f64`, and `sinkhorn_gravity_emit_f64` (`24 * tile_capacity` bytes).
pub fn sinkhorn_gravity_launch_config(
    props: &HardwareProperties,
    num_tiles: usize,
) -> Result<KernelLaunchConfig> {
    let _ = check_i32_extent(num_tiles, "num_tiles")?;
    const BYTES_PER_TILE: usize = 3 * std::mem::size_of::<f64>();

    let max_shmem = props.max_shared_mem_per_block.max(0) as usize;
    let max_tile_cap = max_shmem / BYTES_PER_TILE;
    if max_tile_cap < 32 {
        return Err(MobilityError::new(
            ErrorCode::DeviceMemoryExhausted,
            format!(
                "max_shared_mem_per_block ({max_shmem} B) below Sinkhorn gravity tile minimum ({} B)",
                32 * BYTES_PER_TILE
            ),
        ));
    }

    let block_dim_x = props.block_threads(num_tiles);
    let tile_cap = num_tiles
        .max(block_dim_x as usize)
        .min(max_tile_cap)
        .min(1024);
    let grid_dim_x = (num_tiles as c_uint).div_ceil(block_dim_x).max(1);

    Ok(KernelLaunchConfig {
        grid_dim_x,
        block_dim_x,
        shared_mem_bytes: (tile_cap * BYTES_PER_TILE) as c_uint,
        tile_capacity: tile_cap as c_int,
    })
}

/// Estimate initial sparse edge buffer capacity in `O(L)` for `sinkhorn_gravity_emit_f64` before exact retry.
pub fn sinkhorn_initial_edge_capacity(
    num_tiles: usize,
    outflows: &[f64],
    inflows: &[f64],
) -> usize {
    if num_tiles <= 1 {
        return 0;
    }
    let active_o = outflows.iter().filter(|&&o| o.is_finite() && o > 0.0).count();
    let active_d = inflows.iter().filter(|&&d| d.is_finite() && d > 0.0).count();
    if active_o == 0 || active_d == 0 {
        return 0;
    }
    let exact_upper = active_o
        .saturating_mul(active_d)
        .min(active_o.saturating_mul(num_tiles - 1));
    let linear_budget = num_tiles.saturating_mul(64).max(4096);
    exact_upper.min(linear_budget)
}

/// Validate CSR slices, geodetic domain, `k` bounds, and 32-bit index limits for `k_gyration_csr_f64`;
/// returns `num_trajectories`.
pub fn validate_k_gyration_inputs(
    mode: CoordMode,
    traj_offsets: &[i64],
    x: &[f64],
    y: &[f64],
    loc_ids: &[i64],
    k: usize,
) -> Result<usize> {
    if k == 0 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "k must be >= 1 for k_gyration_csr_f64",
        ));
    }
    if k > SKMOB_EXT_MAX_TOP_K {
        return Err(MobilityError {
            code: ErrorCode::InvalidParameter,
            refusal_class: RefusalClass::MissingCapability,
            detail: format!(
                "k ({k}) exceeds GPU kernel cap ({SKMOB_EXT_MAX_TOP_K}) in k_gyration_csr_f64"
            ),
        });
    }
    let (m, n) = validate_csr_offsets(traj_offsets)?;
    let _ = check_i32_extent(m, "num_trajectories")?;
    if x.len() != n || y.len() != n || loc_ids.len() != n {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            "x, y, and loc_ids must match final traj_offsets entry",
        ));
    }
    validate_coords(mode, x, y)?;
    Ok(m)
}

/// Validate CSR slices, geodetic domain, night-hour range, and 32-bit index limits for
/// `home_and_max_dist_csr_f64`; returns `num_trajectories`.
#[allow(clippy::too_many_arguments)]
pub fn validate_home_and_max_dist_inputs(
    mode: CoordMode,
    traj_offsets: &[i64],
    x: &[f64],
    y: &[f64],
    t_ns: &[i64],
    loc_ids: &[i64],
    start_night_hour: u8,
    end_night_hour: u8,
) -> Result<usize> {
    if start_night_hour >= 24 || end_night_hour >= 24 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "start_night_hour and end_night_hour must be in 0..24",
        ));
    }
    let (m, n) = validate_csr_offsets(traj_offsets)?;
    let _ = check_i32_extent(m, "num_trajectories")?;
    if x.len() != n || y.len() != n || t_ns.len() != n || loc_ids.len() != n {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            "x, y, t_ns, and loc_ids must match final traj_offsets entry",
        ));
    }
    validate_coords(mode, x, y)?;
    Ok(m)
}

/// Validate doubly-constrained Sinkhorn-Knopp Gravity slices and parameters; returns `sum(outflows)`.
#[allow(clippy::too_many_arguments)]
pub fn validate_sinkhorn_gravity_inputs(
    mode: CoordMode,
    tile_x: &[f64],
    tile_y: &[f64],
    outflows: &[f64],
    inflows: &[f64],
    deterrence_beta: f64,
    max_iters: usize,
    tol: f64,
    min_flow: f64,
) -> Result<f64> {
    let l = tile_x.len();
    if tile_y.len() != l || outflows.len() != l || inflows.len() != l {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            "tile_x, tile_y, outflows, and inflows must have identical length",
        ));
    }
    let _ = check_i32_extent(l, "num_tiles")?;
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

    let hall_cap = 0.5 * (sum_o + sum_d) * (1.0 + 1e-6);
    for k in 0..l {
        if outflows[k] + inflows[k] > hall_cap {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                format!("zero-diagonal marginals infeasible at tile {k}: O_k + D_k exceeds total flow"),
            ));
        }
    }
    Ok(sum_o)
}

/// Owned `cuLaunchKernel` argument block for `k_gyration_csr_f64`.
#[derive(Debug, Clone, Copy)]
pub struct KGyrationKernelArgs {
    pub num_trajs: c_int,
    pub mode: c_int,
    pub k_top: c_int,
    pub traj_offsets: CuDevicePtr,
    pub x: CuDevicePtr,
    pub y: CuDevicePtr,
    pub loc_ids: CuDevicePtr,
    pub out_krg_m: CuDevicePtr,
}

impl KGyrationKernelArgs {
    #[allow(clippy::too_many_arguments)]
    pub fn from_buffers(
        num_trajs: usize,
        mode: CoordMode,
        k_top: usize,
        traj_offsets: CuDevicePtr,
        x: CuDevicePtr,
        y: CuDevicePtr,
        loc_ids: CuDevicePtr,
        out_krg_m: CuDevicePtr,
    ) -> Self {
        Self {
            num_trajs: num_trajs as c_int,
            mode: coord_mode_code(mode),
            k_top: k_top as c_int,
            traj_offsets,
            x,
            y,
            loc_ids,
            out_krg_m,
        }
    }

    /// Validate scalar bounds and non-null device buffers when `num_trajs > 0`.
    pub fn validate(&self) -> Result<()> {
        if self.k_top <= 0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "k_gyration_csr_f64 requires k_top >= 1",
            ));
        }
        if (self.k_top as usize) > SKMOB_EXT_MAX_TOP_K {
            return Err(MobilityError {
                code: ErrorCode::InvalidParameter,
                refusal_class: RefusalClass::MissingCapability,
                detail: format!(
                    "k_top ({}) exceeds GPU kernel cap ({SKMOB_EXT_MAX_TOP_K})",
                    self.k_top
                ),
            });
        }
        if self.num_trajs > 0
            && (self.traj_offsets == 0
                || self.x == 0
                || self.y == 0
                || self.loc_ids == 0
                || self.out_krg_m == 0)
        {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "k_gyration_csr_f64 requires non-null CSR input and output device buffers",
            ));
        }
        Ok(())
    }

    pub fn as_kernel_params(&mut self) -> [*mut c_void; 8] {
        [
            &mut self.num_trajs as *mut _ as *mut c_void,
            &mut self.mode as *mut _ as *mut c_void,
            &mut self.k_top as *mut _ as *mut c_void,
            &mut self.traj_offsets as *mut _ as *mut c_void,
            &mut self.x as *mut _ as *mut c_void,
            &mut self.y as *mut _ as *mut c_void,
            &mut self.loc_ids as *mut _ as *mut c_void,
            &mut self.out_krg_m as *mut _ as *mut c_void,
        ]
    }
}

/// Owned `cuLaunchKernel` argument block for `home_and_max_dist_csr_f64`.
#[derive(Debug, Clone, Copy)]
pub struct HomeAndMaxDistKernelArgs {
    pub num_trajs: c_int,
    pub mode: c_int,
    pub start_night_hour: c_int,
    pub end_night_hour: c_int,
    pub traj_offsets: CuDevicePtr,
    pub x: CuDevicePtr,
    pub y: CuDevicePtr,
    pub t_ns: CuDevicePtr,
    pub loc_ids: CuDevicePtr,
    pub out_home_loc_id: CuDevicePtr,
    pub out_home_x: CuDevicePtr,
    pub out_home_y: CuDevicePtr,
    pub out_max_dist_m: CuDevicePtr,
}

impl HomeAndMaxDistKernelArgs {
    #[allow(clippy::too_many_arguments)]
    pub fn from_buffers(
        num_trajs: usize,
        mode: CoordMode,
        start_night_hour: u8,
        end_night_hour: u8,
        traj_offsets: CuDevicePtr,
        x: CuDevicePtr,
        y: CuDevicePtr,
        t_ns: CuDevicePtr,
        loc_ids: CuDevicePtr,
        out_home_loc_id: CuDevicePtr,
        out_home_x: CuDevicePtr,
        out_home_y: CuDevicePtr,
        out_max_dist_m: CuDevicePtr,
    ) -> Self {
        Self {
            num_trajs: num_trajs as c_int,
            mode: coord_mode_code(mode),
            start_night_hour: c_int::from(start_night_hour),
            end_night_hour: c_int::from(end_night_hour),
            traj_offsets,
            x,
            y,
            t_ns,
            loc_ids,
            out_home_loc_id,
            out_home_x,
            out_home_y,
            out_max_dist_m,
        }
    }

    /// Validate night-hour bounds and device buffer pointers when `num_trajs > 0`.
    pub fn validate(&self) -> Result<()> {
        if !(0..24).contains(&self.start_night_hour) || !(0..24).contains(&self.end_night_hour) {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "home_and_max_dist_csr_f64 requires night hours in 0..24",
            ));
        }
        if self.num_trajs > 0 {
            if self.traj_offsets == 0
                || self.x == 0
                || self.y == 0
                || self.t_ns == 0
                || self.loc_ids == 0
            {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    "home_and_max_dist_csr_f64 requires non-null CSR input device buffers",
                ));
            }
            let home_any =
                self.out_home_loc_id != 0 || self.out_home_x != 0 || self.out_home_y != 0;
            let home_all =
                self.out_home_loc_id != 0 && self.out_home_x != 0 && self.out_home_y != 0;
            if (home_any && !home_all) || (!home_all && self.out_max_dist_m == 0) {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    "home_and_max_dist_csr_f64 requires complete home output buffers and/or out_max_dist_m",
                ));
            }
        }
        Ok(())
    }

    pub fn as_kernel_params(&mut self) -> [*mut c_void; 13] {
        [
            &mut self.num_trajs as *mut _ as *mut c_void,
            &mut self.mode as *mut _ as *mut c_void,
            &mut self.start_night_hour as *mut _ as *mut c_void,
            &mut self.end_night_hour as *mut _ as *mut c_void,
            &mut self.traj_offsets as *mut _ as *mut c_void,
            &mut self.x as *mut _ as *mut c_void,
            &mut self.y as *mut _ as *mut c_void,
            &mut self.t_ns as *mut _ as *mut c_void,
            &mut self.loc_ids as *mut _ as *mut c_void,
            &mut self.out_home_loc_id as *mut _ as *mut c_void,
            &mut self.out_home_x as *mut _ as *mut c_void,
            &mut self.out_home_y as *mut _ as *mut c_void,
            &mut self.out_max_dist_m as *mut _ as *mut c_void,
        ]
    }
}

/// Owned `cuLaunchKernel` argument block for `sinkhorn_gravity_row_step_f64`.
#[derive(Debug, Clone, Copy)]
pub struct SinkhornRowStepKernelArgs {
    pub num_tiles: c_int,
    pub mode: c_int,
    pub tile_cap: c_int,
    pub power_law: c_int,
    pub deterrence_beta: f64,
    pub tile_x: CuDevicePtr,
    pub tile_y: CuDevicePtr,
    pub outflows: CuDevicePtr,
    pub inflows: CuDevicePtr,
    pub b_factor: CuDevicePtr,
    pub out_a_factor: CuDevicePtr,
}

impl SinkhornRowStepKernelArgs {
    #[allow(clippy::too_many_arguments)]
    pub fn from_buffers(
        num_tiles: usize,
        mode: CoordMode,
        tile_cap: c_int,
        power_law: bool,
        deterrence_beta: f64,
        tile_x: CuDevicePtr,
        tile_y: CuDevicePtr,
        outflows: CuDevicePtr,
        inflows: CuDevicePtr,
        b_factor: CuDevicePtr,
        out_a_factor: CuDevicePtr,
    ) -> Self {
        Self {
            num_tiles: num_tiles as c_int,
            mode: coord_mode_code(mode),
            tile_cap,
            power_law: c_int::from(power_law),
            deterrence_beta,
            tile_x,
            tile_y,
            outflows,
            inflows,
            b_factor,
            out_a_factor,
        }
    }

    /// Validate `tile_cap >= 1` and non-null device buffers when `num_tiles > 0`.
    pub fn validate(&self) -> Result<()> {
        if self.tile_cap <= 0 || !self.deterrence_beta.is_finite() {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "sinkhorn_gravity_row_step_f64 requires tile_cap >= 1 and finite deterrence_beta",
            ));
        }
        if self.num_tiles > 0
            && (self.tile_x == 0
                || self.tile_y == 0
                || self.outflows == 0
                || self.inflows == 0
                || self.b_factor == 0
                || self.out_a_factor == 0)
        {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "sinkhorn_gravity_row_step_f64 requires non-null tile and factor device buffers",
            ));
        }
        Ok(())
    }

    pub fn as_kernel_params(&mut self) -> [*mut c_void; 11] {
        [
            &mut self.num_tiles as *mut _ as *mut c_void,
            &mut self.mode as *mut _ as *mut c_void,
            &mut self.tile_cap as *mut _ as *mut c_void,
            &mut self.power_law as *mut _ as *mut c_void,
            &mut self.deterrence_beta as *mut _ as *mut c_void,
            &mut self.tile_x as *mut _ as *mut c_void,
            &mut self.tile_y as *mut _ as *mut c_void,
            &mut self.outflows as *mut _ as *mut c_void,
            &mut self.inflows as *mut _ as *mut c_void,
            &mut self.b_factor as *mut _ as *mut c_void,
            &mut self.out_a_factor as *mut _ as *mut c_void,
        ]
    }
}

/// Owned `cuLaunchKernel` argument block for `sinkhorn_gravity_col_step_f64`.
#[derive(Debug, Clone, Copy)]
pub struct SinkhornColStepKernelArgs {
    pub num_tiles: c_int,
    pub mode: c_int,
    pub tile_cap: c_int,
    pub power_law: c_int,
    pub deterrence_beta: f64,
    pub tile_x: CuDevicePtr,
    pub tile_y: CuDevicePtr,
    pub outflows: CuDevicePtr,
    pub inflows: CuDevicePtr,
    pub a_factor: CuDevicePtr,
    pub out_b_factor: CuDevicePtr,
}

impl SinkhornColStepKernelArgs {
    #[allow(clippy::too_many_arguments)]
    pub fn from_buffers(
        num_tiles: usize,
        mode: CoordMode,
        tile_cap: c_int,
        power_law: bool,
        deterrence_beta: f64,
        tile_x: CuDevicePtr,
        tile_y: CuDevicePtr,
        outflows: CuDevicePtr,
        inflows: CuDevicePtr,
        a_factor: CuDevicePtr,
        out_b_factor: CuDevicePtr,
    ) -> Self {
        Self {
            num_tiles: num_tiles as c_int,
            mode: coord_mode_code(mode),
            tile_cap,
            power_law: c_int::from(power_law),
            deterrence_beta,
            tile_x,
            tile_y,
            outflows,
            inflows,
            a_factor,
            out_b_factor,
        }
    }

    /// Validate `tile_cap >= 1` and non-null device buffers when `num_tiles > 0`.
    pub fn validate(&self) -> Result<()> {
        if self.tile_cap <= 0 || !self.deterrence_beta.is_finite() {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "sinkhorn_gravity_col_step_f64 requires tile_cap >= 1 and finite deterrence_beta",
            ));
        }
        if self.num_tiles > 0
            && (self.tile_x == 0
                || self.tile_y == 0
                || self.outflows == 0
                || self.inflows == 0
                || self.a_factor == 0
                || self.out_b_factor == 0)
        {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "sinkhorn_gravity_col_step_f64 requires non-null tile and factor device buffers",
            ));
        }
        Ok(())
    }

    pub fn as_kernel_params(&mut self) -> [*mut c_void; 11] {
        [
            &mut self.num_tiles as *mut _ as *mut c_void,
            &mut self.mode as *mut _ as *mut c_void,
            &mut self.tile_cap as *mut _ as *mut c_void,
            &mut self.power_law as *mut _ as *mut c_void,
            &mut self.deterrence_beta as *mut _ as *mut c_void,
            &mut self.tile_x as *mut _ as *mut c_void,
            &mut self.tile_y as *mut _ as *mut c_void,
            &mut self.outflows as *mut _ as *mut c_void,
            &mut self.inflows as *mut _ as *mut c_void,
            &mut self.a_factor as *mut _ as *mut c_void,
            &mut self.out_b_factor as *mut _ as *mut c_void,
        ]
    }
}

/// Owned `cuLaunchKernel` argument block for `sinkhorn_gravity_emit_f64`.
#[derive(Debug, Clone, Copy)]
pub struct SinkhornEmitKernelArgs {
    pub num_tiles: c_int,
    pub mode: c_int,
    pub tile_cap: c_int,
    pub power_law: c_int,
    pub deterrence_beta: f64,
    pub min_flow: f64,
    pub tile_x: CuDevicePtr,
    pub tile_y: CuDevicePtr,
    pub outflows: CuDevicePtr,
    pub inflows: CuDevicePtr,
    pub a_factor: CuDevicePtr,
    pub b_factor: CuDevicePtr,
    pub max_out_edges: i64,
    pub out_src: CuDevicePtr,
    pub out_dst: CuDevicePtr,
    pub out_flow: CuDevicePtr,
    pub out_edge_count: CuDevicePtr,
}

impl SinkhornEmitKernelArgs {
    #[allow(clippy::too_many_arguments)]
    pub fn from_buffers(
        num_tiles: usize,
        mode: CoordMode,
        tile_cap: c_int,
        power_law: bool,
        deterrence_beta: f64,
        min_flow: f64,
        tile_x: CuDevicePtr,
        tile_y: CuDevicePtr,
        outflows: CuDevicePtr,
        inflows: CuDevicePtr,
        a_factor: CuDevicePtr,
        b_factor: CuDevicePtr,
        max_out_edges: i64,
        out_src: CuDevicePtr,
        out_dst: CuDevicePtr,
        out_flow: CuDevicePtr,
        out_edge_count: CuDevicePtr,
    ) -> Self {
        Self {
            num_tiles: num_tiles as c_int,
            mode: coord_mode_code(mode),
            tile_cap,
            power_law: c_int::from(power_law),
            deterrence_beta,
            min_flow,
            tile_x,
            tile_y,
            outflows,
            inflows,
            a_factor,
            b_factor,
            max_out_edges,
            out_src,
            out_dst,
            out_flow,
            out_edge_count,
        }
    }

    /// Validate scalar bounds and non-null device buffers when `num_tiles > 0`.
    pub fn validate(&self) -> Result<()> {
        if self.tile_cap <= 0
            || self.max_out_edges < 0
            || !self.deterrence_beta.is_finite()
            || !self.min_flow.is_finite()
        {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "sinkhorn_gravity_emit_f64 requires tile_cap >= 1, max_out_edges >= 0, and finite scalars",
            ));
        }
        if self.num_tiles > 0
            && (self.tile_x == 0
                || self.tile_y == 0
                || self.outflows == 0
                || self.inflows == 0
                || self.a_factor == 0
                || self.b_factor == 0
                || self.out_edge_count == 0)
        {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "sinkhorn_gravity_emit_f64 requires non-null tile, factor, and edge-count device buffers",
            ));
        }
        if self.num_tiles > 0
            && self.max_out_edges > 0
            && (self.out_src == 0 || self.out_dst == 0 || self.out_flow == 0)
        {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "sinkhorn_gravity_emit_f64 requires non-null output edge buffers when max_out_edges > 0",
            ));
        }
        Ok(())
    }

    pub fn as_kernel_params(&mut self) -> [*mut c_void; 17] {
        [
            &mut self.num_tiles as *mut _ as *mut c_void,
            &mut self.mode as *mut _ as *mut c_void,
            &mut self.tile_cap as *mut _ as *mut c_void,
            &mut self.power_law as *mut _ as *mut c_void,
            &mut self.deterrence_beta as *mut _ as *mut c_void,
            &mut self.min_flow as *mut _ as *mut c_void,
            &mut self.tile_x as *mut _ as *mut c_void,
            &mut self.tile_y as *mut _ as *mut c_void,
            &mut self.outflows as *mut _ as *mut c_void,
            &mut self.inflows as *mut _ as *mut c_void,
            &mut self.a_factor as *mut _ as *mut c_void,
            &mut self.b_factor as *mut _ as *mut c_void,
            &mut self.max_out_edges as *mut _ as *mut c_void,
            &mut self.out_src as *mut _ as *mut c_void,
            &mut self.out_dst as *mut _ as *mut c_void,
            &mut self.out_flow as *mut _ as *mut c_void,
            &mut self.out_edge_count as *mut _ as *mut c_void,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_property_launch_sizing_scales_with_sm_count_and_shmem_budget() {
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

        let kg_small = k_gyration_launch_config(&props_ws, 239).unwrap();
        assert_eq!(kg_small.block_dim_x, 64);
        assert_eq!(kg_small.grid_dim_x, 4);
        assert_eq!(kg_small.shared_mem_bytes, 0);
        assert_eq!(kg_small.tile_capacity, 0);

        let hm_large = home_and_max_dist_launch_config(&props_dc, 10_000).unwrap();
        assert_eq!(hm_large.block_dim_x, 128);
        assert_eq!(hm_large.grid_dim_x, 79);

        let sh_cfg = sinkhorn_gravity_launch_config(&props_dc, 4_000).unwrap();
        assert_eq!(sh_cfg.block_dim_x, 128);
        assert_eq!(sh_cfg.tile_capacity, 1024);
        assert_eq!(sh_cfg.shared_mem_bytes, 1024 * 24);
        assert!(sh_cfg.shared_mem_bytes as i32 <= props_dc.max_shared_mem_per_block);

        let tiny_shmem = HardwareProperties {
            max_shared_mem_per_block: 512,
            ..props_ws
        };
        let err = sinkhorn_gravity_launch_config(&tiny_shmem, 128).unwrap_err();
        assert_eq!(err.code, ErrorCode::DeviceMemoryExhausted);
        assert_eq!(err.refusal_class, RefusalClass::ResourceLimit);

        let overflow = (i32::MAX as usize) + 1;
        assert_eq!(
            k_gyration_launch_config(&props_ws, overflow).unwrap_err().code,
            ErrorCode::DeviceMemoryExhausted
        );
        assert_eq!(
            sinkhorn_gravity_launch_config(&props_ws, overflow).unwrap_err().code,
            ErrorCode::DeviceMemoryExhausted
        );

        assert_eq!(
            sinkhorn_initial_edge_capacity(4, &[10.0, 20.0, 0.0, 30.0], &[15.0, 15.0, 15.0, 15.0]),
            9
        );
    }

    #[test]
    fn validators_separate_invalid_input_from_kernel_capability_caps() {
        let offsets = [0_i64, 3];
        let x = [0.0, 10.0, 20.0];
        let y = [0.0, 5.0, 10.0];
        let t_ns = [0_i64, 1_000, 2_000];
        let locs = [1_i64, 2, 1];

        assert_eq!(
            validate_k_gyration_inputs(
                CoordMode::PlanarMetres,
                &offsets,
                &x,
                &y,
                &locs,
                SKMOB_EXT_MAX_TOP_K
            )
            .unwrap(),
            1
        );

        let err_zero =
            validate_k_gyration_inputs(CoordMode::PlanarMetres, &offsets, &x, &y, &locs, 0)
                .unwrap_err();
        assert_eq!(err_zero.code, ErrorCode::InvalidParameter);
        assert_eq!(err_zero.refusal_class, RefusalClass::InvalidInput);

        let err_cap = validate_k_gyration_inputs(
            CoordMode::PlanarMetres,
            &offsets,
            &x,
            &y,
            &locs,
            SKMOB_EXT_MAX_TOP_K + 1,
        )
        .unwrap_err();
        assert_eq!(err_cap.code, ErrorCode::InvalidParameter);
        assert_eq!(err_cap.refusal_class, RefusalClass::MissingCapability);

        assert_eq!(
            validate_home_and_max_dist_inputs(
                CoordMode::Wgs84Sphere,
                &offsets,
                &x,
                &y,
                &t_ns,
                &locs,
                22,
                6
            )
            .unwrap(),
            1
        );
        assert_eq!(
            validate_home_and_max_dist_inputs(
                CoordMode::Wgs84Sphere,
                &offsets,
                &x,
                &y,
                &t_ns,
                &locs,
                24,
                6
            )
            .unwrap_err()
            .code,
            ErrorCode::InvalidParameter
        );

        let tot = validate_sinkhorn_gravity_inputs(
            CoordMode::PlanarMetres,
            &[0.0, 1000.0, 2000.0],
            &[0.0, 500.0, 0.0],
            &[100.0, 150.0, 50.0],
            &[120.0, 80.0, 100.0],
            1.5,
            200,
            1e-9,
            0.0,
        )
        .unwrap();
        assert!((tot - 300.0).abs() < 1e-12);

        assert_eq!(
            validate_sinkhorn_gravity_inputs(
                CoordMode::PlanarMetres,
                &[0.0, 1000.0],
                &[0.0, 0.0],
                &[80.0, 20.0],
                &[80.0, 20.0],
                1.0,
                100,
                1e-8,
                0.0,
            )
            .unwrap_err()
            .code,
            ErrorCode::InvalidParameter
        );
    }

    #[test]
    fn nvrtc_symbols_and_per_slot_kernel_abi_layouts_match_cuda_signatures() {
        for sym in SKMOB_EXT_KERNEL_NAMES {
            let decl = format!("extern \"C\" __global__ void {sym}(");
            assert!(
                SKMOB_EXT_KERNEL_SRC.contains(&decl),
                "missing kernel entry declaration {decl:?} in skmob_ext_kernel.cu"
            );
        }
        assert!(SKMOB_EXT_KERNEL_SRC.contains("#define SKMOB_EXT_MAX_TOP_K 32"));
        assert!(SKMOB_EXT_KERNEL_SRC.contains("cugeo_mob_dist_m("));
        for line in SKMOB_EXT_KERNEL_SRC.lines() {
            assert!(
                !line.trim_start().starts_with("#include"),
                "skmob_ext_kernel.cu must remain headerless without #include directives"
            );
        }

        // 1. KGyrationKernelArgs: 8 slots.
        let mut kg = KGyrationKernelArgs::from_buffers(
            7,
            CoordMode::Wgs84Ellipsoid,
            5,
            0x1000,
            0x1100,
            0x1200,
            0x1300,
            0x1400,
        );
        kg.validate().unwrap();
        let kg_ptrs = kg.as_kernel_params();
        assert_eq!(kg_ptrs.len(), 8);
        assert_eq!(unsafe { *(kg_ptrs[0] as *const c_int) }, 7);
        assert_eq!(unsafe { *(kg_ptrs[1] as *const c_int) }, 2);
        assert_eq!(unsafe { *(kg_ptrs[2] as *const c_int) }, 5);
        for (idx, expected) in [0x1000_u64, 0x1100, 0x1200, 0x1300, 0x1400]
            .into_iter()
            .enumerate()
        {
            assert_eq!(
                unsafe { *(kg_ptrs[3 + idx] as *const CuDevicePtr) },
                expected,
                "KGyrationKernelArgs slot {}",
                3 + idx
            );
        }
        let mut bad_kg = kg;
        bad_kg.k_top = 33;
        assert_eq!(
            bad_kg.validate().unwrap_err().refusal_class,
            RefusalClass::MissingCapability
        );

        // 2. HomeAndMaxDistKernelArgs: 13 slots.
        let mut hm = HomeAndMaxDistKernelArgs::from_buffers(
            9,
            CoordMode::Wgs84Sphere,
            22,
            6,
            0x2000,
            0x2100,
            0x2200,
            0x2300,
            0x2400,
            0x2500,
            0x2600,
            0x2700,
            0x2800,
        );
        hm.validate().unwrap();
        let hm_ptrs = hm.as_kernel_params();
        assert_eq!(hm_ptrs.len(), 13);
        assert_eq!(unsafe { *(hm_ptrs[0] as *const c_int) }, 9);
        assert_eq!(unsafe { *(hm_ptrs[1] as *const c_int) }, 1);
        assert_eq!(unsafe { *(hm_ptrs[2] as *const c_int) }, 22);
        assert_eq!(unsafe { *(hm_ptrs[3] as *const c_int) }, 6);
        for (idx, expected) in [
            0x2000_u64, 0x2100, 0x2200, 0x2300, 0x2400, 0x2500, 0x2600, 0x2700, 0x2800,
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(
                unsafe { *(hm_ptrs[4 + idx] as *const CuDevicePtr) },
                expected,
                "HomeAndMaxDistKernelArgs slot {}",
                4 + idx
            );
        }
        let mut bad_hm = hm;
        bad_hm.out_home_x = 0;
        assert_eq!(bad_hm.validate().unwrap_err().code, ErrorCode::InvalidParameter);

        // 3. SinkhornRowStepKernelArgs: 11 slots.
        let mut row = SinkhornRowStepKernelArgs::from_buffers(
            16,
            CoordMode::PlanarMetres,
            64,
            true,
            1.75,
            0x3000,
            0x3100,
            0x3200,
            0x3300,
            0x3400,
            0x3500,
        );
        row.validate().unwrap();
        let row_ptrs = row.as_kernel_params();
        assert_eq!(row_ptrs.len(), 11);
        assert_eq!(unsafe { *(row_ptrs[0] as *const c_int) }, 16);
        assert_eq!(unsafe { *(row_ptrs[1] as *const c_int) }, 0);
        assert_eq!(unsafe { *(row_ptrs[2] as *const c_int) }, 64);
        assert_eq!(unsafe { *(row_ptrs[3] as *const c_int) }, 1);
        assert!((unsafe { *(row_ptrs[4] as *const f64) } - 1.75).abs() < 1e-15);
        for (idx, expected) in [0x3000_u64, 0x3100, 0x3200, 0x3300, 0x3400, 0x3500]
            .into_iter()
            .enumerate()
        {
            assert_eq!(
                unsafe { *(row_ptrs[5 + idx] as *const CuDevicePtr) },
                expected,
                "SinkhornRowStepKernelArgs slot {}",
                5 + idx
            );
        }
        let mut bad_row = row;
        bad_row.b_factor = 0;
        assert_eq!(bad_row.validate().unwrap_err().code, ErrorCode::InvalidParameter);

        // 4. SinkhornColStepKernelArgs: 11 slots.
        let mut col = SinkhornColStepKernelArgs::from_buffers(
            16,
            CoordMode::Wgs84Ellipsoid,
            64,
            false,
            0.35,
            0x4000,
            0x4100,
            0x4200,
            0x4300,
            0x4400,
            0x4500,
        );
        col.validate().unwrap();
        let col_ptrs = col.as_kernel_params();
        assert_eq!(col_ptrs.len(), 11);
        assert_eq!(unsafe { *(col_ptrs[0] as *const c_int) }, 16);
        assert_eq!(unsafe { *(col_ptrs[1] as *const c_int) }, 2);
        assert_eq!(unsafe { *(col_ptrs[2] as *const c_int) }, 64);
        assert_eq!(unsafe { *(col_ptrs[3] as *const c_int) }, 0);
        assert!((unsafe { *(col_ptrs[4] as *const f64) } - 0.35).abs() < 1e-15);
        for (idx, expected) in [0x4000_u64, 0x4100, 0x4200, 0x4300, 0x4400, 0x4500]
            .into_iter()
            .enumerate()
        {
            assert_eq!(
                unsafe { *(col_ptrs[5 + idx] as *const CuDevicePtr) },
                expected,
                "SinkhornColStepKernelArgs slot {}",
                5 + idx
            );
        }
        let mut bad_col = col;
        bad_col.a_factor = 0;
        assert_eq!(bad_col.validate().unwrap_err().code, ErrorCode::InvalidParameter);

        // 5. SinkhornEmitKernelArgs: 17 slots.
        let mut emit = SinkhornEmitKernelArgs::from_buffers(
            16,
            CoordMode::Wgs84Sphere,
            128,
            true,
            1.25,
            0.5,
            0x5000,
            0x5100,
            0x5200,
            0x5300,
            0x5400,
            0x5500,
            240,
            0x5600,
            0x5700,
            0x5800,
            0x5900,
        );
        emit.validate().unwrap();
        let emit_ptrs = emit.as_kernel_params();
        assert_eq!(emit_ptrs.len(), 17);
        assert_eq!(unsafe { *(emit_ptrs[0] as *const c_int) }, 16);
        assert_eq!(unsafe { *(emit_ptrs[1] as *const c_int) }, 1);
        assert_eq!(unsafe { *(emit_ptrs[2] as *const c_int) }, 128);
        assert_eq!(unsafe { *(emit_ptrs[3] as *const c_int) }, 1);
        assert!((unsafe { *(emit_ptrs[4] as *const f64) } - 1.25).abs() < 1e-15);
        assert!((unsafe { *(emit_ptrs[5] as *const f64) } - 0.5).abs() < 1e-15);
        for (idx, expected) in [0x5000_u64, 0x5100, 0x5200, 0x5300, 0x5400, 0x5500]
            .into_iter()
            .enumerate()
        {
            assert_eq!(
                unsafe { *(emit_ptrs[6 + idx] as *const CuDevicePtr) },
                expected,
                "SinkhornEmitKernelArgs slot {}",
                6 + idx
            );
        }
        assert_eq!(unsafe { *(emit_ptrs[12] as *const i64) }, 240);
        for (idx, expected) in [0x5600_u64, 0x5700, 0x5800, 0x5900].into_iter().enumerate() {
            assert_eq!(
                unsafe { *(emit_ptrs[13 + idx] as *const CuDevicePtr) },
                expected,
                "SinkhornEmitKernelArgs slot {}",
                13 + idx
            );
        }
        let mut bad_emit = emit;
        bad_emit.out_flow = 0;
        assert_eq!(bad_emit.validate().unwrap_err().code, ErrorCode::InvalidParameter);
    }
}
