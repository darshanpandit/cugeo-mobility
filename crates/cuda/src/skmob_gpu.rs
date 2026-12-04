// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host launch sizing, input admission, and `cuLaunchKernel` parameter builders for `skmob_kernels.cu`.
//!
//! Launch geometry derives strictly from runtime `HardwareProperties` (`multiprocessor_count`,
//! `max_shared_mem_per_block`, `compute_major`, `compute_minor`), never from device names or PCI IDs.

use crate::HardwareProperties;
use cugeo_mobility_core::{CoordMode, EprParams, ErrorCode, MobilityError, Result};
use serde::{Deserialize, Serialize};
use std::ffi::{c_int, c_uint, c_void};

/// Embedded NVRTC source for `scikit-mobility` entropy, tiled Radiation/Gravity flows, and Philox EPR kernels.
pub const SKMOB_KERNEL_SRC: &str = include_str!("skmob_kernels.cu");

pub const FN_LEMPEL_ZIV_ENTROPY: &str = "lempel_ziv_entropy_csr_f64";
pub const FN_RADIATION_FLOWS_TILED: &str = "radiation_flows_tiled_f64";
pub const FN_GRAVITY_FLOWS_TILED: &str = "gravity_flows_tiled_f64";
pub const FN_EPR_PHILOX_SIMULATE: &str = "epr_philox_simulate_f64";

pub const SKMOB_KERNEL_NAMES: [&str; 4] = [
    FN_LEMPEL_ZIV_ENTROPY,
    FN_RADIATION_FLOWS_TILED,
    FN_GRAVITY_FLOWS_TILED,
    FN_EPR_PHILOX_SIMULATE,
];

/// Device pointer representation matching `CUdeviceptr` (`u64`).
pub type SkmobDevicePtr = u64;

/// Map `CoordMode` onto the kernel `mode` integer (`0 = PlanarMetres`, `1 = Wgs84Sphere`, `2 = Wgs84Ellipsoid`).
#[inline]
pub const fn coord_mode_code(mode: CoordMode) -> c_int {
    match mode {
        CoordMode::PlanarMetres => 0,
        CoordMode::Wgs84Sphere => 1,
        CoordMode::Wgs84Ellipsoid => 2,
    }
}

/// Grid, block, dynamic shared-memory byte budget, and per-block tile capacity computed from `HardwareProperties`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelLaunchConfig {
    pub grid_dim_x: c_uint,
    pub block_dim_x: c_uint,
    pub shared_mem_bytes: c_uint,
    pub tile_capacity: c_int,
}

fn check_i32_count(len: usize, label: &str) -> Result<c_int> {
    c_int::try_from(len).map_err(|_| {
        MobilityError::new(
            ErrorCode::DeviceMemoryExhausted,
            format!("{label} count {len} exceeds 32-bit kernel index range"),
        )
    })
}

/// Compute warp-per-sequence launch geometry for `lempel_ziv_entropy_csr_f64`.
///
/// Each 32-lane warp evaluates one CSR sequence (`block_dim_x` is always a multiple of 32).
pub fn entropy_launch_config(props: &HardwareProperties, num_seqs: usize) -> Result<KernelLaunchConfig> {
    let _ = check_i32_count(num_seqs, "num_seqs")?;
    let sms = props.multiprocessor_count.max(1) as usize;
    let warps_per_block: usize = if num_seqs < sms * 4 { 2 } else { 4 };
    let block_dim_x = (warps_per_block * 32) as c_uint;
    let grid_dim_x = num_seqs.div_ceil(warps_per_block).max(1) as c_uint;
    Ok(KernelLaunchConfig {
        grid_dim_x,
        block_dim_x,
        shared_mem_bytes: 0,
        tile_capacity: 0,
    })
}

/// Compute windowed shared-memory launch geometry for `radiation_flows_tiled_f64`.
///
/// Requires `(20 * shmem_cap + 288)` bytes of dynamic shared memory for power-of-two `shmem_cap >= 64`.
pub fn radiation_launch_config(props: &HardwareProperties, num_tiles: usize) -> Result<KernelLaunchConfig> {
    let _ = check_i32_count(num_tiles, "num_tiles")?;
    const OVERHEAD_BYTES: usize = 36 * std::mem::size_of::<f64>();
    const BYTES_PER_SLOT: usize = 2 * std::mem::size_of::<f64>() + std::mem::size_of::<c_int>();
    const MIN_CAP: usize = 64;
    const MAX_CAP: usize = 2048;

    let max_shmem = props.max_shared_mem_per_block.max(0) as usize;
    if max_shmem < MIN_CAP * BYTES_PER_SLOT + OVERHEAD_BYTES {
        return Err(MobilityError::new(
            ErrorCode::DeviceMemoryExhausted,
            format!(
                "max_shared_mem_per_block ({max_shmem} B) below radiation minimum ({} B)",
                MIN_CAP * BYTES_PER_SLOT + OVERHEAD_BYTES
            ),
        ));
    }

    let max_fit_slots = (max_shmem - OVERHEAD_BYTES) / BYTES_PER_SLOT;
    let mut max_pow2 = MIN_CAP;
    while (max_pow2 << 1) <= max_fit_slots && (max_pow2 << 1) <= MAX_CAP {
        max_pow2 <<= 1;
    }

    let target_half = num_tiles.max(MIN_CAP / 2).next_power_of_two();
    let shmem_cap = target_half.saturating_mul(2).clamp(MIN_CAP, max_pow2);
    let shared_mem_bytes = (shmem_cap * BYTES_PER_SLOT + OVERHEAD_BYTES) as c_uint;

    let block_dim_x: c_uint = if shmem_cap <= 128 {
        64
    } else if shmem_cap <= 256 {
        128
    } else {
        256
    };
    let sms = props.multiprocessor_count.max(1) as usize;
    let grid_dim_x = num_tiles.min(sms * 8).max(1) as c_uint;

    Ok(KernelLaunchConfig {
        grid_dim_x,
        block_dim_x,
        shared_mem_bytes,
        tile_capacity: shmem_cap as c_int,
    })
}

/// Compute tiled shared-memory launch geometry for `gravity_flows_tiled_f64`.
///
/// Streams `(tile_x, tile_y, m^dest_exp)` in shared-memory tiles of `tile_capacity` (`24 * tile_capacity` bytes).
pub fn gravity_launch_config(props: &HardwareProperties, num_tiles: usize) -> Result<KernelLaunchConfig> {
    let _ = check_i32_count(num_tiles, "num_tiles")?;
    const BYTES_PER_TILE: usize = 3 * std::mem::size_of::<f64>();

    let max_shmem = props.max_shared_mem_per_block.max(0) as usize;
    let max_tile_cap = max_shmem / BYTES_PER_TILE;
    if max_tile_cap < 32 {
        return Err(MobilityError::new(
            ErrorCode::DeviceMemoryExhausted,
            format!(
                "max_shared_mem_per_block ({max_shmem} B) below gravity tile minimum ({} B)",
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

/// Compute per-agent launch geometry for `epr_philox_simulate_f64`.
///
/// Caches `(tile_x, tile_y, relevance)` in dynamic shared memory (`24 * num_tiles` bytes) during the
/// point-generation pass when the tessellation fits `max_shared_mem_per_block`, and falls back to
/// global memory (`tile_capacity = 0`, `shared_mem_bytes = 0`) for larger tessellations.
pub fn epr_launch_config(
    props: &HardwareProperties,
    num_agents: usize,
    num_tiles: usize,
    write_points: bool,
) -> Result<KernelLaunchConfig> {
    let _ = check_i32_count(num_agents, "num_agents")?;
    let _ = check_i32_count(num_tiles, "num_tiles")?;
    const BYTES_PER_TILE: usize = 3 * std::mem::size_of::<f64>();

    let block_dim_x = props.block_threads(num_agents);
    let grid_dim_x = (num_agents as c_uint).div_ceil(block_dim_x).max(1);
    let max_shmem = props.max_shared_mem_per_block.max(0) as usize;

    let (tile_capacity, shared_mem_bytes) =
        if write_points && num_tiles > 0 && num_tiles.saturating_mul(BYTES_PER_TILE) <= max_shmem {
            (num_tiles as c_int, (num_tiles * BYTES_PER_TILE) as c_uint)
        } else {
            (0, 0)
        };

    Ok(KernelLaunchConfig {
        grid_dim_x,
        block_dim_x,
        shared_mem_bytes,
        tile_capacity,
    })
}

/// Estimate initial sparse edge buffer capacity in `O(L)` before exact overflow retry.
pub fn initial_flow_edge_capacity(num_tiles: usize, outflows: &[f64]) -> usize {
    if num_tiles <= 1 {
        return 0;
    }
    let active_origins = outflows.iter().filter(|&&o| o.is_finite() && o > 0.0).count();
    if active_origins == 0 {
        return 0;
    }
    let exact_upper = active_origins.saturating_mul(num_tiles - 1);
    let linear_budget = num_tiles.saturating_mul(64).max(4096);
    exact_upper.min(linear_budget)
}

/// Validate CSR sequence offsets and location array against `cugeo_mobility_core::location_entropies`.
pub fn validate_entropy_inputs(seq_offsets: &[i64], loc_ids: &[i64]) -> Result<usize> {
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
    let num_seqs = seq_offsets.len() - 1;
    let _ = check_i32_count(num_seqs, "num_seqs")?;
    Ok(num_seqs)
}

/// Validate Radiation model slices against `cugeo_mobility_core::radiation_flows`; returns `total_mass`.
pub fn validate_radiation_inputs(
    tile_x: &[f64],
    tile_y: &[f64],
    relevance: &[f64],
    outflows: &[f64],
) -> Result<f64> {
    let l = tile_x.len();
    if tile_y.len() != l || relevance.len() != l || outflows.len() != l {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            "tile_x, tile_y, relevance, and outflows must have identical length",
        ));
    }
    let _ = check_i32_count(l, "num_tiles")?;
    let total_mass: f64 = relevance.iter().sum();
    if total_mass <= 0.0 || relevance.iter().any(|&m| !m.is_finite() || m < 0.0) {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "relevance values must be finite, non-negative, and have positive sum",
        ));
    }
    Ok(total_mass)
}

/// Validate singly-constrained Gravity model slices against `cugeo_mobility_core::gravity_flows_singly_constrained`.
pub fn validate_gravity_inputs(
    tile_x: &[f64],
    tile_y: &[f64],
    relevance: &[f64],
    outflows: &[f64],
) -> Result<()> {
    let l = tile_x.len();
    if tile_y.len() != l || relevance.len() != l || outflows.len() != l {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            "tile_x, tile_y, relevance, and outflows must have identical length",
        ));
    }
    let _ = check_i32_count(l, "num_tiles")?;
    Ok(())
}

/// Host mirror of Density-EPR scalar parameters for `epr_philox_simulate_f64`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EprDeviceConfig {
    pub rho: f64,
    pub gamma: f64,
    pub beta: f64,
    pub tau_min_s: f64,
    pub max_wait_s: f64,
    pub spatial_exp: f64,
}

impl Default for EprDeviceConfig {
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

impl From<&EprParams> for EprDeviceConfig {
    fn from(params: &EprParams) -> Self {
        Self {
            rho: params.rho,
            gamma: params.gamma,
            beta: params.beta,
            tau_min_s: params.tau_min_s,
            max_wait_s: params.max_wait_s,
            spatial_exp: params.spatial_exp,
        }
    }
}

impl From<EprParams> for EprDeviceConfig {
    fn from(params: EprParams) -> Self {
        Self::from(&params)
    }
}

impl EprDeviceConfig {
    /// Validate Density-EPR parameter bounds; returns `ErrorCode::InvalidParameter` on violations.
    pub fn validate(&self) -> Result<()> {
        if !self.rho.is_finite() || self.rho <= 0.0 || self.rho > 1.0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "rho must be finite and in (0.0, 1.0]",
            ));
        }
        if !self.gamma.is_finite() || self.gamma <= 0.0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "gamma must be finite and > 0.0",
            ));
        }
        if !self.beta.is_finite() || self.beta <= 0.0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "beta must be finite and > 0.0",
            ));
        }
        if !self.tau_min_s.is_finite() || self.tau_min_s <= 0.0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "tau_min_s must be finite and > 0.0",
            ));
        }
        if !self.max_wait_s.is_finite() || self.max_wait_s < self.tau_min_s {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "max_wait_s must be finite and >= tau_min_s",
            ));
        }
        if !self.spatial_exp.is_finite() || self.spatial_exp < 0.0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "spatial_exp must be finite and >= 0.0",
            ));
        }
        Ok(())
    }
}

/// Validate tessellation slices, geodetic domain, time window, and `EprDeviceConfig` before GPU EPR launch.
#[allow(clippy::too_many_arguments)]
pub fn validate_epr_inputs(
    mode: CoordMode,
    tile_x: &[f64],
    tile_y: &[f64],
    relevance: &[f64],
    num_agents: usize,
    t_start_ns: i64,
    t_end_ns: i64,
    cfg: &EprDeviceConfig,
) -> Result<()> {
    cfg.validate()?;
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
    let _ = check_i32_count(l, "num_tiles")?;
    let _ = check_i32_count(num_agents, "num_agents")?;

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

    let mut total_mass = 0.0_f64;
    let mut has_positive = false;
    for &m in relevance {
        if !m.is_finite() || m < 0.0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "relevance values must be finite and non-negative",
            ));
        }
        if m > 0.0 {
            has_positive = true;
        }
        total_mass += m;
    }
    if total_mass <= 0.0 || !has_positive {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "relevance sum must be strictly positive",
        ));
    }
    Ok(())
}

/// Convert per-agent counts from `epr_philox_simulate_f64` (`write_points == 0`) into CSR `traj_offsets`.
pub fn csr_offsets_from_counts(counts: &[i64]) -> Result<Vec<i64>> {
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    offsets.push(0_i64);
    let mut acc = 0_i64;
    for &c in counts {
        if c < 0 {
            return Err(MobilityError::new(
                ErrorCode::NonMonotonicOffsets,
                "per-agent trajectory count cannot be negative",
            ));
        }
        acc = acc.checked_add(c).ok_or_else(|| {
            MobilityError::new(
                ErrorCode::DeviceMemoryExhausted,
                "total generated trajectory point count overflowed i64",
            )
        })?;
        offsets.push(acc);
    }
    Ok(offsets)
}

/// Owned `cuLaunchKernel` argument block for `lempel_ziv_entropy_csr_f64`.
#[derive(Debug, Clone, Copy)]
pub struct EntropyKernelArgs {
    pub num_seqs: c_int,
    pub seq_offsets: SkmobDevicePtr,
    pub loc_ids: SkmobDevicePtr,
    pub out_random_entropy: SkmobDevicePtr,
    pub out_uncorrelated_entropy: SkmobDevicePtr,
    pub out_real_entropy: SkmobDevicePtr,
}

impl EntropyKernelArgs {
    pub fn as_kernel_params(&mut self) -> [*mut c_void; 6] {
        [
            &mut self.num_seqs as *mut _ as *mut c_void,
            &mut self.seq_offsets as *mut _ as *mut c_void,
            &mut self.loc_ids as *mut _ as *mut c_void,
            &mut self.out_random_entropy as *mut _ as *mut c_void,
            &mut self.out_uncorrelated_entropy as *mut _ as *mut c_void,
            &mut self.out_real_entropy as *mut _ as *mut c_void,
        ]
    }
}

/// Owned `cuLaunchKernel` argument block for `radiation_flows_tiled_f64`.
#[derive(Debug, Clone, Copy)]
pub struct RadiationKernelArgs {
    pub num_tiles: c_int,
    pub mode: c_int,
    pub shmem_cap: c_int,
    pub total_mass: f64,
    pub min_flow: f64,
    pub tile_x: SkmobDevicePtr,
    pub tile_y: SkmobDevicePtr,
    pub relevance: SkmobDevicePtr,
    pub outflows: SkmobDevicePtr,
    pub max_out_edges: i64,
    pub out_src: SkmobDevicePtr,
    pub out_dst: SkmobDevicePtr,
    pub out_flow: SkmobDevicePtr,
    pub out_edge_count: SkmobDevicePtr,
}

impl RadiationKernelArgs {
    pub fn as_kernel_params(&mut self) -> [*mut c_void; 14] {
        [
            &mut self.num_tiles as *mut _ as *mut c_void,
            &mut self.mode as *mut _ as *mut c_void,
            &mut self.shmem_cap as *mut _ as *mut c_void,
            &mut self.total_mass as *mut _ as *mut c_void,
            &mut self.min_flow as *mut _ as *mut c_void,
            &mut self.tile_x as *mut _ as *mut c_void,
            &mut self.tile_y as *mut _ as *mut c_void,
            &mut self.relevance as *mut _ as *mut c_void,
            &mut self.outflows as *mut _ as *mut c_void,
            &mut self.max_out_edges as *mut _ as *mut c_void,
            &mut self.out_src as *mut _ as *mut c_void,
            &mut self.out_dst as *mut _ as *mut c_void,
            &mut self.out_flow as *mut _ as *mut c_void,
            &mut self.out_edge_count as *mut _ as *mut c_void,
        ]
    }
}

/// Owned `cuLaunchKernel` argument block for `gravity_flows_tiled_f64`.
#[derive(Debug, Clone, Copy)]
pub struct GravityKernelArgs {
    pub num_tiles: c_int,
    pub mode: c_int,
    pub tile_cap: c_int,
    pub power_law: c_int,
    pub dest_exp: f64,
    pub deterrence_beta: f64,
    pub min_flow: f64,
    pub tile_x: SkmobDevicePtr,
    pub tile_y: SkmobDevicePtr,
    pub relevance: SkmobDevicePtr,
    pub outflows: SkmobDevicePtr,
    pub max_out_edges: i64,
    pub out_src: SkmobDevicePtr,
    pub out_dst: SkmobDevicePtr,
    pub out_flow: SkmobDevicePtr,
    pub out_edge_count: SkmobDevicePtr,
}

impl GravityKernelArgs {
    pub fn as_kernel_params(&mut self) -> [*mut c_void; 16] {
        [
            &mut self.num_tiles as *mut _ as *mut c_void,
            &mut self.mode as *mut _ as *mut c_void,
            &mut self.tile_cap as *mut _ as *mut c_void,
            &mut self.power_law as *mut _ as *mut c_void,
            &mut self.dest_exp as *mut _ as *mut c_void,
            &mut self.deterrence_beta as *mut _ as *mut c_void,
            &mut self.min_flow as *mut _ as *mut c_void,
            &mut self.tile_x as *mut _ as *mut c_void,
            &mut self.tile_y as *mut _ as *mut c_void,
            &mut self.relevance as *mut _ as *mut c_void,
            &mut self.outflows as *mut _ as *mut c_void,
            &mut self.max_out_edges as *mut _ as *mut c_void,
            &mut self.out_src as *mut _ as *mut c_void,
            &mut self.out_dst as *mut _ as *mut c_void,
            &mut self.out_flow as *mut _ as *mut c_void,
            &mut self.out_edge_count as *mut _ as *mut c_void,
        ]
    }
}

/// Owned `cuLaunchKernel` argument block for `epr_philox_simulate_f64`.
#[derive(Debug, Clone, Copy)]
pub struct EprKernelArgs {
    pub num_agents: c_int,
    pub num_tiles: c_int,
    pub mode: c_int,
    pub shmem_tiles: c_int,
    pub write_points: c_int,
    pub max_steps_per_agent: c_int,
    pub seed: u64,
    pub t_start_ns: i64,
    pub t_end_ns: i64,
    pub rho: f64,
    pub gamma: f64,
    pub beta: f64,
    pub tau_min_s: f64,
    pub max_wait_s: f64,
    pub spatial_exp: f64,
    pub tile_x: SkmobDevicePtr,
    pub tile_y: SkmobDevicePtr,
    pub relevance: SkmobDevicePtr,
    pub traj_offsets: SkmobDevicePtr,
    pub out_counts: SkmobDevicePtr,
    pub out_x: SkmobDevicePtr,
    pub out_y: SkmobDevicePtr,
    pub out_t_ns: SkmobDevicePtr,
    pub out_tile_idx: SkmobDevicePtr,
}

impl EprKernelArgs {
    #[allow(clippy::too_many_arguments)]
    pub fn from_config(
        num_agents: usize,
        num_tiles: usize,
        mode: CoordMode,
        shmem_tiles: c_int,
        write_points: bool,
        max_steps_per_agent: c_int,
        seed: u64,
        t_start_ns: i64,
        t_end_ns: i64,
        cfg: &EprDeviceConfig,
        tile_x: SkmobDevicePtr,
        tile_y: SkmobDevicePtr,
        relevance: SkmobDevicePtr,
        traj_offsets: SkmobDevicePtr,
        out_counts: SkmobDevicePtr,
        out_x: SkmobDevicePtr,
        out_y: SkmobDevicePtr,
        out_t_ns: SkmobDevicePtr,
        out_tile_idx: SkmobDevicePtr,
    ) -> Self {
        Self {
            num_agents: num_agents as c_int,
            num_tiles: num_tiles as c_int,
            mode: coord_mode_code(mode),
            shmem_tiles,
            write_points: c_int::from(write_points),
            max_steps_per_agent,
            seed,
            t_start_ns,
            t_end_ns,
            rho: cfg.rho,
            gamma: cfg.gamma,
            beta: cfg.beta,
            tau_min_s: cfg.tau_min_s,
            max_wait_s: cfg.max_wait_s,
            spatial_exp: cfg.spatial_exp,
            tile_x,
            tile_y,
            relevance,
            traj_offsets,
            out_counts,
            out_x,
            out_y,
            out_t_ns,
            out_tile_idx,
        }
    }

    /// Validate device workspace pointers before launching `epr_philox_simulate_f64`.
    pub fn validate(&self) -> Result<()> {
        if self.write_points == 0 {
            if self.num_agents > 0 && self.out_counts == 0 {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    "epr_philox_simulate_f64 count pass requires non-null out_counts",
                ));
            }
            return Ok(());
        }
        if self.num_agents > 0
            && (self.traj_offsets == 0 || self.out_x == 0 || self.out_y == 0 || self.out_t_ns == 0)
        {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "epr_philox_simulate_f64 write pass requires non-null CSR output buffers",
            ));
        }
        if self.num_agents > 0 && self.num_tiles > 64 && self.out_tile_idx == 0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "epr_philox_simulate_f64 write pass requires non-null out_tile_idx when num_tiles > 64",
            ));
        }
        Ok(())
    }

    pub fn as_kernel_params(&mut self) -> [*mut c_void; 24] {
        [
            &mut self.num_agents as *mut _ as *mut c_void,
            &mut self.num_tiles as *mut _ as *mut c_void,
            &mut self.mode as *mut _ as *mut c_void,
            &mut self.shmem_tiles as *mut _ as *mut c_void,
            &mut self.write_points as *mut _ as *mut c_void,
            &mut self.max_steps_per_agent as *mut _ as *mut c_void,
            &mut self.seed as *mut _ as *mut c_void,
            &mut self.t_start_ns as *mut _ as *mut c_void,
            &mut self.t_end_ns as *mut _ as *mut c_void,
            &mut self.rho as *mut _ as *mut c_void,
            &mut self.gamma as *mut _ as *mut c_void,
            &mut self.beta as *mut _ as *mut c_void,
            &mut self.tau_min_s as *mut _ as *mut c_void,
            &mut self.max_wait_s as *mut _ as *mut c_void,
            &mut self.spatial_exp as *mut _ as *mut c_void,
            &mut self.tile_x as *mut _ as *mut c_void,
            &mut self.tile_y as *mut _ as *mut c_void,
            &mut self.relevance as *mut _ as *mut c_void,
            &mut self.traj_offsets as *mut _ as *mut c_void,
            &mut self.out_counts as *mut _ as *mut c_void,
            &mut self.out_x as *mut _ as *mut c_void,
            &mut self.out_y as *mut _ as *mut c_void,
            &mut self.out_t_ns as *mut _ as *mut c_void,
            &mut self.out_tile_idx as *mut _ as *mut c_void,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cugeo_mobility_core::RefusalClass;

    #[test]
    fn hardware_property_launch_sizing_respects_shmem_budgets_and_fallbacks() {
        let props_48k = HardwareProperties {
            device_ordinal: 0,
            compute_major: 8,
            compute_minor: 0,
            multiprocessor_count: 108,
            max_shared_mem_per_block: 49_152,
        };

        let ent_small = entropy_launch_config(&props_48k, 10).unwrap();
        assert_eq!(ent_small.block_dim_x % 32, 0);
        assert_eq!(ent_small.shared_mem_bytes, 0);
        let ent_large = entropy_launch_config(&props_48k, 100_000).unwrap();
        assert_eq!(ent_large.block_dim_x, 128);
        assert_eq!(ent_large.grid_dim_x, 25_000);

        let rad_small = radiation_launch_config(&props_48k, 40).unwrap();
        assert!((rad_small.tile_capacity as u32).is_power_of_two());
        assert!(rad_small.shared_mem_bytes as i32 <= props_48k.max_shared_mem_per_block);

        let rad_huge = radiation_launch_config(&props_48k, 25_000).unwrap();
        assert_eq!(rad_huge.tile_capacity, 2048);
        assert!(rad_huge.shared_mem_bytes as i32 <= props_48k.max_shared_mem_per_block);
        assert_eq!(rad_huge.grid_dim_x, 108 * 8);

        let grav = gravity_launch_config(&props_48k, 5_000).unwrap();
        assert!(grav.shared_mem_bytes as i32 <= props_48k.max_shared_mem_per_block);
        assert!(grav.tile_capacity >= grav.block_dim_x as i32);

        let epr_cached = epr_launch_config(&props_48k, 100_000, 512, true).unwrap();
        assert_eq!(epr_cached.tile_capacity, 512);
        assert_eq!(epr_cached.shared_mem_bytes, 512 * 24);

        let epr_count_pass = epr_launch_config(&props_48k, 100_000, 512, false).unwrap();
        assert_eq!(epr_count_pass.tile_capacity, 0);
        assert_eq!(epr_count_pass.shared_mem_bytes, 0);

        let epr_global_fallback = epr_launch_config(&props_48k, 100_000, 10_000, true).unwrap();
        assert_eq!(epr_global_fallback.tile_capacity, 0);
        assert_eq!(epr_global_fallback.shared_mem_bytes, 0);

        let tiny_shmem = HardwareProperties {
            max_shared_mem_per_block: 512,
            ..props_48k
        };
        let err = radiation_launch_config(&tiny_shmem, 128).unwrap_err();
        assert_eq!(err.code, ErrorCode::DeviceMemoryExhausted);
        assert_eq!(err.refusal_class, RefusalClass::ResourceLimit);
    }

    #[test]
    fn kernel_sources_validators_and_param_blocks_preserve_contracts() {
        for sym in SKMOB_KERNEL_NAMES {
            assert!(
                SKMOB_KERNEL_SRC.contains(sym),
                "missing kernel entry {sym} in skmob_kernels.cu"
            );
        }
        assert!(
            SKMOB_KERNEL_SRC.contains("log2(n)"),
            "lempel_ziv_entropy_csr_f64 comment and formula must state log2(n)"
        );
        assert_eq!(coord_mode_code(CoordMode::PlanarMetres), 0);
        assert_eq!(coord_mode_code(CoordMode::Wgs84Sphere), 1);
        assert_eq!(coord_mode_code(CoordMode::Wgs84Ellipsoid), 2);

        assert_eq!(validate_entropy_inputs(&[0, 3, 5], &[1, 2, 1, 4, 4]).unwrap(), 2);
        assert_eq!(
            validate_entropy_inputs(&[], &[]).unwrap_err().code,
            ErrorCode::EmptyOffsets
        );
        assert_eq!(
            validate_radiation_inputs(&[0.0, 1.0], &[0.0, 1.0], &[0.0, 0.0], &[1.0, 1.0])
                .unwrap_err()
                .code,
            ErrorCode::InvalidParameter
        );
        assert_eq!(csr_offsets_from_counts(&[3, 0, 5]).unwrap(), vec![0, 3, 3, 8]);

        let core_params = EprParams::default();
        let dev_cfg = EprDeviceConfig::from(&core_params);
        dev_cfg.validate().unwrap();

        let mut epr_args = EprKernelArgs::from_config(
            100_000,
            80,
            CoordMode::Wgs84Sphere,
            80,
            true,
            0,
            42,
            0,
            3_600_000_000_000,
            &dev_cfg,
            8,
            16,
            24,
            32,
            0,
            40,
            48,
            56,
            64,
        );
        epr_args.validate().unwrap();
        let ptrs = epr_args.as_kernel_params();
        assert_eq!(ptrs.len(), 24);
        assert!(ptrs.iter().all(|p| !p.is_null()));

        // Missing out_tile_idx when num_tiles > 64 and write_points == true must refuse.
        epr_args.out_tile_idx = 0;
        let err = epr_args.validate().unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);
        assert_eq!(err.refusal_class, RefusalClass::InvalidInput);
    }
}
