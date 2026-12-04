// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host orchestration and data-shape length bucketing for two-pass GPU stay-point extraction.
//!
//! Contract:
//! - Units: `dist_threshold_m` in metres (`> 0.0`, finite); `min_duration_ns` in nanoseconds (`> 0`);
//!   `max_gap_ns` in nanoseconds (`Some(> 0)` or `None` when disabled).
//! - Coordinate modes: `PlanarMetres` (`0`), `Wgs84Sphere` (`1`, `R = 6_371_008.8 m`), `Wgs84Ellipsoid` (`2`).
//! - Empty and `< 2`-point trajectories emit zero stay-points without error once thresholds validate.
//! - Ordering: emitted `StayPoint` records appear in deterministic CSR trajectory order `[0..M)` and
//!   chronological window order within each trajectory, using two passes (`count` -> exclusive scan -> `emit`)
//!   with zero device atomics.
//! - Stream semantics: launches execute on the context default stream (`null`) and synchronize before
//!   host materialization; all temporary device allocations release via `DeviceBuffer` RAII before returning.

use crate::{check_cu, DeviceBuffer};
use cugeo_mobility_core::{
    CoordMode, ErrorCode, MobilityError, Result, StayPoint, TrajectoryBuffer,
};
use serde::{Deserialize, Serialize};
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::ptr;

/// Embedded NVRTC CUDA C++ source implementing `staypoints_*_csr_f64` kernels.
pub const STAYPOINTS_KERNEL_SRC: &str = include_str!("staypoints_kernel.cu");

/// Point-count cutoff separating thread-per-trajectory (`<= 256`) and warp-per-trajectory (`> 256`) buckets.
pub const SHORT_TRAJECTORY_MAX_POINTS: i64 = 256;

/// Hardware warp width in lanes for `SM >= 7.0` warp-cooperative kernels.
pub const WARP_SIZE: u32 = 32;

/// Pass 1 thread-per-trajectory kernel symbol name.
pub const FN_STAYPOINTS_COUNT: &str = "staypoints_count_csr_f64";

/// Pass 1 warp-per-trajectory kernel symbol name.
pub const FN_STAYPOINTS_WARP_COUNT: &str = "staypoints_warp_count_csr_f64";

/// Pass 2 thread-per-trajectory kernel symbol name.
pub const FN_STAYPOINTS_EMIT: &str = "staypoints_emit_csr_f64";

/// Pass 2 warp-per-trajectory kernel symbol name.
pub const FN_STAYPOINTS_WARP_EMIT: &str = "staypoints_warp_csr_f64";

/// CUDA Driver status code alias matching `CUresult`.
pub type CuResult = c_int;

/// Opaque CUDA module handle (`CUmodule`).
pub type CuModule = *mut c_void;

/// Opaque CUDA kernel function handle (`CUfunction`).
pub type CuFunction = *mut c_void;

/// Opaque CUDA stream handle (`CUstream`).
pub type CuStream = *mut c_void;

/// Device virtual address (`CUdeviceptr`).
pub type CuDevicePtr = u64;

/// Partition of CSR trajectory indices `[0..M)` by trajectory point length.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LengthBuckets {
    /// Trajectory indices `ti` where `offsets[ti + 1] - offsets[ti] <= SHORT_TRAJECTORY_MAX_POINTS`.
    pub short: Vec<i32>,
    /// Trajectory indices `ti` where `offsets[ti + 1] - offsets[ti] > SHORT_TRAJECTORY_MAX_POINTS`.
    pub long: Vec<i32>,
}

impl LengthBuckets {
    /// Total number of partitioned trajectories (`short.len() + long.len()`).
    #[inline]
    pub fn total_trajectories(&self) -> usize {
        self.short.len() + self.long.len()
    }

    /// True when both `short` and `long` buckets contain zero trajectories.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.short.is_empty() && self.long.is_empty()
    }
}

/// Partition CSR trajectory indices into `short` (`len <= 256`) and `long` (`len > 256`) buckets in `O(M)` time.
///
/// Preserves ascending trajectory index order within each bucket. Returns empty buckets when `offsets.len() <= 1`.
pub fn classify_trajectory_buckets(offsets: &[i64]) -> LengthBuckets {
    if offsets.len() <= 1 {
        return LengthBuckets::default();
    }
    let m = offsets.len() - 1;
    let mut short = Vec::new();
    let mut long = Vec::new();
    for ti in 0..m {
        let len = offsets[ti + 1] - offsets[ti];
        if len <= SHORT_TRAJECTORY_MAX_POINTS {
            short.push(ti as i32);
        } else {
            long.push(ti as i32);
        }
    }
    LengthBuckets { short, long }
}

/// Compute exclusive prefix sum of `counts` (`len == M`) into CSR offsets of length `M + 1` in `O(M)` time.
pub fn exclusive_prefix_sum(counts: &[i64]) -> Vec<i64> {
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    let mut acc = 0_i64;
    offsets.push(0);
    for &c in counts {
        acc += c;
        offsets.push(acc);
    }
    offsets
}

/// Encode `CoordMode` into the integer discriminant expected by `staypoints_kernel.cu`.
#[inline]
pub const fn coord_mode_code(mode: CoordMode) -> c_int {
    match mode {
        CoordMode::PlanarMetres => 0,
        CoordMode::Wgs84Sphere => 1,
        CoordMode::Wgs84Ellipsoid => 2,
    }
}

/// Compute `(grid_x, block_x)` for 1-thread-per-trajectory kernels from `num_short` and runtime SM count.
///
/// Precondition: `num_short > 0`.
#[inline]
pub fn short_launch_dims(num_short: usize, multiprocessor_count: i32) -> (u32, u32) {
    let sms = multiprocessor_count.max(1) as usize;
    let block: u32 = if num_short < sms * 4 {
        64
    } else if num_short < sms * 32 {
        128
    } else {
        256
    };
    let grid = (num_short as u64).div_ceil(block as u64) as u32;
    (grid.max(1), block)
}

/// Compute `(grid_x, block_x)` for 1-warp-per-trajectory kernels from `num_long` and runtime SM count.
///
/// Guarantees `block_x` is an exact positive multiple of `WARP_SIZE` (`32`). Uses 1 warp per block when
/// `num_long <= 2 * SM` so heavy trajectories spread across distinct SMs rather than packing onto a single SM.
#[inline]
pub fn long_warp_launch_dims(num_long: usize, multiprocessor_count: i32) -> (u32, u32) {
    let sms = multiprocessor_count.max(1) as usize;
    let warps_per_block: u32 = if num_long <= sms * 2 {
        1
    } else if num_long <= sms * 8 {
        2
    } else {
        4
    };
    let block = warps_per_block * WARP_SIZE;
    let grid = (num_long as u64).div_ceil(warps_per_block as u64) as u32;
    (grid.max(1), block)
}

/// Validate `dist_threshold_m` and `min_duration_ns`.
pub fn validate_staypoint_params(dist_threshold_m: f64, min_duration_ns: i64) -> Result<()> {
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
    Ok(())
}

/// Validate `dist_threshold_m`, `min_duration_ns`, and optional `max_gap_ns`, returning `-1` when `None`.
pub fn validate_staypoint_params_with_gap(
    dist_threshold_m: f64,
    min_duration_ns: i64,
    max_gap_ns: Option<i64>,
) -> Result<i64> {
    validate_staypoint_params(dist_threshold_m, min_duration_ns)?;
    match max_gap_ns {
        None => Ok(-1),
        Some(gap) if gap <= 0 => Err(MobilityError::new(
            ErrorCode::NonPositiveThreshold,
            "max_gap_ns must be strictly positive when specified",
        )),
        Some(gap) => Ok(gap),
    }
}

/// Dynamically loaded CUDA Driver entry points required to allocate, transfer, launch, and synchronize.
#[derive(Clone, Copy)]
pub struct CudaDriverFns {
    pub cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    pub cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    pub cu_memcpy_htod: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    pub cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    pub cu_launch_kernel: unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    pub cu_ctx_sync: unsafe extern "C" fn() -> CuResult,
}

/// Resolved `CUfunction` handles and two-pass host launcher for GPU stay-point detection.
#[derive(Debug, Clone, Copy)]
pub struct StaypointsKernelLauncher {
    pub fn_count_short: CuFunction,
    pub fn_count_warp: CuFunction,
    pub fn_emit_short: CuFunction,
    pub fn_emit_warp: CuFunction,
}

unsafe impl Send for StaypointsKernelLauncher {}
unsafe impl Sync for StaypointsKernelLauncher {}

impl StaypointsKernelLauncher {
    /// Resolve all four stay-point kernel entry points from an NVRTC-compiled `CuModule`.
    ///
    /// # Safety
    /// `module` must be a valid loaded `CUmodule` containing the symbols compiled from
    /// [`STAYPOINTS_KERNEL_SRC`], and `cu_mod_get_fn` must point to `cuModuleGetFunction`.
    pub unsafe fn from_module(
        module: CuModule,
        cu_mod_get_fn: unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    ) -> Result<Self> {
        let resolve = |name: &str| -> Result<CuFunction> {
            let c_name = CString::new(name)
                .map_err(|e| MobilityError::new(ErrorCode::InvalidParameter, e.to_string()))?;
            let mut func: CuFunction = ptr::null_mut();
            check_cu(cu_mod_get_fn(&mut func, module, c_name.as_ptr()), name)?;
            Ok(func)
        };
        Ok(Self {
            fn_count_short: resolve(FN_STAYPOINTS_COUNT)?,
            fn_count_warp: resolve(FN_STAYPOINTS_WARP_COUNT)?,
            fn_emit_short: resolve(FN_STAYPOINTS_EMIT)?,
            fn_emit_warp: resolve(FN_STAYPOINTS_WARP_EMIT)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_count_kernel(
        &self,
        driver: &CudaDriverFns,
        func: CuFunction,
        grid: u32,
        block: u32,
        num_items: c_int,
        mode: c_int,
        dist_threshold_m: f64,
        min_duration_ns: i64,
        max_gap_ns: i64,
        include_last: c_int,
        d_traj_indices: CuDevicePtr,
        d_offsets: CuDevicePtr,
        d_x: CuDevicePtr,
        d_y: CuDevicePtr,
        d_t_ns: CuDevicePtr,
        d_out_counts: CuDevicePtr,
        label: &str,
    ) -> Result<()> {
        let mut p_num = num_items;
        let mut p_mode = mode;
        let mut p_dist = dist_threshold_m;
        let mut p_dur = min_duration_ns;
        let mut p_gap = max_gap_ns;
        let mut p_inc = include_last;
        let mut p_idx = d_traj_indices;
        let mut p_off = d_offsets;
        let mut p_x = d_x;
        let mut p_y = d_y;
        let mut p_t = d_t_ns;
        let mut p_cnt = d_out_counts;
        let mut params: [*mut c_void; 12] = [
            &mut p_num as *mut _ as *mut c_void,
            &mut p_mode as *mut _ as *mut c_void,
            &mut p_dist as *mut _ as *mut c_void,
            &mut p_dur as *mut _ as *mut c_void,
            &mut p_gap as *mut _ as *mut c_void,
            &mut p_inc as *mut _ as *mut c_void,
            &mut p_idx as *mut _ as *mut c_void,
            &mut p_off as *mut _ as *mut c_void,
            &mut p_x as *mut _ as *mut c_void,
            &mut p_y as *mut _ as *mut c_void,
            &mut p_t as *mut _ as *mut c_void,
            &mut p_cnt as *mut _ as *mut c_void,
        ];
        check_cu(
            (driver.cu_launch_kernel)(
                func,
                grid,
                1,
                1,
                block,
                1,
                1,
                0,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            label,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_emit_kernel(
        &self,
        driver: &CudaDriverFns,
        func: CuFunction,
        grid: u32,
        block: u32,
        num_items: c_int,
        mode: c_int,
        dist_threshold_m: f64,
        min_duration_ns: i64,
        max_gap_ns: i64,
        include_last: c_int,
        d_traj_indices: CuDevicePtr,
        d_offsets: CuDevicePtr,
        d_x: CuDevicePtr,
        d_y: CuDevicePtr,
        d_t_ns: CuDevicePtr,
        d_traj_ids: CuDevicePtr,
        d_sp_offsets: CuDevicePtr,
        d_out_traj_id: CuDevicePtr,
        d_out_x: CuDevicePtr,
        d_out_y: CuDevicePtr,
        d_out_started_ns: CuDevicePtr,
        d_out_finished_ns: CuDevicePtr,
        d_out_point_count: CuDevicePtr,
        d_out_start_offset: CuDevicePtr,
        d_out_end_offset: CuDevicePtr,
        label: &str,
    ) -> Result<()> {
        let mut p_num = num_items;
        let mut p_mode = mode;
        let mut p_dist = dist_threshold_m;
        let mut p_dur = min_duration_ns;
        let mut p_gap = max_gap_ns;
        let mut p_inc = include_last;
        let mut p_idx = d_traj_indices;
        let mut p_off = d_offsets;
        let mut p_x = d_x;
        let mut p_y = d_y;
        let mut p_t = d_t_ns;
        let mut p_tids = d_traj_ids;
        let mut p_sp_off = d_sp_offsets;
        let mut p_out_tid = d_out_traj_id;
        let mut p_out_x = d_out_x;
        let mut p_out_y = d_out_y;
        let mut p_out_s_ns = d_out_started_ns;
        let mut p_out_f_ns = d_out_finished_ns;
        let mut p_out_cnt = d_out_point_count;
        let mut p_out_s_off = d_out_start_offset;
        let mut p_out_e_off = d_out_end_offset;
        let mut params: [*mut c_void; 21] = [
            &mut p_num as *mut _ as *mut c_void,
            &mut p_mode as *mut _ as *mut c_void,
            &mut p_dist as *mut _ as *mut c_void,
            &mut p_dur as *mut _ as *mut c_void,
            &mut p_gap as *mut _ as *mut c_void,
            &mut p_inc as *mut _ as *mut c_void,
            &mut p_idx as *mut _ as *mut c_void,
            &mut p_off as *mut _ as *mut c_void,
            &mut p_x as *mut _ as *mut c_void,
            &mut p_y as *mut _ as *mut c_void,
            &mut p_t as *mut _ as *mut c_void,
            &mut p_tids as *mut _ as *mut c_void,
            &mut p_sp_off as *mut _ as *mut c_void,
            &mut p_out_tid as *mut _ as *mut c_void,
            &mut p_out_x as *mut _ as *mut c_void,
            &mut p_out_y as *mut _ as *mut c_void,
            &mut p_out_s_ns as *mut _ as *mut c_void,
            &mut p_out_f_ns as *mut _ as *mut c_void,
            &mut p_out_cnt as *mut _ as *mut c_void,
            &mut p_out_s_off as *mut _ as *mut c_void,
            &mut p_out_e_off as *mut _ as *mut c_void,
        ];
        check_cu(
            (driver.cu_launch_kernel)(
                func,
                grid,
                1,
                1,
                block,
                1,
                1,
                0,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            label,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn detect_staypoints_device_ptrs(
        &self,
        driver: &CudaDriverFns,
        multiprocessor_count: i32,
        host_offsets: &[i64],
        coord_mode: CoordMode,
        d_offsets: CuDevicePtr,
        d_x: CuDevicePtr,
        d_y: CuDevicePtr,
        d_t_ns: CuDevicePtr,
        d_traj_ids: CuDevicePtr,
        dist_threshold_m: f64,
        min_duration_ns: i64,
        gap_ns: i64,
        include_last: bool,
    ) -> Result<Vec<StayPoint>> {
        let m = host_offsets.len().saturating_sub(1);
        let n = host_offsets.last().copied().unwrap_or(0);
        if m == 0 || n < 2 {
            return Ok(Vec::new());
        }
        let _ = c_int::try_from(m).map_err(|_| {
            MobilityError::new(
                ErrorCode::InvalidParameter,
                format!("trajectory count {m} exceeds i32 kernel launch bound"),
            )
        })?;

        let buckets = classify_trajectory_buckets(host_offsets);
        let mode = coord_mode_code(coord_mode);
        let inc_flag: c_int = i32::from(include_last);
        let mixed_buckets = !buckets.short.is_empty() && !buckets.long.is_empty();

        let d_counts = DeviceBuffer::<i64>::alloc_uninit_with_driver(driver, m)?;
        let d_short_idx = if mixed_buckets {
            Some(DeviceBuffer::upload_with_driver(driver, &buckets.short)?)
        } else {
            None
        };
        let d_long_idx = if mixed_buckets {
            Some(DeviceBuffer::upload_with_driver(driver, &buckets.long)?)
        } else {
            None
        };

        if !buckets.short.is_empty() {
            let (grid, block) = short_launch_dims(buckets.short.len(), multiprocessor_count);
            let idx_ptr = d_short_idx.as_ref().map_or(0, DeviceBuffer::as_device_ptr);
            self.launch_count_kernel(
                driver,
                self.fn_count_short,
                grid,
                block,
                buckets.short.len() as c_int,
                mode,
                dist_threshold_m,
                min_duration_ns,
                gap_ns,
                inc_flag,
                idx_ptr,
                d_offsets,
                d_x,
                d_y,
                d_t_ns,
                d_counts.as_device_ptr(),
                "cuLaunchKernel(staypoints_count_csr_f64)",
            )?;
        }

        if !buckets.long.is_empty() {
            let (grid, block) = long_warp_launch_dims(buckets.long.len(), multiprocessor_count);
            let idx_ptr = d_long_idx.as_ref().map_or(0, DeviceBuffer::as_device_ptr);
            self.launch_count_kernel(
                driver,
                self.fn_count_warp,
                grid,
                block,
                buckets.long.len() as c_int,
                mode,
                dist_threshold_m,
                min_duration_ns,
                gap_ns,
                inc_flag,
                idx_ptr,
                d_offsets,
                d_x,
                d_y,
                d_t_ns,
                d_counts.as_device_ptr(),
                "cuLaunchKernel(staypoints_warp_count_csr_f64)",
            )?;
        }

        check_cu((driver.cu_ctx_sync)(), "cuCtxSynchronize(staypoints_count)")?;

        let mut host_counts = vec![0_i64; m];
        d_counts.download_with_driver(driver, &mut host_counts)?;
        drop(d_counts);

        let sp_offsets = exclusive_prefix_sum(&host_counts);
        let total_sp_i64 = sp_offsets[m];
        if total_sp_i64 <= 0 {
            return Ok(Vec::new());
        }
        let total_sp = usize::try_from(total_sp_i64).map_err(|_| {
            MobilityError::new(
                ErrorCode::DeviceMemoryExhausted,
                "stay-point count overflows usize",
            )
        })?;

        let d_sp_offsets = DeviceBuffer::upload_with_driver(driver, &sp_offsets)?;
        let d_out_traj_id = DeviceBuffer::<i64>::alloc_uninit_with_driver(driver, total_sp)?;
        let d_out_x = DeviceBuffer::<f64>::alloc_uninit_with_driver(driver, total_sp)?;
        let d_out_y = DeviceBuffer::<f64>::alloc_uninit_with_driver(driver, total_sp)?;
        let d_out_started_ns = DeviceBuffer::<i64>::alloc_uninit_with_driver(driver, total_sp)?;
        let d_out_finished_ns = DeviceBuffer::<i64>::alloc_uninit_with_driver(driver, total_sp)?;
        let d_out_point_count = DeviceBuffer::<i64>::alloc_uninit_with_driver(driver, total_sp)?;
        let d_out_start_offset = DeviceBuffer::<i64>::alloc_uninit_with_driver(driver, total_sp)?;
        let d_out_end_offset = DeviceBuffer::<i64>::alloc_uninit_with_driver(driver, total_sp)?;

        let short_has_emits = buckets
            .short
            .iter()
            .any(|&ti| host_counts[ti as usize] > 0);
        if short_has_emits {
            let (grid, block) = short_launch_dims(buckets.short.len(), multiprocessor_count);
            let idx_ptr = d_short_idx.as_ref().map_or(0, DeviceBuffer::as_device_ptr);
            self.launch_emit_kernel(
                driver,
                self.fn_emit_short,
                grid,
                block,
                buckets.short.len() as c_int,
                mode,
                dist_threshold_m,
                min_duration_ns,
                gap_ns,
                inc_flag,
                idx_ptr,
                d_offsets,
                d_x,
                d_y,
                d_t_ns,
                d_traj_ids,
                d_sp_offsets.as_device_ptr(),
                d_out_traj_id.as_device_ptr(),
                d_out_x.as_device_ptr(),
                d_out_y.as_device_ptr(),
                d_out_started_ns.as_device_ptr(),
                d_out_finished_ns.as_device_ptr(),
                d_out_point_count.as_device_ptr(),
                d_out_start_offset.as_device_ptr(),
                d_out_end_offset.as_device_ptr(),
                "cuLaunchKernel(staypoints_emit_csr_f64)",
            )?;
        }

        let long_has_emits = buckets
            .long
            .iter()
            .any(|&ti| host_counts[ti as usize] > 0);
        if long_has_emits {
            let (grid, block) = long_warp_launch_dims(buckets.long.len(), multiprocessor_count);
            let idx_ptr = d_long_idx.as_ref().map_or(0, DeviceBuffer::as_device_ptr);
            self.launch_emit_kernel(
                driver,
                self.fn_emit_warp,
                grid,
                block,
                buckets.long.len() as c_int,
                mode,
                dist_threshold_m,
                min_duration_ns,
                gap_ns,
                inc_flag,
                idx_ptr,
                d_offsets,
                d_x,
                d_y,
                d_t_ns,
                d_traj_ids,
                d_sp_offsets.as_device_ptr(),
                d_out_traj_id.as_device_ptr(),
                d_out_x.as_device_ptr(),
                d_out_y.as_device_ptr(),
                d_out_started_ns.as_device_ptr(),
                d_out_finished_ns.as_device_ptr(),
                d_out_point_count.as_device_ptr(),
                d_out_start_offset.as_device_ptr(),
                d_out_end_offset.as_device_ptr(),
                "cuLaunchKernel(staypoints_warp_csr_f64)",
            )?;
        }

        check_cu((driver.cu_ctx_sync)(), "cuCtxSynchronize(staypoints_emit)")?;

        let mut out_traj_id = vec![0_i64; total_sp];
        let mut out_x = vec![0.0_f64; total_sp];
        let mut out_y = vec![0.0_f64; total_sp];
        let mut out_started_ns = vec![0_i64; total_sp];
        let mut out_finished_ns = vec![0_i64; total_sp];
        let mut out_point_count = vec![0_i64; total_sp];
        let mut out_start_offset = vec![0_i64; total_sp];
        let mut out_end_offset = vec![0_i64; total_sp];

        d_out_traj_id.download_with_driver(driver, &mut out_traj_id)?;
        d_out_x.download_with_driver(driver, &mut out_x)?;
        d_out_y.download_with_driver(driver, &mut out_y)?;
        d_out_started_ns.download_with_driver(driver, &mut out_started_ns)?;
        d_out_finished_ns.download_with_driver(driver, &mut out_finished_ns)?;
        d_out_point_count.download_with_driver(driver, &mut out_point_count)?;
        d_out_start_offset.download_with_driver(driver, &mut out_start_offset)?;
        d_out_end_offset.download_with_driver(driver, &mut out_end_offset)?;

        let mut staypoints = Vec::with_capacity(total_sp);
        for k in 0..total_sp {
            staypoints.push(StayPoint {
                traj_id: out_traj_id[k],
                x: out_x[k],
                y: out_y[k],
                started_at_ns: out_started_ns[k],
                finished_at_ns: out_finished_ns[k],
                point_count: out_point_count[k] as usize,
                start_offset: out_start_offset[k] as usize,
                end_offset: out_end_offset[k] as usize,
            });
        }
        Ok(staypoints)
    }

    /// Execute two-pass length-bucketed stay-point extraction without observation-gap splitting.
    pub fn detect_staypoints(
        &self,
        driver: &CudaDriverFns,
        multiprocessor_count: i32,
        buf: &TrajectoryBuffer,
        dist_threshold_m: f64,
        min_duration_ns: i64,
        include_last: bool,
    ) -> Result<Vec<StayPoint>> {
        self.detect_staypoints_with_gap(
            driver,
            multiprocessor_count,
            buf,
            dist_threshold_m,
            min_duration_ns,
            None,
            include_last,
        )
    }

    /// Execute two-pass length-bucketed stay-point extraction with optional `max_gap_ns` reset.
    ///
    /// Dispatches `short` (`<= 256` points) trajectories to scalar 1-thread-per-trajectory kernels and
    /// `long` (`> 256` points) trajectories to 32-lane warp-cooperative ballot kernels sized from
    /// `multiprocessor_count`. Returns deterministic trajectory-ordered `StayPoint` records.
    #[allow(clippy::too_many_arguments)]
    pub fn detect_staypoints_with_gap(
        &self,
        driver: &CudaDriverFns,
        multiprocessor_count: i32,
        buf: &TrajectoryBuffer,
        dist_threshold_m: f64,
        min_duration_ns: i64,
        max_gap_ns: Option<i64>,
        include_last: bool,
    ) -> Result<Vec<StayPoint>> {
        let gap_ns = validate_staypoint_params_with_gap(dist_threshold_m, min_duration_ns, max_gap_ns)?;

        let m = buf.num_trajectories();
        let n = buf.num_points();
        if m == 0 || n < 2 {
            return Ok(Vec::new());
        }
        let _ = c_int::try_from(m).map_err(|_| {
            MobilityError::new(
                ErrorCode::InvalidParameter,
                format!("trajectory count {m} exceeds i32 kernel launch bound"),
            )
        })?;

        unsafe {
            let d_offsets = DeviceBuffer::upload_with_driver(driver, buf.traj_offsets())?;
            let d_x = DeviceBuffer::upload_with_driver(driver, buf.x())?;
            let d_y = DeviceBuffer::upload_with_driver(driver, buf.y())?;
            let d_t_ns = DeviceBuffer::upload_with_driver(driver, buf.t_ns())?;
            let d_traj_ids = DeviceBuffer::upload_with_driver(driver, buf.traj_ids())?;

            self.detect_staypoints_device_ptrs(
                driver,
                multiprocessor_count,
                buf.traj_offsets(),
                buf.coord_mode(),
                d_offsets.as_device_ptr(),
                d_x.as_device_ptr(),
                d_y.as_device_ptr(),
                d_t_ns.as_device_ptr(),
                d_traj_ids.as_device_ptr(),
                dist_threshold_m,
                min_duration_ns,
                gap_ns,
                include_last,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cugeo_mobility_core::{geodesy::distance_m, RefusalClass};

    #[test]
    fn bucket_classifier_partitions_empty_boundary_and_heavy_tail_shapes() {
        assert_eq!(classify_trajectory_buckets(&[]), LengthBuckets::default());
        assert_eq!(classify_trajectory_buckets(&[0]), LengthBuckets::default());

        let offsets = vec![0_i64, 0, 1, 257, 514, 770, 1794];
        let buckets = classify_trajectory_buckets(&offsets);
        assert_eq!(buckets.short, vec![0, 1, 2, 4]);
        assert_eq!(buckets.long, vec![3, 5]);
        assert_eq!(buckets.total_trajectories(), 6);
        assert!(!buckets.is_empty());
    }

    #[test]
    fn exclusive_prefix_sum_builds_exact_csr_offsets() {
        assert_eq!(exclusive_prefix_sum(&[]), vec![0]);
        assert_eq!(exclusive_prefix_sum(&[0, 3, 0, 1, 2]), vec![0, 0, 3, 3, 4, 6]);
    }

    #[test]
    fn hardware_launch_sizing_scales_with_sm_count_and_preserves_warp_multiples() {
        for sms in [1, 16, 68, 108, 132] {
            for num_short in [1, 7, 64, 500, 50_000] {
                let (grid, block) = short_launch_dims(num_short, sms);
                assert!(grid >= 1);
                assert!(matches!(block, 64 | 128 | 256));
                assert!((grid as usize) * (block as usize) >= num_short);
            }
            for num_long in [1, 2, 31, 32, 64, 512, 10_000] {
                let (grid, block) = long_warp_launch_dims(num_long, sms);
                assert!(grid >= 1);
                assert_eq!(block % WARP_SIZE, 0);
                assert!(block >= WARP_SIZE);
                let warps_per_block = (block / WARP_SIZE) as usize;
                assert!((grid as usize) * warps_per_block >= num_long);
            }
            let (grid_small, block_small) = long_warp_launch_dims(sms as usize, sms);
            assert_eq!(block_small, WARP_SIZE);
            assert_eq!(grid_small, sms as u32);
        }
    }

    #[test]
    fn nvrtc_source_structural_contract_is_self_contained_and_atomic_free() {
        let src = STAYPOINTS_KERNEL_SRC;
        assert!(!src.is_empty());

        for (line_no, line) in src.lines().enumerate() {
            let trimmed = line.trim_start();
            assert!(
                !trimmed.starts_with("#include"),
                "NVRTC source must not contain #include directives (line {})",
                line_no + 1
            );
        }

        assert!(
            !src.contains("atomicAdd") && !src.contains("atomicCAS") && !src.contains("atomicExch"),
            "two-pass stay-point kernels must be atomic-free"
        );
        assert!(
            !src.contains("sp_vincenty_wgs84_m"),
            "staypoints_kernel.cu must delegate distance evaluation to cugeo_mob_dist_m"
        );
        assert!(src.contains("cugeo_mob_dist_m("));
        assert!(src.contains("max_gap_ns"));

        for sym in [
            "extern \"C\" __global__ void staypoints_count_csr_f64(",
            "extern \"C\" __global__ void staypoints_warp_count_csr_f64(",
            "extern \"C\" __global__ void staypoints_emit_csr_f64(",
            "extern \"C\" __global__ void staypoints_warp_csr_f64(",
        ] {
            assert!(src.contains(sym), "missing expected NVRTC kernel signature: {sym}");
        }

        for intrinsic in ["__ballot_sync(", "__shfl_down_sync(", "__ffs("] {
            assert!(src.contains(intrinsic), "missing warp primitive: {intrinsic}");
        }

        for col in [
            "out_traj_id",
            "out_x",
            "out_y",
            "out_started_ns",
            "out_finished_ns",
            "out_point_count",
            "out_start_offset",
            "out_end_offset",
        ] {
            assert!(src.contains(col), "missing StayPoint output column parameter: {col}");
        }

        let mut brace_depth = 0_i32;
        let mut paren_depth = 0_i32;
        for line in src.lines() {
            let code = line.split("//").next().unwrap_or("");
            for ch in code.chars() {
                match ch {
                    '{' => brace_depth += 1,
                    '}' => {
                        brace_depth -= 1;
                        assert!(brace_depth >= 0, "unmatched closing brace in staypoints_kernel.cu");
                    }
                    '(' => paren_depth += 1,
                    ')' => {
                        paren_depth -= 1;
                        assert!(paren_depth >= 0, "unmatched closing paren in staypoints_kernel.cu");
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(brace_depth, 0, "unbalanced braces in staypoints_kernel.cu");
        assert_eq!(paren_depth, 0, "unbalanced parentheses in staypoints_kernel.cu");
    }

    #[test]
    fn validation_rejects_invalid_thresholds_and_handles_trivial_buffers_without_driver_calls() {
        unsafe extern "C" fn unreachable_alloc(_: *mut CuDevicePtr, _: usize) -> CuResult {
            panic!("driver alloc must not be invoked on invalid thresholds or <2-point buffers");
        }
        unsafe extern "C" fn unreachable_free(_: CuDevicePtr) -> CuResult {
            panic!("driver free must not be invoked");
        }
        unsafe extern "C" fn unreachable_htod(_: CuDevicePtr, _: *const c_void, _: usize) -> CuResult {
            panic!("driver htod must not be invoked");
        }
        unsafe extern "C" fn unreachable_dtoh(_: *mut c_void, _: CuDevicePtr, _: usize) -> CuResult {
            panic!("driver dtoh must not be invoked");
        }
        unsafe extern "C" fn unreachable_launch(
            _: CuFunction,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: CuStream,
            _: *mut *mut c_void,
            _: *mut *mut c_void,
        ) -> CuResult {
            panic!("driver launch must not be invoked");
        }
        unsafe extern "C" fn unreachable_sync() -> CuResult {
            panic!("driver sync must not be invoked");
        }

        let dummy_driver = CudaDriverFns {
            cu_mem_alloc: unreachable_alloc,
            cu_mem_free: unreachable_free,
            cu_memcpy_htod: unreachable_htod,
            cu_memcpy_dtoh: unreachable_dtoh,
            cu_launch_kernel: unreachable_launch,
            cu_ctx_sync: unreachable_sync,
        };
        let launcher = StaypointsKernelLauncher {
            fn_count_short: ptr::null_mut(),
            fn_count_warp: ptr::null_mut(),
            fn_emit_short: ptr::null_mut(),
            fn_emit_warp: ptr::null_mut(),
        };

        let empty_buf =
            TrajectoryBuffer::new(vec![0], vec![], vec![], vec![], None, CoordMode::PlanarMetres).unwrap();

        for bad_dist in [0.0, -10.0, f64::NAN, f64::INFINITY] {
            let err = launcher
                .detect_staypoints(&dummy_driver, 80, &empty_buf, bad_dist, 1_000, false)
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::NonPositiveThreshold);
            assert_eq!(err.refusal_class, RefusalClass::InvalidInput);
        }

        for bad_dur in [0_i64, -500_i64] {
            let err = launcher
                .detect_staypoints(&dummy_driver, 80, &empty_buf, 25.0, bad_dur, true)
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::NonPositiveThreshold);
            assert_eq!(err.refusal_class, RefusalClass::InvalidInput);
        }

        for bad_gap in [0_i64, -1_i64] {
            let err = launcher
                .detect_staypoints_with_gap(
                    &dummy_driver,
                    80,
                    &empty_buf,
                    25.0,
                    1_000,
                    Some(bad_gap),
                    true,
                )
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::NonPositiveThreshold);
            assert_eq!(err.refusal_class, RefusalClass::InvalidInput);
        }

        assert!(launcher
            .detect_staypoints(&dummy_driver, 80, &empty_buf, 25.0, 1_000, true)
            .unwrap()
            .is_empty());

        let singleton_buf = TrajectoryBuffer::new(
            vec![0, 0, 1, 1],
            vec![12.0],
            vec![34.0],
            vec![100_000],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap();
        assert!(launcher
            .detect_staypoints_with_gap(&dummy_driver, 80, &singleton_buf, 25.0, 1_000, Some(60_000), true)
            .unwrap()
            .is_empty());
    }

    // Exact Trackintel O(N) sliding-window CPU reference matching the contract specification.
    fn trackintel_staypoints_reference(
        buf: &TrajectoryBuffer,
        dist_threshold_m: f64,
        min_duration_ns: i64,
        max_gap_ns: Option<i64>,
        include_last: bool,
    ) -> Vec<StayPoint> {
        let mode = buf.coord_mode();
        let gap_limit = max_gap_ns.unwrap_or(-1);
        let mut out = Vec::new();

        for ti in 0..buf.num_trajectories() {
            let slice = buf.trajectory(ti);
            let base = buf.traj_offsets()[ti] as usize;
            let n = slice.len();
            let mut start = 0usize;
            let mut curr = 1usize;
            while curr < n {
                if gap_limit > 0 && (slice.t_ns[curr] - slice.t_ns[curr - 1]) > gap_limit {
                    start = curr;
                    curr += 1;
                    continue;
                }
                if distance_m(mode, slice.x[start], slice.y[start], slice.x[curr], slice.y[curr])
                    >= dist_threshold_m
                {
                    if (slice.t_ns[curr] - slice.t_ns[start]) >= min_duration_ns {
                        let count = curr - start;
                        let sx: f64 = slice.x[start..curr].iter().sum();
                        let sy: f64 = slice.y[start..curr].iter().sum();
                        out.push(StayPoint {
                            traj_id: slice.traj_id,
                            x: sx / count as f64,
                            y: sy / count as f64,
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
            if include_last && start < n && (slice.t_ns[n - 1] - slice.t_ns[start]) >= min_duration_ns {
                let count = n - start;
                let sx: f64 = slice.x[start..n].iter().sum();
                let sy: f64 = slice.y[start..n].iter().sum();
                out.push(StayPoint {
                    traj_id: slice.traj_id,
                    x: sx / count as f64,
                    y: sy / count as f64,
                    started_at_ns: slice.t_ns[start],
                    finished_at_ns: slice.t_ns[n - 1],
                    point_count: count,
                    start_offset: base + start,
                    end_offset: base + n,
                });
            }
        }
        out
    }

    // Host mirror of the 32-lane `__ballot_sync` + `__shfl_down_sync` two-pass kernel algorithm.
    fn simulate_warp_ballot_two_pass(
        buf: &TrajectoryBuffer,
        dist_threshold_m: f64,
        min_duration_ns: i64,
        max_gap_ns: Option<i64>,
        include_last: bool,
    ) -> Vec<StayPoint> {
        let mode = buf.coord_mode();
        let gap_limit = max_gap_ns.unwrap_or(-1);
        let m = buf.num_trajectories();
        let offsets = buf.traj_offsets();
        let x = buf.x();
        let y = buf.y();
        let t_ns = buf.t_ns();
        let traj_ids = buf.traj_ids();

        let warp_find_event = |base: usize, n: usize, anchor: usize| -> (usize, bool) {
            let xa = x[base + anchor];
            let ya = y[base + anchor];
            let mut base_j = anchor + 1;
            while base_j < n {
                let mut event_mask: u32 = 0;
                let mut gap_mask: u32 = 0;
                for lane in 0..32usize {
                    let cand = base_j + lane;
                    if cand < n {
                        let is_gap =
                            gap_limit > 0 && (t_ns[base + cand] - t_ns[base + cand - 1]) > gap_limit;
                        let is_exit = !is_gap
                            && distance_m(mode, xa, ya, x[base + cand], y[base + cand]) >= dist_threshold_m;
                        if is_gap {
                            gap_mask |= 1u32 << lane;
                        }
                        if is_gap || is_exit {
                            event_mask |= 1u32 << lane;
                        }
                    }
                }
                if event_mask != 0 {
                    let first_lane = event_mask.trailing_zeros() as usize;
                    let was_gap = ((gap_mask >> first_lane) & 1) != 0;
                    return (base_j + first_lane, was_gap);
                }
                base_j += 32;
            }
            (n, false)
        };

        let mut counts = vec![0_i64; m];
        for ti in 0..m {
            let base = offsets[ti] as usize;
            let n = (offsets[ti + 1] - offsets[ti]) as usize;
            let mut start = 0usize;
            while start + 1 < n {
                let (curr, is_gap) = warp_find_event(base, n, start);
                if curr < n {
                    if !is_gap && (t_ns[base + curr] - t_ns[base + start]) >= min_duration_ns {
                        counts[ti] += 1;
                    }
                    start = curr;
                } else {
                    break;
                }
            }
            if include_last && start < n && (t_ns[base + n - 1] - t_ns[base + start]) >= min_duration_ns {
                counts[ti] += 1;
            }
        }

        let sp_offsets = exclusive_prefix_sum(&counts);
        let total = sp_offsets[m] as usize;
        let mut out: Vec<Option<StayPoint>> = vec![None; total];

        let emit_warp = |base: usize, lo: usize, hi: usize, finished_ns: i64, tid: i64| -> StayPoint {
            let mut lane_sx = [0.0_f64; 32];
            let mut lane_sy = [0.0_f64; 32];
            for lane in 0..32usize {
                let mut k = lo + lane;
                while k < hi {
                    lane_sx[lane] += x[base + k];
                    lane_sy[lane] += y[base + k];
                    k += 32;
                }
            }
            let mut delta = 16usize;
            while delta > 0 {
                for lane in 0..(32 - delta) {
                    lane_sx[lane] += lane_sx[lane + delta];
                    lane_sy[lane] += lane_sy[lane + delta];
                }
                delta >>= 1;
            }
            let count = hi - lo;
            StayPoint {
                traj_id: tid,
                x: lane_sx[0] / count as f64,
                y: lane_sy[0] / count as f64,
                started_at_ns: t_ns[base + lo],
                finished_at_ns: finished_ns,
                point_count: count,
                start_offset: base + lo,
                end_offset: base + hi,
            }
        };

        for ti in 0..m {
            let mut write_pos = sp_offsets[ti] as usize;
            let sp_end = sp_offsets[ti + 1] as usize;
            if write_pos >= sp_end {
                continue;
            }
            let base = offsets[ti] as usize;
            let n = (offsets[ti + 1] - offsets[ti]) as usize;
            let mut start = 0usize;
            while start + 1 < n && write_pos < sp_end {
                let (curr, is_gap) = warp_find_event(base, n, start);
                if curr < n {
                    if !is_gap && (t_ns[base + curr] - t_ns[base + start]) >= min_duration_ns {
                        out[write_pos] = Some(emit_warp(base, start, curr, t_ns[base + curr], traj_ids[ti]));
                        write_pos += 1;
                    }
                    start = curr;
                } else {
                    break;
                }
            }
            if include_last
                && start < n
                && write_pos < sp_end
                && (t_ns[base + n - 1] - t_ns[base + start]) >= min_duration_ns
            {
                out[write_pos] = Some(emit_warp(base, start, n, t_ns[base + n - 1], traj_ids[ti]));
            }
        }

        out.into_iter()
            .map(|sp| sp.expect("every reserved slot must be written"))
            .collect()
    }

    #[test]
    fn warp_ballot_two_pass_algorithm_matches_trackintel_contract_across_modes_gaps_and_boundaries() {
        let sec = 1_000_000_000_i64;

        // Trajectory 0: exact `dist == dist_threshold_m` (`10.0 >= 10.0`) + brief non-qualifying exit + gap break.
        let mut x = vec![0.0, 5.0, 10.0, 12.0, 30.0, 31.0, 32.0];
        let mut y = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut t = vec![0, 150 * sec, 350 * sec, 400 * sec, 420 * sec, 2000 * sec, 2500 * sec];

        // Trajectory 1: heavy >256-point track (320 points) crossing 32-lane warp tile boundaries
        // with an embedded observation gap at index 150.
        let mut cur_t = 0_i64;
        for k in 0..320usize {
            let (px, py) = if k < 65 {
                (100.0 + (k % 3) as f64 * 0.5, 200.0 - (k % 2) as f64 * 0.5)
            } else if k < 100 {
                (100.0 + ((k - 64) as f64) * 30.0, 200.0)
            } else if k < 196 {
                (2000.0 + (k % 4) as f64 * 0.25, -50.0 + (k % 3) as f64 * 0.25)
            } else {
                (5000.0 + (k % 2) as f64 * 0.1, 300.0)
            };
            x.push(px);
            y.push(py);
            if k == 150 {
                cur_t += 900 * sec;
            } else if k > 0 {
                cur_t += 10 * sec;
            }
            t.push(cur_t);
        }

        let planar_buf = TrajectoryBuffer::new(
            vec![0, 7, 327],
            x,
            y,
            t,
            Some(vec![101, 202]),
            CoordMode::PlanarMetres,
        )
        .unwrap();

        for max_gap in [None, Some(500 * sec)] {
            for inc_last in [false, true] {
                let expected =
                    trackintel_staypoints_reference(&planar_buf, 10.0, 300 * sec, max_gap, inc_last);
                let core_expected = cugeo_mobility_core::detect_staypoints_with_gap(
                    &planar_buf,
                    10.0,
                    300 * sec,
                    max_gap,
                    inc_last,
                )
                .unwrap();
                assert_eq!(expected, core_expected);
                let actual =
                    simulate_warp_ballot_two_pass(&planar_buf, 10.0, 300 * sec, max_gap, inc_last);
                assert_eq!(actual.len(), expected.len());
                for (a, e) in actual.iter().zip(&expected) {
                    assert_eq!(a.traj_id, e.traj_id);
                    assert_eq!(a.started_at_ns, e.started_at_ns);
                    assert_eq!(a.finished_at_ns, e.finished_at_ns);
                    assert_eq!(a.point_count, e.point_count);
                    assert_eq!(a.start_offset, e.start_offset);
                    assert_eq!(a.end_offset, e.end_offset);
                    assert!((a.x - e.x).abs() < 1e-10, "x mismatch: {} vs {}", a.x, e.x);
                    assert!((a.y - e.y).abs() < 1e-10, "y mismatch: {} vs {}", a.y, e.y);
                }
            }
        }

        let mut gx = Vec::with_capacity(300);
        let mut gy = Vec::with_capacity(300);
        let mut gt = Vec::with_capacity(300);
        for k in 0..300usize {
            if k < 130 {
                gx.push(-73.985_000 + (k % 5) as f64 * 1e-5);
                gy.push(40.748_000 + (k % 3) as f64 * 1e-5);
            } else {
                gx.push(-73.985_000 + (k - 129) as f64 * 1e-3);
                gy.push(40.748_000 + (k - 129) as f64 * 1e-3);
            }
            gt.push((k as i64) * 5 * sec);
        }
        for geo_mode in [CoordMode::Wgs84Sphere, CoordMode::Wgs84Ellipsoid] {
            let geo_buf = TrajectoryBuffer::new(
                vec![0, 300],
                gx.clone(),
                gy.clone(),
                gt.clone(),
                Some(vec![777]),
                geo_mode,
            )
            .unwrap();
            for inc_last in [false, true] {
                let expected =
                    trackintel_staypoints_reference(&geo_buf, 25.0, 300 * sec, None, inc_last);
                let actual = simulate_warp_ballot_two_pass(&geo_buf, 25.0, 300 * sec, None, inc_last);
                assert_eq!(actual.len(), expected.len());
                for (a, e) in actual.iter().zip(&expected) {
                    assert_eq!(a.traj_id, e.traj_id);
                    assert_eq!(a.started_at_ns, e.started_at_ns);
                    assert_eq!(a.finished_at_ns, e.finished_at_ns);
                    assert_eq!(a.point_count, e.point_count);
                    assert_eq!(a.start_offset, e.start_offset);
                    assert_eq!(a.end_offset, e.end_offset);
                    assert!((a.x - e.x).abs() < 1e-12);
                    assert!((a.y - e.y).abs() < 1e-12);
                }
            }
        }
    }
}
