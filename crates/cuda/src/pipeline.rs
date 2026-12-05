// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! VRAM-resident chained GPU pipelines and single-authority CPU/GPU trajectory execution.
//!
//! Contract:
//! - Chained transforms and analytics on [`DeviceTrajectoryBuffer`] (`clean_speed_outliers_*_device`,
//!   `smooth_kalman_rts_device`, `simplify_mask_device`, `simplify_device`, `compact_by_mask_device`,
//!   `compute_kinematics_device`, `ptrail_features_device`, `radius_of_gyration_device`) execute with
//!   **zero intermediate `cuMemcpyDtoH`** host round-trips.
//! - Coordinate-only transforms (`smooth_kalman_rts_device`) share immutable CSR metadata
//!   (`traj_offsets`, `t_ns`, `traj_ids`) via `Arc<DeviceBuffer<i64>>` in `O(1)` with zero host copies
//!   and zero device-to-device (`cuMemcpyDtoD`) copies.
//! - [`TrajectoryPipeline`] and [`GpuExecutionPlan`] provide one single-authority runner across both
//!   CUDA VRAM (`Some(&CudaMobilityContext)`) and Rayon CPU (`None`) backends so `crates/cli` and
//!   `crates/python` stay numerically and behaviorally identical.

use crate::{
    check_cu, check_i32_len, kalman_ptrail_gpu, skmob_gpu, staypoints_gpu,
    validate_simplify_tolerance, CuDevicePtr, CudaMobilityContext, DeviceBuffer,
    DeviceKinematicsResult, DevicePointCount, DeviceTrajectoryBuffer,
};
use cugeo_mobility_core::{
    clean_speed_outliers, compute_kinematics, compute_ptrail_features, detect_staypoints_with_gap,
    radius_of_gyration_m, simplify_trajectories, smooth_kalman_rts, ErrorCode, KinematicsResult,
    MobilityError, PtrailFeatures, Result, SimplifyMethod, StayPoint, TrajectoryBuffer,
};
use kalman_ptrail_gpu::{
    CleanSpeedOutliersKernelArgs, KalmanRtsKernelArgs, PtrailFeaturesKernelArgs,
    KALMAN_WORKSPACE_BUFFERS,
};
use serde::{Deserialize, Serialize};
use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::{Arc, OnceLock};

/// Compute the 7 disjoint, 8-byte-aligned device pointers for the Kalman-RTS workspace inside a
/// single contiguous `7 * cap` `f64` allocation.
fn kalman_workspace_ptrs(base: CuDevicePtr, cap: usize) -> Result<[CuDevicePtr; KALMAN_WORKSPACE_BUFFERS]> {
    let stride_bytes = (cap as u64)
        .checked_mul(std::mem::size_of::<f64>() as u64)
        .ok_or_else(|| {
            MobilityError::new(
                ErrorCode::DeviceMemoryExhausted,
                "Kalman-RTS workspace byte stride overflow",
            )
        })?;
    let mut ptrs = [0_u64; KALMAN_WORKSPACE_BUFFERS];
    for (slot, dst) in ptrs.iter_mut().enumerate() {
        let off = (slot as u64).checked_mul(stride_bytes).ok_or_else(|| {
            MobilityError::new(
                ErrorCode::DeviceMemoryExhausted,
                "Kalman-RTS workspace offset overflow",
            )
        })?;
        *dst = base.checked_add(off).ok_or_else(|| {
            MobilityError::new(
                ErrorCode::DeviceMemoryExhausted,
                "Kalman-RTS workspace device pointer overflow",
            )
        })?;
    }
    Ok(ptrs)
}

/// Device-resident higher-order PTRAIL features produced by [`DeviceTrajectoryBuffer::ptrail_features_device`]
/// without host round-trips.
#[derive(Debug)]
pub struct DevicePtrailResult {
    num_trajectories: usize,
    point_count: DevicePointCount,
    pub jerk_mps3: DeviceBuffer<f64>,
    pub turn_angle_deg: DeviceBuffer<f64>,
    pub bearing_rate_dps: DeviceBuffer<f64>,
    pub straightness_index: DeviceBuffer<f64>,
}

impl DevicePtrailResult {
    /// Number of trajectories represented in [`Self::straightness_index`].
    #[inline]
    pub fn num_trajectories(&self) -> usize {
        self.num_trajectories
    }

    /// Materialize device PTRAIL feature columns onto host memory.
    pub fn download(&self, ctx: &CudaMobilityContext) -> Result<PtrailFeatures> {
        if self.num_trajectories == 0 {
            return Ok(PtrailFeatures {
                jerk_mps3: Vec::new(),
                turn_angle_deg: Vec::new(),
                bearing_rate_dps: Vec::new(),
                straightness_index: Vec::new(),
            });
        }
        let n = self.point_count.resolve(ctx)?;
        Ok(PtrailFeatures {
            jerk_mps3: self.jerk_mps3.download_prefix(ctx, n)?,
            turn_angle_deg: self.turn_angle_deg.download_prefix(ctx, n)?,
            bearing_rate_dps: self.bearing_rate_dps.download_prefix(ctx, n)?,
            straightness_index: self
                .straightness_index
                .download_prefix(ctx, self.num_trajectories)?,
        })
    }
}

impl DeviceTrajectoryBuffer {
    /// Smooth trajectories on GPU via constant-velocity Kalman Filter + Rauch-Tung-Striebel
    /// backward pass (`kalman_rts_cv_csr_f64`) with **zero `cuMemcpyDtoH`** and **zero `cuMemcpyDtoD`**.
    ///
    /// Immutable CSR metadata (`traj_offsets`, `t_ns`, `traj_ids`) is shared in `O(1)` via `Arc`.
    /// If `self` was borrowed via [`Self::borrow_from_descriptor`], the caller must keep the
    /// external metadata buffers valid for the lifetime of the returned smoothed buffer.
    pub fn smooth_kalman_rts_device(
        &self,
        ctx: &CudaMobilityContext,
        measurement_sigma_m: f64,
        process_accel_sigma_mps2: f64,
    ) -> Result<DeviceTrajectoryBuffer> {
        kalman_ptrail_gpu::validate_kalman_rts_sigmas(
            measurement_sigma_m,
            process_accel_sigma_mps2,
        )?;
        self.check_device(ctx)?;

        let m = self.num_trajectories;
        let cap = self.point_capacity;
        let launch = kalman_ptrail_gpu::kalman_rts_launch_config(&ctx.props, m)?;

        let ws_elems = cap
            .checked_mul(KALMAN_WORKSPACE_BUFFERS)
            .ok_or_else(|| {
                MobilityError::new(
                    ErrorCode::DeviceMemoryExhausted,
                    "Kalman-RTS workspace byte extent overflow",
                )
            })?;
        let _ = ws_elems
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| {
                MobilityError::new(
                    ErrorCode::DeviceMemoryExhausted,
                    "Kalman-RTS workspace byte extent overflow",
                )
            })?;

        ctx.bind_current()?;

        if m == 0 || cap == 0 {
            let d_out_x = DeviceBuffer::<f64>::alloc_uninit(ctx, 0)?;
            let d_out_y = DeviceBuffer::<f64>::alloc_uninit(ctx, 0)?;
            let exact_num_points = Arc::new(OnceLock::new());
            let _ = exact_num_points.set(0);
            return Ok(DeviceTrajectoryBuffer {
                device_id: self.device_id,
                num_trajectories: m,
                point_capacity: 0,
                exact_num_points,
                sync_event_addr: 0,
                coord_mode: self.coord_mode,
                traj_offsets: Arc::clone(&self.traj_offsets),
                x: Arc::new(d_out_x),
                y: Arc::new(d_out_y),
                t_ns: Arc::clone(&self.t_ns),
                traj_ids: self.traj_ids.clone(),
            });
        }

        let d_ws = DeviceBuffer::<f64>::alloc_uninit(ctx, ws_elems)?;
        let ws = kalman_workspace_ptrs(d_ws.as_device_ptr(), cap)?;
        let d_out_x = DeviceBuffer::<f64>::alloc_uninit(ctx, cap)?;
        let d_out_y = DeviceBuffer::<f64>::alloc_uninit(ctx, cap)?;

        let mut args = KalmanRtsKernelArgs::from_buffers(
            m,
            self.coord_mode,
            measurement_sigma_m,
            process_accel_sigma_mps2,
            self.traj_offsets.as_device_ptr(),
            self.x.as_device_ptr(),
            self.y.as_device_ptr(),
            self.t_ns.as_device_ptr(),
            ws[0],
            ws[1],
            ws[2],
            ws[3],
            ws[4],
            ws[5],
            ws[6],
            d_out_x.as_device_ptr(),
            d_out_y.as_device_ptr(),
        );
        args.validate()?;
        let mut params = args.as_kernel_params();

        unsafe {
            check_cu(
                (ctx.inner.cu_launch_kernel)(
                    ctx.fn_kalman_rts,
                    launch.grid_dim_x,
                    1,
                    1,
                    launch.block_dim_x,
                    1,
                    1,
                    launch.shared_mem_bytes,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(kalman_rts_cv_csr_f64)",
            )?;
            check_cu(
                (ctx.inner.cu_ctx_sync)(),
                "cuCtxSynchronize(kalman_rts_cv_csr_f64)",
            )?;
        }

        Ok(DeviceTrajectoryBuffer {
            device_id: self.device_id,
            num_trajectories: m,
            point_capacity: cap,
            exact_num_points: Arc::clone(&self.exact_num_points),
            sync_event_addr: 0,
            coord_mode: self.coord_mode,
            traj_offsets: Arc::clone(&self.traj_offsets),
            x: Arc::new(d_out_x),
            y: Arc::new(d_out_y),
            t_ns: Arc::clone(&self.t_ns),
            traj_ids: self.traj_ids.clone(),
        })
    }

    /// Compute PTRAIL higher-order kinematic features (`ptrail_features_csr_f64`) directly into
    /// [`DevicePtrailResult`] with **zero `cuMemcpyDtoH`**.
    pub fn ptrail_features_device(&self, ctx: &CudaMobilityContext) -> Result<DevicePtrailResult> {
        self.check_device(ctx)?;
        let m = self.num_trajectories;
        let cap = self.point_capacity;
        let launch = kalman_ptrail_gpu::ptrail_features_launch_config(&ctx.props, m)?;
        ctx.bind_current()?;

        if m == 0 {
            return Ok(DevicePtrailResult {
                num_trajectories: 0,
                point_count: DevicePointCount::Known(0),
                jerk_mps3: DeviceBuffer::<f64>::alloc_uninit(ctx, 0)?,
                turn_angle_deg: DeviceBuffer::<f64>::alloc_uninit(ctx, 0)?,
                bearing_rate_dps: DeviceBuffer::<f64>::alloc_uninit(ctx, 0)?,
                straightness_index: DeviceBuffer::<f64>::alloc_uninit(ctx, 0)?,
            });
        }

        if cap == 0 {
            return Ok(DevicePtrailResult {
                num_trajectories: m,
                point_count: DevicePointCount::Known(0),
                jerk_mps3: DeviceBuffer::<f64>::alloc_uninit(ctx, 0)?,
                turn_angle_deg: DeviceBuffer::<f64>::alloc_uninit(ctx, 0)?,
                bearing_rate_dps: DeviceBuffer::<f64>::alloc_uninit(ctx, 0)?,
                straightness_index: DeviceBuffer::<f64>::alloc_zeroed(ctx, m)?,
            });
        }

        let d_jerk = DeviceBuffer::<f64>::alloc_uninit(ctx, cap)?;
        let d_turn = DeviceBuffer::<f64>::alloc_uninit(ctx, cap)?;
        let d_brate = DeviceBuffer::<f64>::alloc_uninit(ctx, cap)?;
        let d_straight = DeviceBuffer::<f64>::alloc_uninit(ctx, m)?;

        let mut args = PtrailFeaturesKernelArgs::from_buffers(
            m,
            self.coord_mode,
            self.traj_offsets.as_device_ptr(),
            self.x.as_device_ptr(),
            self.y.as_device_ptr(),
            self.t_ns.as_device_ptr(),
            d_jerk.as_device_ptr(),
            d_turn.as_device_ptr(),
            d_brate.as_device_ptr(),
            d_straight.as_device_ptr(),
        );
        args.validate()?;
        let mut params = args.as_kernel_params();

        unsafe {
            check_cu(
                (ctx.inner.cu_launch_kernel)(
                    ctx.fn_ptrail_features,
                    launch.grid_dim_x,
                    1,
                    1,
                    launch.block_dim_x,
                    1,
                    1,
                    launch.shared_mem_bytes,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(ptrail_features_csr_f64)",
            )?;
            check_cu(
                (ctx.inner.cu_ctx_sync)(),
                "cuCtxSynchronize(ptrail_features_csr_f64)",
            )?;
        }

        let point_count = self.capture_point_count(ctx)?;
        Ok(DevicePtrailResult {
            num_trajectories: m,
            point_count,
            jerk_mps3: d_jerk,
            turn_angle_deg: d_turn,
            bearing_rate_dps: d_brate,
            straightness_index: d_straight,
        })
    }

    /// Launch `clean_speed_outliers_csr_f64` directly on `self`, returning a device keep-mask
    /// (`1 = kept`, `0 = dropped`) with **zero `cuMemcpyDtoH`**.
    ///
    /// The returned mask is allocated to `self`'s device point capacity; any trailing slots beyond
    /// `self.num_points()` after a prior compaction remain zero-initialized.
    pub fn clean_speed_outliers_mask_device(
        &self,
        ctx: &CudaMobilityContext,
        max_speed_mps: f64,
    ) -> Result<DeviceBuffer<u8>> {
        kalman_ptrail_gpu::validate_max_speed_mps(max_speed_mps)?;
        self.check_device(ctx)?;
        let m = self.num_trajectories;
        let cap = self.point_capacity;
        let launch = kalman_ptrail_gpu::clean_speed_outliers_launch_config(&ctx.props, m)?;
        ctx.bind_current()?;

        if m == 0 || cap == 0 {
            return DeviceBuffer::<u8>::alloc_uninit(ctx, 0);
        }

        let d_mask = DeviceBuffer::<u8>::alloc_zeroed(ctx, cap)?;
        let mut args = CleanSpeedOutliersKernelArgs::from_buffers(
            m,
            self.coord_mode,
            max_speed_mps,
            self.traj_offsets.as_device_ptr(),
            self.x.as_device_ptr(),
            self.y.as_device_ptr(),
            self.t_ns.as_device_ptr(),
            d_mask.as_device_ptr(),
        );
        args.validate()?;
        let mut params = args.as_kernel_params();

        unsafe {
            check_cu(
                (ctx.inner.cu_launch_kernel)(
                    ctx.fn_clean_speed_outliers,
                    launch.grid_dim_x,
                    1,
                    1,
                    launch.block_dim_x,
                    1,
                    1,
                    launch.shared_mem_bytes,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(clean_speed_outliers_csr_f64)",
            )?;
            check_cu(
                (ctx.inner.cu_ctx_sync)(),
                "cuCtxSynchronize(clean_speed_outliers_csr_f64)",
            )?;
        }

        Ok(d_mask)
    }

    /// Launch `simplify_csr_f64` directly on `self`, returning a device keep-mask
    /// (`1 = kept`, `0 = dropped`) with **zero `cuMemcpyDtoH`**.
    ///
    /// The returned mask is allocated to `self`'s device point capacity; any trailing slots beyond
    /// `self.num_points()` after a prior compaction remain zero-initialized.
    pub fn simplify_mask_device(
        &self,
        ctx: &CudaMobilityContext,
        tolerance_m: f64,
        method: SimplifyMethod,
    ) -> Result<DeviceBuffer<u8>> {
        validate_simplify_tolerance(tolerance_m)?;
        self.check_device(ctx)?;
        let m = self.num_trajectories;
        let cap = self.point_capacity;
        let m_i32 = check_i32_len(m, "num_trajectories")?;
        ctx.bind_current()?;

        if m == 0 || cap == 0 {
            return DeviceBuffer::<u8>::alloc_uninit(ctx, 0);
        }

        let mode_i32 = skmob_gpu::coord_mode_code(self.coord_mode);
        let method_i32: c_int = match method {
            SimplifyMethod::DouglasPeucker => 0,
            SimplifyMethod::TopDownTimeRatio => 1,
        };
        let d_mask = DeviceBuffer::<u8>::alloc_zeroed(ctx, cap)?;
        let block = ctx.props.block_threads(m);
        let grid = (m as u32).div_ceil(block).max(1);

        let mut p_m = m_i32;
        let mut p_mode = mode_i32;
        let mut p_meth = method_i32;
        let mut p_tol = tolerance_m;
        let mut p_off = self.traj_offsets.as_device_ptr();
        let mut p_x = self.x.as_device_ptr();
        let mut p_y = self.y.as_device_ptr();
        let mut p_t = self.t_ns.as_device_ptr();
        let mut p_mask = d_mask.as_device_ptr();
        let mut params: [*mut c_void; 9] = [
            &mut p_m as *mut _ as *mut c_void,
            &mut p_mode as *mut _ as *mut c_void,
            &mut p_meth as *mut _ as *mut c_void,
            &mut p_tol as *mut _ as *mut c_void,
            &mut p_off as *mut _ as *mut c_void,
            &mut p_x as *mut _ as *mut c_void,
            &mut p_y as *mut _ as *mut c_void,
            &mut p_t as *mut _ as *mut c_void,
            &mut p_mask as *mut _ as *mut c_void,
        ];

        unsafe {
            check_cu(
                (ctx.inner.cu_launch_kernel)(
                    ctx.fn_simplify,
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
                "cuLaunchKernel(simplify_csr_f64)",
            )?;
            check_cu(
                (ctx.inner.cu_ctx_sync)(),
                "cuCtxSynchronize(simplify_csr_f64)",
            )?;
        }

        Ok(d_mask)
    }

    /// Compact `self` in VRAM according to a device-resident byte keep-mask (`!= 0` keeps vertex)
    /// using `count_kept_per_traj_csr -> exclusive_scan_i64 -> scatter_kept_csr_f64` with **zero `cuMemcpyDtoH`**.
    pub fn compact_by_mask_device(
        &self,
        ctx: &CudaMobilityContext,
        keep_mask: &DeviceBuffer<u8>,
    ) -> Result<DeviceTrajectoryBuffer> {
        self.check_device(ctx)?;
        let m = self.num_trajectories;
        let cap = self.point_capacity;
        let m_i32 = check_i32_len(m, "num_trajectories")?;
        if keep_mask.len() < cap {
            return Err(MobilityError::new(
                ErrorCode::LengthMismatch,
                format!(
                    "device keep_mask length {} is smaller than buffer point capacity {cap}",
                    keep_mask.len()
                ),
            ));
        }
        ctx.bind_current()?;

        if m == 0 || cap == 0 {
            let d_offsets = DeviceBuffer::<i64>::alloc_zeroed(ctx, m + 1)?;
            let d_x = DeviceBuffer::<f64>::alloc_uninit(ctx, 0)?;
            let d_y = DeviceBuffer::<f64>::alloc_uninit(ctx, 0)?;
            let d_t = DeviceBuffer::<i64>::alloc_uninit(ctx, 0)?;
            let d_ids = self.clone_or_copy_traj_ids(ctx)?;
            let exact_num_points = Arc::new(OnceLock::new());
            let _ = exact_num_points.set(0);
            return Ok(DeviceTrajectoryBuffer {
                device_id: self.device_id,
                num_trajectories: m,
                point_capacity: 0,
                exact_num_points,
                sync_event_addr: 0,
                coord_mode: self.coord_mode,
                traj_offsets: Arc::new(d_offsets),
                x: Arc::new(d_x),
                y: Arc::new(d_y),
                t_ns: Arc::new(d_t),
                traj_ids: d_ids,
            });
        }

        self.compact_by_mask_nonempty(ctx, m_i32, keep_mask)
    }

    fn compact_by_mask_nonempty(
        &self,
        ctx: &CudaMobilityContext,
        m_i32: c_int,
        keep_mask: &DeviceBuffer<u8>,
    ) -> Result<DeviceTrajectoryBuffer> {
        let m = self.num_trajectories;
        let cap = self.point_capacity;
        let d_counts = DeviceBuffer::<i64>::alloc_uninit(ctx, m)?;
        let d_new_offsets = DeviceBuffer::<i64>::alloc_uninit(ctx, m + 1)?;
        let d_new_x = DeviceBuffer::<f64>::alloc_uninit(ctx, cap)?;
        let d_new_y = DeviceBuffer::<f64>::alloc_uninit(ctx, cap)?;
        let d_new_t = DeviceBuffer::<i64>::alloc_uninit(ctx, cap)?;
        let d_new_ids = self.clone_or_copy_traj_ids(ctx)?;

        let block = ctx.props.block_threads(m);
        let grid = (m as u32).div_ceil(block).max(1);

        unsafe {
            let mut p_m = m_i32;
            let mut p_off = self.traj_offsets.as_device_ptr();
            let mut p_mask = keep_mask.as_device_ptr();
            let mut p_cnt = d_counts.as_device_ptr();
            let mut count_params: [*mut c_void; 4] = [
                &mut p_m as *mut _ as *mut c_void,
                &mut p_off as *mut _ as *mut c_void,
                &mut p_mask as *mut _ as *mut c_void,
                &mut p_cnt as *mut _ as *mut c_void,
            ];
            check_cu(
                (ctx.inner.cu_launch_kernel)(
                    ctx.fn_count_kept,
                    grid,
                    1,
                    1,
                    block,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    count_params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(count_kept_per_traj_csr)",
            )?;

            let mut p_new_off = d_new_offsets.as_device_ptr();
            let mut scan_params: [*mut c_void; 3] = [
                &mut p_m as *mut _ as *mut c_void,
                &mut p_cnt as *mut _ as *mut c_void,
                &mut p_new_off as *mut _ as *mut c_void,
            ];
            check_cu(
                (ctx.inner.cu_launch_kernel)(
                    ctx.fn_exclusive_scan,
                    1,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    scan_params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(exclusive_scan_i64)",
            )?;

            let mut p_x = self.x.as_device_ptr();
            let mut p_y = self.y.as_device_ptr();
            let mut p_t = self.t_ns.as_device_ptr();
            let mut p_nx = d_new_x.as_device_ptr();
            let mut p_ny = d_new_y.as_device_ptr();
            let mut p_nt = d_new_t.as_device_ptr();
            let mut scatter_params: [*mut c_void; 10] = [
                &mut p_m as *mut _ as *mut c_void,
                &mut p_off as *mut _ as *mut c_void,
                &mut p_mask as *mut _ as *mut c_void,
                &mut p_x as *mut _ as *mut c_void,
                &mut p_y as *mut _ as *mut c_void,
                &mut p_t as *mut _ as *mut c_void,
                &mut p_new_off as *mut _ as *mut c_void,
                &mut p_nx as *mut _ as *mut c_void,
                &mut p_ny as *mut _ as *mut c_void,
                &mut p_nt as *mut _ as *mut c_void,
            ];
            check_cu(
                (ctx.inner.cu_launch_kernel)(
                    ctx.fn_scatter_kept,
                    grid,
                    1,
                    1,
                    block,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    scatter_params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(scatter_kept_csr_f64)",
            )?;
            check_cu(
                (ctx.inner.cu_ctx_sync)(),
                "cuCtxSynchronize(compact_by_mask_device)",
            )?;
        }

        Ok(DeviceTrajectoryBuffer {
            device_id: self.device_id,
            num_trajectories: m,
            point_capacity: cap,
            exact_num_points: Arc::new(OnceLock::new()),
            sync_event_addr: 0,
            coord_mode: self.coord_mode,
            traj_offsets: Arc::new(d_new_offsets),
            x: Arc::new(d_new_x),
            y: Arc::new(d_new_y),
            t_ns: Arc::new(d_new_t),
            traj_ids: d_new_ids,
        })
    }

    /// Filter speed-teleport outliers and compact kept vertices into a new [`DeviceTrajectoryBuffer`]
    /// plus the device keep-mask with **zero `cuMemcpyDtoH`**.
    pub fn clean_speed_outliers_with_mask_device(
        &self,
        ctx: &CudaMobilityContext,
        max_speed_mps: f64,
    ) -> Result<(DeviceTrajectoryBuffer, DeviceBuffer<u8>)> {
        kalman_ptrail_gpu::validate_max_speed_mps(max_speed_mps)?;
        self.check_device(ctx)?;
        let m = self.num_trajectories;
        let cap = self.point_capacity;
        let m_i32 = check_i32_len(m, "num_trajectories")?;
        let launch = kalman_ptrail_gpu::clean_speed_outliers_launch_config(&ctx.props, m)?;
        ctx.bind_current()?;

        if m == 0 || cap == 0 {
            let d_mask = DeviceBuffer::<u8>::alloc_uninit(ctx, 0)?;
            let compacted = self.compact_by_mask_device(ctx, &d_mask)?;
            return Ok((compacted, d_mask));
        }

        let d_mask = DeviceBuffer::<u8>::alloc_zeroed(ctx, cap)?;
        let mut args = CleanSpeedOutliersKernelArgs::from_buffers(
            m,
            self.coord_mode,
            max_speed_mps,
            self.traj_offsets.as_device_ptr(),
            self.x.as_device_ptr(),
            self.y.as_device_ptr(),
            self.t_ns.as_device_ptr(),
            d_mask.as_device_ptr(),
        );
        args.validate()?;
        let mut params = args.as_kernel_params();

        unsafe {
            check_cu(
                (ctx.inner.cu_launch_kernel)(
                    ctx.fn_clean_speed_outliers,
                    launch.grid_dim_x,
                    1,
                    1,
                    launch.block_dim_x,
                    1,
                    1,
                    launch.shared_mem_bytes,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(clean_speed_outliers_csr_f64)",
            )?;
        }

        let compacted = self.compact_by_mask_nonempty(ctx, m_i32, &d_mask)?;
        Ok((compacted, d_mask))
    }

    /// Filter speed-teleport outliers directly into a compacted [`DeviceTrajectoryBuffer`] with
    /// **zero `cuMemcpyDtoH`**.
    pub fn clean_speed_outliers_device(
        &self,
        ctx: &CudaMobilityContext,
        max_speed_mps: f64,
    ) -> Result<DeviceTrajectoryBuffer> {
        let (compacted, _mask) = self.clean_speed_outliers_with_mask_device(ctx, max_speed_mps)?;
        Ok(compacted)
    }
}

/// Execution backend chosen by [`TrajectoryPipeline`] / [`GpuExecutionPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PipelineBackend {
    /// Parallel host Rayon fallback (`cugeo-mobility-core`).
    CpuRayon,
    /// VRAM-resident chained CUDA execution (`cugeo-mobility-cuda`).
    CudaVram,
}

/// Optional stay-point extraction stage configuration for [`PipelineStageConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StaypointStageConfig {
    pub dist_threshold_m: f64,
    pub min_duration_ns: i64,
    pub max_gap_ns: Option<i64>,
    pub include_last: bool,
}

/// Declarative configuration for a multi-stage trajectory transformation + analytics pipeline.
///
/// Transforms run in canonical order:
/// 1. `clean_max_speed_mps` (`clean_speed_outliers`)
/// 2. `kalman_rts` (`smooth_kalman_rts`)
/// 3. `simplify` (`simplify_trajectories`)
///
/// Requested analytics (`compute_kinematics`, `compute_ptrail`, `compute_gyration`,
/// `detect_staypoints`) then execute directly against the transformed trajectories (staying in
/// VRAM on GPU without host round-trips).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PipelineStageConfig {
    pub clean_max_speed_mps: Option<f64>,
    pub kalman_rts: Option<(f64, f64)>,
    pub simplify: Option<(f64, SimplifyMethod)>,
    pub compute_kinematics: bool,
    pub compute_ptrail: bool,
    pub compute_gyration: bool,
    pub detect_staypoints: Option<StaypointStageConfig>,
}

impl PipelineStageConfig {
    /// Validate every enabled stage's thresholds upfront before allocating device or host buffers.
    pub fn validate(&self) -> Result<()> {
        if let Some(max_speed_mps) = self.clean_max_speed_mps {
            kalman_ptrail_gpu::validate_max_speed_mps(max_speed_mps)?;
        }
        if let Some((measurement_sigma_m, process_accel_sigma_mps2)) = self.kalman_rts {
            kalman_ptrail_gpu::validate_kalman_rts_sigmas(
                measurement_sigma_m,
                process_accel_sigma_mps2,
            )?;
        }
        if let Some((tolerance_m, _method)) = self.simplify {
            validate_simplify_tolerance(tolerance_m)?;
        }
        if let Some(sp) = self.detect_staypoints {
            let _ = staypoints_gpu::validate_staypoint_params_with_gap(
                sp.dist_threshold_m,
                sp.min_duration_ns,
                sp.max_gap_ns,
            )?;
        }
        Ok(())
    }
}

/// Individual stage entry inside an inspectable [`GpuExecutionPlan`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PipelineStage {
    CleanSpeedOutliers {
        max_speed_mps: f64,
    },
    SmoothKalmanRts {
        measurement_sigma_m: f64,
        process_accel_sigma_mps2: f64,
    },
    Simplify {
        tolerance_m: f64,
        method: SimplifyMethod,
    },
    Kinematics,
    PtrailFeatures,
    RadiusOfGyration,
    DetectStaypoints(StaypointStageConfig),
}

/// VRAM-resident outputs produced by [`TrajectoryPipeline::execute_device`] with zero intermediate `cuMemcpyDtoH`.
#[derive(Debug)]
pub struct DevicePipelineOutput {
    pub trajectories: DeviceTrajectoryBuffer,
    pub kinematics: Option<DeviceKinematicsResult>,
    pub ptrail: Option<DevicePtrailResult>,
    pub radius_of_gyration_m: Option<DeviceBuffer<f64>>,
}

impl DevicePipelineOutput {
    /// Materialize all device-resident pipeline outputs onto host memory.
    pub fn download(&self, ctx: &CudaMobilityContext) -> Result<PipelineOutput> {
        let trajectories = self.trajectories.download(ctx)?;
        let kinematics = match &self.kinematics {
            Some(d_kin) => Some(d_kin.download(ctx)?),
            None => None,
        };
        let ptrail = match &self.ptrail {
            Some(d_pt) => Some(d_pt.download(ctx)?),
            None => None,
        };
        let radius_of_gyration_m = match &self.radius_of_gyration_m {
            Some(d_rg) => Some(d_rg.download(ctx)?),
            None => None,
        };
        Ok(PipelineOutput {
            trajectories,
            kinematics,
            ptrail,
            radius_of_gyration_m,
            staypoints: None,
            backend: PipelineBackend::CudaVram,
            intermediate_dtoh_count: 0,
        })
    }
}

/// Host-materialized results from [`TrajectoryPipeline::run`] or [`GpuExecutionPlan::execute`].
#[derive(Debug, Clone, PartialEq)]
pub struct PipelineOutput {
    pub trajectories: TrajectoryBuffer,
    pub kinematics: Option<KinematicsResult>,
    pub ptrail: Option<PtrailFeatures>,
    pub radius_of_gyration_m: Option<Vec<f64>>,
    pub staypoints: Option<Vec<StayPoint>>,
    pub backend: PipelineBackend,
    /// Number of `cuMemcpyDtoH` transfers executed between upload and final host materialization
    /// across the pure-device transform and analytics chain (`0` for zero-DtoH GPU chains and CPU).
    pub intermediate_dtoh_count: u64,
}

/// Validated, inspectable execution plan for a multi-stage trajectory pipeline.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuExecutionPlan {
    config: PipelineStageConfig,
    stages: Vec<PipelineStage>,
}

impl GpuExecutionPlan {
    /// Validate `config` and compile its canonical ordered stage list.
    pub fn new(config: PipelineStageConfig) -> Result<Self> {
        config.validate()?;
        let mut stages = Vec::with_capacity(7);
        if let Some(max_speed_mps) = config.clean_max_speed_mps {
            stages.push(PipelineStage::CleanSpeedOutliers { max_speed_mps });
        }
        if let Some((measurement_sigma_m, process_accel_sigma_mps2)) = config.kalman_rts {
            stages.push(PipelineStage::SmoothKalmanRts {
                measurement_sigma_m,
                process_accel_sigma_mps2,
            });
        }
        if let Some((tolerance_m, method)) = config.simplify {
            stages.push(PipelineStage::Simplify {
                tolerance_m,
                method,
            });
        }
        if config.compute_kinematics {
            stages.push(PipelineStage::Kinematics);
        }
        if config.compute_ptrail {
            stages.push(PipelineStage::PtrailFeatures);
        }
        if config.compute_gyration {
            stages.push(PipelineStage::RadiusOfGyration);
        }
        if let Some(sp) = config.detect_staypoints {
            stages.push(PipelineStage::DetectStaypoints(sp));
        }
        Ok(Self { config, stages })
    }

    /// Ordered stages to be executed by this plan.
    #[inline]
    pub fn stages(&self) -> &[PipelineStage] {
        &self.stages
    }

    /// Underlying validated stage configuration.
    #[inline]
    pub fn config(&self) -> &PipelineStageConfig {
        &self.config
    }

    /// Returns `true` when every stage in the plan executes strictly in VRAM with zero `cuMemcpyDtoH`
    /// prior to final host download (`detect_staypoints` downloads CSR offsets for length bucketing).
    #[inline]
    pub fn is_zero_intermediate_dtoh(&self) -> bool {
        self.config.detect_staypoints.is_none()
    }

    /// Execute the VRAM-resident transform + pure-device analytics stages on `d_buf` with **zero `cuMemcpyDtoH`**.
    pub fn execute_device(
        &self,
        ctx: &CudaMobilityContext,
        d_buf: &DeviceTrajectoryBuffer,
    ) -> Result<DevicePipelineOutput> {
        TrajectoryPipeline::from_config(self.config.clone()).execute_device(ctx, d_buf)
    }

    /// Execute the complete plan on `buf` using `ctx` (CUDA VRAM) when `Some`, or Rayon CPU fallback when `None`.
    pub fn execute(
        &self,
        buf: &TrajectoryBuffer,
        ctx: Option<&CudaMobilityContext>,
    ) -> Result<PipelineOutput> {
        TrajectoryPipeline::from_config(self.config.clone()).run(buf, ctx)
    }
}

/// Fluent single-authority pipeline builder and runner supporting both CUDA VRAM and Rayon CPU execution.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TrajectoryPipeline {
    config: PipelineStageConfig,
}

impl TrajectoryPipeline {
    /// Create an empty pass-through pipeline with no stages enabled.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a pipeline from an explicit [`PipelineStageConfig`].
    #[inline]
    pub fn from_config(config: PipelineStageConfig) -> Self {
        Self { config }
    }

    /// Inspect the current stage configuration.
    #[inline]
    pub fn config(&self) -> &PipelineStageConfig {
        &self.config
    }

    /// Enable sequential GPS speed-outlier filtering before smoothing and simplification.
    pub fn clean_speed_outliers(mut self, max_speed_mps: f64) -> Self {
        self.config.clean_max_speed_mps = Some(max_speed_mps);
        self
    }

    /// Enable constant-velocity Kalman Filter + RTS backward smoothing.
    pub fn smooth_kalman_rts(
        mut self,
        measurement_sigma_m: f64,
        process_accel_sigma_mps2: f64,
    ) -> Self {
        self.config.kalman_rts = Some((measurement_sigma_m, process_accel_sigma_mps2));
        self
    }

    /// Enable Douglas-Peucker or Top-Down Time-Ratio (TDTR) trajectory simplification.
    pub fn simplify(mut self, tolerance_m: f64, method: SimplifyMethod) -> Self {
        self.config.simplify = Some((tolerance_m, method));
        self
    }

    /// Compute per-point and summary kinematics on the transformed trajectories.
    pub fn with_kinematics(mut self) -> Self {
        self.config.compute_kinematics = true;
        self
    }

    /// Compute higher-order PTRAIL features (jerk, turn angle, bearing rate, straightness) on the transformed trajectories.
    pub fn with_ptrail(mut self) -> Self {
        self.config.compute_ptrail = true;
        self
    }

    /// Compute per-trajectory RMS radius of gyration (metres) on the transformed trajectories.
    pub fn with_gyration(mut self) -> Self {
        self.config.compute_gyration = true;
        self
    }

    /// Extract sliding-window Trackintel stay-points on the transformed trajectories.
    pub fn with_staypoints(
        mut self,
        dist_threshold_m: f64,
        min_duration_ns: i64,
        max_gap_ns: Option<i64>,
        include_last: bool,
    ) -> Self {
        self.config.detect_staypoints = Some(StaypointStageConfig {
            dist_threshold_m,
            min_duration_ns,
            max_gap_ns,
            include_last,
        });
        self
    }

    /// Validate all configured stage parameters.
    #[inline]
    pub fn validate(&self) -> Result<()> {
        self.config.validate()
    }

    /// Validate and compile this pipeline into an inspectable [`GpuExecutionPlan`].
    pub fn plan(&self) -> Result<GpuExecutionPlan> {
        GpuExecutionPlan::new(self.config.clone())
    }

    /// Execute the VRAM-resident transform + analytics stages (`clean -> smooth -> simplify ->
    /// kinematics / ptrail / gyration`) directly on a device-resident buffer with **zero `cuMemcpyDtoH`**.
    ///
    /// Note: host-materialized stay-points (`with_staypoints`) are not executed by `execute_device`
    /// so that this method strictly guarantees zero `cuMemcpyDtoH`; use [`Self::run`] or
    /// [`DeviceTrajectoryBuffer::detect_staypoints_with_gap_device`] when stay-points are enabled.
    pub fn execute_device(
        &self,
        ctx: &CudaMobilityContext,
        d_buf: &DeviceTrajectoryBuffer,
    ) -> Result<DevicePipelineOutput> {
        self.config.validate()?;
        d_buf.check_device(ctx)?;

        let mut current = d_buf.clone();
        if let Some(max_speed_mps) = self.config.clean_max_speed_mps {
            current = current.clean_speed_outliers_device(ctx, max_speed_mps)?;
        }
        if let Some((meas_sigma_m, proc_accel_sigma_mps2)) = self.config.kalman_rts {
            current = current.smooth_kalman_rts_device(ctx, meas_sigma_m, proc_accel_sigma_mps2)?;
        }
        if let Some((tolerance_m, method)) = self.config.simplify {
            current = current.simplify_device(ctx, tolerance_m, method)?;
        }

        let kinematics = if self.config.compute_kinematics {
            Some(current.compute_kinematics_device(ctx)?)
        } else {
            None
        };
        let ptrail = if self.config.compute_ptrail {
            Some(current.ptrail_features_device(ctx)?)
        } else {
            None
        };
        let radius_of_gyration_m = if self.config.compute_gyration {
            Some(current.radius_of_gyration_device(ctx)?)
        } else {
            None
        };

        Ok(DevicePipelineOutput {
            trajectories: current,
            kinematics,
            ptrail,
            radius_of_gyration_m,
        })
    }

    /// Execute the full pipeline on host memory using Rayon CPU reference kernels (`cugeo-mobility-core`).
    pub fn run_cpu(&self, buf: &TrajectoryBuffer) -> Result<PipelineOutput> {
        self.config.validate()?;
        let mut current = buf.clone();
        if let Some(max_speed_mps) = self.config.clean_max_speed_mps {
            let (cleaned, _mask) = clean_speed_outliers(&current, max_speed_mps)?;
            current = cleaned;
        }
        if let Some((meas_sigma_m, proc_accel_sigma_mps2)) = self.config.kalman_rts {
            current = smooth_kalman_rts(&current, meas_sigma_m, proc_accel_sigma_mps2)?;
        }
        if let Some((tolerance_m, method)) = self.config.simplify {
            let (simplified, _mask) = simplify_trajectories(&current, tolerance_m, method)?;
            current = simplified;
        }

        let kinematics = if self.config.compute_kinematics {
            Some(compute_kinematics(&current))
        } else {
            None
        };
        let ptrail = if self.config.compute_ptrail {
            Some(compute_ptrail_features(&current))
        } else {
            None
        };
        let radius_of_gyration_m = if self.config.compute_gyration {
            Some(radius_of_gyration_m(&current))
        } else {
            None
        };
        let staypoints = if let Some(sp) = self.config.detect_staypoints {
            Some(detect_staypoints_with_gap(
                &current,
                sp.dist_threshold_m,
                sp.min_duration_ns,
                sp.max_gap_ns,
                sp.include_last,
            )?)
        } else {
            None
        };

        Ok(PipelineOutput {
            trajectories: current,
            kinematics,
            ptrail,
            radius_of_gyration_m,
            staypoints,
            backend: PipelineBackend::CpuRayon,
            intermediate_dtoh_count: 0,
        })
    }

    /// Execute the full pipeline on `buf`, staying VRAM-resident on `Some(ctx)` (uploading once,
    /// chaining all transforms and analytics in device memory with zero intermediate `cuMemcpyDtoH`,
    /// and downloading final outputs once) or falling back to parallel Rayon CPU execution on `None`.
    pub fn run(
        &self,
        buf: &TrajectoryBuffer,
        ctx: Option<&CudaMobilityContext>,
    ) -> Result<PipelineOutput> {
        self.config.validate()?;
        let Some(cuda_ctx) = ctx else {
            return self.run_cpu(buf);
        };

        let d_in = DeviceTrajectoryBuffer::upload(cuda_ctx, buf)?;
        let dtoh_before = cuda_ctx.dtoh_count();
        let dev_out = self.execute_device(cuda_ctx, &d_in)?;
        let intermediate_dtoh_count = cuda_ctx.dtoh_count().saturating_sub(dtoh_before);

        let staypoints = if let Some(sp) = self.config.detect_staypoints {
            Some(dev_out.trajectories.detect_staypoints_with_gap_device(
                cuda_ctx,
                sp.dist_threshold_m,
                sp.min_duration_ns,
                sp.max_gap_ns,
                sp.include_last,
            )?)
        } else {
            None
        };

        let mut host_out = dev_out.download(cuda_ctx)?;
        host_out.staypoints = staypoints;
        host_out.intermediate_dtoh_count = intermediate_dtoh_count;
        Ok(host_out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cugeo_mobility_core::{CoordMode, DeviceTrajectoryDescriptor, RefusalClass};

    fn sample_noisy_buffer(mode: CoordMode) -> TrajectoryBuffer {
        let sec = 1_000_000_000_i64;
        let (x, y) = match mode {
            CoordMode::PlanarMetres => (
                vec![
                    7.0, // traj 1: singleton
                    // traj 2: straight east then sharp north turn, with a 5000 m teleport spike at idx 3
                    0.0, 20.0, 5000.0, 40.0, 60.0, 80.0, 80.0, 80.0, 80.0,
                ],
                vec![
                    9.0, // traj 1
                    0.0, 0.5, 5000.0, -0.5, 0.2, 0.0, 40.0, 90.0, 150.0,
                ],
            ),
            CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => (
                vec![
                    -73.990,
                    -73.9900, -73.9896, -73.5000, -73.9892, -73.9888, -73.9884, -73.9884, -73.9884,
                    -73.9884,
                ],
                vec![
                    40.740,
                    40.7400, 40.7400, 41.2000, 40.7400, 40.7400, 40.7400, 40.7404, 40.7409,
                    40.7415,
                ],
            ),
        };
        let t_ns = vec![
            sec,
            0,
            5 * sec,
            6 * sec,
            10 * sec,
            15 * sec,
            20 * sec,
            25 * sec,
            30 * sec,
            35 * sec,
        ];
        TrajectoryBuffer::new(
            vec![0, 0, 1, 10],
            x,
            y,
            t_ns,
            Some(vec![101, 202, 303]),
            mode,
        )
        .unwrap()
    }

    #[test]
    fn trajectory_pipeline_cpu_fallback_chains_clean_smooth_simplify_and_analytics() {
        let sec = 1_000_000_000_i64;
        for mode in [
            CoordMode::PlanarMetres,
            CoordMode::Wgs84Sphere,
            CoordMode::Wgs84Ellipsoid,
        ] {
            let raw = sample_noisy_buffer(mode);
            let pipeline = TrajectoryPipeline::new()
                .clean_speed_outliers(45.0)
                .smooth_kalman_rts(4.0, 1.5)
                .simplify(5.0, SimplifyMethod::TopDownTimeRatio)
                .with_kinematics()
                .with_ptrail()
                .with_gyration()
                .with_staypoints(25.0, 10 * sec, Some(60 * sec), true);

            let out = pipeline.run(&raw, None).unwrap();
            assert_eq!(out.backend, PipelineBackend::CpuRayon);
            assert_eq!(out.intermediate_dtoh_count, 0);

            // Exact reference step-by-step execution via cugeo-mobility-core.
            let (cleaned, clean_mask) = clean_speed_outliers(&raw, 45.0).unwrap();
            assert!(!clean_mask[3], "teleport spike at index 3 must be dropped");
            let smoothed = smooth_kalman_rts(&cleaned, 4.0, 1.5).unwrap();
            let (simplified, _simp_mask) =
                simplify_trajectories(&smoothed, 5.0, SimplifyMethod::TopDownTimeRatio).unwrap();
            let ref_kin = compute_kinematics(&simplified);
            let ref_pt = compute_ptrail_features(&simplified);
            let ref_rg = radius_of_gyration_m(&simplified);
            let ref_sp =
                detect_staypoints_with_gap(&simplified, 25.0, 10 * sec, Some(60 * sec), true)
                    .unwrap();

            assert_eq!(out.trajectories, simplified);
            assert_eq!(out.kinematics.as_ref().unwrap(), &ref_kin);
            assert_eq!(out.ptrail.as_ref().unwrap(), &ref_pt);
            assert_eq!(out.radius_of_gyration_m.as_ref().unwrap(), &ref_rg);
            assert_eq!(out.staypoints.as_ref().unwrap(), &ref_sp);

            // GpuExecutionPlan::execute must produce identical output.
            let plan = pipeline.plan().unwrap();
            let plan_out = plan.execute(&raw, None).unwrap();
            assert_eq!(plan_out, out);
        }
    }

    #[test]
    fn trajectory_pipeline_and_execution_plan_reject_invalid_parameters() {
        let raw = sample_noisy_buffer(CoordMode::PlanarMetres);

        // Non-positive or non-finite speed threshold.
        for bad in [0.0, -5.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let p = TrajectoryPipeline::new().clean_speed_outliers(bad);
            let err = p.run(&raw, None).unwrap_err();
            assert_eq!(err.code, ErrorCode::NonPositiveThreshold);
            assert_eq!(err.refusal_class, RefusalClass::InvalidInput);
            assert_eq!(
                p.plan().unwrap_err().code,
                ErrorCode::NonPositiveThreshold
            );
        }

        // Non-positive or non-finite Kalman sigmas.
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let p_meas = TrajectoryPipeline::new().smooth_kalman_rts(bad, 1.0);
            let err_m = p_meas.run(&raw, None).unwrap_err();
            assert_eq!(err_m.code, ErrorCode::NonPositiveThreshold);
            assert_eq!(err_m.refusal_class, RefusalClass::InvalidInput);

            let p_proc = TrajectoryPipeline::new().smooth_kalman_rts(5.0, bad);
            let err_q = p_proc.run(&raw, None).unwrap_err();
            assert_eq!(err_q.code, ErrorCode::NonPositiveThreshold);
            assert_eq!(err_q.refusal_class, RefusalClass::InvalidInput);
        }

        // Negative or non-finite simplification tolerance (0.0 is valid).
        assert!(TrajectoryPipeline::new()
            .simplify(0.0, SimplifyMethod::DouglasPeucker)
            .validate()
            .is_ok());
        for bad in [-0.01, -10.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let p_simp = TrajectoryPipeline::new().simplify(bad, SimplifyMethod::DouglasPeucker);
            let err = p_simp.run(&raw, None).unwrap_err();
            assert_eq!(err.code, ErrorCode::NonPositiveThreshold);
            assert_eq!(err.refusal_class, RefusalClass::InvalidInput);
        }

        // Invalid staypoint parameters.
        let p_sp_dist = TrajectoryPipeline::new().with_staypoints(0.0, 10, None, false);
        assert_eq!(
            p_sp_dist.validate().unwrap_err().code,
            ErrorCode::NonPositiveThreshold
        );
        let p_sp_dur = TrajectoryPipeline::new().with_staypoints(10.0, -1, None, false);
        assert_eq!(
            p_sp_dur.validate().unwrap_err().code,
            ErrorCode::NonPositiveThreshold
        );
        let p_sp_gap = TrajectoryPipeline::new().with_staypoints(10.0, 10, Some(0), false);
        assert_eq!(
            p_sp_gap.validate().unwrap_err().code,
            ErrorCode::NonPositiveThreshold
        );
    }

    #[test]
    fn execution_plan_reports_ordered_stages_and_zero_dtoh_classification() {
        let zero_dtoh_plan = TrajectoryPipeline::new()
            .clean_speed_outliers(40.0)
            .smooth_kalman_rts(6.0, 1.2)
            .simplify(15.0, SimplifyMethod::DouglasPeucker)
            .with_kinematics()
            .with_ptrail()
            .with_gyration()
            .plan()
            .unwrap();

        assert!(zero_dtoh_plan.is_zero_intermediate_dtoh());
        assert_eq!(
            zero_dtoh_plan.stages(),
            &[
                PipelineStage::CleanSpeedOutliers {
                    max_speed_mps: 40.0
                },
                PipelineStage::SmoothKalmanRts {
                    measurement_sigma_m: 6.0,
                    process_accel_sigma_mps2: 1.2
                },
                PipelineStage::Simplify {
                    tolerance_m: 15.0,
                    method: SimplifyMethod::DouglasPeucker
                },
                PipelineStage::Kinematics,
                PipelineStage::PtrailFeatures,
                PipelineStage::RadiusOfGyration,
            ]
        );

        let with_sp_plan = TrajectoryPipeline::new()
            .smooth_kalman_rts(6.0, 1.2)
            .with_staypoints(20.0, 60_000_000_000, None, false)
            .plan()
            .unwrap();
        assert!(!with_sp_plan.is_zero_intermediate_dtoh());
        assert_eq!(with_sp_plan.stages().len(), 2);
    }

    #[test]
    fn trajectory_pipeline_handles_empty_and_zero_point_buffers() {
        let empty = TrajectoryBuffer::new(
            vec![0],
            vec![],
            vec![],
            vec![],
            Some(vec![]),
            CoordMode::PlanarMetres,
        )
        .unwrap();
        let zero_pts = TrajectoryBuffer::new(
            vec![0, 0, 0],
            vec![],
            vec![],
            vec![],
            Some(vec![10, 20]),
            CoordMode::Wgs84Ellipsoid,
        )
        .unwrap();

        let p = TrajectoryPipeline::new()
            .clean_speed_outliers(30.0)
            .smooth_kalman_rts(5.0, 1.0)
            .simplify(10.0, SimplifyMethod::TopDownTimeRatio)
            .with_kinematics()
            .with_ptrail()
            .with_gyration();

        let out_empty = p.run(&empty, None).unwrap();
        assert_eq!(out_empty.trajectories.num_trajectories(), 0);
        assert!(out_empty.kinematics.unwrap().total_length_m.is_empty());
        assert!(out_empty.ptrail.unwrap().straightness_index.is_empty());
        assert!(out_empty.radius_of_gyration_m.unwrap().is_empty());

        let out_zero = p.run(&zero_pts, None).unwrap();
        assert_eq!(out_zero.trajectories.num_trajectories(), 2);
        assert_eq!(out_zero.trajectories.num_points(), 0);
        assert_eq!(out_zero.kinematics.unwrap().total_length_m, vec![0.0, 0.0]);
        assert_eq!(out_zero.ptrail.unwrap().straightness_index, vec![0.0, 0.0]);
        assert_eq!(out_zero.radius_of_gyration_m.unwrap(), vec![0.0, 0.0]);
    }

    #[test]
    fn kalman_workspace_pointer_slicing_produces_seven_disjoint_aligned_slots() {
        let base = 0x10_0000_u64;
        let cap = 13usize;
        let ptrs = kalman_workspace_ptrs(base, cap).unwrap();
        assert_eq!(ptrs.len(), KALMAN_WORKSPACE_BUFFERS);
        let stride = (cap * std::mem::size_of::<f64>()) as u64;
        for (i, &ptr) in ptrs.iter().enumerate() {
            assert_eq!(ptr, base + (i as u64) * stride);
            assert_eq!(ptr % 8, 0);
        }

        let err = kalman_workspace_ptrs(u64::MAX - 8, 16).unwrap_err();
        assert_eq!(err.code, ErrorCode::DeviceMemoryExhausted);
        assert_eq!(err.refusal_class, RefusalClass::ResourceLimit);
    }

    #[test]
    fn device_trajectory_buffer_clone_shares_immutable_metadata_pointers() {
        let desc = DeviceTrajectoryDescriptor::validate(
            0,
            2,
            8,
            0x2000,
            0x3000,
            0x4000,
            0x5000,
            Some(0x6000),
            0,
            CoordMode::Wgs84Sphere,
        )
        .unwrap();
        let d_buf = DeviceTrajectoryBuffer::borrow_from_descriptor(desc).unwrap();
        let cloned = d_buf.clone();
        assert_eq!(cloned.traj_offsets_dptr(), d_buf.traj_offsets_dptr());
        assert_eq!(cloned.x_dptr(), d_buf.x_dptr());
        assert_eq!(cloned.y_dptr(), d_buf.y_dptr());
        assert_eq!(cloned.t_ns_dptr(), d_buf.t_ns_dptr());
        assert_eq!(cloned.traj_ids_dptr(), d_buf.traj_ids_dptr());
        assert_eq!(cloned.to_arrow_device_descriptor(), desc);
    }
}
