// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime-loaded CUDA Driver (`libcuda.so.1`) and NVRTC (`libnvrtc.so`) executor for `cugeo-mobility`.
//!
//! Dispatches strictly on queried runtime hardware properties (`compute_major`, `compute_minor`,
//! `multiprocessor_count`, `max_shared_mem_per_block`); never reads GPU names or PCI IDs.
//! Returns `ErrorCode::CudaDriverUnavailable` (`RefusalClass::MissingCapability`) when no CUDA driver is installed.

pub mod kalman_ptrail_gpu;
pub mod mapmatch_gpu;
pub mod pipeline;
pub mod skmob_ext_gpu;
pub mod skmob_gpu;
pub mod spatial_grid_gpu;
pub mod staypoints_gpu;
pub mod trackintel_gpu;

use cugeo_mobility_core::{
    CoordMode, DeviceTrajectoryDescriptor, EprParams, ErrorCode, KinematicsResult, LocationCluster,
    MapMatchConfig, MapMatchResult, MobilityError, PtrailFeatures, Result, RoadNetworkCsr,
    RoadSpatialGridCsr, SimplifyMethod, StayPoint, TrajectoryBuffer,
};
use kalman_ptrail_gpu::{
    CleanSpeedOutliersKernelArgs, KalmanRtsKernelArgs, PtrailFeaturesKernelArgs,
};
use libloading::Library;
use mapmatch_gpu::{CandidatesKernelArgs, ViterbiKernelArgs};
pub use mapmatch_gpu::MAPMATCH_KERNEL_SRC;
pub use pipeline::{
    DevicePipelineOutput, DevicePtrailResult, GpuExecutionPlan, PipelineBackend, PipelineOutput,
    PipelineStage, PipelineStageConfig, StaypointStageConfig, TrajectoryPipeline,
};
use serde::{Deserialize, Serialize};
use skmob_ext_gpu::{
    HomeAndMaxDistKernelArgs, KGyrationKernelArgs, SinkhornColStepKernelArgs,
    SinkhornEmitKernelArgs, SinkhornRowStepKernelArgs,
};
use skmob_gpu::{
    EprDeviceConfig, EprKernelArgs, EntropyKernelArgs, GravityKernelArgs, RadiationKernelArgs,
};
use spatial_grid_gpu::{DeviceRoadSpatialGrid, GridCandidatesKernelArgs};
use staypoints_gpu::{CudaDriverFns, StaypointsKernelLauncher};
use std::ffi::{c_char, c_int, c_uchar, c_uint, c_void, CString};
use std::marker::PhantomData;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use trackintel_gpu::TrackintelKernelLauncher;

const BASE_KERNEL_SRC: &str = include_str!("kernels.cu");

/// Concatenate all embedded NVRTC translation units in dependency order (`kernels.cu` first).
pub fn combined_nvrtc_source() -> String {
    format!(
        "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
        BASE_KERNEL_SRC,
        staypoints_gpu::STAYPOINTS_KERNEL_SRC,
        skmob_gpu::SKMOB_KERNEL_SRC,
        MAPMATCH_KERNEL_SRC,
        trackintel_gpu::TRACKINTEL_KERNEL_SRC,
        skmob_ext_gpu::SKMOB_EXT_KERNEL_SRC,
        kalman_ptrail_gpu::KALMAN_PTRAIL_KERNEL_SRC,
        spatial_grid_gpu::SPATIAL_GRID_KERNEL_SRC
    )
}

const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuStream = *mut c_void;
pub type CuDevicePtr = u64;
type NvrtcResult = c_int;
type NvrtcProgram = *mut c_void;

pub(crate) fn check_cu(status: CuResult, op: &str) -> Result<()> {
    if status == 0 {
        Ok(())
    } else if status == 2 {
        Err(MobilityError::new(
            ErrorCode::DeviceMemoryExhausted,
            format!("{op} exhausted device memory (CUresult={status})"),
        ))
    } else {
        Err(MobilityError::new(
            ErrorCode::CudaRuntimeFailure,
            format!("{op} failed with CUresult={status}"),
        ))
    }
}

pub(crate) fn check_i32_len(len: usize, label: &str) -> Result<c_int> {
    c_int::try_from(len).map_err(|_| {
        MobilityError::new(
            ErrorCode::DeviceMemoryExhausted,
            format!("{label} count {len} exceeds 32-bit kernel launch range"),
        )
    })
}

/// Validate Douglas-Peucker / TDTR simplification tolerance (`finite && >= 0.0`).
pub fn validate_simplify_tolerance(tolerance_m: f64) -> Result<()> {
    if !tolerance_m.is_finite() || tolerance_m < 0.0 {
        return Err(MobilityError::new(
            ErrorCode::NonPositiveThreshold,
            "tolerance_m must be finite and >= 0",
        ));
    }
    Ok(())
}

/// Hardware properties queried at run time for kernel launch sizing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareProperties {
    pub device_ordinal: i32,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub multiprocessor_count: i32,
    pub max_shared_mem_per_block: i32,
}

impl HardwareProperties {
    /// Block size chosen from runtime SM properties, independent of device marketing name.
    pub fn block_threads(&self, num_trajs: usize) -> u32 {
        let sms = self.multiprocessor_count.max(1) as usize;
        if num_trajs < sms * 4 {
            64
        } else {
            128
        }
    }
}

pub(crate) struct CudaContextInner {
    _cuda_lib: Library,
    _nvrtc_lib: Library,
    pub(crate) ctx: CuContext,
    pub(crate) module: CuModule,
    pub(crate) cu_ctx_destroy: unsafe extern "C" fn(CuContext) -> CuResult,
    pub(crate) cu_ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult,
    pub(crate) cu_module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
    pub(crate) cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    pub(crate) cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    pub(crate) cu_memcpy_htod: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    pub(crate) cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    pub(crate) cu_memcpy_dtod: unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult,
    pub(crate) cu_memset_d8: unsafe extern "C" fn(CuDevicePtr, c_uchar, usize) -> CuResult,
    pub(crate) cu_launch_kernel: unsafe extern "C" fn(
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
    pub(crate) cu_ctx_sync: unsafe extern "C" fn() -> CuResult,
    pub(crate) dtoh_count: AtomicU64,
}

unsafe impl Send for CudaContextInner {}
unsafe impl Sync for CudaContextInner {}

impl Drop for CudaContextInner {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.cu_ctx_set_current)(self.ctx);
            if !self.module.is_null() {
                let _ = (self.cu_module_unload)(self.module);
            }
            if !self.ctx.is_null() {
                let _ = (self.cu_ctx_destroy)(self.ctx);
            }
        }
    }
}

#[derive(Clone)]
pub(crate) enum DeviceBacking {
    Context(Arc<CudaContextInner>),
    Driver(CudaDriverFns),
    Borrowed,
}

/// RAII typed device allocation (`CUdeviceptr`) reclaiming owned GPU memory on `Drop`.
pub struct DeviceBuffer<T: Copy> {
    ptr: CuDevicePtr,
    len: usize,
    backing: DeviceBacking,
    _marker: PhantomData<T>,
}

unsafe impl<T: Copy + Send> Send for DeviceBuffer<T> {}
unsafe impl<T: Copy + Sync> Sync for DeviceBuffer<T> {}

impl<T: Copy> std::fmt::Debug for DeviceBuffer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceBuffer")
            .field("ptr", &format_args!("0x{:x}", self.ptr))
            .field("len", &self.len)
            .finish()
    }
}

impl<T: Copy> DeviceBuffer<T> {
    fn byte_len_checked(len: usize) -> Result<usize> {
        len.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
            MobilityError::new(
                ErrorCode::DeviceMemoryExhausted,
                "device allocation byte extent overflow",
            )
        })
    }

    /// Allocate `len` uninitialized elements of `T` on `ctx` (minimum 8-byte allocation).
    pub fn alloc_uninit(ctx: &CudaMobilityContext, len: usize) -> Result<Self> {
        ctx.bind_current()?;
        let bytes = Self::byte_len_checked(len)?.max(8);
        let mut dptr: CuDevicePtr = 0;
        unsafe {
            check_cu((ctx.inner.cu_mem_alloc)(&mut dptr, bytes), "cuMemAlloc")?;
        }
        Ok(Self {
            ptr: dptr,
            len,
            backing: DeviceBacking::Context(Arc::clone(&ctx.inner)),
            _marker: PhantomData,
        })
    }

    /// Allocate `len` zero-initialized elements of `T` on `ctx`.
    pub fn alloc_zeroed(ctx: &CudaMobilityContext, len: usize) -> Result<Self> {
        let buf = Self::alloc_uninit(ctx, len)?;
        let bytes = Self::byte_len_checked(len)?.max(8);
        unsafe {
            check_cu((ctx.inner.cu_memset_d8)(buf.ptr, 0, bytes), "cuMemsetD8")?;
        }
        Ok(buf)
    }

    /// Allocate and upload `slice` from host memory onto `ctx`.
    pub fn upload(ctx: &CudaMobilityContext, slice: &[T]) -> Result<Self> {
        let buf = Self::alloc_uninit(ctx, slice.len())?;
        let copy_bytes = std::mem::size_of_val(slice);
        if copy_bytes > 0 {
            unsafe {
                check_cu(
                    (ctx.inner.cu_memcpy_htod)(
                        buf.ptr,
                        slice.as_ptr().cast::<c_void>(),
                        copy_bytes,
                    ),
                    "cuMemcpyHtoD",
                )?;
            }
        }
        Ok(buf)
    }

    pub(crate) unsafe fn alloc_uninit_with_driver(driver: &CudaDriverFns, len: usize) -> Result<Self> {
        let bytes = Self::byte_len_checked(len)?.max(8);
        let mut dptr: CuDevicePtr = 0;
        check_cu((driver.cu_mem_alloc)(&mut dptr, bytes), "cuMemAlloc")?;
        Ok(Self {
            ptr: dptr,
            len,
            backing: DeviceBacking::Driver(*driver),
            _marker: PhantomData,
        })
    }

    pub(crate) unsafe fn upload_with_driver(driver: &CudaDriverFns, slice: &[T]) -> Result<Self> {
        let buf = Self::alloc_uninit_with_driver(driver, slice.len())?;
        let copy_bytes = std::mem::size_of_val(slice);
        if copy_bytes > 0 {
            check_cu(
                (driver.cu_memcpy_htod)(buf.ptr, slice.as_ptr().cast::<c_void>(), copy_bytes),
                "cuMemcpyHtoD",
            )?;
        }
        Ok(buf)
    }

    pub(crate) fn borrow_raw(ptr: CuDevicePtr, len: usize) -> Self {
        Self {
            ptr,
            len,
            backing: DeviceBacking::Borrowed,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn as_device_ptr(&self) -> CuDevicePtr {
        self.ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Copy the first `dst.len()` elements from device memory into `dst`.
    pub fn download_into(&self, ctx: &CudaMobilityContext, dst: &mut [T]) -> Result<()> {
        if dst.len() > self.len {
            return Err(MobilityError::new(
                ErrorCode::LengthMismatch,
                format!(
                    "destination slice length {} exceeds DeviceBuffer length {}",
                    dst.len(),
                    self.len
                ),
            ));
        }
        let copy_bytes = std::mem::size_of_val(dst);
        if copy_bytes > 0 {
            ctx.memcpy_dtoh_raw(dst.as_mut_ptr().cast::<c_void>(), self.ptr, copy_bytes)?;
        }
        Ok(())
    }

    pub(crate) unsafe fn download_with_driver(&self, driver: &CudaDriverFns, dst: &mut [T]) -> Result<()> {
        if dst.len() > self.len {
            return Err(MobilityError::new(
                ErrorCode::LengthMismatch,
                format!(
                    "destination slice length {} exceeds DeviceBuffer length {}",
                    dst.len(),
                    self.len
                ),
            ));
        }
        let copy_bytes = std::mem::size_of_val(dst);
        if copy_bytes > 0 {
            check_cu(
                (driver.cu_memcpy_dtoh)(dst.as_mut_ptr().cast::<c_void>(), self.ptr, copy_bytes),
                "cuMemcpyDtoH",
            )?;
        }
        Ok(())
    }
}

impl<T: Copy + Default> DeviceBuffer<T> {
    /// Download all `self.len()` elements into a newly allocated host `Vec<T>`.
    pub fn download(&self, ctx: &CudaMobilityContext) -> Result<Vec<T>> {
        let mut out = vec![T::default(); self.len];
        self.download_into(ctx, &mut out)?;
        Ok(out)
    }

    /// Download the leading `count` (`<= self.len()`) elements into a host `Vec<T>`.
    pub fn download_prefix(&self, ctx: &CudaMobilityContext, count: usize) -> Result<Vec<T>> {
        let mut out = vec![T::default(); count];
        self.download_into(ctx, &mut out)?;
        Ok(out)
    }
}

impl<T: Copy> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if self.ptr == 0 {
            return;
        }
        match &self.backing {
            DeviceBacking::Context(inner) => unsafe {
                let _ = (inner.cu_ctx_set_current)(inner.ctx);
                let _ = (inner.cu_mem_free)(self.ptr);
            },
            DeviceBacking::Driver(driver) => unsafe {
                let _ = (driver.cu_mem_free)(self.ptr);
            },
            DeviceBacking::Borrowed => {}
        }
    }
}

#[derive(Debug)]
pub(crate) enum DevicePointCount {
    Known(usize),
    DeferredOffsetSlot(DeviceBuffer<i64>),
}

impl DevicePointCount {
    pub(crate) fn resolve(&self, ctx: &CudaMobilityContext) -> Result<usize> {
        match self {
            Self::Known(n) => Ok(*n),
            Self::DeferredOffsetSlot(slot) => {
                let mut raw = [0_i64; 1];
                slot.download_into(ctx, &mut raw)?;
                usize::try_from(raw[0]).map_err(|_| {
                    MobilityError::new(
                        ErrorCode::NonMonotonicOffsets,
                        "negative compacted point count on device",
                    )
                })
            }
        }
    }
}

/// Device-resident kinematic columns produced by `compute_kinematics_device` without host roundtrips.
#[derive(Debug)]
pub struct DeviceKinematicsResult {
    num_trajectories: usize,
    point_count: DevicePointCount,
    pub step_dist_m: DeviceBuffer<f64>,
    pub dt_s: DeviceBuffer<f64>,
    pub speed_mps: DeviceBuffer<f64>,
    pub accel_mps2: DeviceBuffer<f64>,
    pub bearing_deg: DeviceBuffer<f64>,
    pub total_length_m: DeviceBuffer<f64>,
    pub duration_s: DeviceBuffer<f64>,
}

impl DeviceKinematicsResult {
    /// Materialize device kinematic columns onto host memory.
    pub fn download(&self, ctx: &CudaMobilityContext) -> Result<KinematicsResult> {
        let n = self.point_count.resolve(ctx)?;
        if self.num_trajectories == 0 {
            return Ok(KinematicsResult {
                step_dist_m: vec![],
                dt_s: vec![],
                speed_mps: vec![],
                accel_mps2: vec![],
                bearing_deg: vec![],
                total_length_m: vec![],
                duration_s: vec![],
            });
        }
        Ok(KinematicsResult {
            step_dist_m: self.step_dist_m.download_prefix(ctx, n)?,
            dt_s: self.dt_s.download_prefix(ctx, n)?,
            speed_mps: self.speed_mps.download_prefix(ctx, n)?,
            accel_mps2: self.accel_mps2.download_prefix(ctx, n)?,
            bearing_deg: self.bearing_deg.download_prefix(ctx, n)?,
            total_length_m: self.total_length_m.download_prefix(ctx, self.num_trajectories)?,
            duration_s: self.duration_s.download_prefix(ctx, self.num_trajectories)?,
        })
    }
}

/// GPU-resident segmented CSR trajectory columns supporting zero-DtoH stage chaining and Arrow C Device exchange.
///
/// Column buffers are reference-counted (`Arc<DeviceBuffer<_>>`) so cloning or coordinate-only
/// transforms such as `smooth_kalman_rts_device` share immutable metadata (`traj_offsets`, `t_ns`,
/// `traj_ids`) in `O(1)` with zero host copies and zero `cuMemcpyDtoD` transfers.
#[derive(Debug, Clone)]
pub struct DeviceTrajectoryBuffer {
    pub(crate) device_id: i64,
    pub(crate) num_trajectories: usize,
    pub(crate) point_capacity: usize,
    pub(crate) exact_num_points: Arc<OnceLock<usize>>,
    pub(crate) sync_event_addr: usize,
    pub(crate) coord_mode: CoordMode,
    pub(crate) traj_offsets: Arc<DeviceBuffer<i64>>,
    pub(crate) x: Arc<DeviceBuffer<f64>>,
    pub(crate) y: Arc<DeviceBuffer<f64>>,
    pub(crate) t_ns: Arc<DeviceBuffer<i64>>,
    pub(crate) traj_ids: Option<Arc<DeviceBuffer<i64>>>,
}

impl DeviceTrajectoryBuffer {
    /// Upload a validated host `TrajectoryBuffer` into owned device memory on `ctx`.
    pub fn upload(ctx: &CudaMobilityContext, buf: &TrajectoryBuffer) -> Result<Self> {
        let m = buf.num_trajectories();
        let _ = check_i32_len(m, "num_trajectories")?;
        let n = buf.num_points();

        let traj_offsets = Arc::new(DeviceBuffer::upload(ctx, buf.traj_offsets())?);
        let x = Arc::new(DeviceBuffer::upload(ctx, buf.x())?);
        let y = Arc::new(DeviceBuffer::upload(ctx, buf.y())?);
        let t_ns = Arc::new(DeviceBuffer::upload(ctx, buf.t_ns())?);
        let traj_ids = Some(Arc::new(DeviceBuffer::upload(ctx, buf.traj_ids())?));

        let exact_num_points = Arc::new(OnceLock::new());
        let _ = exact_num_points.set(n);

        Ok(Self {
            device_id: ctx.props.device_ordinal as i64,
            num_trajectories: m,
            point_capacity: n,
            exact_num_points,
            sync_event_addr: 0,
            coord_mode: buf.coord_mode(),
            traj_offsets,
            x,
            y,
            t_ns,
            traj_ids,
        })
    }

    /// Borrow external `ARROW_DEVICE_CUDA` columns from a validated `DeviceTrajectoryDescriptor` without copying or taking ownership.
    pub fn borrow_from_descriptor(desc: DeviceTrajectoryDescriptor) -> Result<Self> {
        let validated = DeviceTrajectoryDescriptor::validate(
            desc.device_id,
            desc.num_trajectories,
            desc.num_points,
            desc.traj_offsets_dptr,
            desc.x_dptr,
            desc.y_dptr,
            desc.t_ns_dptr,
            desc.traj_ids_dptr,
            desc.sync_event_addr,
            desc.coord_mode,
        )?;
        let _ = check_i32_len(validated.num_trajectories, "num_trajectories")?;

        let exact_num_points = Arc::new(OnceLock::new());
        let _ = exact_num_points.set(validated.num_points);

        Ok(Self {
            device_id: validated.device_id,
            num_trajectories: validated.num_trajectories,
            point_capacity: validated.num_points,
            exact_num_points,
            sync_event_addr: validated.sync_event_addr,
            coord_mode: validated.coord_mode,
            traj_offsets: Arc::new(DeviceBuffer::borrow_raw(
                validated.traj_offsets_dptr,
                validated.num_trajectories + 1,
            )),
            x: Arc::new(DeviceBuffer::borrow_raw(
                validated.x_dptr,
                validated.num_points,
            )),
            y: Arc::new(DeviceBuffer::borrow_raw(
                validated.y_dptr,
                validated.num_points,
            )),
            t_ns: Arc::new(DeviceBuffer::borrow_raw(
                validated.t_ns_dptr,
                validated.num_points,
            )),
            traj_ids: validated
                .traj_ids_dptr
                .map(|p| Arc::new(DeviceBuffer::borrow_raw(p, validated.num_trajectories))),
        })
    }

    pub(crate) fn check_device(&self, ctx: &CudaMobilityContext) -> Result<()> {
        if self.device_id != ctx.props.device_ordinal as i64 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                format!(
                    "DeviceTrajectoryBuffer on device {} cannot execute on context for device {}",
                    self.device_id, ctx.props.device_ordinal
                ),
            ));
        }
        Ok(())
    }

    pub(crate) fn capture_point_count(&self, ctx: &CudaMobilityContext) -> Result<DevicePointCount> {
        if let Some(&n) = self.exact_num_points.get() {
            return Ok(DevicePointCount::Known(n));
        }
        let slot = DeviceBuffer::<i64>::alloc_uninit(ctx, 1)?;
        let src_last = self
            .traj_offsets
            .as_device_ptr()
            .checked_add((self.num_trajectories as u64) * 8)
            .ok_or_else(|| {
                MobilityError::new(
                    ErrorCode::InvalidParameter,
                    "traj_offsets device pointer overflow",
                )
            })?;
        unsafe {
            check_cu(
                (ctx.inner.cu_memcpy_dtod)(
                    slot.as_device_ptr(),
                    src_last,
                    std::mem::size_of::<i64>(),
                ),
                "cuMemcpyDtoD(deferred_point_count)",
            )?;
        }
        Ok(DevicePointCount::DeferredOffsetSlot(slot))
    }

    pub(crate) fn clone_or_copy_traj_ids(
        &self,
        ctx: &CudaMobilityContext,
    ) -> Result<Option<Arc<DeviceBuffer<i64>>>> {
        match &self.traj_ids {
            Some(src_ids) => match &src_ids.backing {
                DeviceBacking::Context(_) => Ok(Some(Arc::clone(src_ids))),
                DeviceBacking::Driver(_) | DeviceBacking::Borrowed => {
                    let dst_ids = DeviceBuffer::<i64>::alloc_uninit(ctx, self.num_trajectories)?;
                    let bytes = self.num_trajectories * std::mem::size_of::<i64>();
                    if bytes > 0 {
                        unsafe {
                            check_cu(
                                (ctx.inner.cu_memcpy_dtod)(
                                    dst_ids.as_device_ptr(),
                                    src_ids.as_device_ptr(),
                                    bytes,
                                ),
                                "cuMemcpyDtoD(traj_ids)",
                            )?;
                        }
                    }
                    Ok(Some(Arc::new(dst_ids)))
                }
            },
            None => Ok(None),
        }
    }

    fn resolve_num_points(&self) -> Result<usize> {
        if let Some(&n) = self.exact_num_points.get() {
            return Ok(n);
        }
        let DeviceBacking::Context(ref inner) = self.traj_offsets.backing else {
            return Ok(self.point_capacity);
        };
        let mut last_off = 0_i64;
        let last_dptr = self
            .traj_offsets
            .as_device_ptr()
            .checked_add((self.num_trajectories as u64) * 8)
            .ok_or_else(|| {
                MobilityError::new(ErrorCode::InvalidParameter, "traj_offsets device pointer overflow")
            })?;
        unsafe {
            check_cu((inner.cu_ctx_set_current)(inner.ctx), "cuCtxSetCurrent")?;
            check_cu(
                (inner.cu_memcpy_dtoh)(
                    (&mut last_off as *mut i64).cast::<c_void>(),
                    last_dptr,
                    std::mem::size_of::<i64>(),
                ),
                "cuMemcpyDtoH(num_points)",
            )?;
            inner.dtoh_count.fetch_add(1, Ordering::Relaxed);
        }
        let n = usize::try_from(last_off).map_err(|_| {
            MobilityError::new(
                ErrorCode::NonMonotonicOffsets,
                "negative terminal offset in device CSR buffer",
            )
        })?;
        let _ = self.exact_num_points.set(n);
        Ok(n)
    }

    #[inline]
    pub fn device_id(&self) -> i64 {
        self.device_id
    }

    #[inline]
    pub fn num_trajectories(&self) -> usize {
        self.num_trajectories
    }

    #[inline]
    pub fn num_points(&self) -> usize {
        self.resolve_num_points().unwrap_or(0)
    }

    #[inline]
    pub fn coord_mode(&self) -> CoordMode {
        self.coord_mode
    }

    #[inline]
    pub fn traj_offsets_dptr(&self) -> CuDevicePtr {
        self.traj_offsets.as_device_ptr()
    }

    #[inline]
    pub fn x_dptr(&self) -> CuDevicePtr {
        self.x.as_device_ptr()
    }

    #[inline]
    pub fn y_dptr(&self) -> CuDevicePtr {
        self.y.as_device_ptr()
    }

    #[inline]
    pub fn t_ns_dptr(&self) -> CuDevicePtr {
        self.t_ns.as_device_ptr()
    }

    #[inline]
    pub fn traj_ids_dptr(&self) -> Option<CuDevicePtr> {
        self.traj_ids.as_deref().map(DeviceBuffer::as_device_ptr)
    }

    /// Export a `DeviceTrajectoryDescriptor` suitable for `ARROW_DEVICE_CUDA` zero-copy exchange.
    pub fn to_arrow_device_descriptor(&self) -> DeviceTrajectoryDescriptor {
        let n = self.num_points();
        DeviceTrajectoryDescriptor {
            device_id: self.device_id,
            num_trajectories: self.num_trajectories,
            num_points: n,
            traj_offsets_dptr: self.traj_offsets.as_device_ptr(),
            x_dptr: self.x.as_device_ptr(),
            y_dptr: self.y.as_device_ptr(),
            t_ns_dptr: self.t_ns.as_device_ptr(),
            traj_ids_dptr: self.traj_ids_dptr(),
            sync_event_addr: self.sync_event_addr,
            coord_mode: self.coord_mode,
        }
    }

    /// Download device-resident CSR columns into a validated host `TrajectoryBuffer`.
    pub fn download(&self, ctx: &CudaMobilityContext) -> Result<TrajectoryBuffer> {
        self.check_device(ctx)?;
        let offsets = self
            .traj_offsets
            .download_prefix(ctx, self.num_trajectories + 1)?;
        let n_i64 = *offsets.last().ok_or_else(|| {
            MobilityError::new(ErrorCode::EmptyOffsets, "empty device traj_offsets")
        })?;
        let n = usize::try_from(n_i64).map_err(|_| {
            MobilityError::new(
                ErrorCode::NonMonotonicOffsets,
                "negative terminal offset in device CSR buffer",
            )
        })?;
        let _ = self.exact_num_points.set(n);

        let x = self.x.download_prefix(ctx, n)?;
        let y = self.y.download_prefix(ctx, n)?;
        let t_ns = self.t_ns.download_prefix(ctx, n)?;
        let traj_ids = match &self.traj_ids {
            Some(d_ids) => Some(d_ids.download_prefix(ctx, self.num_trajectories)?),
            None => None,
        };
        TrajectoryBuffer::new(offsets, x, y, t_ns, traj_ids, self.coord_mode)
    }

    /// Compute RMS radius of gyration per trajectory directly into an owned `DeviceBuffer<f64>` with zero `cuMemcpyDtoH`.
    pub fn radius_of_gyration_device(&self, ctx: &CudaMobilityContext) -> Result<DeviceBuffer<f64>> {
        self.check_device(ctx)?;
        ctx.bind_current()?;
        let m = self.num_trajectories;
        if m == 0 {
            return DeviceBuffer::alloc_uninit(ctx, 0);
        }
        let m_i32 = check_i32_len(m, "num_trajectories")?;
        let mode_i32 = skmob_gpu::coord_mode_code(self.coord_mode);
        let d_out = DeviceBuffer::<f64>::alloc_uninit(ctx, m)?;

        let mut p_m = m_i32;
        let mut p_mode = mode_i32;
        let mut p_off = self.traj_offsets.as_device_ptr();
        let mut p_x = self.x.as_device_ptr();
        let mut p_y = self.y.as_device_ptr();
        let mut p_out = d_out.as_device_ptr();
        let mut params: [*mut c_void; 6] = [
            &mut p_m as *mut _ as *mut c_void,
            &mut p_mode as *mut _ as *mut c_void,
            &mut p_off as *mut _ as *mut c_void,
            &mut p_x as *mut _ as *mut c_void,
            &mut p_y as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
        ];
        let block = ctx.props.block_threads(m);
        let grid = (m as u32).div_ceil(block).max(1);
        unsafe {
            check_cu(
                (ctx.inner.cu_launch_kernel)(
                    ctx.fn_gyration,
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
                "cuLaunchKernel(gyration_csr_f64)",
            )?;
            check_cu((ctx.inner.cu_ctx_sync)(), "cuCtxSynchronize(gyration_csr_f64)")?;
        }
        Ok(d_out)
    }

    /// Compute per-point and summary kinematics on GPU into `DeviceKinematicsResult` with zero `cuMemcpyDtoH`.
    pub fn compute_kinematics_device(
        &self,
        ctx: &CudaMobilityContext,
    ) -> Result<DeviceKinematicsResult> {
        self.check_device(ctx)?;
        ctx.bind_current()?;
        let m = self.num_trajectories;
        let cap = self.point_capacity;

        let d_dist = DeviceBuffer::<f64>::alloc_uninit(ctx, cap)?;
        let d_dt = DeviceBuffer::<f64>::alloc_uninit(ctx, cap)?;
        let d_sp = DeviceBuffer::<f64>::alloc_uninit(ctx, cap)?;
        let d_ac = DeviceBuffer::<f64>::alloc_uninit(ctx, cap)?;
        let d_br = DeviceBuffer::<f64>::alloc_uninit(ctx, cap)?;
        let d_tot = DeviceBuffer::<f64>::alloc_uninit(ctx, m)?;
        let d_dur = DeviceBuffer::<f64>::alloc_uninit(ctx, m)?;

        if m > 0 {
            let m_i32 = check_i32_len(m, "num_trajectories")?;
            let mode_i32 = skmob_gpu::coord_mode_code(self.coord_mode);
            let mut p_m = m_i32;
            let mut p_mode = mode_i32;
            let mut p_off = self.traj_offsets.as_device_ptr();
            let mut p_x = self.x.as_device_ptr();
            let mut p_y = self.y.as_device_ptr();
            let mut p_t = self.t_ns.as_device_ptr();
            let mut p_dist = d_dist.as_device_ptr();
            let mut p_dt = d_dt.as_device_ptr();
            let mut p_sp = d_sp.as_device_ptr();
            let mut p_ac = d_ac.as_device_ptr();
            let mut p_br = d_br.as_device_ptr();
            let mut p_tot = d_tot.as_device_ptr();
            let mut p_dur = d_dur.as_device_ptr();
            let mut params: [*mut c_void; 13] = [
                &mut p_m as *mut _ as *mut c_void,
                &mut p_mode as *mut _ as *mut c_void,
                &mut p_off as *mut _ as *mut c_void,
                &mut p_x as *mut _ as *mut c_void,
                &mut p_y as *mut _ as *mut c_void,
                &mut p_t as *mut _ as *mut c_void,
                &mut p_dist as *mut _ as *mut c_void,
                &mut p_dt as *mut _ as *mut c_void,
                &mut p_sp as *mut _ as *mut c_void,
                &mut p_ac as *mut _ as *mut c_void,
                &mut p_br as *mut _ as *mut c_void,
                &mut p_tot as *mut _ as *mut c_void,
                &mut p_dur as *mut _ as *mut c_void,
            ];
            let block = ctx.props.block_threads(m);
            let grid = (m as u32).div_ceil(block).max(1);
            unsafe {
                check_cu(
                    (ctx.inner.cu_launch_kernel)(
                        ctx.fn_kinematics,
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
                    "cuLaunchKernel(kinematics_csr_f64)",
                )?;
                check_cu(
                    (ctx.inner.cu_ctx_sync)(),
                    "cuCtxSynchronize(kinematics_csr_f64)",
                )?;
            }
        }

        let point_count = self.capture_point_count(ctx)?;

        Ok(DeviceKinematicsResult {
            num_trajectories: m,
            point_count,
            step_dist_m: d_dist,
            dt_s: d_dt,
            speed_mps: d_sp,
            accel_mps2: d_ac,
            bearing_deg: d_br,
            total_length_m: d_tot,
            duration_s: d_dur,
        })
    }

    /// Simplify trajectories and compact kept vertices into a new `DeviceTrajectoryBuffer` plus keep mask with zero `cuMemcpyDtoH`.
    pub fn simplify_with_mask_device(
        &self,
        ctx: &CudaMobilityContext,
        tolerance_m: f64,
        method: SimplifyMethod,
    ) -> Result<(DeviceTrajectoryBuffer, DeviceBuffer<u8>)> {
        validate_simplify_tolerance(tolerance_m)?;
        self.check_device(ctx)?;
        ctx.bind_current()?;

        let m = self.num_trajectories;
        let cap = self.point_capacity;
        let m_i32 = check_i32_len(m, "num_trajectories")?;

        if m == 0 || cap == 0 {
            let d_mask = DeviceBuffer::<u8>::alloc_uninit(ctx, 0)?;
            let d_offsets = DeviceBuffer::<i64>::alloc_zeroed(ctx, m + 1)?;
            let d_x = DeviceBuffer::<f64>::alloc_uninit(ctx, 0)?;
            let d_y = DeviceBuffer::<f64>::alloc_uninit(ctx, 0)?;
            let d_t = DeviceBuffer::<i64>::alloc_uninit(ctx, 0)?;
            let d_ids = self.clone_or_copy_traj_ids(ctx)?;
            let exact_num_points = Arc::new(OnceLock::new());
            let _ = exact_num_points.set(0);
            return Ok((
                DeviceTrajectoryBuffer {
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
                },
                d_mask,
            ));
        }

        let mode_i32 = skmob_gpu::coord_mode_code(self.coord_mode);
        let method_i32: c_int = match method {
            SimplifyMethod::DouglasPeucker => 0,
            SimplifyMethod::TopDownTimeRatio => 1,
        };

        let d_mask = DeviceBuffer::<u8>::alloc_zeroed(ctx, cap)?;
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
            let mut p_mode = mode_i32;
            let mut p_meth = method_i32;
            let mut p_tol = tolerance_m;
            let mut p_off = self.traj_offsets.as_device_ptr();
            let mut p_x = self.x.as_device_ptr();
            let mut p_y = self.y.as_device_ptr();
            let mut p_t = self.t_ns.as_device_ptr();
            let mut p_mask = d_mask.as_device_ptr();
            let mut simp_params: [*mut c_void; 9] = [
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
                    simp_params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(simplify_csr_f64)",
            )?;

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
                "cuCtxSynchronize(simplify_device)",
            )?;
        }

        let compacted = DeviceTrajectoryBuffer {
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
        };
        Ok((compacted, d_mask))
    }

    /// Simplify trajectories directly into a compacted `DeviceTrajectoryBuffer` with zero `cuMemcpyDtoH`.
    pub fn simplify_device(
        &self,
        ctx: &CudaMobilityContext,
        tolerance_m: f64,
        method: SimplifyMethod,
    ) -> Result<DeviceTrajectoryBuffer> {
        let (compacted, _mask) = self.simplify_with_mask_device(ctx, tolerance_m, method)?;
        Ok(compacted)
    }

    /// Extract stay-points directly from device-resident trajectory columns without re-uploading coordinates.
    pub fn detect_staypoints_device(
        &self,
        ctx: &CudaMobilityContext,
        dist_threshold_m: f64,
        min_duration_ns: i64,
        include_last: bool,
    ) -> Result<Vec<StayPoint>> {
        self.detect_staypoints_with_gap_device(
            ctx,
            dist_threshold_m,
            min_duration_ns,
            None,
            include_last,
        )
    }

    /// Extract stay-points with optional `max_gap_ns` reset from device-resident trajectory columns.
    pub fn detect_staypoints_with_gap_device(
        &self,
        ctx: &CudaMobilityContext,
        dist_threshold_m: f64,
        min_duration_ns: i64,
        max_gap_ns: Option<i64>,
        include_last: bool,
    ) -> Result<Vec<StayPoint>> {
        let gap_ns = staypoints_gpu::validate_staypoint_params_with_gap(
            dist_threshold_m,
            min_duration_ns,
            max_gap_ns,
        )?;
        self.check_device(ctx)?;
        ctx.bind_current()?;

        if self.num_trajectories == 0 {
            return Ok(Vec::new());
        }
        let host_offsets = self
            .traj_offsets
            .download_prefix(ctx, self.num_trajectories + 1)?;
        let driver = ctx.driver_fns();
        unsafe {
            ctx.staypoints_launcher.detect_staypoints_device_ptrs(
                &driver,
                ctx.props.multiprocessor_count,
                &host_offsets,
                self.coord_mode,
                self.traj_offsets.as_device_ptr(),
                self.x.as_device_ptr(),
                self.y.as_device_ptr(),
                self.t_ns.as_device_ptr(),
                self.traj_ids_dptr().unwrap_or(0),
                dist_threshold_m,
                min_duration_ns,
                gap_ns,
                include_last,
            )
        }
    }
}

pub struct CudaMobilityContext {
    pub(crate) inner: Arc<CudaContextInner>,
    fn_kinematics: CuFunction,
    fn_gyration: CuFunction,
    pub(crate) fn_simplify: CuFunction,
    pub(crate) fn_count_kept: CuFunction,
    pub(crate) fn_exclusive_scan: CuFunction,
    pub(crate) fn_scatter_kept: CuFunction,
    fn_entropy: CuFunction,
    fn_radiation: CuFunction,
    fn_gravity: CuFunction,
    fn_epr: CuFunction,
    fn_hmm_candidates: CuFunction,
    fn_hmm_grid_candidates: CuFunction,
    fn_viterbi_decode: CuFunction,
    fn_k_gyration: CuFunction,
    fn_home_and_max_dist: CuFunction,
    fn_sinkhorn_row: CuFunction,
    fn_sinkhorn_col: CuFunction,
    fn_sinkhorn_emit: CuFunction,
    pub(crate) fn_clean_speed_outliers: CuFunction,
    pub(crate) fn_kalman_rts: CuFunction,
    pub(crate) fn_ptrail_features: CuFunction,
    staypoints_launcher: StaypointsKernelLauncher,
    trackintel_launcher: TrackintelKernelLauncher,
    pub props: HardwareProperties,
}

unsafe impl Send for CudaMobilityContext {}
unsafe impl Sync for CudaMobilityContext {}

impl std::fmt::Debug for CudaMobilityContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaMobilityContext")
            .field("props", &self.props)
            .finish()
    }
}

impl CudaMobilityContext {
    /// Open `device_ordinal`, compile NVRTC translation units for its compute capability, and load all kernels.
    pub fn open(device_ordinal: i32) -> Result<Self> {
        let cuda_lib = unsafe {
            Library::new("libcuda.so.1").or_else(|_| Library::new("libcuda.so"))
        }
        .map_err(|e| MobilityError::new(ErrorCode::CudaDriverUnavailable, e.to_string()))?;

        let nvrtc_lib = unsafe {
            Library::new("libnvrtc.so")
                .or_else(|_| Library::new("libnvrtc.so.12"))
                .or_else(|_| Library::new("libnvrtc.so.13"))
        }
        .map_err(|e| MobilityError::new(ErrorCode::NvrtcUnavailable, e.to_string()))?;

        unsafe {
            let sym_err = |e: libloading::Error| {
                MobilityError::new(ErrorCode::CudaDriverUnavailable, e.to_string())
            };
            let cu_init: unsafe extern "C" fn(c_uint) -> CuResult =
                *cuda_lib.get(b"cuInit\0").map_err(sym_err)?;
            let cu_dev_count: unsafe extern "C" fn(*mut c_int) -> CuResult =
                *cuda_lib.get(b"cuDeviceGetCount\0").map_err(sym_err)?;
            let cu_dev_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult =
                *cuda_lib.get(b"cuDeviceGet\0").map_err(sym_err)?;
            let cu_dev_attr: unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult =
                *cuda_lib.get(b"cuDeviceGetAttribute\0").map_err(sym_err)?;
            let cu_ctx_create: unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult =
                *cuda_lib.get(b"cuCtxCreate_v2\0").map_err(sym_err)?;
            let cu_ctx_destroy: unsafe extern "C" fn(CuContext) -> CuResult =
                *cuda_lib.get(b"cuCtxDestroy_v2\0").map_err(sym_err)?;
            let cu_ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult =
                *cuda_lib.get(b"cuCtxSetCurrent\0").map_err(sym_err)?;
            let cu_mod_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult =
                *cuda_lib.get(b"cuModuleLoadData\0").map_err(sym_err)?;
            let cu_mod_unload: unsafe extern "C" fn(CuModule) -> CuResult =
                *cuda_lib.get(b"cuModuleUnload\0").map_err(sym_err)?;
            let cu_mod_get_fn: unsafe extern "C" fn(
                *mut CuFunction,
                CuModule,
                *const c_char,
            ) -> CuResult = *cuda_lib.get(b"cuModuleGetFunction\0").map_err(sym_err)?;
            let cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult =
                *cuda_lib.get(b"cuMemAlloc_v2\0").map_err(sym_err)?;
            let cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult =
                *cuda_lib.get(b"cuMemFree_v2\0").map_err(sym_err)?;
            let cu_memcpy_htod: unsafe extern "C" fn(
                CuDevicePtr,
                *const c_void,
                usize,
            ) -> CuResult = *cuda_lib.get(b"cuMemcpyHtoD_v2\0").map_err(sym_err)?;
            let cu_memcpy_dtoh: unsafe extern "C" fn(
                *mut c_void,
                CuDevicePtr,
                usize,
            ) -> CuResult = *cuda_lib.get(b"cuMemcpyDtoH_v2\0").map_err(sym_err)?;
            let cu_memcpy_dtod: unsafe extern "C" fn(
                CuDevicePtr,
                CuDevicePtr,
                usize,
            ) -> CuResult = *cuda_lib.get(b"cuMemcpyDtoD_v2\0").map_err(sym_err)?;
            let cu_memset_d8: unsafe extern "C" fn(CuDevicePtr, c_uchar, usize) -> CuResult =
                *cuda_lib.get(b"cuMemsetD8_v2\0").map_err(sym_err)?;
            let cu_launch_kernel = *cuda_lib.get(b"cuLaunchKernel\0").map_err(sym_err)?;
            let cu_ctx_sync: unsafe extern "C" fn() -> CuResult =
                *cuda_lib.get(b"cuCtxSynchronize\0").map_err(sym_err)?;

            if cu_init(0) != 0 {
                return Err(MobilityError::new(
                    ErrorCode::CudaDriverUnavailable,
                    "cuInit failed",
                ));
            }
            let mut count: c_int = 0;
            check_cu(cu_dev_count(&mut count), "cuDeviceGetCount")?;
            if count <= 0 || device_ordinal < 0 || device_ordinal >= count {
                return Err(MobilityError::new(
                    ErrorCode::NoCapableGpu,
                    format!("requested device {device_ordinal} with {count} visible GPUs"),
                ));
            }

            let mut dev: CuDevice = 0;
            check_cu(cu_dev_get(&mut dev, device_ordinal), "cuDeviceGet")?;
            let mut major = 0;
            let mut minor = 0;
            let mut sms = 0;
            let mut shmem = 0;
            check_cu(
                cu_dev_attr(
                    &mut major,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    dev,
                ),
                "compute_major",
            )?;
            check_cu(
                cu_dev_attr(
                    &mut minor,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    dev,
                ),
                "compute_minor",
            )?;
            check_cu(
                cu_dev_attr(&mut sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev),
                "multiprocessor_count",
            )?;
            check_cu(
                cu_dev_attr(
                    &mut shmem,
                    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                    dev,
                ),
                "max_shared_mem",
            )?;
            if major < 7 {
                return Err(MobilityError::new(
                    ErrorCode::NoCapableGpu,
                    format!("SM {major}.{minor} below minimum binary64 target SM 7.0"),
                ));
            }

            let props = HardwareProperties {
                device_ordinal,
                compute_major: major,
                compute_minor: minor,
                multiprocessor_count: sms,
                max_shared_mem_per_block: shmem,
            };

            let ptx = compile_nvrtc(&nvrtc_lib, major, minor)?;

            let mut ctx: CuContext = ptr::null_mut();
            check_cu(cu_ctx_create(&mut ctx, 0, dev), "cuCtxCreate")?;

            // Wrap context and module immediately in RAII `CudaContextInner` so any subsequent
            // load or symbol lookup failure unloads `module` and destroys `ctx` deterministically.
            let mut inner_box = CudaContextInner {
                _cuda_lib: cuda_lib,
                _nvrtc_lib: nvrtc_lib,
                ctx,
                module: ptr::null_mut(),
                cu_ctx_destroy,
                cu_ctx_set_current,
                cu_module_unload: cu_mod_unload,
                cu_mem_alloc,
                cu_mem_free,
                cu_memcpy_htod,
                cu_memcpy_dtoh,
                cu_memcpy_dtod,
                cu_memset_d8,
                cu_launch_kernel,
                cu_ctx_sync,
                dtoh_count: AtomicU64::new(0),
            };

            let mut module: CuModule = ptr::null_mut();
            check_cu(
                cu_mod_load_data(&mut module, ptx.as_ptr().cast::<c_void>()),
                "cuModuleLoadData",
            )?;
            inner_box.module = module;

            let inner = Arc::new(inner_box);

            let get_fn = |name: &str| -> Result<CuFunction> {
                let c_name = CString::new(name)
                    .map_err(|e| MobilityError::new(ErrorCode::InvalidParameter, e.to_string()))?;
                let mut f: CuFunction = ptr::null_mut();
                check_cu(cu_mod_get_fn(&mut f, module, c_name.as_ptr()), name)?;
                Ok(f)
            };

            let fn_kinematics = get_fn("kinematics_csr_f64")?;
            let fn_gyration = get_fn("gyration_csr_f64")?;
            let fn_simplify = get_fn("simplify_csr_f64")?;
            let fn_count_kept = get_fn("count_kept_per_traj_csr")?;
            let fn_exclusive_scan = get_fn("exclusive_scan_i64")?;
            let fn_scatter_kept = get_fn("scatter_kept_csr_f64")?;
            let fn_entropy = get_fn(skmob_gpu::FN_LEMPEL_ZIV_ENTROPY)?;
            let fn_radiation = get_fn(skmob_gpu::FN_RADIATION_FLOWS_TILED)?;
            let fn_gravity = get_fn(skmob_gpu::FN_GRAVITY_FLOWS_TILED)?;
            let fn_epr = get_fn(skmob_gpu::FN_EPR_PHILOX_SIMULATE)?;
            let fn_hmm_candidates = get_fn(mapmatch_gpu::FN_HMM_CANDIDATES_EMISSION)?;
            let fn_hmm_grid_candidates = get_fn(spatial_grid_gpu::FN_HMM_CANDIDATES_GRID_EMISSION)?;
            let fn_viterbi_decode = get_fn(mapmatch_gpu::FN_VITERBI_DECODE_CSR)?;
            let fn_k_gyration = get_fn(skmob_ext_gpu::FN_K_GYRATION_CSR)?;
            let fn_home_and_max_dist = get_fn(skmob_ext_gpu::FN_HOME_AND_MAX_DIST_CSR)?;
            let fn_sinkhorn_row = get_fn(skmob_ext_gpu::FN_SINKHORN_GRAVITY_ROW_STEP)?;
            let fn_sinkhorn_col = get_fn(skmob_ext_gpu::FN_SINKHORN_GRAVITY_COL_STEP)?;
            let fn_sinkhorn_emit = get_fn(skmob_ext_gpu::FN_SINKHORN_GRAVITY_EMIT)?;
            let fn_clean_speed_outliers = get_fn(kalman_ptrail_gpu::FN_CLEAN_SPEED_OUTLIERS)?;
            let fn_kalman_rts = get_fn(kalman_ptrail_gpu::FN_KALMAN_RTS_CV)?;
            let fn_ptrail_features = get_fn(kalman_ptrail_gpu::FN_PTRAIL_FEATURES)?;
            let staypoints_launcher = StaypointsKernelLauncher::from_module(module, cu_mod_get_fn)?;
            let trackintel_launcher = TrackintelKernelLauncher::from_module(module, cu_mod_get_fn)?;

            Ok(Self {
                inner,
                fn_kinematics,
                fn_gyration,
                fn_simplify,
                fn_count_kept,
                fn_exclusive_scan,
                fn_scatter_kept,
                fn_entropy,
                fn_radiation,
                fn_gravity,
                fn_epr,
                fn_hmm_candidates,
                fn_hmm_grid_candidates,
                fn_viterbi_decode,
                fn_k_gyration,
                fn_home_and_max_dist,
                fn_sinkhorn_row,
                fn_sinkhorn_col,
                fn_sinkhorn_emit,
                fn_clean_speed_outliers,
                fn_kalman_rts,
                fn_ptrail_features,
                staypoints_launcher,
                trackintel_launcher,
                props,
            })
        }
    }

    pub(crate) fn bind_current(&self) -> Result<()> {
        unsafe { check_cu((self.inner.cu_ctx_set_current)(self.inner.ctx), "cuCtxSetCurrent") }
    }

    pub(crate) fn memcpy_dtoh_raw(
        &self,
        dst: *mut c_void,
        src: CuDevicePtr,
        bytes: usize,
    ) -> Result<()> {
        self.bind_current()?;
        unsafe {
            check_cu((self.inner.cu_memcpy_dtoh)(dst, src, bytes), "cuMemcpyDtoH")?;
        }
        self.inner.dtoh_count.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    pub(crate) fn driver_fns(&self) -> CudaDriverFns {
        CudaDriverFns {
            cu_mem_alloc: self.inner.cu_mem_alloc,
            cu_mem_free: self.inner.cu_mem_free,
            cu_memcpy_htod: self.inner.cu_memcpy_htod,
            cu_memcpy_dtoh: self.inner.cu_memcpy_dtoh,
            cu_launch_kernel: self.inner.cu_launch_kernel,
            cu_ctx_sync: self.inner.cu_ctx_sync,
        }
    }

    /// Total number of device-to-host (`cuMemcpyDtoH_v2`) transfers executed on this context.
    #[inline]
    pub fn dtoh_transfer_count(&self) -> u64 {
        self.inner.dtoh_count.load(Ordering::Relaxed)
    }

    /// Alias for [`Self::dtoh_transfer_count`]: total `cuMemcpyDtoH_v2` transfers on this context.
    #[inline]
    pub fn dtoh_count(&self) -> u64 {
        self.dtoh_transfer_count()
    }

    /// Reset this context's `cuMemcpyDtoH_v2` transfer counter to zero.
    #[inline]
    pub fn reset_dtoh_count(&self) {
        self.inner.dtoh_count.store(0, Ordering::Relaxed);
    }

    /// Execute `gyration_csr_f64` on a device-resident buffer without host roundtrips.
    pub fn radius_of_gyration_device(
        &self,
        buf: &DeviceTrajectoryBuffer,
    ) -> Result<DeviceBuffer<f64>> {
        buf.radius_of_gyration_device(self)
    }

    /// Execute `kalman_rts_cv_csr_f64` on a device-resident buffer with zero `cuMemcpyDtoH`.
    pub fn smooth_kalman_rts_device(
        &self,
        buf: &DeviceTrajectoryBuffer,
        measurement_sigma_m: f64,
        process_accel_sigma_mps2: f64,
    ) -> Result<DeviceTrajectoryBuffer> {
        buf.smooth_kalman_rts_device(self, measurement_sigma_m, process_accel_sigma_mps2)
    }

    /// Execute `ptrail_features_csr_f64` on a device-resident buffer with zero `cuMemcpyDtoH`.
    pub fn ptrail_features_device(
        &self,
        buf: &DeviceTrajectoryBuffer,
    ) -> Result<DevicePtrailResult> {
        buf.ptrail_features_device(self)
    }

    /// Execute `clean_speed_outliers_csr_f64` keep-mask kernel on a device-resident buffer with zero `cuMemcpyDtoH`.
    pub fn clean_speed_outliers_mask_device(
        &self,
        buf: &DeviceTrajectoryBuffer,
        max_speed_mps: f64,
    ) -> Result<DeviceBuffer<u8>> {
        buf.clean_speed_outliers_mask_device(self, max_speed_mps)
    }

    /// Execute `clean_speed_outliers_csr_f64` and compact kept vertices in VRAM with zero `cuMemcpyDtoH`.
    pub fn clean_speed_outliers_device(
        &self,
        buf: &DeviceTrajectoryBuffer,
        max_speed_mps: f64,
    ) -> Result<DeviceTrajectoryBuffer> {
        buf.clean_speed_outliers_device(self, max_speed_mps)
    }

    /// Execute `simplify_csr_f64` keep-mask kernel on a device-resident buffer with zero `cuMemcpyDtoH`.
    pub fn simplify_mask_device(
        &self,
        buf: &DeviceTrajectoryBuffer,
        tolerance_m: f64,
        method: SimplifyMethod,
    ) -> Result<DeviceBuffer<u8>> {
        buf.simplify_mask_device(self, tolerance_m, method)
    }

    /// Execute `gyration_csr_f64` on the GPU.
    pub fn radius_of_gyration_m(&self, buf: &TrajectoryBuffer) -> Result<Vec<f64>> {
        let m = buf.num_trajectories();
        if m == 0 {
            return Ok(Vec::new());
        }
        let m_i32 = check_i32_len(m, "num_trajectories")?;
        let mode_i32 = skmob_gpu::coord_mode_code(buf.coord_mode());

        let d_off = DeviceBuffer::upload(self, buf.traj_offsets())?;
        let d_x = DeviceBuffer::upload(self, buf.x())?;
        let d_y = DeviceBuffer::upload(self, buf.y())?;
        let d_out = DeviceBuffer::<f64>::alloc_uninit(self, m)?;

        let mut p_m = m_i32;
        let mut p_mode = mode_i32;
        let mut p_off = d_off.as_device_ptr();
        let mut p_x = d_x.as_device_ptr();
        let mut p_y = d_y.as_device_ptr();
        let mut p_out = d_out.as_device_ptr();
        let mut params: [*mut c_void; 6] = [
            &mut p_m as *mut _ as *mut c_void,
            &mut p_mode as *mut _ as *mut c_void,
            &mut p_off as *mut _ as *mut c_void,
            &mut p_x as *mut _ as *mut c_void,
            &mut p_y as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
        ];
        let block = self.props.block_threads(m);
        let grid = (m as u32).div_ceil(block).max(1);
        unsafe {
            check_cu(
                (self.inner.cu_launch_kernel)(
                    self.fn_gyration,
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
                "cuLaunchKernel(gyration_csr_f64)",
            )?;
            check_cu((self.inner.cu_ctx_sync)(), "cuCtxSynchronize(gyration_csr_f64)")?;
        }
        d_out.download(self)
    }

    /// Execute `kinematics_csr_f64` on a device-resident buffer without host roundtrips.
    pub fn compute_kinematics_device(
        &self,
        buf: &DeviceTrajectoryBuffer,
    ) -> Result<DeviceKinematicsResult> {
        buf.compute_kinematics_device(self)
    }

    /// Execute `kinematics_csr_f64` (including GPU `accel_mps2`) on the GPU.
    pub fn compute_kinematics(&self, buf: &TrajectoryBuffer) -> Result<KinematicsResult> {
        if buf.num_trajectories() == 0 {
            return Ok(KinematicsResult {
                step_dist_m: vec![],
                dt_s: vec![],
                speed_mps: vec![],
                accel_mps2: vec![],
                bearing_deg: vec![],
                total_length_m: vec![],
                duration_s: vec![],
            });
        }
        let d_buf = DeviceTrajectoryBuffer::upload(self, buf)?;
        let d_kin = d_buf.compute_kinematics_device(self)?;
        d_kin.download(self)
    }

    /// Execute `simplify_csr_f64` and device compaction without host roundtrips.
    pub fn simplify_device(
        &self,
        buf: &DeviceTrajectoryBuffer,
        tolerance_m: f64,
        method: SimplifyMethod,
    ) -> Result<DeviceTrajectoryBuffer> {
        buf.simplify_device(self, tolerance_m, method)
    }

    /// Execute `simplify_csr_f64` (Douglas-Peucker or TDTR) on the GPU, returning the keep mask.
    pub fn simplify_trajectories(
        &self,
        buf: &TrajectoryBuffer,
        tolerance_m: f64,
        method: SimplifyMethod,
    ) -> Result<Vec<bool>> {
        validate_simplify_tolerance(tolerance_m)?;
        let m = buf.num_trajectories();
        let n = buf.num_points();
        if m == 0 || n == 0 {
            return Ok(vec![]);
        }
        let m_i32 = check_i32_len(m, "num_trajectories")?;
        let mode_i32 = skmob_gpu::coord_mode_code(buf.coord_mode());
        let method_code: c_int = match method {
            SimplifyMethod::DouglasPeucker => 0,
            SimplifyMethod::TopDownTimeRatio => 1,
        };

        let d_off = DeviceBuffer::upload(self, buf.traj_offsets())?;
        let d_x = DeviceBuffer::upload(self, buf.x())?;
        let d_y = DeviceBuffer::upload(self, buf.y())?;
        let d_t = DeviceBuffer::upload(self, buf.t_ns())?;
        let d_mask = DeviceBuffer::<u8>::alloc_zeroed(self, n)?;

        let mut p_m = m_i32;
        let mut p_mode = mode_i32;
        let mut p_meth = method_code;
        let mut p_tol = tolerance_m;
        let mut p_off = d_off.as_device_ptr();
        let mut p_x = d_x.as_device_ptr();
        let mut p_y = d_y.as_device_ptr();
        let mut p_t = d_t.as_device_ptr();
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
        let block = self.props.block_threads(m);
        let grid = (m as u32).div_ceil(block).max(1);
        unsafe {
            check_cu(
                (self.inner.cu_launch_kernel)(
                    self.fn_simplify,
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
            check_cu((self.inner.cu_ctx_sync)(), "cuCtxSynchronize(simplify_csr_f64)")?;
        }

        let raw_mask = d_mask.download(self)?;
        Ok(raw_mask.into_iter().map(|b| b != 0).collect())
    }

    /// Execute two-pass length-bucketed GPU stay-point extraction (`max_gap_ns` disabled).
    pub fn detect_staypoints(
        &self,
        buf: &TrajectoryBuffer,
        dist_threshold_m: f64,
        min_duration_ns: i64,
        include_last: bool,
    ) -> Result<Vec<StayPoint>> {
        self.detect_staypoints_with_gap(buf, dist_threshold_m, min_duration_ns, None, include_last)
    }

    /// Execute two-pass length-bucketed GPU stay-point extraction with optional `max_gap_ns` reset.
    pub fn detect_staypoints_with_gap(
        &self,
        buf: &TrajectoryBuffer,
        dist_threshold_m: f64,
        min_duration_ns: i64,
        max_gap_ns: Option<i64>,
        include_last: bool,
    ) -> Result<Vec<StayPoint>> {
        self.bind_current()?;
        let driver = self.driver_fns();
        self.staypoints_launcher.detect_staypoints_with_gap(
            &driver,
            self.props.multiprocessor_count,
            buf,
            dist_threshold_m,
            min_duration_ns,
            max_gap_ns,
            include_last,
        )
    }

    /// Compute random, uncorrelated, and Lempel-Ziv real location entropies (in bits) on the GPU.
    pub fn location_entropies(
        &self,
        seq_offsets: &[i64],
        loc_ids: &[i64],
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let num_seqs = skmob_gpu::validate_entropy_inputs(seq_offsets, loc_ids)?;
        if num_seqs == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        if loc_ids.is_empty() {
            return Ok((
                vec![0.0; num_seqs],
                vec![0.0; num_seqs],
                vec![0.0; num_seqs],
            ));
        }

        self.bind_current()?;
        let cfg = skmob_gpu::entropy_launch_config(&self.props, num_seqs)?;
        let d_off = DeviceBuffer::upload(self, seq_offsets)?;
        let d_locs = DeviceBuffer::upload(self, loc_ids)?;
        let d_rand = DeviceBuffer::<f64>::alloc_uninit(self, num_seqs)?;
        let d_unc = DeviceBuffer::<f64>::alloc_uninit(self, num_seqs)?;
        let d_real = DeviceBuffer::<f64>::alloc_uninit(self, num_seqs)?;

        let mut args = EntropyKernelArgs {
            num_seqs: num_seqs as c_int,
            seq_offsets: d_off.as_device_ptr(),
            loc_ids: d_locs.as_device_ptr(),
            out_random_entropy: d_rand.as_device_ptr(),
            out_uncorrelated_entropy: d_unc.as_device_ptr(),
            out_real_entropy: d_real.as_device_ptr(),
        };
        let mut params = args.as_kernel_params();

        unsafe {
            check_cu(
                (self.inner.cu_launch_kernel)(
                    self.fn_entropy,
                    cfg.grid_dim_x,
                    1,
                    1,
                    cfg.block_dim_x,
                    1,
                    1,
                    cfg.shared_mem_bytes,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(lempel_ziv_entropy_csr_f64)",
            )?;
            check_cu(
                (self.inner.cu_ctx_sync)(),
                "cuCtxSynchronize(lempel_ziv_entropy_csr_f64)",
            )?;
        }

        Ok((
            d_rand.download(self)?,
            d_unc.download(self)?,
            d_real.download(self)?,
        ))
    }

    /// Compute collective Radiation migration flows on GPU in `O(L)` global memory with overflow retry.
    pub fn radiation_flows(
        &self,
        mode: CoordMode,
        tile_x: &[f64],
        tile_y: &[f64],
        relevance: &[f64],
        outflows: &[f64],
        min_flow: f64,
    ) -> Result<Vec<(usize, usize, f64)>> {
        let total_mass =
            skmob_gpu::validate_radiation_inputs(tile_x, tile_y, relevance, outflows)?;
        let l = tile_x.len();
        let cap = skmob_gpu::initial_flow_edge_capacity(l, outflows);
        if cap == 0 {
            return Ok(Vec::new());
        }

        self.bind_current()?;
        let cfg = skmob_gpu::radiation_launch_config(&self.props, l)?;
        let d_tx = DeviceBuffer::upload(self, tile_x)?;
        let d_ty = DeviceBuffer::upload(self, tile_y)?;
        let d_rel = DeviceBuffer::upload(self, relevance)?;
        let d_out = DeviceBuffer::upload(self, outflows)?;

        type FlowPassColumns = (Vec<c_int>, Vec<c_int>, Vec<f64>);
        let run_pass = |edge_cap: usize| -> Result<(usize, Option<FlowPassColumns>)> {
            let max_edges = i64::try_from(edge_cap).map_err(|_| {
                MobilityError::new(ErrorCode::DeviceMemoryExhausted, "edge capacity overflow")
            })?;
            let d_src = DeviceBuffer::<c_int>::alloc_uninit(self, edge_cap)?;
            let d_dst = DeviceBuffer::<c_int>::alloc_uninit(self, edge_cap)?;
            let d_flow = DeviceBuffer::<f64>::alloc_uninit(self, edge_cap)?;
            let d_cnt = DeviceBuffer::<u64>::alloc_zeroed(self, 1)?;

            let mut args = RadiationKernelArgs {
                num_tiles: l as c_int,
                mode: skmob_gpu::coord_mode_code(mode),
                shmem_cap: cfg.tile_capacity,
                total_mass,
                min_flow,
                tile_x: d_tx.as_device_ptr(),
                tile_y: d_ty.as_device_ptr(),
                relevance: d_rel.as_device_ptr(),
                outflows: d_out.as_device_ptr(),
                max_out_edges: max_edges,
                out_src: d_src.as_device_ptr(),
                out_dst: d_dst.as_device_ptr(),
                out_flow: d_flow.as_device_ptr(),
                out_edge_count: d_cnt.as_device_ptr(),
            };
            let mut params = args.as_kernel_params();

            unsafe {
                check_cu(
                    (self.inner.cu_launch_kernel)(
                        self.fn_radiation,
                        cfg.grid_dim_x,
                        1,
                        1,
                        cfg.block_dim_x,
                        1,
                        1,
                        cfg.shared_mem_bytes,
                        ptr::null_mut(),
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel(radiation_flows_tiled_f64)",
                )?;
                check_cu(
                    (self.inner.cu_ctx_sync)(),
                    "cuCtxSynchronize(radiation_flows_tiled_f64)",
                )?;
            }

            let raw_cnt = d_cnt.download(self)?[0];
            let actual = usize::try_from(raw_cnt).map_err(|_| {
                MobilityError::new(
                    ErrorCode::DeviceMemoryExhausted,
                    "radiation edge count overflows usize",
                )
            })?;
            if actual > edge_cap {
                return Ok((actual, None));
            }
            Ok((
                actual,
                Some((
                    d_src.download_prefix(self, actual)?,
                    d_dst.download_prefix(self, actual)?,
                    d_flow.download_prefix(self, actual)?,
                )),
            ))
        };

        let (needed, first_try) = run_pass(cap)?;
        let (srcs, dsts, flows) = match first_try {
            Some(cols) => cols,
            None => {
                let (_, second_try) = run_pass(needed)?;
                second_try.ok_or_else(|| {
                    MobilityError::new(
                        ErrorCode::CudaRuntimeFailure,
                        "radiation flow retry exceeded exact edge count",
                    )
                })?
            }
        };

        let mut edges: Vec<(usize, usize, f64)> = srcs
            .into_iter()
            .zip(dsts)
            .zip(flows)
            .map(|((s, d), f)| (s as usize, d as usize, f))
            .collect();
        edges.sort_unstable_by_key(|&(s, d, _)| (s, d));
        Ok(edges)
    }

    /// Compute singly-constrained Gravity flows on GPU in `O(L)` global memory with overflow retry.
    #[allow(clippy::too_many_arguments)]
    pub fn gravity_flows_singly_constrained(
        &self,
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
        skmob_gpu::validate_gravity_inputs(tile_x, tile_y, relevance, outflows)?;
        let l = tile_x.len();
        let cap = skmob_gpu::initial_flow_edge_capacity(l, outflows);
        if cap == 0 {
            return Ok(Vec::new());
        }

        self.bind_current()?;
        let cfg = skmob_gpu::gravity_launch_config(&self.props, l)?;
        let d_tx = DeviceBuffer::upload(self, tile_x)?;
        let d_ty = DeviceBuffer::upload(self, tile_y)?;
        let d_rel = DeviceBuffer::upload(self, relevance)?;
        let d_out = DeviceBuffer::upload(self, outflows)?;

        type FlowPassColumns = (Vec<c_int>, Vec<c_int>, Vec<f64>);
        let run_pass = |edge_cap: usize| -> Result<(usize, Option<FlowPassColumns>)> {
            let max_edges = i64::try_from(edge_cap).map_err(|_| {
                MobilityError::new(ErrorCode::DeviceMemoryExhausted, "edge capacity overflow")
            })?;
            let d_src = DeviceBuffer::<c_int>::alloc_uninit(self, edge_cap)?;
            let d_dst = DeviceBuffer::<c_int>::alloc_uninit(self, edge_cap)?;
            let d_flow = DeviceBuffer::<f64>::alloc_uninit(self, edge_cap)?;
            let d_cnt = DeviceBuffer::<u64>::alloc_zeroed(self, 1)?;

            let mut args = GravityKernelArgs {
                num_tiles: l as c_int,
                mode: skmob_gpu::coord_mode_code(mode),
                tile_cap: cfg.tile_capacity,
                power_law: c_int::from(power_law),
                dest_exp,
                deterrence_beta,
                min_flow,
                tile_x: d_tx.as_device_ptr(),
                tile_y: d_ty.as_device_ptr(),
                relevance: d_rel.as_device_ptr(),
                outflows: d_out.as_device_ptr(),
                max_out_edges: max_edges,
                out_src: d_src.as_device_ptr(),
                out_dst: d_dst.as_device_ptr(),
                out_flow: d_flow.as_device_ptr(),
                out_edge_count: d_cnt.as_device_ptr(),
            };
            let mut params = args.as_kernel_params();

            unsafe {
                check_cu(
                    (self.inner.cu_launch_kernel)(
                        self.fn_gravity,
                        cfg.grid_dim_x,
                        1,
                        1,
                        cfg.block_dim_x,
                        1,
                        1,
                        cfg.shared_mem_bytes,
                        ptr::null_mut(),
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel(gravity_flows_tiled_f64)",
                )?;
                check_cu(
                    (self.inner.cu_ctx_sync)(),
                    "cuCtxSynchronize(gravity_flows_tiled_f64)",
                )?;
            }

            let raw_cnt = d_cnt.download(self)?[0];
            let actual = usize::try_from(raw_cnt).map_err(|_| {
                MobilityError::new(
                    ErrorCode::DeviceMemoryExhausted,
                    "gravity edge count overflows usize",
                )
            })?;
            if actual > edge_cap {
                return Ok((actual, None));
            }
            Ok((
                actual,
                Some((
                    d_src.download_prefix(self, actual)?,
                    d_dst.download_prefix(self, actual)?,
                    d_flow.download_prefix(self, actual)?,
                )),
            ))
        };

        let (needed, first_try) = run_pass(cap)?;
        let (srcs, dsts, flows) = match first_try {
            Some(cols) => cols,
            None => {
                let (_, second_try) = run_pass(needed)?;
                second_try.ok_or_else(|| {
                    MobilityError::new(
                        ErrorCode::CudaRuntimeFailure,
                        "gravity flow retry exceeded exact edge count",
                    )
                })?
            }
        };

        let mut edges: Vec<(usize, usize, f64)> = srcs
            .into_iter()
            .zip(dsts)
            .zip(flows)
            .map(|((s, d), f)| (s as usize, d as usize, f))
            .collect();
        edges.sort_unstable_by_key(|&(s, d, _)| (s, d));
        Ok(edges)
    }

    /// Synthesize `num_agents` Density-EPR trajectories on GPU using stateless Philox-4x32-10 streams.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_epr_trajectories(
        &self,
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
        let dev_cfg = EprDeviceConfig::from(params);
        skmob_gpu::validate_epr_inputs(
            mode, tile_x, tile_y, relevance, num_agents, t_start_ns, t_end_ns, &dev_cfg,
        )?;
        if num_agents == 0 {
            return TrajectoryBuffer::new(vec![0], vec![], vec![], vec![], Some(vec![]), mode);
        }

        self.bind_current()?;
        let l = tile_x.len();
        let count_cfg = skmob_gpu::epr_launch_config(&self.props, num_agents, l, false)?;
        let write_cfg = skmob_gpu::epr_launch_config(&self.props, num_agents, l, true)?;

        let d_tx = DeviceBuffer::upload(self, tile_x)?;
        let d_ty = DeviceBuffer::upload(self, tile_y)?;
        let d_rel = DeviceBuffer::upload(self, relevance)?;
        let d_counts = DeviceBuffer::<i64>::alloc_uninit(self, num_agents)?;

        let mut count_args = EprKernelArgs::from_config(
            num_agents,
            l,
            mode,
            count_cfg.tile_capacity,
            false,
            0,
            seed,
            t_start_ns,
            t_end_ns,
            &dev_cfg,
            d_tx.as_device_ptr(),
            d_ty.as_device_ptr(),
            d_rel.as_device_ptr(),
            0,
            d_counts.as_device_ptr(),
            0,
            0,
            0,
            0,
        );
        count_args.validate()?;
        let mut count_params = count_args.as_kernel_params();

        unsafe {
            check_cu(
                (self.inner.cu_launch_kernel)(
                    self.fn_epr,
                    count_cfg.grid_dim_x,
                    1,
                    1,
                    count_cfg.block_dim_x,
                    1,
                    1,
                    count_cfg.shared_mem_bytes,
                    ptr::null_mut(),
                    count_params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(epr_philox_simulate_f64:count)",
            )?;
            check_cu(
                (self.inner.cu_ctx_sync)(),
                "cuCtxSynchronize(epr_philox_simulate_f64:count)",
            )?;
        }

        let counts = d_counts.download(self)?;
        drop(d_counts);

        let offsets = skmob_gpu::csr_offsets_from_counts(&counts)?;
        let total_pts = usize::try_from(*offsets.last().unwrap()).map_err(|_| {
            MobilityError::new(
                ErrorCode::DeviceMemoryExhausted,
                "EPR total point count overflows usize",
            )
        })?;

        let d_offsets = DeviceBuffer::upload(self, &offsets)?;
        let d_out_x = DeviceBuffer::<f64>::alloc_uninit(self, total_pts)?;
        let d_out_y = DeviceBuffer::<f64>::alloc_uninit(self, total_pts)?;
        let d_out_t = DeviceBuffer::<i64>::alloc_uninit(self, total_pts)?;
        // Always allocate non-null history workspace so arbitrary tile counts (> 64) track full visitation history.
        let d_out_tile_idx = DeviceBuffer::<c_int>::alloc_uninit(self, total_pts.max(1))?;

        let mut write_args = EprKernelArgs::from_config(
            num_agents,
            l,
            mode,
            write_cfg.tile_capacity,
            true,
            0,
            seed,
            t_start_ns,
            t_end_ns,
            &dev_cfg,
            d_tx.as_device_ptr(),
            d_ty.as_device_ptr(),
            d_rel.as_device_ptr(),
            d_offsets.as_device_ptr(),
            0,
            d_out_x.as_device_ptr(),
            d_out_y.as_device_ptr(),
            d_out_t.as_device_ptr(),
            d_out_tile_idx.as_device_ptr(),
        );
        write_args.validate()?;
        let mut write_params = write_args.as_kernel_params();

        unsafe {
            check_cu(
                (self.inner.cu_launch_kernel)(
                    self.fn_epr,
                    write_cfg.grid_dim_x,
                    1,
                    1,
                    write_cfg.block_dim_x,
                    1,
                    1,
                    write_cfg.shared_mem_bytes,
                    ptr::null_mut(),
                    write_params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(epr_philox_simulate_f64:write)",
            )?;
            check_cu(
                (self.inner.cu_ctx_sync)(),
                "cuCtxSynchronize(epr_philox_simulate_f64:write)",
            )?;
        }

        let out_x = d_out_x.download(self)?;
        let out_y = d_out_y.download(self)?;
        let out_t = d_out_t.download(self)?;
        let traj_ids: Vec<i64> = (0..num_agents as i64).collect();
        TrajectoryBuffer::new(offsets, out_x, out_y, out_t, Some(traj_ids), mode)
    }

    /// Map-match batched CSR trajectories onto `net` on GPU via `hmm_candidates_emission_f64` and `viterbi_decode_csr_f64`.
    pub fn map_match_trajectories(
        &self,
        buf: &TrajectoryBuffer,
        net: &RoadNetworkCsr,
        cfg: &MapMatchConfig,
    ) -> Result<MapMatchResult> {
        let workspace_len = mapmatch_gpu::validate_map_match_inputs(buf, net, cfg)?;
        let m = buf.num_trajectories();
        let n = buf.num_points();
        if m == 0 {
            return Ok(MapMatchResult {
                traj_offsets: buf.traj_offsets().to_vec(),
                matched_edge_ids: Vec::new(),
                snapped_x: Vec::new(),
                snapped_y: Vec::new(),
                log_likelihood: Vec::new(),
                broken_transitions: Vec::new(),
            });
        }
        if n == 0 {
            return Ok(MapMatchResult {
                traj_offsets: buf.traj_offsets().to_vec(),
                matched_edge_ids: Vec::new(),
                snapped_x: Vec::new(),
                snapped_y: Vec::new(),
                log_likelihood: vec![0.0; m],
                broken_transitions: vec![0; m],
            });
        }

        self.bind_current()?;
        let mode = buf.coord_mode();
        let num_edges = net.num_edges();
        let cand_launch = mapmatch_gpu::candidates_launch_config(&self.props, n)?;
        let vit_launch = mapmatch_gpu::viterbi_launch_config(&self.props, m)?;

        let d_traj_offsets = DeviceBuffer::upload(self, buf.traj_offsets())?;
        let d_ping_x = DeviceBuffer::upload(self, buf.x())?;
        let d_ping_y = DeviceBuffer::upload(self, buf.y())?;

        let d_edge_x1 = DeviceBuffer::upload(self, net.x1())?;
        let d_edge_y1 = DeviceBuffer::upload(self, net.y1())?;
        let d_edge_x2 = DeviceBuffer::upload(self, net.x2())?;
        let d_edge_y2 = DeviceBuffer::upload(self, net.y2())?;
        let d_edge_len_m = DeviceBuffer::upload(self, net.edge_length_m())?;
        let d_node_offsets = DeviceBuffer::upload(self, net.node_offsets())?;
        let d_csr_targets = DeviceBuffer::upload(self, net.csr_targets())?;
        let d_csr_weights_m = DeviceBuffer::upload(self, net.csr_weights_m())?;
        let d_edge_source = DeviceBuffer::upload(self, net.edge_source())?;
        let d_edge_target = DeviceBuffer::upload(self, net.edge_target())?;

        let d_cand_count = DeviceBuffer::<c_int>::alloc_uninit(self, n)?;
        let d_cand_edge = DeviceBuffer::<c_int>::alloc_uninit(self, workspace_len)?;
        let d_cand_offset_m = DeviceBuffer::<f64>::alloc_uninit(self, workspace_len)?;
        let d_cand_snap_x = DeviceBuffer::<f64>::alloc_uninit(self, workspace_len)?;
        let d_cand_snap_y = DeviceBuffer::<f64>::alloc_uninit(self, workspace_len)?;
        let d_cand_log_emission = DeviceBuffer::<f64>::alloc_uninit(self, workspace_len)?;
        let d_backptr = DeviceBuffer::<c_int>::alloc_uninit(self, workspace_len)?;

        let d_out_edges = DeviceBuffer::<i64>::alloc_uninit(self, n)?;
        let d_out_sx = DeviceBuffer::<f64>::alloc_uninit(self, n)?;
        let d_out_sy = DeviceBuffer::<f64>::alloc_uninit(self, n)?;
        let d_out_ll = DeviceBuffer::<f64>::alloc_uninit(self, m)?;
        let d_out_broken = DeviceBuffer::<u32>::alloc_uninit(self, m)?;

        let mut cand_args = CandidatesKernelArgs::from_buffers(
            n,
            num_edges,
            mode,
            cfg,
            d_ping_x.as_device_ptr(),
            d_ping_y.as_device_ptr(),
            d_edge_x1.as_device_ptr(),
            d_edge_y1.as_device_ptr(),
            d_edge_x2.as_device_ptr(),
            d_edge_y2.as_device_ptr(),
            d_edge_len_m.as_device_ptr(),
            d_cand_count.as_device_ptr(),
            d_cand_edge.as_device_ptr(),
            d_cand_offset_m.as_device_ptr(),
            d_cand_snap_x.as_device_ptr(),
            d_cand_snap_y.as_device_ptr(),
            d_cand_log_emission.as_device_ptr(),
        );
        cand_args.validate()?;
        let mut cand_params = cand_args.as_kernel_params();

        let mut vit_args = ViterbiKernelArgs::from_buffers(
            m,
            mode,
            cfg,
            d_traj_offsets.as_device_ptr(),
            d_ping_x.as_device_ptr(),
            d_ping_y.as_device_ptr(),
            d_node_offsets.as_device_ptr(),
            d_csr_targets.as_device_ptr(),
            d_csr_weights_m.as_device_ptr(),
            d_edge_source.as_device_ptr(),
            d_edge_target.as_device_ptr(),
            d_edge_len_m.as_device_ptr(),
            d_cand_count.as_device_ptr(),
            d_cand_edge.as_device_ptr(),
            d_cand_offset_m.as_device_ptr(),
            d_cand_snap_x.as_device_ptr(),
            d_cand_snap_y.as_device_ptr(),
            d_cand_log_emission.as_device_ptr(),
            d_backptr.as_device_ptr(),
            d_out_edges.as_device_ptr(),
            d_out_sx.as_device_ptr(),
            d_out_sy.as_device_ptr(),
            d_out_ll.as_device_ptr(),
            d_out_broken.as_device_ptr(),
        );
        vit_args.validate()?;
        let mut vit_params = vit_args.as_kernel_params();

        unsafe {
            check_cu(
                (self.inner.cu_launch_kernel)(
                    self.fn_hmm_candidates,
                    cand_launch.grid_dim_x,
                    1,
                    1,
                    cand_launch.block_dim_x,
                    1,
                    1,
                    cand_launch.shared_mem_bytes,
                    ptr::null_mut(),
                    cand_params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(hmm_candidates_emission_f64)",
            )?;
            check_cu(
                (self.inner.cu_launch_kernel)(
                    self.fn_viterbi_decode,
                    vit_launch.grid_dim_x,
                    1,
                    1,
                    vit_launch.block_dim_x,
                    1,
                    1,
                    vit_launch.shared_mem_bytes,
                    ptr::null_mut(),
                    vit_params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(viterbi_decode_csr_f64)",
            )?;
            check_cu(
                (self.inner.cu_ctx_sync)(),
                "cuCtxSynchronize(map_match_trajectories)",
            )?;
        }

        let matched_edge_ids = d_out_edges.download(self)?;
        let snapped_x = d_out_sx.download(self)?;
        let snapped_y = d_out_sy.download(self)?;
        let log_likelihood = d_out_ll.download(self)?;
        let broken_transitions = d_out_broken.download(self)?;

        Ok(MapMatchResult {
            traj_offsets: buf.traj_offsets().to_vec(),
            matched_edge_ids,
            snapped_x,
            snapped_y,
            log_likelihood,
            broken_transitions,
        })
    }

    /// Map-match batched CSR trajectories onto `net` on GPU using a pre-uploaded `DeviceRoadSpatialGrid`.
    pub fn map_match_trajectories_device_grid(
        &self,
        buf: &TrajectoryBuffer,
        net: &RoadNetworkCsr,
        d_grid: &DeviceRoadSpatialGrid,
        cfg: &MapMatchConfig,
    ) -> Result<MapMatchResult> {
        let workspace_len = mapmatch_gpu::validate_map_match_inputs(buf, net, cfg)?;
        if d_grid.coord_mode() != net.coord_mode() || d_grid.num_edges() != net.num_edges() {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "DeviceRoadSpatialGrid does not match RoadNetworkCsr mode or edge count",
            ));
        }
        if d_grid.fallback_full_scan() {
            return self.map_match_trajectories(buf, net, cfg);
        }
        let m = buf.num_trajectories();
        let n = buf.num_points();
        if m == 0 {
            return Ok(MapMatchResult {
                traj_offsets: buf.traj_offsets().to_vec(),
                matched_edge_ids: Vec::new(),
                snapped_x: Vec::new(),
                snapped_y: Vec::new(),
                log_likelihood: Vec::new(),
                broken_transitions: Vec::new(),
            });
        }
        if n == 0 {
            return Ok(MapMatchResult {
                traj_offsets: buf.traj_offsets().to_vec(),
                matched_edge_ids: Vec::new(),
                snapped_x: Vec::new(),
                snapped_y: Vec::new(),
                log_likelihood: vec![0.0; m],
                broken_transitions: vec![0; m],
            });
        }

        self.bind_current()?;
        let mode = buf.coord_mode();
        let cand_launch = spatial_grid_gpu::grid_candidates_launch_config(&self.props, n)?;
        let vit_launch = mapmatch_gpu::viterbi_launch_config(&self.props, m)?;

        let d_traj_offsets = DeviceBuffer::upload(self, buf.traj_offsets())?;
        let d_ping_x = DeviceBuffer::upload(self, buf.x())?;
        let d_ping_y = DeviceBuffer::upload(self, buf.y())?;

        let d_edge_x1 = DeviceBuffer::upload(self, net.x1())?;
        let d_edge_y1 = DeviceBuffer::upload(self, net.y1())?;
        let d_edge_x2 = DeviceBuffer::upload(self, net.x2())?;
        let d_edge_y2 = DeviceBuffer::upload(self, net.y2())?;
        let d_edge_len_m = DeviceBuffer::upload(self, net.edge_length_m())?;
        let d_node_offsets = DeviceBuffer::upload(self, net.node_offsets())?;
        let d_csr_targets = DeviceBuffer::upload(self, net.csr_targets())?;
        let d_csr_weights_m = DeviceBuffer::upload(self, net.csr_weights_m())?;
        let d_edge_source = DeviceBuffer::upload(self, net.edge_source())?;
        let d_edge_target = DeviceBuffer::upload(self, net.edge_target())?;

        let d_cand_count = DeviceBuffer::<c_int>::alloc_uninit(self, n)?;
        let d_cand_edge = DeviceBuffer::<c_int>::alloc_uninit(self, workspace_len)?;
        let d_cand_offset_m = DeviceBuffer::<f64>::alloc_uninit(self, workspace_len)?;
        let d_cand_snap_x = DeviceBuffer::<f64>::alloc_uninit(self, workspace_len)?;
        let d_cand_snap_y = DeviceBuffer::<f64>::alloc_uninit(self, workspace_len)?;
        let d_cand_log_emission = DeviceBuffer::<f64>::alloc_uninit(self, workspace_len)?;
        let d_backptr = DeviceBuffer::<c_int>::alloc_uninit(self, workspace_len)?;

        let d_out_edges = DeviceBuffer::<i64>::alloc_uninit(self, n)?;
        let d_out_sx = DeviceBuffer::<f64>::alloc_uninit(self, n)?;
        let d_out_sy = DeviceBuffer::<f64>::alloc_uninit(self, n)?;
        let d_out_ll = DeviceBuffer::<f64>::alloc_uninit(self, m)?;
        let d_out_broken = DeviceBuffer::<u32>::alloc_uninit(self, m)?;

        let mut cand_args = GridCandidatesKernelArgs::from_device_grid(
            n,
            cfg,
            d_grid,
            d_ping_x.as_device_ptr(),
            d_ping_y.as_device_ptr(),
            d_edge_x1.as_device_ptr(),
            d_edge_y1.as_device_ptr(),
            d_edge_x2.as_device_ptr(),
            d_edge_y2.as_device_ptr(),
            d_edge_len_m.as_device_ptr(),
            d_cand_count.as_device_ptr(),
            d_cand_edge.as_device_ptr(),
            d_cand_offset_m.as_device_ptr(),
            d_cand_snap_x.as_device_ptr(),
            d_cand_snap_y.as_device_ptr(),
            d_cand_log_emission.as_device_ptr(),
        );
        cand_args.validate()?;
        let mut cand_params = cand_args.as_kernel_params();

        let mut vit_args = ViterbiKernelArgs::from_buffers(
            m,
            mode,
            cfg,
            d_traj_offsets.as_device_ptr(),
            d_ping_x.as_device_ptr(),
            d_ping_y.as_device_ptr(),
            d_node_offsets.as_device_ptr(),
            d_csr_targets.as_device_ptr(),
            d_csr_weights_m.as_device_ptr(),
            d_edge_source.as_device_ptr(),
            d_edge_target.as_device_ptr(),
            d_edge_len_m.as_device_ptr(),
            d_cand_count.as_device_ptr(),
            d_cand_edge.as_device_ptr(),
            d_cand_offset_m.as_device_ptr(),
            d_cand_snap_x.as_device_ptr(),
            d_cand_snap_y.as_device_ptr(),
            d_cand_log_emission.as_device_ptr(),
            d_backptr.as_device_ptr(),
            d_out_edges.as_device_ptr(),
            d_out_sx.as_device_ptr(),
            d_out_sy.as_device_ptr(),
            d_out_ll.as_device_ptr(),
            d_out_broken.as_device_ptr(),
        );
        vit_args.validate()?;
        let mut vit_params = vit_args.as_kernel_params();

        unsafe {
            check_cu(
                (self.inner.cu_launch_kernel)(
                    self.fn_hmm_grid_candidates,
                    cand_launch.grid_dim_x,
                    1,
                    1,
                    cand_launch.block_dim_x,
                    1,
                    1,
                    cand_launch.shared_mem_bytes,
                    ptr::null_mut(),
                    cand_params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(hmm_candidates_grid_emission_f64)",
            )?;
            check_cu(
                (self.inner.cu_launch_kernel)(
                    self.fn_viterbi_decode,
                    vit_launch.grid_dim_x,
                    1,
                    1,
                    vit_launch.block_dim_x,
                    1,
                    1,
                    vit_launch.shared_mem_bytes,
                    ptr::null_mut(),
                    vit_params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(viterbi_decode_csr_f64)",
            )?;
            check_cu(
                (self.inner.cu_ctx_sync)(),
                "cuCtxSynchronize(map_match_trajectories_indexed)",
            )?;
        }

        Ok(MapMatchResult {
            traj_offsets: buf.traj_offsets().to_vec(),
            matched_edge_ids: d_out_edges.download(self)?,
            snapped_x: d_out_sx.download(self)?,
            snapped_y: d_out_sy.download(self)?,
            log_likelihood: d_out_ll.download(self)?,
            broken_transitions: d_out_broken.download(self)?,
        })
    }

    /// Map-match batched CSR trajectories onto `net` on GPU using a 2D CSR `RoadSpatialGridCsr` index.
    pub fn map_match_trajectories_indexed(
        &self,
        buf: &TrajectoryBuffer,
        net: &RoadNetworkCsr,
        grid: &RoadSpatialGridCsr,
        cfg: &MapMatchConfig,
    ) -> Result<MapMatchResult> {
        let _ = spatial_grid_gpu::validate_grid_map_match_inputs(buf, net, grid, cfg)?;
        if grid.fallback_full_scan() {
            return self.map_match_trajectories(buf, net, cfg);
        }
        let d_grid = DeviceRoadSpatialGrid::upload(self, net, grid)?;
        self.map_match_trajectories_device_grid(buf, net, &d_grid, cfg)
    }

    /// Cluster stay-points into canonical Trackintel `Locations` on GPU via 3-stage tiled DBSCAN.
    pub fn cluster_staypoints_dbscan(
        &self,
        mode: CoordMode,
        staypoints: &[StayPoint],
        epsilon_m: f64,
        min_samples: usize,
    ) -> Result<(Vec<i64>, Vec<LocationCluster>)> {
        self.bind_current()?;
        let driver = self.driver_fns();
        unsafe {
            self.trackintel_launcher.cluster_staypoints_dbscan(
                &driver,
                &self.props,
                mode,
                staypoints,
                epsilon_m,
                min_samples,
            )
        }
    }

    /// Compute $k$-radius of gyration in metres per trajectory on the GPU (`k_gyration_csr_f64`).
    pub fn k_radius_of_gyration_m(
        &self,
        mode: CoordMode,
        traj_offsets: &[i64],
        x: &[f64],
        y: &[f64],
        loc_ids: &[i64],
        k: usize,
    ) -> Result<Vec<f64>> {
        let m = skmob_ext_gpu::validate_k_gyration_inputs(mode, traj_offsets, x, y, loc_ids, k)?;
        if m == 0 {
            return Ok(Vec::new());
        }
        if x.is_empty() {
            return Ok(vec![0.0; m]);
        }

        self.bind_current()?;
        let launch = skmob_ext_gpu::k_gyration_launch_config(&self.props, m)?;
        let d_off = DeviceBuffer::upload(self, traj_offsets)?;
        let d_x = DeviceBuffer::upload(self, x)?;
        let d_y = DeviceBuffer::upload(self, y)?;
        let d_locs = DeviceBuffer::upload(self, loc_ids)?;
        let d_out = DeviceBuffer::<f64>::alloc_uninit(self, m)?;

        let mut args = KGyrationKernelArgs::from_buffers(
            m,
            mode,
            k,
            d_off.as_device_ptr(),
            d_x.as_device_ptr(),
            d_y.as_device_ptr(),
            d_locs.as_device_ptr(),
            d_out.as_device_ptr(),
        );
        args.validate()?;
        let mut params = args.as_kernel_params();

        unsafe {
            check_cu(
                (self.inner.cu_launch_kernel)(
                    self.fn_k_gyration,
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
                "cuLaunchKernel(k_gyration_csr_f64)",
            )?;
            check_cu(
                (self.inner.cu_ctx_sync)(),
                "cuCtxSynchronize(k_gyration_csr_f64)",
            )?;
        }

        d_out.download(self)
    }

    /// Identify nighttime home location `(loc_id, mean_x, mean_y)` per trajectory on the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn home_locations(
        &self,
        traj_offsets: &[i64],
        x: &[f64],
        y: &[f64],
        t_ns: &[i64],
        loc_ids: &[i64],
        start_night_hour: u8,
        end_night_hour: u8,
    ) -> Result<Vec<(i64, f64, f64)>> {
        let m = skmob_ext_gpu::validate_home_and_max_dist_inputs(
            CoordMode::PlanarMetres,
            traj_offsets,
            x,
            y,
            t_ns,
            loc_ids,
            start_night_hour,
            end_night_hour,
        )?;
        if m == 0 {
            return Ok(Vec::new());
        }
        if x.is_empty() {
            return Ok(vec![(-1_i64, f64::NAN, f64::NAN); m]);
        }

        self.bind_current()?;
        let launch = skmob_ext_gpu::home_and_max_dist_launch_config(&self.props, m)?;
        let d_off = DeviceBuffer::upload(self, traj_offsets)?;
        let d_x = DeviceBuffer::upload(self, x)?;
        let d_y = DeviceBuffer::upload(self, y)?;
        let d_t = DeviceBuffer::upload(self, t_ns)?;
        let d_locs = DeviceBuffer::upload(self, loc_ids)?;
        let d_hid = DeviceBuffer::<i64>::alloc_uninit(self, m)?;
        let d_hx = DeviceBuffer::<f64>::alloc_uninit(self, m)?;
        let d_hy = DeviceBuffer::<f64>::alloc_uninit(self, m)?;

        let mut args = HomeAndMaxDistKernelArgs::from_buffers(
            m,
            CoordMode::PlanarMetres,
            start_night_hour,
            end_night_hour,
            d_off.as_device_ptr(),
            d_x.as_device_ptr(),
            d_y.as_device_ptr(),
            d_t.as_device_ptr(),
            d_locs.as_device_ptr(),
            d_hid.as_device_ptr(),
            d_hx.as_device_ptr(),
            d_hy.as_device_ptr(),
            0,
        );
        args.validate()?;
        let mut params = args.as_kernel_params();

        unsafe {
            check_cu(
                (self.inner.cu_launch_kernel)(
                    self.fn_home_and_max_dist,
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
                "cuLaunchKernel(home_and_max_dist_csr_f64:home)",
            )?;
            check_cu(
                (self.inner.cu_ctx_sync)(),
                "cuCtxSynchronize(home_and_max_dist_csr_f64:home)",
            )?;
        }

        let hids = d_hid.download(self)?;
        let hxs = d_hx.download(self)?;
        let hys = d_hy.download(self)?;
        Ok(hids
            .into_iter()
            .zip(hxs)
            .zip(hys)
            .map(|((id, hx), hy)| (id, hx, hy))
            .collect())
    }

    /// Compute maximum distance from nighttime home in metres per trajectory on the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn max_distance_from_home_m(
        &self,
        mode: CoordMode,
        traj_offsets: &[i64],
        x: &[f64],
        y: &[f64],
        t_ns: &[i64],
        loc_ids: &[i64],
        start_night_hour: u8,
        end_night_hour: u8,
    ) -> Result<Vec<f64>> {
        let m = skmob_ext_gpu::validate_home_and_max_dist_inputs(
            mode,
            traj_offsets,
            x,
            y,
            t_ns,
            loc_ids,
            start_night_hour,
            end_night_hour,
        )?;
        if m == 0 {
            return Ok(Vec::new());
        }
        if x.is_empty() {
            return Ok(vec![0.0; m]);
        }

        self.bind_current()?;
        let launch = skmob_ext_gpu::home_and_max_dist_launch_config(&self.props, m)?;
        let d_off = DeviceBuffer::upload(self, traj_offsets)?;
        let d_x = DeviceBuffer::upload(self, x)?;
        let d_y = DeviceBuffer::upload(self, y)?;
        let d_t = DeviceBuffer::upload(self, t_ns)?;
        let d_locs = DeviceBuffer::upload(self, loc_ids)?;
        let d_max_d = DeviceBuffer::<f64>::alloc_uninit(self, m)?;

        let mut args = HomeAndMaxDistKernelArgs::from_buffers(
            m,
            mode,
            start_night_hour,
            end_night_hour,
            d_off.as_device_ptr(),
            d_x.as_device_ptr(),
            d_y.as_device_ptr(),
            d_t.as_device_ptr(),
            d_locs.as_device_ptr(),
            0,
            0,
            0,
            d_max_d.as_device_ptr(),
        );
        args.validate()?;
        let mut params = args.as_kernel_params();

        unsafe {
            check_cu(
                (self.inner.cu_launch_kernel)(
                    self.fn_home_and_max_dist,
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
                "cuLaunchKernel(home_and_max_dist_csr_f64:max_dist)",
            )?;
            check_cu(
                (self.inner.cu_ctx_sync)(),
                "cuCtxSynchronize(home_and_max_dist_csr_f64:max_dist)",
            )?;
        }

        d_max_d.download(self)
    }

    /// Solve doubly-constrained Sinkhorn-Knopp Gravity flows on GPU in `O(L)` global memory.
    #[allow(clippy::too_many_arguments)]
    pub fn gravity_flows_doubly_constrained(
        &self,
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
        let _ = skmob_ext_gpu::validate_sinkhorn_gravity_inputs(
            mode,
            tile_x,
            tile_y,
            outflows,
            inflows,
            deterrence_beta,
            max_iters,
            tol,
            min_flow,
        )?;
        let l = tile_x.len();
        let cap = skmob_ext_gpu::sinkhorn_initial_edge_capacity(l, outflows, inflows);
        if cap == 0 {
            return Ok(Vec::new());
        }

        self.bind_current()?;
        let cfg = skmob_ext_gpu::sinkhorn_gravity_launch_config(&self.props, l)?;
        let b_init: Vec<f64> = inflows
            .iter()
            .map(|&dj| if dj > 0.0 { 1.0 } else { 0.0 })
            .collect();

        let d_tx = DeviceBuffer::upload(self, tile_x)?;
        let d_ty = DeviceBuffer::upload(self, tile_y)?;
        let d_out = DeviceBuffer::upload(self, outflows)?;
        let d_in = DeviceBuffer::upload(self, inflows)?;
        let mut d_a = DeviceBuffer::<f64>::alloc_zeroed(self, l)?;
        let mut d_a_next = DeviceBuffer::<f64>::alloc_zeroed(self, l)?;
        let d_b = DeviceBuffer::upload(self, &b_init)?;

        let launch_row = |b_ptr: CuDevicePtr, out_a_ptr: CuDevicePtr| -> Result<()> {
            let mut row_args = SinkhornRowStepKernelArgs::from_buffers(
                l,
                mode,
                cfg.tile_capacity,
                power_law,
                deterrence_beta,
                d_tx.as_device_ptr(),
                d_ty.as_device_ptr(),
                d_out.as_device_ptr(),
                d_in.as_device_ptr(),
                b_ptr,
                out_a_ptr,
            );
            row_args.validate()?;
            let mut row_params = row_args.as_kernel_params();
            unsafe {
                check_cu(
                    (self.inner.cu_launch_kernel)(
                        self.fn_sinkhorn_row,
                        cfg.grid_dim_x,
                        1,
                        1,
                        cfg.block_dim_x,
                        1,
                        1,
                        cfg.shared_mem_bytes,
                        ptr::null_mut(),
                        row_params.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel(sinkhorn_gravity_row_step_f64)",
                )?;
                check_cu(
                    (self.inner.cu_ctx_sync)(),
                    "cuCtxSynchronize(sinkhorn_gravity_row_step_f64)",
                )
            }
        };

        let launch_col = |a_ptr: CuDevicePtr, out_b_ptr: CuDevicePtr| -> Result<()> {
            let mut col_args = SinkhornColStepKernelArgs::from_buffers(
                l,
                mode,
                cfg.tile_capacity,
                power_law,
                deterrence_beta,
                d_tx.as_device_ptr(),
                d_ty.as_device_ptr(),
                d_out.as_device_ptr(),
                d_in.as_device_ptr(),
                a_ptr,
                out_b_ptr,
            );
            col_args.validate()?;
            let mut col_params = col_args.as_kernel_params();
            unsafe {
                check_cu(
                    (self.inner.cu_launch_kernel)(
                        self.fn_sinkhorn_col,
                        cfg.grid_dim_x,
                        1,
                        1,
                        cfg.block_dim_x,
                        1,
                        1,
                        cfg.shared_mem_bytes,
                        ptr::null_mut(),
                        col_params.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel(sinkhorn_gravity_col_step_f64)",
                )?;
                check_cu(
                    (self.inner.cu_ctx_sync)(),
                    "cuCtxSynchronize(sinkhorn_gravity_col_step_f64)",
                )
            }
        };

        launch_row(d_b.as_device_ptr(), d_a.as_device_ptr())?;
        let mut a_prev = d_a.download(self)?;
        for i in 0..l {
            if outflows[i] > 0.0 && (!a_prev[i].is_finite() || a_prev[i] <= 0.0) {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    format!("origin tile {i} has zero reachable destination deterrence weight"),
                ));
            }
        }
        launch_col(d_a.as_device_ptr(), d_b.as_device_ptr())?;
        let b_check = d_b.download(self)?;
        for j in 0..l {
            if inflows[j] > 0.0 && (!b_check[j].is_finite() || b_check[j] <= 0.0) {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    format!("destination tile {j} has zero reachable origin deterrence weight"),
                ));
            }
        }

        for _ in 1..max_iters {
            launch_row(d_b.as_device_ptr(), d_a_next.as_device_ptr())?;
            let a_next = d_a_next.download(self)?;
            let mut max_row_rel_err = 0.0_f64;
            for i in 0..l {
                if outflows[i] > 0.0 {
                    if !a_next[i].is_finite() || a_next[i] <= 0.0 {
                        return Err(MobilityError::new(
                            ErrorCode::InvalidParameter,
                            format!("Sinkhorn row denominator degenerated at tile {i}"),
                        ));
                    }
                    let rel = ((a_prev[i] / a_next[i]) - 1.0).abs();
                    if rel > max_row_rel_err {
                        max_row_rel_err = rel;
                    }
                }
            }
            if max_row_rel_err <= tol {
                break;
            }
            std::mem::swap(&mut d_a, &mut d_a_next);
            a_prev = a_next;
            launch_col(d_a.as_device_ptr(), d_b.as_device_ptr())?;
            let b_cur = d_b.download(self)?;
            for j in 0..l {
                if inflows[j] > 0.0 && (!b_cur[j].is_finite() || b_cur[j] <= 0.0) {
                    return Err(MobilityError::new(
                        ErrorCode::InvalidParameter,
                        format!("Sinkhorn column denominator degenerated at tile {j}"),
                    ));
                }
            }
        }

        type FlowPassColumns = (Vec<c_int>, Vec<c_int>, Vec<f64>);
        let run_emit = |edge_cap: usize| -> Result<(usize, Option<FlowPassColumns>)> {
            let max_edges = i64::try_from(edge_cap).map_err(|_| {
                MobilityError::new(ErrorCode::DeviceMemoryExhausted, "edge capacity overflow")
            })?;
            let d_src = DeviceBuffer::<c_int>::alloc_uninit(self, edge_cap)?;
            let d_dst = DeviceBuffer::<c_int>::alloc_uninit(self, edge_cap)?;
            let d_flow = DeviceBuffer::<f64>::alloc_uninit(self, edge_cap)?;
            let d_cnt = DeviceBuffer::<u64>::alloc_zeroed(self, 1)?;

            let mut emit_args = SinkhornEmitKernelArgs::from_buffers(
                l,
                mode,
                cfg.tile_capacity,
                power_law,
                deterrence_beta,
                min_flow,
                d_tx.as_device_ptr(),
                d_ty.as_device_ptr(),
                d_out.as_device_ptr(),
                d_in.as_device_ptr(),
                d_a.as_device_ptr(),
                d_b.as_device_ptr(),
                max_edges,
                d_src.as_device_ptr(),
                d_dst.as_device_ptr(),
                d_flow.as_device_ptr(),
                d_cnt.as_device_ptr(),
            );
            emit_args.validate()?;
            let mut emit_params = emit_args.as_kernel_params();

            unsafe {
                check_cu(
                    (self.inner.cu_launch_kernel)(
                        self.fn_sinkhorn_emit,
                        cfg.grid_dim_x,
                        1,
                        1,
                        cfg.block_dim_x,
                        1,
                        1,
                        cfg.shared_mem_bytes,
                        ptr::null_mut(),
                        emit_params.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel(sinkhorn_gravity_emit_f64)",
                )?;
                check_cu(
                    (self.inner.cu_ctx_sync)(),
                    "cuCtxSynchronize(sinkhorn_gravity_emit_f64)",
                )?;
            }

            let raw_cnt = d_cnt.download(self)?[0];
            let actual = usize::try_from(raw_cnt).map_err(|_| {
                MobilityError::new(
                    ErrorCode::DeviceMemoryExhausted,
                    "Sinkhorn gravity edge count overflows usize",
                )
            })?;
            if actual > edge_cap {
                return Ok((actual, None));
            }
            Ok((
                actual,
                Some((
                    d_src.download_prefix(self, actual)?,
                    d_dst.download_prefix(self, actual)?,
                    d_flow.download_prefix(self, actual)?,
                )),
            ))
        };

        let (needed, first_try) = run_emit(cap)?;
        let (srcs, dsts, flows) = match first_try {
            Some(cols) => cols,
            None => {
                let (_, second_try) = run_emit(needed)?;
                second_try.ok_or_else(|| {
                    MobilityError::new(
                        ErrorCode::CudaRuntimeFailure,
                        "Sinkhorn gravity emit retry exceeded exact edge count",
                    )
                })?
            }
        };

        let mut edges: Vec<(usize, usize, f64)> = srcs
            .into_iter()
            .zip(dsts)
            .zip(flows)
            .map(|((s, d), f)| (s as usize, d as usize, f))
            .collect();
        edges.sort_unstable_by_key(|&(s, d, _)| (s, d));
        Ok(edges)
    }

    /// Filter GPS speed-teleport outliers on GPU (`clean_speed_outliers_csr_f64`), returning `(cleaned_buffer, keep_mask)`.
    pub fn clean_speed_outliers(
        &self,
        buf: &TrajectoryBuffer,
        max_speed_mps: f64,
    ) -> Result<(TrajectoryBuffer, Vec<bool>)> {
        kalman_ptrail_gpu::validate_clean_speed_outliers_inputs(buf, max_speed_mps)?;
        let m = buf.num_trajectories();
        let n = buf.num_points();
        if m == 0 || n == 0 {
            let empty_buf = TrajectoryBuffer::new(
                buf.traj_offsets().to_vec(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Some(buf.traj_ids().to_vec()),
                buf.coord_mode(),
            )?;
            return Ok((empty_buf, Vec::new()));
        }

        self.bind_current()?;
        let launch = kalman_ptrail_gpu::clean_speed_outliers_launch_config(&self.props, m)?;
        let d_off = DeviceBuffer::upload(self, buf.traj_offsets())?;
        let d_x = DeviceBuffer::upload(self, buf.x())?;
        let d_y = DeviceBuffer::upload(self, buf.y())?;
        let d_t = DeviceBuffer::upload(self, buf.t_ns())?;
        let d_mask = DeviceBuffer::<u8>::alloc_zeroed(self, n)?;

        let mut args = CleanSpeedOutliersKernelArgs::from_buffers(
            m,
            buf.coord_mode(),
            max_speed_mps,
            d_off.as_device_ptr(),
            d_x.as_device_ptr(),
            d_y.as_device_ptr(),
            d_t.as_device_ptr(),
            d_mask.as_device_ptr(),
        );
        args.validate()?;
        let mut params = args.as_kernel_params();

        unsafe {
            check_cu(
                (self.inner.cu_launch_kernel)(
                    self.fn_clean_speed_outliers,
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
                (self.inner.cu_ctx_sync)(),
                "cuCtxSynchronize(clean_speed_outliers_csr_f64)",
            )?;
        }

        let mask: Vec<bool> = d_mask.download(self)?.into_iter().map(|b| b != 0).collect();
        let kept_total = mask.iter().filter(|&&k| k).count();
        let mut offsets = Vec::with_capacity(m + 1);
        offsets.push(0_i64);
        let mut sx = Vec::with_capacity(kept_total);
        let mut sy = Vec::with_capacity(kept_total);
        let mut st = Vec::with_capacity(kept_total);
        let src_x = buf.x();
        let src_y = buf.y();
        let src_t = buf.t_ns();
        let src_off = buf.traj_offsets();
        for ti in 0..m {
            let s = src_off[ti] as usize;
            let e = src_off[ti + 1] as usize;
            for p in s..e {
                if mask[p] {
                    sx.push(src_x[p]);
                    sy.push(src_y[p]);
                    st.push(src_t[p]);
                }
            }
            offsets.push(sx.len() as i64);
        }
        let cleaned = TrajectoryBuffer::new(
            offsets,
            sx,
            sy,
            st,
            Some(buf.traj_ids().to_vec()),
            buf.coord_mode(),
        )?;
        Ok((cleaned, mask))
    }

    /// Smooth trajectories on GPU via constant-velocity Kalman Filter + Rauch-Tung-Striebel backward pass (`kalman_rts_cv_csr_f64`).
    pub fn smooth_kalman_rts(
        &self,
        buf: &TrajectoryBuffer,
        measurement_sigma_m: f64,
        process_accel_sigma_mps2: f64,
    ) -> Result<TrajectoryBuffer> {
        let n = kalman_ptrail_gpu::validate_kalman_rts_inputs(
            buf,
            measurement_sigma_m,
            process_accel_sigma_mps2,
        )?;
        let m = buf.num_trajectories();
        if m == 0 || n == 0 {
            return TrajectoryBuffer::new(
                buf.traj_offsets().to_vec(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Some(buf.traj_ids().to_vec()),
                buf.coord_mode(),
            );
        }

        self.bind_current()?;
        let launch = kalman_ptrail_gpu::kalman_rts_launch_config(&self.props, m)?;
        let d_off = DeviceBuffer::upload(self, buf.traj_offsets())?;
        let d_x = DeviceBuffer::upload(self, buf.x())?;
        let d_y = DeviceBuffer::upload(self, buf.y())?;
        let d_t = DeviceBuffer::upload(self, buf.t_ns())?;

        let d_ws_x = DeviceBuffer::<f64>::alloc_uninit(self, n)?;
        let d_ws_vx = DeviceBuffer::<f64>::alloc_uninit(self, n)?;
        let d_ws_y = DeviceBuffer::<f64>::alloc_uninit(self, n)?;
        let d_ws_vy = DeviceBuffer::<f64>::alloc_uninit(self, n)?;
        let d_ws_p00 = DeviceBuffer::<f64>::alloc_uninit(self, n)?;
        let d_ws_p01 = DeviceBuffer::<f64>::alloc_uninit(self, n)?;
        let d_ws_p11 = DeviceBuffer::<f64>::alloc_uninit(self, n)?;
        let d_out_x = DeviceBuffer::<f64>::alloc_uninit(self, n)?;
        let d_out_y = DeviceBuffer::<f64>::alloc_uninit(self, n)?;

        let mut args = KalmanRtsKernelArgs::from_buffers(
            m,
            buf.coord_mode(),
            measurement_sigma_m,
            process_accel_sigma_mps2,
            d_off.as_device_ptr(),
            d_x.as_device_ptr(),
            d_y.as_device_ptr(),
            d_t.as_device_ptr(),
            d_ws_x.as_device_ptr(),
            d_ws_vx.as_device_ptr(),
            d_ws_y.as_device_ptr(),
            d_ws_vy.as_device_ptr(),
            d_ws_p00.as_device_ptr(),
            d_ws_p01.as_device_ptr(),
            d_ws_p11.as_device_ptr(),
            d_out_x.as_device_ptr(),
            d_out_y.as_device_ptr(),
        );
        args.validate()?;
        let mut params = args.as_kernel_params();

        unsafe {
            check_cu(
                (self.inner.cu_launch_kernel)(
                    self.fn_kalman_rts,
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
                (self.inner.cu_ctx_sync)(),
                "cuCtxSynchronize(kalman_rts_cv_csr_f64)",
            )?;
        }

        let out_x = d_out_x.download(self)?;
        let out_y = d_out_y.download(self)?;
        TrajectoryBuffer::new(
            buf.traj_offsets().to_vec(),
            out_x,
            out_y,
            buf.t_ns().to_vec(),
            Some(buf.traj_ids().to_vec()),
            buf.coord_mode(),
        )
    }

    /// Compute PTRAIL higher-order kinematic features on GPU (`ptrail_features_csr_f64`).
    pub fn compute_ptrail_features(&self, buf: &TrajectoryBuffer) -> Result<PtrailFeatures> {
        kalman_ptrail_gpu::validate_ptrail_features_inputs(buf)?;
        let m = buf.num_trajectories();
        let n = buf.num_points();
        if m == 0 {
            return Ok(PtrailFeatures {
                jerk_mps3: Vec::new(),
                turn_angle_deg: Vec::new(),
                bearing_rate_dps: Vec::new(),
                straightness_index: Vec::new(),
            });
        }
        if n == 0 {
            return Ok(PtrailFeatures {
                jerk_mps3: Vec::new(),
                turn_angle_deg: Vec::new(),
                bearing_rate_dps: Vec::new(),
                straightness_index: vec![0.0; m],
            });
        }

        self.bind_current()?;
        let launch = kalman_ptrail_gpu::ptrail_features_launch_config(&self.props, m)?;
        let d_off = DeviceBuffer::upload(self, buf.traj_offsets())?;
        let d_x = DeviceBuffer::upload(self, buf.x())?;
        let d_y = DeviceBuffer::upload(self, buf.y())?;
        let d_t = DeviceBuffer::upload(self, buf.t_ns())?;
        let d_jerk = DeviceBuffer::<f64>::alloc_uninit(self, n)?;
        let d_turn = DeviceBuffer::<f64>::alloc_uninit(self, n)?;
        let d_brate = DeviceBuffer::<f64>::alloc_uninit(self, n)?;
        let d_straight = DeviceBuffer::<f64>::alloc_uninit(self, m)?;

        let mut args = PtrailFeaturesKernelArgs::from_buffers(
            m,
            buf.coord_mode(),
            d_off.as_device_ptr(),
            d_x.as_device_ptr(),
            d_y.as_device_ptr(),
            d_t.as_device_ptr(),
            d_jerk.as_device_ptr(),
            d_turn.as_device_ptr(),
            d_brate.as_device_ptr(),
            d_straight.as_device_ptr(),
        );
        args.validate()?;
        let mut params = args.as_kernel_params();

        unsafe {
            check_cu(
                (self.inner.cu_launch_kernel)(
                    self.fn_ptrail_features,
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
                (self.inner.cu_ctx_sync)(),
                "cuCtxSynchronize(ptrail_features_csr_f64)",
            )?;
        }

        Ok(PtrailFeatures {
            jerk_mps3: d_jerk.download(self)?,
            turn_angle_deg: d_turn.download(self)?,
            bearing_rate_dps: d_brate.download(self)?,
            straightness_index: d_straight.download(self)?,
        })
    }
}

unsafe fn compile_nvrtc(nvrtc: &Library, major: i32, minor: i32) -> Result<CString> {
    let sym_err =
        |e: libloading::Error| MobilityError::new(ErrorCode::NvrtcUnavailable, e.to_string());
    let create_prog: unsafe extern "C" fn(
        *mut NvrtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> NvrtcResult = *nvrtc.get(b"nvrtcCreateProgram\0").map_err(sym_err)?;
    let compile_prog: unsafe extern "C" fn(
        NvrtcProgram,
        c_int,
        *const *const c_char,
    ) -> NvrtcResult = *nvrtc.get(b"nvrtcCompileProgram\0").map_err(sym_err)?;
    let get_log_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult =
        *nvrtc.get(b"nvrtcGetProgramLogSize\0").map_err(sym_err)?;
    let get_log: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult =
        *nvrtc.get(b"nvrtcGetProgramLog\0").map_err(sym_err)?;
    let get_ptx_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult =
        *nvrtc.get(b"nvrtcGetPTXSize\0").map_err(sym_err)?;
    let get_ptx: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult =
        *nvrtc.get(b"nvrtcGetPTX\0").map_err(sym_err)?;
    let destroy_prog: unsafe extern "C" fn(*mut NvrtcProgram) -> NvrtcResult =
        *nvrtc.get(b"nvrtcDestroyProgram\0").map_err(sym_err)?;

    let combined = combined_nvrtc_source();
    let src = CString::new(combined)
        .map_err(|e| MobilityError::new(ErrorCode::CudaCompilationFailed, e.to_string()))?;
    let name = CString::new("mobility_kernels.cu").unwrap();
    let mut prog: NvrtcProgram = ptr::null_mut();
    if create_prog(
        &mut prog,
        src.as_ptr(),
        name.as_ptr(),
        0,
        ptr::null(),
        ptr::null(),
    ) != 0
    {
        return Err(MobilityError::new(
            ErrorCode::CudaCompilationFailed,
            "nvrtcCreateProgram failed",
        ));
    }

    let arch_opt = CString::new(format!("--gpu-architecture=compute_{major}{minor}")).unwrap();
    let opts = [arch_opt.as_ptr()];
    let status = compile_prog(prog, 1, opts.as_ptr());
    if status != 0 {
        let mut log_len = 0usize;
        let _ = get_log_size(prog, &mut log_len);
        let mut log_buf = vec![0_u8; log_len.max(1)];
        let _ = get_log(prog, log_buf.as_mut_ptr().cast::<c_char>());
        let _ = destroy_prog(&mut prog);
        let msg = String::from_utf8_lossy(&log_buf)
            .trim_end_matches('\0')
            .to_string();
        return Err(MobilityError::new(ErrorCode::CudaCompilationFailed, msg));
    }

    let mut ptx_len = 0usize;
    if get_ptx_size(prog, &mut ptx_len) != 0 || ptx_len == 0 {
        let _ = destroy_prog(&mut prog);
        return Err(MobilityError::new(
            ErrorCode::CudaCompilationFailed,
            "nvrtcGetPTXSize failed",
        ));
    }
    let mut ptx_buf = vec![0_u8; ptx_len];
    if get_ptx(prog, ptx_buf.as_mut_ptr().cast::<c_char>()) != 0 {
        let _ = destroy_prog(&mut prog);
        return Err(MobilityError::new(
            ErrorCode::CudaCompilationFailed,
            "nvrtcGetPTX failed",
        ));
    }
    let _ = destroy_prog(&mut prog);
    if ptx_buf.last() == Some(&0) {
        ptx_buf.pop();
    }
    CString::new(ptx_buf)
        .map_err(|e| MobilityError::new(ErrorCode::CudaCompilationFailed, e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cugeo_mobility_core::RefusalClass;

    #[test]
    fn driver_probe_classifies_missing_capability_or_validates_device_properties() {
        match CudaMobilityContext::open(0) {
            Err(err) => {
                assert_eq!(err.refusal_class, RefusalClass::MissingCapability);
                assert!(matches!(
                    err.code,
                    ErrorCode::CudaDriverUnavailable
                        | ErrorCode::NvrtcUnavailable
                        | ErrorCode::NoCapableGpu
                ));
            }
            Ok(ctx) => {
                assert!(ctx.props.compute_major >= 7);
                assert!(ctx.props.multiprocessor_count >= 1);
                assert!(ctx.props.max_shared_mem_per_block > 0);
            }
        }
    }

    #[test]
    fn hardware_properties_block_sizing_scales_with_sm_count() {
        let props = HardwareProperties {
            device_ordinal: 0,
            compute_major: 8,
            compute_minor: 0,
            multiprocessor_count: 80,
            max_shared_mem_per_block: 49_152,
        };
        assert_eq!(props.block_threads(10), 64);
        assert_eq!(props.block_threads(319), 64);
        assert_eq!(props.block_threads(320), 128);
        assert_eq!(props.block_threads(50_000), 128);
    }

    #[test]
    fn combined_nvrtc_source_contains_single_geodesy_authority_and_all_kernels() {
        let combined = combined_nvrtc_source();
        for (line_no, line) in combined.lines().enumerate() {
            assert!(
                !line.trim_start().starts_with("#include"),
                "combined NVRTC source must not contain #include at line {}",
                line_no + 1
            );
        }
        assert_eq!(
            combined.matches("cugeo_mob_vincenty_wgs84_m(").count(),
            2,
            "Vincenty definition and single dispatch call must live solely in kernels.cu"
        );
        for dup in [
            "sp_vincenty_wgs84_m",
            "skmob_vincenty_wgs84_m",
            "mm_vincenty_wgs84_m",
        ] {
            assert!(
                !combined.contains(dup),
                "duplicate Vincenty implementation {dup} must not exist"
            );
        }
        for sym in [
            "kinematics_csr_f64",
            "gyration_csr_f64",
            "simplify_csr_f64",
            "count_kept_per_traj_csr",
            "exclusive_scan_i64",
            "scatter_kept_csr_f64",
            "staypoints_count_csr_f64",
            "staypoints_warp_count_csr_f64",
            "staypoints_emit_csr_f64",
            "staypoints_warp_csr_f64",
            "lempel_ziv_entropy_csr_f64",
            "radiation_flows_tiled_f64",
            "gravity_flows_tiled_f64",
            "epr_philox_simulate_f64",
            "hmm_candidates_emission_f64",
            "hmm_candidates_grid_emission_f64",
            "viterbi_decode_csr_f64",
            "dbscan_core_degree_f64",
            "dbscan_propagate_core_labels_f64",
            "dbscan_assign_border_f64",
            "k_gyration_csr_f64",
            "home_and_max_dist_csr_f64",
            "sinkhorn_gravity_row_step_f64",
            "sinkhorn_gravity_col_step_f64",
            "sinkhorn_gravity_emit_f64",
            "clean_speed_outliers_csr_f64",
            "kalman_rts_cv_csr_f64",
            "ptrail_features_csr_f64",
        ] {
            assert!(
                combined.contains(sym),
                "missing kernel symbol {sym} in combined NVRTC source"
            );
        }
    }

    #[test]
    fn device_trajectory_buffer_borrow_and_arrow_descriptor_round_trip() {
        let desc = DeviceTrajectoryDescriptor::validate(
            0,
            3,
            12,
            0x1000,
            0x2000,
            0x3000,
            0x4000,
            Some(0x5000),
            0,
            CoordMode::Wgs84Ellipsoid,
        )
        .unwrap();
        let borrowed = DeviceTrajectoryBuffer::borrow_from_descriptor(desc).unwrap();
        assert_eq!(borrowed.device_id(), 0);
        assert_eq!(borrowed.num_trajectories(), 3);
        assert_eq!(borrowed.num_points(), 12);
        assert_eq!(borrowed.coord_mode(), CoordMode::Wgs84Ellipsoid);
        assert_eq!(borrowed.to_arrow_device_descriptor(), desc);

        let bad_desc = DeviceTrajectoryDescriptor {
            x_dptr: 0x2003,
            ..desc
        };
        let err = DeviceTrajectoryBuffer::borrow_from_descriptor(bad_desc).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);
        assert_eq!(err.refusal_class, RefusalClass::InvalidInput);
    }

    #[test]
    fn simplify_tolerance_validator_rejects_negative_and_non_finite_values() {
        assert!(validate_simplify_tolerance(0.0).is_ok());
        assert!(validate_simplify_tolerance(12.5).is_ok());
        for bad in [-0.001, -100.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = validate_simplify_tolerance(bad).unwrap_err();
            assert_eq!(err.code, ErrorCode::NonPositiveThreshold);
            assert_eq!(err.refusal_class, RefusalClass::InvalidInput);
        }
    }
}
