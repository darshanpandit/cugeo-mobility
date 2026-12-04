// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host launch sizing, input admission, `cuLaunchKernel` parameter builders, and canonical label
//! relabeling for `trackintel_kernel.cu`.
//!
//! Contract:
//! - Units: `epsilon_m` in metres (`> 0.0`, finite); coordinates follow `CoordMode`
//!   (`0 = PlanarMetres`, `1 = Wgs84Sphere`, `2 = Wgs84Ellipsoid`).
//! - Core threshold: `min_samples >= 1` (inclusive of self).
//! - Launch geometry derives strictly from runtime `HardwareProperties` (`multiprocessor_count`
//!   and `max_shared_mem_per_block`), bounded by `DBSCAN_TILE_SIZE` (`256`).
//! - Canonical relabeling maps non-negative component labels to `0..K` ordered by smallest member
//!   stay-point index and `-1` for noise, matching `cugeo_mobility_core::trackintel::cluster_staypoints_dbscan`.

use crate::staypoints_gpu::{coord_mode_code, CuFunction, CuModule, CuResult, CudaDriverFns};
use crate::{check_cu, CuDevicePtr, DeviceBuffer, HardwareProperties};
use cugeo_mobility_core::trackintel::{
    canonicalize_dbscan_labels as core_canonicalize_dbscan_labels, LocationCluster,
};
use cugeo_mobility_core::{CoordMode, ErrorCode, MobilityError, Result, StayPoint};
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::ptr;

/// Embedded NVRTC CUDA C++ source implementing `dbscan_*_f64` kernels.
pub const TRACKINTEL_KERNEL_SRC: &str = include_str!("trackintel_kernel.cu");

/// Stage-1 inclusive-of-self epsilon-ball degree and core-point initialization kernel symbol.
pub const FN_DBSCAN_CORE_DEGREE: &str = "dbscan_core_degree_f64";

/// Stage-2 synchronous Jacobi core-component minimum-label propagation kernel symbol.
pub const FN_DBSCAN_PROPAGATE_CORE_LABELS: &str = "dbscan_propagate_core_labels_f64";

/// Stage-3 deterministic non-core border-point assignment kernel symbol.
pub const FN_DBSCAN_ASSIGN_BORDER: &str = "dbscan_assign_border_f64";

/// All NVRTC global entry points exported by `trackintel_kernel.cu`.
pub const TRACKINTEL_KERNEL_NAMES: [&str; 3] = [
    FN_DBSCAN_CORE_DEGREE,
    FN_DBSCAN_PROPAGATE_CORE_LABELS,
    FN_DBSCAN_ASSIGN_BORDER,
];

/// Maximum thread-block tile size matching `#define DBSCAN_TILE_SIZE 256` in `trackintel_kernel.cu`.
pub const DBSCAN_TILE_SIZE: u32 = 256;

/// Static shared-memory footprint (`sh_x`, `sh_y`, `sh_label`, `sh_core`) required per block in bytes.
pub const DBSCAN_REQUIRED_SHARED_MEM_BYTES: usize = (DBSCAN_TILE_SIZE as usize) * (8 + 8 + 8 + 1);

/// Grid, block, and dynamic shared-memory byte budget computed from `HardwareProperties`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DbscanLaunchConfig {
    pub grid_dim_x: c_uint,
    pub block_dim_x: c_uint,
    pub shared_mem_bytes: c_uint,
}

fn check_i32_extent(len: usize, label: &str) -> Result<c_int> {
    c_int::try_from(len).map_err(|_| {
        MobilityError::new(
            ErrorCode::DeviceMemoryExhausted,
            format!("{label} count {len} exceeds 32-bit kernel index range"),
        )
    })
}

/// Compute 1-thread-per-staypoint launch geometry for `dbscan_*_f64` kernels from `HardwareProperties`.
pub fn dbscan_launch_config(
    props: &HardwareProperties,
    num_points: usize,
) -> Result<DbscanLaunchConfig> {
    let _ = check_i32_extent(num_points, "num_points")?;
    if props.max_shared_mem_per_block < (DBSCAN_REQUIRED_SHARED_MEM_BYTES as i32) {
        return Err(MobilityError::new(
            ErrorCode::NoCapableGpu,
            format!(
                "device max_shared_mem_per_block ({}) below required {} bytes",
                props.max_shared_mem_per_block, DBSCAN_REQUIRED_SHARED_MEM_BYTES
            ),
        ));
    }
    let sms = props.multiprocessor_count.max(1) as usize;
    let block_dim_x: c_uint = if num_points < sms * 4 {
        64
    } else if num_points < sms * 32 {
        128
    } else {
        DBSCAN_TILE_SIZE
    };
    let grid_dim_x = (num_points as c_uint).div_ceil(block_dim_x).max(1);
    Ok(DbscanLaunchConfig {
        grid_dim_x,
        block_dim_x,
        shared_mem_bytes: 0,
    })
}

/// Validate `epsilon_m` (`> 0.0`, finite) and `min_samples` (`1..=i32::MAX`).
pub fn validate_dbscan_params(epsilon_m: f64, min_samples: usize) -> Result<c_int> {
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
    c_int::try_from(min_samples).map_err(|_| {
        MobilityError::new(
            ErrorCode::InvalidParameter,
            format!("min_samples ({min_samples}) exceeds i32 kernel bound"),
        )
    })
}

/// Validate DBSCAN parameters, 32-bit stay-point count bound, coordinate finiteness, and geodetic domain.
///
/// Returns `(num_points_i32, min_samples_i32)`.
pub fn validate_dbscan_inputs(
    mode: CoordMode,
    staypoints: &[StayPoint],
    epsilon_m: f64,
    min_samples: usize,
) -> Result<(c_int, c_int)> {
    let min_samples_i32 = validate_dbscan_params(epsilon_m, min_samples)?;
    let num_points_i32 = check_i32_extent(staypoints.len(), "staypoints")?;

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

    Ok((num_points_i32, min_samples_i32))
}

/// Owned `cuLaunchKernel` argument block for `dbscan_core_degree_f64`.
#[derive(Debug, Clone, Copy)]
pub struct DbscanDegreeKernelArgs {
    pub num_points: c_int,
    pub mode: c_int,
    pub epsilon_m: f64,
    pub min_samples: c_int,
    pub x: CuDevicePtr,
    pub y: CuDevicePtr,
    pub out_degree: CuDevicePtr,
    pub out_is_core: CuDevicePtr,
    pub out_comp_label: CuDevicePtr,
}

impl DbscanDegreeKernelArgs {
    #[allow(clippy::too_many_arguments)]
    pub fn from_buffers(
        num_points: usize,
        mode: CoordMode,
        epsilon_m: f64,
        min_samples: usize,
        x: CuDevicePtr,
        y: CuDevicePtr,
        out_degree: CuDevicePtr,
        out_is_core: CuDevicePtr,
        out_comp_label: CuDevicePtr,
    ) -> Self {
        Self {
            num_points: num_points as c_int,
            mode: coord_mode_code(mode),
            epsilon_m,
            min_samples: min_samples as c_int,
            x,
            y,
            out_degree,
            out_is_core,
            out_comp_label,
        }
    }

    /// Validate parameters and required device buffers when `num_points > 0` (`out_degree` may be `0`).
    pub fn validate(&self) -> Result<()> {
        if !self.epsilon_m.is_finite() || self.epsilon_m <= 0.0 {
            return Err(MobilityError::new(
                ErrorCode::NonPositiveThreshold,
                "epsilon_m must be finite and positive",
            ));
        }
        if self.min_samples <= 0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "min_samples must be at least 1",
            ));
        }
        if self.num_points > 0
            && (self.x == 0
                || self.y == 0
                || self.out_is_core == 0
                || self.out_comp_label == 0)
        {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "dbscan_core_degree_f64 requires non-null coordinate, core-mask, and label buffers",
            ));
        }
        Ok(())
    }

    pub fn as_kernel_params(&mut self) -> [*mut c_void; 9] {
        [
            &mut self.num_points as *mut _ as *mut c_void,
            &mut self.mode as *mut _ as *mut c_void,
            &mut self.epsilon_m as *mut _ as *mut c_void,
            &mut self.min_samples as *mut _ as *mut c_void,
            &mut self.x as *mut _ as *mut c_void,
            &mut self.y as *mut _ as *mut c_void,
            &mut self.out_degree as *mut _ as *mut c_void,
            &mut self.out_is_core as *mut _ as *mut c_void,
            &mut self.out_comp_label as *mut _ as *mut c_void,
        ]
    }
}

/// Owned `cuLaunchKernel` argument block for `dbscan_propagate_core_labels_f64`.
#[derive(Debug, Clone, Copy)]
pub struct DbscanPropagateKernelArgs {
    pub num_points: c_int,
    pub mode: c_int,
    pub epsilon_m: f64,
    pub x: CuDevicePtr,
    pub y: CuDevicePtr,
    pub is_core: CuDevicePtr,
    pub in_comp_label: CuDevicePtr,
    pub out_comp_label: CuDevicePtr,
    pub changed: CuDevicePtr,
}

impl DbscanPropagateKernelArgs {
    #[allow(clippy::too_many_arguments)]
    pub fn from_buffers(
        num_points: usize,
        mode: CoordMode,
        epsilon_m: f64,
        x: CuDevicePtr,
        y: CuDevicePtr,
        is_core: CuDevicePtr,
        in_comp_label: CuDevicePtr,
        out_comp_label: CuDevicePtr,
        changed: CuDevicePtr,
    ) -> Self {
        Self {
            num_points: num_points as c_int,
            mode: coord_mode_code(mode),
            epsilon_m,
            x,
            y,
            is_core,
            in_comp_label,
            out_comp_label,
            changed,
        }
    }

    /// Validate parameters, non-null device buffers, and distinct ping-pong label pointers.
    pub fn validate(&self) -> Result<()> {
        if !self.epsilon_m.is_finite() || self.epsilon_m <= 0.0 {
            return Err(MobilityError::new(
                ErrorCode::NonPositiveThreshold,
                "epsilon_m must be finite and positive",
            ));
        }
        if self.num_points > 0 {
            if self.x == 0
                || self.y == 0
                || self.is_core == 0
                || self.in_comp_label == 0
                || self.out_comp_label == 0
                || self.changed == 0
            {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    "dbscan_propagate_core_labels_f64 requires non-null device buffers",
                ));
            }
            if self.in_comp_label == self.out_comp_label {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    "dbscan_propagate_core_labels_f64 requires distinct in_comp_label and out_comp_label buffers",
                ));
            }
        }
        Ok(())
    }

    pub fn as_kernel_params(&mut self) -> [*mut c_void; 9] {
        [
            &mut self.num_points as *mut _ as *mut c_void,
            &mut self.mode as *mut _ as *mut c_void,
            &mut self.epsilon_m as *mut _ as *mut c_void,
            &mut self.x as *mut _ as *mut c_void,
            &mut self.y as *mut _ as *mut c_void,
            &mut self.is_core as *mut _ as *mut c_void,
            &mut self.in_comp_label as *mut _ as *mut c_void,
            &mut self.out_comp_label as *mut _ as *mut c_void,
            &mut self.changed as *mut _ as *mut c_void,
        ]
    }
}

/// Owned `cuLaunchKernel` argument block for `dbscan_assign_border_f64`.
#[derive(Debug, Clone, Copy)]
pub struct DbscanBorderKernelArgs {
    pub num_points: c_int,
    pub mode: c_int,
    pub epsilon_m: f64,
    pub x: CuDevicePtr,
    pub y: CuDevicePtr,
    pub is_core: CuDevicePtr,
    pub in_comp_label: CuDevicePtr,
    pub out_comp_label: CuDevicePtr,
}

impl DbscanBorderKernelArgs {
    #[allow(clippy::too_many_arguments)]
    pub fn from_buffers(
        num_points: usize,
        mode: CoordMode,
        epsilon_m: f64,
        x: CuDevicePtr,
        y: CuDevicePtr,
        is_core: CuDevicePtr,
        in_comp_label: CuDevicePtr,
        out_comp_label: CuDevicePtr,
    ) -> Self {
        Self {
            num_points: num_points as c_int,
            mode: coord_mode_code(mode),
            epsilon_m,
            x,
            y,
            is_core,
            in_comp_label,
            out_comp_label,
        }
    }

    /// Validate parameters, non-null device buffers, and distinct input/output label pointers.
    pub fn validate(&self) -> Result<()> {
        if !self.epsilon_m.is_finite() || self.epsilon_m <= 0.0 {
            return Err(MobilityError::new(
                ErrorCode::NonPositiveThreshold,
                "epsilon_m must be finite and positive",
            ));
        }
        if self.num_points > 0 {
            if self.x == 0
                || self.y == 0
                || self.is_core == 0
                || self.in_comp_label == 0
                || self.out_comp_label == 0
            {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    "dbscan_assign_border_f64 requires non-null device buffers",
                ));
            }
            if self.in_comp_label == self.out_comp_label {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    "dbscan_assign_border_f64 requires distinct in_comp_label and out_comp_label buffers",
                ));
            }
        }
        Ok(())
    }

    pub fn as_kernel_params(&mut self) -> [*mut c_void; 8] {
        [
            &mut self.num_points as *mut _ as *mut c_void,
            &mut self.mode as *mut _ as *mut c_void,
            &mut self.epsilon_m as *mut _ as *mut c_void,
            &mut self.x as *mut _ as *mut c_void,
            &mut self.y as *mut _ as *mut c_void,
            &mut self.is_core as *mut _ as *mut c_void,
            &mut self.in_comp_label as *mut _ as *mut c_void,
            &mut self.out_comp_label as *mut _ as *mut c_void,
        ]
    }
}

/// Relabel raw DBSCAN component labels (`< 0` = noise, `>= 0` = component key) into canonical
/// `location_id`s `0..K` ordered by smallest member stay-point index, delegating directly to
/// [`cugeo_mobility_core::trackintel::canonicalize_dbscan_labels`].
///
/// Errors:
/// - `ErrorCode::LengthMismatch` if `staypoints.len() != raw_comp_labels.len()`.
pub fn canonicalize_dbscan_labels(
    mode: CoordMode,
    staypoints: &[StayPoint],
    raw_comp_labels: &[i64],
) -> Result<(Vec<i64>, Vec<LocationCluster>)> {
    core_canonicalize_dbscan_labels(mode, staypoints, raw_comp_labels)
}

/// Resolved `CUfunction` handles and 3-stage host launcher for GPU DBSCAN stay-point clustering.
#[derive(Debug, Clone, Copy)]
pub struct TrackintelKernelLauncher {
    pub fn_core_degree: CuFunction,
    pub fn_propagate_core: CuFunction,
    pub fn_assign_border: CuFunction,
}

unsafe impl Send for TrackintelKernelLauncher {}
unsafe impl Sync for TrackintelKernelLauncher {}

impl TrackintelKernelLauncher {
    /// Resolve all three DBSCAN kernel entry points from an NVRTC-compiled `CuModule`.
    ///
    /// # Safety
    /// `module` must be a valid loaded `CUmodule` containing the symbols compiled from
    /// [`TRACKINTEL_KERNEL_SRC`], and `cu_mod_get_fn` must point to `cuModuleGetFunction`.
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
            fn_core_degree: resolve(FN_DBSCAN_CORE_DEGREE)?,
            fn_propagate_core: resolve(FN_DBSCAN_PROPAGATE_CORE_LABELS)?,
            fn_assign_border: resolve(FN_DBSCAN_ASSIGN_BORDER)?,
        })
    }

    /// Execute 3-stage GPU DBSCAN over `staypoints` and return canonical `(labels, clusters)`.
    ///
    /// # Safety
    /// `driver` must hold valid CUDA Driver API function pointers bound to an active context on
    /// the device described by `props`.
    pub unsafe fn cluster_staypoints_dbscan(
        &self,
        driver: &CudaDriverFns,
        props: &HardwareProperties,
        mode: CoordMode,
        staypoints: &[StayPoint],
        epsilon_m: f64,
        min_samples: usize,
    ) -> Result<(Vec<i64>, Vec<LocationCluster>)> {
        let _ = validate_dbscan_inputs(mode, staypoints, epsilon_m, min_samples)?;
        let n = staypoints.len();
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        if min_samples > n {
            return Ok((vec![-1_i64; n], Vec::new()));
        }

        let launch = dbscan_launch_config(props, n)?;
        let host_x: Vec<f64> = staypoints.iter().map(|sp| sp.x).collect();
        let host_y: Vec<f64> = staypoints.iter().map(|sp| sp.y).collect();

        let d_x = DeviceBuffer::upload_with_driver(driver, &host_x)?;
        let d_y = DeviceBuffer::upload_with_driver(driver, &host_y)?;
        let d_is_core = DeviceBuffer::<u8>::alloc_uninit_with_driver(driver, n)?;
        let d_label_a = DeviceBuffer::<i64>::alloc_uninit_with_driver(driver, n)?;
        let d_label_b = DeviceBuffer::<i64>::alloc_uninit_with_driver(driver, n)?;
        let d_changed = DeviceBuffer::<c_int>::alloc_uninit_with_driver(driver, 1)?;

        let mut deg_args = DbscanDegreeKernelArgs::from_buffers(
            n,
            mode,
            epsilon_m,
            min_samples,
            d_x.as_device_ptr(),
            d_y.as_device_ptr(),
            0,
            d_is_core.as_device_ptr(),
            d_label_a.as_device_ptr(),
        );
        deg_args.validate()?;
        let mut deg_params = deg_args.as_kernel_params();
        check_cu(
            (driver.cu_launch_kernel)(
                self.fn_core_degree,
                launch.grid_dim_x,
                1,
                1,
                launch.block_dim_x,
                1,
                1,
                launch.shared_mem_bytes,
                ptr::null_mut(),
                deg_params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            FN_DBSCAN_CORE_DEGREE,
        )?;

        let mut curr_ptr = d_label_a.as_device_ptr();
        let mut next_ptr = d_label_b.as_device_ptr();
        let zero_flag: c_int = 0;

        for _ in 0..n {
            check_cu(
                (driver.cu_memcpy_htod)(
                    d_changed.as_device_ptr(),
                    (&zero_flag as *const c_int).cast::<c_void>(),
                    std::mem::size_of::<c_int>(),
                ),
                "cuMemcpyHtoD(changed=0)",
            )?;

            let mut prop_args = DbscanPropagateKernelArgs::from_buffers(
                n,
                mode,
                epsilon_m,
                d_x.as_device_ptr(),
                d_y.as_device_ptr(),
                d_is_core.as_device_ptr(),
                curr_ptr,
                next_ptr,
                d_changed.as_device_ptr(),
            );
            prop_args.validate()?;
            let mut prop_params = prop_args.as_kernel_params();
            check_cu(
                (driver.cu_launch_kernel)(
                    self.fn_propagate_core,
                    launch.grid_dim_x,
                    1,
                    1,
                    launch.block_dim_x,
                    1,
                    1,
                    launch.shared_mem_bytes,
                    ptr::null_mut(),
                    prop_params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                FN_DBSCAN_PROPAGATE_CORE_LABELS,
            )?;

            let mut host_changed = [0 as c_int; 1];
            d_changed.download_with_driver(driver, &mut host_changed)?;
            std::mem::swap(&mut curr_ptr, &mut next_ptr);
            if host_changed[0] == 0 {
                break;
            }
        }

        let mut border_args = DbscanBorderKernelArgs::from_buffers(
            n,
            mode,
            epsilon_m,
            d_x.as_device_ptr(),
            d_y.as_device_ptr(),
            d_is_core.as_device_ptr(),
            curr_ptr,
            next_ptr,
        );
        border_args.validate()?;
        let mut border_params = border_args.as_kernel_params();
        check_cu(
            (driver.cu_launch_kernel)(
                self.fn_assign_border,
                launch.grid_dim_x,
                1,
                1,
                launch.block_dim_x,
                1,
                1,
                launch.shared_mem_bytes,
                ptr::null_mut(),
                border_params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            FN_DBSCAN_ASSIGN_BORDER,
        )?;
        check_cu((driver.cu_ctx_sync)(), "cuCtxSynchronize(dbscan)")?;

        let mut raw_labels = vec![-1_i64; n];
        if next_ptr == d_label_a.as_device_ptr() {
            d_label_a.download_with_driver(driver, &mut raw_labels)?;
        } else {
            d_label_b.download_with_driver(driver, &mut raw_labels)?;
        }

        canonicalize_dbscan_labels(mode, staypoints, &raw_labels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cugeo_mobility_core::trackintel::cluster_staypoints_dbscan;
    use cugeo_mobility_core::RefusalClass;

    fn sp(x: f64, y: f64) -> StayPoint {
        StayPoint {
            traj_id: 0,
            x,
            y,
            started_at_ns: 0,
            finished_at_ns: 1_000_000_000,
            point_count: 2,
            start_offset: 0,
            end_offset: 2,
        }
    }

    #[test]
    fn hardware_property_launch_sizing_scales_with_sm_count_and_checks_resource_limits() {
        // Tier: merge.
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

        let small = dbscan_launch_config(&props_ws, 239).unwrap();
        assert_eq!(small.block_dim_x, 64);
        assert_eq!(small.grid_dim_x, 4);
        assert_eq!(small.shared_mem_bytes, 0);

        let medium = dbscan_launch_config(&props_ws, 240).unwrap();
        assert_eq!(medium.block_dim_x, 128);
        assert_eq!(medium.grid_dim_x, 2);

        let large = dbscan_launch_config(&props_ws, 60 * 32).unwrap();
        assert_eq!(large.block_dim_x, DBSCAN_TILE_SIZE);
        assert_eq!(large.grid_dim_x, 8);

        let dc_mid = dbscan_launch_config(&props_dc, 1_000).unwrap();
        assert_eq!(dc_mid.block_dim_x, 128);
        assert_eq!(dc_mid.grid_dim_x, 8);

        let zero = dbscan_launch_config(&props_dc, 0).unwrap();
        assert_eq!(zero.grid_dim_x, 1);

        let tiny_smem = HardwareProperties {
            max_shared_mem_per_block: (DBSCAN_REQUIRED_SHARED_MEM_BYTES as i32) - 1,
            ..props_ws
        };
        let err_smem = dbscan_launch_config(&tiny_smem, 64).unwrap_err();
        assert_eq!(err_smem.code, ErrorCode::NoCapableGpu);
        assert_eq!(err_smem.refusal_class, RefusalClass::MissingCapability);

        let overflow = (i32::MAX as usize) + 1;
        let err_ovf = dbscan_launch_config(&props_ws, overflow).unwrap_err();
        assert_eq!(err_ovf.code, ErrorCode::DeviceMemoryExhausted);
        assert_eq!(err_ovf.refusal_class, RefusalClass::ResourceLimit);
    }

    #[test]
    fn input_validators_classify_invalid_thresholds_coordinates_and_domains() {
        // Tier: merge.
        for bad_eps in [0.0, -3.5, f64::NAN, f64::INFINITY] {
            let err = validate_dbscan_inputs(CoordMode::PlanarMetres, &[], bad_eps, 2).unwrap_err();
            assert_eq!(err.code, ErrorCode::NonPositiveThreshold);
            assert_eq!(err.refusal_class, RefusalClass::InvalidInput);
        }

        let err_zero = validate_dbscan_inputs(CoordMode::PlanarMetres, &[], 50.0, 0).unwrap_err();
        assert_eq!(err_zero.code, ErrorCode::InvalidParameter);

        let err_huge_min = validate_dbscan_params(50.0, (i32::MAX as usize) + 1).unwrap_err();
        assert_eq!(err_huge_min.code, ErrorCode::InvalidParameter);

        let nan_pts = [sp(0.0, f64::INFINITY)];
        assert_eq!(
            validate_dbscan_inputs(CoordMode::PlanarMetres, &nan_pts, 50.0, 1)
                .unwrap_err()
                .code,
            ErrorCode::NonFiniteCoordinate
        );

        let ood_pts = [sp(8.54, 90.0001)];
        assert_eq!(
            validate_dbscan_inputs(CoordMode::Wgs84Ellipsoid, &ood_pts, 50.0, 1)
                .unwrap_err()
                .code,
            ErrorCode::OutOfDomainGeodetic
        );

        let valid_pts = [sp(8.54, 47.37), sp(8.55, 47.38)];
        assert_eq!(
            validate_dbscan_inputs(CoordMode::Wgs84Sphere, &valid_pts, 50.0, 2).unwrap(),
            (2, 2)
        );
    }

    #[test]
    fn nvrtc_symbols_and_per_slot_kernel_params_match_cuda_abi() {
        // Tier: merge.
        for sym in TRACKINTEL_KERNEL_NAMES {
            let decl = format!("extern \"C\" __global__ void {sym}(");
            assert!(
                TRACKINTEL_KERNEL_SRC.contains(&decl),
                "missing kernel entry declaration {decl:?} in trackintel_kernel.cu"
            );
        }
        assert!(TRACKINTEL_KERNEL_SRC.contains("#define DBSCAN_TILE_SIZE 256"));
        assert!(TRACKINTEL_KERNEL_SRC.contains("cugeo_mob_dist_m("));
        for line in TRACKINTEL_KERNEL_SRC.lines() {
            assert!(
                !line.trim_start().starts_with("#include"),
                "trackintel_kernel.cu must remain self-contained without #include directives"
            );
        }

        // Per-slot ABI assertions for `DbscanDegreeKernelArgs` (9 slots).
        let mut deg_args = DbscanDegreeKernelArgs::from_buffers(
            17,
            CoordMode::Wgs84Ellipsoid,
            42.5,
            3,
            0x1000,
            0x1100,
            0x1200,
            0x1300,
            0x1400,
        );
        deg_args.validate().unwrap();
        let deg_ptrs = deg_args.as_kernel_params();
        assert_eq!(deg_ptrs.len(), 9);
        unsafe {
            assert_eq!(*(deg_ptrs[0] as *const c_int), 17);
            assert_eq!(*(deg_ptrs[1] as *const c_int), 2);
            assert_eq!(*(deg_ptrs[2] as *const f64), 42.5);
            assert_eq!(*(deg_ptrs[3] as *const c_int), 3);
            assert_eq!(*(deg_ptrs[4] as *const CuDevicePtr), 0x1000);
            assert_eq!(*(deg_ptrs[5] as *const CuDevicePtr), 0x1100);
            assert_eq!(*(deg_ptrs[6] as *const CuDevicePtr), 0x1200);
            assert_eq!(*(deg_ptrs[7] as *const CuDevicePtr), 0x1300);
            assert_eq!(*(deg_ptrs[8] as *const CuDevicePtr), 0x1400);
        }
        // `out_degree == 0` is permitted, whereas `out_is_core == 0` fails validation.
        let mut deg_null_deg = deg_args;
        deg_null_deg.out_degree = 0;
        deg_null_deg.validate().unwrap();
        let mut deg_bad = deg_args;
        deg_bad.out_is_core = 0;
        assert_eq!(deg_bad.validate().unwrap_err().code, ErrorCode::InvalidParameter);

        // Per-slot ABI assertions for `DbscanPropagateKernelArgs` (9 slots).
        let mut prop_args = DbscanPropagateKernelArgs::from_buffers(
            17,
            CoordMode::Wgs84Sphere,
            42.5,
            0x2000,
            0x2100,
            0x2200,
            0x2300,
            0x2400,
            0x2500,
        );
        prop_args.validate().unwrap();
        let prop_ptrs = prop_args.as_kernel_params();
        assert_eq!(prop_ptrs.len(), 9);
        unsafe {
            assert_eq!(*(prop_ptrs[0] as *const c_int), 17);
            assert_eq!(*(prop_ptrs[1] as *const c_int), 1);
            assert_eq!(*(prop_ptrs[2] as *const f64), 42.5);
            assert_eq!(*(prop_ptrs[3] as *const CuDevicePtr), 0x2000);
            assert_eq!(*(prop_ptrs[4] as *const CuDevicePtr), 0x2100);
            assert_eq!(*(prop_ptrs[5] as *const CuDevicePtr), 0x2200);
            assert_eq!(*(prop_ptrs[6] as *const CuDevicePtr), 0x2300);
            assert_eq!(*(prop_ptrs[7] as *const CuDevicePtr), 0x2400);
            assert_eq!(*(prop_ptrs[8] as *const CuDevicePtr), 0x2500);
        }
        let mut prop_alias = prop_args;
        prop_alias.out_comp_label = prop_alias.in_comp_label;
        assert_eq!(prop_alias.validate().unwrap_err().code, ErrorCode::InvalidParameter);

        // Per-slot ABI assertions for `DbscanBorderKernelArgs` (8 slots).
        let mut border_args = DbscanBorderKernelArgs::from_buffers(
            17,
            CoordMode::PlanarMetres,
            42.5,
            0x3000,
            0x3100,
            0x3200,
            0x3300,
            0x3400,
        );
        border_args.validate().unwrap();
        let border_ptrs = border_args.as_kernel_params();
        assert_eq!(border_ptrs.len(), 8);
        unsafe {
            assert_eq!(*(border_ptrs[0] as *const c_int), 17);
            assert_eq!(*(border_ptrs[1] as *const c_int), 0);
            assert_eq!(*(border_ptrs[2] as *const f64), 42.5);
            assert_eq!(*(border_ptrs[3] as *const CuDevicePtr), 0x3000);
            assert_eq!(*(border_ptrs[4] as *const CuDevicePtr), 0x3100);
            assert_eq!(*(border_ptrs[5] as *const CuDevicePtr), 0x3200);
            assert_eq!(*(border_ptrs[6] as *const CuDevicePtr), 0x3300);
            assert_eq!(*(border_ptrs[7] as *const CuDevicePtr), 0x3400);
        }
        let mut border_alias = border_args;
        border_alias.out_comp_label = border_alias.in_comp_label;
        assert_eq!(
            border_alias.validate().unwrap_err().code,
            ErrorCode::InvalidParameter
        );
    }

    #[test]
    fn canonicalize_dbscan_labels_orders_by_smallest_member_index_and_matches_core_dbscan() {
        // Tier: merge.
        let sps = vec![
            sp(0.0, 0.0),    // idx 0: border attached to component 5
            sp(12.0, 0.0),   // idx 1: core component 1
            sp(15.0, 0.0),   // idx 2: core component 1
            sp(15.0, 0.0),   // idx 3: core component 1
            sp(15.0, 0.0),   // idx 4: core component 1
            sp(-10.0, 0.0),  // idx 5: core component 5
            sp(-15.0, 0.0),  // idx 6: core component 5
            sp(-15.0, 0.0),  // idx 7: core component 5
            sp(-15.0, 0.0),  // idx 8: core component 5
            sp(500.0, 500.0), // idx 9: noise
        ];

        assert_eq!(
            canonicalize_dbscan_labels(CoordMode::PlanarMetres, &sps, &[0, 0])
                .unwrap_err()
                .code,
            ErrorCode::LengthMismatch
        );

        let raw = [5, 1, 1, 1, 1, 5, 5, 5, 5, -1];
        let (labels, clusters) =
            canonicalize_dbscan_labels(CoordMode::PlanarMetres, &sps, &raw).unwrap();
        let (core_labels, core_clusters) =
            cluster_staypoints_dbscan(CoordMode::PlanarMetres, &sps, 10.0, 4).unwrap();

        assert_eq!(labels, core_labels);
        assert_eq!(clusters, core_clusters);
        assert_eq!(labels, vec![0, 1, 1, 1, 1, 0, 0, 0, 0, -1]);

        // Sparse component labels (`>= len`) also canonicalize deterministically on first encounter.
        let sparse_pts = vec![sp(10.0, 20.0), sp(30.0, 40.0), sp(14.0, 22.0)];
        let (sparse_lbl, sparse_cls) =
            canonicalize_dbscan_labels(CoordMode::PlanarMetres, &sparse_pts, &[-1, 999, 999])
                .unwrap();
        assert_eq!(sparse_lbl, vec![-1, 0, 0]);
        assert_eq!(sparse_cls.len(), 1);
        assert!((sparse_cls[0].center_x - 22.0).abs() < 1e-12);
        assert!((sparse_cls[0].center_y - 31.0).abs() < 1e-12);
        assert_eq!(sparse_cls[0].staypoint_count, 2);

        // Geodetic antimeridian circular longitude mean parity.
        let fiji_pts = vec![sp(179.999_92, -16.8), sp(-179.999_92, -16.8)];
        let (fiji_lbl, fiji_cls) =
            canonicalize_dbscan_labels(CoordMode::Wgs84Sphere, &fiji_pts, &[0, 0]).unwrap();
        assert_eq!(fiji_lbl, vec![0, 0]);
        assert_eq!(fiji_cls.len(), 1);
        assert!((fiji_cls[0].center_x.abs() - 180.0).abs() < 1e-12);
        assert!((fiji_cls[0].center_y - (-16.8)).abs() < 1e-12);
    }
}
