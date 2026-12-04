// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host launch sizing, input admission, and `cuLaunchKernel` parameter builders for `kalman_ptrail_kernel.cu`.
//!
//! Contract:
//! - Units: `max_speed_mps` in `m/s`; `measurement_sigma_m` in metres; `process_accel_sigma_mps2` in `m/s^2`;
//!   coordinates follow `CoordMode` (`0 = PlanarMetres`, `1 = Wgs84Sphere`, `2 = Wgs84Ellipsoid`).
//! - Workspace: `kalman_rts_cv_csr_f64` stores forward-filtered states and symmetric `2x2` Riccati covariances
//!   in 7 caller-owned buffers (`ws_x`, `ws_vx`, `ws_y`, `ws_vy`, `ws_p00`, `ws_p01`, `ws_p11`) of length `N`
//!   so trajectories of unbounded vertex count never overflow thread-local registers or stack arrays.
//! - Empty and singleton semantics: `0` trajectories return empty buffers/features without launching;
//!   `0`-point trajectories emit `straightness_index = 0.0`; `1`-point trajectories pass through unchanged
//!   with `straightness_index = 1.0`.
//! - Launch geometry derives strictly from runtime `HardwareProperties` (`multiprocessor_count`).

use crate::{skmob_gpu::coord_mode_code, CuDevicePtr, HardwareProperties};
use cugeo_mobility_core::{CoordMode, ErrorCode, MobilityError, Result, TrajectoryBuffer};
use std::ffi::{c_int, c_uint, c_void};

/// Embedded NVRTC source for speed-outlier filtering, CV Kalman-RTS smoothing, and PTRAIL feature kernels.
pub const KALMAN_PTRAIL_KERNEL_SRC: &str = include_str!("kalman_ptrail_kernel.cu");

/// Thread-per-trajectory sequential speed-outlier filter kernel symbol.
pub const FN_CLEAN_SPEED_OUTLIERS: &str = "clean_speed_outliers_csr_f64";

/// Thread-per-trajectory constant-velocity Linear Kalman Filter + RTS backward smoother kernel symbol.
pub const FN_KALMAN_RTS_CV: &str = "kalman_rts_cv_csr_f64";

/// Thread-per-trajectory PTRAIL kinematic feature kernel symbol.
pub const FN_PTRAIL_FEATURES: &str = "ptrail_features_csr_f64";

/// All NVRTC global entry points exported by `kalman_ptrail_kernel.cu`.
pub const KALMAN_PTRAIL_KERNEL_NAMES: [&str; 3] = [
    FN_CLEAN_SPEED_OUTLIERS,
    FN_KALMAN_RTS_CV,
    FN_PTRAIL_FEATURES,
];

/// Number of length-`N` `f64` workspace columns required by `kalman_rts_cv_csr_f64`.
pub const KALMAN_WORKSPACE_BUFFERS: usize = 7;

/// Grid, block, and dynamic shared-memory byte budget computed from `HardwareProperties`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KalmanPtrailLaunchConfig {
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

fn check_mode_code(mode: c_int) -> Result<()> {
    if !(0..=2).contains(&mode) {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            format!("coordinate mode code {mode} outside valid 0..=2 domain"),
        ));
    }
    Ok(())
}

/// Compute 1-thread-per-trajectory launch geometry from runtime `HardwareProperties`.
pub fn trajectory_launch_config(
    props: &HardwareProperties,
    num_trajs: usize,
) -> Result<KalmanPtrailLaunchConfig> {
    let _ = check_i32_extent(num_trajs, "num_trajectories")?;
    let block_dim_x = props.block_threads(num_trajs);
    let grid_dim_x = (num_trajs as c_uint).div_ceil(block_dim_x).max(1);
    Ok(KalmanPtrailLaunchConfig {
        grid_dim_x,
        block_dim_x,
        shared_mem_bytes: 0,
    })
}

/// Compute launch geometry for `clean_speed_outliers_csr_f64` from `HardwareProperties`.
#[inline]
pub fn clean_speed_outliers_launch_config(
    props: &HardwareProperties,
    num_trajs: usize,
) -> Result<KalmanPtrailLaunchConfig> {
    trajectory_launch_config(props, num_trajs)
}

/// Compute launch geometry for `kalman_rts_cv_csr_f64` from `HardwareProperties`.
#[inline]
pub fn kalman_rts_launch_config(
    props: &HardwareProperties,
    num_trajs: usize,
) -> Result<KalmanPtrailLaunchConfig> {
    trajectory_launch_config(props, num_trajs)
}

/// Compute launch geometry for `ptrail_features_csr_f64` from `HardwareProperties`.
#[inline]
pub fn ptrail_features_launch_config(
    props: &HardwareProperties,
    num_trajs: usize,
) -> Result<KalmanPtrailLaunchConfig> {
    trajectory_launch_config(props, num_trajs)
}

/// Validate `max_speed_mps` (`finite && > 0.0`).
pub fn validate_max_speed_mps(max_speed_mps: f64) -> Result<()> {
    if !max_speed_mps.is_finite() || max_speed_mps <= 0.0 {
        return Err(MobilityError::new(
            ErrorCode::NonPositiveThreshold,
            "max_speed_mps must be finite and strictly positive",
        ));
    }
    Ok(())
}

/// Validate `measurement_sigma_m` and `process_accel_sigma_mps2` (`finite && > 0.0`).
pub fn validate_kalman_rts_sigmas(
    measurement_sigma_m: f64,
    process_accel_sigma_mps2: f64,
) -> Result<()> {
    if !measurement_sigma_m.is_finite() || measurement_sigma_m <= 0.0 {
        return Err(MobilityError::new(
            ErrorCode::NonPositiveThreshold,
            "measurement_sigma_m must be finite and strictly positive",
        ));
    }
    if !process_accel_sigma_mps2.is_finite() || process_accel_sigma_mps2 <= 0.0 {
        return Err(MobilityError::new(
            ErrorCode::NonPositiveThreshold,
            "process_accel_sigma_mps2 must be finite and strictly positive",
        ));
    }
    Ok(())
}

/// Validate `clean_speed_outliers` threshold and 32-bit trajectory launch extent.
pub fn validate_clean_speed_outliers_inputs(
    buf: &TrajectoryBuffer,
    max_speed_mps: f64,
) -> Result<()> {
    validate_max_speed_mps(max_speed_mps)?;
    let _ = check_i32_extent(buf.num_trajectories(), "num_trajectories")?;
    Ok(())
}

/// Validate `smooth_kalman_rts` sigmas, 32-bit trajectory extent, and 7-column `f64` workspace byte bounds.
///
/// Returns the per-column workspace element count `N = buf.num_points()`.
pub fn validate_kalman_rts_inputs(
    buf: &TrajectoryBuffer,
    measurement_sigma_m: f64,
    process_accel_sigma_mps2: f64,
) -> Result<usize> {
    validate_kalman_rts_sigmas(measurement_sigma_m, process_accel_sigma_mps2)?;
    let _ = check_i32_extent(buf.num_trajectories(), "num_trajectories")?;
    let n = buf.num_points();
    let _ = n
        .checked_mul(KALMAN_WORKSPACE_BUFFERS)
        .and_then(|elems| elems.checked_mul(std::mem::size_of::<f64>()))
        .ok_or_else(|| {
            MobilityError::new(
                ErrorCode::DeviceMemoryExhausted,
                "Kalman-RTS workspace byte extent overflow",
            )
        })?;
    Ok(n)
}

/// Validate 32-bit trajectory launch extent for `ptrail_features_csr_f64`.
pub fn validate_ptrail_features_inputs(buf: &TrajectoryBuffer) -> Result<()> {
    let _ = check_i32_extent(buf.num_trajectories(), "num_trajectories")?;
    Ok(())
}

/// Owned `cuLaunchKernel` argument block for `clean_speed_outliers_csr_f64`.
#[derive(Debug, Clone, Copy)]
pub struct CleanSpeedOutliersKernelArgs {
    pub num_trajs: c_int,
    pub mode: c_int,
    pub max_speed_mps: f64,
    pub offsets: CuDevicePtr,
    pub x: CuDevicePtr,
    pub y: CuDevicePtr,
    pub t_ns: CuDevicePtr,
    pub keep_mask: CuDevicePtr,
}

impl CleanSpeedOutliersKernelArgs {
    #[allow(clippy::too_many_arguments)]
    pub fn from_buffers(
        num_trajs: usize,
        mode: CoordMode,
        max_speed_mps: f64,
        offsets: CuDevicePtr,
        x: CuDevicePtr,
        y: CuDevicePtr,
        t_ns: CuDevicePtr,
        keep_mask: CuDevicePtr,
    ) -> Self {
        Self {
            num_trajs: num_trajs as c_int,
            mode: coord_mode_code(mode),
            max_speed_mps,
            offsets,
            x,
            y,
            t_ns,
            keep_mask,
        }
    }

    /// Validate threshold, mode discriminant, trajectory count, and required device pointers.
    pub fn validate(&self) -> Result<()> {
        validate_max_speed_mps(self.max_speed_mps)?;
        if self.num_trajs < 0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "num_trajs must be non-negative",
            ));
        }
        check_mode_code(self.mode)?;
        if self.num_trajs > 0
            && (self.offsets == 0
                || self.x == 0
                || self.y == 0
                || self.t_ns == 0
                || self.keep_mask == 0)
        {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "clean_speed_outliers_csr_f64 requires non-null CSR and keep_mask device buffers",
            ));
        }
        Ok(())
    }

    pub fn as_kernel_params(&mut self) -> [*mut c_void; 8] {
        [
            &mut self.num_trajs as *mut _ as *mut c_void,
            &mut self.mode as *mut _ as *mut c_void,
            &mut self.max_speed_mps as *mut _ as *mut c_void,
            &mut self.offsets as *mut _ as *mut c_void,
            &mut self.x as *mut _ as *mut c_void,
            &mut self.y as *mut _ as *mut c_void,
            &mut self.t_ns as *mut _ as *mut c_void,
            &mut self.keep_mask as *mut _ as *mut c_void,
        ]
    }
}

/// Owned `cuLaunchKernel` argument block for `kalman_rts_cv_csr_f64`.
#[derive(Debug, Clone, Copy)]
pub struct KalmanRtsKernelArgs {
    pub num_trajs: c_int,
    pub mode: c_int,
    pub measurement_sigma_m: f64,
    pub process_accel_sigma_mps2: f64,
    pub offsets: CuDevicePtr,
    pub x: CuDevicePtr,
    pub y: CuDevicePtr,
    pub t_ns: CuDevicePtr,
    pub ws_x: CuDevicePtr,
    pub ws_vx: CuDevicePtr,
    pub ws_y: CuDevicePtr,
    pub ws_vy: CuDevicePtr,
    pub ws_p00: CuDevicePtr,
    pub ws_p01: CuDevicePtr,
    pub ws_p11: CuDevicePtr,
    pub out_x: CuDevicePtr,
    pub out_y: CuDevicePtr,
}

impl KalmanRtsKernelArgs {
    #[allow(clippy::too_many_arguments)]
    pub fn from_buffers(
        num_trajs: usize,
        mode: CoordMode,
        measurement_sigma_m: f64,
        process_accel_sigma_mps2: f64,
        offsets: CuDevicePtr,
        x: CuDevicePtr,
        y: CuDevicePtr,
        t_ns: CuDevicePtr,
        ws_x: CuDevicePtr,
        ws_vx: CuDevicePtr,
        ws_y: CuDevicePtr,
        ws_vy: CuDevicePtr,
        ws_p00: CuDevicePtr,
        ws_p01: CuDevicePtr,
        ws_p11: CuDevicePtr,
        out_x: CuDevicePtr,
        out_y: CuDevicePtr,
    ) -> Self {
        Self {
            num_trajs: num_trajs as c_int,
            mode: coord_mode_code(mode),
            measurement_sigma_m,
            process_accel_sigma_mps2,
            offsets,
            x,
            y,
            t_ns,
            ws_x,
            ws_vx,
            ws_y,
            ws_vy,
            ws_p00,
            ws_p01,
            ws_p11,
            out_x,
            out_y,
        }
    }

    /// Validate sigmas, mode discriminant, trajectory count, and all CSR, workspace, and output pointers.
    pub fn validate(&self) -> Result<()> {
        validate_kalman_rts_sigmas(self.measurement_sigma_m, self.process_accel_sigma_mps2)?;
        if self.num_trajs < 0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "num_trajs must be non-negative",
            ));
        }
        check_mode_code(self.mode)?;
        if self.num_trajs > 0
            && (self.offsets == 0
                || self.x == 0
                || self.y == 0
                || self.t_ns == 0
                || self.ws_x == 0
                || self.ws_vx == 0
                || self.ws_y == 0
                || self.ws_vy == 0
                || self.ws_p00 == 0
                || self.ws_p01 == 0
                || self.ws_p11 == 0
                || self.out_x == 0
                || self.out_y == 0)
        {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "kalman_rts_cv_csr_f64 requires non-null CSR, workspace, and output device buffers",
            ));
        }
        Ok(())
    }

    pub fn as_kernel_params(&mut self) -> [*mut c_void; 17] {
        [
            &mut self.num_trajs as *mut _ as *mut c_void,
            &mut self.mode as *mut _ as *mut c_void,
            &mut self.measurement_sigma_m as *mut _ as *mut c_void,
            &mut self.process_accel_sigma_mps2 as *mut _ as *mut c_void,
            &mut self.offsets as *mut _ as *mut c_void,
            &mut self.x as *mut _ as *mut c_void,
            &mut self.y as *mut _ as *mut c_void,
            &mut self.t_ns as *mut _ as *mut c_void,
            &mut self.ws_x as *mut _ as *mut c_void,
            &mut self.ws_vx as *mut _ as *mut c_void,
            &mut self.ws_y as *mut _ as *mut c_void,
            &mut self.ws_vy as *mut _ as *mut c_void,
            &mut self.ws_p00 as *mut _ as *mut c_void,
            &mut self.ws_p01 as *mut _ as *mut c_void,
            &mut self.ws_p11 as *mut _ as *mut c_void,
            &mut self.out_x as *mut _ as *mut c_void,
            &mut self.out_y as *mut _ as *mut c_void,
        ]
    }
}

/// Owned `cuLaunchKernel` argument block for `ptrail_features_csr_f64`.
#[derive(Debug, Clone, Copy)]
pub struct PtrailFeaturesKernelArgs {
    pub num_trajs: c_int,
    pub mode: c_int,
    pub offsets: CuDevicePtr,
    pub x: CuDevicePtr,
    pub y: CuDevicePtr,
    pub t_ns: CuDevicePtr,
    pub jerk_mps3: CuDevicePtr,
    pub turn_angle_deg: CuDevicePtr,
    pub bearing_rate_dps: CuDevicePtr,
    pub straightness_index: CuDevicePtr,
}

impl PtrailFeaturesKernelArgs {
    #[allow(clippy::too_many_arguments)]
    pub fn from_buffers(
        num_trajs: usize,
        mode: CoordMode,
        offsets: CuDevicePtr,
        x: CuDevicePtr,
        y: CuDevicePtr,
        t_ns: CuDevicePtr,
        jerk_mps3: CuDevicePtr,
        turn_angle_deg: CuDevicePtr,
        bearing_rate_dps: CuDevicePtr,
        straightness_index: CuDevicePtr,
    ) -> Self {
        Self {
            num_trajs: num_trajs as c_int,
            mode: coord_mode_code(mode),
            offsets,
            x,
            y,
            t_ns,
            jerk_mps3,
            turn_angle_deg,
            bearing_rate_dps,
            straightness_index,
        }
    }

    /// Validate mode discriminant, trajectory count, and required CSR and output pointers.
    pub fn validate(&self) -> Result<()> {
        if self.num_trajs < 0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "num_trajs must be non-negative",
            ));
        }
        check_mode_code(self.mode)?;
        if self.num_trajs > 0
            && (self.offsets == 0
                || self.x == 0
                || self.y == 0
                || self.t_ns == 0
                || self.jerk_mps3 == 0
                || self.turn_angle_deg == 0
                || self.bearing_rate_dps == 0
                || self.straightness_index == 0)
        {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "ptrail_features_csr_f64 requires non-null CSR and output feature device buffers",
            ));
        }
        Ok(())
    }

    pub fn as_kernel_params(&mut self) -> [*mut c_void; 10] {
        [
            &mut self.num_trajs as *mut _ as *mut c_void,
            &mut self.mode as *mut _ as *mut c_void,
            &mut self.offsets as *mut _ as *mut c_void,
            &mut self.x as *mut _ as *mut c_void,
            &mut self.y as *mut _ as *mut c_void,
            &mut self.t_ns as *mut _ as *mut c_void,
            &mut self.jerk_mps3 as *mut _ as *mut c_void,
            &mut self.turn_angle_deg as *mut _ as *mut c_void,
            &mut self.bearing_rate_dps as *mut _ as *mut c_void,
            &mut self.straightness_index as *mut _ as *mut c_void,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cugeo_mobility_core::RefusalClass;

    #[test]
    fn hardware_property_launch_sizing_scales_with_sm_count_and_checks_32bit_bounds() {
        let props_workstation = HardwareProperties {
            device_ordinal: 0,
            compute_major: 8,
            compute_minor: 9,
            multiprocessor_count: 60,
            max_shared_mem_per_block: 49_152,
        };
        let props_datacenter = HardwareProperties {
            device_ordinal: 0,
            compute_major: 9,
            compute_minor: 0,
            multiprocessor_count: 132,
            max_shared_mem_per_block: 49_152,
        };

        let ws_small = clean_speed_outliers_launch_config(&props_workstation, 239).unwrap();
        assert_eq!(ws_small.block_dim_x, 64);
        assert_eq!(ws_small.grid_dim_x, 4);
        assert_eq!(ws_small.shared_mem_bytes, 0);

        let ws_threshold = kalman_rts_launch_config(&props_workstation, 240).unwrap();
        assert_eq!(ws_threshold.block_dim_x, 128);
        assert_eq!(ws_threshold.grid_dim_x, 2);
        assert_eq!(ws_threshold.shared_mem_bytes, 0);

        let dc_small = ptrail_features_launch_config(&props_datacenter, 527).unwrap();
        assert_eq!(dc_small.block_dim_x, 64);
        assert_eq!(dc_small.grid_dim_x, 9);

        let dc_large = kalman_rts_launch_config(&props_datacenter, 10_000).unwrap();
        assert_eq!(dc_large.block_dim_x, 128);
        assert_eq!(dc_large.grid_dim_x, 79);

        let zero_cfg = trajectory_launch_config(&props_datacenter, 0).unwrap();
        assert_eq!(zero_cfg.grid_dim_x, 1);

        let overflow = (i32::MAX as usize) + 1;
        for cfg_res in [
            clean_speed_outliers_launch_config(&props_workstation, overflow),
            kalman_rts_launch_config(&props_workstation, overflow),
            ptrail_features_launch_config(&props_workstation, overflow),
        ] {
            let err = cfg_res.unwrap_err();
            assert_eq!(err.code, ErrorCode::DeviceMemoryExhausted);
            assert_eq!(err.refusal_class, RefusalClass::ResourceLimit);
        }
    }

    #[test]
    fn validators_reject_non_positive_and_non_finite_thresholds() {
        let buf = TrajectoryBuffer::new(
            vec![0, 4],
            vec![0.0, 10.0, 20.0, 30.0],
            vec![0.0, 1.0, 0.0, -1.0],
            vec![0, 1_000_000_000, 2_000_000_000, 3_000_000_000],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap();

        validate_clean_speed_outliers_inputs(&buf, 35.0).unwrap();
        assert_eq!(validate_kalman_rts_inputs(&buf, 5.0, 0.25).unwrap(), 4);
        validate_ptrail_features_inputs(&buf).unwrap();

        for bad in [0.0, -3.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err_spd = validate_clean_speed_outliers_inputs(&buf, bad).unwrap_err();
            assert_eq!(err_spd.code, ErrorCode::NonPositiveThreshold);
            assert_eq!(err_spd.refusal_class, RefusalClass::InvalidInput);

            let err_m = validate_kalman_rts_inputs(&buf, bad, 0.25).unwrap_err();
            assert_eq!(err_m.code, ErrorCode::NonPositiveThreshold);
            assert_eq!(err_m.refusal_class, RefusalClass::InvalidInput);

            let err_q = validate_kalman_rts_inputs(&buf, 5.0, bad).unwrap_err();
            assert_eq!(err_q.code, ErrorCode::NonPositiveThreshold);
            assert_eq!(err_q.refusal_class, RefusalClass::InvalidInput);
        }
    }

    #[test]
    fn nvrtc_symbols_headerless_source_and_per_slot_kernel_abi_layouts() {
        for sym in KALMAN_PTRAIL_KERNEL_NAMES {
            let decl = format!("extern \"C\" __global__ void {sym}(");
            assert!(
                KALMAN_PTRAIL_KERNEL_SRC.contains(&decl),
                "missing kernel entry declaration {decl:?} in kalman_ptrail_kernel.cu"
            );
        }
        assert!(KALMAN_PTRAIL_KERNEL_SRC.contains("cugeo_mob_dist_m("));
        assert!(KALMAN_PTRAIL_KERNEL_SRC.contains("cugeo_mob_bearing_deg("));
        for line in KALMAN_PTRAIL_KERNEL_SRC.lines() {
            assert!(
                !line.trim_start().starts_with("#include"),
                "kalman_ptrail_kernel.cu must remain self-contained without #include directives"
            );
        }

        // 1. CleanSpeedOutliersKernelArgs exact 8-slot ABI verification.
        let mut clean_args = CleanSpeedOutliersKernelArgs::from_buffers(
            7,
            CoordMode::Wgs84Sphere,
            42.5,
            0x1000,
            0x1100,
            0x1200,
            0x1300,
            0x1400,
        );
        clean_args.validate().unwrap();
        let clean_ptrs = clean_args.as_kernel_params();
        assert_eq!(clean_ptrs.len(), 8);
        unsafe {
            assert_eq!(*(clean_ptrs[0] as *const c_int), 7);
            assert_eq!(*(clean_ptrs[1] as *const c_int), 1);
            assert_eq!(*(clean_ptrs[2] as *const f64), 42.5);
        }
        let expected_clean_dptrs: [CuDevicePtr; 5] = [0x1000, 0x1100, 0x1200, 0x1300, 0x1400];
        for (slot, &expected) in expected_clean_dptrs.iter().enumerate() {
            let actual = unsafe { *(clean_ptrs[3 + slot] as *const CuDevicePtr) };
            assert_eq!(actual, expected, "CleanSpeedOutliersKernelArgs slot {}", 3 + slot);
        }
        let mut bad_clean = clean_args;
        bad_clean.keep_mask = 0;
        assert_eq!(bad_clean.validate().unwrap_err().code, ErrorCode::InvalidParameter);

        // 2. KalmanRtsKernelArgs exact 17-slot ABI verification.
        let mut kalman_args = KalmanRtsKernelArgs::from_buffers(
            9,
            CoordMode::Wgs84Ellipsoid,
            4.5,
            0.35,
            0x2000,
            0x2100,
            0x2200,
            0x2300,
            0x2400,
            0x2500,
            0x2600,
            0x2700,
            0x2800,
            0x2900,
            0x2a00,
            0x2b00,
            0x2c00,
        );
        kalman_args.validate().unwrap();
        let kalman_ptrs = kalman_args.as_kernel_params();
        assert_eq!(kalman_ptrs.len(), 17);
        unsafe {
            assert_eq!(*(kalman_ptrs[0] as *const c_int), 9);
            assert_eq!(*(kalman_ptrs[1] as *const c_int), 2);
            assert_eq!(*(kalman_ptrs[2] as *const f64), 4.5);
            assert_eq!(*(kalman_ptrs[3] as *const f64), 0.35);
        }
        let expected_kalman_dptrs: [CuDevicePtr; 13] = [
            0x2000, 0x2100, 0x2200, 0x2300, 0x2400, 0x2500, 0x2600, 0x2700, 0x2800, 0x2900, 0x2a00,
            0x2b00, 0x2c00,
        ];
        for (slot, &expected) in expected_kalman_dptrs.iter().enumerate() {
            let actual = unsafe { *(kalman_ptrs[4 + slot] as *const CuDevicePtr) };
            assert_eq!(actual, expected, "KalmanRtsKernelArgs slot {}", 4 + slot);
        }
        let mut bad_kalman = kalman_args;
        bad_kalman.ws_p11 = 0;
        assert_eq!(bad_kalman.validate().unwrap_err().code, ErrorCode::InvalidParameter);
        let mut bad_kalman_mode = kalman_args;
        bad_kalman_mode.mode = 3;
        assert_eq!(
            bad_kalman_mode.validate().unwrap_err().code,
            ErrorCode::InvalidParameter
        );

        // 3. PtrailFeaturesKernelArgs exact 10-slot ABI verification.
        let mut ptrail_args = PtrailFeaturesKernelArgs::from_buffers(
            5,
            CoordMode::PlanarMetres,
            0x3000,
            0x3100,
            0x3200,
            0x3300,
            0x3400,
            0x3500,
            0x3600,
            0x3700,
        );
        ptrail_args.validate().unwrap();
        let ptrail_ptrs = ptrail_args.as_kernel_params();
        assert_eq!(ptrail_ptrs.len(), 10);
        unsafe {
            assert_eq!(*(ptrail_ptrs[0] as *const c_int), 5);
            assert_eq!(*(ptrail_ptrs[1] as *const c_int), 0);
        }
        let expected_ptrail_dptrs: [CuDevicePtr; 8] = [
            0x3000, 0x3100, 0x3200, 0x3300, 0x3400, 0x3500, 0x3600, 0x3700,
        ];
        for (slot, &expected) in expected_ptrail_dptrs.iter().enumerate() {
            let actual = unsafe { *(ptrail_ptrs[2 + slot] as *const CuDevicePtr) };
            assert_eq!(actual, expected, "PtrailFeaturesKernelArgs slot {}", 2 + slot);
        }
        let mut bad_ptrail = ptrail_args;
        bad_ptrail.straightness_index = 0;
        assert_eq!(bad_ptrail.validate().unwrap_err().code, ErrorCode::InvalidParameter);
    }
}
