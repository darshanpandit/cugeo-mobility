// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host launch sizing, input admission, and `cuLaunchKernel` parameter builders for `mapmatch_kernel.cu`.
//!
//! Contract:
//! - Units: `sigma_z_m`, `beta_m`, `search_radius_m`, `max_detour_m`, and `reverse_tolerance_m` in metres;
//!   coordinates follow `CoordMode` (`0 = PlanarMetres`, `1 = Wgs84Sphere`, `2 = Wgs84Ellipsoid`).
//! - Kernel register/local-array bounds: `max_candidates` in `1..=MM_MAX_CANDIDATES` (`32`) and
//!   `max_settled_nodes` in `1..=MM_MAX_DIJKSTRA_STATES` (`128`); valid configurations exceeding these
//!   bounds return `ErrorCode::InvalidParameter` with `RefusalClass::MissingCapability`.
//! - Empty and unmatched semantics: `0` trajectories return empty vectors; `0`-point trajectories emit
//!   `log_likelihood = 0.0` and `broken_transitions = 0`; unmatched pings emit `-1` edge ID and `NaN`
//!   snapped coordinates; trajectories with zero matched pings emit `-INFINITY` `log_likelihood`.
//! - Launch geometry derives strictly from runtime `HardwareProperties` (`multiprocessor_count`).

use crate::{skmob_gpu::coord_mode_code, CuDevicePtr, HardwareProperties};
use cugeo_mobility_core::{
    ErrorCode, MapMatchConfig, MobilityError, RefusalClass, Result, RoadNetworkCsr,
    TrajectoryBuffer,
};
use std::ffi::{c_int, c_uint, c_void};

/// Embedded NVRTC source for HMM candidate emission and batched CSR Viterbi decoding kernels.
pub const MAPMATCH_KERNEL_SRC: &str = include_str!("mapmatch_kernel.cu");

/// Stage-1 thread-per-ping candidate projection and emission log-likelihood kernel symbol.
pub const FN_HMM_CANDIDATES_EMISSION: &str = "hmm_candidates_emission_f64";

/// Stage-2 thread-per-trajectory CSR Viterbi decoding kernel symbol.
pub const FN_VITERBI_DECODE_CSR: &str = "viterbi_decode_csr_f64";

/// All NVRTC global entry points exported by `mapmatch_kernel.cu`.
pub const MAPMATCH_KERNEL_NAMES: [&str; 2] = [FN_HMM_CANDIDATES_EMISSION, FN_VITERBI_DECODE_CSR];

/// Maximum candidate segments per ping supported by thread-local storage in `mapmatch_kernel.cu`.
pub const MM_MAX_CANDIDATES: usize = 32;

/// Maximum settled/frontier Dijkstra states supported by thread-local storage in `mapmatch_kernel.cu`.
pub const MM_MAX_DIJKSTRA_STATES: usize = 128;

/// Grid, block, and dynamic shared-memory byte budget computed from `HardwareProperties`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MapMatchLaunchConfig {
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

/// Compute 1-thread-per-ping launch geometry for `hmm_candidates_emission_f64` from `HardwareProperties`.
pub fn candidates_launch_config(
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

/// Compute 1-thread-per-trajectory launch geometry for `viterbi_decode_csr_f64` from `HardwareProperties`.
pub fn viterbi_launch_config(
    props: &HardwareProperties,
    num_trajs: usize,
) -> Result<MapMatchLaunchConfig> {
    let _ = check_i32_extent(num_trajs, "num_trajectories")?;
    let block_dim_x = props.block_threads(num_trajs);
    let grid_dim_x = (num_trajs as c_uint).div_ceil(block_dim_x).max(1);
    Ok(MapMatchLaunchConfig {
        grid_dim_x,
        block_dim_x,
        shared_mem_bytes: 0,
    })
}

/// Validate `MapMatchConfig`, coordinate-mode agreement, kernel capacity caps, and 32-bit index bounds.
///
/// Returns the flat `[num_points * max_candidates]` candidate/backpointer workspace length.
pub fn validate_map_match_inputs(
    buf: &TrajectoryBuffer,
    net: &RoadNetworkCsr,
    cfg: &MapMatchConfig,
) -> Result<usize> {
    cfg.validate()?;
    if buf.coord_mode() != net.coord_mode() {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "TrajectoryBuffer and RoadNetworkCsr must share the same CoordMode",
        ));
    }
    if cfg.max_candidates > MM_MAX_CANDIDATES {
        return Err(MobilityError {
            code: ErrorCode::InvalidParameter,
            refusal_class: RefusalClass::MissingCapability,
            detail: format!(
                "max_candidates ({}) exceeds GPU kernel cap ({MM_MAX_CANDIDATES})",
                cfg.max_candidates
            ),
        });
    }
    if cfg.max_settled_nodes > MM_MAX_DIJKSTRA_STATES {
        return Err(MobilityError {
            code: ErrorCode::InvalidParameter,
            refusal_class: RefusalClass::MissingCapability,
            detail: format!(
                "max_settled_nodes ({}) exceeds GPU kernel cap ({MM_MAX_DIJKSTRA_STATES})",
                cfg.max_settled_nodes
            ),
        });
    }

    let _ = check_i32_extent(buf.num_trajectories(), "num_trajectories")?;
    let _ = check_i32_extent(buf.num_points(), "num_points")?;
    let _ = check_i32_extent(net.num_edges(), "num_edges")?;
    let _ = u32::try_from(net.num_nodes()).map_err(|_| {
        MobilityError::new(
            ErrorCode::DeviceMemoryExhausted,
            format!("num_nodes {} exceeds 32-bit CSR node index range", net.num_nodes()),
        )
    })?;

    buf.num_points()
        .checked_mul(cfg.max_candidates)
        .ok_or_else(|| {
            MobilityError::new(
                ErrorCode::DeviceMemoryExhausted,
                "candidate workspace extent overflow",
            )
        })
}

/// Owned `cuLaunchKernel` argument block for `hmm_candidates_emission_f64`.
#[derive(Debug, Clone, Copy)]
pub struct CandidatesKernelArgs {
    pub num_points: c_int,
    pub num_edges: c_int,
    pub mode: c_int,
    pub max_candidates: c_int,
    pub search_radius_m: f64,
    pub sigma_z_m: f64,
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

impl CandidatesKernelArgs {
    #[allow(clippy::too_many_arguments)]
    pub fn from_buffers(
        num_points: usize,
        num_edges: usize,
        mode: cugeo_mobility_core::CoordMode,
        cfg: &MapMatchConfig,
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

    /// Validate device pointers required by `hmm_candidates_emission_f64` when `num_points > 0`.
    pub fn validate(&self) -> Result<()> {
        if self.num_points > 0
            && (self.ping_x == 0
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
                "hmm_candidates_emission_f64 requires non-null ping and candidate device buffers",
            ));
        }
        if self.num_points > 0
            && self.num_edges > 0
            && (self.edge_x1 == 0
                || self.edge_y1 == 0
                || self.edge_x2 == 0
                || self.edge_y2 == 0
                || self.edge_len_m == 0)
        {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "hmm_candidates_emission_f64 requires non-null road segment geometry buffers",
            ));
        }
        Ok(())
    }

    pub fn as_kernel_params(&mut self) -> [*mut c_void; 19] {
        [
            &mut self.num_points as *mut _ as *mut c_void,
            &mut self.num_edges as *mut _ as *mut c_void,
            &mut self.mode as *mut _ as *mut c_void,
            &mut self.max_candidates as *mut _ as *mut c_void,
            &mut self.search_radius_m as *mut _ as *mut c_void,
            &mut self.sigma_z_m as *mut _ as *mut c_void,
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

/// Owned `cuLaunchKernel` argument block for `viterbi_decode_csr_f64`.
#[derive(Debug, Clone, Copy)]
pub struct ViterbiKernelArgs {
    pub num_trajs: c_int,
    pub mode: c_int,
    pub max_candidates: c_int,
    pub beta_m: f64,
    pub max_detour_m: f64,
    pub max_settled_nodes: c_int,
    pub reverse_tolerance_m: f64,
    pub traj_offsets: CuDevicePtr,
    pub ping_x: CuDevicePtr,
    pub ping_y: CuDevicePtr,
    pub node_offsets: CuDevicePtr,
    pub csr_targets: CuDevicePtr,
    pub csr_weights_m: CuDevicePtr,
    pub edge_source: CuDevicePtr,
    pub edge_target: CuDevicePtr,
    pub edge_len_m: CuDevicePtr,
    pub cand_count: CuDevicePtr,
    pub cand_edge: CuDevicePtr,
    pub cand_offset_m: CuDevicePtr,
    pub cand_snap_x: CuDevicePtr,
    pub cand_snap_y: CuDevicePtr,
    pub cand_log_emission: CuDevicePtr,
    pub backptr_workspace: CuDevicePtr,
    pub out_matched_edge_ids: CuDevicePtr,
    pub out_snapped_x: CuDevicePtr,
    pub out_snapped_y: CuDevicePtr,
    pub out_log_likelihood: CuDevicePtr,
    pub out_broken_transitions: CuDevicePtr,
}

impl ViterbiKernelArgs {
    #[allow(clippy::too_many_arguments)]
    pub fn from_buffers(
        num_trajs: usize,
        mode: cugeo_mobility_core::CoordMode,
        cfg: &MapMatchConfig,
        traj_offsets: CuDevicePtr,
        ping_x: CuDevicePtr,
        ping_y: CuDevicePtr,
        node_offsets: CuDevicePtr,
        csr_targets: CuDevicePtr,
        csr_weights_m: CuDevicePtr,
        edge_source: CuDevicePtr,
        edge_target: CuDevicePtr,
        edge_len_m: CuDevicePtr,
        cand_count: CuDevicePtr,
        cand_edge: CuDevicePtr,
        cand_offset_m: CuDevicePtr,
        cand_snap_x: CuDevicePtr,
        cand_snap_y: CuDevicePtr,
        cand_log_emission: CuDevicePtr,
        backptr_workspace: CuDevicePtr,
        out_matched_edge_ids: CuDevicePtr,
        out_snapped_x: CuDevicePtr,
        out_snapped_y: CuDevicePtr,
        out_log_likelihood: CuDevicePtr,
        out_broken_transitions: CuDevicePtr,
    ) -> Self {
        Self {
            num_trajs: num_trajs as c_int,
            mode: coord_mode_code(mode),
            max_candidates: cfg.max_candidates as c_int,
            beta_m: cfg.beta_m,
            max_detour_m: cfg.max_detour_m,
            max_settled_nodes: cfg.max_settled_nodes as c_int,
            reverse_tolerance_m: cfg.reverse_tolerance_m,
            traj_offsets,
            ping_x,
            ping_y,
            node_offsets,
            csr_targets,
            csr_weights_m,
            edge_source,
            edge_target,
            edge_len_m,
            cand_count,
            cand_edge,
            cand_offset_m,
            cand_snap_x,
            cand_snap_y,
            cand_log_emission,
            backptr_workspace,
            out_matched_edge_ids,
            out_snapped_x,
            out_snapped_y,
            out_log_likelihood,
            out_broken_transitions,
        }
    }

    /// Validate device pointers required by `viterbi_decode_csr_f64` when `num_trajs > 0`.
    pub fn validate(&self) -> Result<()> {
        if self.num_trajs > 0
            && (self.traj_offsets == 0
                || self.ping_x == 0
                || self.ping_y == 0
                || self.node_offsets == 0
                || self.csr_targets == 0
                || self.csr_weights_m == 0
                || self.edge_source == 0
                || self.edge_target == 0
                || self.edge_len_m == 0
                || self.cand_count == 0
                || self.cand_edge == 0
                || self.cand_offset_m == 0
                || self.cand_snap_x == 0
                || self.cand_snap_y == 0
                || self.cand_log_emission == 0
                || self.backptr_workspace == 0
                || self.out_matched_edge_ids == 0
                || self.out_snapped_x == 0
                || self.out_snapped_y == 0
                || self.out_log_likelihood == 0
                || self.out_broken_transitions == 0)
        {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "viterbi_decode_csr_f64 requires non-null CSR, graph, workspace, and output device buffers",
            ));
        }
        Ok(())
    }

    pub fn as_kernel_params(&mut self) -> [*mut c_void; 28] {
        [
            &mut self.num_trajs as *mut _ as *mut c_void,
            &mut self.mode as *mut _ as *mut c_void,
            &mut self.max_candidates as *mut _ as *mut c_void,
            &mut self.beta_m as *mut _ as *mut c_void,
            &mut self.max_detour_m as *mut _ as *mut c_void,
            &mut self.max_settled_nodes as *mut _ as *mut c_void,
            &mut self.reverse_tolerance_m as *mut _ as *mut c_void,
            &mut self.traj_offsets as *mut _ as *mut c_void,
            &mut self.ping_x as *mut _ as *mut c_void,
            &mut self.ping_y as *mut _ as *mut c_void,
            &mut self.node_offsets as *mut _ as *mut c_void,
            &mut self.csr_targets as *mut _ as *mut c_void,
            &mut self.csr_weights_m as *mut _ as *mut c_void,
            &mut self.edge_source as *mut _ as *mut c_void,
            &mut self.edge_target as *mut _ as *mut c_void,
            &mut self.edge_len_m as *mut _ as *mut c_void,
            &mut self.cand_count as *mut _ as *mut c_void,
            &mut self.cand_edge as *mut _ as *mut c_void,
            &mut self.cand_offset_m as *mut _ as *mut c_void,
            &mut self.cand_snap_x as *mut _ as *mut c_void,
            &mut self.cand_snap_y as *mut _ as *mut c_void,
            &mut self.cand_log_emission as *mut _ as *mut c_void,
            &mut self.backptr_workspace as *mut _ as *mut c_void,
            &mut self.out_matched_edge_ids as *mut _ as *mut c_void,
            &mut self.out_snapped_x as *mut _ as *mut c_void,
            &mut self.out_snapped_y as *mut _ as *mut c_void,
            &mut self.out_log_likelihood as *mut _ as *mut c_void,
            &mut self.out_broken_transitions as *mut _ as *mut c_void,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cugeo_mobility_core::{CoordMode, RoadEdge};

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

        let cand_small = candidates_launch_config(&props_workstation, 239).unwrap();
        assert_eq!(cand_small.block_dim_x, 64);
        assert_eq!(cand_small.grid_dim_x, 4);
        assert_eq!(cand_small.shared_mem_bytes, 0);

        let cand_threshold = candidates_launch_config(&props_workstation, 240).unwrap();
        assert_eq!(cand_threshold.block_dim_x, 128);
        assert_eq!(cand_threshold.grid_dim_x, 2);

        let dc_small = viterbi_launch_config(&props_datacenter, 400).unwrap();
        assert_eq!(dc_small.block_dim_x, 64);
        assert_eq!(dc_small.grid_dim_x, 7);

        let dc_large = viterbi_launch_config(&props_datacenter, 10_000).unwrap();
        assert_eq!(dc_large.block_dim_x, 128);
        assert_eq!(dc_large.grid_dim_x, 79);

        let zero_cfg = viterbi_launch_config(&props_datacenter, 0).unwrap();
        assert_eq!(zero_cfg.grid_dim_x, 1);

        let overflow = (i32::MAX as usize) + 1;
        let err_cand = candidates_launch_config(&props_workstation, overflow).unwrap_err();
        assert_eq!(err_cand.code, ErrorCode::DeviceMemoryExhausted);
        assert_eq!(err_cand.refusal_class, RefusalClass::ResourceLimit);

        let err_vit = viterbi_launch_config(&props_workstation, overflow).unwrap_err();
        assert_eq!(err_vit.code, ErrorCode::DeviceMemoryExhausted);
        assert_eq!(err_vit.refusal_class, RefusalClass::ResourceLimit);
    }

    #[test]
    fn input_and_cap_validation_distinguishes_invalid_input_from_kernel_caps() {
        let edges = vec![RoadEdge::from_coords(
            CoordMode::PlanarMetres,
            0,
            1,
            0.0,
            0.0,
            100.0,
            0.0,
        )];
        let net = RoadNetworkCsr::new(2, edges, CoordMode::PlanarMetres).unwrap();

        let buf = TrajectoryBuffer::new(
            vec![0, 3],
            vec![10.0, 50.0, 90.0],
            vec![1.0, -1.0, 0.5],
            vec![0, 1_000_000_000, 2_000_000_000],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap();

        let exact_cap_cfg = MapMatchConfig {
            max_candidates: MM_MAX_CANDIDATES,
            max_settled_nodes: MM_MAX_DIJKSTRA_STATES,
            ..MapMatchConfig::default()
        };
        let ws = validate_map_match_inputs(&buf, &net, &exact_cap_cfg).unwrap();
        assert_eq!(ws, 3 * MM_MAX_CANDIDATES);

        let over_cand_cfg = MapMatchConfig {
            max_candidates: MM_MAX_CANDIDATES + 1,
            ..MapMatchConfig::default()
        };
        let err = validate_map_match_inputs(&buf, &net, &over_cand_cfg).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);
        assert_eq!(err.refusal_class, RefusalClass::MissingCapability);

        let over_settled_cfg = MapMatchConfig {
            max_settled_nodes: MM_MAX_DIJKSTRA_STATES + 1,
            ..MapMatchConfig::default()
        };
        let err = validate_map_match_inputs(&buf, &net, &over_settled_cfg).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);
        assert_eq!(err.refusal_class, RefusalClass::MissingCapability);

        let wgs_buf = TrajectoryBuffer::new(
            vec![0, 1],
            vec![-73.98],
            vec![40.75],
            vec![0],
            None,
            CoordMode::Wgs84Ellipsoid,
        )
        .unwrap();
        let err = validate_map_match_inputs(&wgs_buf, &net, &MapMatchConfig::default()).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);
        assert_eq!(err.refusal_class, RefusalClass::InvalidInput);

        for bad_sigma in [0.0, -2.0, f64::NAN, f64::INFINITY] {
            let bad_cfg = MapMatchConfig {
                sigma_z_m: bad_sigma,
                ..MapMatchConfig::default()
            };
            let err = validate_map_match_inputs(&buf, &net, &bad_cfg).unwrap_err();
            assert_eq!(err.code, ErrorCode::NonPositiveThreshold);
            assert_eq!(err.refusal_class, RefusalClass::InvalidInput);
        }

        let zero_cand_cfg = MapMatchConfig {
            max_candidates: 0,
            ..MapMatchConfig::default()
        };
        let err = validate_map_match_inputs(&buf, &net, &zero_cand_cfg).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);
        assert_eq!(err.refusal_class, RefusalClass::InvalidInput);
    }

    #[test]
    fn nvrtc_symbols_constants_and_kernel_arg_layouts_match_cuda_abi() {
        for sym in MAPMATCH_KERNEL_NAMES {
            let decl = format!("extern \"C\" __global__ void {sym}(");
            assert!(
                MAPMATCH_KERNEL_SRC.contains(&decl),
                "missing kernel entry declaration {decl:?} in mapmatch_kernel.cu"
            );
        }
        assert!(MAPMATCH_KERNEL_SRC.contains("#define MM_MAX_CANDIDATES 32"));
        assert!(MAPMATCH_KERNEL_SRC.contains("#define MM_MAX_DIJKSTRA_STATES 128"));
        assert!(MAPMATCH_KERNEL_SRC.contains("cugeo_mob_dist_m("));
        for line in MAPMATCH_KERNEL_SRC.lines() {
            assert!(
                !line.trim_start().starts_with("#include"),
                "mapmatch_kernel.cu must remain self-contained without #include directives"
            );
        }

        let cfg = MapMatchConfig::default();
        let mut cand_args = CandidatesKernelArgs::from_buffers(
            12,
            8,
            CoordMode::Wgs84Ellipsoid,
            &cfg,
            0x1000,
            0x1100,
            0x1200,
            0x1300,
            0x1400,
            0x1500,
            0x1600,
            0x1700,
            0x1800,
            0x1900,
            0x1a00,
            0x1b00,
            0x1c00,
        );
        cand_args.validate().unwrap();
        let cand_ptrs = cand_args.as_kernel_params();
        assert_eq!(cand_ptrs.len(), 19);
        let expected_cand_dptrs: [CuDevicePtr; 13] = [
            0x1000, 0x1100, 0x1200, 0x1300, 0x1400, 0x1500, 0x1600, 0x1700, 0x1800, 0x1900, 0x1a00,
            0x1b00, 0x1c00,
        ];
        for (slot, &expected) in expected_cand_dptrs.iter().enumerate() {
            let actual = unsafe { *(cand_ptrs[6 + slot] as *const CuDevicePtr) };
            assert_eq!(actual, expected, "CandidatesKernelArgs slot {}", 6 + slot);
        }

        let mut bad_cand = cand_args;
        bad_cand.out_cand_edge = 0;
        assert_eq!(bad_cand.validate().unwrap_err().code, ErrorCode::InvalidParameter);

        let mut vit_args = ViterbiKernelArgs::from_buffers(
            4,
            CoordMode::Wgs84Ellipsoid,
            &cfg,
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
            0x2d00,
            0x2e00,
            0x2f00,
            0x3000,
            0x3100,
            0x3200,
            0x3300,
            0x3400,
        );
        vit_args.validate().unwrap();
        let vit_ptrs = vit_args.as_kernel_params();
        assert_eq!(vit_ptrs.len(), 28);
        let expected_vit_dptrs: [CuDevicePtr; 21] = [
            0x2000, 0x2100, 0x2200, 0x2300, 0x2400, 0x2500, 0x2600, 0x2700, 0x2800, 0x2900, 0x2a00,
            0x2b00, 0x2c00, 0x2d00, 0x2e00, 0x2f00, 0x3000, 0x3100, 0x3200, 0x3300, 0x3400,
        ];
        for (slot, &expected) in expected_vit_dptrs.iter().enumerate() {
            let actual = unsafe { *(vit_ptrs[7 + slot] as *const CuDevicePtr) };
            assert_eq!(actual, expected, "ViterbiKernelArgs slot {}", 7 + slot);
        }

        let mut bad_vit = vit_args;
        bad_vit.edge_source = 0;
        assert_eq!(bad_vit.validate().unwrap_err().code, ErrorCode::InvalidParameter);
    }
}
