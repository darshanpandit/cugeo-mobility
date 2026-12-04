// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PyO3 native extension (`cugeo.mobility._rust`) dispatching to a cached `CudaMobilityContext`
//! when available and falling back to the parallel `cugeo-mobility-core` host engine when
//! `prefer_gpu` is `false` or no CUDA-capable device is present.
#![allow(clippy::type_complexity, clippy::too_many_arguments)]

use cugeo_mobility_core::{
    clean_speed_outliers, cluster_staypoints_dbscan, compute_kinematics, compute_ptrail_features,
    detect_staypoints_with_gap, generate_epr_trajectories, generate_triplegs_with_gap,
    generate_trips, gravity_flows_doubly_constrained, gravity_flows_singly_constrained,
    home_locations, jump_lengths_and_waiting_times, k_radius_of_gyration_m, location_entropies,
    map_match_trajectories, map_match_trajectories_indexed, max_distance_from_home_m,
    radiation_flows, radius_of_gyration_m, simplify_trajectories, smooth_kalman_rts,
    split_by_observation_gap, CoordMode, EprParams, ErrorCode, MapMatchConfig, MobilityError,
    RefusalClass, RoadEdge, RoadNetworkCsr, RoadSpatialGridCsr, SimplifyMethod, StayPoint,
    TrajectoryBuffer,
};
use cugeo_mobility_cuda::CudaMobilityContext;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::{Mutex, OnceLock};

static DEFAULT_CUDA_CTX: OnceLock<Mutex<Option<CudaMobilityContext>>> = OnceLock::new();

fn with_default_cuda_ctx<T>(
    f: impl FnOnce(&CudaMobilityContext) -> cugeo_mobility_core::Result<T>,
) -> Option<cugeo_mobility_core::Result<T>> {
    let lock = DEFAULT_CUDA_CTX.get_or_init(|| Mutex::new(CudaMobilityContext::open(0).ok()));
    let guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.as_ref().map(f)
}

fn dispatch_gpu_or_cpu<T>(
    prefer_gpu: bool,
    gpu_fn: impl FnOnce(&CudaMobilityContext) -> cugeo_mobility_core::Result<T>,
    cpu_fn: impl FnOnce() -> cugeo_mobility_core::Result<T>,
) -> cugeo_mobility_core::Result<T> {
    if prefer_gpu {
        if let Some(res) = with_default_cuda_ctx(gpu_fn) {
            match res {
                Ok(val) => return Ok(val),
                Err(err) if err.refusal_class == RefusalClass::MissingCapability => {}
                Err(err) => return Err(err),
            }
        }
    }
    cpu_fn()
}

const fn error_code_name(code: ErrorCode) -> &'static str {
    match code {
        ErrorCode::EmptyOffsets => "EmptyOffsets",
        ErrorCode::NonMonotonicOffsets => "NonMonotonicOffsets",
        ErrorCode::LengthMismatch => "LengthMismatch",
        ErrorCode::NonFiniteCoordinate => "NonFiniteCoordinate",
        ErrorCode::OutOfDomainGeodetic => "OutOfDomainGeodetic",
        ErrorCode::DecreasingTimestamp => "DecreasingTimestamp",
        ErrorCode::NonPositiveThreshold => "NonPositiveThreshold",
        ErrorCode::InvalidParameter => "InvalidParameter",
        ErrorCode::CudaDriverUnavailable => "CudaDriverUnavailable",
        ErrorCode::NvrtcUnavailable => "NvrtcUnavailable",
        ErrorCode::NoCapableGpu => "NoCapableGpu",
        ErrorCode::CudaCompilationFailed => "CudaCompilationFailed",
        ErrorCode::CudaRuntimeFailure => "CudaRuntimeFailure",
        ErrorCode::DeviceMemoryExhausted => "DeviceMemoryExhausted",
    }
}

fn parse_error_code(raw: &str) -> Option<ErrorCode> {
    match raw {
        "EmptyOffsets" => Some(ErrorCode::EmptyOffsets),
        "NonMonotonicOffsets" => Some(ErrorCode::NonMonotonicOffsets),
        "LengthMismatch" => Some(ErrorCode::LengthMismatch),
        "NonFiniteCoordinate" => Some(ErrorCode::NonFiniteCoordinate),
        "OutOfDomainGeodetic" => Some(ErrorCode::OutOfDomainGeodetic),
        "DecreasingTimestamp" => Some(ErrorCode::DecreasingTimestamp),
        "NonPositiveThreshold" => Some(ErrorCode::NonPositiveThreshold),
        "InvalidParameter" => Some(ErrorCode::InvalidParameter),
        "CudaDriverUnavailable" => Some(ErrorCode::CudaDriverUnavailable),
        "NvrtcUnavailable" => Some(ErrorCode::NvrtcUnavailable),
        "NoCapableGpu" => Some(ErrorCode::NoCapableGpu),
        "CudaCompilationFailed" => Some(ErrorCode::CudaCompilationFailed),
        "CudaRuntimeFailure" => Some(ErrorCode::CudaRuntimeFailure),
        "DeviceMemoryExhausted" => Some(ErrorCode::DeviceMemoryExhausted),
        _ => None,
    }
}

const fn refusal_class_name(rc: RefusalClass) -> &'static str {
    match rc {
        RefusalClass::InvalidInput => "InvalidInput",
        RefusalClass::UnsupportedMeaning => "UnsupportedMeaning",
        RefusalClass::MissingCapability => "MissingCapability",
        RefusalClass::ResourceLimit => "ResourceLimit",
    }
}

fn parse_refusal_class(raw: &str) -> Option<RefusalClass> {
    match raw {
        "InvalidInput" => Some(RefusalClass::InvalidInput),
        "UnsupportedMeaning" => Some(RefusalClass::UnsupportedMeaning),
        "MissingCapability" => Some(RefusalClass::MissingCapability),
        "ResourceLimit" => Some(RefusalClass::ResourceLimit),
        _ => None,
    }
}

/// Structured exception carrying `code` (`ErrorCode`), `refusal_class` (`RefusalClass`), and `detail`.
#[pyclass(extends = PyValueError)]
pub struct PyMobilityError {
    #[pyo3(get)]
    pub code: &'static str,
    #[pyo3(get)]
    pub refusal_class: &'static str,
    #[pyo3(get)]
    pub detail: String,
}

#[pymethods]
impl PyMobilityError {
    #[new]
    #[pyo3(signature = (code, detail, refusal_class=None))]
    pub fn new(code: &str, detail: String, refusal_class: Option<&str>) -> PyResult<Self> {
        let parsed_code = parse_error_code(code).ok_or_else(|| {
            PyValueError::new_err(format!("unrecognized ErrorCode variant: {code:?}"))
        })?;
        let parsed_rc = match refusal_class {
            Some(rc) => parse_refusal_class(rc).ok_or_else(|| {
                PyValueError::new_err(format!("unrecognized RefusalClass variant: {rc:?}"))
            })?,
            None => parsed_code.refusal_class(),
        };
        Ok(Self {
            code: error_code_name(parsed_code),
            refusal_class: refusal_class_name(parsed_rc),
            detail,
        })
    }

    fn __str__(&self) -> String {
        format!("{} ({}): {}", self.code, self.refusal_class, self.detail)
    }
}

fn to_py_err(py: Python<'_>, e: MobilityError) -> PyErr {
    let code_str = error_code_name(e.code);
    let rc_str = refusal_class_name(e.refusal_class);
    let msg = format!("{code_str} ({rc_str}): {}", e.detail);
    match Bound::new(
        py,
        PyMobilityError {
            code: code_str,
            refusal_class: rc_str,
            detail: e.detail,
        },
    ) {
        Ok(bound) => {
            let _ = bound.setattr("args", (msg,));
            PyErr::from_value(bound.into_any())
        }
        Err(err) => err,
    }
}

fn parse_mode(py: Python<'_>, mode: &str) -> PyResult<CoordMode> {
    match mode {
        "planar" => Ok(CoordMode::PlanarMetres),
        "wgs84" | "sphere" => Ok(CoordMode::Wgs84Sphere),
        "ellipsoid" | "wgs84_ellipsoid" => Ok(CoordMode::Wgs84Ellipsoid),
        _ => Err(to_py_err(
            py,
            MobilityError::new(
                ErrorCode::InvalidParameter,
                format!("coord_mode must be 'planar', 'wgs84', or 'wgs84_ellipsoid', got {mode:?}"),
            ),
        )),
    }
}

fn parse_simplify_method(py: Python<'_>, method: &str) -> PyResult<SimplifyMethod> {
    match method {
        "douglas_peucker" | "dp" => Ok(SimplifyMethod::DouglasPeucker),
        "tdtr" | "top_down_time_ratio" => Ok(SimplifyMethod::TopDownTimeRatio),
        _ => Err(to_py_err(
            py,
            MobilityError::new(
                ErrorCode::InvalidParameter,
                format!("method must be 'douglas_peucker' or 'tdtr', got {method:?}"),
            ),
        )),
    }
}

const fn mode_name(mode: CoordMode) -> &'static str {
    match mode {
        CoordMode::PlanarMetres => "planar",
        CoordMode::Wgs84Sphere => "wgs84",
        CoordMode::Wgs84Ellipsoid => "wgs84_ellipsoid",
    }
}

fn extract_f64_vec(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(buf) = PyBuffer::<f64>::get(obj) {
        if buf.dimensions() == 1 {
            if buf.item_count() == 0 {
                return Ok(Vec::new());
            }
            if let Some(cells) = buf.as_slice(py) {
                // SAFETY: `ReadOnlyCell<f64>` is `#[repr(transparent)]` over `f64`, the GIL is held,
                // and `to_vec()` copies immediately before any call back into Python.
                let slice =
                    unsafe { std::slice::from_raw_parts(cells.as_ptr().cast::<f64>(), cells.len()) };
                return Ok(slice.to_vec());
            }
            return buf.to_vec(py);
        }
    }
    obj.extract::<Vec<f64>>()
}

fn extract_i64_vec(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    if let Ok(buf) = PyBuffer::<i64>::get(obj) {
        if buf.dimensions() == 1 {
            if buf.item_count() == 0 {
                return Ok(Vec::new());
            }
            if let Some(cells) = buf.as_slice(py) {
                // SAFETY: `ReadOnlyCell<i64>` is `#[repr(transparent)]` over `i64`, the GIL is held,
                // and `to_vec()` copies immediately before any call back into Python.
                let slice =
                    unsafe { std::slice::from_raw_parts(cells.as_ptr().cast::<i64>(), cells.len()) };
                return Ok(slice.to_vec());
            }
            return buf.to_vec(py);
        }
    }
    obj.extract::<Vec<i64>>()
}

fn compact_from_mask(
    buf: &TrajectoryBuffer,
    mask: &[bool],
) -> cugeo_mobility_core::Result<TrajectoryBuffer> {
    let m = buf.num_trajectories();
    let n = buf.num_points();
    if mask.len() != n {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            format!("simplify mask length {} does not match point count {n}", mask.len()),
        ));
    }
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
        let start = src_off[ti] as usize;
        let end = src_off[ti + 1] as usize;
        for p in start..end {
            if mask[p] {
                sx.push(src_x[p]);
                sy.push(src_y[p]);
                st.push(src_t[p]);
            }
        }
        offsets.push(sx.len() as i64);
    }

    TrajectoryBuffer::new(
        offsets,
        sx,
        sy,
        st,
        Some(buf.traj_ids().to_vec()),
        buf.coord_mode(),
    )
}

#[pyclass]
pub struct PyTrajectoryBuffer {
    inner: TrajectoryBuffer,
}

#[pymethods]
impl PyTrajectoryBuffer {
    #[new]
    #[pyo3(signature = (traj_offsets, x, y, t_ns, coord_mode="wgs84", traj_ids=None))]
    pub fn new(
        py: Python<'_>,
        traj_offsets: &Bound<'_, PyAny>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        t_ns: &Bound<'_, PyAny>,
        coord_mode: &str,
        traj_ids: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mode = parse_mode(py, coord_mode)?;
        let offsets_vec = extract_i64_vec(py, traj_offsets)?;
        let x_vec = extract_f64_vec(py, x)?;
        let y_vec = extract_f64_vec(py, y)?;
        let t_vec = extract_i64_vec(py, t_ns)?;
        let ids_vec = traj_ids.map(|obj| extract_i64_vec(py, obj)).transpose()?;
        let inner = py
            .detach(|| TrajectoryBuffer::new(offsets_vec, x_vec, y_vec, t_vec, ids_vec, mode))
            .map_err(|e| to_py_err(py, e))?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (row_traj_ids, x, y, t_ns, coord_mode="wgs84"))]
    pub fn from_rows(
        py: Python<'_>,
        row_traj_ids: &Bound<'_, PyAny>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        t_ns: &Bound<'_, PyAny>,
        coord_mode: &str,
    ) -> PyResult<Self> {
        let mode = parse_mode(py, coord_mode)?;
        let ids_vec = extract_i64_vec(py, row_traj_ids)?;
        let x_vec = extract_f64_vec(py, x)?;
        let y_vec = extract_f64_vec(py, y)?;
        let t_vec = extract_i64_vec(py, t_ns)?;
        let inner = py
            .detach(|| TrajectoryBuffer::from_unsorted_rows(&ids_vec, &x_vec, &y_vec, &t_vec, mode))
            .map_err(|e| to_py_err(py, e))?;
        Ok(Self { inner })
    }

    #[getter]
    pub fn num_trajectories(&self) -> usize {
        self.inner.num_trajectories()
    }

    #[getter]
    pub fn num_points(&self) -> usize {
        self.inner.num_points()
    }

    #[getter]
    pub fn traj_offsets(&self) -> Vec<i64> {
        self.inner.traj_offsets().to_vec()
    }

    #[getter]
    pub fn x(&self) -> Vec<f64> {
        self.inner.x().to_vec()
    }

    #[getter]
    pub fn y(&self) -> Vec<f64> {
        self.inner.y().to_vec()
    }

    #[getter]
    pub fn t_ns(&self) -> Vec<i64> {
        self.inner.t_ns().to_vec()
    }

    #[getter]
    pub fn traj_ids(&self) -> Vec<i64> {
        self.inner.traj_ids().to_vec()
    }

    #[getter]
    pub fn coord_mode(&self) -> &'static str {
        mode_name(self.inner.coord_mode())
    }

    #[pyo3(signature = (prefer_gpu=true))]
    pub fn kinematics(
        &self,
        py: Python<'_>,
        prefer_gpu: bool,
    ) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
        let res = py
            .detach(|| {
                dispatch_gpu_or_cpu(
                    prefer_gpu,
                    |ctx| ctx.compute_kinematics(&self.inner),
                    || Ok(compute_kinematics(&self.inner)),
                )
            })
            .map_err(|e| to_py_err(py, e))?;
        Ok((
            res.step_dist_m,
            res.dt_s,
            res.speed_mps,
            res.accel_mps2,
            res.bearing_deg,
            res.total_length_m,
            res.duration_s,
        ))
    }

    #[pyo3(signature = (max_gap_ns, min_points=2))]
    pub fn split_by_observation_gap(
        &self,
        py: Python<'_>,
        max_gap_ns: i64,
        min_points: usize,
    ) -> PyResult<Self> {
        let out = py
            .detach(|| split_by_observation_gap(&self.inner, max_gap_ns, min_points))
            .map_err(|e| to_py_err(py, e))?;
        Ok(Self { inner: out })
    }

    #[pyo3(signature = (dist_threshold_m, min_duration_ns, include_last=false, prefer_gpu=true, max_gap_ns=None))]
    pub fn detect_staypoints(
        &self,
        py: Python<'_>,
        dist_threshold_m: f64,
        min_duration_ns: i64,
        include_last: bool,
        prefer_gpu: bool,
        max_gap_ns: Option<i64>,
    ) -> PyResult<Vec<(i64, f64, f64, i64, i64, usize)>> {
        let sps = py
            .detach(|| {
                dispatch_gpu_or_cpu(
                    prefer_gpu,
                    |ctx| {
                        ctx.detect_staypoints_with_gap(
                            &self.inner,
                            dist_threshold_m,
                            min_duration_ns,
                            max_gap_ns,
                            include_last,
                        )
                    },
                    || {
                        detect_staypoints_with_gap(
                            &self.inner,
                            dist_threshold_m,
                            min_duration_ns,
                            max_gap_ns,
                            include_last,
                        )
                    },
                )
            })
            .map_err(|e| to_py_err(py, e))?;
        Ok(sps
            .into_iter()
            .map(|s| (s.traj_id, s.x, s.y, s.started_at_ns, s.finished_at_ns, s.point_count))
            .collect())
    }

    #[pyo3(signature = (tolerance_m, method="douglas_peucker", prefer_gpu=true))]
    pub fn simplify(
        &self,
        py: Python<'_>,
        tolerance_m: f64,
        method: &str,
        prefer_gpu: bool,
    ) -> PyResult<(Self, Vec<bool>)> {
        let m = parse_simplify_method(py, method)?;
        if !tolerance_m.is_finite() || tolerance_m < 0.0 {
            return Err(to_py_err(
                py,
                MobilityError::new(
                    ErrorCode::NonPositiveThreshold,
                    "tolerance_m must be finite and >= 0",
                ),
            ));
        }
        let (simplified, mask) = py
            .detach(|| {
                if prefer_gpu {
                    if let Some(gpu_res) =
                        with_default_cuda_ctx(|ctx| ctx.simplify_trajectories(&self.inner, tolerance_m, m))
                    {
                        match gpu_res {
                            Ok(mask) => {
                                let compacted = compact_from_mask(&self.inner, &mask)?;
                                return Ok((compacted, mask));
                            }
                            Err(err) if err.refusal_class == RefusalClass::MissingCapability => {}
                            Err(err) => return Err(err),
                        }
                    }
                }
                simplify_trajectories(&self.inner, tolerance_m, m)
            })
            .map_err(|e| to_py_err(py, e))?;
        Ok((Self { inner: simplified }, mask))
    }

    #[pyo3(signature = (prefer_gpu=true))]
    pub fn radius_of_gyration(&self, py: Python<'_>, prefer_gpu: bool) -> PyResult<Vec<f64>> {
        py.detach(|| {
            dispatch_gpu_or_cpu(
                prefer_gpu,
                |ctx| ctx.radius_of_gyration_m(&self.inner),
                || Ok(radius_of_gyration_m(&self.inner)),
            )
        })
        .map_err(|e| to_py_err(py, e))
    }

    #[pyo3(signature = (num_nodes, edges, sigma_z_m=4.07, beta_m=5.0, search_radius_m=50.0, max_candidates=8, max_detour_m=500.0, prefer_gpu=true, use_spatial_grid=true))]
    #[allow(clippy::too_many_arguments)]
    pub fn map_match(
        &self,
        py: Python<'_>,
        num_nodes: usize,
        edges: Vec<(u32, u32, f64, f64, f64, f64)>,
        sigma_z_m: f64,
        beta_m: f64,
        search_radius_m: f64,
        max_candidates: usize,
        max_detour_m: f64,
        prefer_gpu: bool,
        use_spatial_grid: bool,
    ) -> PyResult<(Vec<i64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<u32>)> {
        let mode = self.inner.coord_mode();
        let res = py
            .detach(|| {
                let road_edges: Vec<RoadEdge> = edges
                    .into_iter()
                    .map(|(u, v, x1, y1, x2, y2)| RoadEdge::from_coords(mode, u, v, x1, y1, x2, y2))
                    .collect();
                let net = RoadNetworkCsr::new(num_nodes, road_edges, mode)?;
                let cfg = MapMatchConfig {
                    sigma_z_m,
                    beta_m,
                    search_radius_m,
                    max_candidates,
                    max_detour_m,
                    ..MapMatchConfig::default()
                };
                if use_spatial_grid {
                    if !search_radius_m.is_finite() || search_radius_m <= 0.0 {
                        return Err(MobilityError::new(
                            ErrorCode::NonPositiveThreshold,
                            "search_radius_m must be finite and > 0",
                        ));
                    }
                    let grid = RoadSpatialGridCsr::from_network(&net, search_radius_m)?;
                    dispatch_gpu_or_cpu(
                        prefer_gpu,
                        |ctx| ctx.map_match_trajectories_indexed(&self.inner, &net, &grid, &cfg),
                        || map_match_trajectories_indexed(&self.inner, &net, &grid, &cfg),
                    )
                } else {
                    dispatch_gpu_or_cpu(
                        prefer_gpu,
                        |ctx| ctx.map_match_trajectories(&self.inner, &net, &cfg),
                        || map_match_trajectories(&self.inner, &net, &cfg),
                    )
                }
            })
            .map_err(|e| to_py_err(py, e))?;
        Ok((
            res.matched_edge_ids,
            res.snapped_x,
            res.snapped_y,
            res.log_likelihood,
            res.broken_transitions,
        ))
    }

    #[pyo3(signature = (dist_threshold_m, min_duration_ns, include_last=false, max_gap_ns=None, min_points=2, prefer_gpu=true))]
    pub fn generate_triplegs(
        &self,
        py: Python<'_>,
        dist_threshold_m: f64,
        min_duration_ns: i64,
        include_last: bool,
        max_gap_ns: Option<i64>,
        min_points: usize,
        prefer_gpu: bool,
    ) -> PyResult<Self> {
        let out = py
            .detach(|| {
                let sps = dispatch_gpu_or_cpu(
                    prefer_gpu,
                    |ctx| {
                        ctx.detect_staypoints_with_gap(
                            &self.inner,
                            dist_threshold_m,
                            min_duration_ns,
                            max_gap_ns,
                            include_last,
                        )
                    },
                    || {
                        detect_staypoints_with_gap(
                            &self.inner,
                            dist_threshold_m,
                            min_duration_ns,
                            max_gap_ns,
                            include_last,
                        )
                    },
                )?;
                generate_triplegs_with_gap(&self.inner, &sps, max_gap_ns, min_points)
            })
            .map_err(|e| to_py_err(py, e))?;
        Ok(Self { inner: out })
    }

    #[pyo3(signature = (max_speed_mps, prefer_gpu=true))]
    pub fn clean_speed_outliers(
        &self,
        py: Python<'_>,
        max_speed_mps: f64,
        prefer_gpu: bool,
    ) -> PyResult<(Self, Vec<bool>)> {
        let (cleaned, mask) = py
            .detach(|| {
                dispatch_gpu_or_cpu(
                    prefer_gpu,
                    |ctx| ctx.clean_speed_outliers(&self.inner, max_speed_mps),
                    || clean_speed_outliers(&self.inner, max_speed_mps),
                )
            })
            .map_err(|e| to_py_err(py, e))?;
        Ok((Self { inner: cleaned }, mask))
    }

    #[pyo3(signature = (measurement_sigma_m=5.0, process_accel_sigma_mps2=1.0, prefer_gpu=true))]
    pub fn smooth_kalman_rts(
        &self,
        py: Python<'_>,
        measurement_sigma_m: f64,
        process_accel_sigma_mps2: f64,
        prefer_gpu: bool,
    ) -> PyResult<Self> {
        let smoothed = py
            .detach(|| {
                dispatch_gpu_or_cpu(
                    prefer_gpu,
                    |ctx| {
                        ctx.smooth_kalman_rts(
                            &self.inner,
                            measurement_sigma_m,
                            process_accel_sigma_mps2,
                        )
                    },
                    || {
                        smooth_kalman_rts(
                            &self.inner,
                            measurement_sigma_m,
                            process_accel_sigma_mps2,
                        )
                    },
                )
            })
            .map_err(|e| to_py_err(py, e))?;
        Ok(Self { inner: smoothed })
    }

    #[pyo3(signature = (prefer_gpu=true))]
    pub fn ptrail_features(
        &self,
        py: Python<'_>,
        prefer_gpu: bool,
    ) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
        let feat = py
            .detach(|| {
                dispatch_gpu_or_cpu(
                    prefer_gpu,
                    |ctx| ctx.compute_ptrail_features(&self.inner),
                    || Ok(compute_ptrail_features(&self.inner)),
                )
            })
            .map_err(|e| to_py_err(py, e))?;
        Ok((
            feat.jerk_mps3,
            feat.turn_angle_deg,
            feat.bearing_rate_dps,
            feat.straightness_index,
        ))
    }

    pub fn jump_lengths_and_waiting_times(&self, py: Python<'_>) -> (Vec<f64>, Vec<f64>) {
        py.detach(|| jump_lengths_and_waiting_times(&self.inner))
    }

    #[pyo3(signature = (loc_ids, k=2, prefer_gpu=true))]
    pub fn k_radius_of_gyration(
        &self,
        py: Python<'_>,
        loc_ids: &Bound<'_, PyAny>,
        k: usize,
        prefer_gpu: bool,
    ) -> PyResult<Vec<f64>> {
        let locs_vec = extract_i64_vec(py, loc_ids)?;
        py.detach(|| {
            dispatch_gpu_or_cpu(
                prefer_gpu,
                |ctx| {
                    ctx.k_radius_of_gyration_m(
                        self.inner.coord_mode(),
                        self.inner.traj_offsets(),
                        self.inner.x(),
                        self.inner.y(),
                        &locs_vec,
                        k,
                    )
                },
                || {
                    k_radius_of_gyration_m(
                        self.inner.coord_mode(),
                        self.inner.traj_offsets(),
                        self.inner.x(),
                        self.inner.y(),
                        &locs_vec,
                        k,
                    )
                },
            )
        })
        .map_err(|e| to_py_err(py, e))
    }

    #[pyo3(signature = (loc_ids, start_night_hour=22, end_night_hour=6, prefer_gpu=true))]
    pub fn home_locations(
        &self,
        py: Python<'_>,
        loc_ids: &Bound<'_, PyAny>,
        start_night_hour: u8,
        end_night_hour: u8,
        prefer_gpu: bool,
    ) -> PyResult<Vec<(i64, f64, f64)>> {
        let locs_vec = extract_i64_vec(py, loc_ids)?;
        py.detach(|| {
            dispatch_gpu_or_cpu(
                prefer_gpu,
                |ctx| {
                    ctx.home_locations(
                        self.inner.traj_offsets(),
                        self.inner.x(),
                        self.inner.y(),
                        self.inner.t_ns(),
                        &locs_vec,
                        start_night_hour,
                        end_night_hour,
                    )
                },
                || {
                    home_locations(
                        self.inner.traj_offsets(),
                        self.inner.x(),
                        self.inner.y(),
                        self.inner.t_ns(),
                        &locs_vec,
                        start_night_hour,
                        end_night_hour,
                    )
                },
            )
        })
        .map_err(|e| to_py_err(py, e))
    }

    #[pyo3(signature = (loc_ids, start_night_hour=22, end_night_hour=6, prefer_gpu=true))]
    pub fn max_distance_from_home(
        &self,
        py: Python<'_>,
        loc_ids: &Bound<'_, PyAny>,
        start_night_hour: u8,
        end_night_hour: u8,
        prefer_gpu: bool,
    ) -> PyResult<Vec<f64>> {
        let locs_vec = extract_i64_vec(py, loc_ids)?;
        py.detach(|| {
            dispatch_gpu_or_cpu(
                prefer_gpu,
                |ctx| {
                    ctx.max_distance_from_home_m(
                        self.inner.coord_mode(),
                        self.inner.traj_offsets(),
                        self.inner.x(),
                        self.inner.y(),
                        self.inner.t_ns(),
                        &locs_vec,
                        start_night_hour,
                        end_night_hour,
                    )
                },
                || {
                    max_distance_from_home_m(
                        self.inner.coord_mode(),
                        self.inner.traj_offsets(),
                        self.inner.x(),
                        self.inner.y(),
                        self.inner.t_ns(),
                        &locs_vec,
                        start_night_hour,
                        end_night_hour,
                    )
                },
            )
        })
        .map_err(|e| to_py_err(py, e))
    }
}

#[pyfunction]
#[pyo3(signature = (seq_offsets, loc_ids, prefer_gpu=true))]
pub fn compute_location_entropies(
    py: Python<'_>,
    seq_offsets: &Bound<'_, PyAny>,
    loc_ids: &Bound<'_, PyAny>,
    prefer_gpu: bool,
) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let offsets_vec = extract_i64_vec(py, seq_offsets)?;
    let locs_vec = extract_i64_vec(py, loc_ids)?;
    py.detach(|| {
        dispatch_gpu_or_cpu(
            prefer_gpu,
            |ctx| ctx.location_entropies(&offsets_vec, &locs_vec),
            || location_entropies(&offsets_vec, &locs_vec),
        )
    })
    .map_err(|e| to_py_err(py, e))
}

#[pyfunction]
#[pyo3(signature = (tile_x, tile_y, relevance, outflows, coord_mode="wgs84", min_flow=1e-9, prefer_gpu=true))]
pub fn compute_radiation_flows(
    py: Python<'_>,
    tile_x: &Bound<'_, PyAny>,
    tile_y: &Bound<'_, PyAny>,
    relevance: &Bound<'_, PyAny>,
    outflows: &Bound<'_, PyAny>,
    coord_mode: &str,
    min_flow: f64,
    prefer_gpu: bool,
) -> PyResult<Vec<(usize, usize, f64)>> {
    let mode = parse_mode(py, coord_mode)?;
    let tx = extract_f64_vec(py, tile_x)?;
    let ty = extract_f64_vec(py, tile_y)?;
    let rel = extract_f64_vec(py, relevance)?;
    let out = extract_f64_vec(py, outflows)?;
    py.detach(|| {
        dispatch_gpu_or_cpu(
            prefer_gpu,
            |ctx| ctx.radiation_flows(mode, &tx, &ty, &rel, &out, min_flow),
            || radiation_flows(mode, &tx, &ty, &rel, &out, min_flow),
        )
    })
    .map_err(|e| to_py_err(py, e))
}

#[pyfunction]
#[pyo3(signature = (tile_x, tile_y, relevance, outflows, dest_exp=1.0, deterrence_beta=1.0, power_law=true, coord_mode="wgs84", min_flow=1e-9, prefer_gpu=true))]
#[allow(clippy::too_many_arguments)]
pub fn compute_gravity_flows(
    py: Python<'_>,
    tile_x: &Bound<'_, PyAny>,
    tile_y: &Bound<'_, PyAny>,
    relevance: &Bound<'_, PyAny>,
    outflows: &Bound<'_, PyAny>,
    dest_exp: f64,
    deterrence_beta: f64,
    power_law: bool,
    coord_mode: &str,
    min_flow: f64,
    prefer_gpu: bool,
) -> PyResult<Vec<(usize, usize, f64)>> {
    let mode = parse_mode(py, coord_mode)?;
    let tx = extract_f64_vec(py, tile_x)?;
    let ty = extract_f64_vec(py, tile_y)?;
    let rel = extract_f64_vec(py, relevance)?;
    let out = extract_f64_vec(py, outflows)?;
    py.detach(|| {
        dispatch_gpu_or_cpu(
            prefer_gpu,
            |ctx| {
                ctx.gravity_flows_singly_constrained(
                    mode,
                    &tx,
                    &ty,
                    &rel,
                    &out,
                    dest_exp,
                    deterrence_beta,
                    power_law,
                    min_flow,
                )
            },
            || {
                gravity_flows_singly_constrained(
                    mode,
                    &tx,
                    &ty,
                    &rel,
                    &out,
                    dest_exp,
                    deterrence_beta,
                    power_law,
                    min_flow,
                )
            },
        )
    })
    .map_err(|e| to_py_err(py, e))
}

#[pyfunction]
#[pyo3(signature = (tile_x, tile_y, outflows, inflows, deterrence_beta=1.0, power_law=true, max_iters=300, tol=1e-7, coord_mode="wgs84", min_flow=1e-9, prefer_gpu=true))]
#[allow(clippy::too_many_arguments)]
pub fn compute_doubly_constrained_gravity_flows(
    py: Python<'_>,
    tile_x: &Bound<'_, PyAny>,
    tile_y: &Bound<'_, PyAny>,
    outflows: &Bound<'_, PyAny>,
    inflows: &Bound<'_, PyAny>,
    deterrence_beta: f64,
    power_law: bool,
    max_iters: usize,
    tol: f64,
    coord_mode: &str,
    min_flow: f64,
    prefer_gpu: bool,
) -> PyResult<Vec<(usize, usize, f64)>> {
    let mode = parse_mode(py, coord_mode)?;
    let tx = extract_f64_vec(py, tile_x)?;
    let ty = extract_f64_vec(py, tile_y)?;
    let out = extract_f64_vec(py, outflows)?;
    let inf = extract_f64_vec(py, inflows)?;
    py.detach(|| {
        dispatch_gpu_or_cpu(
            prefer_gpu,
            |ctx| {
                ctx.gravity_flows_doubly_constrained(
                    mode,
                    &tx,
                    &ty,
                    &out,
                    &inf,
                    deterrence_beta,
                    power_law,
                    max_iters,
                    tol,
                    min_flow,
                )
            },
            || {
                gravity_flows_doubly_constrained(
                    mode,
                    &tx,
                    &ty,
                    &out,
                    &inf,
                    deterrence_beta,
                    power_law,
                    max_iters,
                    tol,
                    min_flow,
                )
            },
        )
    })
    .map_err(|e| to_py_err(py, e))
}

#[pyfunction]
#[pyo3(signature = (x, y, epsilon_m, min_samples=1, coord_mode="wgs84", prefer_gpu=true))]
pub fn cluster_staypoints(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    epsilon_m: f64,
    min_samples: usize,
    coord_mode: &str,
    prefer_gpu: bool,
) -> PyResult<(Vec<i64>, Vec<(i64, f64, f64, usize)>)> {
    let mode = parse_mode(py, coord_mode)?;
    let xs = extract_f64_vec(py, x)?;
    let ys = extract_f64_vec(py, y)?;
    if xs.len() != ys.len() {
        return Err(to_py_err(
            py,
            MobilityError::new(
                ErrorCode::LengthMismatch,
                format!("x length ({}) must match y length ({})", xs.len(), ys.len()),
            ),
        ));
    }
    let (labels, clusters) = py
        .detach(|| {
            let sps: Vec<StayPoint> = xs
                .into_iter()
                .zip(ys)
                .enumerate()
                .map(|(i, (px, py_coord))| StayPoint {
                    traj_id: 0,
                    x: px,
                    y: py_coord,
                    started_at_ns: 0,
                    finished_at_ns: 0,
                    point_count: 1,
                    start_offset: i,
                    end_offset: i + 1,
                })
                .collect();
            dispatch_gpu_or_cpu(
                prefer_gpu,
                |ctx| ctx.cluster_staypoints_dbscan(mode, &sps, epsilon_m, min_samples),
                || cluster_staypoints_dbscan(mode, &sps, epsilon_m, min_samples),
            )
        })
        .map_err(|e| to_py_err(py, e))?;
    Ok((
        labels,
        clusters
            .into_iter()
            .map(|c| (c.location_id, c.center_x, c.center_y, c.staypoint_count))
            .collect(),
    ))
}

#[pyfunction]
#[pyo3(signature = (traj_ids, started_at_ns, finished_at_ns, activity_min_duration_ns, max_gap_ns))]
pub fn generate_trips_from_staypoints(
    py: Python<'_>,
    traj_ids: &Bound<'_, PyAny>,
    started_at_ns: &Bound<'_, PyAny>,
    finished_at_ns: &Bound<'_, PyAny>,
    activity_min_duration_ns: i64,
    max_gap_ns: i64,
) -> PyResult<Vec<(i64, i64, i64, i64, i64, i64, usize)>> {
    let tids = extract_i64_vec(py, traj_ids)?;
    let starts = extract_i64_vec(py, started_at_ns)?;
    let ends = extract_i64_vec(py, finished_at_ns)?;
    let n = tids.len();
    if starts.len() != n || ends.len() != n {
        return Err(to_py_err(
            py,
            MobilityError::new(
                ErrorCode::LengthMismatch,
                "traj_ids, started_at_ns, and finished_at_ns must have identical length",
            ),
        ));
    }
    let trips = py
        .detach(|| {
            let sps: Vec<StayPoint> = (0..n)
                .map(|i| StayPoint {
                    traj_id: tids[i],
                    x: 0.0,
                    y: 0.0,
                    started_at_ns: starts[i],
                    finished_at_ns: ends[i],
                    point_count: 1,
                    start_offset: i,
                    end_offset: i + 1,
                })
                .collect();
            generate_trips(&sps, activity_min_duration_ns, max_gap_ns)
        })
        .map_err(|e| to_py_err(py, e))?;
    Ok(trips
        .into_iter()
        .map(|tr| {
            (
                tr.trip_id,
                tr.traj_id,
                tr.origin_staypoint_idx.map_or(-1_i64, |v| v as i64),
                tr.destination_staypoint_idx.map_or(-1_i64, |v| v as i64),
                tr.started_at_ns,
                tr.finished_at_ns,
                tr.tripleg_count,
            )
        })
        .collect())
}

#[pyfunction]
#[pyo3(signature = (tile_x, tile_y, relevance, num_agents, t_start_ns, t_end_ns, rho=0.6, gamma=0.21, beta=0.8, tau_min_s=3600.0, max_wait_s=604800.0, spatial_exp=2.0, seed=42, coord_mode="wgs84", prefer_gpu=true))]
#[allow(clippy::too_many_arguments)]
pub fn simulate_epr_trajectories(
    py: Python<'_>,
    tile_x: &Bound<'_, PyAny>,
    tile_y: &Bound<'_, PyAny>,
    relevance: &Bound<'_, PyAny>,
    num_agents: usize,
    t_start_ns: i64,
    t_end_ns: i64,
    rho: f64,
    gamma: f64,
    beta: f64,
    tau_min_s: f64,
    max_wait_s: f64,
    spatial_exp: f64,
    seed: u64,
    coord_mode: &str,
    prefer_gpu: bool,
) -> PyResult<PyTrajectoryBuffer> {
    let mode = parse_mode(py, coord_mode)?;
    let tx = extract_f64_vec(py, tile_x)?;
    let ty = extract_f64_vec(py, tile_y)?;
    let rel = extract_f64_vec(py, relevance)?;
    let params = EprParams {
        rho,
        gamma,
        beta,
        tau_min_s,
        max_wait_s,
        spatial_exp,
    };
    let inner = py
        .detach(|| {
            dispatch_gpu_or_cpu(
                prefer_gpu,
                |ctx| {
                    ctx.generate_epr_trajectories(
                        mode, &tx, &ty, &rel, num_agents, t_start_ns, t_end_ns, &params, seed,
                    )
                },
                || {
                    generate_epr_trajectories(
                        mode, &tx, &ty, &rel, num_agents, t_start_ns, t_end_ns, &params, seed,
                    )
                },
            )
        })
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyTrajectoryBuffer { inner })
}

#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMobilityError>()?;
    m.add_class::<PyTrajectoryBuffer>()?;
    m.add_function(wrap_pyfunction!(compute_location_entropies, m)?)?;
    m.add_function(wrap_pyfunction!(compute_radiation_flows, m)?)?;
    m.add_function(wrap_pyfunction!(compute_gravity_flows, m)?)?;
    m.add_function(wrap_pyfunction!(
        compute_doubly_constrained_gravity_flows,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(cluster_staypoints, m)?)?;
    m.add_function(wrap_pyfunction!(generate_trips_from_staypoints, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_epr_trajectories, m)?)?;
    Ok(())
}
