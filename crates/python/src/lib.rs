// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PyO3 native extension (`cugeo.mobility._rust`) providing zero-copy Apache Arrow PyCapsule
//! interchange, native Rust Zstd Parquet I/O, reusable spatial-grid road networks, and
//! VRAM-resident `TrajectoryPipeline` dispatch to `cugeo-mobility-cuda` (with parallel Rayon CPU
//! fallback via `cugeo-mobility-core`).
#![allow(clippy::type_complexity, clippy::too_many_arguments)]

use arrow_array::ffi_stream::{FFI_ArrowArrayStream, RecordBatchStreamReader};
use arrow_array::{RecordBatch, RecordBatchIterator, RecordBatchReader};
use arrow_schema::Schema;
use cugeo_mobility_core::{
    clean_speed_outliers, cluster_staypoints_dbscan, compute_kinematics, compute_ptrail_features,
    coord_mode_from_str, coord_mode_to_str, detect_staypoints_with_gap, export_record_batch_ffi,
    flows_to_record_batch, generate_epr_trajectories, generate_triplegs_with_gap, generate_trips,
    gravity_flows_doubly_constrained, gravity_flows_singly_constrained, home_locations,
    import_record_batch_ffi, jump_lengths_and_waiting_times, k_radius_of_gyration_m,
    kinematics_points_to_record_batch, kinematics_summary_to_record_batch, location_entropies,
    locations_to_record_batch, map_match_to_record_batch, map_match_trajectories,
    map_match_trajectories_indexed, max_distance_from_home_m, ptrail_points_to_record_batch,
    ptrail_summary_to_record_batch, radiation_flows, radius_of_gyration_m,
    read_trajectories_parquet, record_batch_to_trajectory_buffer, simplify_trajectories,
    smooth_kalman_rts, split_by_observation_gap, staypoints_to_record_batch,
    trajectory_buffer_to_record_batch, trips_to_record_batch, write_trajectories_parquet,
    CoordMode, EprParams, ErrorCode, FFI_ArrowArray, FFI_ArrowSchema, MapMatchConfig,
    MobilityError, ParquetColumnSpec, RefusalClass, RoadEdge, RoadNetworkCsr, RoadSpatialGridCsr,
    SimplifyMethod, StayPoint, TrajectoryBuffer, COORD_MODE_METADATA_KEY,
};
use cugeo_mobility_cuda::{
    validate_simplify_tolerance, CudaMobilityContext, PipelineBackend, TrajectoryPipeline,
};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict};
use std::sync::{Mutex, OnceLock};

const TRAJ_ID_CANDIDATES: &[&str] = &["traj_id", "user_id", "uid", "id", "trajectory_id"];
const X_CANDIDATES: &[&str] = &["x", "lon", "lng", "longitude"];
const Y_CANDIDATES: &[&str] = &["y", "lat", "latitude"];
const T_CANDIDATES: &[&str] = &["t_ns", "t", "timestamp", "tracked_at", "datetime", "time"];

static DEFAULT_CUDA_CTX: OnceLock<Mutex<cugeo_mobility_core::Result<CudaMobilityContext>>> =
    OnceLock::new();

fn default_cuda_lock() -> &'static Mutex<cugeo_mobility_core::Result<CudaMobilityContext>> {
    DEFAULT_CUDA_CTX.get_or_init(|| Mutex::new(CudaMobilityContext::open(0)))
}

fn with_default_cuda_ctx<T>(
    f: impl FnOnce(&CudaMobilityContext) -> cugeo_mobility_core::Result<T>,
) -> Option<cugeo_mobility_core::Result<T>> {
    let guard = default_cuda_lock()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.as_ref().ok().map(f)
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

fn invalid_param_py(py: Python<'_>, detail: impl Into<String>) -> PyErr {
    to_py_err(py, MobilityError::new(ErrorCode::InvalidParameter, detail))
}

fn parse_mode(py: Python<'_>, mode: &str) -> PyResult<CoordMode> {
    coord_mode_from_str(mode).map_err(|_| {
        invalid_param_py(
            py,
            format!("coord_mode must be 'planar', 'wgs84', or 'wgs84_ellipsoid', got {mode:?}"),
        )
    })
}

fn parse_simplify_method(py: Python<'_>, method: &str) -> PyResult<SimplifyMethod> {
    match method {
        "douglas_peucker" | "dp" => Ok(SimplifyMethod::DouglasPeucker),
        "tdtr" | "top_down_time_ratio" => Ok(SimplifyMethod::TopDownTimeRatio),
        _ => Err(invalid_param_py(
            py,
            format!("method must be 'douglas_peucker' or 'tdtr', got {method:?}"),
        )),
    }
}

fn extract_f64_vec(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(buf) = PyBuffer::<f64>::get(obj) {
        if buf.dimensions() == 1 {
            if buf.item_count() == 0 {
                return Ok(Vec::new());
            }
            if let Some(cells) = buf.as_slice(py) {
                // SAFETY: `ReadOnlyCell<f64>` is `#[repr(transparent)]` over `f64`, the GIL is
                // held, and `to_vec()` copies immediately before any Python callback.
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
                // SAFETY: `ReadOnlyCell<i64>` is `#[repr(transparent)]` over `i64`, the GIL is
                // held, and `to_vec()` copies immediately before any Python callback.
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
            format!(
                "simplify mask length {} does not match point count {n}",
                mask.len()
            ),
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

/// Zero-copy Apache Arrow PyCapsule wrapper exposing `__arrow_c_schema__`, `__arrow_c_array__`,
/// and `__arrow_c_stream__` for direct consumption by PyArrow, Polars, and DuckDB.
#[pyclass(name = "PyArrowTableWrapper")]
pub struct PyArrowTableWrapper {
    batch: RecordBatch,
}

impl PyArrowTableWrapper {
    fn from_batch(batch: RecordBatch) -> Self {
        Self { batch }
    }
}

#[pymethods]
impl PyArrowTableWrapper {
    #[getter]
    pub fn num_rows(&self) -> usize {
        self.batch.num_rows()
    }

    #[getter]
    pub fn num_columns(&self) -> usize {
        self.batch.num_columns()
    }

    pub fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        let ffi_schema = FFI_ArrowSchema::try_from(self.batch.schema().as_ref())
            .map_err(|e| invalid_param_py(py, format!("Arrow schema export failed: {e}")))?;
        PyCapsule::new_with_value(py, ffi_schema, c"arrow_schema")
    }

    #[pyo3(signature = (requested_schema=None))]
    pub fn __arrow_c_array__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyCapsule>, Bound<'py, PyCapsule>)> {
        if requested_schema.is_some() {
            return Err(PyNotImplementedError::new_err(
                "requested_schema casting is not supported",
            ));
        }
        let (ffi_array, ffi_schema) =
            export_record_batch_ffi(&self.batch).map_err(|e| to_py_err(py, e))?;
        let schema_cap = PyCapsule::new_with_value(py, ffi_schema, c"arrow_schema")?;
        let array_cap = PyCapsule::new_with_value(py, ffi_array, c"arrow_array")?;
        Ok((schema_cap, array_cap))
    }

    #[pyo3(signature = (requested_schema=None))]
    pub fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        if requested_schema.is_some() {
            return Err(PyNotImplementedError::new_err(
                "requested_schema casting is not supported",
            ));
        }
        let schema = self.batch.schema();
        let reader = RecordBatchIterator::new(vec![Ok(self.batch.clone())], schema);
        let stream = FFI_ArrowArrayStream::new(Box::new(reader));
        PyCapsule::new_with_value(py, stream, c"arrow_array_stream")
    }
}

/// Zero-copy import of any object implementing the Apache Arrow PyCapsule interface
/// (`__arrow_c_stream__` or `__arrow_c_array__`) into Rust `arrow-array 60` `RecordBatch`es.
fn py_arrow_to_record_batches(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<Vec<RecordBatch>> {
    if obj.hasattr("__arrow_c_stream__")? {
        let cap_any = obj.call_method0("__arrow_c_stream__")?;
        let cap = cap_any.cast::<PyCapsule>().map_err(|_| {
            invalid_param_py(py, "__arrow_c_stream__() did not return a PyCapsule")
        })?;
        let raw_ptr = cap
            .pointer_checked(Some(c"arrow_array_stream"))
            .map_err(|e| invalid_param_py(py, format!("invalid arrow_array_stream capsule: {e}")))?;
        // SAFETY: Capsule name was verified as `"arrow_array_stream"` and `RecordBatchStreamReader::from_raw`
        // transfers ownership via `ptr::replace(..., empty())` so the capsule destructor won't double-release.
        let reader = unsafe {
            RecordBatchStreamReader::from_raw(raw_ptr.as_ptr().cast::<FFI_ArrowArrayStream>())
        }
        .map_err(|e| invalid_param_py(py, format!("Arrow stream import failed: {e}")))?;
        let schema = reader.schema();
        let mut batches = Vec::new();
        for batch_res in reader {
            let batch = batch_res.map_err(|e| {
                invalid_param_py(py, format!("Arrow stream batch decode failed: {e}"))
            })?;
            batches.push(batch);
        }
        if batches.is_empty() {
            batches.push(RecordBatch::new_empty(schema));
        }
        return Ok(batches);
    }

    if obj.hasattr("__arrow_c_array__")? {
        let pair = obj.call_method0("__arrow_c_array__")?;
        let (schema_any, array_any): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair.extract()?;
        let schema_cap = schema_any.cast::<PyCapsule>().map_err(|_| {
            invalid_param_py(py, "__arrow_c_array__()[0] is not a PyCapsule")
        })?;
        let array_cap = array_any.cast::<PyCapsule>().map_err(|_| {
            invalid_param_py(py, "__arrow_c_array__()[1] is not a PyCapsule")
        })?;
        let schema_ptr = schema_cap
            .pointer_checked(Some(c"arrow_schema"))
            .map_err(|e| invalid_param_py(py, format!("invalid arrow_schema capsule: {e}")))?;
        let array_ptr = array_cap
            .pointer_checked(Some(c"arrow_array"))
            .map_err(|e| invalid_param_py(py, format!("invalid arrow_array capsule: {e}")))?;
        // SAFETY: Both capsule names were verified; we move `FFI_ArrowArray` out by replacing with
        // `FFI_ArrowArray::empty()` so its capsule destructor is a no-op, while borrowing `FFI_ArrowSchema`
        // for the duration of `import_record_batch_ffi`.
        let ffi_array = unsafe {
            std::ptr::replace(
                array_ptr.as_ptr().cast::<FFI_ArrowArray>(),
                FFI_ArrowArray::empty(),
            )
        };
        let ffi_schema = unsafe { &*schema_ptr.as_ptr().cast::<FFI_ArrowSchema>() };
        let batch = unsafe { import_record_batch_ffi(ffi_array, ffi_schema) }
            .map_err(|e| to_py_err(py, e))?;
        return Ok(vec![batch]);
    }

    Err(invalid_param_py(
        py,
        "object must implement the Arrow PyCapsule interface (__arrow_c_stream__ or __arrow_c_array__)",
    ))
}

fn resolve_arrow_column(
    schema: &Schema,
    explicit: Option<&str>,
    candidates: &[&str],
    role: &str,
) -> cugeo_mobility_core::Result<String> {
    if let Some(name) = explicit {
        if schema.index_of(name).is_ok() {
            return Ok(name.to_string());
        }
        let available: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            format!(
                "specified {role} column '{name}' not found in Arrow schema (available: {available:?})"
            ),
        ));
    }
    for &cand in candidates {
        if schema.index_of(cand).is_ok() {
            return Ok(cand.to_string());
        }
    }
    for &cand in candidates {
        if let Some(field) = schema
            .fields()
            .iter()
            .find(|f| f.name().eq_ignore_ascii_case(cand))
        {
            return Ok(field.name().clone());
        }
    }
    let available: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    Err(MobilityError::new(
        ErrorCode::InvalidParameter,
        format!(
            "could not auto-detect {role} column from candidates {candidates:?} (available: {available:?})"
        ),
    ))
}

/// Report runtime CUDA device hardware capabilities or structured unavailability reason.
#[pyfunction]
pub fn gpu_info<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let guard = default_cuda_lock()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let dict = PyDict::new(py);
    match guard.as_ref() {
        Ok(ctx) => {
            dict.set_item("available", true)?;
            dict.set_item("device_ordinal", ctx.props.device_ordinal)?;
            dict.set_item("compute_major", ctx.props.compute_major)?;
            dict.set_item("compute_minor", ctx.props.compute_minor)?;
            dict.set_item("multiprocessor_count", ctx.props.multiprocessor_count)?;
            dict.set_item(
                "max_shared_mem_per_block",
                ctx.props.max_shared_mem_per_block,
            )?;
        }
        Err(err) => {
            dict.set_item("available", false)?;
            dict.set_item("error_code", error_code_name(err.code))?;
            dict.set_item("refusal_class", refusal_class_name(err.refusal_class))?;
            dict.set_item("reason", &err.detail)?;
        }
    }
    Ok(dict)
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

    #[staticmethod]
    #[pyo3(signature = (obj, traj_id_col=None, x_col=None, y_col=None, t_col=None, coord_mode=None))]
    pub fn from_arrow(
        py: Python<'_>,
        obj: &Bound<'_, PyAny>,
        traj_id_col: Option<&str>,
        x_col: Option<&str>,
        y_col: Option<&str>,
        t_col: Option<&str>,
        coord_mode: Option<&str>,
    ) -> PyResult<Self> {
        let batches = py_arrow_to_record_batches(py, obj)?;
        let schema = batches[0].schema();
        let mode = match coord_mode {
            Some(m) => parse_mode(py, m)?,
            None => match schema.metadata().get(COORD_MODE_METADATA_KEY) {
                Some(meta_mode) => coord_mode_from_str(meta_mode).map_err(|e| to_py_err(py, e))?,
                None => CoordMode::Wgs84Sphere,
            },
        };
        let tid_name = resolve_arrow_column(&schema, traj_id_col, TRAJ_ID_CANDIDATES, "traj_id")
            .map_err(|e| to_py_err(py, e))?;
        let x_name =
            resolve_arrow_column(&schema, x_col, X_CANDIDATES, "x").map_err(|e| to_py_err(py, e))?;
        let y_name =
            resolve_arrow_column(&schema, y_col, Y_CANDIDATES, "y").map_err(|e| to_py_err(py, e))?;
        let t_name =
            resolve_arrow_column(&schema, t_col, T_CANDIDATES, "t").map_err(|e| to_py_err(py, e))?;

        let inner = py
            .detach(|| {
                record_batch_to_trajectory_buffer(&batches, &tid_name, &x_name, &y_name, &t_name, mode)
            })
            .map_err(|e| to_py_err(py, e))?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (path, traj_id_col=None, x_col=None, y_col=None, t_col=None, coord_mode="wgs84"))]
    pub fn from_parquet(
        py: Python<'_>,
        path: &str,
        traj_id_col: Option<String>,
        x_col: Option<String>,
        y_col: Option<String>,
        t_col: Option<String>,
        coord_mode: &str,
    ) -> PyResult<Self> {
        let mode = parse_mode(py, coord_mode)?;
        let spec = ParquetColumnSpec {
            traj_id_col,
            x_col,
            y_col,
            t_col,
        };
        let inner = py
            .detach(|| read_trajectories_parquet(path, &spec, mode))
            .map_err(|e| to_py_err(py, e))?;
        Ok(Self { inner })
    }

    pub fn to_parquet(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        py.detach(|| write_trajectories_parquet(&self.inner, path))
            .map_err(|e| to_py_err(py, e))
    }

    pub fn to_arrow_capsule(&self, py: Python<'_>) -> PyResult<PyArrowTableWrapper> {
        let batch = py
            .detach(|| trajectory_buffer_to_record_batch(&self.inner))
            .map_err(|e| to_py_err(py, e))?;
        Ok(PyArrowTableWrapper::from_batch(batch))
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
    pub fn coord_mode(&self) -> &'static str {
        coord_mode_to_str(self.inner.coord_mode())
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

    #[pyo3(signature = (prefer_gpu=true))]
    pub fn kinematics_arrow(
        &self,
        py: Python<'_>,
        prefer_gpu: bool,
    ) -> PyResult<(PyArrowTableWrapper, PyArrowTableWrapper)> {
        let (pts, summary) = py
            .detach(|| {
                let res = dispatch_gpu_or_cpu(
                    prefer_gpu,
                    |ctx| ctx.compute_kinematics(&self.inner),
                    || Ok(compute_kinematics(&self.inner)),
                )?;
                let pts = kinematics_points_to_record_batch(&self.inner, &res)?;
                let summary = kinematics_summary_to_record_batch(&self.inner, &res)?;
                Ok((pts, summary))
            })
            .map_err(|e| to_py_err(py, e))?;
        Ok((
            PyArrowTableWrapper::from_batch(pts),
            PyArrowTableWrapper::from_batch(summary),
        ))
    }

    #[pyo3(signature = (prefer_gpu=true))]
    pub fn ptrail_arrow(
        &self,
        py: Python<'_>,
        prefer_gpu: bool,
    ) -> PyResult<(PyArrowTableWrapper, PyArrowTableWrapper)> {
        let (pts, summary) = py
            .detach(|| {
                let feat = dispatch_gpu_or_cpu(
                    prefer_gpu,
                    |ctx| ctx.compute_ptrail_features(&self.inner),
                    || Ok(compute_ptrail_features(&self.inner)),
                )?;
                let pts = ptrail_points_to_record_batch(&self.inner, &feat)?;
                let summary = ptrail_summary_to_record_batch(&self.inner, &feat)?;
                Ok((pts, summary))
            })
            .map_err(|e| to_py_err(py, e))?;
        Ok((
            PyArrowTableWrapper::from_batch(pts),
            PyArrowTableWrapper::from_batch(summary),
        ))
    }

    #[pyo3(signature = (max_gap_ns, min_points=2))]
    pub fn split_gaps(&self, py: Python<'_>, max_gap_ns: i64, min_points: usize) -> PyResult<Self> {
        let out = py
            .detach(|| split_by_observation_gap(&self.inner, max_gap_ns, min_points))
            .map_err(|e| to_py_err(py, e))?;
        Ok(Self { inner: out })
    }

    #[pyo3(signature = (max_speed_mps, prefer_gpu=true))]
    pub fn clean_outliers(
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

    #[pyo3(signature = (tolerance_m, method="tdtr", prefer_gpu=true))]
    pub fn simplify(
        &self,
        py: Python<'_>,
        tolerance_m: f64,
        method: &str,
        prefer_gpu: bool,
    ) -> PyResult<(Self, Vec<bool>)> {
        let m = parse_simplify_method(py, method)?;
        validate_simplify_tolerance(tolerance_m).map_err(|e| to_py_err(py, e))?;
        let (simplified, mask) = py
            .detach(|| {
                if prefer_gpu {
                    if let Some(gpu_res) = with_default_cuda_ctx(|ctx| {
                        ctx.simplify_trajectories(&self.inner, tolerance_m, m)
                    }) {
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

    #[pyo3(signature = (dist_threshold_m, min_duration_ns, max_gap_ns=None, include_last=false, prefer_gpu=true))]
    pub fn staypoints_arrow(
        &self,
        py: Python<'_>,
        dist_threshold_m: f64,
        min_duration_ns: i64,
        max_gap_ns: Option<i64>,
        include_last: bool,
        prefer_gpu: bool,
    ) -> PyResult<PyArrowTableWrapper> {
        let batch = py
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
                staypoints_to_record_batch(&sps)
            })
            .map_err(|e| to_py_err(py, e))?;
        Ok(PyArrowTableWrapper::from_batch(batch))
    }

    #[pyo3(signature = (dist_threshold_m, min_duration_ns, max_gap_ns=None, include_last=false, min_points=2, prefer_gpu=true))]
    pub fn triplegs(
        &self,
        py: Python<'_>,
        dist_threshold_m: f64,
        min_duration_ns: i64,
        max_gap_ns: Option<i64>,
        include_last: bool,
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

    #[pyo3(signature = (prefer_gpu=true))]
    pub fn gyration(&self, py: Python<'_>, prefer_gpu: bool) -> PyResult<Vec<f64>> {
        py.detach(|| {
            dispatch_gpu_or_cpu(
                prefer_gpu,
                |ctx| ctx.radius_of_gyration_m(&self.inner),
                || Ok(radius_of_gyration_m(&self.inner)),
            )
        })
        .map_err(|e| to_py_err(py, e))
    }

    #[pyo3(signature = (loc_ids, k=2, prefer_gpu=true))]
    pub fn k_gyration(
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

    pub fn jumps_and_waits(&self, py: Python<'_>) -> (Vec<f64>, Vec<f64>) {
        py.detach(|| jump_lengths_and_waiting_times(&self.inner))
    }

    #[pyo3(signature = (
        clean_max_speed_mps=None,
        kalman_measurement_sigma_m=None,
        kalman_process_accel_sigma_mps2=None,
        simplify_tolerance_m=None,
        simplify_method="tdtr",
        compute_kinematics=false,
        compute_ptrail=false,
        compute_gyration=false,
        staypoints_dist_m=None,
        staypoints_min_duration_ns=None,
        staypoints_max_gap_ns=None,
        staypoints_include_last=false,
        prefer_gpu=true,
    ))]
    pub fn run_pipeline(
        &self,
        py: Python<'_>,
        clean_max_speed_mps: Option<f64>,
        kalman_measurement_sigma_m: Option<f64>,
        kalman_process_accel_sigma_mps2: Option<f64>,
        simplify_tolerance_m: Option<f64>,
        simplify_method: &str,
        compute_kinematics: bool,
        compute_ptrail: bool,
        compute_gyration: bool,
        staypoints_dist_m: Option<f64>,
        staypoints_min_duration_ns: Option<i64>,
        staypoints_max_gap_ns: Option<i64>,
        staypoints_include_last: bool,
        prefer_gpu: bool,
    ) -> PyResult<(
        Self,
        Option<PyArrowTableWrapper>,
        Option<PyArrowTableWrapper>,
        Option<PyArrowTableWrapper>,
        Option<PyArrowTableWrapper>,
        Option<Vec<f64>>,
        Option<PyArrowTableWrapper>,
        &'static str,
        u64,
    )> {
        let mut pipeline = TrajectoryPipeline::new();
        if let Some(max_speed) = clean_max_speed_mps {
            pipeline = pipeline.clean_speed_outliers(max_speed);
        }
        match (kalman_measurement_sigma_m, kalman_process_accel_sigma_mps2) {
            (Some(meas), Some(proc_accel)) => {
                pipeline = pipeline.smooth_kalman_rts(meas, proc_accel);
            }
            (None, None) => {}
            _ => {
                return Err(invalid_param_py(
                    py,
                    "kalman_measurement_sigma_m and kalman_process_accel_sigma_mps2 must both be provided",
                ));
            }
        }
        if let Some(tol) = simplify_tolerance_m {
            let method = parse_simplify_method(py, simplify_method)?;
            pipeline = pipeline.simplify(tol, method);
        }
        if compute_kinematics {
            pipeline = pipeline.with_kinematics();
        }
        if compute_ptrail {
            pipeline = pipeline.with_ptrail();
        }
        if compute_gyration {
            pipeline = pipeline.with_gyration();
        }
        match (staypoints_dist_m, staypoints_min_duration_ns) {
            (Some(dist_m), Some(min_dur_ns)) => {
                pipeline = pipeline.with_staypoints(
                    dist_m,
                    min_dur_ns,
                    staypoints_max_gap_ns,
                    staypoints_include_last,
                );
            }
            (None, None) => {}
            _ => {
                return Err(invalid_param_py(
                    py,
                    "staypoints_dist_m and staypoints_min_duration_ns must both be provided",
                ));
            }
        }

        let (
            out_buf,
            kin_pts,
            kin_sum,
            ptrail_pts,
            ptrail_sum,
            gyr_opt,
            sps_batch,
            backend_str,
            intermediate_dtoh,
        ) = py
            .detach(|| -> cugeo_mobility_core::Result<_> {
                let out = if prefer_gpu {
                    let guard = default_cuda_lock()
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    match guard.as_ref() {
                        Ok(ctx) => match pipeline.run(&self.inner, Some(ctx)) {
                            Ok(val) => val,
                            Err(err) if err.refusal_class == RefusalClass::MissingCapability => {
                                pipeline.run(&self.inner, None)?
                            }
                            Err(err) => return Err(err),
                        },
                        Err(_) => pipeline.run(&self.inner, None)?,
                    }
                } else {
                    pipeline.run(&self.inner, None)?
                };

                let (kin_pts, kin_sum) = match &out.kinematics {
                    Some(k) => (
                        Some(kinematics_points_to_record_batch(&out.trajectories, k)?),
                        Some(kinematics_summary_to_record_batch(&out.trajectories, k)?),
                    ),
                    None => (None, None),
                };
                let (ptrail_pts, ptrail_sum) = match &out.ptrail {
                    Some(pt) => (
                        Some(ptrail_points_to_record_batch(&out.trajectories, pt)?),
                        Some(ptrail_summary_to_record_batch(&out.trajectories, pt)?),
                    ),
                    None => (None, None),
                };
                let sps_batch = match &out.staypoints {
                    Some(sps) => Some(staypoints_to_record_batch(sps)?),
                    None => None,
                };
                let backend_str = match out.backend {
                    PipelineBackend::CudaVram => "cuda_vram",
                    PipelineBackend::CpuRayon => "cpu_rayon",
                };
                Ok((
                    out.trajectories,
                    kin_pts,
                    kin_sum,
                    ptrail_pts,
                    ptrail_sum,
                    out.radius_of_gyration_m,
                    sps_batch,
                    backend_str,
                    out.intermediate_dtoh_count,
                ))
            })
            .map_err(|e| to_py_err(py, e))?;

        Ok((
            Self { inner: out_buf },
            kin_pts.map(PyArrowTableWrapper::from_batch),
            kin_sum.map(PyArrowTableWrapper::from_batch),
            ptrail_pts.map(PyArrowTableWrapper::from_batch),
            ptrail_sum.map(PyArrowTableWrapper::from_batch),
            gyr_opt,
            sps_batch.map(PyArrowTableWrapper::from_batch),
            backend_str,
            intermediate_dtoh,
        ))
    }
}

/// Reusable pre-indexed directed road network (`RoadNetworkCsr` + `RoadSpatialGridCsr`).
#[pyclass]
pub struct PyRoadNetwork {
    net: RoadNetworkCsr,
    grid: RoadSpatialGridCsr,
    cell_size_m: f64,
}

#[pymethods]
impl PyRoadNetwork {
    #[new]
    #[pyo3(signature = (num_nodes, edges, coord_mode="wgs84", cell_size_m=50.0))]
    pub fn new(
        py: Python<'_>,
        num_nodes: usize,
        edges: Vec<(u32, u32, f64, f64, f64, f64)>,
        coord_mode: &str,
        cell_size_m: f64,
    ) -> PyResult<Self> {
        let mode = parse_mode(py, coord_mode)?;
        let (net, grid) = py
            .detach(|| {
                let road_edges: Vec<RoadEdge> = edges
                    .into_iter()
                    .map(|(u, v, x1, y1, x2, y2)| RoadEdge::from_coords(mode, u, v, x1, y1, x2, y2))
                    .collect();
                let net = RoadNetworkCsr::new(num_nodes, road_edges, mode)?;
                let grid = RoadSpatialGridCsr::from_network(&net, cell_size_m)?;
                Ok((net, grid))
            })
            .map_err(|e| to_py_err(py, e))?;
        Ok(Self {
            net,
            grid,
            cell_size_m,
        })
    }

    #[getter]
    pub fn num_nodes(&self) -> usize {
        self.net.num_nodes()
    }

    #[getter]
    pub fn num_edges(&self) -> usize {
        self.net.num_edges()
    }

    #[getter]
    pub fn coord_mode(&self) -> &'static str {
        coord_mode_to_str(self.net.coord_mode())
    }

    #[getter]
    pub fn cell_size_m(&self) -> f64 {
        self.cell_size_m
    }

    #[pyo3(signature = (
        buf,
        sigma_z_m=4.07,
        beta_m=5.0,
        search_radius_m=50.0,
        max_candidates=8,
        max_detour_m=500.0,
        use_spatial_grid=true,
        prefer_gpu=true,
    ))]
    pub fn map_match(
        &self,
        py: Python<'_>,
        buf: &PyTrajectoryBuffer,
        sigma_z_m: f64,
        beta_m: f64,
        search_radius_m: f64,
        max_candidates: usize,
        max_detour_m: f64,
        use_spatial_grid: bool,
        prefer_gpu: bool,
    ) -> PyResult<(PyArrowTableWrapper, Vec<f64>, Vec<u32>)> {
        let (batch, log_likelihood, broken_transitions) = py
            .detach(|| {
                let cfg = MapMatchConfig {
                    sigma_z_m,
                    beta_m,
                    search_radius_m,
                    max_candidates,
                    max_detour_m,
                    ..MapMatchConfig::default()
                };
                let res = if use_spatial_grid {
                    dispatch_gpu_or_cpu(
                        prefer_gpu,
                        |ctx| {
                            ctx.map_match_trajectories_indexed(
                                &buf.inner, &self.net, &self.grid, &cfg,
                            )
                        },
                        || map_match_trajectories_indexed(&buf.inner, &self.net, &self.grid, &cfg),
                    )?
                } else {
                    dispatch_gpu_or_cpu(
                        prefer_gpu,
                        |ctx| ctx.map_match_trajectories(&buf.inner, &self.net, &cfg),
                        || map_match_trajectories(&buf.inner, &self.net, &cfg),
                    )?
                };
                let batch = map_match_to_record_batch(&buf.inner, &res)?;
                Ok((batch, res.log_likelihood, res.broken_transitions))
            })
            .map_err(|e| to_py_err(py, e))?;
        Ok((
            PyArrowTableWrapper::from_batch(batch),
            log_likelihood,
            broken_transitions,
        ))
    }
}

#[pyfunction]
#[pyo3(signature = (xs, ys, epsilon_m, min_samples=1, coord_mode="wgs84", prefer_gpu=true))]
pub fn cluster_locations_arrow(
    py: Python<'_>,
    xs: &Bound<'_, PyAny>,
    ys: &Bound<'_, PyAny>,
    epsilon_m: f64,
    min_samples: usize,
    coord_mode: &str,
    prefer_gpu: bool,
) -> PyResult<(Vec<i64>, PyArrowTableWrapper)> {
    let mode = parse_mode(py, coord_mode)?;
    let x_vec = extract_f64_vec(py, xs)?;
    let y_vec = extract_f64_vec(py, ys)?;
    if x_vec.len() != y_vec.len() {
        return Err(to_py_err(
            py,
            MobilityError::new(
                ErrorCode::LengthMismatch,
                format!(
                    "xs length ({}) must match ys length ({})",
                    x_vec.len(),
                    y_vec.len()
                ),
            ),
        ));
    }
    let (labels, batch) = py
        .detach(|| {
            let sps: Vec<StayPoint> = x_vec
                .into_iter()
                .zip(y_vec)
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
            let (labels, clusters) = dispatch_gpu_or_cpu(
                prefer_gpu,
                |ctx| ctx.cluster_staypoints_dbscan(mode, &sps, epsilon_m, min_samples),
                || cluster_staypoints_dbscan(mode, &sps, epsilon_m, min_samples),
            )?;
            let batch = locations_to_record_batch(&clusters)?;
            Ok((labels, batch))
        })
        .map_err(|e| to_py_err(py, e))?;
    Ok((labels, PyArrowTableWrapper::from_batch(batch)))
}

#[pyfunction]
#[pyo3(signature = (traj_ids, started_at_ns, finished_at_ns, activity_min_duration_ns, max_gap_ns))]
pub fn generate_trips_arrow(
    py: Python<'_>,
    traj_ids: &Bound<'_, PyAny>,
    started_at_ns: &Bound<'_, PyAny>,
    finished_at_ns: &Bound<'_, PyAny>,
    activity_min_duration_ns: i64,
    max_gap_ns: i64,
) -> PyResult<PyArrowTableWrapper> {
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
    let batch = py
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
            let trips = generate_trips(&sps, activity_min_duration_ns, max_gap_ns)?;
            trips_to_record_batch(&trips)
        })
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyArrowTableWrapper::from_batch(batch))
}

#[pyfunction]
#[pyo3(name = "location_entropies", signature = (seq_offsets, loc_ids, prefer_gpu=true))]
pub fn py_location_entropies(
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
pub fn radiation_flows_arrow(
    py: Python<'_>,
    tile_x: &Bound<'_, PyAny>,
    tile_y: &Bound<'_, PyAny>,
    relevance: &Bound<'_, PyAny>,
    outflows: &Bound<'_, PyAny>,
    coord_mode: &str,
    min_flow: f64,
    prefer_gpu: bool,
) -> PyResult<PyArrowTableWrapper> {
    let mode = parse_mode(py, coord_mode)?;
    let tx = extract_f64_vec(py, tile_x)?;
    let ty = extract_f64_vec(py, tile_y)?;
    let rel = extract_f64_vec(py, relevance)?;
    let out = extract_f64_vec(py, outflows)?;
    let batch = py
        .detach(|| {
            let flows = dispatch_gpu_or_cpu(
                prefer_gpu,
                |ctx| ctx.radiation_flows(mode, &tx, &ty, &rel, &out, min_flow),
                || radiation_flows(mode, &tx, &ty, &rel, &out, min_flow),
            )?;
            flows_to_record_batch(&flows)
        })
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyArrowTableWrapper::from_batch(batch))
}

#[pyfunction]
#[pyo3(signature = (tile_x, tile_y, relevance, outflows, dest_exp=1.0, deterrence_beta=1.0, power_law=true, coord_mode="wgs84", min_flow=1e-9, prefer_gpu=true))]
pub fn gravity_flows_arrow(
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
) -> PyResult<PyArrowTableWrapper> {
    let mode = parse_mode(py, coord_mode)?;
    let tx = extract_f64_vec(py, tile_x)?;
    let ty = extract_f64_vec(py, tile_y)?;
    let rel = extract_f64_vec(py, relevance)?;
    let out = extract_f64_vec(py, outflows)?;
    let batch = py
        .detach(|| {
            let flows = dispatch_gpu_or_cpu(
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
            )?;
            flows_to_record_batch(&flows)
        })
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyArrowTableWrapper::from_batch(batch))
}

#[pyfunction]
#[pyo3(signature = (tile_x, tile_y, outflows, inflows, deterrence_beta=1.0, power_law=true, max_iters=300, tol=1e-9, coord_mode="wgs84", min_flow=1e-9, prefer_gpu=true))]
pub fn sinkhorn_gravity_flows_arrow(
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
) -> PyResult<PyArrowTableWrapper> {
    let mode = parse_mode(py, coord_mode)?;
    let tx = extract_f64_vec(py, tile_x)?;
    let ty = extract_f64_vec(py, tile_y)?;
    let out = extract_f64_vec(py, outflows)?;
    let inf = extract_f64_vec(py, inflows)?;
    let batch = py
        .detach(|| {
            let flows = dispatch_gpu_or_cpu(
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
            )?;
            flows_to_record_batch(&flows)
        })
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyArrowTableWrapper::from_batch(batch))
}

#[pyfunction]
#[pyo3(signature = (
    tile_x,
    tile_y,
    relevance,
    num_agents,
    t_start_ns=0,
    t_end_ns=86_400_000_000_000,
    rho=0.6,
    gamma=0.21,
    beta=0.8,
    tau_min_s=3600.0,
    max_wait_s=604800.0,
    spatial_exp=2.0,
    seed=42,
    coord_mode="wgs84",
    prefer_gpu=true,
))]
pub fn simulate_epr(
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
    m.add_class::<PyArrowTableWrapper>()?;
    m.add_class::<PyTrajectoryBuffer>()?;
    m.add_class::<PyRoadNetwork>()?;
    m.add_function(wrap_pyfunction!(gpu_info, m)?)?;
    m.add_function(wrap_pyfunction!(cluster_locations_arrow, m)?)?;
    m.add_function(wrap_pyfunction!(generate_trips_arrow, m)?)?;
    m.add_function(wrap_pyfunction!(py_location_entropies, m)?)?;
    m.add_function(wrap_pyfunction!(radiation_flows_arrow, m)?)?;
    m.add_function(wrap_pyfunction!(gravity_flows_arrow, m)?)?;
    m.add_function(wrap_pyfunction!(sinkhorn_gravity_flows_arrow, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_epr, m)?)?;
    Ok(())
}
