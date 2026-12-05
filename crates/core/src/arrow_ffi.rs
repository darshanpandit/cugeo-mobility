// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Official Apache Arrow (`arrow-array` / `arrow-schema` / `arrow-data` 60) `RecordBatch`
//! conversions, C Data Interface FFI bridge, and zero-copy `ARROW_DEVICE_CUDA` descriptors
//! for `cugeo-mobility-cuda` and `NVIDIA/cugeo` interop.

use crate::buffer::TrajectoryBuffer;
use crate::error::{ErrorCode, MobilityError, Result};
use crate::geodesy::CoordMode;
use crate::kalman_ptrail::PtrailFeatures;
use crate::kinematics::KinematicsResult;
use crate::mapmatch::MapMatchResult;
use crate::staypoints::StayPoint;
use crate::trackintel::{LocationCluster, TripRecord};
use arrow_array::cast::AsArray;
use arrow_array::ffi::{from_ffi, to_ffi};
use arrow_array::types::{
    Float32Type, Float64Type, Int32Type, Int64Type, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, ArrayRef, Float64Array, Int64Array, RecordBatch, RecordBatchOptions, StructArray,
};
use arrow_buffer::alloc::Allocation;
use arrow_buffer::Buffer;
use arrow_data::ArrayData;
use arrow_schema::{ArrowError, DataType, Field, Schema, TimeUnit};
use std::any::Any;
use std::collections::HashMap;
use std::ffi::c_void;
use std::panic::RefUnwindSafe;
use std::ptr::{self, NonNull};
use std::sync::Arc;

pub use arrow_data::ffi::FFI_ArrowArray;
pub use arrow_data::ffi::FFI_ArrowArray as ArrowArray;
pub use arrow_schema::ffi::FFI_ArrowSchema;
pub use arrow_schema::ffi::FFI_ArrowSchema as ArrowSchema;

/// Apache Arrow C Device Data Interface device-type discriminant.
pub type ArrowDeviceType = i32;

/// Host CPU memory (`ARROW_DEVICE_CPU = 1`).
pub const ARROW_DEVICE_CPU: i32 = 1;
/// CUDA device global memory (`ARROW_DEVICE_CUDA = 2`).
pub const ARROW_DEVICE_CUDA: i32 = 2;
/// CUDA pinned host memory (`ARROW_DEVICE_CUDA_HOST = 3`).
pub const ARROW_DEVICE_CUDA_HOST: i32 = 3;
/// CUDA unified/managed memory (`ARROW_DEVICE_CUDA_MANAGED = 13`).
pub const ARROW_DEVICE_CUDA_MANAGED: i32 = 13;

/// Arrow schema metadata key recording the [`CoordMode`] of an exported trajectory table.
pub const COORD_MODE_METADATA_KEY: &str = "cugeo.coord_mode";

/// Timestamp Arrow format selector for CUDA device column exports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimestampFormat {
    /// Arrow `Timestamp(Nanosecond, None)` (`"tsn:"`).
    TimestampNs,
    /// Arrow `Int64` (`"l"`).
    Int64,
}

/// Canonical Apache Arrow C Device Data Interface array layout (`128` bytes on 64-bit targets).
#[repr(C)]
#[derive(Debug)]
pub struct ArrowDeviceArray {
    pub array: FFI_ArrowArray,
    pub device_id: i64,
    pub device_type: ArrowDeviceType,
    pub sync_event: *mut c_void,
    pub reserved: [i64; 3],
}

// SAFETY: `ArrowDeviceArray` transfers ownership of its embedded `FFI_ArrowArray` and opaque device event handle.
unsafe impl Send for ArrowDeviceArray {}

impl Default for ArrowDeviceArray {
    fn default() -> Self {
        Self {
            array: FFI_ArrowArray::empty(),
            device_id: -1,
            device_type: ARROW_DEVICE_CPU,
            sync_event: ptr::null_mut(),
            reserved: [0; 3],
        }
    }
}

impl ArrowDeviceArray {
    /// Wrap a host [`FFI_ArrowArray`] as an `ARROW_DEVICE_CPU` [`ArrowDeviceArray`].
    #[inline]
    pub fn from_host(array: FFI_ArrowArray) -> Self {
        Self {
            array,
            ..Self::default()
        }
    }

    #[inline]
    pub fn is_released(&self) -> bool {
        self.array.is_released()
    }
}

/// Owned Arrow C Device column bundle exported for a [`DeviceTrajectoryDescriptor`].
#[derive(Debug)]
pub struct ExportedDeviceTrajectoryColumns {
    pub traj_offsets: (FFI_ArrowSchema, ArrowDeviceArray),
    pub x: (FFI_ArrowSchema, ArrowDeviceArray),
    pub y: (FFI_ArrowSchema, ArrowDeviceArray),
    pub t_ns: (FFI_ArrowSchema, ArrowDeviceArray),
    pub traj_ids: Option<(FFI_ArrowSchema, ArrowDeviceArray)>,
}

/// Validated metadata and `CUdeviceptr` (`u64`) addresses for `ARROW_DEVICE_CUDA` CSR trajectory columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceTrajectoryDescriptor {
    pub device_id: i64,
    pub num_trajectories: usize,
    pub num_points: usize,
    pub traj_offsets_dptr: u64,
    pub x_dptr: u64,
    pub y_dptr: u64,
    pub t_ns_dptr: u64,
    pub traj_ids_dptr: Option<u64>,
    pub sync_event_addr: usize,
    pub coord_mode: CoordMode,
}

/// Retains a type-erased CUDA allocation owner inside an `arrow_buffer::Buffer` without host deallocation.
struct DeviceAllocationOwner {
    _owner: Arc<dyn Any + Send + Sync>,
}

impl RefUnwindSafe for DeviceAllocationOwner {}

#[inline]
fn invalid_param(detail: impl Into<String>) -> MobilityError {
    MobilityError::new(ErrorCode::InvalidParameter, detail)
}

#[inline]
fn arrow_err(err: ArrowError) -> MobilityError {
    invalid_param(format!("Arrow error: {err}"))
}

#[inline]
fn usize_to_i64(val: usize, label: &str) -> Result<i64> {
    i64::try_from(val).map_err(|_| invalid_param(format!("{label} value {val} exceeds i64::MAX")))
}

fn make_batch(fields: Vec<Field>, columns: Vec<ArrayRef>) -> Result<RecordBatch> {
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).map_err(arrow_err)
}

impl DeviceTrajectoryDescriptor {
    /// Validate CUDA device ordinal, CSR counts, 8-byte pointer alignment, and non-nullness of non-empty buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn validate(
        device_id: i64,
        num_trajectories: usize,
        num_points: usize,
        traj_offsets_dptr: u64,
        x_dptr: u64,
        y_dptr: u64,
        t_ns_dptr: u64,
        traj_ids_dptr: Option<u64>,
        sync_event_addr: usize,
        coord_mode: CoordMode,
    ) -> Result<Self> {
        if device_id < 0 || device_id > i32::MAX as i64 {
            return Err(invalid_param(format!(
                "CUDA device_id must be in 0..={}, got {device_id}",
                i32::MAX
            )));
        }
        let offsets_len = num_trajectories
            .checked_add(1)
            .ok_or_else(|| invalid_param("num_trajectories overflow"))?;
        if i64::try_from(offsets_len).is_err() || i64::try_from(num_points).is_err() {
            return Err(invalid_param("CSR count exceeds Arrow i64 length"));
        }
        let offsets_bytes = offsets_len
            .checked_mul(8)
            .ok_or_else(|| invalid_param("device offsets byte extent overflow"))?;
        let points_bytes = num_points
            .checked_mul(8)
            .ok_or_else(|| invalid_param("device points byte extent overflow"))?;
        let ids_bytes = num_trajectories
            .checked_mul(8)
            .ok_or_else(|| invalid_param("device traj_ids byte extent overflow"))?;

        let check_dptr = |dptr: u64, byte_len: usize, label: &str| -> Result<()> {
            if byte_len > 0 && dptr == 0 {
                return Err(invalid_param(format!(
                    "CUDA device pointer for '{label}' is null for non-empty column"
                )));
            }
            if (dptr & 7) != 0 {
                return Err(invalid_param(format!(
                    "CUDA device pointer 0x{dptr:x} for '{label}' is not 8-byte aligned"
                )));
            }
            if byte_len > 0 && dptr.checked_add(byte_len as u64).is_none() {
                return Err(invalid_param(format!(
                    "CUDA device address range overflow for '{label}'"
                )));
            }
            Ok(())
        };

        check_dptr(traj_offsets_dptr, offsets_bytes, "traj_offsets")?;
        check_dptr(x_dptr, points_bytes, "x")?;
        check_dptr(y_dptr, points_bytes, "y")?;
        check_dptr(t_ns_dptr, points_bytes, "t_ns")?;
        if let Some(ids_dptr) = traj_ids_dptr {
            check_dptr(ids_dptr, ids_bytes, "traj_ids")?;
        }

        Ok(Self {
            device_id,
            num_trajectories,
            num_points,
            traj_offsets_dptr,
            x_dptr,
            y_dptr,
            t_ns_dptr,
            traj_ids_dptr,
            sync_event_addr,
            coord_mode,
        })
    }

    #[inline]
    pub fn sync_event_ptr(&self) -> *mut c_void {
        self.sync_event_addr as *mut c_void
    }

    /// Export all device columns of `self` as owned `(FFI_ArrowSchema, ArrowDeviceArray)` pairs retaining `owner`.
    pub fn export_arrow_device_columns(
        &self,
        ts_format: TimestampFormat,
        owner: Arc<dyn Any + Send + Sync>,
    ) -> Result<ExportedDeviceTrajectoryColumns> {
        let alloc: Arc<dyn Allocation> = Arc::new(DeviceAllocationOwner { _owner: owner });
        let mk_col = |dtype: DataType,
                      name: &str,
                      len: usize,
                      dptr: u64|
         -> Result<(FFI_ArrowSchema, ArrowDeviceArray)> {
            let schema =
                FFI_ArrowSchema::try_from(&Field::new(name, dtype.clone(), false)).map_err(arrow_err)?;
            let byte_len = len
                .checked_mul(8)
                .ok_or_else(|| invalid_param(format!("CUDA column '{name}' byte length overflow")))?;
            let raw_ptr = if dptr == 0 {
                NonNull::<u64>::dangling().cast::<u8>()
            } else {
                NonNull::new(dptr as usize as *mut u8)
                    .ok_or_else(|| invalid_param(format!("CUDA device pointer for '{name}' is null")))?
            };
            // SAFETY: `FFI_ArrowArray::new` only stores `Buffer::as_ptr()` in the C ABI descriptor
            // and never dereferences the CUDA pointer on the host; dropping releases `alloc`.
            let dev_buf = unsafe { Buffer::from_custom_allocation(raw_ptr, byte_len, Arc::clone(&alloc)) };
            let data = unsafe { ArrayData::builder(dtype).len(len).add_buffer(dev_buf).build_unchecked() };
            let dev_array = ArrowDeviceArray {
                array: FFI_ArrowArray::new(&data),
                device_id: self.device_id,
                device_type: ARROW_DEVICE_CUDA,
                sync_event: self.sync_event_ptr(),
                reserved: [0; 3],
            };
            Ok((schema, dev_array))
        };

        let ts_type = match ts_format {
            TimestampFormat::TimestampNs => DataType::Timestamp(TimeUnit::Nanosecond, None),
            TimestampFormat::Int64 => DataType::Int64,
        };
        Ok(ExportedDeviceTrajectoryColumns {
            traj_offsets: mk_col(DataType::Int64, "traj_offsets", self.num_trajectories + 1, self.traj_offsets_dptr)?,
            x: mk_col(DataType::Float64, "x", self.num_points, self.x_dptr)?,
            y: mk_col(DataType::Float64, "y", self.num_points, self.y_dptr)?,
            t_ns: mk_col(ts_type, "t_ns", self.num_points, self.t_ns_dptr)?,
            traj_ids: match self.traj_ids_dptr {
                Some(dptr) => Some(mk_col(DataType::Int64, "traj_ids", self.num_trajectories, dptr)?),
                None => None,
            },
        })
    }

    /// Validate and extract a [`DeviceTrajectoryDescriptor`] from zero-offset `ARROW_DEVICE_CUDA`
    /// [`ArrowDeviceArray`] columns without dereferencing any device pointer on the host.
    ///
    /// # Safety
    /// Every `(FFI_ArrowSchema, ArrowDeviceArray)` host-side descriptor must conform to the
    /// Apache Arrow C Device Data Interface ABI.
    pub unsafe fn from_arrow_device_columns(
        traj_offsets: (&FFI_ArrowSchema, &ArrowDeviceArray),
        x: (&FFI_ArrowSchema, &ArrowDeviceArray),
        y: (&FFI_ArrowSchema, &ArrowDeviceArray),
        t_ns: (&FFI_ArrowSchema, &ArrowDeviceArray),
        traj_ids: Option<(&FFI_ArrowSchema, &ArrowDeviceArray)>,
        coord_mode: CoordMode,
    ) -> Result<Self> {
        let inspect = |schema: &FFI_ArrowSchema, dev: &ArrowDeviceArray, kind: &str| -> Result<(i64, usize, u64, usize)> {
            let dtype = DataType::try_from(schema).map_err(arrow_err)?;
            let dtype_ok = match kind {
                "i64" => matches!(dtype, DataType::Int64),
                "f64" => matches!(dtype, DataType::Float64),
                "ts" => matches!(dtype, DataType::Int64 | DataType::Timestamp(TimeUnit::Nanosecond, _)),
                _ => false,
            };
            if !dtype_ok {
                return Err(invalid_param(format!("unexpected Arrow DataType {dtype:?} for CUDA column")));
            }
            if dev.device_type != ARROW_DEVICE_CUDA {
                return Err(invalid_param(format!(
                    "expected ARROW_DEVICE_CUDA (2), got device_type={}",
                    dev.device_type
                )));
            }
            let a = &dev.array;
            if a.is_released() || a.num_buffers() != 2 || a.num_children() != 0 || a.dictionary().is_some() {
                return Err(invalid_param("malformed ArrowDeviceArray descriptor"));
            }
            if a.offset() != 0 {
                return Err(invalid_param("ARROW_DEVICE_CUDA CSR columns require ArrowArray offset == 0"));
            }
            let len = a.len();
            if i64::try_from(len).is_err() {
                return Err(invalid_param("ARROW_DEVICE_CUDA column length exceeds i64::MAX"));
            }
            match a.null_count_opt() {
                Some(0) => {}
                Some(_) => return Err(invalid_param("CUDA TrajectoryBuffer columns cannot contain NULL elements")),
                None if !a.buffer(0).is_null() && len > 0 => {
                    return Err(invalid_param(
                        "unverified CUDA validity bitmap (null_count == -1) rejected without device scan",
                    ));
                }
                None => {}
            }
            let base_dptr = a.buffer(1) as u64;
            let effective_dptr =
                if len == 0 && (base_dptr == 0 || base_dptr == std::mem::align_of::<u64>() as u64) {
                    0
                } else {
                    base_dptr
                };
            Ok((dev.device_id, len, effective_dptr, dev.sync_event as usize))
        };

        let (dev_off, off_len, off_dptr, mut sync_event_addr) = inspect(traj_offsets.0, traj_offsets.1, "i64")?;
        if off_len == 0 {
            return Err(MobilityError::new(
                ErrorCode::EmptyOffsets,
                "CUDA traj_offsets ArrowDeviceArray must have length >= 1",
            ));
        }
        let m = off_len - 1;

        let (dev_x, x_len, x_dptr, ev_x) = inspect(x.0, x.1, "f64")?;
        let (dev_y, y_len, y_dptr, ev_y) = inspect(y.0, y.1, "f64")?;
        let (dev_t, t_len, t_dptr, ev_t) = inspect(t_ns.0, t_ns.1, "ts")?;

        if dev_x != dev_off || dev_y != dev_off || dev_t != dev_off {
            return Err(invalid_param("ARROW_DEVICE_CUDA columns reside on mismatched device_id ordinals"));
        }
        if x_len != y_len || x_len != t_len {
            return Err(MobilityError::new(
                ErrorCode::LengthMismatch,
                format!("CUDA point column lengths ({x_len}, {y_len}, {t_len}) do not match"),
            ));
        }

        let mut merge_event = |ev: usize| -> Result<()> {
            if sync_event_addr == 0 {
                sync_event_addr = ev;
            } else if ev != 0 && ev != sync_event_addr {
                return Err(invalid_param("ARROW_DEVICE_CUDA columns carry conflicting non-null sync_event pointers"));
            }
            Ok(())
        };
        merge_event(ev_x)?;
        merge_event(ev_y)?;
        merge_event(ev_t)?;

        let ids_dptr = match traj_ids {
            Some((s, d)) => {
                let (dev_id, id_len, dptr, ev_id) = inspect(s, d, "i64")?;
                if dev_id != dev_off {
                    return Err(invalid_param("traj_ids resides on a mismatched CUDA device_id"));
                }
                if id_len != m {
                    return Err(MobilityError::new(
                        ErrorCode::LengthMismatch,
                        format!("CUDA traj_ids length {id_len} does not match trajectory count {m}"),
                    ));
                }
                merge_event(ev_id)?;
                Some(dptr)
            }
            None => None,
        };

        Self::validate(
            dev_off,
            m,
            x_len,
            off_dptr,
            x_dptr,
            y_dptr,
            t_dptr,
            ids_dptr,
            sync_event_addr,
            coord_mode,
        )
    }
}

/// Canonical string encoding for [`CoordMode`] stored in Arrow schema metadata (`cugeo.coord_mode`).
#[inline]
pub const fn coord_mode_to_str(mode: CoordMode) -> &'static str {
    match mode {
        CoordMode::PlanarMetres => "planar",
        CoordMode::Wgs84Sphere => "wgs84",
        CoordMode::Wgs84Ellipsoid => "wgs84_ellipsoid",
    }
}

/// Parse a [`CoordMode`] string from Arrow schema metadata or CLI/config inputs.
pub fn coord_mode_from_str(mode: &str) -> Result<CoordMode> {
    match mode {
        "planar" | "planar_metres" | "PlanarMetres" => Ok(CoordMode::PlanarMetres),
        "wgs84" | "sphere" | "wgs84_sphere" | "Wgs84Sphere" => Ok(CoordMode::Wgs84Sphere),
        "wgs84_ellipsoid" | "ellipsoid" | "Wgs84Ellipsoid" => Ok(CoordMode::Wgs84Ellipsoid),
        _ => Err(invalid_param(format!("unrecognized coord_mode '{mode}'"))),
    }
}

fn expand_traj_ids(buf: &TrajectoryBuffer) -> Vec<i64> {
    let mut out = Vec::with_capacity(buf.num_points());
    let offsets = buf.traj_offsets();
    let ids = buf.traj_ids();
    for ti in 0..buf.num_trajectories() {
        let count = (offsets[ti + 1] - offsets[ti]) as usize;
        out.extend(std::iter::repeat_n(ids[ti], count));
    }
    out
}

fn require_non_null_column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a ArrayRef> {
    let col = batch
        .column_by_name(name)
        .ok_or_else(|| invalid_param(format!("missing required column '{name}'")))?;
    if col.null_count() > 0 {
        return Err(invalid_param(format!(
            "column '{name}' contains {} null value(s)",
            col.null_count()
        )));
    }
    Ok(col)
}

fn append_traj_id_column(col: &ArrayRef, col_name: &str, out: &mut Vec<i64>) -> Result<()> {
    match col.data_type() {
        DataType::Int64 => out.extend_from_slice(col.as_primitive::<Int64Type>().values()),
        DataType::Int32 => out.extend(col.as_primitive::<Int32Type>().values().iter().map(|&v| v as i64)),
        DataType::UInt32 => out.extend(col.as_primitive::<UInt32Type>().values().iter().map(|&v| v as i64)),
        DataType::UInt64 => {
            for &v in col.as_primitive::<UInt64Type>().values().iter() {
                out.push(i64::try_from(v).map_err(|_| {
                    invalid_param(format!("traj_id value {v} in '{col_name}' exceeds i64::MAX"))
                })?);
            }
        }
        other => {
            return Err(invalid_param(format!(
                "column '{col_name}' has unsupported traj_id type {other:?}; expected Int64, Int32, UInt64, or UInt32"
            )));
        }
    }
    Ok(())
}

fn append_float_column(col: &ArrayRef, col_name: &str, out: &mut Vec<f64>) -> Result<()> {
    match col.data_type() {
        DataType::Float64 => out.extend_from_slice(col.as_primitive::<Float64Type>().values()),
        DataType::Float32 => out.extend(col.as_primitive::<Float32Type>().values().iter().map(|&v| v as f64)),
        other => {
            return Err(invalid_param(format!(
                "column '{col_name}' has unsupported coordinate type {other:?}; expected Float64 or Float32"
            )));
        }
    }
    Ok(())
}

fn append_scaled_timestamps(values: &[i64], scale: i64, unit: &str, col_name: &str, out: &mut Vec<i64>) -> Result<()> {
    for &v in values {
        out.push(v.checked_mul(scale).ok_or_else(|| {
            invalid_param(format!("{unit} timestamp {v} in '{col_name}' overflows i64 nanoseconds"))
        })?);
    }
    Ok(())
}

fn append_timestamp_ns_column(col: &ArrayRef, col_name: &str, out: &mut Vec<i64>) -> Result<()> {
    match col.data_type() {
        DataType::Int64 => out.extend_from_slice(col.as_primitive::<Int64Type>().values()),
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            out.extend_from_slice(col.as_primitive::<TimestampNanosecondType>().values());
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            append_scaled_timestamps(
                col.as_primitive::<TimestampMicrosecondType>().values(),
                1_000,
                "microsecond",
                col_name,
                out,
            )?;
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            append_scaled_timestamps(
                col.as_primitive::<TimestampMillisecondType>().values(),
                1_000_000,
                "millisecond",
                col_name,
                out,
            )?;
        }
        DataType::Timestamp(TimeUnit::Second, _) => {
            append_scaled_timestamps(
                col.as_primitive::<TimestampSecondType>().values(),
                1_000_000_000,
                "second",
                col_name,
                out,
            )?;
        }
        other => {
            return Err(invalid_param(format!(
                "column '{col_name}' has unsupported timestamp type {other:?}; expected Int64 or Timestamp(ns|us|ms|s)"
            )));
        }
    }
    Ok(())
}

/// Convert a [`TrajectoryBuffer`] into an Arrow [`RecordBatch`] with columns
/// `(traj_id: Int64, x: Float64, y: Float64, t_ns: Int64)` and schema metadata `cugeo.coord_mode`.
pub fn trajectory_buffer_to_record_batch(buf: &TrajectoryBuffer) -> Result<RecordBatch> {
    let metadata = HashMap::from([(
        COORD_MODE_METADATA_KEY.to_string(),
        coord_mode_to_str(buf.coord_mode()).to_string(),
    )]);
    let schema = Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("traj_id", DataType::Int64, false),
            Field::new("x", DataType::Float64, false),
            Field::new("y", DataType::Float64, false),
            Field::new("t_ns", DataType::Int64, false),
        ],
        metadata,
    ));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(expand_traj_ids(buf))) as ArrayRef,
            Arc::new(Float64Array::from(buf.x().to_vec())) as ArrayRef,
            Arc::new(Float64Array::from(buf.y().to_vec())) as ArrayRef,
            Arc::new(Int64Array::from(buf.t_ns().to_vec())) as ArrayRef,
        ],
    )
    .map_err(arrow_err)
}

/// Build a validated [`TrajectoryBuffer`] from one or more Arrow [`RecordBatch`]es.
///
/// Supports `Int64`/`Int32`/`UInt64`/`UInt32` for `traj_id_col`, `Float64`/`Float32` for
/// `x_col`/`y_col`, and `Int64` or `Timestamp(Nanosecond | Microsecond | Millisecond | Second, _)`
/// for `t_col`. Rejects nulls in required columns with [`ErrorCode::InvalidParameter`].
pub fn record_batch_to_trajectory_buffer(
    batches: &[RecordBatch],
    traj_id_col: &str,
    x_col: &str,
    y_col: &str,
    t_col: &str,
    mode: CoordMode,
) -> Result<TrajectoryBuffer> {
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let mut ids = Vec::with_capacity(total_rows);
    let mut xs = Vec::with_capacity(total_rows);
    let mut ys = Vec::with_capacity(total_rows);
    let mut ts = Vec::with_capacity(total_rows);

    for batch in batches {
        append_traj_id_column(require_non_null_column(batch, traj_id_col)?, traj_id_col, &mut ids)?;
        append_float_column(require_non_null_column(batch, x_col)?, x_col, &mut xs)?;
        append_float_column(require_non_null_column(batch, y_col)?, y_col, &mut ys)?;
        append_timestamp_ns_column(require_non_null_column(batch, t_col)?, t_col, &mut ts)?;
    }
    TrajectoryBuffer::from_unsorted_rows(&ids, &xs, &ys, &ts, mode)
}

/// Export a [`RecordBatch`] to the official Apache Arrow C Data Interface (`FFI_ArrowArray`, `FFI_ArrowSchema`).
///
/// Preserves top-level schema metadata (such as `cugeo.coord_mode`) on the exported `FFI_ArrowSchema`.
pub fn export_record_batch_ffi(batch: &RecordBatch) -> Result<(FFI_ArrowArray, FFI_ArrowSchema)> {
    let struct_array = StructArray::from(batch.clone());
    let (ffi_array, ffi_schema) = to_ffi(&struct_array.to_data()).map_err(arrow_err)?;
    if batch.schema().metadata().is_empty() {
        Ok((ffi_array, ffi_schema))
    } else {
        let schema_with_meta = FFI_ArrowSchema::try_from(batch.schema().as_ref()).map_err(arrow_err)?;
        Ok((ffi_array, schema_with_meta))
    }
}

/// Import a [`RecordBatch`] from the official Apache Arrow C Data Interface, preserving schema metadata.
///
/// # Safety
/// `array` and `schema` must conform to the Apache Arrow C Data Interface ABI and point to
/// valid host-resident memory buffers.
pub unsafe fn import_record_batch_ffi(
    array: FFI_ArrowArray,
    schema: &FFI_ArrowSchema,
) -> Result<RecordBatch> {
    if array.is_released() {
        return Err(invalid_param("FFI_ArrowArray has already been released"));
    }
    let parsed_schema = Schema::try_from(schema).map_err(arrow_err)?;
    if parsed_schema.fields().len() != array.num_children() {
        return Err(invalid_param(format!(
            "FFI_ArrowArray child count {} does not match schema field count {}",
            array.num_children(),
            parsed_schema.fields().len()
        )));
    }
    // SAFETY: Caller guarantees `array` and `schema` uphold the Arrow C Data Interface contract.
    let data = unsafe { from_ffi(array, schema) }.map_err(arrow_err)?;
    if !matches!(data.data_type(), DataType::Struct(_)) {
        return Err(invalid_param(format!(
            "expected Struct ArrayData for RecordBatch import, got {:?}",
            data.data_type()
        )));
    }
    let struct_array = StructArray::from(data);
    if struct_array.null_count() > 0 {
        return Err(invalid_param("top-level RecordBatch StructArray cannot contain null rows"));
    }
    let batch = RecordBatch::from(&struct_array);
    if parsed_schema.metadata().is_empty() {
        Ok(batch)
    } else {
        let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
        RecordBatch::try_new_with_options(Arc::new(parsed_schema), batch.columns().to_vec(), &options)
            .map_err(arrow_err)
    }
}

/// Export per-point kinematics (`traj_id`, `t_ns`, `step_dist_m`, `dt_s`, `speed_mps`, `accel_mps2`, `bearing_deg`).
pub fn kinematics_points_to_record_batch(
    buf: &TrajectoryBuffer,
    kin: &KinematicsResult,
) -> Result<RecordBatch> {
    let n = buf.num_points();
    if kin.step_dist_m.len() != n
        || kin.dt_s.len() != n
        || kin.speed_mps.len() != n
        || kin.accel_mps2.len() != n
        || kin.bearing_deg.len() != n
    {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            format!("KinematicsResult point columns do not match TrajectoryBuffer point count {n}"),
        ));
    }
    make_batch(
        vec![
            Field::new("traj_id", DataType::Int64, false),
            Field::new("t_ns", DataType::Int64, false),
            Field::new("step_dist_m", DataType::Float64, false),
            Field::new("dt_s", DataType::Float64, false),
            Field::new("speed_mps", DataType::Float64, false),
            Field::new("accel_mps2", DataType::Float64, false),
            Field::new("bearing_deg", DataType::Float64, false),
        ],
        vec![
            Arc::new(Int64Array::from(expand_traj_ids(buf))) as ArrayRef,
            Arc::new(Int64Array::from(buf.t_ns().to_vec())) as ArrayRef,
            Arc::new(Float64Array::from(kin.step_dist_m.clone())) as ArrayRef,
            Arc::new(Float64Array::from(kin.dt_s.clone())) as ArrayRef,
            Arc::new(Float64Array::from(kin.speed_mps.clone())) as ArrayRef,
            Arc::new(Float64Array::from(kin.accel_mps2.clone())) as ArrayRef,
            Arc::new(Float64Array::from(kin.bearing_deg.clone())) as ArrayRef,
        ],
    )
}

/// Export per-trajectory kinematic summary (`traj_id`, `point_count`, `total_length_m`, `duration_s`).
pub fn kinematics_summary_to_record_batch(
    buf: &TrajectoryBuffer,
    kin: &KinematicsResult,
) -> Result<RecordBatch> {
    let m = buf.num_trajectories();
    if kin.total_length_m.len() != m || kin.duration_s.len() != m {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            format!("KinematicsResult summary columns do not match trajectory count {m}"),
        ));
    }
    let offsets = buf.traj_offsets();
    let point_counts: Vec<i64> = (0..m).map(|ti| offsets[ti + 1] - offsets[ti]).collect();
    make_batch(
        vec![
            Field::new("traj_id", DataType::Int64, false),
            Field::new("point_count", DataType::Int64, false),
            Field::new("total_length_m", DataType::Float64, false),
            Field::new("duration_s", DataType::Float64, false),
        ],
        vec![
            Arc::new(Int64Array::from(buf.traj_ids().to_vec())) as ArrayRef,
            Arc::new(Int64Array::from(point_counts)) as ArrayRef,
            Arc::new(Float64Array::from(kin.total_length_m.clone())) as ArrayRef,
            Arc::new(Float64Array::from(kin.duration_s.clone())) as ArrayRef,
        ],
    )
}

/// Export per-point PTRAIL features (`traj_id`, `t_ns`, `jerk_mps3`, `turn_angle_deg`, `bearing_rate_dps`).
pub fn ptrail_points_to_record_batch(
    buf: &TrajectoryBuffer,
    feat: &PtrailFeatures,
) -> Result<RecordBatch> {
    let n = buf.num_points();
    if feat.jerk_mps3.len() != n || feat.turn_angle_deg.len() != n || feat.bearing_rate_dps.len() != n {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            format!("PtrailFeatures point columns do not match TrajectoryBuffer point count {n}"),
        ));
    }
    make_batch(
        vec![
            Field::new("traj_id", DataType::Int64, false),
            Field::new("t_ns", DataType::Int64, false),
            Field::new("jerk_mps3", DataType::Float64, false),
            Field::new("turn_angle_deg", DataType::Float64, false),
            Field::new("bearing_rate_dps", DataType::Float64, false),
        ],
        vec![
            Arc::new(Int64Array::from(expand_traj_ids(buf))) as ArrayRef,
            Arc::new(Int64Array::from(buf.t_ns().to_vec())) as ArrayRef,
            Arc::new(Float64Array::from(feat.jerk_mps3.clone())) as ArrayRef,
            Arc::new(Float64Array::from(feat.turn_angle_deg.clone())) as ArrayRef,
            Arc::new(Float64Array::from(feat.bearing_rate_dps.clone())) as ArrayRef,
        ],
    )
}

/// Export per-trajectory PTRAIL straightness summary (`traj_id`, `straightness_index`).
pub fn ptrail_summary_to_record_batch(
    buf: &TrajectoryBuffer,
    feat: &PtrailFeatures,
) -> Result<RecordBatch> {
    let m = buf.num_trajectories();
    if feat.straightness_index.len() != m {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            format!("PtrailFeatures straightness_index does not match trajectory count {m}"),
        ));
    }
    make_batch(
        vec![
            Field::new("traj_id", DataType::Int64, false),
            Field::new("straightness_index", DataType::Float64, false),
        ],
        vec![
            Arc::new(Int64Array::from(buf.traj_ids().to_vec())) as ArrayRef,
            Arc::new(Float64Array::from(feat.straightness_index.clone())) as ArrayRef,
        ],
    )
}

/// Export detected [`StayPoint`]s (`traj_id`, `x`, `y`, `started_at_ns`, `finished_at_ns`, `point_count`, `start_offset`, `end_offset`).
pub fn staypoints_to_record_batch(sps: &[StayPoint]) -> Result<RecordBatch> {
    let n = sps.len();
    let (mut traj_id, mut x, mut y) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    let (mut start_ns, mut end_ns) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let (mut pt_cnt, mut start_off, mut end_off) =
        (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));

    for sp in sps {
        traj_id.push(sp.traj_id);
        x.push(sp.x);
        y.push(sp.y);
        start_ns.push(sp.started_at_ns);
        end_ns.push(sp.finished_at_ns);
        pt_cnt.push(usize_to_i64(sp.point_count, "point_count")?);
        start_off.push(usize_to_i64(sp.start_offset, "start_offset")?);
        end_off.push(usize_to_i64(sp.end_offset, "end_offset")?);
    }
    make_batch(
        vec![
            Field::new("traj_id", DataType::Int64, false),
            Field::new("x", DataType::Float64, false),
            Field::new("y", DataType::Float64, false),
            Field::new("started_at_ns", DataType::Int64, false),
            Field::new("finished_at_ns", DataType::Int64, false),
            Field::new("point_count", DataType::Int64, false),
            Field::new("start_offset", DataType::Int64, false),
            Field::new("end_offset", DataType::Int64, false),
        ],
        vec![
            Arc::new(Int64Array::from(traj_id)) as ArrayRef,
            Arc::new(Float64Array::from(x)) as ArrayRef,
            Arc::new(Float64Array::from(y)) as ArrayRef,
            Arc::new(Int64Array::from(start_ns)) as ArrayRef,
            Arc::new(Int64Array::from(end_ns)) as ArrayRef,
            Arc::new(Int64Array::from(pt_cnt)) as ArrayRef,
            Arc::new(Int64Array::from(start_off)) as ArrayRef,
            Arc::new(Int64Array::from(end_off)) as ArrayRef,
        ],
    )
}

/// Export DBSCAN [`LocationCluster`]s (`location_id`, `center_x`, `center_y`, `staypoint_count`).
pub fn locations_to_record_batch(clusters: &[LocationCluster]) -> Result<RecordBatch> {
    let n = clusters.len();
    let (mut loc_id, mut cx, mut cy, mut count) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    for c in clusters {
        loc_id.push(c.location_id);
        cx.push(c.center_x);
        cy.push(c.center_y);
        count.push(usize_to_i64(c.staypoint_count, "staypoint_count")?);
    }
    make_batch(
        vec![
            Field::new("location_id", DataType::Int64, false),
            Field::new("center_x", DataType::Float64, false),
            Field::new("center_y", DataType::Float64, false),
            Field::new("staypoint_count", DataType::Int64, false),
        ],
        vec![
            Arc::new(Int64Array::from(loc_id)) as ArrayRef,
            Arc::new(Float64Array::from(cx)) as ArrayRef,
            Arc::new(Float64Array::from(cy)) as ArrayRef,
            Arc::new(Int64Array::from(count)) as ArrayRef,
        ],
    )
}

/// Export [`TripRecord`]s (`trip_id`, `traj_id`, nullable `origin_staypoint_idx`,
/// nullable `destination_staypoint_idx`, `started_at_ns`, `finished_at_ns`, `tripleg_count`).
pub fn trips_to_record_batch(trips: &[TripRecord]) -> Result<RecordBatch> {
    let n = trips.len();
    let (mut trip_id, mut traj_id) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let (mut origin_idx, mut dest_idx) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let (mut start_ns, mut end_ns, mut legs) =
        (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));

    for t in trips {
        trip_id.push(t.trip_id);
        traj_id.push(t.traj_id);
        origin_idx.push(t.origin_staypoint_idx.map(|i| usize_to_i64(i, "origin_staypoint_idx")).transpose()?);
        dest_idx.push(t.destination_staypoint_idx.map(|i| usize_to_i64(i, "destination_staypoint_idx")).transpose()?);
        start_ns.push(t.started_at_ns);
        end_ns.push(t.finished_at_ns);
        legs.push(usize_to_i64(t.tripleg_count, "tripleg_count")?);
    }
    make_batch(
        vec![
            Field::new("trip_id", DataType::Int64, false),
            Field::new("traj_id", DataType::Int64, false),
            Field::new("origin_staypoint_idx", DataType::Int64, true),
            Field::new("destination_staypoint_idx", DataType::Int64, true),
            Field::new("started_at_ns", DataType::Int64, false),
            Field::new("finished_at_ns", DataType::Int64, false),
            Field::new("tripleg_count", DataType::Int64, false),
        ],
        vec![
            Arc::new(Int64Array::from(trip_id)) as ArrayRef,
            Arc::new(Int64Array::from(traj_id)) as ArrayRef,
            Arc::new(Int64Array::from(origin_idx)) as ArrayRef,
            Arc::new(Int64Array::from(dest_idx)) as ArrayRef,
            Arc::new(Int64Array::from(start_ns)) as ArrayRef,
            Arc::new(Int64Array::from(end_ns)) as ArrayRef,
            Arc::new(Int64Array::from(legs)) as ArrayRef,
        ],
    )
}

/// Export OD flow triples `(origin_idx, dest_idx, flow)` (`origin_idx: Int64`, `dest_idx: Int64`, `flow: Float64`).
pub fn flows_to_record_batch(flows: &[(usize, usize, f64)]) -> Result<RecordBatch> {
    let n = flows.len();
    let (mut orig, mut dest, mut vals) =
        (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for &(i, j, f) in flows {
        orig.push(usize_to_i64(i, "origin_idx")?);
        dest.push(usize_to_i64(j, "dest_idx")?);
        vals.push(f);
    }
    make_batch(
        vec![
            Field::new("origin_idx", DataType::Int64, false),
            Field::new("dest_idx", DataType::Int64, false),
            Field::new("flow", DataType::Float64, false),
        ],
        vec![
            Arc::new(Int64Array::from(orig)) as ArrayRef,
            Arc::new(Int64Array::from(dest)) as ArrayRef,
            Arc::new(Float64Array::from(vals)) as ArrayRef,
        ],
    )
}

/// Export HMM [`MapMatchResult`] (`traj_id`, `t_ns`, `matched_edge_id: Int64`, `snapped_x: Float64`, `snapped_y: Float64`).
pub fn map_match_to_record_batch(buf: &TrajectoryBuffer, res: &MapMatchResult) -> Result<RecordBatch> {
    let n = buf.num_points();
    if res.traj_offsets != buf.traj_offsets()
        || res.matched_edge_ids.len() != n
        || res.snapped_x.len() != n
        || res.snapped_y.len() != n
    {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            format!("MapMatchResult does not match TrajectoryBuffer offsets or point count {n}"),
        ));
    }
    make_batch(
        vec![
            Field::new("traj_id", DataType::Int64, false),
            Field::new("t_ns", DataType::Int64, false),
            Field::new("matched_edge_id", DataType::Int64, false),
            Field::new("snapped_x", DataType::Float64, false),
            Field::new("snapped_y", DataType::Float64, false),
        ],
        vec![
            Arc::new(Int64Array::from(expand_traj_ids(buf))) as ArrayRef,
            Arc::new(Int64Array::from(buf.t_ns().to_vec())) as ArrayRef,
            Arc::new(Int64Array::from(res.matched_edge_ids.clone())) as ArrayRef,
            Arc::new(Float64Array::from(res.snapped_x.clone())) as ArrayRef,
            Arc::new(Float64Array::from(res.snapped_y.clone())) as ArrayRef,
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RefusalClass;
    use crate::kalman_ptrail::compute_ptrail_features;
    use crate::kinematics::compute_kinematics;
    use arrow_array::{
        Float32Array, Int32Array, TimestampMicrosecondArray, TimestampMillisecondArray,
        TimestampNanosecondArray, TimestampSecondArray, UInt32Array, UInt64Array,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct DropTracker {
        drops: Arc<AtomicUsize>,
    }

    impl Drop for DropTracker {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn c_abi_struct_sizes_match_canonical_arrow_layout() {
        if cfg!(target_pointer_width = "64") {
            assert_eq!(std::mem::size_of::<ArrowSchema>(), 72);
            assert_eq!(std::mem::size_of::<ArrowArray>(), 80);
            assert_eq!(std::mem::size_of::<FFI_ArrowSchema>(), 72);
            assert_eq!(std::mem::size_of::<FFI_ArrowArray>(), 80);
            assert_eq!(std::mem::size_of::<ArrowDeviceArray>(), 128);
        }
        assert!(ArrowDeviceArray::default().is_released());
    }

    #[test]
    fn trajectory_buffer_record_batch_and_c_data_ffi_round_trip() {
        let buf = TrajectoryBuffer::new(
            vec![0, 2, 5],
            vec![-73.985, -73.980, -73.990, -73.988, -73.985],
            vec![40.748, 40.752, 40.730, 40.735, 40.740],
            vec![1_000, 2_000, 100, 200, 300],
            Some(vec![10, 20]),
            CoordMode::Wgs84Sphere,
        )
        .unwrap();

        let batch = trajectory_buffer_to_record_batch(&buf).unwrap();
        assert_eq!(batch.num_rows(), 5);
        assert_eq!(
            batch.schema().metadata().get(COORD_MODE_METADATA_KEY).map(String::as_str),
            Some("wgs84")
        );

        let (ffi_arr, ffi_schema) = export_record_batch_ffi(&batch).unwrap();
        let imported = unsafe { import_record_batch_ffi(ffi_arr, &ffi_schema) }.unwrap();
        assert_eq!(imported, batch);
        assert_eq!(
            coord_mode_from_str(imported.schema().metadata()[COORD_MODE_METADATA_KEY].as_str()).unwrap(),
            CoordMode::Wgs84Sphere
        );

        let rebuilt = record_batch_to_trajectory_buffer(
            &[imported],
            "traj_id",
            "x",
            "y",
            "t_ns",
            CoordMode::Wgs84Sphere,
        )
        .unwrap();
        assert_eq!(rebuilt, buf);

        // Empty batch + host ArrowDeviceArray wrapper + non-struct / released rejection.
        let empty = TrajectoryBuffer::new(vec![0], vec![], vec![], vec![], None, CoordMode::PlanarMetres).unwrap();
        let empty_batch = trajectory_buffer_to_record_batch(&empty).unwrap();
        let (e_arr, e_schema) = export_record_batch_ffi(&empty_batch).unwrap();
        assert_eq!(unsafe { import_record_batch_ffi(e_arr, &e_schema) }.unwrap(), empty_batch);

        let (h_arr, _) = export_record_batch_ffi(&empty_batch).unwrap();
        let host_dev = ArrowDeviceArray::from_host(h_arr);
        assert_eq!(host_dev.device_type, ARROW_DEVICE_CPU);
        assert!(!host_dev.is_released());

        assert_eq!(
            unsafe { import_record_batch_ffi(FFI_ArrowArray::empty(), &ffi_schema) }.unwrap_err().code,
            ErrorCode::InvalidParameter
        );
        let (prim_arr, prim_schema) = to_ffi(&Int64Array::from(vec![1, 2]).to_data()).unwrap();
        assert_eq!(
            unsafe { import_record_batch_ffi(prim_arr, &prim_schema) }.unwrap_err().code,
            ErrorCode::InvalidParameter
        );
    }

    #[test]
    fn record_batch_import_supports_timestamp_units_integer_widths_and_float32() {
        let schema_ms = Arc::new(Schema::new(vec![
            Field::new("uid", DataType::Int32, false),
            Field::new("lon", DataType::Float32, false),
            Field::new("lat", DataType::Float32, false),
            Field::new("ts", DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())), false),
        ]));
        let b1 = RecordBatch::try_new(
            Arc::clone(&schema_ms),
            vec![
                Arc::new(Int32Array::from(vec![2, 1])) as ArrayRef,
                Arc::new(Float32Array::from(vec![20.0_f32, 10.0_f32])) as ArrayRef,
                Arc::new(Float32Array::from(vec![2.0_f32, 1.0_f32])) as ArrayRef,
                Arc::new(TimestampMillisecondArray::from(vec![5_000, 2_000]).with_timezone("UTC")) as ArrayRef,
            ],
        )
        .unwrap();
        let b2 = RecordBatch::try_new(
            schema_ms,
            vec![
                Arc::new(Int32Array::from(vec![1])) as ArrayRef,
                Arc::new(Float32Array::from(vec![15.0_f32])) as ArrayRef,
                Arc::new(Float32Array::from(vec![1.5_f32])) as ArrayRef,
                Arc::new(TimestampMillisecondArray::from(vec![1_000]).with_timezone("UTC")) as ArrayRef,
            ],
        )
        .unwrap();
        let buf = record_batch_to_trajectory_buffer(&[b1, b2], "uid", "lon", "lat", "ts", CoordMode::Wgs84Sphere).unwrap();
        assert_eq!(buf.traj_ids(), &[1, 2]);
        assert_eq!(buf.traj_offsets(), &[0, 2, 3]);
        assert_eq!(buf.t_ns(), &[1_000_000_000, 2_000_000_000, 5_000_000_000]);
        assert_eq!(buf.x(), &[15.0, 10.0, 20.0]);

        let cases: [(ArrayRef, ArrayRef, i64); 3] = [
            (
                Arc::new(UInt32Array::from(vec![7_u32])),
                Arc::new(TimestampNanosecondArray::from(vec![123_i64])),
                123,
            ),
            (
                Arc::new(UInt64Array::from(vec![99_u64])),
                Arc::new(TimestampMicrosecondArray::from(vec![42_i64])),
                42_000,
            ),
            (
                Arc::new(Int64Array::from(vec![1_i64])),
                Arc::new(TimestampSecondArray::from(vec![10_i64])),
                10_000_000_000,
            ),
        ];
        for (id_arr, t_arr, expected_ns) in cases {
            let b = make_batch(
                vec![
                    Field::new("id", id_arr.data_type().clone(), false),
                    Field::new("x", DataType::Float64, false),
                    Field::new("y", DataType::Float64, false),
                    Field::new("t", t_arr.data_type().clone(), false),
                ],
                vec![
                    id_arr,
                    Arc::new(Float64Array::from(vec![1.0])) as ArrayRef,
                    Arc::new(Float64Array::from(vec![2.0])) as ArrayRef,
                    t_arr,
                ],
            )
            .unwrap();
            let imported = record_batch_to_trajectory_buffer(&[b], "id", "x", "y", "t", CoordMode::PlanarMetres).unwrap();
            assert_eq!(imported.t_ns(), &[expected_ns]);
        }
    }

    #[test]
    fn record_batch_import_rejects_nulls_and_overflows() {
        let batch_null = make_batch(
            vec![
                Field::new("traj_id", DataType::Int64, true),
                Field::new("x", DataType::Float64, true),
                Field::new("y", DataType::Float64, true),
                Field::new("t_ns", DataType::Timestamp(TimeUnit::Second, None), true),
            ],
            vec![
                Arc::new(Int64Array::from(vec![Some(1), Some(1)])) as ArrayRef,
                Arc::new(Float64Array::from(vec![Some(0.0), None])) as ArrayRef,
                Arc::new(Float64Array::from(vec![Some(0.0), Some(1.0)])) as ArrayRef,
                Arc::new(TimestampSecondArray::from(vec![Some(1), Some(2)])) as ArrayRef,
            ],
        )
        .unwrap();
        let err = record_batch_to_trajectory_buffer(&[batch_null], "traj_id", "x", "y", "t_ns", CoordMode::PlanarMetres).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);
        assert_eq!(err.refusal_class, RefusalClass::InvalidInput);

        let batch_ts_ovf = make_batch(
            vec![
                Field::new("traj_id", DataType::Int64, false),
                Field::new("x", DataType::Float64, false),
                Field::new("y", DataType::Float64, false),
                Field::new("t_ns", DataType::Timestamp(TimeUnit::Second, None), false),
            ],
            vec![
                Arc::new(Int64Array::from(vec![1])) as ArrayRef,
                Arc::new(Float64Array::from(vec![0.0])) as ArrayRef,
                Arc::new(Float64Array::from(vec![0.0])) as ArrayRef,
                Arc::new(TimestampSecondArray::from(vec![i64::MAX])) as ArrayRef,
            ],
        )
        .unwrap();
        assert_eq!(
            record_batch_to_trajectory_buffer(&[batch_ts_ovf], "traj_id", "x", "y", "t_ns", CoordMode::PlanarMetres)
                .unwrap_err()
                .code,
            ErrorCode::InvalidParameter
        );

        let batch_u64_ovf = make_batch(
            vec![
                Field::new("traj_id", DataType::UInt64, false),
                Field::new("x", DataType::Float64, false),
                Field::new("y", DataType::Float64, false),
                Field::new("t_ns", DataType::Int64, false),
            ],
            vec![
                Arc::new(UInt64Array::from(vec![u64::MAX])) as ArrayRef,
                Arc::new(Float64Array::from(vec![0.0])) as ArrayRef,
                Arc::new(Float64Array::from(vec![0.0])) as ArrayRef,
                Arc::new(Int64Array::from(vec![1])) as ArrayRef,
            ],
        )
        .unwrap();
        assert_eq!(
            record_batch_to_trajectory_buffer(&[batch_u64_ovf], "traj_id", "x", "y", "t_ns", CoordMode::PlanarMetres)
                .unwrap_err()
                .code,
            ErrorCode::InvalidParameter
        );
    }

    #[test]
    fn analytics_exporters_emit_expected_typed_schemas_and_values() {
        let sec = 1_000_000_000_i64;
        let buf = TrajectoryBuffer::new(
            vec![0, 3],
            vec![0.0, 30.0, 90.0],
            vec![0.0, 40.0, 120.0],
            vec![0, 10 * sec, 15 * sec],
            Some(vec![42]),
            CoordMode::PlanarMetres,
        )
        .unwrap();

        let kin = compute_kinematics(&buf);
        let kin_pts = kinematics_points_to_record_batch(&buf, &kin).unwrap();
        assert_eq!((kin_pts.num_rows(), kin_pts.num_columns()), (3, 7));
        let kin_sum = kinematics_summary_to_record_batch(&buf, &kin).unwrap();
        assert_eq!(kin_sum.column_by_name("point_count").unwrap().as_primitive::<Int64Type>().value(0), 3);

        let feat = compute_ptrail_features(&buf);
        assert_eq!((ptrail_points_to_record_batch(&buf, &feat).unwrap().num_columns()), 5);
        assert_eq!((ptrail_summary_to_record_batch(&buf, &feat).unwrap().num_columns()), 2);

        let sps = vec![StayPoint {
            traj_id: 42,
            x: 10.0,
            y: 20.0,
            started_at_ns: 0,
            finished_at_ns: 10 * sec,
            point_count: 2,
            start_offset: 0,
            end_offset: 2,
        }];
        assert_eq!(staypoints_to_record_batch(&sps).unwrap().num_columns(), 8);

        let clusters = vec![LocationCluster {
            location_id: 0,
            center_x: 10.0,
            center_y: 20.0,
            staypoint_count: 1,
        }];
        assert_eq!(locations_to_record_batch(&clusters).unwrap().num_columns(), 4);

        let trips = vec![TripRecord {
            trip_id: 1,
            traj_id: 42,
            origin_staypoint_idx: Some(0),
            destination_staypoint_idx: None,
            started_at_ns: 0,
            finished_at_ns: 15 * sec,
            tripleg_count: 2,
        }];
        let trip_batch = trips_to_record_batch(&trips).unwrap();
        assert!(trip_batch.schema().field(2).is_nullable());
        assert!(trip_batch.schema().field(3).is_nullable());
        assert!(trip_batch.column_by_name("destination_staypoint_idx").unwrap().is_null(0));
        let (t_arr, t_schema) = export_record_batch_ffi(&trip_batch).unwrap();
        assert_eq!(unsafe { import_record_batch_ffi(t_arr, &t_schema) }.unwrap(), trip_batch);

        assert_eq!(flows_to_record_batch(&[(0, 1, 12.5), (1, 2, 7.25)]).unwrap().num_rows(), 2);

        let mm_res = MapMatchResult {
            traj_offsets: vec![0, 3],
            matched_edge_ids: vec![5, 5, 6],
            snapped_x: vec![0.0, 30.0, 90.0],
            snapped_y: vec![0.0, 40.0, 120.0],
            log_likelihood: vec![-0.1],
            broken_transitions: vec![0],
        };
        assert_eq!(map_match_to_record_batch(&buf, &mm_res).unwrap().num_columns(), 5);

        let bad_mm = MapMatchResult {
            traj_offsets: vec![0, 2],
            ..mm_res
        };
        assert_eq!(map_match_to_record_batch(&buf, &bad_mm).unwrap_err().code, ErrorCode::LengthMismatch);
    }

    #[test]
    fn cuda_device_trajectory_descriptor_validates_u64_pointers_and_round_trips() {
        let desc = DeviceTrajectoryDescriptor::validate(
            0,
            4,
            128,
            0x7f00_0001_0000,
            0x7f00_0002_0000,
            0x7f00_0003_0000,
            0x7f00_0004_0000,
            Some(0x7f00_0005_0000),
            0xdead_beef_0000,
            CoordMode::PlanarMetres,
        )
        .unwrap();

        let drop_count = Arc::new(AtomicUsize::new(0));
        let owner = Arc::new(DropTracker {
            drops: Arc::clone(&drop_count),
        }) as Arc<dyn Any + Send + Sync>;

        let mut exported = desc.export_arrow_device_columns(TimestampFormat::TimestampNs, owner).unwrap();
        assert_eq!(exported.x.1.device_type, ARROW_DEVICE_CUDA);
        assert_eq!(exported.x.1.device_id, 0);

        let reimported = unsafe {
            DeviceTrajectoryDescriptor::from_arrow_device_columns(
                (&exported.traj_offsets.0, &exported.traj_offsets.1),
                (&exported.x.0, &exported.x.1),
                (&exported.y.0, &exported.y.1),
                (&exported.t_ns.0, &exported.t_ns.1),
                exported.traj_ids.as_ref().map(|(s, d)| (s, d)),
                CoordMode::PlanarMetres,
            )
        }
        .unwrap();
        assert_eq!(reimported, desc);

        // Reject CPU device_type when importing CUDA descriptor.
        exported.x.1.device_type = ARROW_DEVICE_CPU;
        let err = unsafe {
            DeviceTrajectoryDescriptor::from_arrow_device_columns(
                (&exported.traj_offsets.0, &exported.traj_offsets.1),
                (&exported.x.0, &exported.x.1),
                (&exported.y.0, &exported.y.1),
                (&exported.t_ns.0, &exported.t_ns.1),
                None,
                CoordMode::PlanarMetres,
            )
        }
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);
        drop(exported);
        assert_eq!(drop_count.load(Ordering::SeqCst), 1);

        // Empty CUDA descriptor (0 trajectories, 0 points, null data pointers) round-trips cleanly.
        let empty_desc = DeviceTrajectoryDescriptor::validate(
            0,
            0,
            0,
            0x1000,
            0,
            0,
            0,
            None,
            0,
            CoordMode::Wgs84Ellipsoid,
        )
        .unwrap();
        let empty_exp = empty_desc
            .export_arrow_device_columns(TimestampFormat::Int64, Arc::new(()))
            .unwrap();
        let empty_back = unsafe {
            DeviceTrajectoryDescriptor::from_arrow_device_columns(
                (&empty_exp.traj_offsets.0, &empty_exp.traj_offsets.1),
                (&empty_exp.x.0, &empty_exp.x.1),
                (&empty_exp.y.0, &empty_exp.y.1),
                (&empty_exp.t_ns.0, &empty_exp.t_ns.1),
                None,
                CoordMode::Wgs84Ellipsoid,
            )
        }
        .unwrap();
        assert_eq!(empty_back, empty_desc);

        for bad in [
            DeviceTrajectoryDescriptor::validate(-1, 1, 10, 0x1000, 0x2000, 0x3000, 0x4000, None, 0, CoordMode::PlanarMetres),
            DeviceTrajectoryDescriptor::validate(0, 1, 10, 0x1004, 0x2000, 0x3000, 0x4000, None, 0, CoordMode::PlanarMetres),
            DeviceTrajectoryDescriptor::validate(0, 1, 10, 0x1000, 0, 0x3000, 0x4000, None, 0, CoordMode::PlanarMetres),
            DeviceTrajectoryDescriptor::validate(0, 1, 10, 0xffff_ffff_ffff_fff8, 0x2000, 0x3000, 0x4000, None, 0, CoordMode::PlanarMetres),
        ] {
            let err = bad.unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidParameter);
            assert_eq!(err.refusal_class, RefusalClass::InvalidInput);
        }
    }
}
