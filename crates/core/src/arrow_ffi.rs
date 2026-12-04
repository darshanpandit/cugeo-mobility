// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dependency-free Apache Arrow C Data and Arrow C Device ABI structures, zero-copy column and
//! `geoarrow.linestring` exporters, validated host importers, and `ARROW_DEVICE_CUDA` pointer descriptors.
//!
//! Ownership contract:
//! - Producer functions return live `ArrowSchema`, `ArrowArray`, or `ArrowDeviceArray` values whose
//!   `release` callback reclaims `private_data` and any child allocations at most once.
//! - `Drop` on `ArrowSchema` and `ArrowArray` invokes `release` when still live; moving across a C
//!   boundary follows the Arrow C Data move rule (copy bytes, set source `release = None`).

use crate::buffer::TrajectoryBuffer;
use crate::error::{ErrorCode, MobilityError, Result};
use crate::geodesy::CoordMode;
use std::any::Any;
use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::Arc;

pub const ARROW_FLAG_DICTIONARY_ORDERED: i64 = 1;
pub const ARROW_FLAG_NULLABLE: i64 = 2;
pub const ARROW_FLAG_MAP_KEYS_SORTED: i64 = 4;

pub type ArrowDeviceType = i32;
pub const ARROW_DEVICE_CPU: ArrowDeviceType = 1;
pub const ARROW_DEVICE_CUDA: ArrowDeviceType = 2;
pub const ARROW_DEVICE_CUDA_HOST: ArrowDeviceType = 3;
pub const ARROW_DEVICE_CUDA_MANAGED: ArrowDeviceType = 13;

const MAX_METADATA_ENTRIES: usize = 64;
const MAX_METADATA_TEXT_BYTES: usize = 1 << 24;

pub type ArrowSchemaRelease = unsafe extern "C" fn(*mut ArrowSchema);
pub type ArrowArrayRelease = unsafe extern "C" fn(*mut ArrowArray);

/// Canonical Apache Arrow C Data Interface schema layout (`72` bytes on 64-bit targets).
#[repr(C)]
pub struct ArrowSchema {
    pub format: *const c_char,
    pub name: *const c_char,
    pub metadata: *const c_char,
    pub flags: i64,
    pub n_children: i64,
    pub children: *mut *mut ArrowSchema,
    pub dictionary: *mut ArrowSchema,
    pub release: Option<ArrowSchemaRelease>,
    pub private_data: *mut c_void,
}

// SAFETY: An owned `ArrowSchema` has exclusive ownership of its backing heap metadata until released.
unsafe impl Send for ArrowSchema {}

impl Default for ArrowSchema {
    fn default() -> Self {
        Self {
            format: ptr::null(),
            name: ptr::null(),
            metadata: ptr::null(),
            flags: 0,
            n_children: 0,
            children: ptr::null_mut(),
            dictionary: ptr::null_mut(),
            release: None,
            private_data: ptr::null_mut(),
        }
    }
}

impl ArrowSchema {
    #[inline]
    pub fn is_released(&self) -> bool {
        self.release.is_none()
    }
}

impl Drop for ArrowSchema {
    fn drop(&mut self) {
        // SAFETY: `self` is the live owner unless already released (`release == None`).
        unsafe { release_schema(self) };
    }
}

/// Canonical Apache Arrow C Data Interface array layout (`80` bytes on 64-bit targets).
#[repr(C)]
pub struct ArrowArray {
    pub length: i64,
    pub null_count: i64,
    pub offset: i64,
    pub n_buffers: i64,
    pub n_children: i64,
    pub buffers: *mut *const c_void,
    pub children: *mut *mut ArrowArray,
    pub dictionary: *mut ArrowArray,
    pub release: Option<ArrowArrayRelease>,
    pub private_data: *mut c_void,
}

// SAFETY: An owned `ArrowArray` exclusively owns its descriptor arrays and holds thread-safe backing owners.
unsafe impl Send for ArrowArray {}

impl Default for ArrowArray {
    fn default() -> Self {
        Self {
            length: 0,
            null_count: 0,
            offset: 0,
            n_buffers: 0,
            n_children: 0,
            buffers: ptr::null_mut(),
            children: ptr::null_mut(),
            dictionary: ptr::null_mut(),
            release: None,
            private_data: ptr::null_mut(),
        }
    }
}

impl ArrowArray {
    #[inline]
    pub fn is_released(&self) -> bool {
        self.release.is_none()
    }
}

impl Drop for ArrowArray {
    fn drop(&mut self) {
        // SAFETY: `self` is the live owner unless already released (`release == None`).
        unsafe { release_array(self) };
    }
}

/// Canonical Apache Arrow C Device Data Interface array layout (`128` bytes on 64-bit targets).
#[repr(C)]
pub struct ArrowDeviceArray {
    pub array: ArrowArray,
    pub device_id: i64,
    pub device_type: ArrowDeviceType,
    pub sync_event: *mut c_void,
    pub reserved: [i64; 3],
}

// SAFETY: `ArrowDeviceArray` transfers ownership of its embedded `ArrowArray` and opaque device event pointer.
unsafe impl Send for ArrowDeviceArray {}

impl Default for ArrowDeviceArray {
    fn default() -> Self {
        Self {
            array: ArrowArray::default(),
            device_id: -1,
            device_type: ARROW_DEVICE_CPU,
            sync_event: ptr::null_mut(),
            reserved: [0; 3],
        }
    }
}

impl ArrowDeviceArray {
    #[inline]
    pub fn is_released(&self) -> bool {
        self.array.is_released()
    }
}

/// Invoke `schema.release` if live and mark `schema` released, containing any panic across FFI.
///
/// # Safety
/// `schema` must be a valid, uniquely owned `ArrowSchema` initialized per the Arrow C Data ABI.
pub unsafe fn release_schema(schema: &mut ArrowSchema) {
    if let Some(release) = schema.release {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe { release(schema) }));
        schema.release = None;
    }
}

/// Invoke `array.release` if live and mark `array` released, containing any panic across FFI.
///
/// # Safety
/// `array` must be a valid, uniquely owned `ArrowArray` initialized per the Arrow C Data ABI.
pub unsafe fn release_array(array: &mut ArrowArray) {
    if let Some(release) = array.release {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe { release(array) }));
        array.release = None;
    }
}

/// Invoke `device_array.array.release` if live and mark it released.
///
/// # Safety
/// `device_array` must be a valid, uniquely owned `ArrowDeviceArray`.
pub unsafe fn release_device_array(device_array: &mut ArrowDeviceArray) {
    unsafe { release_array(&mut device_array.array) };
}

/// Timestamp Arrow format selector for `t_ns` column exports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimestampFormat {
    /// Arrow timestamp in nanoseconds without timezone (`"tsn:"`).
    TimestampNs,
    /// Arrow signed 64-bit integer (`"l"`).
    Int64,
}

impl TimestampFormat {
    #[inline]
    pub const fn format_str(self) -> &'static str {
        match self {
            Self::TimestampNs => "tsn:",
            Self::Int64 => "l",
        }
    }
}

/// Owned Arrow C Data column bundle exported from a `TrajectoryBuffer`.
pub struct ExportedTrajectoryColumns {
    pub traj_offsets: (ArrowSchema, ArrowArray),
    pub x: (ArrowSchema, ArrowArray),
    pub y: (ArrowSchema, ArrowArray),
    pub t_ns: (ArrowSchema, ArrowArray),
    pub traj_ids: (ArrowSchema, ArrowArray),
}

/// Owned Arrow C Device column bundle exported for a `DeviceTrajectoryDescriptor`.
pub struct ExportedDeviceTrajectoryColumns {
    pub traj_offsets: (ArrowSchema, ArrowDeviceArray),
    pub x: (ArrowSchema, ArrowDeviceArray),
    pub y: (ArrowSchema, ArrowDeviceArray),
    pub t_ns: (ArrowSchema, ArrowDeviceArray),
    pub traj_ids: Option<(ArrowSchema, ArrowDeviceArray)>,
}

struct SchemaPrivateData {
    format: CString,
    name: CString,
    metadata: Option<Box<[u8]>>,
    children_storage: Box<[Box<ArrowSchema>]>,
    children_ptrs: Box<[*mut ArrowSchema]>,
    _owner: Option<Arc<dyn Any + Send + Sync>>,
}

unsafe extern "C" fn release_arrow_schema_cb(schema: *mut ArrowSchema) {
    if schema.is_null() {
        return;
    }
    // SAFETY: Guaranteed by Arrow C Data consumer contract on the live producer schema.
    let s = unsafe { &mut *schema };
    if s.release.take().is_none() {
        return;
    }
    let priv_ptr = s.private_data;
    s.format = ptr::null();
    s.name = ptr::null();
    s.metadata = ptr::null();
    s.n_children = 0;
    s.children = ptr::null_mut();
    s.dictionary = ptr::null_mut();
    s.private_data = ptr::null_mut();
    if !priv_ptr.is_null() {
        // SAFETY: `priv_ptr` was allocated by `Box::into_raw` in `build_schema`.
        unsafe { drop(Box::from_raw(priv_ptr.cast::<SchemaPrivateData>())) };
    }
}

fn build_schema(
    format: &str,
    name: &str,
    metadata: Option<Box<[u8]>>,
    flags: i64,
    children: Vec<ArrowSchema>,
    owner: Option<Arc<dyn Any + Send + Sync>>,
) -> Result<ArrowSchema> {
    let c_format = CString::new(format)
        .map_err(|_| MobilityError::new(ErrorCode::InvalidParameter, "schema format contains interior NUL"))?;
    let c_name = CString::new(name)
        .map_err(|_| MobilityError::new(ErrorCode::InvalidParameter, "schema name contains interior NUL"))?;
    let children_boxes: Box<[Box<ArrowSchema>]> = children.into_iter().map(Box::new).collect::<Vec<_>>().into_boxed_slice();
    let children_ptrs = vec![ptr::null_mut(); children_boxes.len()].into_boxed_slice();

    let raw = Box::into_raw(Box::new(SchemaPrivateData {
        format: c_format,
        name: c_name,
        metadata,
        children_storage: children_boxes,
        children_ptrs,
        _owner: owner,
    }));

    // SAFETY: `raw` is pinned at its heap allocation; all interior pointers remain valid until `release_arrow_schema_cb`.
    unsafe {
        let p = &mut *raw;
        for (slot, child) in p.children_ptrs.iter_mut().zip(p.children_storage.iter_mut()) {
            *slot = &mut **child as *mut ArrowSchema;
        }
        let n_children = p.children_ptrs.len() as i64;
        let children_ptr = if p.children_ptrs.is_empty() {
            ptr::null_mut()
        } else {
            p.children_ptrs.as_mut_ptr()
        };
        let metadata_ptr = match &p.metadata {
            Some(bytes) => bytes.as_ptr().cast::<c_char>(),
            None => ptr::null(),
        };
        Ok(ArrowSchema {
            format: p.format.as_ptr(),
            name: p.name.as_ptr(),
            metadata: metadata_ptr,
            flags,
            n_children,
            children: children_ptr,
            dictionary: ptr::null_mut(),
            release: Some(release_arrow_schema_cb),
            private_data: raw.cast::<c_void>(),
        })
    }
}

struct ArrayPrivateData {
    buffers: Box<[*const c_void]>,
    children_storage: Box<[Box<ArrowArray>]>,
    children_ptrs: Box<[*mut ArrowArray]>,
    _owner: Option<Arc<dyn Any + Send + Sync>>,
}

unsafe extern "C" fn release_arrow_array_cb(array: *mut ArrowArray) {
    if array.is_null() {
        return;
    }
    // SAFETY: Guaranteed by Arrow C Data consumer contract on the live producer array.
    let a = unsafe { &mut *array };
    if a.release.take().is_none() {
        return;
    }
    let priv_ptr = a.private_data;
    a.n_buffers = 0;
    a.n_children = 0;
    a.buffers = ptr::null_mut();
    a.children = ptr::null_mut();
    a.dictionary = ptr::null_mut();
    a.private_data = ptr::null_mut();
    if !priv_ptr.is_null() {
        // SAFETY: `priv_ptr` was allocated by `Box::into_raw` in `build_array`.
        unsafe { drop(Box::from_raw(priv_ptr.cast::<ArrayPrivateData>())) };
    }
}

fn build_array(
    length: i64,
    buffers: Vec<*const c_void>,
    children: Vec<ArrowArray>,
    owner: Option<Arc<dyn Any + Send + Sync>>,
) -> ArrowArray {
    let children_boxes: Box<[Box<ArrowArray>]> = children.into_iter().map(Box::new).collect::<Vec<_>>().into_boxed_slice();
    let children_ptrs = vec![ptr::null_mut(); children_boxes.len()].into_boxed_slice();

    let raw = Box::into_raw(Box::new(ArrayPrivateData {
        buffers: buffers.into_boxed_slice(),
        children_storage: children_boxes,
        children_ptrs,
        _owner: owner,
    }));

    // SAFETY: `raw` is pinned on the heap; derived buffer and child pointer arrays live until `release_arrow_array_cb`.
    unsafe {
        let p = &mut *raw;
        for (slot, child) in p.children_ptrs.iter_mut().zip(p.children_storage.iter_mut()) {
            *slot = &mut **child as *mut ArrowArray;
        }
        let n_buffers = p.buffers.len() as i64;
        let buffers_ptr = if p.buffers.is_empty() {
            ptr::null_mut()
        } else {
            p.buffers.as_mut_ptr()
        };
        let n_children = p.children_ptrs.len() as i64;
        let children_ptr = if p.children_ptrs.is_empty() {
            ptr::null_mut()
        } else {
            p.children_ptrs.as_mut_ptr()
        };
        ArrowArray {
            length,
            null_count: 0,
            offset: 0,
            n_buffers,
            n_children,
            buffers: buffers_ptr,
            children: children_ptr,
            dictionary: ptr::null_mut(),
            release: Some(release_arrow_array_cb),
            private_data: raw.cast::<c_void>(),
        }
    }
}

/// Encode key-value pairs in the binary `ArrowSchema.metadata` wire format.
pub fn encode_arrow_metadata(pairs: &[(&str, &str)]) -> Result<Option<Box<[u8]>>> {
    if pairs.is_empty() {
        return Ok(None);
    }
    if pairs.len() > MAX_METADATA_ENTRIES {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "Arrow metadata exceeds 64-entry limit",
        ));
    }
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(pairs.len() as i32).to_ne_bytes());
    for &(k, v) in pairs {
        if k.len() > MAX_METADATA_TEXT_BYTES || v.len() > MAX_METADATA_TEXT_BYTES {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "Arrow metadata key or value exceeds maximum byte length",
            ));
        }
        bytes.extend_from_slice(&(k.len() as i32).to_ne_bytes());
        bytes.extend_from_slice(k.as_bytes());
        bytes.extend_from_slice(&(v.len() as i32).to_ne_bytes());
        bytes.extend_from_slice(v.as_bytes());
    }
    Ok(Some(bytes.into_boxed_slice()))
}

/// Decode `ArrowSchema.metadata` binary wire format with bounded entry and byte counts.
///
/// # Safety
/// `metadata` must be either null or point to a valid Arrow C Data metadata buffer.
pub unsafe fn decode_arrow_metadata(metadata: *const c_char) -> Result<Vec<(String, String)>> {
    if metadata.is_null() {
        return Ok(Vec::new());
    }
    let mut cursor = metadata.cast::<u8>();
    let read_len = |cur: &mut *const u8| -> Result<usize> {
        let mut raw = [0_u8; 4];
        // SAFETY: Caller guarantees valid Arrow metadata buffer; lengths are bounded below.
        unsafe {
            ptr::copy_nonoverlapping(*cur, raw.as_mut_ptr(), 4);
            *cur = (*cur).add(4);
        }
        let val = i32::from_ne_bytes(raw);
        if val < 0 || (val as usize) > MAX_METADATA_TEXT_BYTES {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "malformed Arrow schema metadata length",
            ));
        }
        Ok(val as usize)
    };

    let count = read_len(&mut cursor)?;
    if count > MAX_METADATA_ENTRIES {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "Arrow schema metadata entry count exceeds 64",
        ));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let k_len = read_len(&mut cursor)?;
        // SAFETY: `k_len <= MAX_METADATA_TEXT_BYTES` within caller's metadata blob.
        let k_slice = unsafe {
            let s = std::slice::from_raw_parts(cursor, k_len);
            cursor = cursor.add(k_len);
            s
        };
        let key = std::str::from_utf8(k_slice)
            .map_err(|_| MobilityError::new(ErrorCode::InvalidParameter, "non-UTF8 Arrow metadata key"))?
            .to_owned();

        let v_len = read_len(&mut cursor)?;
        // SAFETY: `v_len <= MAX_METADATA_TEXT_BYTES` within caller's metadata blob.
        let v_slice = unsafe {
            let s = std::slice::from_raw_parts(cursor, v_len);
            cursor = cursor.add(v_len);
            s
        };
        let val = std::str::from_utf8(v_slice)
            .map_err(|_| MobilityError::new(ErrorCode::InvalidParameter, "non-UTF8 Arrow metadata value"))?
            .to_owned();
        out.push((key, val));
    }
    Ok(out)
}

/// Export a non-null `i64` slice (`"l"`) backed by `owner` to an owned `(ArrowSchema, ArrowArray)` pair.
pub fn export_int64_column(
    name: &str,
    values: &[i64],
    owner: Arc<dyn Any + Send + Sync>,
) -> Result<(ArrowSchema, ArrowArray)> {
    let schema = build_schema("l", name, None, 0, Vec::new(), Some(Arc::clone(&owner)))?;
    let data_ptr = if values.is_empty() {
        ptr::null()
    } else {
        values.as_ptr().cast::<c_void>()
    };
    let array = build_array(values.len() as i64, vec![ptr::null(), data_ptr], Vec::new(), Some(owner));
    Ok((schema, array))
}

/// Export a non-null `f64` slice (`"g"`) backed by `owner` to an owned `(ArrowSchema, ArrowArray)` pair.
pub fn export_float64_column(
    name: &str,
    values: &[f64],
    owner: Arc<dyn Any + Send + Sync>,
) -> Result<(ArrowSchema, ArrowArray)> {
    let schema = build_schema("g", name, None, 0, Vec::new(), Some(Arc::clone(&owner)))?;
    let data_ptr = if values.is_empty() {
        ptr::null()
    } else {
        values.as_ptr().cast::<c_void>()
    };
    let array = build_array(values.len() as i64, vec![ptr::null(), data_ptr], Vec::new(), Some(owner));
    Ok((schema, array))
}

/// Export a non-null `t_ns` slice (`"tsn:"` or `"l"`) backed by `owner` to an owned `(ArrowSchema, ArrowArray)` pair.
pub fn export_timestamp_column(
    name: &str,
    values: &[i64],
    format: TimestampFormat,
    owner: Arc<dyn Any + Send + Sync>,
) -> Result<(ArrowSchema, ArrowArray)> {
    let schema = build_schema(format.format_str(), name, None, 0, Vec::new(), Some(Arc::clone(&owner)))?;
    let data_ptr = if values.is_empty() {
        ptr::null()
    } else {
        values.as_ptr().cast::<c_void>()
    };
    let array = build_array(values.len() as i64, vec![ptr::null(), data_ptr], Vec::new(), Some(owner));
    Ok((schema, array))
}

/// Wrap a host `ArrowArray` as an `ARROW_DEVICE_CPU` `ArrowDeviceArray`.
#[inline]
pub fn export_host_device_array(array: ArrowArray) -> ArrowDeviceArray {
    ArrowDeviceArray {
        array,
        device_id: -1,
        device_type: ARROW_DEVICE_CPU,
        sync_event: ptr::null_mut(),
        reserved: [0; 3],
    }
}

/// Zero-copy export all CSR columns of `buf` (`traj_offsets`, `x`, `y`, `t_ns`, `traj_ids`) to owned Arrow C Data pairs.
pub fn export_trajectory_columns(
    buf: Arc<TrajectoryBuffer>,
    ts_format: TimestampFormat,
) -> Result<ExportedTrajectoryColumns> {
    let owner: Arc<dyn Any + Send + Sync> = Arc::clone(&buf) as Arc<dyn Any + Send + Sync>;
    // SAFETY: Slice references point into `buf`'s immutable heap allocations retained by `owner` until release.
    let (offsets_s, x_s, y_s, t_s, ids_s) = unsafe {
        (
            std::slice::from_raw_parts(buf.traj_offsets().as_ptr(), buf.traj_offsets().len()),
            std::slice::from_raw_parts(buf.x().as_ptr(), buf.x().len()),
            std::slice::from_raw_parts(buf.y().as_ptr(), buf.y().len()),
            std::slice::from_raw_parts(buf.t_ns().as_ptr(), buf.t_ns().len()),
            std::slice::from_raw_parts(buf.traj_ids().as_ptr(), buf.traj_ids().len()),
        )
    };
    Ok(ExportedTrajectoryColumns {
        traj_offsets: export_int64_column("traj_offsets", offsets_s, Arc::clone(&owner))?,
        x: export_float64_column("x", x_s, Arc::clone(&owner))?,
        y: export_float64_column("y", y_s, Arc::clone(&owner))?,
        t_ns: export_timestamp_column("t_ns", t_s, ts_format, Arc::clone(&owner))?,
        traj_ids: export_int64_column("traj_ids", ids_s, owner)?,
    })
}

/// Export `buf` as a zero-copy GeoArrow `geoarrow.linestring` column (`"+L"` large_list of `"+s"` struct `(x: f64, y: f64)`).
///
/// Each trajectory `0..M` maps to one LineString row whose vertex slice is `traj_offsets[i]..traj_offsets[i + 1]`.
pub fn export_geoarrow_linestring(
    buf: Arc<TrajectoryBuffer>,
    name: &str,
) -> Result<(ArrowSchema, ArrowArray)> {
    let owner: Arc<dyn Any + Send + Sync> = Arc::clone(&buf) as Arc<dyn Any + Send + Sync>;
    let ext_meta = match buf.coord_mode() {
        CoordMode::PlanarMetres => "{}",
        CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => {
            r#"{"crs":"OGC:CRS84","crs_type":"authority_code"}"#
        }
    };
    let metadata = encode_arrow_metadata(&[
        ("ARROW:extension:name", "geoarrow.linestring"),
        ("ARROW:extension:metadata", ext_meta),
    ])?;

    let x_schema = build_schema("g", "x", None, 0, Vec::new(), None)?;
    let y_schema = build_schema("g", "y", None, 0, Vec::new(), None)?;
    let vertices_schema = build_schema("+s", "vertices", None, 0, vec![x_schema, y_schema], None)?;
    let top_schema = build_schema(
        "+L",
        name,
        metadata,
        0,
        vec![vertices_schema],
        Some(Arc::clone(&owner)),
    )?;

    let n = buf.num_points() as i64;
    let m = buf.num_trajectories() as i64;
    let x_ptr = if n == 0 { ptr::null() } else { buf.x().as_ptr().cast::<c_void>() };
    let y_ptr = if n == 0 { ptr::null() } else { buf.y().as_ptr().cast::<c_void>() };
    let offsets_ptr = buf.traj_offsets().as_ptr().cast::<c_void>();

    let x_array = build_array(n, vec![ptr::null(), x_ptr], Vec::new(), Some(Arc::clone(&owner)));
    let y_array = build_array(n, vec![ptr::null(), y_ptr], Vec::new(), Some(Arc::clone(&owner)));
    let vertices_array = build_array(n, vec![ptr::null()], vec![x_array, y_array], Some(Arc::clone(&owner)));
    let top_array = build_array(
        m,
        vec![ptr::null(), offsets_ptr],
        vec![vertices_array],
        Some(owner),
    );
    Ok((top_schema, top_array))
}

fn schema_format_str(schema: &ArrowSchema) -> Result<&str> {
    if schema.is_released() {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "ArrowSchema has already been released",
        ));
    }
    if schema.format.is_null() {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "ArrowSchema format pointer is null",
        ));
    }
    if !schema.dictionary.is_null() {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "dictionary-encoded Arrow columns are not supported",
        ));
    }
    // SAFETY: Live `ArrowSchema` guarantees a NUL-terminated `format` string.
    unsafe { CStr::from_ptr(schema.format) }
        .to_str()
        .map_err(|_| MobilityError::new(ErrorCode::InvalidParameter, "ArrowSchema format is not valid UTF-8"))
}

fn schema_name_str(schema: &ArrowSchema) -> Result<&str> {
    if schema.name.is_null() {
        return Ok("");
    }
    // SAFETY: Non-null `name` on a live `ArrowSchema` is NUL-terminated.
    unsafe { CStr::from_ptr(schema.name) }
        .to_str()
        .map_err(|_| MobilityError::new(ErrorCode::InvalidParameter, "ArrowSchema name is not valid UTF-8"))
}

fn checked_offset_and_len(array: &ArrowArray) -> Result<(usize, usize, usize)> {
    if array.length < 0 || array.offset < 0 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "ArrowArray length and offset must be non-negative",
        ));
    }
    let end_i64 = array
        .offset
        .checked_add(array.length)
        .ok_or_else(|| MobilityError::new(ErrorCode::InvalidParameter, "ArrowArray offset + length overflow"))?;
    let offset = usize::try_from(array.offset)
        .map_err(|_| MobilityError::new(ErrorCode::InvalidParameter, "ArrowArray offset exceeds usize"))?;
    let len = usize::try_from(array.length)
        .map_err(|_| MobilityError::new(ErrorCode::InvalidParameter, "ArrowArray length exceeds usize"))?;
    let end = usize::try_from(end_i64)
        .map_err(|_| MobilityError::new(ErrorCode::InvalidParameter, "ArrowArray extent exceeds usize"))?;
    Ok((offset, len, end))
}

fn check_no_host_nulls(array: &ArrowArray) -> Result<()> {
    let (start, len, end) = checked_offset_and_len(array)?;
    if array.null_count < -1 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "invalid negative ArrowArray null_count",
        ));
    }
    if len == 0 || array.null_count == 0 {
        return Ok(());
    }
    if array.null_count > 0 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "TrajectoryBuffer columns cannot contain NULL elements",
        ));
    }
    if array.n_buffers < 1 || array.buffers.is_null() {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "ArrowArray missing validity buffer slot",
        ));
    }
    // SAFETY: `array.n_buffers >= 1` and `!array.buffers.is_null()` verified above.
    let validity = unsafe { *array.buffers }.cast::<u8>();
    if validity.is_null() {
        return Ok(());
    }
    let byte_len = end.div_ceil(8);
    if byte_len > isize::MAX as usize {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "ArrowArray validity bitmap byte extent overflow",
        ));
    }
    // SAFETY: Validity bitmap spans at least `ceil((offset + length) / 8)` bytes on host.
    let bits = unsafe { std::slice::from_raw_parts(validity, byte_len) };
    for bit_idx in start..end {
        if ((bits[bit_idx >> 3] >> (bit_idx & 7)) & 1) == 0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "ArrowArray validity bitmap contains a NULL bit",
            ));
        }
    }
    Ok(())
}

fn copy_host_primitive_slice<T: Copy>(array: &ArrowArray) -> Result<Vec<T>> {
    if array.is_released() {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "ArrowArray has already been released",
        ));
    }
    let (offset, len, total_elems) = checked_offset_and_len(array)?;
    if array.n_buffers != 2 || array.buffers.is_null() || array.n_children != 0 || !array.dictionary.is_null() {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "primitive ArrowArray must have 2 buffers, 0 children, and no dictionary",
        ));
    }
    check_no_host_nulls(array)?;

    if len == 0 {
        return Ok(Vec::new());
    }
    if total_elems
        .checked_mul(std::mem::size_of::<T>())
        .is_none_or(|b| b > isize::MAX as usize)
    {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "ArrowArray byte extent overflow",
        ));
    }

    // SAFETY: `n_buffers == 2` and `!buffers.is_null()` verified above.
    let raw_data = unsafe { *array.buffers.add(1) }.cast::<T>();
    if raw_data.is_null() {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "non-empty primitive ArrowArray has null data buffer",
        ));
    }
    if ((raw_data as usize) & (std::mem::align_of::<T>() - 1)) != 0 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "misaligned primitive ArrowArray data buffer",
        ));
    }
    // SAFETY: `raw_data` is non-null, aligned for `T`, and valid for `offset + len` elements within `isize::MAX` bytes on host.
    let slice = unsafe { std::slice::from_raw_parts(raw_data.add(offset), len) };
    Ok(slice.to_vec())
}

/// Import a host Arrow `"l"` (`int64`) column into an owned `Vec<i64>`.
///
/// # Safety
/// `schema` and `array` must point to valid host-resident Arrow C Data buffers.
pub unsafe fn import_int64_column(schema: &ArrowSchema, array: &ArrowArray) -> Result<Vec<i64>> {
    let fmt = schema_format_str(schema)?;
    if fmt != "l" || schema.n_children != 0 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            format!("expected int64 Arrow format 'l', got '{fmt}'"),
        ));
    }
    copy_host_primitive_slice::<i64>(array)
}

/// Import a host Arrow `"g"` (`float64`) column into an owned `Vec<f64>`.
///
/// # Safety
/// `schema` and `array` must point to valid host-resident Arrow C Data buffers.
pub unsafe fn import_float64_column(schema: &ArrowSchema, array: &ArrowArray) -> Result<Vec<f64>> {
    let fmt = schema_format_str(schema)?;
    if fmt != "g" || schema.n_children != 0 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            format!("expected float64 Arrow format 'g', got '{fmt}'"),
        ));
    }
    copy_host_primitive_slice::<f64>(array)
}

/// Import a host Arrow `"tsn:..."` (`timestamp[ns]`) or `"l"` (`int64`) column into `Vec<i64>`.
///
/// # Safety
/// `schema` and `array` must point to valid host-resident Arrow C Data buffers.
pub unsafe fn import_timestamp_ns_column(schema: &ArrowSchema, array: &ArrowArray) -> Result<Vec<i64>> {
    let fmt = schema_format_str(schema)?;
    if (fmt != "l" && !fmt.starts_with("tsn:")) || schema.n_children != 0 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            format!("expected timestamp[ns] ('tsn:...') or int64 ('l') format, got '{fmt}'"),
        ));
    }
    copy_host_primitive_slice::<i64>(array)
}

/// Import host `ArrowSchema` + `ArrowArray` CSR columns into a validated `TrajectoryBuffer`.
///
/// # Safety
/// Every `(ArrowSchema, ArrowArray)` pair must describe valid host-resident Arrow C Data memory.
pub unsafe fn import_trajectory_columns(
    traj_offsets: (&ArrowSchema, &ArrowArray),
    x: (&ArrowSchema, &ArrowArray),
    y: (&ArrowSchema, &ArrowArray),
    t_ns: (&ArrowSchema, &ArrowArray),
    traj_ids: Option<(&ArrowSchema, &ArrowArray)>,
    coord_mode: CoordMode,
) -> Result<TrajectoryBuffer> {
    let offsets_vec = unsafe { import_int64_column(traj_offsets.0, traj_offsets.1) }?;
    let x_vec = unsafe { import_float64_column(x.0, x.1) }?;
    let y_vec = unsafe { import_float64_column(y.0, y.1) }?;
    let t_vec = unsafe { import_timestamp_ns_column(t_ns.0, t_ns.1) }?;
    let ids_vec = match traj_ids {
        Some((s, a)) => Some(unsafe { import_int64_column(s, a) }?),
        None => None,
    };
    TrajectoryBuffer::new(offsets_vec, x_vec, y_vec, t_vec, ids_vec, coord_mode)
}

/// Import a host GeoArrow `geoarrow.linestring` (`"+L"` of struct `(x: f64, y: f64)`) combined with `t_ns` into `TrajectoryBuffer`.
///
/// # Safety
/// `schema` and `array` must describe valid host-resident Arrow C Data structures and buffers.
pub unsafe fn import_geoarrow_linestring(
    schema: &ArrowSchema,
    array: &ArrowArray,
    t_ns: &[i64],
    traj_ids: Option<Vec<i64>>,
    coord_mode: CoordMode,
) -> Result<TrajectoryBuffer> {
    let top_fmt = schema_format_str(schema)?;
    if top_fmt != "+L" || schema.n_children != 1 || schema.children.is_null() {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "expected '+L' large_list top-level schema for geoarrow.linestring",
        ));
    }
    let meta = unsafe { decode_arrow_metadata(schema.metadata) }?;
    let ext_name = meta
        .iter()
        .find(|(k, _)| k == "ARROW:extension:name")
        .map(|(_, v)| v.as_str());
    if ext_name != Some("geoarrow.linestring") {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "missing or mismatched ARROW:extension:name (expected 'geoarrow.linestring')",
        ));
    }

    if array.is_released()
        || array.n_buffers != 2
        || array.buffers.is_null()
        || array.n_children != 1
        || array.children.is_null()
        || !array.dictionary.is_null()
    {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "malformed top-level ArrowArray for geoarrow.linestring",
        ));
    }
    let (list_offset, m, _) = checked_offset_and_len(array)?;
    check_no_host_nulls(array)?;

    let offsets_len = m
        .checked_add(1)
        .ok_or_else(|| MobilityError::new(ErrorCode::InvalidParameter, "LargeList length + 1 overflow"))?;
    let required_offsets = list_offset.checked_add(offsets_len).ok_or_else(|| {
        MobilityError::new(
            ErrorCode::InvalidParameter,
            "LargeList offset + length + 1 overflow",
        )
    })?;
    if required_offsets
        .checked_mul(std::mem::size_of::<i64>())
        .is_none_or(|b| b > isize::MAX as usize)
    {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "LargeList offset buffer byte extent overflow",
        ));
    }

    // SAFETY: `n_buffers == 2` and `!buffers.is_null()` checked above.
    let raw_offsets = unsafe { *array.buffers.add(1) }.cast::<i64>();
    if raw_offsets.is_null() || ((raw_offsets as usize) & (std::mem::align_of::<i64>() - 1)) != 0 {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "missing or misaligned geoarrow.linestring offset buffer",
        ));
    }
    // SAFETY: `list_offset + m + 1` fits in `isize::MAX` bytes on the caller's host LargeList offset buffer.
    let raw_offset_slice = unsafe { std::slice::from_raw_parts(raw_offsets.add(list_offset), offsets_len) };
    let base_vertex_offset = raw_offset_slice[0];
    if base_vertex_offset < 0 {
        return Err(MobilityError::new(
            ErrorCode::NonMonotonicOffsets,
            "negative initial offset in geoarrow.linestring",
        ));
    }
    for k in 0..m {
        if raw_offset_slice[k + 1] < raw_offset_slice[k] || raw_offset_slice[k] < base_vertex_offset {
            return Err(MobilityError::new(
                ErrorCode::NonMonotonicOffsets,
                "non-monotonic geoarrow.linestring offsets",
            ));
        }
    }
    if raw_offset_slice[m] < base_vertex_offset {
        return Err(MobilityError::new(
            ErrorCode::NonMonotonicOffsets,
            "non-monotonic geoarrow.linestring offsets",
        ));
    }

    let mut offsets_vec = Vec::with_capacity(offsets_len);
    for &o in raw_offset_slice {
        let rel = o.checked_sub(base_vertex_offset).ok_or_else(|| {
            MobilityError::new(
                ErrorCode::NonMonotonicOffsets,
                "geoarrow.linestring offset subtraction overflow",
            )
        })?;
        offsets_vec.push(rel);
    }

    let base_vo = usize::try_from(base_vertex_offset)
        .map_err(|_| MobilityError::new(ErrorCode::InvalidParameter, "base vertex offset exceeds usize"))?;
    let total_vertices = usize::try_from(offsets_vec[m])
        .map_err(|_| MobilityError::new(ErrorCode::InvalidParameter, "vertex count exceeds usize"))?;
    let rel_vertex_end = base_vo.checked_add(total_vertices).ok_or_else(|| {
        MobilityError::new(
            ErrorCode::InvalidParameter,
            "geoarrow.linestring base_vertex_offset + total_vertices overflow",
        )
    })?;

    // SAFETY: `n_children == 1` and non-null `children` verified on both `schema` and `array`.
    let (struct_schema_ptr, struct_array_ptr) = unsafe { (*schema.children, *array.children) };
    if struct_schema_ptr.is_null() || struct_array_ptr.is_null() {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "null child schema or array in geoarrow.linestring",
        ));
    }
    let struct_schema = unsafe { &*struct_schema_ptr };
    let struct_array = unsafe { &*struct_array_ptr };
    if schema_format_str(struct_schema)? != "+s"
        || struct_schema.n_children < 2
        || struct_schema.children.is_null()
        || struct_array.is_released()
        || struct_array.n_buffers != 1
        || struct_array.buffers.is_null()
        || struct_array.n_children != struct_schema.n_children
        || struct_array.children.is_null()
        || !struct_array.dictionary.is_null()
    {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "expected '+s' coordinate struct child in geoarrow.linestring",
        ));
    }
    let (struct_offset, struct_len, struct_end) = checked_offset_and_len(struct_array)?;
    check_no_host_nulls(struct_array)?;

    if rel_vertex_end > struct_len {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            "geoarrow.linestring vertex struct shorter than offsets require",
        ));
    }
    let v_start = struct_offset.checked_add(base_vo).ok_or_else(|| {
        MobilityError::new(
            ErrorCode::InvalidParameter,
            "geoarrow.linestring struct offset + base vertex offset overflow",
        )
    })?;
    let v_end = v_start.checked_add(total_vertices).ok_or_else(|| {
        MobilityError::new(
            ErrorCode::InvalidParameter,
            "geoarrow.linestring vertex end offset overflow",
        )
    })?;
    if v_end > struct_end {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            "geoarrow.linestring vertex extent exceeds struct bounds",
        ));
    }

    // SAFETY: `n_children >= 2` checked above on both `struct_schema` and `struct_array`.
    let (x_schema, y_schema, x_arr, y_arr) = unsafe {
        let xs = *struct_schema.children;
        let ys = *struct_schema.children.add(1);
        let xa = *struct_array.children;
        let ya = *struct_array.children.add(1);
        if xs.is_null() || ys.is_null() || xa.is_null() || ya.is_null() {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "null coordinate child in geoarrow.linestring struct",
            ));
        }
        (&*xs, &*ys, &*xa, &*ya)
    };
    if schema_name_str(x_schema)? != "x" || schema_name_str(y_schema)? != "y" {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "geoarrow.linestring coordinate struct fields must start with ('x', 'y')",
        ));
    }
    let (_, _, _) = checked_offset_and_len(x_arr)?;
    let (_, _, _) = checked_offset_and_len(y_arr)?;
    let all_x = unsafe { import_float64_column(x_schema, x_arr) }?;
    let all_y = unsafe { import_float64_column(y_schema, y_arr) }?;

    if all_x.len() < struct_end || all_y.len() < struct_end || all_x.len() < v_end || all_y.len() < v_end {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            "geoarrow.linestring ordinate arrays shorter than struct vertex range",
        ));
    }

    TrajectoryBuffer::new(
        offsets_vec,
        all_x[v_start..v_end].to_vec(),
        all_y[v_start..v_end].to_vec(),
        t_ns.to_vec(),
        traj_ids,
        coord_mode,
    )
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
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                format!("CUDA device_id must be in 0..={}, got {device_id}", i32::MAX),
            ));
        }
        let offsets_len = num_trajectories
            .checked_add(1)
            .ok_or_else(|| MobilityError::new(ErrorCode::InvalidParameter, "num_trajectories overflow"))?;
        if i64::try_from(offsets_len).is_err() || i64::try_from(num_points).is_err() {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "CSR count exceeds Arrow i64 length",
            ));
        }
        let offsets_bytes = offsets_len
            .checked_mul(8)
            .ok_or_else(|| MobilityError::new(ErrorCode::InvalidParameter, "device offsets byte extent overflow"))?;
        let points_bytes = num_points
            .checked_mul(8)
            .ok_or_else(|| MobilityError::new(ErrorCode::InvalidParameter, "device points byte extent overflow"))?;
        let ids_bytes = num_trajectories
            .checked_mul(8)
            .ok_or_else(|| MobilityError::new(ErrorCode::InvalidParameter, "device traj_ids byte extent overflow"))?;

        let check_dptr = |dptr: u64, byte_len: usize, label: &str| -> Result<()> {
            if byte_len > 0 && dptr == 0 {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    format!("CUDA device pointer for '{label}' is null for non-empty column"),
                ));
            }
            if (dptr & 7) != 0 {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    format!("CUDA device pointer 0x{dptr:x} for '{label}' is not 8-byte aligned"),
                ));
            }
            if byte_len > 0 && dptr.checked_add(byte_len as u64).is_none() {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    format!("CUDA device address range overflow for '{label}'"),
                ));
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

    /// Validate and extract a `DeviceTrajectoryDescriptor` from zero-offset `ARROW_DEVICE_CUDA` `ArrowDeviceArray` columns.
    ///
    /// # Safety
    /// Every `(ArrowSchema, ArrowDeviceArray)` descriptor (its host-side metadata arrays `buffers`, `format`)
    /// must be valid; data pointers `buffers[1]` are treated strictly as `ARROW_DEVICE_CUDA` `u64` addresses and never dereferenced on host.
    pub unsafe fn from_arrow_device_columns(
        traj_offsets: (&ArrowSchema, &ArrowDeviceArray),
        x: (&ArrowSchema, &ArrowDeviceArray),
        y: (&ArrowSchema, &ArrowDeviceArray),
        t_ns: (&ArrowSchema, &ArrowDeviceArray),
        traj_ids: Option<(&ArrowSchema, &ArrowDeviceArray)>,
        coord_mode: CoordMode,
    ) -> Result<Self> {
        let inspect = |schema: &ArrowSchema, dev: &ArrowDeviceArray, kind: &str| -> Result<(i64, usize, u64, usize)> {
            let fmt = schema_format_str(schema)?;
            let fmt_ok = match kind {
                "i64" => fmt == "l",
                "f64" => fmt == "g",
                "ts" => fmt == "l" || fmt.starts_with("tsn:"),
                _ => false,
            };
            if !fmt_ok || schema.n_children != 0 {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    format!("unexpected Arrow format '{fmt}' for CUDA column"),
                ));
            }
            if dev.device_type != ARROW_DEVICE_CUDA {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    format!("expected ARROW_DEVICE_CUDA (2), got device_type={}", dev.device_type),
                ));
            }
            let a = &dev.array;
            if a.is_released()
                || a.length < 0
                || a.n_buffers != 2
                || a.buffers.is_null()
                || a.n_children != 0
                || !a.dictionary.is_null()
            {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    "malformed ArrowDeviceArray descriptor",
                ));
            }
            // Device CSR kernels index `x[offsets[ti]..offsets[ti + 1]]` from element 0; sliced offsets are invalid.
            if a.offset != 0 {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    "ARROW_DEVICE_CUDA CSR columns require ArrowArray offset == 0",
                ));
            }
            let len = usize::try_from(a.length).map_err(|_| {
                MobilityError::new(
                    ErrorCode::InvalidParameter,
                    "ARROW_DEVICE_CUDA column length exceeds usize",
                )
            })?;
            if a.null_count < -1 || a.null_count > 0 {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    "CUDA TrajectoryBuffer columns cannot contain NULL elements",
                ));
            }
            // SAFETY: `n_buffers == 2` and `!buffers.is_null()` verified above; `buffers` itself is host-resident per Arrow C Device spec.
            let (validity_ptr, raw_data_ptr) = unsafe { (*a.buffers, *a.buffers.add(1)) };
            if a.null_count == -1 && !validity_ptr.is_null() && len > 0 {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    "unverified CUDA validity bitmap (null_count == -1) rejected without device scan",
                ));
            }
            let base_dptr = raw_data_ptr as u64;
            let effective_dptr = if len == 0 && base_dptr == 0 { 0 } else { base_dptr };
            Ok((dev.device_id, len, effective_dptr, dev.sync_event as usize))
        };

        let (dev_off, off_len, off_dptr, ev_off) = inspect(traj_offsets.0, traj_offsets.1, "i64")?;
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
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "ARROW_DEVICE_CUDA columns reside on mismatched device_id ordinals",
            ));
        }
        if x_len != y_len || x_len != t_len {
            return Err(MobilityError::new(
                ErrorCode::LengthMismatch,
                format!("CUDA point column lengths ({x_len}, {y_len}, {t_len}) do not match"),
            ));
        }
        let mut sync_event_addr = ev_off;
        for ev in [ev_x, ev_y, ev_t] {
            if sync_event_addr == 0 {
                sync_event_addr = ev;
            } else if ev != 0 && ev != sync_event_addr {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    "ARROW_DEVICE_CUDA columns carry conflicting non-null sync_event pointers",
                ));
            }
        }

        let ids_dptr = match traj_ids {
            Some((s, d)) => {
                let (dev_id, id_len, dptr, ev_id) = inspect(s, d, "i64")?;
                if dev_id != dev_off {
                    return Err(MobilityError::new(
                        ErrorCode::InvalidParameter,
                        "traj_ids resides on a mismatched CUDA device_id",
                    ));
                }
                if id_len != m {
                    return Err(MobilityError::new(
                        ErrorCode::LengthMismatch,
                        format!("CUDA traj_ids length {id_len} does not match trajectory count {m}"),
                    ));
                }
                if sync_event_addr == 0 {
                    sync_event_addr = ev_id;
                } else if ev_id != 0 && ev_id != sync_event_addr {
                    return Err(MobilityError::new(
                        ErrorCode::InvalidParameter,
                        "traj_ids carries a conflicting non-null sync_event pointer",
                    ));
                }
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

    /// Export all device columns of `self` as owned `(ArrowSchema, ArrowDeviceArray)` pairs retaining `owner`.
    pub fn export_arrow_device_columns(
        &self,
        ts_format: TimestampFormat,
        owner: Arc<dyn Any + Send + Sync>,
    ) -> Result<ExportedDeviceTrajectoryColumns> {
        let mk_col = |fmt: &str, name: &str, len: usize, dptr: u64| -> Result<(ArrowSchema, ArrowDeviceArray)> {
            let schema = build_schema(fmt, name, None, 0, Vec::new(), Some(Arc::clone(&owner)))?;
            let data_ptr = if len == 0 {
                ptr::null()
            } else {
                dptr as usize as *const c_void
            };
            let array = build_array(
                len as i64,
                vec![ptr::null(), data_ptr],
                Vec::new(),
                Some(Arc::clone(&owner)),
            );
            let dev_array = ArrowDeviceArray {
                array,
                device_id: self.device_id,
                device_type: ARROW_DEVICE_CUDA,
                sync_event: self.sync_event_ptr(),
                reserved: [0; 3],
            };
            Ok((schema, dev_array))
        };

        let traj_offsets = mk_col("l", "traj_offsets", self.num_trajectories + 1, self.traj_offsets_dptr)?;
        let x = mk_col("g", "x", self.num_points, self.x_dptr)?;
        let y = mk_col("g", "y", self.num_points, self.y_dptr)?;
        let t_ns = mk_col(ts_format.format_str(), "t_ns", self.num_points, self.t_ns_dptr)?;
        let traj_ids = match self.traj_ids_dptr {
            Some(dptr) => Some(mk_col("l", "traj_ids", self.num_trajectories, dptr)?),
            None => None,
        };
        Ok(ExportedDeviceTrajectoryColumns {
            traj_offsets,
            x,
            y,
            t_ns,
            traj_ids,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RefusalClass;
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
            assert_eq!(std::mem::size_of::<ArrowDeviceArray>(), 128);
        }
    }

    #[test]
    fn trajectory_columns_round_trip_and_reclaim_backing_memory_once() {
        for ts_fmt in [TimestampFormat::TimestampNs, TimestampFormat::Int64] {
            let buf = Arc::new(
                TrajectoryBuffer::new(
                    vec![0, 0, 2, 5],
                    vec![-73.985, -73.980, -73.990, -73.988, -73.985],
                    vec![40.748, 40.752, 40.730, 40.735, 40.740],
                    vec![1_000, 2_000, 100, 200, 300],
                    Some(vec![10, 20, 30]),
                    CoordMode::Wgs84Sphere,
                )
                .unwrap(),
            );
            let weak = Arc::downgrade(&buf);
            let mut cols = export_trajectory_columns(buf, ts_fmt).unwrap();
            assert!(weak.upgrade().is_some());

            let round_tripped = unsafe {
                import_trajectory_columns(
                    (&cols.traj_offsets.0, &cols.traj_offsets.1),
                    (&cols.x.0, &cols.x.1),
                    (&cols.y.0, &cols.y.1),
                    (&cols.t_ns.0, &cols.t_ns.1),
                    Some((&cols.traj_ids.0, &cols.traj_ids.1)),
                    CoordMode::Wgs84Sphere,
                )
            }
            .unwrap();
            assert_eq!(&round_tripped, weak.upgrade().unwrap().as_ref());

            // Explicit release on some columns + automatic Drop on the rest must drop `TrajectoryBuffer` once.
            unsafe {
                release_schema(&mut cols.traj_offsets.0);
                release_array(&mut cols.traj_offsets.1);
                // Second explicit release is a no-op.
                release_schema(&mut cols.traj_offsets.0);
                release_array(&mut cols.traj_offsets.1);
            }
            assert!(cols.traj_offsets.0.is_released());
            assert!(cols.traj_offsets.1.is_released());
            drop(cols);
            assert!(weak.upgrade().is_none(), "Arc<TrajectoryBuffer> leaked after Arrow release");
        }
    }

    #[test]
    fn drop_tracker_confirms_single_release_across_primitive_and_geoarrow_linestring() {
        let drop_count = Arc::new(AtomicUsize::new(0));
        {
            let tracker = Arc::new(DropTracker {
                drops: Arc::clone(&drop_count),
            });
            let data = [10_i64, 20, 30, 40];
            let (mut schema, mut array) =
                export_int64_column("ids", &data, tracker as Arc<dyn Any + Send + Sync>).unwrap();
            assert_eq!(drop_count.load(Ordering::SeqCst), 0);

            unsafe {
                release_schema(&mut schema);
                assert_eq!(drop_count.load(Ordering::SeqCst), 0);
                release_array(&mut array);
                assert_eq!(drop_count.load(Ordering::SeqCst), 1);
                release_array(&mut array);
                assert_eq!(drop_count.load(Ordering::SeqCst), 1);
            }
        }
        assert_eq!(drop_count.load(Ordering::SeqCst), 1);

        // GeoArrow `geoarrow.linestring` nested hierarchy round-trip and leak check.
        let buf = Arc::new(
            TrajectoryBuffer::new(
                vec![0, 3, 3, 5],
                vec![0.0, 100.0, 200.0, 50.0, 75.0],
                vec![10.0, 20.0, 30.0, -5.0, -2.5],
                vec![0, 1_000_000_000, 2_000_000_000, 500, 1_500],
                Some(vec![101, 102, 103]),
                CoordMode::PlanarMetres,
            )
            .unwrap(),
        );
        let weak = Arc::downgrade(&buf);
        let t_copy = buf.t_ns().to_vec();
        let ids_copy = buf.traj_ids().to_vec();
        let (mut ga_schema, mut ga_array) = export_geoarrow_linestring(buf, "geometry").unwrap();

        let imported = unsafe {
            import_geoarrow_linestring(
                &ga_schema,
                &ga_array,
                &t_copy,
                Some(ids_copy),
                CoordMode::PlanarMetres,
            )
        }
        .unwrap();
        assert_eq!(&imported, weak.upgrade().unwrap().as_ref());

        unsafe {
            release_schema(&mut ga_schema);
            release_array(&mut ga_array);
        }
        assert!(weak.upgrade().is_none(), "nested geoarrow.linestring leaked TrajectoryBuffer");
    }

    #[test]
    fn host_import_supports_nonzero_offset_and_rejects_nulls_or_released_inputs() {
        let backing = Arc::new(()) as Arc<dyn Any + Send + Sync>;
        let values = [999.0_f64, 1.5, 2.5, 3.5, 888.0];
        let (schema, mut array) = export_float64_column("x", &values, backing).unwrap();
        array.offset = 1;
        array.length = 3;

        let sliced = unsafe { import_float64_column(&schema, &array) }.unwrap();
        assert_eq!(sliced, vec![1.5, 2.5, 3.5]);

        // Unknown null count (-1) with a cleared validity bit inside [offset, offset + length) fails closed.
        let validity_with_null: [u8; 1] = [0b1111_1011]; // bit 2 == 0 (within 1..4)
        let mut buffers_with_null: [*const c_void; 2] = [
            validity_with_null.as_ptr().cast::<c_void>(),
            values.as_ptr().cast::<c_void>(),
        ];
        let null_view = ArrowArray {
            length: 3,
            null_count: -1,
            offset: 1,
            n_buffers: 2,
            n_children: 0,
            buffers: buffers_with_null.as_mut_ptr(),
            children: ptr::null_mut(),
            dictionary: ptr::null_mut(),
            release: Some(release_arrow_array_cb),
            private_data: ptr::null_mut(),
        };
        let err = unsafe { import_float64_column(&schema, &null_view) }.unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);
        assert_eq!(err.refusal_class, RefusalClass::InvalidInput);
        // Prevent `Drop` on stack-borrowed `null_view` from freeing stack `buffers_with_null`.
        std::mem::forget(null_view);

        unsafe { release_array(&mut array) };
        let err = unsafe { import_float64_column(&schema, &array) }.unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);
    }

    #[test]
    fn cuda_device_trajectory_descriptor_validates_u64_pointers_and_round_trips() {
        let desc = DeviceTrajectoryDescriptor::validate(
            0,
            4,
            128,
            0x7f00_0001_0000_u64,
            0x7f00_0002_0000_u64,
            0x7f00_0003_0000_u64,
            0x7f00_0004_0000_u64,
            Some(0x7f00_0005_0000_u64),
            0xdead_beef_0000_usize,
            CoordMode::PlanarMetres,
        )
        .unwrap();

        let drop_count = Arc::new(AtomicUsize::new(0));
        let owner = Arc::new(DropTracker {
            drops: Arc::clone(&drop_count),
        }) as Arc<dyn Any + Send + Sync>;

        let mut exported = desc
            .export_arrow_device_columns(TimestampFormat::TimestampNs, owner)
            .unwrap();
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

        // Nonzero `offset` on any CSR device column is rejected with `InvalidParameter`.
        for col_idx in 0..5 {
            match col_idx {
                0 => exported.traj_offsets.1.array.offset = 1,
                1 => exported.x.1.array.offset = 4,
                2 => exported.y.1.array.offset = 4,
                3 => exported.t_ns.1.array.offset = -1,
                _ => exported.traj_ids.as_mut().unwrap().1.array.offset = 1,
            }
            let err = unsafe {
                DeviceTrajectoryDescriptor::from_arrow_device_columns(
                    (&exported.traj_offsets.0, &exported.traj_offsets.1),
                    (&exported.x.0, &exported.x.1),
                    (&exported.y.0, &exported.y.1),
                    (&exported.t_ns.0, &exported.t_ns.1),
                    exported.traj_ids.as_ref().map(|(s, d)| (s, d)),
                    CoordMode::PlanarMetres,
                )
            }
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidParameter);
            assert_eq!(err.refusal_class, RefusalClass::InvalidInput);
            exported.traj_offsets.1.array.offset = 0;
            exported.x.1.array.offset = 0;
            exported.y.1.array.offset = 0;
            exported.t_ns.1.array.offset = 0;
            exported.traj_ids.as_mut().unwrap().1.array.offset = 0;
        }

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

        unsafe { release_device_array(&mut exported.x.1) };
        drop(exported);
        assert_eq!(drop_count.load(Ordering::SeqCst), 1);

        // Misaligned, null, and overflowing device pointers are rejected.
        let err = DeviceTrajectoryDescriptor::validate(
            0,
            1,
            10,
            0x1004,
            0x2000,
            0x3000,
            0x4000,
            None,
            0,
            CoordMode::PlanarMetres,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);

        let err = DeviceTrajectoryDescriptor::validate(
            0,
            1,
            10,
            0x1000,
            0,
            0x3000,
            0x4000,
            None,
            0,
            CoordMode::PlanarMetres,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);

        let err = DeviceTrajectoryDescriptor::validate(
            0,
            1,
            10,
            0xffff_ffff_ffff_fff8,
            0x2000,
            0x3000,
            0x4000,
            None,
            0,
            CoordMode::PlanarMetres,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);
    }

    #[test]
    fn geoarrow_linestring_slices_struct_offsets_and_rejects_malformed_bounds() {
        let custom_offsets = [99_i64, 0, 2, 5, 7];
        let overshoot_offsets = [0_i64, 0, 2, 6];
        let underflow_offsets = [0_i64, 10, i64::MIN, 12];

        // Export a 4-trajectory, 8-vertex buffer, then slice at all 3 Arrow levels (`list`, `struct`, and child ordinates).
        let buf = Arc::new(
            TrajectoryBuffer::new(
                vec![0, 1, 3, 6, 8],
                vec![900.0, 901.0, 10.0, 20.0, 30.0, 40.0, 50.0, 999.0],
                vec![800.0, 801.0, 1.0, 2.0, 3.0, 4.0, 5.0, 888.0],
                vec![0, 1, 10, 20, 30, 40, 50, 60],
                None,
                CoordMode::PlanarMetres,
            )
            .unwrap(),
        );
        let (ga_schema, mut ga_array) = export_geoarrow_linestring(buf, "geometry").unwrap();

        // Physical x/y have 8 items: slice child x/y by offset=1, length=7 -> [901, 10, 20, 30, 40, 50, 999].
        // Slice struct by offset=1, length=5 -> logical struct vertices [10, 20, 30, 40, 50] (indices 0..5).
        // Slice list by offset=1, length=2 over custom offsets [99, 0, 2, 5, 7] -> trajectories of length 2 and 3.
        unsafe {
            *ga_array.buffers.add(1) = custom_offsets.as_ptr().cast::<c_void>();
            ga_array.offset = 1;
            ga_array.length = 2;
            let struct_arr = &mut **ga_array.children;
            struct_arr.offset = 1;
            struct_arr.length = 5;
            let x_arr = &mut **struct_arr.children;
            let y_arr = &mut **struct_arr.children.add(1);
            x_arr.offset = 1;
            x_arr.length = 7;
            y_arr.offset = 1;
            y_arr.length = 7;
        }

        let sliced = unsafe {
            import_geoarrow_linestring(
                &ga_schema,
                &ga_array,
                &[100, 200, 10, 20, 30],
                Some(vec![7, 8]),
                CoordMode::PlanarMetres,
            )
        }
        .unwrap();
        assert_eq!(sliced.traj_offsets(), &[0, 2, 5]);
        assert_eq!(sliced.x(), &[10.0, 20.0, 30.0, 40.0, 50.0]);
        assert_eq!(sliced.y(), &[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(sliced.traj_ids(), &[7, 8]);

        // Offsets exceeding `struct_array.length` (0..5 vs 0..6) must fail closed with `LengthMismatch`.
        unsafe {
            *ga_array.buffers.add(1) = overshoot_offsets.as_ptr().cast::<c_void>();
        }
        let err = unsafe {
            import_geoarrow_linestring(&ga_schema, &ga_array, &[1, 2, 3, 4, 5, 6], None, CoordMode::PlanarMetres)
        }
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::LengthMismatch);

        // Non-monotonic `[10, i64::MIN, 12]` offsets must return `NonMonotonicOffsets` without signed overflow panic.
        unsafe {
            *ga_array.buffers.add(1) = underflow_offsets.as_ptr().cast::<c_void>();
        }
        let err = unsafe {
            import_geoarrow_linestring(&ga_schema, &ga_array, &[1, 2], None, CoordMode::PlanarMetres)
        }
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::NonMonotonicOffsets);

        // Negative or overflowing `offset`/`length` on `list`, `struct`, and child ordinate arrays fail with `InvalidParameter`.
        unsafe {
            *ga_array.buffers.add(1) = custom_offsets.as_ptr().cast::<c_void>();
            let struct_arr = &mut **ga_array.children;
            struct_arr.offset = -1;
            let err = import_geoarrow_linestring(&ga_schema, &ga_array, &[1, 2, 3, 4, 5], None, CoordMode::PlanarMetres)
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidParameter);
            struct_arr.offset = i64::MAX;
            let err = import_geoarrow_linestring(&ga_schema, &ga_array, &[1, 2, 3, 4, 5], None, CoordMode::PlanarMetres)
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidParameter);
            struct_arr.offset = 1;

            let x_arr = &mut **struct_arr.children;
            x_arr.length = -2;
            let err = import_geoarrow_linestring(&ga_schema, &ga_array, &[1, 2, 3, 4, 5], None, CoordMode::PlanarMetres)
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidParameter);
            x_arr.length = 7;

            ga_array.offset = i64::MAX - 1;
            ga_array.length = 1; // `offset + length == i64::MAX`, so `list_offset + m + 1` overflows!
            let err = import_geoarrow_linestring(&ga_schema, &ga_array, &[1], None, CoordMode::PlanarMetres)
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidParameter);

            ga_array.offset = -1;
            ga_array.length = 2;
            let err = import_geoarrow_linestring(&ga_schema, &ga_array, &[1], None, CoordMode::PlanarMetres)
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidParameter);
        }
    }
}
