// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Rust Parquet I/O (`parquet = "60"`) for segmented CSR [`TrajectoryBuffer`]s,
//! generic Arrow [`RecordBatch`] tables, and spatial tessellation [`TileTable`]s.

use crate::arrow_ffi::{record_batch_to_trajectory_buffer, trajectory_buffer_to_record_batch};
use crate::buffer::TrajectoryBuffer;
use crate::error::{ErrorCode, MobilityError, Result};
use crate::geodesy::CoordMode;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int32Type, Int64Type, UInt32Type, UInt64Type};
use arrow_array::{Array, ArrayRef, RecordBatch, RecordBatchOptions};
use arrow_schema::{DataType, Schema};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::arrow_writer::ArrowWriter;
use parquet::arrow::ProjectionMask;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use parquet::schema::types::SchemaDescriptor;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

const DEFAULT_PARQUET_BATCH_SIZE: usize = 65_536;

const TRAJ_ID_CANDIDATES: &[&str] = &["traj_id", "user_id", "uid", "id", "trajectory_id"];
const X_CANDIDATES: &[&str] = &["x", "lon", "lng", "longitude"];
const Y_CANDIDATES: &[&str] = &["y", "lat", "latitude"];
const T_CANDIDATES: &[&str] = &["t_ns", "t", "timestamp", "tracked_at", "datetime", "time"];

const TILE_RELEVANCE_CANDIDATES: &[&str] = &["relevance", "population", "mass"];
const TILE_OUTFLOW_CANDIDATES: &[&str] = &["outflow", "tot_outflow", "outflows"];
const TILE_INFLOW_CANDIDATES: &[&str] = &["inflow", "tot_inflow", "inflows"];

/// Column-name overrides for reading trajectories from Parquet files.
///
/// Any field left as `None` is auto-detected from standard mobility schema conventions:
/// - `traj_id_col`: `["traj_id", "user_id", "uid", "id", "trajectory_id"]`
/// - `x_col`: `["x", "lon", "lng", "longitude"]`
/// - `y_col`: `["y", "lat", "latitude"]`
/// - `t_col`: `["t_ns", "t", "timestamp", "tracked_at", "datetime", "time"]`
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParquetColumnSpec {
    pub traj_id_col: Option<String>,
    pub x_col: Option<String>,
    pub y_col: Option<String>,
    pub t_col: Option<String>,
}

/// Spatial tessellation tile table for Radiation and Gravity OD-flow models.
#[derive(Debug, Clone, PartialEq)]
pub struct TileTable {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub relevance: Vec<f64>,
    pub outflows: Vec<f64>,
    pub inflows: Option<Vec<f64>>,
}

#[inline]
fn invalid_param(detail: impl Into<String>) -> MobilityError {
    MobilityError::new(ErrorCode::InvalidParameter, detail)
}

#[inline]
fn io_err(path: &Path, op: &str, err: impl std::fmt::Display) -> MobilityError {
    invalid_param(format!("Parquet {op} failed for '{}': {err}", path.display()))
}

fn find_column_name(schema: &Schema, candidates: &[&str]) -> Option<String> {
    for &cand in candidates {
        if schema.index_of(cand).is_ok() {
            return Some(cand.to_string());
        }
    }
    for &cand in candidates {
        if let Some(field) = schema.fields().iter().find(|f| f.name().eq_ignore_ascii_case(cand)) {
            return Some(field.name().clone());
        }
    }
    None
}

fn resolve_required_column(
    schema: &Schema,
    explicit: Option<&str>,
    candidates: &[&str],
    role: &str,
) -> Result<String> {
    if let Some(name) = explicit {
        if schema.index_of(name).is_ok() {
            return Ok(name.to_string());
        }
        let available: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        return Err(invalid_param(format!(
            "specified {role} column '{name}' not found in Parquet schema (available: {available:?})"
        )));
    }
    find_column_name(schema, candidates).ok_or_else(|| {
        let available: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        invalid_param(format!(
            "could not auto-detect {role} column from candidates {candidates:?} (available: {available:?})"
        ))
    })
}

fn build_root_projection(parquet_schema: &SchemaDescriptor, col_names: &[&str]) -> Option<ProjectionMask> {
    let root_fields = parquet_schema.root_schema().get_fields();
    let mut indices = Vec::with_capacity(col_names.len());
    for &name in col_names {
        indices.push(root_fields.iter().position(|f| f.name() == name)?);
    }
    Some(ProjectionMask::roots(parquet_schema, indices))
}

fn append_numeric_as_f64(col: &ArrayRef, col_name: &str, out: &mut Vec<f64>) -> Result<()> {
    if col.null_count() > 0 {
        return Err(invalid_param(format!(
            "tile column '{col_name}' contains {} null value(s)",
            col.null_count()
        )));
    }
    match col.data_type() {
        DataType::Float64 => out.extend_from_slice(col.as_primitive::<Float64Type>().values()),
        DataType::Float32 => out.extend(col.as_primitive::<Float32Type>().values().iter().map(|&v| v as f64)),
        DataType::Int64 => out.extend(col.as_primitive::<Int64Type>().values().iter().map(|&v| v as f64)),
        DataType::Int32 => out.extend(col.as_primitive::<Int32Type>().values().iter().map(|&v| v as f64)),
        DataType::UInt64 => out.extend(col.as_primitive::<UInt64Type>().values().iter().map(|&v| v as f64)),
        DataType::UInt32 => out.extend(col.as_primitive::<UInt32Type>().values().iter().map(|&v| v as f64)),
        other => {
            return Err(invalid_param(format!(
                "tile column '{col_name}' has unsupported numeric type {other:?}; expected Float64, Float32, Int64, Int32, UInt64, or UInt32"
            )));
        }
    }
    Ok(())
}

/// Read a Parquet file into a validated CSR [`TrajectoryBuffer`] using column-projection pushdown.
pub fn read_trajectories_parquet(
    path: impl AsRef<Path>,
    cols: &ParquetColumnSpec,
    mode: CoordMode,
) -> Result<TrajectoryBuffer> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|e| io_err(path, "open", e))?;
    let mut builder =
        ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| io_err(path, "read header", e))?;

    let schema = builder.schema();
    let traj_id_col =
        resolve_required_column(schema, cols.traj_id_col.as_deref(), TRAJ_ID_CANDIDATES, "traj_id")?;
    let x_col = resolve_required_column(schema, cols.x_col.as_deref(), X_CANDIDATES, "x")?;
    let y_col = resolve_required_column(schema, cols.y_col.as_deref(), Y_CANDIDATES, "y")?;
    let t_col = resolve_required_column(schema, cols.t_col.as_deref(), T_CANDIDATES, "t")?;

    if let Some(mask) =
        build_root_projection(builder.parquet_schema(), &[&traj_id_col, &x_col, &y_col, &t_col])
    {
        builder = builder.with_projection(mask);
    }

    let reader = builder
        .with_batch_size(DEFAULT_PARQUET_BATCH_SIZE)
        .build()
        .map_err(|e| io_err(path, "build reader", e))?;
    let mut batches = Vec::new();
    for batch_res in reader {
        batches.push(batch_res.map_err(|e| io_err(path, "decode batch", e))?);
    }
    record_batch_to_trajectory_buffer(&batches, &traj_id_col, &x_col, &y_col, &t_col, mode)
}

/// Write a [`TrajectoryBuffer`] to a Zstd-compressed Parquet file.
pub fn write_trajectories_parquet(buf: &TrajectoryBuffer, path: impl AsRef<Path>) -> Result<()> {
    let batch = trajectory_buffer_to_record_batch(buf)?;
    write_record_batch_parquet(&batch, path)
}

/// Write an Arrow [`RecordBatch`] to a Zstd-compressed Parquet file.
pub fn write_record_batch_parquet(batch: &RecordBatch, path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    let file = File::create(path).map_err(|e| io_err(path, "create", e))?;
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(Default::default()))
        .build();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props))
        .map_err(|e| io_err(path, "initialize writer", e))?;
    writer.write(batch).map_err(|e| io_err(path, "write batch", e))?;
    writer.close().map_err(|e| io_err(path, "close writer", e))?;
    Ok(())
}

/// Read all Arrow [`RecordBatch`]es from a Parquet file, preserving top-level Arrow schema metadata.
pub fn read_record_batches_parquet(path: impl AsRef<Path>) -> Result<Vec<RecordBatch>> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|e| io_err(path, "open", e))?;
    let builder =
        ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| io_err(path, "read header", e))?;
    let file_schema = Arc::clone(builder.schema());
    let has_metadata = !file_schema.metadata().is_empty();
    let reader = builder
        .with_batch_size(DEFAULT_PARQUET_BATCH_SIZE)
        .build()
        .map_err(|e| io_err(path, "build reader", e))?;

    let mut batches = Vec::new();
    for batch_res in reader {
        let batch = batch_res.map_err(|e| io_err(path, "decode batch", e))?;
        if has_metadata {
            let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
            let with_meta = RecordBatch::try_new_with_options(
                Arc::clone(&file_schema),
                batch.columns().to_vec(),
                &options,
            )
            .map_err(|e| io_err(path, "attach schema metadata", e))?;
            batches.push(with_meta);
        } else {
            batches.push(batch);
        }
    }
    Ok(batches)
}

/// Read a spatial tessellation Parquet file into a [`TileTable`].
///
/// Auto-detects `x`/`lon`/`lng`/`longitude`, `y`/`lat`/`latitude`,
/// `relevance`/`population`/`mass`, `outflow`/`tot_outflow`/`outflows`, and optional
/// `inflow`/`tot_inflow`/`inflows`.
pub fn read_tiles_parquet(path: impl AsRef<Path>) -> Result<TileTable> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|e| io_err(path, "open", e))?;
    let mut builder =
        ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| io_err(path, "read header", e))?;

    let schema = builder.schema();
    let x_col = resolve_required_column(schema, None, X_CANDIDATES, "x")?;
    let y_col = resolve_required_column(schema, None, Y_CANDIDATES, "y")?;
    let rel_col = resolve_required_column(schema, None, TILE_RELEVANCE_CANDIDATES, "relevance")?;
    let out_col = resolve_required_column(schema, None, TILE_OUTFLOW_CANDIDATES, "outflow")?;
    let in_col = find_column_name(schema, TILE_INFLOW_CANDIDATES);

    let mut projected = vec![x_col.as_str(), y_col.as_str(), rel_col.as_str(), out_col.as_str()];
    if let Some(ref c) = in_col {
        projected.push(c.as_str());
    }
    if let Some(mask) = build_root_projection(builder.parquet_schema(), &projected) {
        builder = builder.with_projection(mask);
    }

    let reader = builder
        .with_batch_size(DEFAULT_PARQUET_BATCH_SIZE)
        .build()
        .map_err(|e| io_err(path, "build reader", e))?;

    let (mut x, mut y, mut relevance, mut outflows) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut inflows = in_col.as_ref().map(|_| Vec::new());

    for batch_res in reader {
        let batch = batch_res.map_err(|e| io_err(path, "decode batch", e))?;
        let get_col = |name: &str| {
            batch
                .column_by_name(name)
                .ok_or_else(|| invalid_param(format!("missing column '{name}'")))
        };
        append_numeric_as_f64(get_col(&x_col)?, &x_col, &mut x)?;
        append_numeric_as_f64(get_col(&y_col)?, &y_col, &mut y)?;
        append_numeric_as_f64(get_col(&rel_col)?, &rel_col, &mut relevance)?;
        append_numeric_as_f64(get_col(&out_col)?, &out_col, &mut outflows)?;
        if let (Some(ref col_name), Some(ref mut dst)) = (&in_col, &mut inflows) {
            append_numeric_as_f64(get_col(col_name)?, col_name, dst)?;
        }
    }

    Ok(TileTable {
        x,
        y,
        relevance,
        outflows,
        inflows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow_ffi::{trips_to_record_batch, COORD_MODE_METADATA_KEY};
    use crate::trackintel::TripRecord;
    use arrow_array::{
        Float32Array, Float64Array, Int32Array, Int64Array, StringArray, TimestampMillisecondArray,
    };
    use arrow_schema::{Field, TimeUnit};
    use parquet::file::reader::{FileReader, SerializedFileReader};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempParquet {
        path: PathBuf,
    }

    impl TempParquet {
        fn new(tag: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            Self {
                path: std::env::temp_dir().join(format!(
                    "cugeo_mobility_io_{}_{}_{}.parquet",
                    std::process::id(),
                    tag,
                    seq
                )),
            }
        }
    }

    impl Drop for TempParquet {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    #[test]
    fn trajectories_parquet_zstd_round_trip_and_empty_buffer() {
        let tmp = TempParquet::new("traj_rt");
        let buf = TrajectoryBuffer::new(
            vec![0, 2, 5],
            vec![-73.985, -73.980, -73.990, -73.988, -73.985],
            vec![40.748, 40.752, 40.730, 40.735, 40.740],
            vec![1_000, 2_000, 100, 200, 300],
            Some(vec![10, 20]),
            CoordMode::Wgs84Sphere,
        )
        .unwrap();

        write_trajectories_parquet(&buf, &tmp.path).unwrap();

        let reader = SerializedFileReader::new(File::open(&tmp.path).unwrap()).unwrap();
        assert_eq!(reader.metadata().num_row_groups(), 1);
        assert_eq!(
            reader.metadata().row_group(0).column(0).compression(),
            Compression::ZSTD(Default::default())
        );

        let batches = read_record_batches_parquet(&tmp.path).unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(
            batches[0].schema().metadata().get(COORD_MODE_METADATA_KEY).map(String::as_str),
            Some("wgs84")
        );

        let loaded =
            read_trajectories_parquet(&tmp.path, &ParquetColumnSpec::default(), CoordMode::Wgs84Sphere)
                .unwrap();
        assert_eq!(loaded, buf);

        let tmp_empty = TempParquet::new("traj_empty");
        let empty = TrajectoryBuffer::new(vec![0], vec![], vec![], vec![], None, CoordMode::PlanarMetres).unwrap();
        write_trajectories_parquet(&empty, &tmp_empty.path).unwrap();
        let loaded_empty =
            read_trajectories_parquet(&tmp_empty.path, &ParquetColumnSpec::default(), CoordMode::PlanarMetres)
                .unwrap();
        assert_eq!(loaded_empty, empty);
    }

    #[test]
    fn trajectories_parquet_auto_detects_aliases_projects_and_supports_overrides() {
        let tmp = TempParquet::new("traj_alias");
        let schema = Arc::new(Schema::new(vec![
            Field::new("user_id", DataType::Int32, false),
            Field::new("lon", DataType::Float32, false),
            Field::new("lat", DataType::Float32, false),
            Field::new("tracked_at", DataType::Timestamp(TimeUnit::Millisecond, None), false),
            Field::new("extra_tag", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![5, 2, 5])) as ArrayRef,
                Arc::new(Float32Array::from(vec![1.0_f32, 3.0_f32, 2.0_f32])) as ArrayRef,
                Arc::new(Float32Array::from(vec![10.0_f32, 30.0_f32, 20.0_f32])) as ArrayRef,
                Arc::new(TimestampMillisecondArray::from(vec![200_i64, 50_i64, 100_i64])) as ArrayRef,
                Arc::new(StringArray::from(vec![Some("a"), None, Some("c")])) as ArrayRef,
            ],
        )
        .unwrap();
        write_record_batch_parquet(&batch, &tmp.path).unwrap();

        let loaded =
            read_trajectories_parquet(&tmp.path, &ParquetColumnSpec::default(), CoordMode::Wgs84Sphere)
                .unwrap();
        assert_eq!(loaded.traj_ids(), &[2, 5]);
        assert_eq!(loaded.traj_offsets(), &[0, 1, 3]);
        assert_eq!(loaded.t_ns(), &[50_000_000, 100_000_000, 200_000_000]);
        assert_eq!(loaded.x(), &[3.0, 2.0, 1.0]);

        let bad_spec = ParquetColumnSpec {
            traj_id_col: Some("nonexistent".to_string()),
            ..Default::default()
        };
        assert_eq!(
            read_trajectories_parquet(&tmp.path, &bad_spec, CoordMode::Wgs84Sphere).unwrap_err().code,
            ErrorCode::InvalidParameter
        );
    }

    #[test]
    fn record_batch_parquet_preserves_nullable_trip_columns() {
        let tmp = TempParquet::new("trips_rt");
        let trips = vec![
            TripRecord {
                trip_id: 0,
                traj_id: 7,
                origin_staypoint_idx: Some(1),
                destination_staypoint_idx: None,
                started_at_ns: 100,
                finished_at_ns: 500,
                tripleg_count: 1,
            },
            TripRecord {
                trip_id: 1,
                traj_id: 7,
                origin_staypoint_idx: None,
                destination_staypoint_idx: Some(2),
                started_at_ns: 600,
                finished_at_ns: 900,
                tripleg_count: 3,
            },
        ];
        let batch = trips_to_record_batch(&trips).unwrap();
        write_record_batch_parquet(&batch, &tmp.path).unwrap();
        let read_back = read_record_batches_parquet(&tmp.path).unwrap();
        assert_eq!(read_back, vec![batch]);
    }

    #[test]
    fn read_tiles_parquet_auto_detects_columns_with_and_without_inflows() {
        let tmp_with = TempParquet::new("tiles_with_in");
        let batch_with = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("lon", DataType::Float64, false),
                Field::new("lat", DataType::Float64, false),
                Field::new("population", DataType::Int64, false),
                Field::new("tot_outflow", DataType::Float32, false),
                Field::new("tot_inflow", DataType::Int32, false),
            ])),
            vec![
                Arc::new(Float64Array::from(vec![0.0, 1.0, 2.0])) as ArrayRef,
                Arc::new(Float64Array::from(vec![10.0, 11.0, 12.0])) as ArrayRef,
                Arc::new(Int64Array::from(vec![100, 250, 400])) as ArrayRef,
                Arc::new(Float32Array::from(vec![50.0_f32, 75.0_f32, 125.0_f32])) as ArrayRef,
                Arc::new(Int32Array::from(vec![60, 80, 110])) as ArrayRef,
            ],
        )
        .unwrap();
        write_record_batch_parquet(&batch_with, &tmp_with.path).unwrap();

        let tiles = read_tiles_parquet(&tmp_with.path).unwrap();
        assert_eq!(tiles.x, vec![0.0, 1.0, 2.0]);
        assert_eq!(tiles.y, vec![10.0, 11.0, 12.0]);
        assert_eq!(tiles.relevance, vec![100.0, 250.0, 400.0]);
        assert_eq!(tiles.outflows, vec![50.0, 75.0, 125.0]);
        assert_eq!(tiles.inflows, Some(vec![60.0, 80.0, 110.0]));

        let tmp_no = TempParquet::new("tiles_no_in");
        let batch_no = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("x", DataType::Float64, false),
                Field::new("y", DataType::Float64, false),
                Field::new("mass", DataType::Float64, false),
                Field::new("outflow", DataType::Float64, false),
            ])),
            vec![
                Arc::new(Float64Array::from(vec![0.0, 1000.0])) as ArrayRef,
                Arc::new(Float64Array::from(vec![0.0, 0.0])) as ArrayRef,
                Arc::new(Float64Array::from(vec![10.0, 20.0])) as ArrayRef,
                Arc::new(Float64Array::from(vec![100.0, 0.0])) as ArrayRef,
            ],
        )
        .unwrap();
        write_record_batch_parquet(&batch_no, &tmp_no.path).unwrap();

        let tiles_no = read_tiles_parquet(&tmp_no.path).unwrap();
        assert_eq!(tiles_no.inflows, None);
        assert_eq!(tiles_no.relevance, vec![10.0, 20.0]);
        assert_eq!(tiles_no.outflows, vec![100.0, 0.0]);

        let tmp_null = TempParquet::new("tiles_null");
        let batch_null = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("x", DataType::Float64, true),
                Field::new("y", DataType::Float64, false),
                Field::new("relevance", DataType::Float64, false),
                Field::new("outflow", DataType::Float64, false),
            ])),
            vec![
                Arc::new(Float64Array::from(vec![Some(0.0), None])) as ArrayRef,
                Arc::new(Float64Array::from(vec![0.0, 1.0])) as ArrayRef,
                Arc::new(Float64Array::from(vec![10.0, 20.0])) as ArrayRef,
                Arc::new(Float64Array::from(vec![100.0, 50.0])) as ArrayRef,
            ],
        )
        .unwrap();
        write_record_batch_parquet(&batch_null, &tmp_null.path).unwrap();
        assert_eq!(read_tiles_parquet(&tmp_null.path).unwrap_err().code, ErrorCode::InvalidParameter);
    }
}
