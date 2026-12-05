// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Standalone Rust + CUDA CLI (`cugeo-mobility`) for high-throughput Parquet trajectory pipelines,
//! kinematics, PTRAIL features, stay-points/locations/trips, OD flows, and Density-EPR synthesis.

use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use clap::{Args, Parser, Subcommand, ValueEnum};
use cugeo_mobility_core::{
    clean_speed_outliers, cluster_staypoints_dbscan, compute_kinematics, compute_ptrail_features,
    coord_mode_to_str, detect_staypoints_with_gap, flows_to_record_batch,
    generate_epr_trajectories, generate_trips, gravity_flows_doubly_constrained,
    gravity_flows_singly_constrained, kinematics_points_to_record_batch,
    kinematics_summary_to_record_batch, locations_to_record_batch, ptrail_points_to_record_batch,
    ptrail_summary_to_record_batch, radiation_flows, read_tiles_parquet, read_trajectories_parquet,
    smooth_kalman_rts, staypoints_to_record_batch, trips_to_record_batch,
    write_record_batch_parquet, write_trajectories_parquet, CoordMode, EprParams, ErrorCode,
    MobilityError, ParquetColumnSpec, RefusalClass, Result, SimplifyMethod, TrajectoryBuffer,
};
use cugeo_mobility_cuda::{CudaMobilityContext, PipelineBackend, TrajectoryPipeline};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliCoordMode {
    #[value(name = "planar", alias = "planar_metres")]
    Planar,
    #[value(name = "wgs84", alias = "sphere", alias = "wgs84_sphere")]
    Wgs84,
    #[value(name = "wgs84-ellipsoid", alias = "wgs84_ellipsoid", alias = "ellipsoid")]
    Wgs84Ellipsoid,
}

impl From<CliCoordMode> for CoordMode {
    fn from(value: CliCoordMode) -> Self {
        match value {
            CliCoordMode::Planar => CoordMode::PlanarMetres,
            CliCoordMode::Wgs84 => CoordMode::Wgs84Sphere,
            CliCoordMode::Wgs84Ellipsoid => CoordMode::Wgs84Ellipsoid,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliSimplifyMethod {
    #[value(name = "dp", alias = "douglas-peucker")]
    Dp,
    #[value(name = "tdtr", alias = "top-down-time-ratio")]
    Tdtr,
}

impl CliSimplifyMethod {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Dp => "dp",
            Self::Tdtr => "tdtr",
        }
    }
}

impl From<CliSimplifyMethod> for SimplifyMethod {
    fn from(value: CliSimplifyMethod) -> Self {
        match value {
            CliSimplifyMethod::Dp => SimplifyMethod::DouglasPeucker,
            CliSimplifyMethod::Tdtr => SimplifyMethod::TopDownTimeRatio,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliFlowModel {
    Radiation,
    Gravity,
    Sinkhorn,
}

impl CliFlowModel {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Radiation => "radiation",
            Self::Gravity => "gravity",
            Self::Sinkhorn => "sinkhorn",
        }
    }
}

#[derive(Debug, Clone, Default, Args)]
struct ColumnArgs {
    /// Override trajectory/user ID column name in input Parquet files.
    #[arg(long, global = true)]
    traj_id_col: Option<String>,

    /// Override X / longitude column name in input Parquet files.
    #[arg(long, global = true)]
    x_col: Option<String>,

    /// Override Y / latitude column name in input Parquet files.
    #[arg(long, global = true)]
    y_col: Option<String>,

    /// Override timestamp column name in input Parquet files.
    #[arg(long, global = true)]
    t_col: Option<String>,
}

impl ColumnArgs {
    fn to_spec(&self) -> ParquetColumnSpec {
        ParquetColumnSpec {
            traj_id_col: self.traj_id_col.clone(),
            x_col: self.x_col.clone(),
            y_col: self.y_col.clone(),
            t_col: self.t_col.clone(),
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "cugeo-mobility",
    version,
    about = "Standalone Rust + CUDA CLI for Parquet trajectory pipelines, stay-points, flows, and Density-EPR synthesis"
)]
struct Cli {
    /// Force Rayon CPU execution instead of opening a CUDA device.
    #[arg(long, global = true, default_value_t = false)]
    cpu: bool,

    /// CUDA device ordinal when GPU execution is enabled.
    #[arg(long, global = true, default_value_t = 0)]
    device: usize,

    /// Coordinate reference mode for trajectory and tessellation inputs.
    #[arg(long, global = true, value_enum, default_value_t = CliCoordMode::Wgs84)]
    coord_mode: CliCoordMode,

    #[command(flatten)]
    cols: ColumnArgs,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Probe CUDA availability and hardware properties (always exits 0).
    GpuInfo,

    /// Inspect a trajectory Parquet file and print CSR metadata summary.
    Info(InfoArgs),

    /// Compute per-point and optional per-trajectory kinematics (distance, dt, speed, acceleration, bearing).
    Kinematics(KinematicsArgs),

    /// Compute higher-order PTRAIL kinematic features (jerk, turn angle, bearing rate, straightness).
    Ptrail(PtrailArgs),

    /// Remove sequential GPS speed-teleport outliers exceeding --max-speed-mps.
    Clean(CleanArgs),

    /// Smooth trajectories via constant-velocity Kalman Filter + Rauch-Tung-Striebel backward pass.
    Smooth(SmoothArgs),

    /// Simplify trajectories using Douglas-Peucker (dp) or Top-Down Time-Ratio (tdtr).
    Simplify(SimplifyArgs),

    /// Detect sliding-window stay-points with optional DBSCAN locations and activity-delimited trips.
    Staypoints(StaypointsArgs),

    /// Run an end-to-end VRAM-chained GPU (or Rayon CPU) trajectory transformation and analytics pipeline.
    Pipeline(PipelineArgs),

    /// Compute spatial interaction OD flows (radiation, singly-constrained gravity, or Sinkhorn doubly-constrained gravity).
    Flows(FlowsArgs),

    /// Synthesize individual trajectories via Philox-4x32-10 Density-EPR simulation.
    Epr(EprArgs),
}

#[derive(Debug, Args)]
struct InfoArgs {
    /// Path to input trajectory Parquet file.
    input: PathBuf,
}

#[derive(Debug, Args)]
struct KinematicsArgs {
    /// Path to input trajectory Parquet file.
    input: PathBuf,

    /// Output Parquet path for per-point kinematics table.
    #[arg(long)]
    points_out: PathBuf,

    /// Optional output Parquet path for per-trajectory kinematics summary table.
    #[arg(long)]
    summary_out: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct PtrailArgs {
    /// Path to input trajectory Parquet file.
    input: PathBuf,

    /// Output Parquet path for per-point PTRAIL features table.
    #[arg(long)]
    points_out: PathBuf,

    /// Optional output Parquet path for per-trajectory PTRAIL straightness summary table.
    #[arg(long)]
    summary_out: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct CleanArgs {
    /// Path to input trajectory Parquet file.
    input: PathBuf,

    /// Maximum allowed point-to-point speed in metres per second.
    #[arg(long)]
    max_speed_mps: f64,

    /// Output Parquet path for cleaned trajectories.
    #[arg(short = 'o', long = "out")]
    out: PathBuf,
}

#[derive(Debug, Args)]
struct SmoothArgs {
    /// Path to input trajectory Parquet file.
    input: PathBuf,

    /// GPS measurement noise standard deviation in metres.
    #[arg(long, default_value_t = 5.0)]
    measurement_sigma_m: f64,

    /// Process acceleration noise standard deviation in m/s^2.
    #[arg(long, default_value_t = 1.0)]
    process_accel_sigma_mps2: f64,

    /// Output Parquet path for smoothed trajectories.
    #[arg(short = 'o', long = "out")]
    out: PathBuf,
}

#[derive(Debug, Args)]
struct SimplifyArgs {
    /// Path to input trajectory Parquet file.
    input: PathBuf,

    /// Simplification distance tolerance in metres (>= 0).
    #[arg(long)]
    tolerance_m: f64,

    /// Simplification algorithm: Douglas-Peucker (dp) or Top-Down Time-Ratio (tdtr).
    #[arg(long, value_enum, default_value_t = CliSimplifyMethod::Dp)]
    method: CliSimplifyMethod,

    /// Output Parquet path for simplified trajectories.
    #[arg(short = 'o', long = "out")]
    out: PathBuf,
}

#[derive(Debug, Args)]
struct StaypointsArgs {
    /// Path to input trajectory Parquet file.
    input: PathBuf,

    /// Spatial stay-point radius threshold in metres.
    #[arg(long)]
    dist_m: f64,

    /// Minimum stay-point duration in seconds.
    #[arg(long)]
    min_duration_s: f64,

    /// Optional maximum consecutive observation gap in seconds before resetting the sliding window.
    #[arg(long)]
    gap_s: Option<f64>,

    /// Emit trailing stay-points that remain open at the end of a trajectory.
    #[arg(long, default_value_t = false)]
    include_last: bool,

    /// Output Parquet path for detected stay-points table.
    #[arg(short = 'o', long = "out")]
    out: PathBuf,

    /// Optional output Parquet path for DBSCAN location clusters.
    #[arg(long)]
    locations_out: Option<PathBuf>,

    /// DBSCAN epsilon neighborhood radius in metres (used with --locations-out).
    #[arg(long, default_value_t = 50.0)]
    cluster_eps_m: f64,

    /// DBSCAN minimum samples per core cluster (used with --locations-out).
    #[arg(long, default_value_t = 2)]
    cluster_min_samples: usize,

    /// Optional output Parquet path for activity-delimited trips.
    #[arg(long)]
    trips_out: Option<PathBuf>,

    /// Minimum stay-point duration in seconds to count as an activity delimiter (used with --trips-out).
    #[arg(long, default_value_t = 1500.0)]
    activity_min_s: f64,

    /// Maximum gap in seconds between consecutive stay-points in a trip chain (used with --trips-out).
    #[arg(long, default_value_t = 900.0)]
    trip_max_gap_s: f64,
}

#[derive(Debug, Args)]
struct PipelineArgs {
    /// Path to input trajectory Parquet file.
    input: PathBuf,

    /// Optional speed-outlier filter threshold in m/s.
    #[arg(long)]
    max_speed_mps: Option<f64>,

    /// Enable constant-velocity Kalman-RTS smoothing stage.
    #[arg(long, default_value_t = false)]
    smooth: bool,

    /// GPS measurement noise sigma in metres (used with --smooth).
    #[arg(long, default_value_t = 5.0)]
    measurement_sigma_m: f64,

    /// Process acceleration noise sigma in m/s^2 (used with --smooth).
    #[arg(long, default_value_t = 1.0)]
    process_accel_sigma_mps2: f64,

    /// Optional trajectory simplification tolerance in metres.
    #[arg(long)]
    simplify_m: Option<f64>,

    /// Simplification algorithm used with --simplify-m (dp or tdtr).
    #[arg(long, value_enum, default_value_t = CliSimplifyMethod::Dp)]
    simplify_method: CliSimplifyMethod,

    /// Compute and write kinematics_points.parquet and kinematics_summary.parquet.
    #[arg(long, default_value_t = false)]
    kinematics: bool,

    /// Compute and write ptrail_points.parquet and ptrail_summary.parquet.
    #[arg(long, default_value_t = false)]
    ptrail: bool,

    /// Compute per-trajectory RMS radius of gyration and write gyration.parquet.
    #[arg(long, default_value_t = false)]
    gyration: bool,

    /// Optional stay-point spatial threshold in metres (requires --staypoints-min-duration-s).
    #[arg(long)]
    staypoints_dist_m: Option<f64>,

    /// Optional stay-point minimum duration in seconds (requires --staypoints-dist-m).
    #[arg(long)]
    staypoints_min_duration_s: Option<f64>,

    /// Optional stay-point maximum consecutive observation gap in seconds.
    #[arg(long)]
    staypoints_gap_s: Option<f64>,

    /// Include trailing open stay-points at trajectory ends.
    #[arg(long, default_value_t = false)]
    include_last: bool,

    /// Output directory where Parquet tables are written.
    #[arg(long)]
    out_dir: PathBuf,
}

#[derive(Debug, Args)]
struct FlowsArgs {
    /// Path to input spatial tessellation tiles Parquet file.
    tiles: PathBuf,

    /// Spatial interaction flow model: radiation, gravity, or sinkhorn.
    #[arg(long, value_enum)]
    model: CliFlowModel,

    /// Distance deterrence exponent/rate beta (gravity and sinkhorn models).
    #[arg(long, default_value_t = 1.0)]
    beta: f64,

    /// Destination relevance exponent (singly-constrained gravity model).
    #[arg(long, default_value_t = 1.0)]
    dest_exp: f64,

    /// Use exponential deterrence exp(-beta * d_km) instead of power-law d_km^(-beta).
    #[arg(long, default_value_t = false)]
    exponential: bool,

    /// Maximum Sinkhorn-Knopp iterations (sinkhorn model).
    #[arg(long, default_value_t = 300)]
    max_iters: usize,

    /// Sinkhorn-Knopp marginal convergence tolerance (sinkhorn model).
    #[arg(long, default_value_t = 1e-9)]
    tol: f64,

    /// Minimum emitted OD flow threshold.
    #[arg(long, default_value_t = 1e-9)]
    min_flow: f64,

    /// Output Parquet path for OD flows table.
    #[arg(short = 'o', long = "out")]
    out: PathBuf,
}

#[derive(Debug, Args)]
struct EprArgs {
    /// Path to input spatial tessellation tiles Parquet file.
    tiles: PathBuf,

    /// Number of synthetic agents/trajectories to generate.
    #[arg(long)]
    agents: usize,

    /// Simulation start timestamp in epoch nanoseconds.
    #[arg(long, default_value_t = 0_i64, allow_hyphen_values = true)]
    t_start_ns: i64,

    /// Simulation end timestamp in epoch nanoseconds.
    #[arg(long, default_value_t = 86_400_000_000_000_i64, allow_hyphen_values = true)]
    t_end_ns: i64,

    /// Exploration propensity rho in (0, 1].
    #[arg(long, default_value_t = 0.6)]
    rho: f64,

    /// Exploration decay exponent gamma (> 0).
    #[arg(long, default_value_t = 0.21)]
    gamma: f64,

    /// Truncated Pareto waiting-time tail exponent beta (> 0).
    #[arg(long, default_value_t = 0.8)]
    beta: f64,

    /// Minimum dwell time tau_min in seconds (> 0).
    #[arg(long, default_value_t = 3600.0)]
    tau_min_s: f64,

    /// Maximum dwell time truncation in seconds (>= tau_min_s).
    #[arg(long, default_value_t = 604_800.0)]
    max_wait_s: f64,

    /// Spatial exploration distance-decay exponent (>= 0).
    #[arg(long, default_value_t = 2.0)]
    spatial_exp: f64,

    /// Deterministic 64-bit Philox-4x32-10 RNG seed.
    #[arg(long, default_value_t = 42_u64)]
    seed: u64,

    /// Output Parquet path for synthesized trajectories.
    #[arg(short = 'o', long = "out")]
    out: PathBuf,
}

fn device_to_i32(device: usize) -> Result<i32> {
    i32::try_from(device).map_err(|_| {
        MobilityError::new(
            ErrorCode::InvalidParameter,
            format!("CUDA device ordinal {device} exceeds i32::MAX"),
        )
    })
}

fn resolve_cuda_context(force_cpu: bool, device: usize) -> Result<Option<CudaMobilityContext>> {
    if force_cpu {
        return Ok(None);
    }
    let ordinal = device_to_i32(device)?;
    match CudaMobilityContext::open(ordinal) {
        Ok(ctx) => Ok(Some(ctx)),
        Err(err) if err.refusal_class == RefusalClass::MissingCapability => Ok(None),
        Err(err) => Err(err),
    }
}

fn backend_for_ctx(ctx: Option<&CudaMobilityContext>) -> PipelineBackend {
    if ctx.is_some() {
        PipelineBackend::CudaVram
    } else {
        PipelineBackend::CpuRayon
    }
}

fn seconds_to_ns(seconds: f64, flag_name: &str) -> Result<i64> {
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(MobilityError::new(
            ErrorCode::NonPositiveThreshold,
            format!("{flag_name} must be finite and strictly positive"),
        ));
    }
    let ns_f64 = (seconds * 1_000_000_000.0).round();
    if !ns_f64.is_finite() || ns_f64 < 1.0 || ns_f64 >= (i64::MAX as f64) {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            format!("{flag_name} ({seconds} s) out of valid positive i64 nanosecond range"),
        ));
    }
    Ok(ns_f64 as i64)
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                MobilityError::new(
                    ErrorCode::InvalidParameter,
                    format!(
                        "failed to create output directory '{}': {e}",
                        parent.display()
                    ),
                )
            })?;
        }
    }
    Ok(())
}

fn write_trajectories_checked(buf: &TrajectoryBuffer, path: &Path) -> Result<()> {
    ensure_parent_dir(path)?;
    write_trajectories_parquet(buf, path)
}

fn write_batch_checked(batch: &RecordBatch, path: &Path) -> Result<()> {
    ensure_parent_dir(path)?;
    write_record_batch_parquet(batch, path)
}

fn gyration_to_record_batch(buf: &TrajectoryBuffer, gyration_m: &[f64]) -> Result<RecordBatch> {
    let m = buf.num_trajectories();
    if gyration_m.len() != m {
        return Err(MobilityError::new(
            ErrorCode::LengthMismatch,
            format!(
                "radius_of_gyration_m length {} does not match trajectory count {m}",
                gyration_m.len()
            ),
        ));
    }
    let schema = Arc::new(Schema::new(vec![
        Field::new("traj_id", DataType::Int64, false),
        Field::new("radius_of_gyration_m", DataType::Float64, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(buf.traj_ids().to_vec())) as ArrayRef,
            Arc::new(Float64Array::from(gyration_m.to_vec())) as ArrayRef,
        ],
    )
    .map_err(|e| MobilityError::new(ErrorCode::InvalidParameter, format!("Arrow error: {e}")))
}

fn finite_sum(values: &[f64]) -> f64 {
    values.iter().copied().filter(|v| v.is_finite()).sum()
}

fn finite_max(values: &[f64]) -> f64 {
    values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max)
}

fn finite_max_abs(values: &[f64]) -> f64 {
    values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(f64::abs)
        .fold(0.0_f64, f64::max)
}

fn finite_mean(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut count = 0_usize;
    for &v in values {
        if v.is_finite() {
            sum += v;
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        sum / (count as f64)
    }
}

fn run_gpu_info(device: usize) -> Value {
    let probe = device_to_i32(device).and_then(CudaMobilityContext::open);
    match probe {
        Ok(ctx) => json!({
            "available": true,
            "device_ordinal": ctx.props.device_ordinal,
            "compute_capability": format!("{}.{}", ctx.props.compute_major, ctx.props.compute_minor),
            "multiprocessor_count": ctx.props.multiprocessor_count,
            "max_shared_mem_per_block": ctx.props.max_shared_mem_per_block,
            "fallback": "cpu_rayon",
        }),
        Err(err) => json!({
            "available": false,
            "device_ordinal": device,
            "compute_capability": Value::Null,
            "multiprocessor_count": Value::Null,
            "max_shared_mem_per_block": Value::Null,
            "fallback": "cpu_rayon",
            "reason": err.detail,
        }),
    }
}

fn run_info(args: &InfoArgs, col_spec: &ParquetColumnSpec, mode: CoordMode) -> Result<Value> {
    let buf = read_trajectories_parquet(&args.input, col_spec, mode)?;
    let min_t_ns = buf.t_ns().iter().copied().min();
    let max_t_ns = buf.t_ns().iter().copied().max();
    Ok(json!({
        "input": args.input.display().to_string(),
        "num_trajectories": buf.num_trajectories(),
        "num_points": buf.num_points(),
        "coord_mode": coord_mode_to_str(buf.coord_mode()),
        "min_t_ns": min_t_ns,
        "max_t_ns": max_t_ns,
    }))
}

fn run_kinematics(
    args: &KinematicsArgs,
    col_spec: &ParquetColumnSpec,
    mode: CoordMode,
    force_cpu: bool,
    device: usize,
) -> Result<Value> {
    let buf = read_trajectories_parquet(&args.input, col_spec, mode)?;
    let ctx = resolve_cuda_context(force_cpu, device)?;
    let backend = backend_for_ctx(ctx.as_ref());

    let kin = match ctx.as_ref() {
        Some(cuda_ctx) => cuda_ctx.compute_kinematics(&buf)?,
        None => compute_kinematics(&buf),
    };

    let points_batch = kinematics_points_to_record_batch(&buf, &kin)?;
    write_batch_checked(&points_batch, &args.points_out)?;

    if let Some(summary_path) = &args.summary_out {
        let summary_batch = kinematics_summary_to_record_batch(&buf, &kin)?;
        write_batch_checked(&summary_batch, summary_path)?;
    }

    Ok(json!({
        "backend": backend,
        "coord_mode": coord_mode_to_str(buf.coord_mode()),
        "num_trajectories": buf.num_trajectories(),
        "num_points": buf.num_points(),
        "total_length_m": finite_sum(&kin.total_length_m),
        "total_duration_s": finite_sum(&kin.duration_s),
        "max_speed_mps": finite_max(&kin.speed_mps),
        "points_out": args.points_out.display().to_string(),
        "summary_out": args.summary_out.as_ref().map(|p| p.display().to_string()),
    }))
}

fn run_ptrail(
    args: &PtrailArgs,
    col_spec: &ParquetColumnSpec,
    mode: CoordMode,
    force_cpu: bool,
    device: usize,
) -> Result<Value> {
    let buf = read_trajectories_parquet(&args.input, col_spec, mode)?;
    let ctx = resolve_cuda_context(force_cpu, device)?;
    let backend = backend_for_ctx(ctx.as_ref());

    let feat = match ctx.as_ref() {
        Some(cuda_ctx) => cuda_ctx.compute_ptrail_features(&buf)?,
        None => compute_ptrail_features(&buf),
    };

    let points_batch = ptrail_points_to_record_batch(&buf, &feat)?;
    write_batch_checked(&points_batch, &args.points_out)?;

    if let Some(summary_path) = &args.summary_out {
        let summary_batch = ptrail_summary_to_record_batch(&buf, &feat)?;
        write_batch_checked(&summary_batch, summary_path)?;
    }

    Ok(json!({
        "backend": backend,
        "coord_mode": coord_mode_to_str(buf.coord_mode()),
        "num_trajectories": buf.num_trajectories(),
        "num_points": buf.num_points(),
        "mean_straightness_index": finite_mean(&feat.straightness_index),
        "max_abs_jerk_mps3": finite_max_abs(&feat.jerk_mps3),
        "points_out": args.points_out.display().to_string(),
        "summary_out": args.summary_out.as_ref().map(|p| p.display().to_string()),
    }))
}

fn run_clean(
    args: &CleanArgs,
    col_spec: &ParquetColumnSpec,
    mode: CoordMode,
    force_cpu: bool,
    device: usize,
) -> Result<Value> {
    let buf = read_trajectories_parquet(&args.input, col_spec, mode)?;
    let ctx = resolve_cuda_context(force_cpu, device)?;
    let backend = backend_for_ctx(ctx.as_ref());

    let (cleaned, _keep_mask) = match ctx.as_ref() {
        Some(cuda_ctx) => cuda_ctx.clean_speed_outliers(&buf, args.max_speed_mps)?,
        None => clean_speed_outliers(&buf, args.max_speed_mps)?,
    };

    write_trajectories_checked(&cleaned, &args.out)?;

    Ok(json!({
        "backend": backend,
        "coord_mode": coord_mode_to_str(cleaned.coord_mode()),
        "max_speed_mps": args.max_speed_mps,
        "num_trajectories": cleaned.num_trajectories(),
        "input_points": buf.num_points(),
        "output_points": cleaned.num_points(),
        "dropped_points": buf.num_points().saturating_sub(cleaned.num_points()),
        "out": args.out.display().to_string(),
    }))
}

fn run_smooth(
    args: &SmoothArgs,
    col_spec: &ParquetColumnSpec,
    mode: CoordMode,
    force_cpu: bool,
    device: usize,
) -> Result<Value> {
    let buf = read_trajectories_parquet(&args.input, col_spec, mode)?;
    let ctx = resolve_cuda_context(force_cpu, device)?;
    let backend = backend_for_ctx(ctx.as_ref());

    let smoothed = match ctx.as_ref() {
        Some(cuda_ctx) => cuda_ctx.smooth_kalman_rts(
            &buf,
            args.measurement_sigma_m,
            args.process_accel_sigma_mps2,
        )?,
        None => smooth_kalman_rts(&buf, args.measurement_sigma_m, args.process_accel_sigma_mps2)?,
    };

    write_trajectories_checked(&smoothed, &args.out)?;

    Ok(json!({
        "backend": backend,
        "coord_mode": coord_mode_to_str(smoothed.coord_mode()),
        "measurement_sigma_m": args.measurement_sigma_m,
        "process_accel_sigma_mps2": args.process_accel_sigma_mps2,
        "num_trajectories": smoothed.num_trajectories(),
        "num_points": smoothed.num_points(),
        "out": args.out.display().to_string(),
    }))
}

fn run_simplify(
    args: &SimplifyArgs,
    col_spec: &ParquetColumnSpec,
    mode: CoordMode,
    force_cpu: bool,
    device: usize,
) -> Result<Value> {
    let buf = read_trajectories_parquet(&args.input, col_spec, mode)?;
    let ctx = resolve_cuda_context(force_cpu, device)?;
    let method: SimplifyMethod = args.method.into();

    let out = TrajectoryPipeline::new()
        .simplify(args.tolerance_m, method)
        .run(&buf, ctx.as_ref())?;

    write_trajectories_checked(&out.trajectories, &args.out)?;

    let input_points = buf.num_points();
    let output_points = out.trajectories.num_points();
    let retained_ratio = if input_points > 0 {
        (output_points as f64) / (input_points as f64)
    } else {
        1.0
    };

    Ok(json!({
        "backend": out.backend,
        "coord_mode": coord_mode_to_str(out.trajectories.coord_mode()),
        "method": args.method.as_str(),
        "tolerance_m": args.tolerance_m,
        "num_trajectories": out.trajectories.num_trajectories(),
        "input_points": input_points,
        "output_points": output_points,
        "retained_ratio": retained_ratio,
        "out": args.out.display().to_string(),
    }))
}

fn run_staypoints(
    args: &StaypointsArgs,
    col_spec: &ParquetColumnSpec,
    mode: CoordMode,
    force_cpu: bool,
    device: usize,
) -> Result<Value> {
    let min_duration_ns = seconds_to_ns(args.min_duration_s, "--min-duration-s")?;
    let max_gap_ns = match args.gap_s {
        Some(gap_s) => Some(seconds_to_ns(gap_s, "--gap-s")?),
        None => None,
    };

    let buf = read_trajectories_parquet(&args.input, col_spec, mode)?;
    let ctx = resolve_cuda_context(force_cpu, device)?;
    let backend = backend_for_ctx(ctx.as_ref());

    let staypoints = match ctx.as_ref() {
        Some(cuda_ctx) => cuda_ctx.detect_staypoints_with_gap(
            &buf,
            args.dist_m,
            min_duration_ns,
            max_gap_ns,
            args.include_last,
        )?,
        None => detect_staypoints_with_gap(
            &buf,
            args.dist_m,
            min_duration_ns,
            max_gap_ns,
            args.include_last,
        )?,
    };

    let sp_batch = staypoints_to_record_batch(&staypoints)?;
    write_batch_checked(&sp_batch, &args.out)?;

    let mut num_locations = None;
    let mut noise_staypoints = None;
    if let Some(loc_path) = &args.locations_out {
        let (labels, clusters) = match ctx.as_ref() {
            Some(cuda_ctx) => cuda_ctx.cluster_staypoints_dbscan(
                buf.coord_mode(),
                &staypoints,
                args.cluster_eps_m,
                args.cluster_min_samples,
            )?,
            None => cluster_staypoints_dbscan(
                buf.coord_mode(),
                &staypoints,
                args.cluster_eps_m,
                args.cluster_min_samples,
            )?,
        };
        let loc_batch = locations_to_record_batch(&clusters)?;
        write_batch_checked(&loc_batch, loc_path)?;
        num_locations = Some(clusters.len());
        noise_staypoints = Some(labels.iter().filter(|&&label| label < 0).count());
    }

    let mut num_trips = None;
    if let Some(trips_path) = &args.trips_out {
        let activity_min_ns = seconds_to_ns(args.activity_min_s, "--activity-min-s")?;
        let trip_max_gap_ns = seconds_to_ns(args.trip_max_gap_s, "--trip-max-gap-s")?;
        let trips = generate_trips(&staypoints, activity_min_ns, trip_max_gap_ns)?;
        let trips_batch = trips_to_record_batch(&trips)?;
        write_batch_checked(&trips_batch, trips_path)?;
        num_trips = Some(trips.len());
    }

    Ok(json!({
        "backend": backend,
        "coord_mode": coord_mode_to_str(buf.coord_mode()),
        "num_trajectories": buf.num_trajectories(),
        "num_points": buf.num_points(),
        "num_staypoints": staypoints.len(),
        "out": args.out.display().to_string(),
        "locations_out": args.locations_out.as_ref().map(|p| p.display().to_string()),
        "num_locations": num_locations,
        "noise_staypoints": noise_staypoints,
        "trips_out": args.trips_out.as_ref().map(|p| p.display().to_string()),
        "num_trips": num_trips,
    }))
}

fn run_pipeline(
    args: &PipelineArgs,
    col_spec: &ParquetColumnSpec,
    mode: CoordMode,
    force_cpu: bool,
    device: usize,
) -> Result<Value> {
    let mut pipeline = TrajectoryPipeline::new();
    if let Some(max_speed_mps) = args.max_speed_mps {
        pipeline = pipeline.clean_speed_outliers(max_speed_mps);
    }
    if args.smooth {
        pipeline =
            pipeline.smooth_kalman_rts(args.measurement_sigma_m, args.process_accel_sigma_mps2);
    }
    if let Some(tolerance_m) = args.simplify_m {
        pipeline = pipeline.simplify(tolerance_m, args.simplify_method.into());
    }
    if args.kinematics {
        pipeline = pipeline.with_kinematics();
    }
    if args.ptrail {
        pipeline = pipeline.with_ptrail();
    }
    if args.gyration {
        pipeline = pipeline.with_gyration();
    }
    match (args.staypoints_dist_m, args.staypoints_min_duration_s) {
        (Some(dist_m), Some(min_dur_s)) => {
            let min_dur_ns = seconds_to_ns(min_dur_s, "--staypoints-min-duration-s")?;
            let gap_ns = match args.staypoints_gap_s {
                Some(gap_s) => Some(seconds_to_ns(gap_s, "--staypoints-gap-s")?),
                None => None,
            };
            pipeline = pipeline.with_staypoints(dist_m, min_dur_ns, gap_ns, args.include_last);
        }
        (None, None) => {
            if args.staypoints_gap_s.is_some() {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    "--staypoints-gap-s requires both --staypoints-dist-m and --staypoints-min-duration-s",
                ));
            }
        }
        _ => {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "--staypoints-dist-m and --staypoints-min-duration-s must be specified together",
            ));
        }
    }

    pipeline.validate()?;

    let buf = read_trajectories_parquet(&args.input, col_spec, mode)?;
    let ctx = resolve_cuda_context(force_cpu, device)?;
    let out = pipeline.run(&buf, ctx.as_ref())?;

    std::fs::create_dir_all(&args.out_dir).map_err(|e| {
        MobilityError::new(
            ErrorCode::InvalidParameter,
            format!(
                "failed to create output directory '{}': {e}",
                args.out_dir.display()
            ),
        )
    })?;

    let traj_path = args.out_dir.join("trajectories.parquet");
    write_trajectories_parquet(&out.trajectories, &traj_path)?;

    let mut kinematics_points_out = None;
    let mut kinematics_summary_out = None;
    let mut total_length_m = None;
    if let Some(ref kin) = out.kinematics {
        let pts_path = args.out_dir.join("kinematics_points.parquet");
        let sum_path = args.out_dir.join("kinematics_summary.parquet");
        write_record_batch_parquet(
            &kinematics_points_to_record_batch(&out.trajectories, kin)?,
            &pts_path,
        )?;
        write_record_batch_parquet(
            &kinematics_summary_to_record_batch(&out.trajectories, kin)?,
            &sum_path,
        )?;
        kinematics_points_out = Some(pts_path.display().to_string());
        kinematics_summary_out = Some(sum_path.display().to_string());
        total_length_m = Some(finite_sum(&kin.total_length_m));
    }

    let mut ptrail_points_out = None;
    let mut ptrail_summary_out = None;
    let mut mean_straightness_index = None;
    if let Some(ref feat) = out.ptrail {
        let pts_path = args.out_dir.join("ptrail_points.parquet");
        let sum_path = args.out_dir.join("ptrail_summary.parquet");
        write_record_batch_parquet(
            &ptrail_points_to_record_batch(&out.trajectories, feat)?,
            &pts_path,
        )?;
        write_record_batch_parquet(
            &ptrail_summary_to_record_batch(&out.trajectories, feat)?,
            &sum_path,
        )?;
        ptrail_points_out = Some(pts_path.display().to_string());
        ptrail_summary_out = Some(sum_path.display().to_string());
        mean_straightness_index = Some(finite_mean(&feat.straightness_index));
    }

    let mut gyration_out = None;
    let mut mean_gyration_m = None;
    let mut max_gyration_m = None;
    if let Some(ref rg) = out.radius_of_gyration_m {
        let rg_path = args.out_dir.join("gyration.parquet");
        write_record_batch_parquet(&gyration_to_record_batch(&out.trajectories, rg)?, &rg_path)?;
        gyration_out = Some(rg_path.display().to_string());
        mean_gyration_m = Some(finite_mean(rg));
        max_gyration_m = Some(finite_max(rg));
    }

    let mut staypoints_out = None;
    let mut num_staypoints = None;
    if let Some(ref sps) = out.staypoints {
        let sp_path = args.out_dir.join("staypoints.parquet");
        write_record_batch_parquet(&staypoints_to_record_batch(sps)?, &sp_path)?;
        staypoints_out = Some(sp_path.display().to_string());
        num_staypoints = Some(sps.len());
    }

    Ok(json!({
        "backend": out.backend,
        "intermediate_dtoh_count": out.intermediate_dtoh_count,
        "coord_mode": coord_mode_to_str(out.trajectories.coord_mode()),
        "input_trajectories": buf.num_trajectories(),
        "input_points": buf.num_points(),
        "output_trajectories": out.trajectories.num_trajectories(),
        "output_points": out.trajectories.num_points(),
        "out_dir": args.out_dir.display().to_string(),
        "outputs": {
            "trajectories": traj_path.display().to_string(),
            "kinematics_points": kinematics_points_out,
            "kinematics_summary": kinematics_summary_out,
            "ptrail_points": ptrail_points_out,
            "ptrail_summary": ptrail_summary_out,
            "gyration": gyration_out,
            "staypoints": staypoints_out,
        },
        "total_length_m": total_length_m,
        "mean_straightness_index": mean_straightness_index,
        "mean_gyration_m": mean_gyration_m,
        "max_gyration_m": max_gyration_m,
        "num_staypoints": num_staypoints,
    }))
}

fn run_flows(args: &FlowsArgs, mode: CoordMode, force_cpu: bool, device: usize) -> Result<Value> {
    let tiles = read_tiles_parquet(&args.tiles)?;
    let ctx = resolve_cuda_context(force_cpu, device)?;
    let backend = backend_for_ctx(ctx.as_ref());
    let power_law = !args.exponential;

    let flows = match args.model {
        CliFlowModel::Radiation => match ctx.as_ref() {
            Some(cuda_ctx) => cuda_ctx.radiation_flows(
                mode,
                &tiles.x,
                &tiles.y,
                &tiles.relevance,
                &tiles.outflows,
                args.min_flow,
            )?,
            None => radiation_flows(
                mode,
                &tiles.x,
                &tiles.y,
                &tiles.relevance,
                &tiles.outflows,
                args.min_flow,
            )?,
        },
        CliFlowModel::Gravity => match ctx.as_ref() {
            Some(cuda_ctx) => cuda_ctx.gravity_flows_singly_constrained(
                mode,
                &tiles.x,
                &tiles.y,
                &tiles.relevance,
                &tiles.outflows,
                args.dest_exp,
                args.beta,
                power_law,
                args.min_flow,
            )?,
            None => gravity_flows_singly_constrained(
                mode,
                &tiles.x,
                &tiles.y,
                &tiles.relevance,
                &tiles.outflows,
                args.dest_exp,
                args.beta,
                power_law,
                args.min_flow,
            )?,
        },
        CliFlowModel::Sinkhorn => {
            let inflows = tiles.inflows.as_deref().ok_or_else(|| {
                MobilityError::new(
                    ErrorCode::InvalidParameter,
                    "sinkhorn flow model requires an 'inflow'/'tot_inflow'/'inflows' column in the tiles Parquet file",
                )
            })?;
            match ctx.as_ref() {
                Some(cuda_ctx) => cuda_ctx.gravity_flows_doubly_constrained(
                    mode,
                    &tiles.x,
                    &tiles.y,
                    &tiles.outflows,
                    inflows,
                    args.beta,
                    power_law,
                    args.max_iters,
                    args.tol,
                    args.min_flow,
                )?,
                None => gravity_flows_doubly_constrained(
                    mode,
                    &tiles.x,
                    &tiles.y,
                    &tiles.outflows,
                    inflows,
                    args.beta,
                    power_law,
                    args.max_iters,
                    args.tol,
                    args.min_flow,
                )?,
            }
        }
    };

    let batch = flows_to_record_batch(&flows)?;
    write_batch_checked(&batch, &args.out)?;

    let total_flow: f64 = flows
        .iter()
        .map(|&(_, _, f)| f)
        .filter(|v| v.is_finite())
        .sum();

    Ok(json!({
        "backend": backend,
        "coord_mode": coord_mode_to_str(mode),
        "model": args.model.as_str(),
        "num_tiles": tiles.x.len(),
        "num_flows": flows.len(),
        "total_flow": total_flow,
        "out": args.out.display().to_string(),
    }))
}

fn run_epr(args: &EprArgs, mode: CoordMode, force_cpu: bool, device: usize) -> Result<Value> {
    let tiles = read_tiles_parquet(&args.tiles)?;
    let params = EprParams {
        rho: args.rho,
        gamma: args.gamma,
        beta: args.beta,
        tau_min_s: args.tau_min_s,
        max_wait_s: args.max_wait_s,
        spatial_exp: args.spatial_exp,
    };
    let ctx = resolve_cuda_context(force_cpu, device)?;
    let backend = backend_for_ctx(ctx.as_ref());

    let traj = match ctx.as_ref() {
        Some(cuda_ctx) => cuda_ctx.generate_epr_trajectories(
            mode,
            &tiles.x,
            &tiles.y,
            &tiles.relevance,
            args.agents,
            args.t_start_ns,
            args.t_end_ns,
            &params,
            args.seed,
        )?,
        None => generate_epr_trajectories(
            mode,
            &tiles.x,
            &tiles.y,
            &tiles.relevance,
            args.agents,
            args.t_start_ns,
            args.t_end_ns,
            &params,
            args.seed,
        )?,
    };

    write_trajectories_checked(&traj, &args.out)?;

    Ok(json!({
        "backend": backend,
        "coord_mode": coord_mode_to_str(traj.coord_mode()),
        "num_tiles": tiles.x.len(),
        "num_agents": args.agents,
        "num_trajectories": traj.num_trajectories(),
        "num_points": traj.num_points(),
        "seed": args.seed,
        "out": args.out.display().to_string(),
    }))
}

fn execute_cli(cli: Cli) -> Result<Value> {
    let mode: CoordMode = cli.coord_mode.into();
    let col_spec = cli.cols.to_spec();
    match cli.command {
        Commands::GpuInfo => Ok(run_gpu_info(cli.device)),
        Commands::Info(args) => run_info(&args, &col_spec, mode),
        Commands::Kinematics(args) => run_kinematics(&args, &col_spec, mode, cli.cpu, cli.device),
        Commands::Ptrail(args) => run_ptrail(&args, &col_spec, mode, cli.cpu, cli.device),
        Commands::Clean(args) => run_clean(&args, &col_spec, mode, cli.cpu, cli.device),
        Commands::Smooth(args) => run_smooth(&args, &col_spec, mode, cli.cpu, cli.device),
        Commands::Simplify(args) => run_simplify(&args, &col_spec, mode, cli.cpu, cli.device),
        Commands::Staypoints(args) => run_staypoints(&args, &col_spec, mode, cli.cpu, cli.device),
        Commands::Pipeline(args) => run_pipeline(&args, &col_spec, mode, cli.cpu, cli.device),
        Commands::Flows(args) => run_flows(&args, mode, cli.cpu, cli.device),
        Commands::Epr(args) => run_epr(&args, mode, cli.cpu, cli.device),
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match execute_cli(cli) {
        Ok(summary) => {
            match serde_json::to_string_pretty(&summary) {
                Ok(text) => println!("{text}"),
                Err(err) => {
                    eprintln!("error: failed to serialize JSON output: {err}");
                    return ExitCode::FAILURE;
                }
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            let payload = json!({
                "error": true,
                "code": format!("{:?}", err.code),
                "refusal_class": format!("{:?}", err.refusal_class),
                "detail": err.detail,
            });
            if let Ok(text) = serde_json::to_string_pretty(&payload) {
                eprintln!("{text}");
            } else {
                eprintln!("error: {err}");
            }
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::cast::AsArray;
    use arrow_array::types::Float64Type;
    use cugeo_mobility_core::read_record_batches_parquet;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "cugeo_mobility_cli_test_{}_{}_{}",
                std::process::id(),
                tag,
                seq
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn write_sample_trajectories(path: &Path) -> TrajectoryBuffer {
        let sec = 1_000_000_000_i64;
        // Two planar trajectories:
        // - traj 101: stationary cluster at (0, 0) for 600s, teleport spike at idx 4, then moves to (500, 0)
        //   and stays at (500, 0) for 600s.
        // - traj 202: straight east segment with a small kink.
        let buf = TrajectoryBuffer::new(
            vec![0, 10, 14],
            vec![
                0.0, 1.0, -1.0, 0.5, 50_000.0, 250.0, 500.0, 501.0, 499.0, 500.0,
                0.0, 50.0, 100.0, 150.0,
            ],
            vec![
                0.0, 0.5, -0.5, 0.0, 50_000.0, 2.0, 0.0, 0.5, -0.5, 0.0,
                0.0, 0.5, 0.0, 0.0,
            ],
            vec![
                0,
                200 * sec,
                400 * sec,
                600 * sec,
                605 * sec,
                660 * sec,
                720 * sec,
                920 * sec,
                1120 * sec,
                1320 * sec,
                10 * sec,
                20 * sec,
                30 * sec,
                40 * sec,
            ],
            Some(vec![101, 202]),
            CoordMode::PlanarMetres,
        )
        .unwrap();
        write_trajectories_parquet(&buf, path).unwrap();
        buf
    }

    fn write_sample_tiles(path: &Path, include_inflows: bool) {
        let mut fields = vec![
            Field::new("x", DataType::Float64, false),
            Field::new("y", DataType::Float64, false),
            Field::new("relevance", DataType::Float64, false),
            Field::new("outflow", DataType::Float64, false),
        ];
        let mut cols: Vec<ArrayRef> = vec![
            Arc::new(Float64Array::from(vec![0.0, 1000.0, 0.0, 1000.0])),
            Arc::new(Float64Array::from(vec![0.0, 0.0, 1000.0, 1000.0])),
            Arc::new(Float64Array::from(vec![100.0, 200.0, 150.0, 250.0])),
            Arc::new(Float64Array::from(vec![400.0, 300.0, 200.0, 100.0])),
        ];
        if include_inflows {
            fields.push(Field::new("inflow", DataType::Float64, false));
            cols.push(Arc::new(Float64Array::from(vec![
                250.0, 250.0, 250.0, 250.0,
            ])));
        }
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), cols).unwrap();
        write_record_batch_parquet(&batch, path).unwrap();
    }

    fn run_args(args: &[&str]) -> Result<Value> {
        let cli = Cli::try_parse_from(args).expect("CLI args must parse");
        execute_cli(cli)
    }

    #[test]
    fn cli_parses_global_flags_column_overrides_and_all_subcommands() {
        let cli = Cli::try_parse_from([
            "cugeo-mobility",
            "--cpu",
            "--device",
            "2",
            "--coord-mode",
            "wgs84-ellipsoid",
            "--traj-id-col",
            "uid",
            "--x-col",
            "lon",
            "--y-col",
            "lat",
            "--t-col",
            "ts",
            "pipeline",
            "in.parquet",
            "--max-speed-mps",
            "45.0",
            "--smooth",
            "--measurement-sigma-m",
            "6.0",
            "--process-accel-sigma-mps2",
            "1.5",
            "--simplify-m",
            "10.0",
            "--simplify-method",
            "tdtr",
            "--kinematics",
            "--ptrail",
            "--gyration",
            "--staypoints-dist-m",
            "50.0",
            "--staypoints-min-duration-s",
            "300.0",
            "--staypoints-gap-s",
            "900.0",
            "--include-last",
            "--out-dir",
            "out_dir",
        ])
        .unwrap();
        assert!(cli.cpu);
        assert_eq!(cli.device, 2);
        assert_eq!(CoordMode::from(cli.coord_mode), CoordMode::Wgs84Ellipsoid);
        assert_eq!(
            cli.cols.to_spec(),
            ParquetColumnSpec {
                traj_id_col: Some("uid".to_string()),
                x_col: Some("lon".to_string()),
                y_col: Some("lat".to_string()),
                t_col: Some("ts".to_string()),
            }
        );
        match cli.command {
            Commands::Pipeline(p) => {
                assert_eq!(p.max_speed_mps, Some(45.0));
                assert!(p.smooth);
                assert_eq!(p.measurement_sigma_m, 6.0);
                assert_eq!(p.process_accel_sigma_mps2, 1.5);
                assert_eq!(p.simplify_m, Some(10.0));
                assert_eq!(p.simplify_method, CliSimplifyMethod::Tdtr);
                assert!(p.kinematics);
                assert!(p.ptrail);
                assert!(p.gyration);
                assert_eq!(p.staypoints_dist_m, Some(50.0));
                assert_eq!(p.staypoints_min_duration_s, Some(300.0));
                assert_eq!(p.staypoints_gap_s, Some(900.0));
                assert!(p.include_last);
            }
            other => panic!("expected Pipeline subcommand, got {other:?}"),
        }

        // Global flags placed after subcommand are also accepted.
        let after = Cli::try_parse_from([
            "cugeo-mobility",
            "flows",
            "tiles.parquet",
            "--model",
            "sinkhorn",
            "--beta",
            "1.5",
            "--exponential",
            "--max-iters",
            "200",
            "--tol",
            "1e-8",
            "--min-flow",
            "1e-6",
            "-o",
            "flows.parquet",
            "--cpu",
            "--coord-mode",
            "planar",
        ])
        .unwrap();
        assert!(after.cpu);
        assert_eq!(CoordMode::from(after.coord_mode), CoordMode::PlanarMetres);
        match after.command {
            Commands::Flows(f) => {
                assert_eq!(f.model, CliFlowModel::Sinkhorn);
                assert_eq!(f.beta, 1.5);
                assert!(f.exponential);
                assert_eq!(f.max_iters, 200);
                assert_eq!(f.tol, 1e-8);
                assert_eq!(f.min_flow, 1e-6);
            }
            other => panic!("expected Flows subcommand, got {other:?}"),
        }

        // EPR defaults match CLI specification.
        let epr = Cli::try_parse_from([
            "cugeo-mobility",
            "epr",
            "tiles.parquet",
            "--agents",
            "16",
            "-o",
            "epr.parquet",
        ])
        .unwrap();
        match epr.command {
            Commands::Epr(e) => {
                assert_eq!(e.agents, 16);
                assert_eq!(e.t_start_ns, 0);
                assert_eq!(e.t_end_ns, 86_400_000_000_000);
                assert_eq!(e.rho, 0.6);
                assert_eq!(e.gamma, 0.21);
                assert_eq!(e.beta, 0.8);
                assert_eq!(e.tau_min_s, 3600.0);
                assert_eq!(e.max_wait_s, 604_800.0);
                assert_eq!(e.spatial_exp, 2.0);
                assert_eq!(e.seed, 42);
            }
            other => panic!("expected Epr subcommand, got {other:?}"),
        }
    }

    #[test]
    fn gpu_info_always_succeeds_with_expected_schema() {
        let out = run_args(&["cugeo-mobility", "gpu-info"]).unwrap();
        assert!(out["available"].is_boolean());
        assert_eq!(out["device_ordinal"], 0);
        assert_eq!(out["fallback"], "cpu_rayon");
        assert!(out.get("compute_capability").is_some());
        assert!(out.get("multiprocessor_count").is_some());
        assert!(out.get("max_shared_mem_per_block").is_some());
    }

    #[test]
    fn info_subcommand_reports_summary_and_supports_column_overrides() {
        let dir = TempDir::new("info");
        let input = dir.join("trajs.parquet");
        let expected = write_sample_trajectories(&input);

        let out = run_args(&[
            "cugeo-mobility",
            "--coord-mode",
            "planar",
            "info",
            input.to_str().unwrap(),
        ])
        .unwrap();
        assert_eq!(out["num_trajectories"], expected.num_trajectories());
        assert_eq!(out["num_points"], expected.num_points());
        assert_eq!(out["coord_mode"], "planar");
        assert_eq!(out["min_t_ns"], 0);
        assert_eq!(out["max_t_ns"], 1_320_000_000_000_i64);

        // Custom column names via --traj-id-col/--x-col/--y-col/--t-col.
        let custom = dir.join("custom_cols.parquet");
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("agent", DataType::Int64, false),
                Field::new("east", DataType::Float64, false),
                Field::new("north", DataType::Float64, false),
                Field::new("epoch_ns", DataType::Int64, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![7, 7])) as ArrayRef,
                Arc::new(Float64Array::from(vec![1.0, 2.0])) as ArrayRef,
                Arc::new(Float64Array::from(vec![3.0, 4.0])) as ArrayRef,
                Arc::new(Int64Array::from(vec![100, 200])) as ArrayRef,
            ],
        )
        .unwrap();
        write_record_batch_parquet(&batch, &custom).unwrap();

        let custom_out = run_args(&[
            "cugeo-mobility",
            "--coord-mode",
            "planar",
            "--traj-id-col",
            "agent",
            "--x-col",
            "east",
            "--y-col",
            "north",
            "--t-col",
            "epoch_ns",
            "info",
            custom.to_str().unwrap(),
        ])
        .unwrap();
        assert_eq!(custom_out["num_trajectories"], 1);
        assert_eq!(custom_out["num_points"], 2);
        assert_eq!(custom_out["min_t_ns"], 100);
        assert_eq!(custom_out["max_t_ns"], 200);
    }

    #[test]
    fn pipeline_end_to_end_writes_all_requested_parquet_outputs() {
        let dir = TempDir::new("pipeline");
        let input = dir.join("input.parquet");
        let out_dir = dir.join("pipeline_out");
        let raw = write_sample_trajectories(&input);

        let summary = run_args(&[
            "cugeo-mobility",
            "--cpu",
            "--coord-mode",
            "planar",
            "pipeline",
            input.to_str().unwrap(),
            "--max-speed-mps",
            "50.0",
            "--smooth",
            "--measurement-sigma-m",
            "3.0",
            "--process-accel-sigma-mps2",
            "1.0",
            "--simplify-m",
            "0.2",
            "--simplify-method",
            "tdtr",
            "--kinematics",
            "--ptrail",
            "--gyration",
            "--staypoints-dist-m",
            "30.0",
            "--staypoints-min-duration-s",
            "300.0",
            "--staypoints-gap-s",
            "500.0",
            "--include-last",
            "--out-dir",
            out_dir.to_str().unwrap(),
        ])
        .unwrap();

        assert_eq!(summary["backend"], "CpuRayon");
        assert_eq!(summary["intermediate_dtoh_count"], 0);
        assert_eq!(summary["input_trajectories"], raw.num_trajectories());
        assert_eq!(summary["input_points"], raw.num_points());
        let output_points = summary["output_points"].as_u64().unwrap() as usize;
        assert!(output_points < raw.num_points(), "teleport outlier should be dropped");

        let traj_loaded = read_trajectories_parquet(
            out_dir.join("trajectories.parquet"),
            &ParquetColumnSpec::default(),
            CoordMode::PlanarMetres,
        )
        .unwrap();
        assert_eq!(traj_loaded.num_trajectories(), 2);
        assert_eq!(traj_loaded.num_points(), output_points);

        let kin_pts = read_record_batches_parquet(out_dir.join("kinematics_points.parquet")).unwrap();
        assert_eq!(kin_pts[0].num_rows(), output_points);
        let kin_sum =
            read_record_batches_parquet(out_dir.join("kinematics_summary.parquet")).unwrap();
        assert_eq!(kin_sum[0].num_rows(), 2);

        let pt_pts = read_record_batches_parquet(out_dir.join("ptrail_points.parquet")).unwrap();
        assert_eq!(pt_pts[0].num_rows(), output_points);
        let pt_sum = read_record_batches_parquet(out_dir.join("ptrail_summary.parquet")).unwrap();
        assert_eq!(pt_sum[0].num_rows(), 2);

        let rg_batches = read_record_batches_parquet(out_dir.join("gyration.parquet")).unwrap();
        assert_eq!(rg_batches[0].num_rows(), 2);

        let sp_batches = read_record_batches_parquet(out_dir.join("staypoints.parquet")).unwrap();
        let num_sp = summary["num_staypoints"].as_u64().unwrap() as usize;
        assert!(num_sp >= 2, "expected at least 2 stay-points, got {num_sp}");
        assert_eq!(sp_batches[0].num_rows(), num_sp);
    }

    #[test]
    fn standalone_trajectory_subcommands_round_trip_parquet() {
        let dir = TempDir::new("standalone");
        let input = dir.join("input.parquet");
        let raw = write_sample_trajectories(&input);

        let cleaned_path = dir.join("cleaned.parquet");
        let clean_out = run_args(&[
            "cugeo-mobility",
            "--cpu",
            "--coord-mode",
            "planar",
            "clean",
            input.to_str().unwrap(),
            "--max-speed-mps",
            "50.0",
            "-o",
            cleaned_path.to_str().unwrap(),
        ])
        .unwrap();
        assert_eq!(clean_out["dropped_points"], 1);
        assert_eq!(clean_out["output_points"], raw.num_points() - 1);

        let smoothed_path = dir.join("smoothed.parquet");
        let smooth_out = run_args(&[
            "cugeo-mobility",
            "--cpu",
            "--coord-mode",
            "planar",
            "smooth",
            cleaned_path.to_str().unwrap(),
            "--measurement-sigma-m",
            "4.0",
            "--process-accel-sigma-mps2",
            "1.0",
            "-o",
            smoothed_path.to_str().unwrap(),
        ])
        .unwrap();
        assert_eq!(smooth_out["num_points"], raw.num_points() - 1);

        let simp_path = dir.join("simplified.parquet");
        let simp_out = run_args(&[
            "cugeo-mobility",
            "--cpu",
            "--coord-mode",
            "planar",
            "simplify",
            smoothed_path.to_str().unwrap(),
            "--tolerance-m",
            "2.0",
            "--method",
            "dp",
            "-o",
            simp_path.to_str().unwrap(),
        ])
        .unwrap();
        assert!(simp_out["output_points"].as_u64().unwrap() <= (raw.num_points() - 1) as u64);

        let kin_pts = dir.join("kin_pts.parquet");
        let kin_sum = dir.join("kin_sum.parquet");
        let kin_out = run_args(&[
            "cugeo-mobility",
            "--cpu",
            "--coord-mode",
            "planar",
            "kinematics",
            cleaned_path.to_str().unwrap(),
            "--points-out",
            kin_pts.to_str().unwrap(),
            "--summary-out",
            kin_sum.to_str().unwrap(),
        ])
        .unwrap();
        assert_eq!(kin_out["num_trajectories"], 2);
        assert_eq!(
            read_record_batches_parquet(&kin_pts).unwrap()[0].num_rows(),
            raw.num_points() - 1
        );
        assert_eq!(
            read_record_batches_parquet(&kin_sum).unwrap()[0].num_rows(),
            2
        );

        let pt_pts = dir.join("pt_pts.parquet");
        let pt_sum = dir.join("pt_sum.parquet");
        let pt_out = run_args(&[
            "cugeo-mobility",
            "--cpu",
            "--coord-mode",
            "planar",
            "ptrail",
            cleaned_path.to_str().unwrap(),
            "--points-out",
            pt_pts.to_str().unwrap(),
            "--summary-out",
            pt_sum.to_str().unwrap(),
        ])
        .unwrap();
        assert_eq!(pt_out["num_trajectories"], 2);
        assert_eq!(
            read_record_batches_parquet(&pt_pts).unwrap()[0].num_rows(),
            raw.num_points() - 1
        );

        let sp_path = dir.join("sp.parquet");
        let loc_path = dir.join("locs.parquet");
        let trips_path = dir.join("trips.parquet");
        let sp_out = run_args(&[
            "cugeo-mobility",
            "--cpu",
            "--coord-mode",
            "planar",
            "staypoints",
            cleaned_path.to_str().unwrap(),
            "--dist-m",
            "25.0",
            "--min-duration-s",
            "300.0",
            "--gap-s",
            "500.0",
            "--include-last",
            "-o",
            sp_path.to_str().unwrap(),
            "--locations-out",
            loc_path.to_str().unwrap(),
            "--cluster-eps-m",
            "50.0",
            "--cluster-min-samples",
            "1",
            "--trips-out",
            trips_path.to_str().unwrap(),
            "--activity-min-s",
            "300.0",
            "--trip-max-gap-s",
            "600.0",
        ])
        .unwrap();
        assert_eq!(sp_out["num_staypoints"], 2);
        assert_eq!(sp_out["num_locations"], 2);
        assert_eq!(sp_out["num_trips"], 1);
        assert_eq!(read_record_batches_parquet(&sp_path).unwrap()[0].num_rows(), 2);
        assert_eq!(read_record_batches_parquet(&loc_path).unwrap()[0].num_rows(), 2);
        assert_eq!(read_record_batches_parquet(&trips_path).unwrap()[0].num_rows(), 1);
    }

    #[test]
    fn flows_radiation_gravity_and_sinkhorn_end_to_end() {
        let dir = TempDir::new("flows");
        let tiles_path = dir.join("tiles.parquet");
        write_sample_tiles(&tiles_path, true);

        let rad_out_path = dir.join("rad.parquet");
        let rad = run_args(&[
            "cugeo-mobility",
            "--cpu",
            "--coord-mode",
            "planar",
            "flows",
            tiles_path.to_str().unwrap(),
            "--model",
            "radiation",
            "-o",
            rad_out_path.to_str().unwrap(),
        ])
        .unwrap();
        assert_eq!(rad["model"], "radiation");
        assert_eq!(rad["num_tiles"], 4);
        assert!((rad["total_flow"].as_f64().unwrap() - 1000.0).abs() < 1e-6);
        let rad_batches = read_record_batches_parquet(&rad_out_path).unwrap();
        assert_eq!(
            rad_batches[0].num_rows(),
            rad["num_flows"].as_u64().unwrap() as usize
        );

        let grav_out_path = dir.join("grav.parquet");
        let grav = run_args(&[
            "cugeo-mobility",
            "--cpu",
            "--coord-mode",
            "planar",
            "flows",
            tiles_path.to_str().unwrap(),
            "--model",
            "gravity",
            "--beta",
            "1.2",
            "--dest-exp",
            "0.8",
            "--exponential",
            "-o",
            grav_out_path.to_str().unwrap(),
        ])
        .unwrap();
        assert_eq!(grav["model"], "gravity");
        assert!((grav["total_flow"].as_f64().unwrap() - 1000.0).abs() < 1e-6);

        let sink_out_path = dir.join("sinkhorn.parquet");
        let sink = run_args(&[
            "cugeo-mobility",
            "--cpu",
            "--coord-mode",
            "planar",
            "flows",
            tiles_path.to_str().unwrap(),
            "--model",
            "sinkhorn",
            "--beta",
            "1.0",
            "--max-iters",
            "300",
            "--tol",
            "1e-9",
            "-o",
            sink_out_path.to_str().unwrap(),
        ])
        .unwrap();
        assert_eq!(sink["model"], "sinkhorn");
        assert!((sink["total_flow"].as_f64().unwrap() - 1000.0).abs() < 1e-5);
        let sink_batches = read_record_batches_parquet(&sink_out_path).unwrap();
        let flow_sum: f64 = sink_batches[0]
            .column_by_name("flow")
            .unwrap()
            .as_primitive::<Float64Type>()
            .values()
            .iter()
            .sum();
        assert!((flow_sum - 1000.0).abs() < 1e-5);

        // Sinkhorn without an inflow column fails cleanly with InvalidParameter.
        let tiles_no_inflow = dir.join("tiles_no_inflow.parquet");
        write_sample_tiles(&tiles_no_inflow, false);
        let err = run_args(&[
            "cugeo-mobility",
            "--cpu",
            "--coord-mode",
            "planar",
            "flows",
            tiles_no_inflow.to_str().unwrap(),
            "--model",
            "sinkhorn",
            "-o",
            dir.join("bad_sinkhorn.parquet").to_str().unwrap(),
        ])
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);
    }

    #[test]
    fn epr_end_to_end_synthesizes_deterministic_trajectories() {
        let dir = TempDir::new("epr");
        let tiles_path = dir.join("tiles.parquet");
        write_sample_tiles(&tiles_path, false);

        let out_a = dir.join("epr_a.parquet");
        let out_b = dir.join("epr_b.parquet");

        let res_a = run_args(&[
            "cugeo-mobility",
            "--cpu",
            "--coord-mode",
            "planar",
            "epr",
            tiles_path.to_str().unwrap(),
            "--agents",
            "8",
            "--t-start-ns",
            "0",
            "--t-end-ns",
            "86400000000000",
            "--rho",
            "0.6",
            "--gamma",
            "0.21",
            "--beta",
            "0.8",
            "--tau-min-s",
            "3600",
            "--max-wait-s",
            "43200",
            "--spatial-exp",
            "2.0",
            "--seed",
            "1234",
            "-o",
            out_a.to_str().unwrap(),
        ])
        .unwrap();
        let res_b = run_args(&[
            "cugeo-mobility",
            "--cpu",
            "--coord-mode",
            "planar",
            "epr",
            tiles_path.to_str().unwrap(),
            "--agents",
            "8",
            "--t-start-ns",
            "0",
            "--t-end-ns",
            "86400000000000",
            "--rho",
            "0.6",
            "--gamma",
            "0.21",
            "--beta",
            "0.8",
            "--tau-min-s",
            "3600",
            "--max-wait-s",
            "43200",
            "--spatial-exp",
            "2.0",
            "--seed",
            "1234",
            "-o",
            out_b.to_str().unwrap(),
        ])
        .unwrap();

        assert_eq!(res_a["backend"], "CpuRayon");
        assert_eq!(res_a["num_agents"], 8);
        assert_eq!(res_a["num_trajectories"], 8);
        assert!(res_a["num_points"].as_u64().unwrap() >= 8);
        assert_eq!(res_a["num_points"], res_b["num_points"]);

        let loaded_a =
            read_trajectories_parquet(&out_a, &ParquetColumnSpec::default(), CoordMode::PlanarMetres)
                .unwrap();
        let loaded_b =
            read_trajectories_parquet(&out_b, &ParquetColumnSpec::default(), CoordMode::PlanarMetres)
                .unwrap();
        assert_eq!(loaded_a, loaded_b);
    }

    #[test]
    fn edge_cases_auto_fallback_empty_info_and_validation_errors() {
        let dir = TempDir::new("edge");

        // gpu-info must never error even for an overflowing device ordinal.
        let overflow_gpu = run_args(&[
            "cugeo-mobility",
            "--device",
            "999999999999",
            "gpu-info",
        ])
        .unwrap();
        assert_eq!(overflow_gpu["available"], false);
        assert_eq!(overflow_gpu["fallback"], "cpu_rayon");

        // Empty trajectory Parquet file reports null min/max timestamps cleanly.
        let empty_path = dir.join("empty.parquet");
        let empty = TrajectoryBuffer::new(
            vec![0],
            vec![],
            vec![],
            vec![],
            Some(vec![]),
            CoordMode::Wgs84Sphere,
        )
        .unwrap();
        write_trajectories_parquet(&empty, &empty_path).unwrap();
        let empty_info = run_args(&["cugeo-mobility", "info", empty_path.to_str().unwrap()]).unwrap();
        assert_eq!(empty_info["num_trajectories"], 0);
        assert_eq!(empty_info["num_points"], 0);
        assert!(empty_info["min_t_ns"].is_null());
        assert!(empty_info["max_t_ns"].is_null());

        // Without --cpu, pipeline executes on CUDA when available or falls back to CpuRayon.
        let input = dir.join("input.parquet");
        write_sample_trajectories(&input);
        let auto_dir = dir.join("auto_out");
        let auto_out = run_args(&[
            "cugeo-mobility",
            "--coord-mode",
            "planar",
            "pipeline",
            input.to_str().unwrap(),
            "--kinematics",
            "--out-dir",
            auto_dir.to_str().unwrap(),
        ])
        .unwrap();
        let backend = auto_out["backend"].as_str().unwrap();
        assert!(
            backend == "CpuRayon" || backend == "CudaVram",
            "unexpected backend: {backend}"
        );

        // Partial staypoint arguments in pipeline return InvalidParameter.
        let partial_sp = run_args(&[
            "cugeo-mobility",
            "--cpu",
            "--coord-mode",
            "planar",
            "pipeline",
            input.to_str().unwrap(),
            "--staypoints-dist-m",
            "25.0",
            "--out-dir",
            dir.join("bad_out").to_str().unwrap(),
        ])
        .unwrap_err();
        assert_eq!(partial_sp.code, ErrorCode::InvalidParameter);

        // Non-positive --min-duration-s returns NonPositiveThreshold.
        let bad_dur = run_args(&[
            "cugeo-mobility",
            "--cpu",
            "--coord-mode",
            "planar",
            "staypoints",
            input.to_str().unwrap(),
            "--dist-m",
            "25.0",
            "--min-duration-s",
            "0.0",
            "-o",
            dir.join("bad_sp.parquet").to_str().unwrap(),
        ])
        .unwrap_err();
        assert_eq!(bad_dur.code, ErrorCode::NonPositiveThreshold);
    }
}
