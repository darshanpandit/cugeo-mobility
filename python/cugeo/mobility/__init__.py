# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""`cugeo.mobility` v0.2 — Arrow / Parquet / Polars-native GPU & Rust trajectory analytics engine."""

from __future__ import annotations

import datetime as _dt
import os
from dataclasses import dataclass
from typing import Any, NamedTuple, Sequence

import numpy as np
import pyarrow as pa

from . import _rust
from ._errors import ErrorCode, MobilityError, RefusalClass, call_rust, classify_error
from ._interchange import (
    as_arrow_table,
    capsule_to_table,
    duration_to_ns,
    encode_discrete_locations,
    floats_to_f64,
    ids_to_i64,
    normalize_coord_mode,
    read_parquet_coord_mode,
    timestamp_to_ns,
    timestamps_to_ns,
)

__version__ = "0.2.0"

DurationLike = float | int | _dt.timedelta | np.timedelta64
TimestampLike = int | _dt.datetime | np.datetime64

__all__ = [
    "ErrorCode",
    "KinematicsTables",
    "LocationClusterResult",
    "MapMatchResult",
    "MobilityError",
    "Pipeline",
    "PipelineResult",
    "PtrailTables",
    "RefusalClass",
    "RoadNetwork",
    "StaypointLocationTables",
    "Trajectories",
    "__version__",
    "classify_error",
    "cluster_locations",
    "gpu_info",
    "gravity_flows",
    "location_entropies",
    "radiation_flows",
    "simulate_epr",
    "sinkhorn_gravity_flows",
    "trips_from_staypoints",
]


class KinematicsTables(NamedTuple):
    points: pa.Table
    summary: pa.Table


class PtrailTables(NamedTuple):
    points: pa.Table
    summary: pa.Table


class LocationClusterResult(NamedTuple):
    labels: np.ndarray
    locations: pa.Table


class StaypointLocationTables(NamedTuple):
    staypoints: pa.Table
    locations: pa.Table


@dataclass(frozen=True)
class MapMatchResult:
    """HMM map-matching snapped points and per-trajectory log-likelihood summary."""

    points: pa.Table
    summary: pa.Table
    log_likelihood: np.ndarray
    broken_transitions: np.ndarray


@dataclass(frozen=True)
class PipelineResult:
    """Outputs of a single-authority VRAM-resident or Rayon CPU `TrajectoryPipeline` run."""

    trajectories: Trajectories
    kinematics_points: pa.Table | None
    kinematics_summary: pa.Table | None
    ptrail_points: pa.Table | None
    ptrail_summary: pa.Table | None
    gyration: pa.Table | None
    staypoints: pa.Table | None
    backend: str
    intermediate_dtoh_count: int


def gpu_info() -> dict[str, Any]:
    """Query runtime CUDA device properties or structured unavailability diagnostics."""
    return dict(_rust.gpu_info())


def _opt_duration_ns(value: DurationLike | None) -> int | None:
    return duration_to_ns(value) if value is not None else None


def _traj_scalar_table(traj_ids: np.ndarray, col_name: str, values: Any) -> pa.Table:
    return pa.table({"traj_id": pa.array(traj_ids, type=pa.int64()), col_name: pa.array(values, type=pa.float64())})


class Pipeline:
    """Fluent VRAM-resident pipeline builder chaining transforms and analytics in a single pass."""

    def __init__(self, trajectories: Trajectories) -> None:
        self._trajectories = trajectories
        self._clean_max_speed_mps: float | None = None
        self._kalman_sigmas: tuple[float, float] | None = None
        self._simplify_spec: tuple[float, str] | None = None
        self._compute_kinematics = False
        self._compute_ptrail = False
        self._compute_gyration = False
        self._staypoints_spec: tuple[float, int, int | None, bool] | None = None

    def clean_outliers(self, max_speed_mps: float) -> Pipeline:
        self._clean_max_speed_mps = float(max_speed_mps)
        return self

    def smooth_kalman_rts(self, measurement_sigma_m: float = 5.0, process_accel_sigma_mps2: float = 1.0) -> Pipeline:
        self._kalman_sigmas = (float(measurement_sigma_m), float(process_accel_sigma_mps2))
        return self

    def simplify(self, tolerance_m: float, method: str = "tdtr") -> Pipeline:
        self._simplify_spec = (float(tolerance_m), method)
        return self

    def with_kinematics(self) -> Pipeline:
        self._compute_kinematics = True
        return self

    def with_ptrail(self) -> Pipeline:
        self._compute_ptrail = True
        return self

    def with_gyration(self) -> Pipeline:
        self._compute_gyration = True
        return self

    def with_staypoints(
        self,
        dist_threshold_m: float,
        min_duration: DurationLike,
        *,
        max_gap: DurationLike | None = None,
        include_last: bool = False,
    ) -> Pipeline:
        self._staypoints_spec = (
            float(dist_threshold_m),
            duration_to_ns(min_duration),
            _opt_duration_ns(max_gap),
            bool(include_last),
        )
        return self

    def run(self, prefer_gpu: bool = True) -> PipelineResult:
        """Execute all configured stages via `cugeo_mobility_cuda::TrajectoryPipeline`."""
        k_meas, k_proc = self._kalman_sigmas if self._kalman_sigmas is not None else (None, None)
        s_tol, s_method = self._simplify_spec if self._simplify_spec is not None else (None, "tdtr")
        sp_dist, sp_min_dur, sp_max_gap, sp_inc_last = (
            self._staypoints_spec if self._staypoints_spec is not None else (None, None, None, False)
        )
        out_buf, kin_pts, kin_sum, pt_pts, pt_sum, gyr_vals, sps_cap, backend_str, dtoh_cnt = call_rust(
            self._trajectories._buf.run_pipeline,
            clean_max_speed_mps=self._clean_max_speed_mps,
            kalman_measurement_sigma_m=k_meas,
            kalman_process_accel_sigma_mps2=k_proc,
            simplify_tolerance_m=s_tol,
            simplify_method=s_method,
            compute_kinematics=self._compute_kinematics,
            compute_ptrail=self._compute_ptrail,
            compute_gyration=self._compute_gyration,
            staypoints_dist_m=sp_dist,
            staypoints_min_duration_ns=sp_min_dur,
            staypoints_max_gap_ns=sp_max_gap,
            staypoints_include_last=sp_inc_last,
            prefer_gpu=bool(prefer_gpu),
        )
        out_traj = Trajectories(out_buf)
        return PipelineResult(
            trajectories=out_traj,
            kinematics_points=capsule_to_table(kin_pts) if kin_pts is not None else None,
            kinematics_summary=capsule_to_table(kin_sum) if kin_sum is not None else None,
            ptrail_points=capsule_to_table(pt_pts) if pt_pts is not None else None,
            ptrail_summary=capsule_to_table(pt_sum) if pt_sum is not None else None,
            gyration=_traj_scalar_table(out_traj.traj_ids, "radius_of_gyration_m", gyr_vals)
            if gyr_vals is not None
            else None,
            staypoints=capsule_to_table(sps_cap) if sps_cap is not None else None,
            backend=backend_str,
            intermediate_dtoh_count=int(dtoh_cnt),
        )


class RoadNetwork:
    """Reusable pre-indexed directed road graph (`RoadNetworkCsr` + `RoadSpatialGridCsr`)."""

    def __init__(
        self,
        num_nodes: int,
        edges: Sequence[tuple[int, int, float, float, float, float]],
        *,
        coord_mode: str = "wgs84",
        cell_size_m: float = 50.0,
    ) -> None:
        self._net = call_rust(
            _rust.PyRoadNetwork,
            int(num_nodes),
            [(int(u), int(v), float(x1), float(y1), float(x2), float(y2)) for u, v, x1, y1, x2, y2 in edges],
            coord_mode=normalize_coord_mode(coord_mode),
            cell_size_m=float(cell_size_m),
        )

    @property
    def num_nodes(self) -> int:
        return int(self._net.num_nodes)

    @property
    def num_edges(self) -> int:
        return int(self._net.num_edges)

    @property
    def coord_mode(self) -> str:
        return str(self._net.coord_mode)

    @property
    def cell_size_m(self) -> float:
        return float(self._net.cell_size_m)

    def map_match(
        self,
        trajectories: Trajectories,
        *,
        sigma_z_m: float = 4.07,
        beta_m: float = 5.0,
        search_radius_m: float = 50.0,
        max_candidates: int = 8,
        max_detour_m: float = 500.0,
        use_spatial_grid: bool = True,
        prefer_gpu: bool = True,
    ) -> MapMatchResult:
        """Map-match `trajectories` onto this pre-indexed road network via Newson-Krumm HMM."""
        if not isinstance(trajectories, Trajectories):
            raise MobilityError(ErrorCode.InvalidParameter, f"expected Trajectories, got {type(trajectories).__name__}")
        pts_cap, ll, broken = call_rust(
            self._net.map_match,
            trajectories._buf,
            sigma_z_m=float(sigma_z_m),
            beta_m=float(beta_m),
            search_radius_m=float(search_radius_m),
            max_candidates=int(max_candidates),
            max_detour_m=float(max_detour_m),
            use_spatial_grid=bool(use_spatial_grid),
            prefer_gpu=bool(prefer_gpu),
        )
        ll_arr = np.asarray(ll, dtype=np.float64)
        broken_arr = np.asarray(broken, dtype=np.uint32)
        summary = pa.table(
            {
                "traj_id": pa.array(trajectories.traj_ids, type=pa.int64()),
                "log_likelihood": pa.array(ll_arr, type=pa.float64()),
                "broken_transitions": pa.array(broken_arr, type=pa.uint32()),
            }
        )
        return MapMatchResult(capsule_to_table(pts_cap), summary, ll_arr, broken_arr)

    def __repr__(self) -> str:
        return f"RoadNetwork(num_nodes={self.num_nodes}, num_edges={self.num_edges}, coord_mode={self.coord_mode!r})"


class Trajectories:
    """Segmented CSR trajectory container with zero-copy Arrow PyCapsule, Parquet, Polars, and CUDA support."""

    def __init__(self, _buf: _rust.PyTrajectoryBuffer) -> None:
        self._buf = _buf

    @classmethod
    def from_parquet(
        cls,
        path: str | os.PathLike[str],
        *,
        traj_id_col: str | None = None,
        x_col: str | None = None,
        y_col: str | None = None,
        t_col: str | None = None,
        coord_mode: str | None = None,
    ) -> Trajectories:
        """Read trajectories directly from Parquet via Rust `parquet 60` with column-projection pushdown."""
        mode = normalize_coord_mode(coord_mode) if coord_mode is not None else read_parquet_coord_mode(path)
        return cls(
            call_rust(
                _rust.PyTrajectoryBuffer.from_parquet,
                os.fspath(path),
                traj_id_col=traj_id_col,
                x_col=x_col,
                y_col=y_col,
                t_col=t_col,
                coord_mode=mode,
            )
        )

    @classmethod
    def from_arrow(
        cls,
        data: Any,
        *,
        traj_id_col: str | None = None,
        x_col: str | None = None,
        y_col: str | None = None,
        t_col: str | None = None,
        coord_mode: str | None = None,
    ) -> Trajectories:
        """Zero-copy import from any Arrow PyCapsule producer (`pyarrow.Table`, `polars.DataFrame`, `duckdb`)."""
        mode = normalize_coord_mode(coord_mode) if coord_mode is not None else None
        return cls(
            call_rust(
                _rust.PyTrajectoryBuffer.from_arrow,
                data,
                traj_id_col=traj_id_col,
                x_col=x_col,
                y_col=y_col,
                t_col=t_col,
                coord_mode=mode,
            )
        )

    @classmethod
    def from_arrays(
        cls, traj_offsets: Any, x: Any, y: Any, t_ns: Any, *, coord_mode: str = "wgs84", traj_ids: Any | None = None
    ) -> Trajectories:
        """Construct from pre-segmented CSR arrays `(traj_offsets, x, y, t_ns)`."""
        ids_arr = ids_to_i64(traj_ids, "traj_ids") if traj_ids is not None else None
        return cls(
            call_rust(
                _rust.PyTrajectoryBuffer,
                ids_to_i64(traj_offsets, "traj_offsets"),
                floats_to_f64(x, "x"),
                floats_to_f64(y, "y"),
                timestamps_to_ns(t_ns),
                coord_mode=normalize_coord_mode(coord_mode),
                traj_ids=ids_arr,
            )
        )

    @classmethod
    def from_rows(cls, traj_ids: Any, x: Any, y: Any, t_ns: Any, *, coord_mode: str = "wgs84") -> Trajectories:
        """Construct from unsorted row-oriented `(traj_id, x, y, t_ns)` arrays."""
        return cls(
            call_rust(
                _rust.PyTrajectoryBuffer.from_rows,
                ids_to_i64(traj_ids, "traj_ids"),
                floats_to_f64(x, "x"),
                floats_to_f64(y, "y"),
                timestamps_to_ns(t_ns),
                coord_mode=normalize_coord_mode(coord_mode),
            )
        )

    @property
    def num_trajectories(self) -> int:
        return int(self._buf.num_trajectories)

    @property
    def num_points(self) -> int:
        return int(self._buf.num_points)

    @property
    def coord_mode(self) -> str:
        return str(self._buf.coord_mode)

    @property
    def traj_offsets(self) -> np.ndarray:
        return np.asarray(self._buf.traj_offsets, dtype=np.int64)

    @property
    def x(self) -> np.ndarray:
        return np.asarray(self._buf.x, dtype=np.float64)

    @property
    def y(self) -> np.ndarray:
        return np.asarray(self._buf.y, dtype=np.float64)

    @property
    def t_ns(self) -> np.ndarray:
        return np.asarray(self._buf.t_ns, dtype=np.int64)

    @property
    def traj_ids(self) -> np.ndarray:
        return np.asarray(self._buf.traj_ids, dtype=np.int64)

    def __len__(self) -> int:
        return self.num_trajectories

    def __repr__(self) -> str:
        return f"Trajectories(num_trajectories={self.num_trajectories}, num_points={self.num_points}, coord_mode={self.coord_mode!r})"

    def __arrow_c_schema__(self) -> Any:
        return call_rust(self._buf.to_arrow_capsule).__arrow_c_schema__()

    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]:
        return call_rust(self._buf.to_arrow_capsule).__arrow_c_array__(requested_schema)

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        return call_rust(self._buf.to_arrow_capsule).__arrow_c_stream__(requested_schema)

    def to_arrow(self) -> pa.Table:
        """Zero-copy export as a `pyarrow.Table` preserving `cugeo.coord_mode` metadata."""
        return capsule_to_table(call_rust(self._buf.to_arrow_capsule))

    def to_polars(self) -> Any:
        """Zero-copy export as a `polars.DataFrame` (requires optional `polars`)."""
        try:
            import polars as pl
        except ImportError as exc:
            raise ImportError("to_polars() requires `polars` (install with `pip install cugeo-mobility[polars]`)") from exc
        return pl.DataFrame(call_rust(self._buf.to_arrow_capsule))

    def to_parquet(self, path: str | os.PathLike[str]) -> None:
        """Write trajectories to a Zstd-compressed Parquet file via native Rust `parquet 60`."""
        call_rust(self._buf.to_parquet, os.fspath(path))

    def pipeline(self) -> Pipeline:
        """Start a fluent VRAM-resident `Pipeline` anchored on these trajectories."""
        return Pipeline(self)

    def kinematics(self, *, prefer_gpu: bool = True) -> KinematicsTables:
        pts_cap, sum_cap = call_rust(self._buf.kinematics_arrow, prefer_gpu=bool(prefer_gpu))
        return KinematicsTables(capsule_to_table(pts_cap), capsule_to_table(sum_cap))

    def ptrail_features(self, *, prefer_gpu: bool = True) -> PtrailTables:
        pts_cap, sum_cap = call_rust(self._buf.ptrail_arrow, prefer_gpu=bool(prefer_gpu))
        return PtrailTables(capsule_to_table(pts_cap), capsule_to_table(sum_cap))

    def split_gaps(self, max_gap: DurationLike, *, min_points: int = 2) -> Trajectories:
        return Trajectories(call_rust(self._buf.split_gaps, duration_to_ns(max_gap), min_points=int(min_points)))

    def clean_outliers(
        self, max_speed_mps: float, *, return_mask: bool = False, prefer_gpu: bool = True
    ) -> Trajectories | tuple[Trajectories, np.ndarray]:
        cleaned, mask = call_rust(self._buf.clean_outliers, float(max_speed_mps), prefer_gpu=bool(prefer_gpu))
        out = Trajectories(cleaned)
        return (out, np.asarray(mask, dtype=bool)) if return_mask else out

    def smooth_kalman_rts(
        self, measurement_sigma_m: float = 5.0, process_accel_sigma_mps2: float = 1.0, *, prefer_gpu: bool = True
    ) -> Trajectories:
        return Trajectories(
            call_rust(
                self._buf.smooth_kalman_rts,
                measurement_sigma_m=float(measurement_sigma_m),
                process_accel_sigma_mps2=float(process_accel_sigma_mps2),
                prefer_gpu=bool(prefer_gpu),
            )
        )

    def simplify(
        self, tolerance_m: float, *, method: str = "tdtr", return_mask: bool = False, prefer_gpu: bool = True
    ) -> Trajectories | tuple[Trajectories, np.ndarray]:
        simplified, mask = call_rust(self._buf.simplify, float(tolerance_m), method=method, prefer_gpu=bool(prefer_gpu))
        out = Trajectories(simplified)
        return (out, np.asarray(mask, dtype=bool)) if return_mask else out

    def staypoints(
        self,
        dist_threshold_m: float,
        min_duration: DurationLike,
        *,
        max_gap: DurationLike | None = None,
        include_last: bool = False,
        prefer_gpu: bool = True,
    ) -> pa.Table:
        cap = call_rust(
            self._buf.staypoints_arrow,
            float(dist_threshold_m),
            duration_to_ns(min_duration),
            max_gap_ns=_opt_duration_ns(max_gap),
            include_last=bool(include_last),
            prefer_gpu=bool(prefer_gpu),
        )
        return capsule_to_table(cap)

    def triplegs(
        self,
        dist_threshold_m: float,
        min_duration: DurationLike,
        *,
        max_gap: DurationLike | None = None,
        include_last: bool = False,
        min_points: int = 2,
        prefer_gpu: bool = True,
    ) -> Trajectories:
        return Trajectories(
            call_rust(
                self._buf.triplegs,
                float(dist_threshold_m),
                duration_to_ns(min_duration),
                max_gap_ns=_opt_duration_ns(max_gap),
                include_last=bool(include_last),
                min_points=int(min_points),
                prefer_gpu=bool(prefer_gpu),
            )
        )

    def cluster_locations(
        self,
        dist_threshold_m: float,
        min_duration: DurationLike,
        epsilon_m: float,
        *,
        min_samples: int = 1,
        max_gap: DurationLike | None = None,
        include_last: bool = False,
        prefer_gpu: bool = True,
    ) -> StaypointLocationTables:
        sps = self.staypoints(dist_threshold_m, min_duration, max_gap=max_gap, include_last=include_last, prefer_gpu=prefer_gpu)
        clustered = cluster_locations(
            sps["x"], sps["y"], epsilon_m, min_samples=min_samples, coord_mode=self.coord_mode, prefer_gpu=prefer_gpu
        )
        return StaypointLocationTables(
            sps.append_column("location_id", pa.array(clustered.labels, type=pa.int64())), clustered.locations
        )

    def trips(
        self,
        dist_threshold_m: float,
        min_duration: DurationLike,
        activity_min_duration: DurationLike,
        max_gap: DurationLike,
        *,
        staypoint_max_gap: DurationLike | None = None,
        include_last: bool = False,
        prefer_gpu: bool = True,
    ) -> pa.Table:
        sps = self.staypoints(
            dist_threshold_m, min_duration, max_gap=staypoint_max_gap, include_last=include_last, prefer_gpu=prefer_gpu
        )
        return trips_from_staypoints(sps, activity_min_duration, max_gap)

    def _resolve_loc_ids(self, loc_ids: Any | None, decimals: int | None) -> np.ndarray:
        return ids_to_i64(loc_ids, "loc_ids") if loc_ids is not None else encode_discrete_locations(self.x, self.y, decimals=decimals)

    def gyration(self, *, prefer_gpu: bool = True) -> pa.Table:
        return _traj_scalar_table(self.traj_ids, "radius_of_gyration_m", call_rust(self._buf.gyration, prefer_gpu=bool(prefer_gpu)))

    def k_gyration(
        self, loc_ids: Any | None = None, *, k: int = 2, decimals: int | None = None, prefer_gpu: bool = True
    ) -> pa.Table:
        vals = call_rust(self._buf.k_gyration, self._resolve_loc_ids(loc_ids, decimals), k=int(k), prefer_gpu=bool(prefer_gpu))
        return _traj_scalar_table(self.traj_ids, "k_radius_of_gyration_m", vals)

    def entropies(self, loc_ids: Any | None = None, *, decimals: int | None = None, prefer_gpu: bool = True) -> pa.Table:
        rand_e, unc_e, real_e = call_rust(
            _rust.location_entropies, self.traj_offsets, self._resolve_loc_ids(loc_ids, decimals), prefer_gpu=bool(prefer_gpu)
        )
        return pa.table(
            {
                "traj_id": pa.array(self.traj_ids, type=pa.int64()),
                "random_entropy": pa.array(rand_e, type=pa.float64()),
                "uncorrelated_entropy": pa.array(unc_e, type=pa.float64()),
                "real_entropy": pa.array(real_e, type=pa.float64()),
            }
        )

    def home_locations(
        self,
        loc_ids: Any | None = None,
        *,
        start_night_hour: int = 22,
        end_night_hour: int = 6,
        decimals: int | None = None,
        prefer_gpu: bool = True,
    ) -> pa.Table:
        rows = call_rust(
            self._buf.home_locations,
            self._resolve_loc_ids(loc_ids, decimals),
            start_night_hour=int(start_night_hour),
            end_night_hour=int(end_night_hour),
            prefer_gpu=bool(prefer_gpu),
        )
        return pa.table(
            {
                "traj_id": pa.array(self.traj_ids, type=pa.int64()),
                "home_loc_id": pa.array([r[0] for r in rows], type=pa.int64()),
                "home_x": pa.array([r[1] for r in rows], type=pa.float64()),
                "home_y": pa.array([r[2] for r in rows], type=pa.float64()),
            }
        )

    def max_distance_from_home(
        self,
        loc_ids: Any | None = None,
        *,
        start_night_hour: int = 22,
        end_night_hour: int = 6,
        decimals: int | None = None,
        prefer_gpu: bool = True,
    ) -> pa.Table:
        vals = call_rust(
            self._buf.max_distance_from_home,
            self._resolve_loc_ids(loc_ids, decimals),
            start_night_hour=int(start_night_hour),
            end_night_hour=int(end_night_hour),
            prefer_gpu=bool(prefer_gpu),
        )
        return _traj_scalar_table(self.traj_ids, "max_distance_from_home_m", vals)

    def jumps_and_waits(self) -> pa.Table:
        jumps, waits = call_rust(self._buf.jumps_and_waits)
        return pa.table({"jump_length_m": pa.array(jumps, type=pa.float64()), "waiting_time_s": pa.array(waits, type=pa.float64())})

    def map_match(
        self,
        road_network: RoadNetwork,
        *,
        sigma_z_m: float = 4.07,
        beta_m: float = 5.0,
        search_radius_m: float = 50.0,
        max_candidates: int = 8,
        max_detour_m: float = 500.0,
        use_spatial_grid: bool = True,
        prefer_gpu: bool = True,
    ) -> MapMatchResult:
        if not isinstance(road_network, RoadNetwork):
            raise MobilityError(ErrorCode.InvalidParameter, f"expected RoadNetwork, got {type(road_network).__name__}")
        return road_network.map_match(
            self,
            sigma_z_m=sigma_z_m,
            beta_m=beta_m,
            search_radius_m=search_radius_m,
            max_candidates=max_candidates,
            max_detour_m=max_detour_m,
            use_spatial_grid=use_spatial_grid,
            prefer_gpu=prefer_gpu,
        )


def cluster_locations(
    x: Any, y: Any, epsilon_m: float, *, min_samples: int = 1, coord_mode: str = "wgs84", prefer_gpu: bool = True
) -> LocationClusterResult:
    """Cluster `(x, y)` stay-point coordinates into canonical DBSCAN locations with circular longitude mean."""
    labels, cap = call_rust(
        _rust.cluster_locations_arrow,
        floats_to_f64(x, "x"),
        floats_to_f64(y, "y"),
        float(epsilon_m),
        min_samples=int(min_samples),
        coord_mode=normalize_coord_mode(coord_mode),
        prefer_gpu=bool(prefer_gpu),
    )
    return LocationClusterResult(np.asarray(labels, dtype=np.int64), capsule_to_table(cap))


def trips_from_staypoints(
    staypoints: Any, activity_min_duration: DurationLike, max_gap: DurationLike
) -> pa.Table:
    """Assemble Trackintel trips from a stay-points table (`pa.Table`, `pl.DataFrame`, `duckdb`, or `dict`)."""
    tbl = as_arrow_table(staypoints)
    cols = set(tbl.column_names)
    tid_col = "traj_id" if "traj_id" in cols else ("user_id" if "user_id" in cols else None)
    start_col = "started_at_ns" if "started_at_ns" in cols else ("started_at" if "started_at" in cols else None)
    end_col = "finished_at_ns" if "finished_at_ns" in cols else ("finished_at" if "finished_at" in cols else None)
    if tid_col is None or start_col is None or end_col is None:
        raise MobilityError(
            ErrorCode.InvalidParameter,
            f"staypoints table must contain traj_id/user_id, started_at_ns/started_at, and finished_at_ns/finished_at (got {tbl.column_names})",
        )
    tids = ids_to_i64(tbl[tid_col], tid_col)
    starts = timestamps_to_ns(tbl[start_col])
    ends = timestamps_to_ns(tbl[end_col])
    n = len(tids)
    order = np.lexsort((np.arange(n, dtype=np.int64), ends, starts, tids)) if n > 1 else np.arange(n, dtype=np.int64)
    is_sorted = n <= 1 or bool(np.array_equal(order, np.arange(n, dtype=np.int64)))

    cap = call_rust(
        _rust.generate_trips_arrow,
        tids if is_sorted else np.ascontiguousarray(tids[order], dtype=np.int64),
        starts if is_sorted else np.ascontiguousarray(starts[order], dtype=np.int64),
        ends if is_sorted else np.ascontiguousarray(ends[order], dtype=np.int64),
        duration_to_ns(activity_min_duration),
        duration_to_ns(max_gap),
    )
    out = capsule_to_table(cap)
    if not is_sorted and out.num_rows > 0:
        for col_name in ("origin_staypoint_idx", "destination_staypoint_idx"):
            col_idx = out.schema.get_field_index(col_name)
            remapped = [int(order[v]) if v is not None else None for v in out[col_name].to_pylist()]
            out = out.set_column(col_idx, pa.field(col_name, pa.int64(), nullable=True), pa.array(remapped, type=pa.int64()))
    return out


def location_entropies(seq_offsets: Any, loc_ids: Any, *, prefer_gpu: bool = True) -> pa.Table:
    """Compute random, uncorrelated, and Kontoyiannis Lempel-Ziv real entropy (bits) for CSR location sequences."""
    rand_e, unc_e, real_e = call_rust(
        _rust.location_entropies, ids_to_i64(seq_offsets, "seq_offsets"), ids_to_i64(loc_ids, "loc_ids"), prefer_gpu=bool(prefer_gpu)
    )
    return pa.table(
        {
            "random_entropy": pa.array(rand_e, type=pa.float64()),
            "uncorrelated_entropy": pa.array(unc_e, type=pa.float64()),
            "real_entropy": pa.array(real_e, type=pa.float64()),
        }
    )


def radiation_flows(
    tile_x: Any, tile_y: Any, relevance: Any, outflows: Any, *, coord_mode: str = "wgs84", min_flow: float = 1e-9, prefer_gpu: bool = True
) -> pa.Table:
    """Compute Simini et al. Radiation model origin-destination flows as a `pyarrow.Table`."""
    return capsule_to_table(
        call_rust(
            _rust.radiation_flows_arrow,
            floats_to_f64(tile_x, "tile_x"),
            floats_to_f64(tile_y, "tile_y"),
            floats_to_f64(relevance, "relevance"),
            floats_to_f64(outflows, "outflows"),
            coord_mode=normalize_coord_mode(coord_mode),
            min_flow=float(min_flow),
            prefer_gpu=bool(prefer_gpu),
        )
    )


def gravity_flows(
    tile_x: Any,
    tile_y: Any,
    relevance: Any,
    outflows: Any,
    *,
    dest_exp: float = 1.0,
    deterrence_beta: float = 1.0,
    power_law: bool = True,
    coord_mode: str = "wgs84",
    min_flow: float = 1e-9,
    prefer_gpu: bool = True,
) -> pa.Table:
    """Compute singly-constrained Gravity model origin-destination flows as a `pyarrow.Table`."""
    return capsule_to_table(
        call_rust(
            _rust.gravity_flows_arrow,
            floats_to_f64(tile_x, "tile_x"),
            floats_to_f64(tile_y, "tile_y"),
            floats_to_f64(relevance, "relevance"),
            floats_to_f64(outflows, "outflows"),
            dest_exp=float(dest_exp),
            deterrence_beta=float(deterrence_beta),
            power_law=bool(power_law),
            coord_mode=normalize_coord_mode(coord_mode),
            min_flow=float(min_flow),
            prefer_gpu=bool(prefer_gpu),
        )
    )


def sinkhorn_gravity_flows(
    tile_x: Any,
    tile_y: Any,
    outflows: Any,
    inflows: Any,
    *,
    deterrence_beta: float = 1.0,
    power_law: bool = True,
    max_iters: int = 300,
    tol: float = 1e-9,
    coord_mode: str = "wgs84",
    min_flow: float = 1e-9,
    prefer_gpu: bool = True,
) -> pa.Table:
    """Compute doubly-constrained Sinkhorn-Knopp Gravity OD flows as a `pyarrow.Table`."""
    return capsule_to_table(
        call_rust(
            _rust.sinkhorn_gravity_flows_arrow,
            floats_to_f64(tile_x, "tile_x"),
            floats_to_f64(tile_y, "tile_y"),
            floats_to_f64(outflows, "outflows"),
            floats_to_f64(inflows, "inflows"),
            deterrence_beta=float(deterrence_beta),
            power_law=bool(power_law),
            max_iters=int(max_iters),
            tol=float(tol),
            coord_mode=normalize_coord_mode(coord_mode),
            min_flow=float(min_flow),
            prefer_gpu=bool(prefer_gpu),
        )
    )


def simulate_epr(
    tile_x: Any,
    tile_y: Any,
    relevance: Any,
    num_agents: int,
    *,
    t_start: TimestampLike = 0,
    t_end: TimestampLike = 86_400_000_000_000,
    rho: float = 0.6,
    gamma: float = 0.21,
    beta: float = 0.8,
    tau_min_s: float = 3600.0,
    max_wait_s: float = 604800.0,
    spatial_exp: float = 2.0,
    seed: int = 42,
    coord_mode: str = "wgs84",
    prefer_gpu: bool = True,
) -> Trajectories:
    """Simulate deterministic Philox-4x32-10 Density-EPR agent trajectories."""
    return Trajectories(
        call_rust(
            _rust.simulate_epr,
            floats_to_f64(tile_x, "tile_x"),
            floats_to_f64(tile_y, "tile_y"),
            floats_to_f64(relevance, "relevance"),
            int(num_agents),
            t_start_ns=timestamp_to_ns(t_start),
            t_end_ns=timestamp_to_ns(t_end),
            rho=float(rho),
            gamma=float(gamma),
            beta=float(beta),
            tau_min_s=float(tau_min_s),
            max_wait_s=float(max_wait_s),
            spatial_exp=float(spatial_exp),
            seed=int(seed),
            coord_mode=normalize_coord_mode(coord_mode),
            prefer_gpu=bool(prefer_gpu),
        )
    )
