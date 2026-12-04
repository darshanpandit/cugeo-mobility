# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python frontends for cugeo-mobility: MovingPandas, scikit-mobility, and Trackintel adapters.

Contracts:
- Coordinates stay `float64` (`planar` in metres, `wgs84` on mean sphere `6_371_008.8 m`,
  `wgs84_ellipsoid` on WGS 84 ellipsoid).
- Timestamps are `int64` epoch nanoseconds, non-decreasing within each trajectory.
- Empty collections (`0` trajectories) and empty/singleton trajectories inside a CSR buffer
  are valid and preserved; invalid CSR invariants or non-positive thresholds raise `MobilityError`
  classified by `ErrorCode` and `RefusalClass`.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any

import numpy as np

from ._errors import ErrorCode, MobilityError, RefusalClass, call_rust, classify_error
from ._interchange import (
    csr_row_traj_ids,
    duration_to_ns,
    encode_discrete_locations,
    floats_to_f64,
    ids_to_i64,
    normalize_coord_mode,
    ns_to_datetime_series,
    rows_to_csr,
    timestamps_to_ns,
)
from ._rust import (
    PyTrajectoryBuffer as TrajectoryBuffer,
    cluster_staypoints as _rust_cluster_staypoints,
    compute_doubly_constrained_gravity_flows as _rust_compute_doubly_constrained_gravity_flows,
    compute_gravity_flows as _rust_compute_gravity_flows,
    compute_location_entropies as _rust_compute_location_entropies,
    compute_radiation_flows as _rust_compute_radiation_flows,
    generate_trips_from_staypoints as _rust_generate_trips_from_staypoints,
    simulate_epr_trajectories as _rust_simulate_epr_trajectories,
)

__all__ = [
    "ErrorCode",
    "MobilityError",
    "RefusalClass",
    "TrajDataFrame",
    "TrajectoryBuffer",
    "TrajectoryCollection",
    "classify_error",
    "cluster_staypoints_dbscan",
    "compute_doubly_constrained_gravity_flows",
    "compute_gravity_flows",
    "compute_location_entropies",
    "compute_radiation_flows",
    "doubly_constrained_gravity_flows_dataframe",
    "gravity_flows_dataframe",
    "radiation_flows_dataframe",
    "simulate_epr_trajectories",
]


def compute_location_entropies(
    seq_offsets: Any,
    loc_ids: Any,
    *,
    prefer_gpu: bool = True,
) -> tuple[list[float], list[float], list[float]]:
    """Compute `(random_entropy, uncorrelated_entropy, real_entropy)` over CSR-segmented location IDs."""
    offsets_arr = ids_to_i64(seq_offsets, "seq_offsets")
    locs_arr = ids_to_i64(loc_ids, "loc_ids")
    return call_rust(_rust_compute_location_entropies, offsets_arr, locs_arr, prefer_gpu=bool(prefer_gpu))


def compute_radiation_flows(
    tile_x: Any,
    tile_y: Any,
    relevance: Any,
    outflows: Any,
    coord_mode: str = "wgs84",
    min_flow: float = 1e-9,
    *,
    prefer_gpu: bool = True,
) -> list[tuple[int, int, float]]:
    """Compute origin-destination Radiation model fluxes `(origin_idx, dest_idx, flow)`."""
    mode, _ = normalize_coord_mode(coord_mode)
    return call_rust(
        _rust_compute_radiation_flows,
        floats_to_f64(tile_x, "tile_x"),
        floats_to_f64(tile_y, "tile_y"),
        floats_to_f64(relevance, "relevance"),
        floats_to_f64(outflows, "outflows"),
        coord_mode=mode,
        min_flow=float(min_flow),
        prefer_gpu=bool(prefer_gpu),
    )


def compute_gravity_flows(
    tile_x: Any,
    tile_y: Any,
    relevance: Any,
    outflows: Any,
    dest_exp: float = 1.0,
    deterrence_beta: float = 1.0,
    power_law: bool = True,
    coord_mode: str = "wgs84",
    min_flow: float = 1e-9,
    *,
    prefer_gpu: bool = True,
) -> list[tuple[int, int, float]]:
    """Compute singly-constrained Gravity model fluxes `(origin_idx, dest_idx, flow)`."""
    mode, _ = normalize_coord_mode(coord_mode)
    return call_rust(
        _rust_compute_gravity_flows,
        floats_to_f64(tile_x, "tile_x"),
        floats_to_f64(tile_y, "tile_y"),
        floats_to_f64(relevance, "relevance"),
        floats_to_f64(outflows, "outflows"),
        dest_exp=float(dest_exp),
        deterrence_beta=float(deterrence_beta),
        power_law=bool(power_law),
        coord_mode=mode,
        min_flow=float(min_flow),
        prefer_gpu=bool(prefer_gpu),
    )


def _extract_tessellation_columns(
    tessellation: Any,
    *,
    tile_id_col: str,
    relevance_col: str,
    outflows_col: str,
    x_col: str | None,
    y_col: str | None,
    coord_mode: str | None,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    crs = getattr(tessellation, "crs", None)
    mode, _ = normalize_coord_mode(coord_mode, crs=crs)

    if x_col is not None and y_col is not None:
        tx = floats_to_f64(tessellation[x_col], x_col)
        ty = floats_to_f64(tessellation[y_col], y_col)
    elif hasattr(tessellation, "geometry"):
        import shapely

        centroids = shapely.centroid(np.asarray(tessellation.geometry))
        coords = shapely.get_coordinates(centroids)
        tx = np.ascontiguousarray(coords[:, 0], dtype=np.float64)
        ty = np.ascontiguousarray(coords[:, 1], dtype=np.float64)
    else:
        raise MobilityError(
            ErrorCode.InvalidParameter,
            "tessellation must have a geometry column or explicit x_col and y_col",
        )

    rel = floats_to_f64(tessellation[relevance_col], relevance_col)
    out = floats_to_f64(tessellation[outflows_col], outflows_col)
    tile_ids = tessellation[tile_id_col].to_numpy() if tile_id_col in tessellation.columns else np.arange(len(tx))
    return mode, tx, ty, rel, out, tile_ids


def _triples_to_flow_dataframe(triples: list[tuple[int, int, float]], tile_ids: np.ndarray) -> Any:
    import pandas as pd

    if not triples:
        return pd.DataFrame(
            {
                "origin": pd.Series(dtype=tile_ids.dtype),
                "destination": pd.Series(dtype=tile_ids.dtype),
                "flow": pd.Series(dtype=np.float64),
            }
        )
    orig_idx = np.fromiter((t[0] for t in triples), dtype=np.intp, count=len(triples))
    dest_idx = np.fromiter((t[1] for t in triples), dtype=np.intp, count=len(triples))
    flows = np.fromiter((t[2] for t in triples), dtype=np.float64, count=len(triples))
    return pd.DataFrame(
        {
            "origin": tile_ids[orig_idx],
            "destination": tile_ids[dest_idx],
            "flow": flows,
        }
    )


def radiation_flows_dataframe(
    tessellation: Any,
    *,
    tile_id_col: str = "tile_ID",
    relevance_col: str = "relevance",
    outflows_col: str = "tot_outflow",
    x_col: str | None = None,
    y_col: str | None = None,
    coord_mode: str | None = None,
    min_flow: float = 1e-9,
    prefer_gpu: bool = True,
) -> Any:
    """Compute Radiation fluxes over a tessellation DataFrame or GeoDataFrame (`origin`, `destination`, `flow`)."""
    mode, tx, ty, rel, out, tile_ids = _extract_tessellation_columns(
        tessellation,
        tile_id_col=tile_id_col,
        relevance_col=relevance_col,
        outflows_col=outflows_col,
        x_col=x_col,
        y_col=y_col,
        coord_mode=coord_mode,
    )
    triples = compute_radiation_flows(tx, ty, rel, out, coord_mode=mode, min_flow=min_flow, prefer_gpu=prefer_gpu)
    return _triples_to_flow_dataframe(triples, tile_ids)


def gravity_flows_dataframe(
    tessellation: Any,
    *,
    dest_exp: float = 1.0,
    deterrence_beta: float = 1.0,
    power_law: bool = True,
    tile_id_col: str = "tile_ID",
    relevance_col: str = "relevance",
    outflows_col: str = "tot_outflow",
    x_col: str | None = None,
    y_col: str | None = None,
    coord_mode: str | None = None,
    min_flow: float = 1e-9,
    prefer_gpu: bool = True,
) -> Any:
    """Compute singly-constrained Gravity fluxes over a tessellation DataFrame or GeoDataFrame."""
    mode, tx, ty, rel, out, tile_ids = _extract_tessellation_columns(
        tessellation,
        tile_id_col=tile_id_col,
        relevance_col=relevance_col,
        outflows_col=outflows_col,
        x_col=x_col,
        y_col=y_col,
        coord_mode=coord_mode,
    )
    triples = compute_gravity_flows(
        tx,
        ty,
        rel,
        out,
        dest_exp=dest_exp,
        deterrence_beta=deterrence_beta,
        power_law=power_law,
        coord_mode=mode,
        min_flow=min_flow,
        prefer_gpu=prefer_gpu,
    )
    return _triples_to_flow_dataframe(triples, tile_ids)


def compute_doubly_constrained_gravity_flows(
    tile_x: Any,
    tile_y: Any,
    outflows: Any,
    inflows: Any,
    deterrence_beta: float = 1.0,
    power_law: bool = True,
    max_iters: int = 300,
    tol: float = 1e-7,
    coord_mode: str = "wgs84",
    min_flow: float = 1e-9,
    *,
    prefer_gpu: bool = True,
) -> list[tuple[int, int, float]]:
    """Solve doubly-constrained Sinkhorn-Knopp Gravity fluxes `(origin_idx, dest_idx, flow)`."""
    mode, _ = normalize_coord_mode(coord_mode)
    iters = int(max_iters)
    if iters < 1:
        raise MobilityError(ErrorCode.InvalidParameter, f"max_iters must be >= 1, got {max_iters}")
    return call_rust(
        _rust_compute_doubly_constrained_gravity_flows,
        floats_to_f64(tile_x, "tile_x"),
        floats_to_f64(tile_y, "tile_y"),
        floats_to_f64(outflows, "outflows"),
        floats_to_f64(inflows, "inflows"),
        deterrence_beta=float(deterrence_beta),
        power_law=bool(power_law),
        max_iters=iters,
        tol=float(tol),
        coord_mode=mode,
        min_flow=float(min_flow),
        prefer_gpu=bool(prefer_gpu),
    )


def doubly_constrained_gravity_flows_dataframe(
    tessellation: Any,
    *,
    deterrence_beta: float = 1.0,
    power_law: bool = True,
    max_iters: int = 300,
    tol: float = 1e-7,
    tile_id_col: str = "tile_ID",
    outflows_col: str = "tot_outflow",
    inflows_col: str = "tot_inflow",
    x_col: str | None = None,
    y_col: str | None = None,
    coord_mode: str | None = None,
    min_flow: float = 1e-9,
    prefer_gpu: bool = True,
) -> Any:
    """Solve doubly-constrained Sinkhorn-Knopp Gravity fluxes over a tessellation DataFrame or GeoDataFrame."""
    crs = getattr(tessellation, "crs", None)
    mode, _ = normalize_coord_mode(coord_mode, crs=crs)
    if x_col is not None and y_col is not None:
        tx = floats_to_f64(tessellation[x_col], x_col)
        ty = floats_to_f64(tessellation[y_col], y_col)
    elif hasattr(tessellation, "geometry"):
        import shapely

        centroids = shapely.centroid(np.asarray(tessellation.geometry))
        coords = shapely.get_coordinates(centroids)
        tx = np.ascontiguousarray(coords[:, 0], dtype=np.float64)
        ty = np.ascontiguousarray(coords[:, 1], dtype=np.float64)
    else:
        raise MobilityError(
            ErrorCode.InvalidParameter,
            "tessellation must have a geometry column or explicit x_col and y_col",
        )
    out = floats_to_f64(tessellation[outflows_col], outflows_col)
    inf = floats_to_f64(tessellation[inflows_col], inflows_col)
    tile_ids = tessellation[tile_id_col].to_numpy() if tile_id_col in tessellation.columns else np.arange(len(tx))
    triples = compute_doubly_constrained_gravity_flows(
        tx,
        ty,
        out,
        inf,
        deterrence_beta=deterrence_beta,
        power_law=power_law,
        max_iters=max_iters,
        tol=tol,
        coord_mode=mode,
        min_flow=min_flow,
        prefer_gpu=prefer_gpu,
    )
    return _triples_to_flow_dataframe(triples, tile_ids)


def cluster_staypoints_dbscan(
    staypoints: Any,
    *,
    epsilon_m: float = 100.0,
    min_samples: int = 1,
    coord_mode: str | None = None,
    x_col: str = "lng",
    y_col: str = "lat",
    crs: Any = None,
    prefer_gpu: bool = True,
) -> tuple[Any, Any]:
    """Cluster stay-points into canonical Trackintel `Locations` via GPU/CPU DBSCAN.

    Accepts a `GeoDataFrame`, a `DataFrame` with `(x_col, y_col)`, or a `(x, y)` tuple, returning
    `(staypoints_with_location_id, locations_gdf)` (or `(labels, clusters)` when given raw `(x, y)`).
    """
    samples = int(min_samples)
    if samples < 1:
        raise MobilityError(ErrorCode.InvalidParameter, f"min_samples must be >= 1, got {min_samples}")

    if isinstance(staypoints, tuple) and len(staypoints) == 2:
        mode, _ = normalize_coord_mode("wgs84" if coord_mode is None else coord_mode, crs=crs)
        xs = floats_to_f64(staypoints[0], "x")
        ys = floats_to_f64(staypoints[1], "y")
        labels, clusters = call_rust(
            _rust_cluster_staypoints,
            xs,
            ys,
            float(epsilon_m),
            min_samples=samples,
            coord_mode=mode,
            prefer_gpu=bool(prefer_gpu),
        )
        return np.asarray(labels, dtype=np.int64), clusters

    import geopandas as gpd
    import pandas as pd

    inferred_crs = getattr(staypoints, "crs", None) if crs is None else crs
    mode, resolved_crs = normalize_coord_mode(coord_mode, crs=inferred_crs)
    if hasattr(staypoints, "geometry"):
        geom = staypoints.geometry
        xs = floats_to_f64(geom.x, "geometry.x")
        ys = floats_to_f64(geom.y, "geometry.y")
    else:
        xs = floats_to_f64(staypoints[x_col], x_col)
        ys = floats_to_f64(staypoints[y_col], y_col)

    labels, clusters = call_rust(
        _rust_cluster_staypoints,
        xs,
        ys,
        float(epsilon_m),
        min_samples=samples,
        coord_mode=mode,
        prefer_gpu=bool(prefer_gpu),
    )

    sp_out = staypoints.copy()
    sp_out["location_id"] = pd.Series(
        [np.nan if lid < 0 else int(lid) for lid in labels],
        index=sp_out.index,
        dtype="Int64",
    )

    if not clusters:
        locs_gdf = gpd.GeoDataFrame(
            {
                "staypoint_count": pd.Series(dtype=np.int64),
                "center": gpd.GeoSeries([], crs=resolved_crs),
            },
            geometry="center",
            crs=resolved_crs,
        )
        locs_gdf.index.name = "id"
        return sp_out, locs_gdf

    c_ids = np.fromiter((c[0] for c in clusters), dtype=np.int64, count=len(clusters))
    c_xs = np.fromiter((c[1] for c in clusters), dtype=np.float64, count=len(clusters))
    c_ys = np.fromiter((c[2] for c in clusters), dtype=np.float64, count=len(clusters))
    c_cnt = np.fromiter((c[3] for c in clusters), dtype=np.int64, count=len(clusters))
    locs_gdf = gpd.GeoDataFrame(
        {
            "staypoint_count": c_cnt,
            "center": gpd.points_from_xy(c_xs, c_ys, crs=resolved_crs),
        },
        index=pd.Index(c_ids, name="id"),
        geometry="center",
        crs=resolved_crs,
    )
    return sp_out, locs_gdf


def _scalar_timestamp_to_ns(value: Any) -> int:
    if isinstance(value, (int, np.integer)):
        return int(value)
    return int(timestamps_to_ns([value])[0])


def simulate_epr_trajectories(
    tile_x: Any,
    tile_y: Any,
    relevance: Any,
    num_agents: int,
    t_start: Any = 0,
    t_end: Any = 86_400_000_000_000,
    *,
    rho: float = 0.6,
    gamma: float = 0.21,
    beta: float = 0.8,
    tau_min_s: float = 3600.0,
    max_wait_s: float = 604800.0,
    spatial_exp: float = 2.0,
    seed: int = 42,
    coord_mode: str | None = "wgs84",
    crs: Any = None,
    prefer_gpu: bool = True,
) -> "TrajectoryCollection":
    """Synthesize Density-EPR trajectories using stateless counter-based Philox-4x32-10 streams."""
    mode, resolved_crs = normalize_coord_mode(coord_mode, crs=crs)
    agents = int(num_agents)
    if agents < 0:
        raise MobilityError(ErrorCode.InvalidParameter, f"num_agents must be >= 0, got {num_agents}")
    seed_u64 = int(seed)
    if seed_u64 < 0 or seed_u64 >= (1 << 64):
        raise MobilityError(ErrorCode.InvalidParameter, f"seed must fit in u64, got {seed}")
    t_start_ns = _scalar_timestamp_to_ns(t_start)
    t_end_ns = _scalar_timestamp_to_ns(t_end)
    buf = call_rust(
        _rust_simulate_epr_trajectories,
        floats_to_f64(tile_x, "tile_x"),
        floats_to_f64(tile_y, "tile_y"),
        floats_to_f64(relevance, "relevance"),
        agents,
        t_start_ns,
        t_end_ns,
        rho=float(rho),
        gamma=float(gamma),
        beta=float(beta),
        tau_min_s=float(tau_min_s),
        max_wait_s=float(max_wait_s),
        spatial_exp=float(spatial_exp),
        seed=seed_u64,
        coord_mode=mode,
        prefer_gpu=bool(prefer_gpu),
    )
    return TrajectoryCollection(
        buf,
        traj_offsets=np.ascontiguousarray(buf.traj_offsets, dtype=np.int64),
        x=np.ascontiguousarray(buf.x, dtype=np.float64),
        y=np.ascontiguousarray(buf.y, dtype=np.float64),
        t_ns=np.ascontiguousarray(buf.t_ns, dtype=np.int64),
        traj_ids=np.ascontiguousarray(buf.traj_ids, dtype=np.int64),
        coord_mode=mode,
        crs=resolved_crs,
    )


class TrajectoryCollection:
    """MovingPandas-compatible collection backed by a segmented CSR `TrajectoryBuffer`."""

    def __init__(
        self,
        buffer: TrajectoryBuffer,
        *,
        traj_offsets: np.ndarray | None = None,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
        t_ns: np.ndarray | None = None,
        traj_ids: np.ndarray | None = None,
        coord_mode: str = "wgs84",
        crs: Any = None,
    ):
        self.buffer = buffer
        mode, resolved_crs = normalize_coord_mode(coord_mode, crs=crs)
        self._coord_mode = mode
        self._crs = resolved_crs
        self._traj_offsets = None if traj_offsets is None else np.ascontiguousarray(traj_offsets, dtype=np.int64)
        self._x = None if x is None else np.ascontiguousarray(x, dtype=np.float64)
        self._y = None if y is None else np.ascontiguousarray(y, dtype=np.float64)
        self._t_ns = None if t_ns is None else np.ascontiguousarray(t_ns, dtype=np.int64)
        if traj_ids is not None:
            self._traj_ids = np.ascontiguousarray(traj_ids, dtype=np.int64)
        elif self._traj_offsets is not None:
            self._traj_ids = np.arange(len(self._traj_offsets) - 1, dtype=np.int64)
        else:
            self._traj_ids = None

    def __len__(self) -> int:
        return self.buffer.num_trajectories

    @property
    def num_trajectories(self) -> int:
        return self.buffer.num_trajectories

    @property
    def num_points(self) -> int:
        return self.buffer.num_points

    @property
    def coord_mode(self) -> str:
        return self._coord_mode

    @property
    def crs(self) -> Any:
        return self._crs

    def _ensure_columns(self) -> None:
        if self._traj_offsets is None:
            self._traj_offsets = np.ascontiguousarray(self.buffer.traj_offsets, dtype=np.int64)
        if self._x is None:
            self._x = np.ascontiguousarray(self.buffer.x, dtype=np.float64)
        if self._y is None:
            self._y = np.ascontiguousarray(self.buffer.y, dtype=np.float64)
        if self._t_ns is None:
            self._t_ns = np.ascontiguousarray(self.buffer.t_ns, dtype=np.int64)
        if self._traj_ids is None:
            self._traj_ids = np.ascontiguousarray(self.buffer.traj_ids, dtype=np.int64)

    @property
    def traj_offsets(self) -> np.ndarray:
        self._ensure_columns()
        return self._traj_offsets  # type: ignore[return-value]

    @property
    def x(self) -> np.ndarray:
        self._ensure_columns()
        return self._x  # type: ignore[return-value]

    @property
    def y(self) -> np.ndarray:
        self._ensure_columns()
        return self._y  # type: ignore[return-value]

    @property
    def t_ns(self) -> np.ndarray:
        self._ensure_columns()
        return self._t_ns  # type: ignore[return-value]

    @property
    def traj_ids(self) -> np.ndarray:
        self._ensure_columns()
        return self._traj_ids  # type: ignore[return-value]

    @classmethod
    def from_arrays(
        cls,
        traj_offsets: Any,
        x: Any,
        y: Any,
        t_ns: Any,
        *,
        coord_mode: str | None = "wgs84",
        traj_ids: Any = None,
        crs: Any = None,
    ) -> "TrajectoryCollection":
        """Construct from validated CSR arrays `(traj_offsets, x, y, t_ns)`."""
        mode, resolved_crs = normalize_coord_mode(coord_mode, crs=crs)
        off_arr = ids_to_i64(traj_offsets, "traj_offsets")
        x_arr = floats_to_f64(x, "x")
        y_arr = floats_to_f64(y, "y")
        t_arr = timestamps_to_ns(t_ns)
        ids_arr = None if traj_ids is None else ids_to_i64(traj_ids, "traj_ids")
        buf = call_rust(
            TrajectoryBuffer,
            off_arr,
            x_arr,
            y_arr,
            t_arr,
            coord_mode=mode,
            traj_ids=ids_arr,
        )
        if ids_arr is None:
            ids_arr = np.arange(max(0, len(off_arr) - 1), dtype=np.int64)
        return cls(
            buf,
            traj_offsets=off_arr,
            x=x_arr,
            y=y_arr,
            t_ns=t_arr,
            traj_ids=ids_arr,
            coord_mode=mode,
            crs=resolved_crs,
        )

    @classmethod
    def from_rows(
        cls,
        row_traj_ids: Any,
        x: Any,
        y: Any,
        t_ns: Any,
        *,
        coord_mode: str | None = "wgs84",
        sort_rows: bool = True,
        crs: Any = None,
    ) -> "TrajectoryCollection":
        """Construct from row-wise `(traj_id, x, y, t)` columns."""
        mode, resolved_crs = normalize_coord_mode(coord_mode, crs=crs)
        rid = ids_to_i64(row_traj_ids, "row_traj_ids")
        x_arr = floats_to_f64(x, "x")
        y_arr = floats_to_f64(y, "y")
        t_arr = timestamps_to_ns(t_ns)
        off_arr, sx, sy, st, tid_arr = rows_to_csr(rid, x_arr, y_arr, t_arr, sort_rows=sort_rows)
        return cls.from_arrays(
            off_arr,
            sx,
            sy,
            st,
            coord_mode=mode,
            traj_ids=tid_arr,
            crs=resolved_crs,
        )

    @classmethod
    def from_dataframe(
        cls,
        df: Any,
        traj_id_col: str = "traj_id",
        x_col: str = "lon",
        y_col: str = "lat",
        t_col: str | None = "t",
        coord_mode: str | None = "wgs84",
        *,
        sort_rows: bool = True,
        crs: Any = None,
    ) -> "TrajectoryCollection":
        """Construct from a Pandas `DataFrame` (reading timestamps from `t_col` or `DatetimeIndex`)."""
        import pandas as pd

        if t_col is not None and t_col in df.columns:
            t_raw = df[t_col]
        elif isinstance(df.index, pd.DatetimeIndex):
            t_raw = df.index
        else:
            raise MobilityError(
                ErrorCode.InvalidParameter,
                f"timestamp column {t_col!r} not found in DataFrame and index is not a DatetimeIndex",
            )
        return cls.from_rows(
            df[traj_id_col],
            df[x_col],
            df[y_col],
            t_raw,
            coord_mode=coord_mode,
            sort_rows=sort_rows,
            crs=crs,
        )

    @classmethod
    def from_geodataframe(
        cls,
        gdf: Any,
        traj_id_col: str = "traj_id",
        t_col: str | None = None,
        coord_mode: str | None = None,
        *,
        sort_rows: bool = True,
    ) -> "TrajectoryCollection":
        """Construct from a GeoPandas `GeoDataFrame` of Point geometries."""
        import pandas as pd

        crs = getattr(gdf, "crs", None)
        mode, resolved_crs = normalize_coord_mode(coord_mode, crs=crs)

        geom = gdf.geometry
        if len(geom) > 0 and (geom.isna().any() or geom.is_empty.any()):
            raise MobilityError(
                ErrorCode.NonFiniteCoordinate,
                "GeoDataFrame geometry column contains null or EMPTY Point geometries",
            )

        if t_col is not None and t_col in gdf.columns:
            t_raw = gdf[t_col]
        elif isinstance(gdf.index, pd.DatetimeIndex):
            t_raw = gdf.index
        else:
            for candidate in ("t", "tracked_at", "datetime", "timestamp"):
                if candidate in gdf.columns:
                    t_raw = gdf[candidate]
                    break
            else:
                raise MobilityError(
                    ErrorCode.InvalidParameter,
                    "could not locate timestamp column or DatetimeIndex on GeoDataFrame",
                )

        return cls.from_rows(
            gdf[traj_id_col],
            geom.x,
            geom.y,
            t_raw,
            coord_mode=mode,
            sort_rows=sort_rows,
            crs=resolved_crs,
        )

    @classmethod
    def from_movingpandas(
        cls,
        mpd_obj: Any,
        coord_mode: str | None = None,
    ) -> "TrajectoryCollection":
        """Construct from a `movingpandas.Trajectory` or `movingpandas.TrajectoryCollection`."""
        trajectories = getattr(mpd_obj, "trajectories", [mpd_obj])
        crs = getattr(mpd_obj, "crs", None)
        if crs is None and trajectories:
            crs = getattr(trajectories[0], "crs", None)
        mode, resolved_crs = normalize_coord_mode(coord_mode, crs=crs)

        if not trajectories:
            return cls.from_arrays([0], [], [], [], coord_mode=mode, traj_ids=[], crs=resolved_crs)

        offsets = [0]
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        ts: list[np.ndarray] = []
        tids: list[int] = []
        for idx, tr in enumerate(trajectories):
            gdf = tr.df
            geom = gdf.geometry
            gx = floats_to_f64(geom.x, "geometry.x")
            gy = floats_to_f64(geom.y, "geometry.y")
            gt = timestamps_to_ns(gdf.index)
            xs.append(gx)
            ys.append(gy)
            ts.append(gt)
            offsets.append(offsets[-1] + len(gx))
            try:
                tids.append(int(tr.id))
            except (TypeError, ValueError):
                tids.append(idx)

        return cls.from_arrays(
            np.asarray(offsets, dtype=np.int64),
            np.concatenate(xs) if xs else np.empty(0, dtype=np.float64),
            np.concatenate(ys) if ys else np.empty(0, dtype=np.float64),
            np.concatenate(ts) if ts else np.empty(0, dtype=np.int64),
            coord_mode=mode,
            traj_ids=np.asarray(tids, dtype=np.int64),
            crs=resolved_crs,
        )

    @classmethod
    def from_arrow(
        cls,
        table: Any,
        traj_id_col: str = "traj_id",
        x_col: str = "lon",
        y_col: str = "lat",
        t_col: str = "t",
        coord_mode: str | None = "wgs84",
        *,
        sort_rows: bool = True,
        crs: Any = None,
    ) -> "TrajectoryCollection":
        """Construct from a `pyarrow.Table` or Arrow PyCapsule stream object (`__arrow_c_stream__`)."""
        import pyarrow as pa

        pa_table = pa.table(table) if not isinstance(table, pa.Table) else table
        if pa_table.column(traj_id_col).null_count > 0:
            raise MobilityError(ErrorCode.InvalidParameter, f"{traj_id_col} contains Arrow nulls")
        if pa_table.column(t_col).null_count > 0:
            raise MobilityError(ErrorCode.InvalidParameter, f"{t_col} contains Arrow nulls")
        if pa_table.column(x_col).null_count > 0 or pa_table.column(y_col).null_count > 0:
            raise MobilityError(ErrorCode.NonFiniteCoordinate, "coordinate columns contain Arrow nulls")

        t_chunked = pa_table.column(t_col)
        if pa.types.is_timestamp(t_chunked.type):
            t_ns = pa.compute.cast(t_chunked, pa.timestamp("ns")).combine_chunks().view(pa.int64()).to_numpy()
        else:
            t_ns = t_chunked.to_numpy(zero_copy_only=False)

        return cls.from_rows(
            pa_table.column(traj_id_col).to_numpy(zero_copy_only=False),
            pa_table.column(x_col).to_numpy(zero_copy_only=False),
            pa_table.column(y_col).to_numpy(zero_copy_only=False),
            t_ns,
            coord_mode=coord_mode,
            sort_rows=sort_rows,
            crs=crs,
        )

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Export segmented CSR and row-expanded NumPy arrays."""
        self._ensure_columns()
        return {
            "traj_offsets": self._traj_offsets.copy(),  # type: ignore[union-attr]
            "traj_ids": self._traj_ids.copy(),  # type: ignore[union-attr]
            "row_traj_ids": csr_row_traj_ids(self._traj_offsets, self._traj_ids),  # type: ignore[arg-type]
            "x": self._x.copy(),  # type: ignore[union-attr]
            "y": self._y.copy(),  # type: ignore[union-attr]
            "t_ns": self._t_ns.copy(),  # type: ignore[union-attr]
        }

    def to_dataframe(
        self,
        *,
        traj_id_col: str = "traj_id",
        x_col: str = "lon",
        y_col: str = "lat",
        t_col: str = "t",
        include_kinematics: bool = False,
        prefer_gpu: bool = True,
    ) -> Any:
        """Export points as a `pandas.DataFrame`."""
        import pandas as pd

        self._ensure_columns()
        data: dict[str, Any] = {
            traj_id_col: csr_row_traj_ids(self._traj_offsets, self._traj_ids),  # type: ignore[arg-type]
            x_col: self._x.copy(),  # type: ignore[union-attr]
            y_col: self._y.copy(),  # type: ignore[union-attr]
            t_col: ns_to_datetime_series(self._t_ns),  # type: ignore[arg-type]
        }
        if include_kinematics:
            kin = self.kinematics(prefer_gpu=prefer_gpu)
            data["step_dist_m"] = kin["step_dist_m"]
            data["dt_s"] = kin["dt_s"]
            data["speed_mps"] = kin["speed_mps"]
            data["accel_mps2"] = kin["accel_mps2"]
            data["bearing_deg"] = kin["bearing_deg"]
        return pd.DataFrame(data)

    to_DataFrame = to_dataframe

    def to_geodataframe(
        self,
        *,
        traj_id_col: str = "traj_id",
        t_col: str = "t",
        crs: Any = None,
        include_kinematics: bool = False,
        movingpandas_columns: bool = False,
        prefer_gpu: bool = True,
    ) -> Any:
        """Export points as a `geopandas.GeoDataFrame`."""
        import geopandas as gpd

        self._ensure_columns()
        out_crs = self._crs if crs is None else crs
        data: dict[str, Any] = {
            traj_id_col: csr_row_traj_ids(self._traj_offsets, self._traj_ids),  # type: ignore[arg-type]
            t_col: ns_to_datetime_series(self._t_ns),  # type: ignore[arg-type]
        }
        if include_kinematics or movingpandas_columns:
            kin = self.kinematics(prefer_gpu=prefer_gpu)
            if movingpandas_columns:
                data["distance"] = kin["step_dist_m"]
                data["speed"] = kin["speed_mps"]
                data["acceleration"] = kin["accel_mps2"]
                data["direction"] = kin["bearing_deg"]
            else:
                data["step_dist_m"] = kin["step_dist_m"]
                data["dt_s"] = kin["dt_s"]
                data["speed_mps"] = kin["speed_mps"]
                data["accel_mps2"] = kin["accel_mps2"]
                data["bearing_deg"] = kin["bearing_deg"]
        return gpd.GeoDataFrame(
            data,
            geometry=gpd.points_from_xy(self._x, self._y),  # type: ignore[arg-type]
            crs=out_crs,
        )

    to_point_gdf = to_geodataframe

    def to_traj_gdf(
        self,
        *,
        traj_id_col: str = "traj_id",
        crs: Any = None,
        prefer_gpu: bool = True,
    ) -> Any:
        """Export one `LineString` summary row per trajectory containing at least 2 points."""
        import geopandas as gpd
        import pandas as pd
        from shapely.geometry import LineString

        self._ensure_columns()
        out_crs = self._crs if crs is None else crs
        kin = self.kinematics(prefer_gpu=prefer_gpu)
        rows = []
        geoms = []
        assert self._traj_offsets is not None and self._traj_ids is not None
        assert self._x is not None and self._y is not None and self._t_ns is not None

        for i in range(self.num_trajectories):
            s = int(self._traj_offsets[i])
            e = int(self._traj_offsets[i + 1])
            if e - s < 2:
                continue
            rows.append(
                {
                    traj_id_col: int(self._traj_ids[i]),
                    "start_t": pd.Timestamp(int(self._t_ns[s]), unit="ns"),
                    "end_t": pd.Timestamp(int(self._t_ns[e - 1]), unit="ns"),
                    "point_count": e - s,
                    "length_m": float(kin["total_length_m"][i]),
                    "duration_s": float(kin["duration_s"][i]),
                }
            )
            geoms.append(LineString(np.column_stack((self._x[s:e], self._y[s:e]))))

        if not rows:
            return gpd.GeoDataFrame(
                {
                    traj_id_col: pd.Series(dtype=np.int64),
                    "start_t": pd.Series(dtype="datetime64[ns]"),
                    "end_t": pd.Series(dtype="datetime64[ns]"),
                    "point_count": pd.Series(dtype=np.int64),
                    "length_m": pd.Series(dtype=np.float64),
                    "duration_s": pd.Series(dtype=np.float64),
                },
                geometry=gpd.GeoSeries([], crs=out_crs),
                crs=out_crs,
            )
        return gpd.GeoDataFrame(rows, geometry=geoms, crs=out_crs)

    def to_movingpandas(self, *, traj_id_col: str = "traj_id", t_col: str = "t", crs: Any = None) -> Any:
        """Convert to a `movingpandas.TrajectoryCollection` (trajectories with `>= 2` points)."""
        import movingpandas as mpd

        gdf = self.to_geodataframe(traj_id_col=traj_id_col, t_col=t_col, crs=crs)
        if len(gdf) == 0:
            return mpd.TrajectoryCollection([])
        counts = gdf.groupby(traj_id_col)[t_col].transform("count")
        valid = gdf[counts >= 2].set_index(t_col)
        if len(valid) == 0:
            return mpd.TrajectoryCollection([])
        return mpd.TrajectoryCollection(valid, traj_id_col)

    def to_arrow(
        self,
        *,
        traj_id_col: str = "traj_id",
        x_col: str = "lon",
        y_col: str = "lat",
        t_col: str = "t",
        include_kinematics: bool = False,
        prefer_gpu: bool = True,
    ) -> Any:
        """Export points as a `pyarrow.Table` with nanosecond timestamp type."""
        import pyarrow as pa

        self._ensure_columns()
        arrays = [
            pa.array(csr_row_traj_ids(self._traj_offsets, self._traj_ids), type=pa.int64()),  # type: ignore[arg-type]
            pa.array(self._x, type=pa.float64()),
            pa.array(self._y, type=pa.float64()),
            pa.array(self._t_ns, type=pa.timestamp("ns")),
        ]
        names = [traj_id_col, x_col, y_col, t_col]
        if include_kinematics:
            kin = self.kinematics(prefer_gpu=prefer_gpu)
            for col in ("step_dist_m", "dt_s", "speed_mps", "accel_mps2", "bearing_deg"):
                arrays.append(pa.array(kin[col], type=pa.float64()))
                names.append(col)
        return pa.Table.from_arrays(arrays, names=names)

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        return self.to_arrow().__arrow_c_stream__(requested_schema)

    def split_by_observation_gap(
        self,
        gap_seconds: float | int | _dt.timedelta | Any,
        min_points: int = 2,
    ) -> "TrajectoryCollection":
        """Split trajectories where consecutive timestamps exceed `gap_seconds`."""
        max_gap_ns = duration_to_ns(gap_seconds)
        min_pts = int(min_points)
        if min_pts < 0:
            raise MobilityError(ErrorCode.InvalidParameter, f"min_points must be >= 0, got {min_points}")
        split_buf = call_rust(self.buffer.split_by_observation_gap, max_gap_ns, min_points=min_pts)
        return TrajectoryCollection(
            split_buf,
            traj_offsets=np.ascontiguousarray(split_buf.traj_offsets, dtype=np.int64),
            x=np.ascontiguousarray(split_buf.x, dtype=np.float64),
            y=np.ascontiguousarray(split_buf.y, dtype=np.float64),
            t_ns=np.ascontiguousarray(split_buf.t_ns, dtype=np.int64),
            traj_ids=np.ascontiguousarray(split_buf.traj_ids, dtype=np.int64),
            coord_mode=self._coord_mode,
            crs=self._crs,
        )

    def simplify(
        self,
        tolerance_m: float,
        method: str = "douglas_peucker",
        *,
        prefer_gpu: bool = True,
    ) -> tuple["TrajectoryCollection", np.ndarray]:
        """Simplify trajectories (`'douglas_peucker'` or `'tdtr'`), returning `(collection, kept_mask)`."""
        simplified_buf, mask_list = call_rust(
            self.buffer.simplify, float(tolerance_m), method=method, prefer_gpu=bool(prefer_gpu)
        )
        mask = np.asarray(mask_list, dtype=bool)
        if self._traj_offsets is None or self._x is None or self._y is None or self._t_ns is None or self._traj_ids is None:
            return (
                TrajectoryCollection(
                    simplified_buf,
                    traj_offsets=np.ascontiguousarray(simplified_buf.traj_offsets, dtype=np.int64),
                    x=np.ascontiguousarray(simplified_buf.x, dtype=np.float64),
                    y=np.ascontiguousarray(simplified_buf.y, dtype=np.float64),
                    t_ns=np.ascontiguousarray(simplified_buf.t_ns, dtype=np.int64),
                    traj_ids=np.ascontiguousarray(simplified_buf.traj_ids, dtype=np.int64),
                    coord_mode=self._coord_mode,
                    crs=self._crs,
                ),
                mask,
            )

        csum = np.empty(len(mask) + 1, dtype=np.int64)
        csum[0] = 0
        np.cumsum(mask, dtype=np.int64, out=csum[1:])
        new_offsets = csum[self._traj_offsets]
        return (
            TrajectoryCollection(
                simplified_buf,
                traj_offsets=new_offsets,
                x=self._x[mask],
                y=self._y[mask],
                t_ns=self._t_ns[mask],
                traj_ids=self._traj_ids.copy(),
                coord_mode=self._coord_mode,
                crs=self._crs,
            ),
            mask,
        )

    def generalize(
        self,
        tolerance_m: float,
        method: str = "douglas_peucker",
        *,
        prefer_gpu: bool = True,
    ) -> "TrajectoryCollection":
        """Generalize trajectories and return the simplified `TrajectoryCollection`."""
        simplified, _ = self.simplify(tolerance_m, method=method, prefer_gpu=prefer_gpu)
        return simplified

    def douglas_peucker(
        self,
        tolerance_m: float,
        *,
        prefer_gpu: bool = True,
    ) -> tuple["TrajectoryCollection", np.ndarray]:
        """Simplify with Douglas-Peucker perpendicular tolerance in metres."""
        return self.simplify(tolerance_m, method="douglas_peucker", prefer_gpu=prefer_gpu)

    def top_down_time_ratio(
        self,
        tolerance_m: float,
        *,
        prefer_gpu: bool = True,
    ) -> tuple["TrajectoryCollection", np.ndarray]:
        """Simplify with Top-Down Time-Ratio synchronous distance tolerance in metres."""
        return self.simplify(tolerance_m, method="tdtr", prefer_gpu=prefer_gpu)

    def kinematics(self, prefer_gpu: bool = True) -> dict[str, np.ndarray]:
        """Compute point-wise kinematics and per-trajectory length/duration."""
        step_d, dt_s, speed, accel, bearing, tot_len, dur = call_rust(
            self.buffer.kinematics, prefer_gpu=bool(prefer_gpu)
        )
        return {
            "step_dist_m": np.asarray(step_d, dtype=np.float64),
            "dt_s": np.asarray(dt_s, dtype=np.float64),
            "speed_mps": np.asarray(speed, dtype=np.float64),
            "accel_mps2": np.asarray(accel, dtype=np.float64),
            "bearing_deg": np.asarray(bearing, dtype=np.float64),
            "total_length_m": np.asarray(tot_len, dtype=np.float64),
            "duration_s": np.asarray(dur, dtype=np.float64),
        }

    def map_match(
        self,
        num_nodes: int,
        edges: Any,
        *,
        sigma_z_m: float = 4.07,
        beta_m: float = 5.0,
        search_radius_m: float = 50.0,
        max_candidates: int = 8,
        max_detour_m: float = 500.0,
        prefer_gpu: bool = True,
        use_spatial_grid: bool = True,
    ) -> dict[str, np.ndarray]:
        """Map-match trajectories onto directed `(u, v, x1, y1, x2, y2)` road segments via Viterbi HMM."""
        n_nodes = int(num_nodes)
        k_cands = int(max_candidates)
        if n_nodes < 0:
            raise MobilityError(ErrorCode.InvalidParameter, f"num_nodes must be >= 0, got {num_nodes}")
        if k_cands < 0:
            raise MobilityError(ErrorCode.InvalidParameter, f"max_candidates must be >= 1, got {max_candidates}")
        edge_list = [(int(u), int(v), float(x1), float(y1), float(x2), float(y2)) for (u, v, x1, y1, x2, y2) in edges]
        matched_edges, sx, sy, log_lik, broken = call_rust(
            self.buffer.map_match,
            n_nodes,
            edge_list,
            sigma_z_m=float(sigma_z_m),
            beta_m=float(beta_m),
            search_radius_m=float(search_radius_m),
            max_candidates=k_cands,
            max_detour_m=float(max_detour_m),
            prefer_gpu=bool(prefer_gpu),
            use_spatial_grid=bool(use_spatial_grid),
        )
        return {
            "traj_offsets": self.traj_offsets.copy(),
            "matched_edge_ids": np.asarray(matched_edges, dtype=np.int64),
            "snapped_x": np.asarray(sx, dtype=np.float64),
            "snapped_y": np.asarray(sy, dtype=np.float64),
            "log_likelihood": np.asarray(log_lik, dtype=np.float64),
            "broken_transitions": np.asarray(broken, dtype=np.uint32),
        }

    def clean_speed_outliers(
        self,
        max_speed_mps: float,
        *,
        prefer_gpu: bool = True,
    ) -> tuple["TrajectoryCollection", np.ndarray]:
        """Drop physically implausible GPS speed-teleport spikes (`> max_speed_mps`), returning `(collection, kept_mask)`."""
        cleaned_buf, mask_list = call_rust(
            self.buffer.clean_speed_outliers, float(max_speed_mps), prefer_gpu=bool(prefer_gpu)
        )
        mask = np.asarray(mask_list, dtype=bool)
        return (
            TrajectoryCollection(
                cleaned_buf,
                traj_offsets=np.ascontiguousarray(cleaned_buf.traj_offsets, dtype=np.int64),
                x=np.ascontiguousarray(cleaned_buf.x, dtype=np.float64),
                y=np.ascontiguousarray(cleaned_buf.y, dtype=np.float64),
                t_ns=np.ascontiguousarray(cleaned_buf.t_ns, dtype=np.int64),
                traj_ids=np.ascontiguousarray(cleaned_buf.traj_ids, dtype=np.int64),
                coord_mode=self._coord_mode,
                crs=self._crs,
            ),
            mask,
        )

    def smooth_kalman_rts(
        self,
        measurement_sigma_m: float = 5.0,
        process_accel_sigma_mps2: float = 1.0,
        *,
        prefer_gpu: bool = True,
    ) -> "TrajectoryCollection":
        """Smooth noisy GPS trajectories via constant-velocity Kalman Filter + Rauch-Tung-Striebel backward pass."""
        smoothed_buf = call_rust(
            self.buffer.smooth_kalman_rts,
            measurement_sigma_m=float(measurement_sigma_m),
            process_accel_sigma_mps2=float(process_accel_sigma_mps2),
            prefer_gpu=bool(prefer_gpu),
        )
        return TrajectoryCollection(
            smoothed_buf,
            traj_offsets=np.ascontiguousarray(smoothed_buf.traj_offsets, dtype=np.int64),
            x=np.ascontiguousarray(smoothed_buf.x, dtype=np.float64),
            y=np.ascontiguousarray(smoothed_buf.y, dtype=np.float64),
            t_ns=np.ascontiguousarray(smoothed_buf.t_ns, dtype=np.int64),
            traj_ids=np.ascontiguousarray(smoothed_buf.traj_ids, dtype=np.int64),
            coord_mode=self._coord_mode,
            crs=self._crs,
        )

    def ptrail_features(self, *, prefer_gpu: bool = True) -> dict[str, np.ndarray]:
        """Compute PTRAIL `jerk_mps3`, `turn_angle_deg`, `bearing_rate_dps`, and `straightness_index`."""
        jerk, turn, brate, straight = call_rust(self.buffer.ptrail_features, prefer_gpu=bool(prefer_gpu))
        return {
            "jerk_mps3": np.asarray(jerk, dtype=np.float64),
            "turn_angle_deg": np.asarray(turn, dtype=np.float64),
            "bearing_rate_dps": np.asarray(brate, dtype=np.float64),
            "straightness_index": np.asarray(straight, dtype=np.float64),
        }


class TrajDataFrame:
    """scikit-mobility and Trackintel compatible wrapper over `TrajectoryBuffer`."""

    def __init__(
        self,
        data: Any,
        *,
        user_id: str = "uid",
        longitude: str = "lng",
        latitude: str = "lat",
        datetime: str = "datetime",
        coord_mode: str | None = "wgs84",
        crs: Any = None,
        traj_offsets: np.ndarray | None = None,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
        t_ns: np.ndarray | None = None,
        traj_ids: np.ndarray | None = None,
    ):
        if isinstance(data, TrajectoryBuffer):
            self._tc = TrajectoryCollection(
                data,
                traj_offsets=traj_offsets,
                x=x,
                y=y,
                t_ns=t_ns,
                traj_ids=traj_ids,
                coord_mode="wgs84" if coord_mode is None else coord_mode,
                crs=crs,
            )
        elif isinstance(data, TrajectoryCollection):
            self._tc = data
        elif hasattr(data, "geometry"):
            uid_col = user_id if user_id in data.columns else "user_id"
            dt_col = datetime if datetime in data.columns else None
            self._tc = TrajectoryCollection.from_geodataframe(
                data, traj_id_col=uid_col, t_col=dt_col, coord_mode=coord_mode
            )
        elif hasattr(data, "columns"):
            self._tc = TrajectoryCollection.from_dataframe(
                data,
                traj_id_col=user_id,
                x_col=longitude,
                y_col=latitude,
                t_col=datetime,
                coord_mode=coord_mode,
                crs=crs,
            )
        elif hasattr(data, "__arrow_c_stream__"):
            self._tc = TrajectoryCollection.from_arrow(
                data,
                traj_id_col=user_id,
                x_col=longitude,
                y_col=latitude,
                t_col=datetime,
                coord_mode=coord_mode,
                crs=crs,
            )
        else:
            raise MobilityError(
                ErrorCode.InvalidParameter,
                f"unsupported data type for TrajDataFrame: {type(data).__name__}",
            )

    @property
    def buffer(self) -> TrajectoryBuffer:
        return self._tc.buffer

    @property
    def num_trajectories(self) -> int:
        return self._tc.num_trajectories

    @property
    def num_points(self) -> int:
        return self._tc.num_points

    @property
    def coord_mode(self) -> str:
        return self._tc.coord_mode

    @property
    def crs(self) -> Any:
        return self._tc.crs

    def __len__(self) -> int:
        return self._tc.num_points

    @classmethod
    def from_arrays(
        cls,
        traj_offsets: Any,
        x: Any,
        y: Any,
        t_ns: Any,
        *,
        coord_mode: str | None = "wgs84",
        traj_ids: Any = None,
        crs: Any = None,
    ) -> "TrajDataFrame":
        return cls(
            TrajectoryCollection.from_arrays(
                traj_offsets, x, y, t_ns, coord_mode=coord_mode, traj_ids=traj_ids, crs=crs
            )
        )

    @classmethod
    def from_dataframe(
        cls,
        df: Any,
        user_id_col: str = "uid",
        lon_col: str = "lng",
        lat_col: str = "lat",
        datetime_col: str = "datetime",
        coord_mode: str | None = "wgs84",
        *,
        sort_rows: bool = True,
        crs: Any = None,
    ) -> "TrajDataFrame":
        return cls(
            TrajectoryCollection.from_dataframe(
                df,
                traj_id_col=user_id_col,
                x_col=lon_col,
                y_col=lat_col,
                t_col=datetime_col,
                coord_mode=coord_mode,
                sort_rows=sort_rows,
                crs=crs,
            )
        )

    @classmethod
    def from_geodataframe(
        cls,
        gdf: Any,
        user_id_col: str = "user_id",
        datetime_col: str | None = "tracked_at",
        coord_mode: str | None = None,
        *,
        sort_rows: bool = True,
    ) -> "TrajDataFrame":
        return cls(
            TrajectoryCollection.from_geodataframe(
                gdf,
                traj_id_col=user_id_col,
                t_col=datetime_col,
                coord_mode=coord_mode,
                sort_rows=sort_rows,
            )
        )

    @classmethod
    def from_positionfixes(cls, pfs: Any, coord_mode: str | None = None) -> "TrajDataFrame":
        """Construct from a `trackintel.Positionfixes` GeoDataFrame."""
        return cls.from_geodataframe(pfs, user_id_col="user_id", datetime_col="tracked_at", coord_mode=coord_mode)

    @classmethod
    def from_arrow(
        cls,
        table: Any,
        user_id_col: str = "uid",
        lon_col: str = "lng",
        lat_col: str = "lat",
        datetime_col: str = "datetime",
        coord_mode: str | None = "wgs84",
        *,
        sort_rows: bool = True,
        crs: Any = None,
    ) -> "TrajDataFrame":
        return cls(
            TrajectoryCollection.from_arrow(
                table,
                traj_id_col=user_id_col,
                x_col=lon_col,
                y_col=lat_col,
                t_col=datetime_col,
                coord_mode=coord_mode,
                sort_rows=sort_rows,
                crs=crs,
            )
        )

    def to_trajectory_collection(self) -> TrajectoryCollection:
        return self._tc

    def to_arrays(self) -> dict[str, np.ndarray]:
        return self._tc.to_arrays()

    def to_DataFrame(
        self,
        *,
        user_id_col: str = "uid",
        lon_col: str = "lng",
        lat_col: str = "lat",
        datetime_col: str = "datetime",
    ) -> Any:
        """Export to a `pandas.DataFrame` following `scikit-mobility` column naming."""
        return self._tc.to_dataframe(
            traj_id_col=user_id_col,
            x_col=lon_col,
            y_col=lat_col,
            t_col=datetime_col,
        )

    to_dataframe = to_DataFrame

    def to_geodataframe(
        self,
        *,
        user_id_col: str = "user_id",
        datetime_col: str = "tracked_at",
        crs: Any = None,
        utc: bool = False,
    ) -> Any:
        """Export to a `geopandas.GeoDataFrame`."""
        gdf = self._tc.to_geodataframe(traj_id_col=user_id_col, t_col=datetime_col, crs=crs)
        if utc:
            gdf[datetime_col] = gdf[datetime_col].dt.tz_localize("UTC")
        return gdf

    def to_positionfixes(self, *, crs: Any = "EPSG:4326") -> Any:
        """Export as a validated `trackintel.Positionfixes` GeoDataFrame."""
        import geopandas as gpd
        import trackintel as ti

        gdf = gpd.GeoDataFrame(
            {
                "user_id": csr_row_traj_ids(self._tc.traj_offsets, self._tc.traj_ids),
                "tracked_at": ns_to_datetime_series(self._tc.t_ns, utc=True),
            },
            geometry=gpd.points_from_xy(self._tc.x, self._tc.y),
            crs=crs,
        )
        gdf.index.name = "id"
        return ti.Positionfixes(gdf)

    def to_arrow(
        self,
        *,
        user_id_col: str = "uid",
        lon_col: str = "lng",
        lat_col: str = "lat",
        datetime_col: str = "datetime",
    ) -> Any:
        return self._tc.to_arrow(
            traj_id_col=user_id_col,
            x_col=lon_col,
            y_col=lat_col,
            t_col=datetime_col,
        )

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        return self.to_arrow().__arrow_c_stream__(requested_schema)

    def radius_of_gyration(
        self,
        prefer_gpu: bool = True,
        *,
        unit: str = "m",
        as_dataframe: bool = False,
    ) -> Any:
        """Compute RMS radius of gyration per user in metres (`unit='m'`) or kilometres (`unit='km'`)."""
        import pandas as pd

        if unit not in ("m", "km"):
            raise MobilityError(ErrorCode.InvalidParameter, f"unit must be 'm' or 'km', got {unit!r}")
        rg_m = call_rust(self.buffer.radius_of_gyration, prefer_gpu=bool(prefer_gpu))
        scale = 1.0 if unit == "m" else 1e-3
        vals = [v * scale for v in rg_m]
        if not as_dataframe:
            return vals
        uids = self._tc.traj_ids
        return pd.DataFrame({"uid": uids, "radius_of_gyration": np.asarray(vals, dtype=np.float64)})

    def stay_locations(
        self,
        spatial_radius_m: float = 200.0,
        stop_seconds: float = 1200.0,
        include_last: bool = False,
        gap_threshold: float | _dt.timedelta | None = None,
        *,
        prefer_gpu: bool = True,
        as_dataframe: bool = False,
    ) -> Any:
        """Extract sliding-window stay locations (`stop_seconds` and optional `gap_threshold` in seconds)."""
        import pandas as pd

        min_dur_ns = duration_to_ns(stop_seconds)
        max_gap_ns = None if gap_threshold is None else duration_to_ns(gap_threshold)
        sps = call_rust(
            self.buffer.detect_staypoints,
            float(spatial_radius_m),
            min_dur_ns,
            include_last=bool(include_last),
            prefer_gpu=bool(prefer_gpu),
            max_gap_ns=max_gap_ns,
        )
        if not as_dataframe:
            return sps
        if not sps:
            return pd.DataFrame(
                {
                    "uid": pd.Series(dtype=np.int64),
                    "lng": pd.Series(dtype=np.float64),
                    "lat": pd.Series(dtype=np.float64),
                    "datetime": pd.Series(dtype="datetime64[ns]"),
                    "leaving_datetime": pd.Series(dtype="datetime64[ns]"),
                    "point_count": pd.Series(dtype=np.int64),
                }
            )
        return pd.DataFrame(
            {
                "uid": [s[0] for s in sps],
                "lng": [s[1] for s in sps],
                "lat": [s[2] for s in sps],
                "datetime": pd.to_datetime([s[3] for s in sps], unit="ns"),
                "leaving_datetime": pd.to_datetime([s[4] for s in sps], unit="ns"),
                "point_count": [s[5] for s in sps],
            }
        )

    def generate_staypoints(
        self,
        dist_threshold: float = 100.0,
        time_threshold: float = 5.0,
        include_last: bool = False,
        gap_threshold: float | None = 15.0,
        *,
        crs: Any = None,
        prefer_gpu: bool = True,
    ) -> Any:
        """Extract Trackintel-compatible staypoints (`dist_threshold` in metres, `time_threshold` and `gap_threshold` in minutes)."""
        import geopandas as gpd
        import pandas as pd

        min_dur_ns = duration_to_ns(float(time_threshold) * 60.0)
        max_gap_ns = None if gap_threshold is None else duration_to_ns(float(gap_threshold) * 60.0)
        sps = call_rust(
            self.buffer.detect_staypoints,
            float(dist_threshold),
            min_dur_ns,
            include_last=bool(include_last),
            prefer_gpu=bool(prefer_gpu),
            max_gap_ns=max_gap_ns,
        )
        out_crs = self.crs if crs is None else crs
        if not sps:
            gdf = gpd.GeoDataFrame(
                {
                    "user_id": pd.Series(dtype=np.int64),
                    "started_at": pd.Series(dtype="datetime64[ns, UTC]"),
                    "finished_at": pd.Series(dtype="datetime64[ns, UTC]"),
                    "point_count": pd.Series(dtype=np.int64),
                    "geom": gpd.GeoSeries([], crs=out_crs),
                },
                geometry="geom",
                crs=out_crs,
            )
            gdf.index.name = "id"
            return gdf

        xs = np.fromiter((s[1] for s in sps), dtype=np.float64, count=len(sps))
        ys = np.fromiter((s[2] for s in sps), dtype=np.float64, count=len(sps))
        gdf = gpd.GeoDataFrame(
            {
                "user_id": np.fromiter((s[0] for s in sps), dtype=np.int64, count=len(sps)),
                "started_at": pd.to_datetime([s[3] for s in sps], unit="ns", utc=True),
                "finished_at": pd.to_datetime([s[4] for s in sps], unit="ns", utc=True),
                "point_count": np.fromiter((s[5] for s in sps), dtype=np.int64, count=len(sps)),
                "geom": gpd.points_from_xy(xs, ys, crs=out_crs),
            },
            geometry="geom",
            crs=out_crs,
        )
        gdf.index.name = "id"
        return gdf

    def map_match(
        self,
        num_nodes: int,
        edges: Any,
        *,
        sigma_z_m: float = 4.07,
        beta_m: float = 5.0,
        search_radius_m: float = 50.0,
        max_candidates: int = 8,
        max_detour_m: float = 500.0,
        prefer_gpu: bool = True,
        use_spatial_grid: bool = True,
    ) -> dict[str, np.ndarray]:
        """Map-match user trajectories onto directed road segments via Viterbi HMM."""
        return self._tc.map_match(
            num_nodes,
            edges,
            sigma_z_m=sigma_z_m,
            beta_m=beta_m,
            search_radius_m=search_radius_m,
            max_candidates=max_candidates,
            max_detour_m=max_detour_m,
            prefer_gpu=prefer_gpu,
            use_spatial_grid=use_spatial_grid,
        )

    def generate_triplegs(
        self,
        dist_threshold: float = 100.0,
        time_threshold: float = 5.0,
        include_last: bool = False,
        gap_threshold: float | None = 15.0,
        *,
        min_points: int = 2,
        crs: Any = None,
        prefer_gpu: bool = True,
    ) -> Any:
        """Extract Trackintel-compatible `Triplegs` (`LineString` movement segments outside stay-points)."""
        import geopandas as gpd
        import pandas as pd
        from shapely.geometry import LineString

        min_dur_ns = duration_to_ns(float(time_threshold) * 60.0)
        max_gap_ns = None if gap_threshold is None else duration_to_ns(float(gap_threshold) * 60.0)
        min_pts = int(min_points)
        if min_pts < 0:
            raise MobilityError(ErrorCode.InvalidParameter, f"min_points must be >= 0, got {min_points}")
        tlegs_buf = call_rust(
            self.buffer.generate_triplegs,
            float(dist_threshold),
            min_dur_ns,
            include_last=bool(include_last),
            max_gap_ns=max_gap_ns,
            min_points=min_pts,
            prefer_gpu=bool(prefer_gpu),
        )
        out_crs = self.crs if crs is None else crs
        offs = np.ascontiguousarray(tlegs_buf.traj_offsets, dtype=np.int64)
        xs = np.ascontiguousarray(tlegs_buf.x, dtype=np.float64)
        ys = np.ascontiguousarray(tlegs_buf.y, dtype=np.float64)
        ts = np.ascontiguousarray(tlegs_buf.t_ns, dtype=np.int64)
        num_tlegs = len(offs) - 1
        if num_tlegs <= 0:
            gdf = gpd.GeoDataFrame(
                {
                    "user_id": pd.Series(dtype=np.int64),
                    "started_at": pd.Series(dtype="datetime64[ns, UTC]"),
                    "finished_at": pd.Series(dtype="datetime64[ns, UTC]"),
                    "point_count": pd.Series(dtype=np.int64),
                    "geom": gpd.GeoSeries([], crs=out_crs),
                },
                geometry="geom",
                crs=out_crs,
            )
            gdf.index.name = "id"
            return gdf

        uids = np.ascontiguousarray(tlegs_buf.traj_ids, dtype=np.int64)
        starts_ns = [int(ts[offs[i]]) for i in range(num_tlegs)]
        ends_ns = [int(ts[offs[i + 1] - 1]) for i in range(num_tlegs)]
        pcounts = [int(offs[i + 1] - offs[i]) for i in range(num_tlegs)]
        geoms = [
            LineString(np.column_stack((xs[offs[i] : offs[i + 1]], ys[offs[i] : offs[i + 1]])))
            for i in range(num_tlegs)
        ]
        gdf = gpd.GeoDataFrame(
            {
                "user_id": uids,
                "started_at": pd.to_datetime(starts_ns, unit="ns", utc=True),
                "finished_at": pd.to_datetime(ends_ns, unit="ns", utc=True),
                "point_count": pcounts,
                "geom": geoms,
            },
            geometry="geom",
            crs=out_crs,
        )
        gdf.index.name = "id"
        return gdf

    def generate_locations(
        self,
        staypoints_gdf: Any = None,
        *,
        epsilon: float = 100.0,
        num_samples: int = 1,
        dist_threshold: float = 100.0,
        time_threshold: float = 5.0,
        include_last: bool = False,
        gap_threshold: float | None = 15.0,
        prefer_gpu: bool = True,
    ) -> tuple[Any, Any]:
        """Cluster stay-points into Trackintel `Locations` via GPU/CPU DBSCAN."""
        sp = (
            staypoints_gdf
            if staypoints_gdf is not None
            else self.generate_staypoints(
                dist_threshold=dist_threshold,
                time_threshold=time_threshold,
                include_last=include_last,
                gap_threshold=gap_threshold,
                prefer_gpu=prefer_gpu,
            )
        )
        return cluster_staypoints_dbscan(
            sp,
            epsilon_m=epsilon,
            min_samples=num_samples,
            coord_mode=self.coord_mode,
            crs=self.crs,
            prefer_gpu=prefer_gpu,
        )

    def generate_trips(
        self,
        staypoints_gdf: Any = None,
        *,
        activity_duration_minutes: float = 15.0,
        gap_threshold_minutes: float = 25.0,
        dist_threshold: float = 100.0,
        time_threshold: float = 5.0,
        include_last: bool = False,
    ) -> Any:
        """Group Trackintel stay-points into origin-destination `Trips` delimited by activity stops."""
        import pandas as pd

        sp = (
            staypoints_gdf
            if staypoints_gdf is not None
            else self.generate_staypoints(
                dist_threshold=dist_threshold,
                time_threshold=time_threshold,
                include_last=include_last,
            )
        )
        act_ns = duration_to_ns(float(activity_duration_minutes) * 60.0)
        gap_ns = duration_to_ns(float(gap_threshold_minutes) * 60.0)
        if len(sp) == 0:
            df = pd.DataFrame(
                {
                    "user_id": pd.Series(dtype=np.int64),
                    "origin_staypoint_id": pd.Series(dtype="Int64"),
                    "destination_staypoint_id": pd.Series(dtype="Int64"),
                    "started_at": pd.Series(dtype="datetime64[ns, UTC]"),
                    "finished_at": pd.Series(dtype="datetime64[ns, UTC]"),
                    "tripleg_count": pd.Series(dtype=np.int64),
                }
            )
            df.index.name = "id"
            return df

        uid_col = "user_id" if "user_id" in sp.columns else "uid"
        start_col = "started_at" if "started_at" in sp.columns else "datetime"
        end_col = "finished_at" if "finished_at" in sp.columns else "leaving_datetime"
        uids = ids_to_i64(sp[uid_col], uid_col)
        starts_ns = timestamps_to_ns(sp[start_col])
        ends_ns = timestamps_to_ns(sp[end_col])
        order = np.lexsort((np.arange(len(uids), dtype=np.int64), starts_ns, uids))
        raw_trips = call_rust(
            _rust_generate_trips_from_staypoints,
            np.ascontiguousarray(uids[order], dtype=np.int64),
            np.ascontiguousarray(starts_ns[order], dtype=np.int64),
            np.ascontiguousarray(ends_ns[order], dtype=np.int64),
            act_ns,
            gap_ns,
        )
        if not raw_trips:
            df = pd.DataFrame(
                {
                    "user_id": pd.Series(dtype=np.int64),
                    "origin_staypoint_id": pd.Series(dtype="Int64"),
                    "destination_staypoint_id": pd.Series(dtype="Int64"),
                    "started_at": pd.Series(dtype="datetime64[ns, UTC]"),
                    "finished_at": pd.Series(dtype="datetime64[ns, UTC]"),
                    "tripleg_count": pd.Series(dtype=np.int64),
                }
            )
            df.index.name = "id"
            return df

        sp_index = sp.index.to_numpy()[order]
        df = pd.DataFrame(
            {
                "user_id": [t[1] for t in raw_trips],
                "origin_staypoint_id": pd.Series(
                    [np.nan if t[2] < 0 else int(sp_index[t[2]]) for t in raw_trips], dtype="Int64"
                ),
                "destination_staypoint_id": pd.Series(
                    [np.nan if t[3] < 0 else int(sp_index[t[3]]) for t in raw_trips], dtype="Int64"
                ),
                "started_at": pd.to_datetime([t[4] for t in raw_trips], unit="ns", utc=True),
                "finished_at": pd.to_datetime([t[5] for t in raw_trips], unit="ns", utc=True),
                "tripleg_count": [t[6] for t in raw_trips],
            },
            index=pd.Index([t[0] for t in raw_trips], name="id"),
        )
        return df

    def clean_speed_outliers(
        self,
        max_speed_mps: float = 50.0,
        *,
        prefer_gpu: bool = True,
    ) -> "TrajDataFrame":
        """Filter GPS speed-teleport spikes (`> max_speed_mps`) and return the cleaned `TrajDataFrame`."""
        cleaned_tc, _ = self._tc.clean_speed_outliers(max_speed_mps, prefer_gpu=prefer_gpu)
        return TrajDataFrame(cleaned_tc)

    def smooth_kalman_rts(
        self,
        measurement_sigma_m: float = 5.0,
        process_accel_sigma_mps2: float = 1.0,
        *,
        prefer_gpu: bool = True,
    ) -> "TrajDataFrame":
        """Smooth noisy GPS coordinates via constant-velocity Kalman Filter + RTS backward smoother."""
        return TrajDataFrame(
            self._tc.smooth_kalman_rts(
                measurement_sigma_m=measurement_sigma_m,
                process_accel_sigma_mps2=process_accel_sigma_mps2,
                prefer_gpu=prefer_gpu,
            )
        )

    def ptrail_features(self, *, prefer_gpu: bool = True) -> dict[str, np.ndarray]:
        """Compute PTRAIL `jerk_mps3`, `turn_angle_deg`, `bearing_rate_dps`, and `straightness_index`."""
        return self._tc.ptrail_features(prefer_gpu=prefer_gpu)

    def jump_lengths_and_waiting_times(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(jump_lengths_m, waiting_times_s)` concatenated across consecutive trajectory steps."""
        jumps, waits = call_rust(self.buffer.jump_lengths_and_waiting_times)
        return np.asarray(jumps, dtype=np.float64), np.asarray(waits, dtype=np.float64)

    def jump_lengths(self, *, unit: str = "m") -> np.ndarray:
        """Return consecutive jump displacements across trajectories in `'m'` or `'km'`."""
        if unit not in ("m", "km"):
            raise MobilityError(ErrorCode.InvalidParameter, f"unit must be 'm' or 'km', got {unit!r}")
        jumps, _ = self.jump_lengths_and_waiting_times()
        return jumps if unit == "m" else jumps * 1e-3

    def waiting_times(self) -> np.ndarray:
        """Return consecutive inter-event waiting times in seconds across trajectories."""
        _, waits = self.jump_lengths_and_waiting_times()
        return waits

    def k_radius_of_gyration(
        self,
        k: int = 2,
        loc_ids: Any = None,
        *,
        decimals: int | None = None,
        unit: str = "m",
        prefer_gpu: bool = True,
        as_dataframe: bool = False,
    ) -> Any:
        """Compute $k$-radius of gyration per user in `'m'` or `'km'`."""
        import pandas as pd

        if unit not in ("m", "km"):
            raise MobilityError(ErrorCode.InvalidParameter, f"unit must be 'm' or 'km', got {unit!r}")
        k_val = int(k)
        if k_val < 1:
            raise MobilityError(ErrorCode.InvalidParameter, f"k must be >= 1, got {k}")
        _, lids = self._resolve_loc_ids(loc_ids, decimals=decimals)
        krg_m = call_rust(self.buffer.k_radius_of_gyration, lids, k=k_val, prefer_gpu=bool(prefer_gpu))
        scale = 1.0 if unit == "m" else 1e-3
        vals = [v * scale for v in krg_m]
        if not as_dataframe:
            return vals
        col = f"{k_val}k_radius_of_gyration"
        return pd.DataFrame({"uid": self._tc.traj_ids.copy(), col: np.asarray(vals, dtype=np.float64)})

    def home_location(
        self,
        start_night_hour: int = 22,
        end_night_hour: int = 6,
        loc_ids: Any = None,
        *,
        decimals: int | None = None,
        prefer_gpu: bool = True,
        as_dataframe: bool = False,
    ) -> Any:
        """Identify nighttime UTC `(loc_id, lng, lat)` home location per user."""
        import pandas as pd

        sh = int(start_night_hour)
        eh = int(end_night_hour)
        if not (0 <= sh < 24 and 0 <= eh < 24):
            raise MobilityError(ErrorCode.InvalidParameter, "start_night_hour and end_night_hour must be in 0..24")
        _, lids = self._resolve_loc_ids(loc_ids, decimals=decimals)
        homes = call_rust(
            self.buffer.home_locations,
            lids,
            start_night_hour=sh,
            end_night_hour=eh,
            prefer_gpu=bool(prefer_gpu),
        )
        if not as_dataframe:
            return homes
        return pd.DataFrame(
            {
                "uid": self._tc.traj_ids.copy(),
                "loc_id": [h[0] for h in homes],
                "lng": [h[1] for h in homes],
                "lat": [h[2] for h in homes],
            }
        )

    def max_distance_from_home(
        self,
        start_night_hour: int = 22,
        end_night_hour: int = 6,
        loc_ids: Any = None,
        *,
        decimals: int | None = None,
        unit: str = "m",
        prefer_gpu: bool = True,
        as_dataframe: bool = False,
    ) -> Any:
        """Compute maximum distance from nighttime home per user in `'m'` or `'km'`."""
        import pandas as pd

        if unit not in ("m", "km"):
            raise MobilityError(ErrorCode.InvalidParameter, f"unit must be 'm' or 'km', got {unit!r}")
        sh = int(start_night_hour)
        eh = int(end_night_hour)
        if not (0 <= sh < 24 and 0 <= eh < 24):
            raise MobilityError(ErrorCode.InvalidParameter, "start_night_hour and end_night_hour must be in 0..24")
        _, lids = self._resolve_loc_ids(loc_ids, decimals=decimals)
        dists_m = call_rust(
            self.buffer.max_distance_from_home,
            lids,
            start_night_hour=sh,
            end_night_hour=eh,
            prefer_gpu=bool(prefer_gpu),
        )
        scale = 1.0 if unit == "m" else 1e-3
        vals = [d * scale for d in dists_m]
        if not as_dataframe:
            return vals
        return pd.DataFrame(
            {"uid": self._tc.traj_ids.copy(), "max_distance_from_home": np.asarray(vals, dtype=np.float64)}
        )

    def _resolve_loc_ids(self, loc_ids: Any = None, *, decimals: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        offsets = self._tc.traj_offsets
        if loc_ids is not None:
            lids = ids_to_i64(loc_ids, "loc_ids")
        else:
            lids = encode_discrete_locations(self._tc.x, self._tc.y, decimals=decimals)
        return offsets, lids

    def location_entropies(
        self,
        loc_ids: Any = None,
        *,
        decimals: int | None = None,
        prefer_gpu: bool = True,
        as_dataframe: bool = False,
    ) -> Any:
        """Compute `(random_entropy, uncorrelated_entropy, real_entropy)` across trajectories."""
        import pandas as pd

        offsets, lids = self._resolve_loc_ids(loc_ids, decimals=decimals)
        rand_e, unc_e, real_e = compute_location_entropies(offsets, lids, prefer_gpu=prefer_gpu)
        if not as_dataframe:
            return rand_e, unc_e, real_e
        return pd.DataFrame(
            {
                "uid": self._tc.traj_ids.copy(),
                "random_entropy": np.asarray(rand_e, dtype=np.float64),
                "uncorrelated_entropy": np.asarray(unc_e, dtype=np.float64),
                "real_entropy": np.asarray(real_e, dtype=np.float64),
            }
        )

    def random_entropy(
        self,
        loc_ids: Any = None,
        *,
        decimals: int | None = None,
        prefer_gpu: bool = True,
        as_dataframe: bool = False,
    ) -> Any:
        """Compute random entropy `log2(N_distinct)` per user."""
        import pandas as pd

        rand_e, _, _ = self.location_entropies(loc_ids, decimals=decimals, prefer_gpu=prefer_gpu, as_dataframe=False)
        if not as_dataframe:
            return rand_e
        return pd.DataFrame({"uid": self._tc.traj_ids.copy(), "random_entropy": np.asarray(rand_e, dtype=np.float64)})

    def uncorrelated_entropy(
        self,
        loc_ids: Any = None,
        *,
        normalize: bool = False,
        decimals: int | None = None,
        prefer_gpu: bool = True,
        as_dataframe: bool = False,
    ) -> Any:
        """Compute Shannon temporal-uncorrelated entropy `-sum(p_i log2 p_i)` per user."""
        import pandas as pd

        rand_e, unc_e, _ = self.location_entropies(
            loc_ids, decimals=decimals, prefer_gpu=prefer_gpu, as_dataframe=False
        )
        if normalize:
            vals = [u / r if r > 0.0 else 0.0 for r, u in zip(rand_e, unc_e)]
            col = "norm_uncorrelated_entropy"
        else:
            vals = unc_e
            col = "uncorrelated_entropy"
        if not as_dataframe:
            return vals
        return pd.DataFrame({"uid": self._tc.traj_ids.copy(), col: np.asarray(vals, dtype=np.float64)})

    def real_entropy(
        self,
        loc_ids: Any = None,
        *,
        decimals: int | None = None,
        prefer_gpu: bool = True,
        as_dataframe: bool = False,
    ) -> Any:
        """Compute Lempel-Ziv real mobility entropy per user."""
        import pandas as pd

        _, _, real_e = self.location_entropies(loc_ids, decimals=decimals, prefer_gpu=prefer_gpu, as_dataframe=False)
        if not as_dataframe:
            return real_e
        return pd.DataFrame({"uid": self._tc.traj_ids.copy(), "real_entropy": np.asarray(real_e, dtype=np.float64)})
