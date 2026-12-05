# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zero-copy Arrow PyCapsule, Parquet metadata, and NumPy interchange helpers for `cugeo.mobility`."""

from __future__ import annotations

import datetime as _dt
import math
import os
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ._errors import ErrorCode, MobilityError

COORD_MODE_METADATA_KEY = b"cugeo.coord_mode"

_CANONICAL_MODES = {
    "planar": "planar",
    "planar_metres": "planar",
    "PlanarMetres": "planar",
    "wgs84": "wgs84",
    "sphere": "wgs84",
    "wgs84_sphere": "wgs84",
    "Wgs84Sphere": "wgs84",
    "ellipsoid": "wgs84_ellipsoid",
    "wgs84_ellipsoid": "wgs84_ellipsoid",
    "Wgs84Ellipsoid": "wgs84_ellipsoid",
}


def normalize_coord_mode(coord_mode: str) -> str:
    """Resolve `coord_mode` aliases to canonical `'planar'`, `'wgs84'`, or `'wgs84_ellipsoid'`."""
    if not isinstance(coord_mode, str) or coord_mode not in _CANONICAL_MODES:
        raise MobilityError(
            ErrorCode.InvalidParameter,
            f"coord_mode must be 'planar', 'wgs84', or 'wgs84_ellipsoid', got {coord_mode!r}",
        )
    return _CANONICAL_MODES[coord_mode]


def duration_to_ns(duration_seconds_or_td: float | int | _dt.timedelta | np.timedelta64) -> int:
    """Convert seconds (`float`/`int`), `datetime.timedelta`, or `np.timedelta64` into integer nanoseconds."""
    if isinstance(duration_seconds_or_td, bool):
        raise MobilityError(ErrorCode.InvalidParameter, "duration must be numeric or timedelta, not bool")
    if isinstance(duration_seconds_or_td, np.timedelta64):
        if np.isnat(duration_seconds_or_td):
            raise MobilityError(ErrorCode.NonPositiveThreshold, "duration cannot be NaT")
        return int(duration_seconds_or_td.astype("timedelta64[ns]").astype(np.int64))
    if isinstance(duration_seconds_or_td, _dt.timedelta):
        return (
            (duration_seconds_or_td.days * 86_400 + duration_seconds_or_td.seconds) * 1_000_000_000
            + duration_seconds_or_td.microseconds * 1_000
        )
    val = float(duration_seconds_or_td)
    if not math.isfinite(val):
        raise MobilityError(
            ErrorCode.NonPositiveThreshold,
            f"duration must be finite, got {duration_seconds_or_td!r}",
        )
    ns = int(round(val * 1_000_000_000.0))
    if ns == 0 and val < 0.0:
        return -1
    return ns


def timestamp_to_ns(value: int | float | _dt.datetime | np.datetime64) -> int:
    """Convert a scalar epoch-nanosecond integer, `datetime.datetime`, or `np.datetime64` into `int` nanoseconds."""
    if isinstance(value, bool):
        raise MobilityError(ErrorCode.InvalidParameter, "timestamp cannot be bool")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            raise MobilityError(ErrorCode.InvalidParameter, "timestamp cannot be NaT")
        return int(value.astype("datetime64[ns]").astype(np.int64))
    if isinstance(value, _dt.datetime):
        dt_utc = (
            value.astimezone(_dt.timezone.utc)
            if value.tzinfo is not None
            else value.replace(tzinfo=_dt.timezone.utc)
        )
        delta = dt_utc - _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc)
        return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000
    raise MobilityError(
        ErrorCode.InvalidParameter,
        f"unsupported timestamp type {type(value).__name__}; expected int, datetime, or np.datetime64",
    )


def _arrow_array_from_any(values: Any) -> pa.Array | pa.ChunkedArray | None:
    if isinstance(values, (pa.Array, pa.ChunkedArray)):
        return values
    if hasattr(values, "__arrow_c_array__") and not isinstance(values, (pa.Table, pa.RecordBatch)):
        return pa.array(values)
    return None


def timestamps_to_ns(values: Any) -> np.ndarray:
    """Convert 1D integer nanoseconds, Arrow timestamp arrays, `datetime64`, or `datetime` sequences to `int64` ns."""
    arrow_arr = _arrow_array_from_any(values)
    if arrow_arr is not None:
        if arrow_arr.null_count > 0:
            raise MobilityError(ErrorCode.InvalidParameter, "timestamp column contains null values")
        if pa.types.is_integer(arrow_arr.type):
            return np.ascontiguousarray(arrow_arr.cast(pa.int64()).to_numpy(zero_copy_only=False), dtype=np.int64)
        if pa.types.is_timestamp(arrow_arr.type):
            target = pa.timestamp("ns", tz="UTC") if arrow_arr.type.tz is not None else pa.timestamp("ns")
            ns_arr = arrow_arr.cast(target).cast(pa.int64())
            return np.ascontiguousarray(ns_arr.to_numpy(zero_copy_only=False), dtype=np.int64)
        raise MobilityError(
            ErrorCode.InvalidParameter,
            f"unsupported Arrow timestamp dtype {arrow_arr.type}; expected integer or timestamp",
        )

    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise MobilityError(ErrorCode.InvalidParameter, f"timestamps must be 1D, got {values.ndim}D")
        if np.issubdtype(values.dtype, np.integer):
            return np.ascontiguousarray(values, dtype=np.int64)
        if np.issubdtype(values.dtype, np.datetime64):
            if np.isnat(values).any():
                raise MobilityError(ErrorCode.InvalidParameter, "timestamp column contains NaT values")
            return np.ascontiguousarray(values.astype("datetime64[ns]").astype(np.int64), dtype=np.int64)

    seq = list(values)
    if not seq:
        return np.empty(0, dtype=np.int64)
    if any(v is None for v in seq):
        raise MobilityError(ErrorCode.InvalidParameter, "timestamp column contains null values")
    if isinstance(seq[0], (int, np.integer)) and not isinstance(seq[0], bool):
        return np.ascontiguousarray(np.asarray(seq, dtype=np.int64), dtype=np.int64)
    return np.ascontiguousarray([timestamp_to_ns(v) for v in seq], dtype=np.int64)


def floats_to_f64(values: Any, name: str) -> np.ndarray:
    """Convert 1D numeric sequences, NumPy arrays, or Arrow/Polars arrays to contiguous `float64`."""
    arrow_arr = _arrow_array_from_any(values)
    if arrow_arr is not None:
        if arrow_arr.null_count > 0:
            raise MobilityError(ErrorCode.InvalidParameter, f"{name} contains null values")
        return np.ascontiguousarray(arrow_arr.cast(pa.float64()).to_numpy(zero_copy_only=False), dtype=np.float64)
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise MobilityError(ErrorCode.InvalidParameter, f"{name} could not be converted to float64: {exc}") from exc
    if arr.ndim != 1:
        raise MobilityError(ErrorCode.InvalidParameter, f"{name} must be 1D, got {arr.ndim}D")
    return np.ascontiguousarray(arr, dtype=np.float64)


def ids_to_i64(values: Any, name: str = "traj_id") -> np.ndarray:
    """Convert 1D integer sequences, NumPy arrays, or Arrow/Polars arrays to contiguous `int64`."""
    arrow_arr = _arrow_array_from_any(values)
    if arrow_arr is not None:
        if arrow_arr.null_count > 0:
            raise MobilityError(ErrorCode.InvalidParameter, f"{name} contains null values")
        return np.ascontiguousarray(arrow_arr.cast(pa.int64()).to_numpy(zero_copy_only=False), dtype=np.int64)
    try:
        arr = np.asarray(values, dtype=np.int64)
    except (TypeError, ValueError) as exc:
        raise MobilityError(ErrorCode.InvalidParameter, f"{name} must be integer-convertible: {exc}") from exc
    if arr.ndim != 1:
        raise MobilityError(ErrorCode.InvalidParameter, f"{name} must be 1D, got {arr.ndim}D")
    return np.ascontiguousarray(arr, dtype=np.int64)


def capsule_to_table(capsule: Any) -> pa.Table:
    """Zero-copy import of a Rust `PyArrowTableWrapper` PyCapsule into a `pyarrow.Table`."""
    return pa.Table.from_batches([pa.record_batch(capsule)])


def as_arrow_table(data: Any) -> pa.Table:
    """Convert any Arrow PyCapsule producer (`pa.Table`, `pl.DataFrame`, `duckdb` relation, dict) to `pa.Table`."""
    if isinstance(data, pa.Table):
        return data
    if isinstance(data, pa.RecordBatch):
        return pa.Table.from_batches([data])
    if isinstance(data, dict):
        return pa.table(data)
    if hasattr(data, "__arrow_c_stream__") or hasattr(data, "__arrow_c_array__"):
        return pa.table(data)
    raise MobilityError(
        ErrorCode.InvalidParameter,
        f"expected Arrow-compatible table (PyArrow, Polars, DuckDB, or dict), got {type(data).__name__}",
    )


def read_parquet_coord_mode(path: str | os.PathLike[str]) -> str:
    """Read `cugeo.coord_mode` schema metadata from a Parquet header if present, defaulting to `'wgs84'`."""
    try:
        meta = pq.read_schema(os.fspath(path)).metadata
        if meta and COORD_MODE_METADATA_KEY in meta:
            return normalize_coord_mode(meta[COORD_MODE_METADATA_KEY].decode("utf-8"))
    except Exception:
        pass
    return "wgs84"


def encode_discrete_locations(
    x: np.ndarray,
    y: np.ndarray,
    *,
    decimals: int | None = None,
) -> np.ndarray:
    """Assign deterministic `int64` location IDs to distinct `(x, y)` coordinate pairs."""
    if len(x) == 0:
        return np.empty(0, dtype=np.int64)
    if decimals is not None:
        coords = np.column_stack((np.round(x, decimals), np.round(y, decimals)))
    else:
        coords = np.column_stack((x, y))
    _, inverse = np.unique(coords, axis=0, return_inverse=True)
    return np.ascontiguousarray(inverse, dtype=np.int64)
