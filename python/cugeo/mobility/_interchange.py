# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Columnar conversions between CSR trajectory arrays, NumPy, Pandas, GeoPandas, and PyArrow."""

from __future__ import annotations

import datetime as _dt
from typing import Any

import numpy as np

from ._errors import ErrorCode, MobilityError

_CANONICAL_MODES = {
    "planar": "planar",
    "wgs84": "wgs84",
    "sphere": "wgs84",
    "ellipsoid": "wgs84_ellipsoid",
    "wgs84_ellipsoid": "wgs84_ellipsoid",
}


def normalize_coord_mode(coord_mode: str | None, crs: Any = None) -> tuple[str, Any]:
    """Resolve `coord_mode` (`'planar'`, `'wgs84'`, `'wgs84_ellipsoid'`) and companion CRS metadata."""
    if coord_mode is not None:
        if coord_mode not in _CANONICAL_MODES:
            raise MobilityError(
                ErrorCode.InvalidParameter,
                f"coord_mode must be 'planar', 'wgs84', or 'wgs84_ellipsoid', got {coord_mode!r}",
            )
        mode = _CANONICAL_MODES[coord_mode]
        if crs is None and mode in ("wgs84", "wgs84_ellipsoid"):
            crs = "EPSG:4326"
        return mode, crs

    if crs is not None:
        from pyproj import CRS

        parsed = CRS.from_user_input(crs)
        mode = "wgs84" if parsed.is_geographic else "planar"
        return mode, parsed

    return "wgs84", "EPSG:4326"


def duration_to_ns(duration_seconds_or_td: float | int | _dt.timedelta | Any) -> int:
    """Convert seconds (`float`/`int`), `datetime.timedelta`, or `pandas.Timedelta` into integer nanoseconds."""
    import pandas as pd

    if isinstance(duration_seconds_or_td, pd.Timedelta):
        return int(duration_seconds_or_td.as_unit("ns").value)
    if isinstance(duration_seconds_or_td, np.timedelta64):
        return int(duration_seconds_or_td.astype("timedelta64[ns]").astype(np.int64))
    if isinstance(duration_seconds_or_td, _dt.timedelta):
        return (
            (duration_seconds_or_td.days * 86_400 + duration_seconds_or_td.seconds) * 1_000_000_000
            + duration_seconds_or_td.microseconds * 1_000
        )
    val = float(duration_seconds_or_td)
    if not np.isfinite(val):
        raise MobilityError(ErrorCode.NonPositiveThreshold, f"duration must be finite, got {duration_seconds_or_td!r}")
    ns = int(round(val * 1_000_000_000.0))
    if ns == 0 and val < 0.0:
        return -1
    return ns


def timestamps_to_ns(values: Any) -> np.ndarray:
    """Convert epoch nanosecond integers or datetime-like sequences to 1D contiguous `int64` nanoseconds."""
    import pandas as pd

    if isinstance(values, np.ndarray) and np.issubdtype(values.dtype, np.integer):
        if values.ndim != 1:
            raise MobilityError(ErrorCode.InvalidParameter, f"timestamps must be 1D, got {values.ndim}D")
        return np.ascontiguousarray(values, dtype=np.int64)
    if isinstance(values, pd.Series) and pd.api.types.is_integer_dtype(values.dtype):
        if values.isna().any():
            raise MobilityError(ErrorCode.InvalidParameter, "timestamp column contains null values")
        return np.ascontiguousarray(values.to_numpy(dtype=np.int64), dtype=np.int64)
    if isinstance(values, (list, tuple)) and (len(values) == 0 or isinstance(values[0], (int, np.integer))):
        return np.ascontiguousarray(np.asarray(values, dtype=np.int64), dtype=np.int64)

    idx = pd.DatetimeIndex(values)
    if idx.isna().any():
        raise MobilityError(ErrorCode.InvalidParameter, "timestamp column contains NaT/null values")
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return np.ascontiguousarray(idx.as_unit("ns").asi8, dtype=np.int64)


def ns_to_datetime_series(t_ns: np.ndarray, *, utc: bool = False) -> Any:
    """Convert `int64` epoch nanoseconds to a `pandas.Series` of `datetime64[ns]` (or UTC-aware)."""
    import pandas as pd

    dt = pd.to_datetime(np.asarray(t_ns, dtype=np.int64), unit="ns", utc=utc)
    return pd.Series(dt)


def floats_to_f64(values: Any, name: str) -> np.ndarray:
    """Convert 1D coordinate sequences to contiguous `float64`, preserving `NaN` for downstream domain checks."""
    import pandas as pd

    if isinstance(values, pd.Series) and values.isna().any():
        return np.ascontiguousarray(values.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64)
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise MobilityError(ErrorCode.InvalidParameter, f"{name} could not be converted to float64: {exc}") from exc
    if arr.ndim != 1:
        raise MobilityError(ErrorCode.InvalidParameter, f"{name} must be 1D, got {arr.ndim}D")
    return np.ascontiguousarray(arr, dtype=np.float64)


def ids_to_i64(values: Any, name: str = "traj_id") -> np.ndarray:
    """Convert 1D trajectory, offset, or location identifier sequences to contiguous `int64`."""
    import pandas as pd

    if isinstance(values, pd.Series) and values.isna().any():
        raise MobilityError(ErrorCode.InvalidParameter, f"{name} contains null values")
    try:
        arr = np.asarray(values, dtype=np.int64)
    except (TypeError, ValueError) as exc:
        raise MobilityError(ErrorCode.InvalidParameter, f"{name} must be integer-convertible: {exc}") from exc
    if arr.ndim != 1:
        raise MobilityError(ErrorCode.InvalidParameter, f"{name} must be 1D, got {arr.ndim}D")
    return np.ascontiguousarray(arr, dtype=np.int64)


def rows_to_csr(
    row_traj_ids: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    t_ns: np.ndarray,
    *,
    sort_rows: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack row-oriented `(traj_id, x, y, t_ns)` arrays into segmented CSR `(offsets, x, y, t_ns, traj_ids)`."""
    n = len(row_traj_ids)
    if len(x) != n or len(y) != n or len(t_ns) != n:
        raise MobilityError(
            ErrorCode.LengthMismatch,
            f"row_traj_ids ({n}), x ({len(x)}), y ({len(y)}), and t_ns ({len(t_ns)}) must have identical length",
        )
    if n == 0:
        return (
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )

    if sort_rows:
        # Stable lexicographic order on (traj_id, t_ns, original_row) matching Rust's slice::sort_by_key.
        order = np.lexsort((np.arange(n, dtype=np.int64), t_ns, row_traj_ids))
    else:
        # Group contiguous runs or stable-group by traj_id without reordering within-trajectory timestamps.
        order = np.argsort(row_traj_ids, kind="stable")

    stids = row_traj_ids[order]
    sx = np.ascontiguousarray(x[order], dtype=np.float64)
    sy = np.ascontiguousarray(y[order], dtype=np.float64)
    st = np.ascontiguousarray(t_ns[order], dtype=np.int64)

    breaks = np.flatnonzero(stids[1:] != stids[:-1]) + 1
    offsets = np.empty(len(breaks) + 2, dtype=np.int64)
    offsets[0] = 0
    offsets[1:-1] = breaks
    offsets[-1] = n
    traj_ids = np.ascontiguousarray(stids[offsets[:-1]], dtype=np.int64)
    return offsets, sx, sy, st, traj_ids


def csr_row_traj_ids(traj_offsets: np.ndarray, traj_ids: np.ndarray) -> np.ndarray:
    """Expand per-trajectory `traj_ids` to per-point row identifiers using CSR `traj_offsets`."""
    if len(traj_ids) == 0:
        return np.empty(0, dtype=np.int64)
    counts = np.diff(traj_offsets)
    return np.repeat(traj_ids, counts)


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
