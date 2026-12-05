# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests for the `cugeo.mobility` v0.2 Arrow / Parquet / Polars / DuckDB / CUDA engine."""

from __future__ import annotations

import datetime as dt
import math
import sys
from collections import Counter
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import cugeo.mobility as cm
from cugeo.mobility import (
    ErrorCode,
    MobilityError,
    RefusalClass,
    RoadNetwork,
    Trajectories,
    classify_error,
    cluster_locations,
    gpu_info,
    gravity_flows,
    location_entropies,
    radiation_flows,
    simulate_epr,
    sinkhorn_gravity_flows,
    trips_from_staypoints,
)
from cugeo.mobility._rust import PyMobilityError, PyTrajectoryBuffer

WGS84_MEAN_RADIUS_M = 6_371_008.8
SEC_NS = 1_000_000_000
MIN_NS = 60 * SEC_NS
HOUR_NS = 3_600 * SEC_NS


def _ref_distance_m(mode: str, x1: float, y1: float, x2: float, y2: float) -> float:
    if mode == "planar":
        return math.hypot(x2 - x1, y2 - y1)
    dlat = math.radians(y2 - y1)
    dlon = math.radians(x2 - x1)
    a = (
        math.sin(0.5 * dlat) ** 2
        + math.cos(math.radians(y1)) * math.cos(math.radians(y2)) * math.sin(0.5 * dlon) ** 2
    )
    return 2.0 * WGS84_MEAN_RADIUS_M * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def _ref_entropies(seq_offsets: np.ndarray, loc_ids: np.ndarray) -> tuple[list[float], list[float], list[float]]:
    rand_out, unc_out, real_out = [], [], []
    for u in range(len(seq_offsets) - 1):
        seq = [int(v) for v in loc_ids[int(seq_offsets[u]) : int(seq_offsets[u + 1])]]
        n = len(seq)
        if n <= 1:
            rand_out.append(0.0)
            unc_out.append(0.0)
            real_out.append(0.0)
            continue
        counts = Counter(seq)
        rand_out.append(math.log2(len(counts)))
        unc_out.append(-sum((c / n) * math.log2(c / n) for c in counts.values()))
        sum_lambda = 1
        for i in range(1, n):
            best = 0
            for j in range(i):
                k = 0
                while i + k < n and j + k < i and seq[j + k] == seq[i + k]:
                    k += 1
                if k > best:
                    best = k
            sum_lambda += best + 1
        real_out.append((n * math.log2(n)) / sum_lambda)
    return rand_out, unc_out, real_out


def test_zero_legacy_imports_and_gpu_info_contract() -> None:
    assert cm.__version__ == "0.2.0"
    for legacy_mod in ("pandas", "geopandas", "shapely", "movingpandas", "trackintel", "skmob"):
        assert legacy_mod not in sys.modules, f"cugeo.mobility v0.2 must not import {legacy_mod}"

    info = gpu_info()
    assert isinstance(info, dict)
    assert isinstance(info["available"], bool)
    if info["available"]:
        for key in ("device_ordinal", "compute_major", "compute_minor", "multiprocessor_count", "max_shared_mem_per_block"):
            assert isinstance(info[key], int)
    else:
        assert isinstance(info["reason"], str) and len(info["reason"]) > 0
        assert info["error_code"] in {e.value for e in ErrorCode}
        assert info["refusal_class"] in {r.value for r in RefusalClass}


def test_zero_copy_arrow_pycapsule_polars_duckdb_and_parquet_roundtrip(tmp_path: Path) -> None:
    # 1. Import from multi-batch PyArrow Table with aliased column names and millisecond UTC timestamps.
    schema = pa.schema(
        [
            pa.field("user_id", pa.int32(), nullable=False),
            pa.field("lon", pa.float32(), nullable=False),
            pa.field("lat", pa.float32(), nullable=False),
            pa.field("tracked_at", pa.timestamp("ms", tz="UTC"), nullable=False),
        ]
    )
    b1 = pa.RecordBatch.from_arrays(
        [
            pa.array([20, 10], type=pa.int32()),
            pa.array([-73.980, -73.990], type=pa.float32()),
            pa.array([40.750, 40.740], type=pa.float32()),
            pa.array([5_000, 2_000], type=pa.timestamp("ms", tz="UTC")),
        ],
        schema=schema,
    )
    b2 = pa.RecordBatch.from_arrays(
        [
            pa.array([10, 20], type=pa.int32()),
            pa.array([-73.992, -73.978], type=pa.float32()),
            pa.array([40.738, 40.752], type=pa.float32()),
            pa.array([1_000, 7_000], type=pa.timestamp("ms", tz="UTC")),
        ],
        schema=schema,
    )
    pa_tbl = pa.Table.from_batches([b1, b2])
    traj = Trajectories.from_arrow(pa_tbl, coord_mode="wgs84")
    assert len(traj) == 2
    assert traj.num_points == 4
    assert traj.coord_mode == "wgs84"
    np.testing.assert_array_equal(traj.traj_ids, [10, 20])
    np.testing.assert_array_equal(traj.traj_offsets, [0, 2, 4])
    np.testing.assert_array_equal(traj.t_ns, [1_000_000_000, 2_000_000_000, 5_000_000_000, 7_000_000_000])

    # 2. Import from an __arrow_c_array__-only object (no __arrow_c_stream__).
    class ArrayOnlyProducer:
        def __arrow_c_array__(self, requested_schema=None):
            return b1.__arrow_c_array__(requested_schema)

    traj_arr_only = Trajectories.from_arrow(ArrayOnlyProducer(), coord_mode="wgs84")
    assert traj_arr_only.num_trajectories == 2 and traj_arr_only.num_points == 2

    # 3. Export via Arrow PyCapsule directly into PyArrow, Polars, and DuckDB, then round-trip back.
    exported_pa = traj.to_arrow()
    assert isinstance(exported_pa, pa.Table)
    assert exported_pa.schema.metadata[b"cugeo.coord_mode"] == b"wgs84"

    exported_pl = traj.to_polars()
    assert isinstance(exported_pl, pl.DataFrame)
    assert exported_pl.columns == ["traj_id", "x", "y", "t_ns"]
    assert exported_pl.shape == (4, 4)

    # Pass Trajectories directly into Polars & DuckDB via __arrow_c_stream__ / __arrow_c_array__.
    pl_direct = pl.DataFrame(traj)
    assert pl_direct.equals(exported_pl)
    pl_from_arrow_tbl = pl.from_arrow(traj.to_arrow())
    assert isinstance(pl_from_arrow_tbl, pl.DataFrame) and pl_from_arrow_tbl.equals(exported_pl)
    pl_from_arrow_direct = pl.from_arrow(traj)
    assert pl_from_arrow_direct.struct.unnest().equals(exported_pl)

    duck_rel = duckdb.sql("SELECT traj_id, x, y, t_ns FROM traj WHERE traj_id = 10")
    traj_from_duck = Trajectories.from_arrow(duck_rel, coord_mode="wgs84")
    assert traj_from_duck.num_trajectories == 1
    assert traj_from_duck.traj_ids.tolist() == [10]
    assert traj_from_duck.num_points == 2

    traj_from_pl = Trajectories.from_arrow(
        pl.DataFrame(
            {
                "uid": [5, 5, 3],
                "lng": [10.0, 20.0, 5.0],
                "lat": [1.0, 2.0, 0.5],
                "timestamp": [200, 100, 50],
            }
        ),
        coord_mode="planar",
    )
    assert traj_from_pl.traj_ids.tolist() == [3, 5]
    assert traj_from_pl.t_ns.tolist() == [50, 100, 200]
    assert traj_from_pl.x.tolist() == [5.0, 20.0, 10.0]

    # 4. Native Rust Zstd Parquet round-trip preserving coord_mode metadata across all modes + empty buffer.
    for mode in ("planar", "wgs84", "wgs84_ellipsoid"):
        sample = Trajectories.from_arrays(
            [0, 2, 5],
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [10.0, 11.0, 12.0, 13.0, 14.0],
            [100, 200, 10, 20, 30],
            coord_mode=mode,
            traj_ids=[7, 9],
        )
        pq_path = tmp_path / f"trajs_{mode}.parquet"
        sample.to_parquet(pq_path)

        pq_file = pq.ParquetFile(pq_path)
        assert pq_file.metadata.row_group(0).column(0).compression == "ZSTD"
        assert pq_file.schema_arrow.metadata[b"cugeo.coord_mode"] == mode.encode()

        reloaded = Trajectories.from_parquet(pq_path)
        assert reloaded.coord_mode == mode
        np.testing.assert_array_equal(reloaded.traj_offsets, sample.traj_offsets)
        np.testing.assert_array_equal(reloaded.traj_ids, sample.traj_ids)
        np.testing.assert_allclose(reloaded.x, sample.x, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(reloaded.y, sample.y, rtol=0.0, atol=0.0)
        np.testing.assert_array_equal(reloaded.t_ns, sample.t_ns)

    # Empty table Arrow & Parquet round-trip.
    empty_pa = pa.table(
        {
            "traj_id": pa.array([], type=pa.int64()),
            "x": pa.array([], type=pa.float64()),
            "y": pa.array([], type=pa.float64()),
            "t_ns": pa.array([], type=pa.int64()),
        }
    )
    empty_traj = Trajectories.from_arrow(empty_pa, coord_mode="planar")
    assert len(empty_traj) == 0 and empty_traj.num_points == 0
    empty_pq = tmp_path / "empty.parquet"
    empty_traj.to_parquet(empty_pq)
    empty_back = Trajectories.from_parquet(empty_pq)
    assert len(empty_back) == 0 and empty_back.num_points == 0 and empty_back.coord_mode == "planar"


@pytest.mark.parametrize("prefer_gpu", [False, True])
@pytest.mark.parametrize("mode", ["planar", "wgs84", "wgs84_ellipsoid"])
def test_fluent_pipeline_exact_parity_and_zero_intermediate_dtoh(prefer_gpu: bool, mode: str) -> None:
    if mode == "planar":
        xs = [7.0, 0.0, 20.0, 5000.0, 40.0, 60.0, 80.0, 80.0, 80.0, 80.0]
        ys = [9.0, 0.0, 0.5, 5000.0, -0.5, 0.2, 0.0, 40.0, 90.0, 150.0]
    else:
        xs = [-73.990, -73.9900, -73.9896, -73.5000, -73.9892, -73.9888, -73.9884, -73.9884, -73.9884, -73.9884]
        ys = [40.740, 40.7400, 40.7400, 41.2000, 40.7400, 40.7400, 40.7400, 40.7404, 40.7409, 40.7415]
    ts = [1, 0, 5, 6, 10, 15, 20, 25, 30, 35]
    raw = Trajectories.from_arrays(
        [0, 0, 1, 10],
        xs,
        ys,
        [t * SEC_NS for t in ts],
        coord_mode=mode,
        traj_ids=[101, 202, 303],
    )

    res = (
        raw.pipeline()
        .clean_outliers(45.0)
        .smooth_kalman_rts(4.0, 1.5)
        .simplify(5.0, method="tdtr")
        .with_kinematics()
        .with_ptrail()
        .with_gyration()
        .with_staypoints(25.0, 10.0, max_gap=60.0, include_last=True)
        .run(prefer_gpu=prefer_gpu)
    )

    assert res.backend in {"cuda_vram", "cpu_rayon"}
    if not prefer_gpu:
        assert res.backend == "cpu_rayon"
    assert res.intermediate_dtoh_count == 0

    # Verify every pipeline artifact is a typed Arrow Table matching step-by-step execution.
    cleaned, clean_mask = raw.clean_outliers(45.0, return_mask=True, prefer_gpu=prefer_gpu)
    assert not bool(clean_mask[3]), "teleport spike at index 3 must be dropped"
    smoothed = cleaned.smooth_kalman_rts(4.0, 1.5, prefer_gpu=prefer_gpu)
    simplified, _ = smoothed.simplify(5.0, method="tdtr", return_mask=True, prefer_gpu=prefer_gpu)
    ref_kin_pts, ref_kin_sum = simplified.kinematics(prefer_gpu=prefer_gpu)
    ref_pt_pts, ref_pt_sum = simplified.ptrail_features(prefer_gpu=prefer_gpu)
    ref_gyr = simplified.gyration(prefer_gpu=prefer_gpu)
    ref_sps = simplified.staypoints(25.0, 10.0, max_gap=60.0, include_last=True, prefer_gpu=prefer_gpu)

    np.testing.assert_array_equal(res.trajectories.traj_offsets, simplified.traj_offsets)
    np.testing.assert_allclose(res.trajectories.x, simplified.x, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(res.trajectories.y, simplified.y, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(res.trajectories.t_ns, simplified.t_ns)

    assert isinstance(res.kinematics_points, pa.Table) and res.kinematics_points.equals(ref_kin_pts)
    assert isinstance(res.kinematics_summary, pa.Table) and res.kinematics_summary.equals(ref_kin_sum)
    assert isinstance(res.ptrail_points, pa.Table) and res.ptrail_points.equals(ref_pt_pts)
    assert isinstance(res.ptrail_summary, pa.Table) and res.ptrail_summary.equals(ref_pt_sum)
    assert isinstance(res.gyration, pa.Table) and res.gyration.equals(ref_gyr)
    assert isinstance(res.staypoints, pa.Table) and res.staypoints.equals(ref_sps)

    # Pure-device pipeline without staypoints leaves staypoints=None.
    res_no_sp = raw.pipeline().smooth_kalman_rts(4.0, 1.5).with_gyration().run(prefer_gpu=prefer_gpu)
    assert res_no_sp.staypoints is None
    assert res_no_sp.kinematics_points is None
    assert res_no_sp.ptrail_points is None
    assert res_no_sp.gyration is not None
    assert res_no_sp.intermediate_dtoh_count == 0


@pytest.mark.parametrize("prefer_gpu", [False, True])
def test_kalman_smoother_ptrail_gap_split_and_simplification_boundaries(prefer_gpu: bool) -> None:
    # 1. Kalman-RTS cuts Gaussian GPS RMSE by > 55%.
    rng = np.random.default_rng(20261204)
    n_pts = 120
    t_s = np.arange(n_pts, dtype=np.float64)
    true_x = 12.0 * t_s
    true_y = 40.0 * np.sin(0.05 * t_s)
    noisy_x = true_x + rng.normal(0.0, 8.0, size=n_pts)
    noisy_y = true_y + rng.normal(0.0, 8.0, size=n_pts)
    noisy = Trajectories.from_arrays([0, n_pts], noisy_x, noisy_y, (t_s * SEC_NS).astype(np.int64), coord_mode="planar")
    smooth = noisy.smooth_kalman_rts(8.0, 0.5, prefer_gpu=prefer_gpu)
    raw_rmse = float(np.sqrt(np.mean((noisy_x - true_x) ** 2 + (noisy_y - true_y) ** 2)))
    smooth_rmse = float(np.sqrt(np.mean((smooth.x - true_x) ** 2 + (smooth.y - true_y) ** 2)))
    assert smooth_rmse < 0.45 * raw_rmse

    # 2. PTRAIL exact cubic jerk (6 m/s^3) and semicircle straightness (2 / pi).
    t_cubic = np.arange(6, dtype=np.int64)
    m_semi = 201
    theta = np.linspace(0.0, math.pi, m_semi)
    pt_traj = Trajectories.from_arrays(
        [0, 6, 6 + m_semi],
        np.concatenate([(t_cubic.astype(np.float64)) ** 3, 100.0 * np.cos(theta)]),
        np.concatenate([np.zeros(6), 100.0 * np.sin(theta)]),
        np.concatenate([t_cubic * SEC_NS, np.arange(m_semi, dtype=np.int64) * SEC_NS]),
        coord_mode="planar",
    )
    pt_pts, pt_sum = pt_traj.ptrail_features(prefer_gpu=prefer_gpu)
    np.testing.assert_allclose(pt_pts["jerk_mps3"].to_numpy()[3:6], [6.0, 6.0, 6.0], rtol=1e-11, atol=1e-11)
    assert abs(float(pt_sum["straightness_index"][0].as_py()) - 1.0) < 1e-12
    assert abs(float(pt_sum["straightness_index"][1].as_py()) - (2.0 / math.pi)) < 1e-3

    # 3. Observation gap splitting strictly on dt > max_gap_ns.
    for dt_ns, expected_trajs in ((10 * SEC_NS - 1, 1), (10 * SEC_NS, 1), (10 * SEC_NS + 1, 2)):
        t_gap = Trajectories.from_arrays(
            [0, 4],
            [0.0, 10.0, 20.0, 30.0],
            [0.0, 0.0, 0.0, 0.0],
            [0, SEC_NS, SEC_NS + dt_ns, 2 * SEC_NS + dt_ns],
            coord_mode="planar",
        )
        assert t_gap.split_gaps(dt.timedelta(seconds=10), min_points=2).num_trajectories == expected_trajs

    # 4. Douglas-Peucker vs TDTR lag sensitivity and exact tolerance boundary (`err > tol`).
    lag = Trajectories.from_arrays([0, 3], [0.0, 10.0, 100.0], [0.0, 0.0, 0.0], [0, 90 * SEC_NS, 100 * SEC_NS], coord_mode="planar")
    dp_lag, dp_mask = lag.simplify(5.0, method="douglas_peucker", return_mask=True, prefer_gpu=prefer_gpu)
    tdtr_lag, tdtr_mask = lag.simplify(5.0, method="tdtr", return_mask=True, prefer_gpu=prefer_gpu)
    assert dp_lag.num_points == 2 and dp_mask.tolist() == [True, False, True]
    assert tdtr_lag.num_points == 3 and tdtr_mask.tolist() == [True, True, True]

    for y_mid, expected_kept in ((4.0, 2), (4.0 + 1e-6, 3)):
        b_traj = Trajectories.from_arrays([0, 3], [0.0, 50.0, 100.0], [0.0, y_mid, 0.0], [0, 50 * SEC_NS, 100 * SEC_NS], coord_mode="planar")
        assert b_traj.simplify(4.0, method="douglas_peucker", prefer_gpu=prefer_gpu).num_points == expected_kept
        assert b_traj.simplify(4.0, method="tdtr", prefer_gpu=prefer_gpu).num_points == expected_kept


@pytest.mark.parametrize("prefer_gpu", [False, True])
def test_staypoints_triplegs_dbscan_fiji_and_unsorted_trips(prefer_gpu: bool) -> None:
    # 1. Staypoints + Triplegs gap splitting + parent traj_id preservation across 2 users.
    mins = [0, 2, 4, 6, 7, 8, 12, 13, 14, 15, 17, 19, 21]
    lons = [8.5400, 8.54005, 8.53995, 8.5450, 8.5500, 8.5550, 8.5600, 8.5650, 8.5700, 8.5800, 8.58005, 8.57995, 8.58002]
    lats = [47.376] * len(mins)
    t_gap = Trajectories.from_rows(
        [77] * len(mins) + [88] * len(mins),
        lons + lons,
        lats + lats,
        [m * MIN_NS for m in mins] + [m * MIN_NS for m in mins],
        coord_mode="wgs84",
    )

    sps = t_gap.staypoints(50.0, 300.0, max_gap=180.0, include_last=True, prefer_gpu=prefer_gpu)
    assert sps.num_rows == 4
    assert sps["traj_id"].to_pylist() == [77, 77, 88, 88]

    # With max_gap=3 min, the 4-min jump between t=8 and t=12 splits movement into 2 triplegs per user!
    tpls_split = t_gap.triplegs(50.0, 300.0, max_gap=180.0, include_last=True, min_points=2, prefer_gpu=prefer_gpu)
    assert tpls_split.num_trajectories == 4
    assert tpls_split.traj_ids.tolist() == [77, 77, 88, 88]

    tpls_unsplit = t_gap.triplegs(50.0, 300.0, max_gap=None, include_last=True, min_points=2, prefer_gpu=prefer_gpu)
    assert tpls_unsplit.num_trajectories == 2
    assert tpls_unsplit.traj_ids.tolist() == [77, 88]
    assert np.diff(tpls_unsplit.traj_offsets).tolist() == [6, 6]

    # 2. DBSCAN locations: canonical IDs + noise + Fiji +-180 circular longitude mean.
    labels, locs = cluster_locations(
        [8.54019, 8.54032, 8.54008, 8.54420, 8.50670, 8.50692, 8.50655],
        [47.37818, 47.37826, 47.37810, 47.41150, 47.40840, 47.40852, 47.40831],
        epsilon_m=80.0,
        min_samples=2,
        coord_mode="wgs84",
        prefer_gpu=prefer_gpu,
    )
    assert labels.tolist() == [0, 0, 0, -1, 1, 1, 1]
    assert locs.num_rows == 2
    assert locs["staypoint_count"].to_pylist() == [3, 3]

    fiji_labels, fiji_locs = cluster_locations(
        [179.99992, -179.99992],
        [-16.8, -16.8],
        epsilon_m=80.0,
        min_samples=2,
        coord_mode="wgs84",
        prefer_gpu=prefer_gpu,
    )
    assert fiji_labels.tolist() == [0, 0]
    assert fiji_locs.num_rows == 1
    assert abs(abs(float(fiji_locs["center_x"][0].as_py())) - 180.0) < 1e-12
    assert abs(float(fiji_locs["center_y"][0].as_py()) - (-16.8)) < 1e-12

    # Trajectories.cluster_locations attaches location_id to staypoints table.
    sp_labeled, loc_tbl = t_gap.cluster_locations(50.0, 300.0, epsilon_m=80.0, min_samples=2, max_gap=180.0, include_last=True, prefer_gpu=prefer_gpu)
    assert "location_id" in sp_labeled.column_names
    assert sp_labeled["location_id"].to_pylist() == [0, 1, 0, 1]
    assert loc_tbl.num_rows == 2

    # 3. Trips assembly invariance under chronologically unsorted / reversed staypoints (PyArrow + Polars).
    starts_ns = [i * 40 * MIN_NS for i in range(5)]
    durs_min = [25, 6, 6, 6, 25]
    ends_ns = [s + d * MIN_NS for s, d in zip(starts_ns, durs_min)]
    sp_sorted = pa.table({"traj_id": [1] * 5, "started_at_ns": starts_ns, "finished_at_ns": ends_ns})
    trips_sorted = trips_from_staypoints(sp_sorted, activity_min_duration=15 * 60, max_gap=120 * 60)
    assert trips_sorted.num_rows == 1
    assert trips_sorted["origin_staypoint_idx"][0].as_py() == 0
    assert trips_sorted["destination_staypoint_idx"][0].as_py() == 4
    assert trips_sorted["tripleg_count"][0].as_py() == 4

    sp_reversed_pl = pl.DataFrame(
        {
            "traj_id": [1] * 5,
            "started_at_ns": list(reversed(starts_ns)),
            "finished_at_ns": list(reversed(ends_ns)),
        }
    )
    trips_rev = trips_from_staypoints(sp_reversed_pl, activity_min_duration=15 * 60, max_gap=120 * 60)
    assert trips_rev.num_rows == 1
    assert trips_rev["started_at_ns"][0].as_py() == trips_sorted["started_at_ns"][0].as_py()
    assert trips_rev["finished_at_ns"][0].as_py() == trips_sorted["finished_at_ns"][0].as_py()
    assert trips_rev["tripleg_count"][0].as_py() == 4
    # Reversed row indices map original 0 -> 4 and original 4 -> 0!
    assert trips_rev["origin_staypoint_idx"][0].as_py() == 4
    assert trips_rev["destination_staypoint_idx"][0].as_py() == 0


@pytest.mark.parametrize("prefer_gpu", [False, True])
def test_skmob_gyration_entropies_home_flows_and_epr(prefer_gpu: bool) -> None:
    # 1. Gyration, k-gyration, nighttime home, max distance from home, jumps & waits.
    x = [0.0, 0.0, 3000.0, 3000.0, 3000.0, 3000.0, 30000.0, 0.0, 0.0, 1000.0, 1000.0, 1000.0, 1500.0]
    y = [0.0, 0.0, 4000.0, 4000.0, 4000.0, 4000.0, 40000.0, 0.0, 0.0, 2000.0, 2000.0, 2000.0, 2000.0]
    t_ns = [h * HOUR_NS for h in (1, 2, 9, 11, 13, 14, 15, 23, 28, 12, 13, 14, 15)]
    loc_ids = [1, 1, 2, 2, 2, 2, 3, 1, 1, 10, 10, 10, 20]
    traj = Trajectories.from_arrays([0, 9, 13], x, y, t_ns, coord_mode="planar", traj_ids=[101, 202])

    gyr = traj.gyration(prefer_gpu=prefer_gpu)
    krg1 = traj.k_gyration(loc_ids, k=1, prefer_gpu=prefer_gpu)
    krg2 = traj.k_gyration(loc_ids, k=2, prefer_gpu=prefer_gpu)
    krg5 = traj.k_gyration(loc_ids, k=5, prefer_gpu=prefer_gpu)
    assert krg1["k_radius_of_gyration_m"].to_pylist() == [0.0, 0.0]
    assert abs(float(krg2["k_radius_of_gyration_m"][0].as_py()) - 2500.0) < 1e-9
    np.testing.assert_allclose(krg5["k_radius_of_gyration_m"].to_numpy(), gyr["radius_of_gyration_m"].to_numpy(), rtol=1e-12, atol=1e-9)

    homes = traj.home_locations(loc_ids, start_night_hour=22, end_night_hour=6, prefer_gpu=prefer_gpu)
    assert homes["home_loc_id"].to_pylist() == [1, 10]
    np.testing.assert_allclose(homes["home_x"].to_numpy(), [0.0, 1000.0], atol=1e-12)
    np.testing.assert_allclose(homes["home_y"].to_numpy(), [0.0, 2000.0], atol=1e-12)

    max_d = traj.max_distance_from_home(loc_ids, start_night_hour=22, end_night_hour=6, prefer_gpu=prefer_gpu)
    np.testing.assert_allclose(max_d["max_distance_from_home_m"].to_numpy(), [50000.0, 500.0], rtol=1e-12, atol=1e-9)

    jw = traj.jumps_and_waits()
    assert jw.num_rows == 11
    assert abs(float(jw["jump_length_m"][1].as_py()) - 5000.0) < 1e-9

    # 2. Exact Lempel-Ziv real entropy, uncorrelated entropy, and random entropy.
    rng = np.random.default_rng(713)
    periodic = np.tile(np.array([0, 1, 2, 3], dtype=np.int64), 16)
    shuffled = rng.permutation(periodic)
    seq_offsets = np.array([0, len(periodic), len(periodic) + len(shuffled), len(periodic) + len(shuffled) + 1], dtype=np.int64)
    all_locs = np.concatenate((periodic, shuffled, np.array([9], dtype=np.int64)))
    ent = location_entropies(seq_offsets, all_locs, prefer_gpu=prefer_gpu)
    ref_r, ref_u, ref_lz = _ref_entropies(seq_offsets, all_locs)
    np.testing.assert_allclose(ent["random_entropy"].to_numpy(), ref_r, atol=1e-12)
    np.testing.assert_allclose(ent["uncorrelated_entropy"].to_numpy(), ref_u, atol=1e-12)
    np.testing.assert_allclose(ent["real_entropy"].to_numpy(), ref_lz, atol=1e-12)
    assert ent["real_entropy"][0].as_py() < ent["real_entropy"][1].as_py()

    # 3. Radiation, Singly-Constrained Gravity, and Doubly-Constrained Sinkhorn Gravity.
    grid = [(0.0, 0.0)] + [(float(gx * 1000), float(gy * 1000)) for gx in range(-2, 3) for gy in range(-2, 3) if not (gx == 0 and gy == 0)]
    tx = np.array([c[0] for c in grid])
    ty = np.array([c[1] for c in grid])
    rel = np.array([150.0 + 25.0 * ((i * 7) % 9) for i in range(len(grid))])
    outflows = np.zeros(len(grid))
    outflows[0] = 1_000.0
    outflows[5] = 420.0

    rad_tbl = radiation_flows(tx, ty, rel, outflows, coord_mode="planar", min_flow=0.0, prefer_gpu=prefer_gpu)
    rad_pl = pl.from_arrow(rad_tbl)
    assert abs(float(rad_pl.filter(pl.col("origin_idx") == 0)["flow"].sum()) - 1_000.0) < 1e-9
    assert abs(float(rad_pl.filter(pl.col("origin_idx") == 5)["flow"].sum()) - 420.0) < 1e-9

    for power_law, beta in ((True, 1.4), (False, 0.35)):
        g_tbl = gravity_flows(
            tx, ty, rel, outflows, dest_exp=1.2, deterrence_beta=beta, power_law=power_law, coord_mode="planar", min_flow=0.0, prefer_gpu=prefer_gpu
        )
        g_pl = pl.from_arrow(g_tbl)
        assert abs(float(g_pl.filter(pl.col("origin_idx") == 0)["flow"].sum()) - 1_000.0) < 1e-9

    s_tx = [0.0, 2000.0, 5000.0, 0.0, 4000.0]
    s_ty = [0.0, 0.0, 1000.0, 3000.0, 3500.0]
    s_out = np.array([300.0, 250.0, 180.0, 220.0, 150.0])
    s_in = np.array([180.0, 270.0, 240.0, 190.0, 220.0])
    for power_law, beta in ((True, 1.3), (False, 0.35)):
        sk_tbl = sinkhorn_gravity_flows(
            s_tx, s_ty, s_out, s_in, deterrence_beta=beta, power_law=power_law, max_iters=400, tol=1e-10, coord_mode="planar", min_flow=0.0, prefer_gpu=prefer_gpu
        )
        sk_pl = pl.from_arrow(sk_tbl)
        row_sums = sk_pl.group_by("origin_idx").agg(pl.col("flow").sum()).sort("origin_idx")["flow"].to_numpy()
        col_sums = sk_pl.group_by("dest_idx").agg(pl.col("flow").sum()).sort("dest_idx")["flow"].to_numpy()
        np.testing.assert_allclose(row_sums, s_out, rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(col_sums, s_in, rtol=1e-6, atol=1e-5)

    # 4. Philox-4x32-10 Density-EPR determinism + gamma scaling.
    epr_a = simulate_epr(tx, ty, rel, num_agents=32, t_start=0, t_end=3600 * SEC_NS, gamma=0.21, tau_min_s=60.0, max_wait_s=60.0, spatial_exp=1.5, seed=9001, coord_mode="planar", prefer_gpu=prefer_gpu)
    epr_b = simulate_epr(tx, ty, rel, num_agents=32, t_start=0, t_end=3600 * SEC_NS, gamma=0.21, tau_min_s=60.0, max_wait_s=60.0, spatial_exp=1.5, seed=9001, coord_mode="planar", prefer_gpu=prefer_gpu)
    epr_hi = simulate_epr(tx, ty, rel, num_agents=32, t_start=0, t_end=3600 * SEC_NS, gamma=1.60, tau_min_s=60.0, max_wait_s=60.0, spatial_exp=1.5, seed=9001, coord_mode="planar", prefer_gpu=prefer_gpu)
    np.testing.assert_array_equal(epr_a.traj_offsets, epr_b.traj_offsets)
    np.testing.assert_array_equal(epr_a.x, epr_b.x)
    np.testing.assert_array_equal(epr_a.y, epr_b.y)
    np.testing.assert_array_equal(epr_a.t_ns, epr_b.t_ns)

    def _mean_sites(t_epr: Trajectories) -> float:
        off = t_epr.traj_offsets
        return float(np.mean([len(set(zip(t_epr.x[off[i] : off[i + 1]].tolist(), t_epr.y[off[i] : off[i + 1]].tolist()))) for i in range(len(t_epr))]))

    assert _mean_sites(epr_a) > 1.8 * _mean_sites(epr_hi)


@pytest.mark.parametrize("prefer_gpu", [False, True])
def test_reusable_road_network_spatial_grid_vs_bruteforce_hmm_parity(prefer_gpu: bool) -> None:
    # 1. Planar L-turn vs closer parallel dead-end alley + unmatched outlier.
    net_l = RoadNetwork(
        num_nodes=5,
        edges=[
            (0, 1, 0.0, 0.0, 100.0, 0.0),
            (1, 2, 100.0, 0.0, 100.0, 100.0),
            (3, 4, 0.0, 6.0, 95.0, 6.0),
        ],
        coord_mode="planar",
        cell_size_m=25.0,
    )
    assert net_l.num_nodes == 5 and net_l.num_edges == 3 and net_l.coord_mode == "planar"

    mm_traj = Trajectories.from_arrays(
        [0, 6, 7],
        [20.0, 55.0, 85.0, 101.0, 99.5, 100.2, 999.0],
        [4.0, 4.0, 4.0, 25.0, 60.0, 90.0, 999.0],
        [0, 5 * SEC_NS, 10 * SEC_NS, 15 * SEC_NS, 20 * SEC_NS, 25 * SEC_NS, 0],
        coord_mode="planar",
    )
    res_grid = mm_traj.map_match(net_l, sigma_z_m=4.07, beta_m=5.0, search_radius_m=25.0, max_candidates=4, max_detour_m=200.0, use_spatial_grid=True, prefer_gpu=prefer_gpu)
    res_brute = net_l.map_match(mm_traj, sigma_z_m=4.07, beta_m=5.0, search_radius_m=25.0, max_candidates=4, max_detour_m=200.0, use_spatial_grid=False, prefer_gpu=prefer_gpu)

    np.testing.assert_array_equal(res_grid.points["traj_id"].to_numpy(), res_brute.points["traj_id"].to_numpy())
    np.testing.assert_array_equal(res_grid.points["t_ns"].to_numpy(), res_brute.points["t_ns"].to_numpy())
    np.testing.assert_array_equal(
        res_grid.points["matched_edge_id"].to_numpy(), res_brute.points["matched_edge_id"].to_numpy()
    )
    np.testing.assert_allclose(
        res_grid.points["snapped_x"].to_numpy(), res_brute.points["snapped_x"].to_numpy(), atol=0.0, equal_nan=True
    )
    np.testing.assert_allclose(
        res_grid.points["snapped_y"].to_numpy(), res_brute.points["snapped_y"].to_numpy(), atol=0.0, equal_nan=True
    )
    np.testing.assert_array_equal(res_grid.points["matched_edge_id"].to_numpy(), [0, 0, 0, 1, 1, 1, -1])
    assert math.isnan(float(res_grid.points["snapped_x"][6].as_py()))
    assert int(res_grid.broken_transitions[0]) == 0
    assert math.isinf(float(res_grid.log_likelihood[1])) and float(res_grid.log_likelihood[1]) < 0.0

    # 2. 10x12 WGS 84 Ellipsoid Manhattan grid reused across grid & brute-force batches.
    rows, cols = 10, 12
    lon0, lat0, dlon, dlat = -74.010, 40.720, 0.0020, 0.0016
    edges = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            ux, uy = lon0 + c * dlon, lat0 + r * dlat
            if c + 1 < cols:
                v = r * cols + (c + 1)
                vx = lon0 + (c + 1) * dlon
                edges.append((u, v, ux, uy, vx, uy))
                edges.append((v, u, vx, uy, ux, uy))
            if r + 1 < rows:
                v = (r + 1) * cols + c
                vy = lat0 + (r + 1) * dlat
                edges.append((u, v, ux, uy, ux, vy))
                edges.append((v, u, ux, vy, ux, uy))

    net_city = RoadNetwork(rows * cols, edges, coord_mode="wgs84_ellipsoid", cell_size_m=55.0)
    rng = np.random.default_rng(98765)
    offsets = [0]
    xs, ys, ts = [], [], []
    for ti_idx in range(20):
        r, c = ti_idx % (rows - 3), (ti_idx * 3) % (cols - 3)
        t_cur = 0
        for step in range(3):
            nr, nc = (r, c + 1) if ((ti_idx + step) % 2 == 0) else (r + 1, c)
            x0, y0 = lon0 + c * dlon, lat0 + r * dlat
            x1, y1 = lon0 + nc * dlon, lat0 + nr * dlat
            for frac in (0.2, 0.5, 0.85):
                xs.append(x0 + frac * (x1 - x0) + float(rng.normal(0.0, 2.5e-5)))
                ys.append(y0 + frac * (y1 - y0) + float(rng.normal(0.0, 2.5e-5)))
                ts.append(t_cur)
                t_cur += 5 * SEC_NS
            r, c = nr, nc
        offsets.append(len(xs))

    city_traj = Trajectories.from_arrays(offsets, xs, ys, ts, coord_mode="wgs84_ellipsoid")
    city_grid = net_city.map_match(city_traj, sigma_z_m=4.5, beta_m=6.0, search_radius_m=55.0, max_candidates=8, max_detour_m=400.0, use_spatial_grid=True, prefer_gpu=prefer_gpu)
    city_brute = net_city.map_match(city_traj, sigma_z_m=4.5, beta_m=6.0, search_radius_m=55.0, max_candidates=8, max_detour_m=400.0, use_spatial_grid=False, prefer_gpu=prefer_gpu)

    np.testing.assert_array_equal(city_grid.points["matched_edge_id"].to_numpy(), city_brute.points["matched_edge_id"].to_numpy())
    np.testing.assert_array_equal(city_grid.broken_transitions, city_brute.broken_transitions)
    np.testing.assert_allclose(city_grid.points["snapped_x"].to_numpy(), city_brute.points["snapped_x"].to_numpy(), atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(city_grid.points["snapped_y"].to_numpy(), city_brute.points["snapped_y"].to_numpy(), atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(city_grid.log_likelihood, city_brute.log_likelihood, rtol=1e-12, atol=1e-12)


def test_structured_mobility_error_codes_and_fail_closed_classification() -> None:
    with pytest.raises(PyMobilityError) as raw_exc:
        PyTrajectoryBuffer([], [], [], [], coord_mode="planar")
    assert isinstance(raw_exc.value, ValueError)
    assert raw_exc.value.code == "EmptyOffsets"
    assert raw_exc.value.refusal_class == "InvalidInput"

    classified = classify_error(raw_exc.value)
    assert classified.code is ErrorCode.EmptyOffsets
    assert classified.refusal_class is RefusalClass.InvalidInput

    with pytest.raises(TypeError):
        classify_error(ValueError("EmptyOffsets (InvalidInput): spoofed string message"))

    invalid_cases = [
        (lambda: Trajectories.from_arrays([], [], [], []), ErrorCode.EmptyOffsets),
        (lambda: Trajectories.from_arrays([0, 2, 1], [0.0], [0.0], [0]), ErrorCode.NonMonotonicOffsets),
        (lambda: Trajectories.from_arrays([0, 2], [0.0], [0.0, 1.0], [0, 1]), ErrorCode.LengthMismatch),
        (lambda: Trajectories.from_arrays([0, 1], [float("nan")], [0.0], [0], coord_mode="planar"), ErrorCode.NonFiniteCoordinate),
        (lambda: Trajectories.from_arrays([0, 1], [0.0], [91.0], [0], coord_mode="wgs84"), ErrorCode.OutOfDomainGeodetic),
        (lambda: Trajectories.from_arrays([0, 2], [0.0, 1.0], [0.0, 1.0], [10, 9], coord_mode="planar"), ErrorCode.DecreasingTimestamp),
        (lambda: Trajectories.from_arrays([0], [], [], [], coord_mode="planar").simplify(-1.0), ErrorCode.NonPositiveThreshold),
        (lambda: Trajectories.from_arrays([0], [], [], [], coord_mode="mars_grid"), ErrorCode.InvalidParameter),
        (lambda: Trajectories.from_arrow({"not": "arrow"}), ErrorCode.InvalidParameter),
        (lambda: sinkhorn_gravity_flows([0.0, 1000.0], [0.0, 0.0], [100.0, 100.0], [100.0, 250.0], coord_mode="planar"), ErrorCode.InvalidParameter),
        (
            lambda: trips_from_staypoints({"traj_id": [1, 1], "started_at_ns": [0, 5], "finished_at_ns": [10, 15]}, 1.0, 100.0),
            ErrorCode.DecreasingTimestamp,
        ),
        (
            lambda: RoadNetwork(2, [(0, 1, 0.0, 0.0, 10.0, 0.0)], coord_mode="planar").map_match(
                Trajectories.from_arrays([0, 1], [0.0], [0.0], [0], coord_mode="wgs84")
            ),
            ErrorCode.InvalidParameter,
        ),
    ]
    for trigger, expected_code in invalid_cases:
        with pytest.raises(MobilityError) as exc_info:
            trigger()
        assert exc_info.value.code is expected_code
        assert exc_info.value.refusal_class is RefusalClass.InvalidInput

    # Auto-detect coord_mode from Arrow metadata, datetime rows, Trajectories.entropies(), and Trajectories.trips().
    t0 = dt.datetime(2026, 6, 1, 8, 0, tzinfo=dt.timezone.utc)
    dt_traj = Trajectories.from_rows(
        [1] * 7,
        [0.0, 1.0, 0.5, 500.0, 1000.0, 1001.0, 1000.5],
        [0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5],
        [t0 + dt.timedelta(minutes=m) for m in (0, 10, 25, 30, 40, 50, 65)],
        coord_mode="planar",
    )
    meta_roundtrip = Trajectories.from_arrow(dt_traj.to_arrow())
    assert meta_roundtrip.coord_mode == "planar"
    ent_tbl = dt_traj.entropies(decimals=0)
    assert ent_tbl.num_rows == 1 and float(ent_tbl["random_entropy"][0].as_py()) > 0.0
    trips_tbl = dt_traj.trips(10.0, 600.0, activity_min_duration=900.0, max_gap=3600.0, include_last=True)
    assert trips_tbl.num_rows == 1
    assert trips_tbl["origin_staypoint_idx"][0].as_py() == 0
    assert trips_tbl["destination_staypoint_idx"][0].as_py() == 2
    assert trips_tbl["tripleg_count"][0].as_py() == 2
