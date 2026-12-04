# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Differential oracle and contract test suite for `cugeo.mobility`.

Tier: merge

Reference authorities:
- `movingpandas` (`0.23.0`): `ObservationGapSplitter`, `DouglasPeuckerGeneralizer`,
  `TopDownTimeRatioGeneralizer`, and planar / WGS 84 ellipsoidal trajectory kinematics.
- `trackintel` (`1.4.2`): `Positionfixes.generate_staypoints(..., method='sliding')`
  including `started_at`, `finished_at`, `user_id`, centroid (`< 1e-6 m`), failed-duration
  `O(N)` anchor reset, and `gap_threshold` window resets.
- `scikit-mobility` mathematical reference specifications: RMS `radius_of_gyration`,
  `random_entropy`, `uncorrelated_entropy` (raw and normalized), Kontoyiannis Lempel-Ziv
  `real_entropy` in bits, Simini et al. shell-mass `radiation_flows`, singly-constrained
  `gravity_flows`, Philox-4x32-10 Density-EPR synthesis, and Newson-Krumm HMM `map_match`.
"""

from __future__ import annotations

import datetime as dt
import math
from collections import Counter

import geopandas as gpd
import movingpandas as mpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import trackintel as ti
from pyproj import Geod
from shapely.geometry import Point

from cugeo.mobility import (
    ErrorCode,
    MobilityError,
    RefusalClass,
    TrajDataFrame,
    TrajectoryBuffer,
    TrajectoryCollection,
    classify_error,
    cluster_staypoints_dbscan,
    compute_doubly_constrained_gravity_flows,
    compute_gravity_flows,
    compute_location_entropies,
    compute_radiation_flows,
    doubly_constrained_gravity_flows_dataframe,
    gravity_flows_dataframe,
    radiation_flows_dataframe,
    simulate_epr_trajectories,
)
from cugeo.mobility._rust import PyMobilityError

WGS84_MEAN_RADIUS_M = 6_371_008.8
SEC_NS = 1_000_000_000
MIN_NS = 60 * SEC_NS
_GEOD_WGS84 = Geod(ellps="WGS84")


def _ref_distance_m(mode: str, x1: float, y1: float, x2: float, y2: float) -> float:
    if mode == "planar":
        return math.hypot(x2 - x1, y2 - y1)
    if mode == "wgs84":
        dlat = math.radians(y2 - y1)
        dlon = math.radians(x2 - x1)
        a = (
            math.sin(0.5 * dlat) ** 2
            + math.cos(math.radians(y1)) * math.cos(math.radians(y2)) * math.sin(0.5 * dlon) ** 2
        )
        return 2.0 * WGS84_MEAN_RADIUS_M * math.asin(math.sqrt(min(1.0, max(0.0, a))))
    if mode == "wgs84_ellipsoid":
        if x1 == x2 and y1 == y2:
            return 0.0
        _, _, dist = _GEOD_WGS84.inv(x1, y1, x2, y2)
        return float(dist)
    raise ValueError(f"unsupported mode {mode}")


def _ref_bearing_deg(mode: str, x1: float, y1: float, x2: float, y2: float) -> float:
    if x1 == x2 and y1 == y2:
        return 0.0
    if mode == "planar":
        return math.degrees(math.atan2(x2 - x1, y2 - y1)) % 360.0
    dlon = math.radians(x2 - x1)
    lat1 = math.radians(y1)
    lat2 = math.radians(y2)
    yv = math.sin(dlon) * math.cos(lat2)
    xv = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    return math.degrees(math.atan2(yv, xv)) % 360.0


def _ref_kinematics(
    mode: str, offsets: np.ndarray, x: np.ndarray, y: np.ndarray, t_ns: np.ndarray
) -> dict[str, np.ndarray]:
    n = len(x)
    m = len(offsets) - 1
    step_d = np.zeros(n, dtype=np.float64)
    dt_s = np.zeros(n, dtype=np.float64)
    speed = np.zeros(n, dtype=np.float64)
    accel = np.zeros(n, dtype=np.float64)
    bearing = np.zeros(n, dtype=np.float64)
    tot_len = np.zeros(m, dtype=np.float64)
    dur_s = np.zeros(m, dtype=np.float64)

    for ti_idx in range(m):
        s = int(offsets[ti_idx])
        e = int(offsets[ti_idx + 1])
        length = e - s
        if length <= 1:
            continue
        for p in range(s + 1, e):
            d = _ref_distance_m(mode, float(x[p - 1]), float(y[p - 1]), float(x[p]), float(y[p]))
            delta = float(int(t_ns[p]) - int(t_ns[p - 1])) * 1e-9
            v = d / delta if delta > 0.0 else (math.inf if d > 0.0 else 0.0)
            step_d[p] = d
            dt_s[p] = delta
            speed[p] = v
            bearing[p] = _ref_bearing_deg(mode, float(x[p - 1]), float(y[p - 1]), float(x[p]), float(y[p]))
        speed[s] = speed[s + 1]
        bearing[s] = bearing[s + 1]
        for p in range(s + 1, e):
            if dt_s[p] > 0.0 and math.isfinite(speed[p]) and math.isfinite(speed[p - 1]):
                accel[p] = (speed[p] - speed[p - 1]) / dt_s[p]
        tot_len[ti_idx] = float(np.sum(step_d[s + 1 : e]))
        dur_s[ti_idx] = float(int(t_ns[e - 1]) - int(t_ns[s])) * 1e-9

    return {
        "step_dist_m": step_d,
        "dt_s": dt_s,
        "speed_mps": speed,
        "accel_mps2": accel,
        "bearing_deg": bearing,
        "total_length_m": tot_len,
        "duration_s": dur_s,
    }


def _ref_radius_of_gyration_m(mode: str, offsets: np.ndarray, x: np.ndarray, y: np.ndarray) -> list[float]:
    out: list[float] = []
    for ti_idx in range(len(offsets) - 1):
        s = int(offsets[ti_idx])
        e = int(offsets[ti_idx + 1])
        if e - s <= 1:
            out.append(0.0)
            continue
        cx = float(np.mean(x[s:e]))
        cy = float(np.mean(y[s:e]))
        sq = sum(_ref_distance_m(mode, float(x[p]), float(y[p]), cx, cy) ** 2 for p in range(s, e))
        out.append(math.sqrt(sq / (e - s)))
    return out


def _ref_entropies(seq_offsets: np.ndarray, loc_ids: np.ndarray) -> tuple[list[float], list[float], list[float]]:
    rand_out: list[float] = []
    unc_out: list[float] = []
    real_out: list[float] = []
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


def _ref_radiation_flows(
    mode: str,
    tx: np.ndarray,
    ty: np.ndarray,
    rel: np.ndarray,
    outflows: np.ndarray,
    min_flow: float,
) -> dict[tuple[int, int], float]:
    l_cnt = len(tx)
    total_mass = float(np.sum(rel))
    expected: dict[tuple[int, int], float] = {}
    for i in range(l_cnt):
        m_i = float(rel[i])
        o_i = float(outflows[i])
        if m_i <= 0.0 or o_i <= 0.0 or m_i >= total_mass:
            continue
        norm = o_i / (1.0 - m_i / total_mass)
        nbrs = sorted(
            (_ref_distance_m(mode, float(tx[i]), float(ty[i]), float(tx[j]), float(ty[j])), j)
            for j in range(l_cnt)
            if j != i and rel[j] > 0.0
        )
        s_ij = 0.0
        k = 0
        while k < len(nbrs):
            d_cur = nbrs[k][0]
            tie_end = k + 1
            while tie_end < len(nbrs) and nbrs[tie_end][0] == d_cur:
                tie_end += 1
            tie_mass = sum(float(rel[nbrs[q][1]]) for q in range(k, tie_end))
            denom = (m_i + s_ij) * (m_i + tie_mass + s_ij)
            if denom > 0.0:
                for q in range(k, tie_end):
                    j = nbrs[q][1]
                    flow = norm * (m_i * float(rel[j])) / denom
                    if flow >= min_flow:
                        expected[(i, j)] = flow
            s_ij += tie_mass
            k = tie_end
    return expected


def _ref_gravity_flows(
    mode: str,
    tx: np.ndarray,
    ty: np.ndarray,
    rel: np.ndarray,
    outflows: np.ndarray,
    dest_exp: float,
    beta: float,
    power_law: bool,
    min_flow: float,
) -> dict[tuple[int, int], float]:
    l_cnt = len(tx)
    expected: dict[tuple[int, int], float] = {}
    for i in range(l_cnt):
        o_i = float(outflows[i])
        if o_i <= 0.0:
            continue
        weights: list[tuple[int, float]] = []
        for j in range(l_cnt):
            if j == i or rel[j] <= 0.0:
                continue
            d_km = max(1e-6, _ref_distance_m(mode, float(tx[i]), float(ty[i]), float(tx[j]), float(ty[j])) * 1e-3)
            det = (d_km ** (-beta)) if power_law else math.exp(-beta * d_km)
            w = (float(rel[j]) ** dest_exp) * det
            if math.isfinite(w) and w > 0.0:
                weights.append((j, w))
        sum_w = sum(w for _, w in weights)
        if sum_w <= 0.0:
            continue
        for j, w in weights:
            flow = o_i * (w / sum_w)
            if flow >= min_flow:
                expected[(i, j)] = flow
    return expected


@pytest.mark.parametrize("prefer_gpu", [False, True])
def test_pathological_empty_singleton_duplicate_and_antimeridian_shapes(prefer_gpu: bool) -> None:
    empty_tc = TrajectoryCollection.from_arrays([0], [], [], [], coord_mode="wgs84")
    assert len(empty_tc) == 0
    assert empty_tc.num_points == 0
    empty_kin = empty_tc.kinematics(prefer_gpu=prefer_gpu)
    for col, arr in empty_kin.items():
        assert arr.shape == (0,), f"expected empty {col}"
    simp_empty, mask_empty = empty_tc.simplify(5.0, method="douglas_peucker", prefer_gpu=prefer_gpu)
    assert simp_empty.num_trajectories == 0 and mask_empty.shape == (0,)
    split_empty = empty_tc.split_by_observation_gap(30.0)
    assert split_empty.num_trajectories == 0 and split_empty.num_points == 0

    empty_tdf = TrajDataFrame(empty_tc)
    assert empty_tdf.radius_of_gyration(prefer_gpu=prefer_gpu) == []
    assert empty_tdf.stay_locations(prefer_gpu=prefer_gpu) == []
    assert len(empty_tdf.generate_staypoints(prefer_gpu=prefer_gpu)) == 0
    assert empty_tdf.location_entropies(prefer_gpu=prefer_gpu) == ([], [], [])
    empty_mm = empty_tdf.map_match(
        num_nodes=2,
        edges=[(0, 1, -73.99, 40.75, -73.98, 40.75)],
        prefer_gpu=prefer_gpu,
    )
    assert empty_mm["matched_edge_ids"].shape == (0,)
    assert empty_mm["log_likelihood"].shape == (0,)
    assert empty_mm["broken_transitions"].shape == (0,)

    offsets = np.array([0, 0, 1, 3, 7], dtype=np.int64)
    x = np.array([10.0, 0.0, 30.0, 0.0, 0.0, 15.0, 45.0], dtype=np.float64)
    y = np.array([20.0, 0.0, 40.0, 0.0, 0.0, 20.0, 20.0], dtype=np.float64)
    t_ns = np.array(
        [
            5 * SEC_NS,
            0,
            10 * SEC_NS,
            100 * SEC_NS,
            100 * SEC_NS,
            100 * SEC_NS,
            110 * SEC_NS,
        ],
        dtype=np.int64,
    )
    embedded_tc = TrajectoryCollection.from_arrays(offsets, x, y, t_ns, coord_mode="planar", traj_ids=[10, 20, 30, 40])
    kin = embedded_tc.kinematics(prefer_gpu=prefer_gpu)
    ref_kin = _ref_kinematics("planar", offsets, x, y, t_ns)
    np.testing.assert_allclose(kin["step_dist_m"], ref_kin["step_dist_m"], rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(kin["dt_s"], ref_kin["dt_s"], rtol=0.0, atol=1e-12)
    assert kin["speed_mps"][4] == 0.0
    assert math.isinf(kin["speed_mps"][5]) and kin["speed_mps"][5] > 0.0
    assert np.all(np.isfinite(kin["accel_mps2"]))
    assert kin["accel_mps2"][5] == 0.0 and kin["accel_mps2"][6] == 0.0
    np.testing.assert_allclose(kin["total_length_m"], ref_kin["total_length_m"], rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(kin["duration_s"], ref_kin["duration_s"], rtol=0.0, atol=1e-12)

    rg = TrajDataFrame(embedded_tc).radius_of_gyration(prefer_gpu=prefer_gpu)
    np.testing.assert_allclose(rg, _ref_radius_of_gyration_m("planar", offsets, x, y), rtol=0.0, atol=1e-6)

    for mode in ("wgs84", "wgs84_ellipsoid"):
        anti_off = np.array([0, 3, 6], dtype=np.int64)
        anti_lon = np.array([179.990, 179.995, 179.999, 179.995, -179.995, -179.990], dtype=np.float64)
        anti_lat = np.array([0.0, 0.002, -0.001, 0.0, 0.0, 0.005], dtype=np.float64)
        anti_t = np.array([0, 10, 20, 0, 20, 40], dtype=np.int64) * SEC_NS
        anti_tc = TrajectoryCollection.from_arrays(anti_off, anti_lon, anti_lat, anti_t, coord_mode=mode)
        anti_kin = anti_tc.kinematics(prefer_gpu=prefer_gpu)
        anti_ref = _ref_kinematics(mode, anti_off, anti_lon, anti_lat, anti_t)
        assert 1000.0 < anti_kin["step_dist_m"][4] < 1200.0
        np.testing.assert_allclose(anti_kin["step_dist_m"], anti_ref["step_dist_m"], rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(anti_kin["speed_mps"], anti_ref["speed_mps"], rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(anti_kin["bearing_deg"], anti_ref["bearing_deg"], rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(anti_kin["total_length_m"], anti_ref["total_length_m"], rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("prefer_gpu", [False, True])
def test_expanding_71_point_spiral_and_skewed_csr_buckets(prefer_gpu: bool) -> None:
    idx = np.arange(71, dtype=np.float64)
    radii = 10.0 + 3.5 * idx
    angles = 0.45 * idx
    spiral_x = radii * np.cos(angles)
    spiral_y = radii * np.sin(angles)
    spiral_t = np.arange(71, dtype=np.int64) * (10 * SEC_NS)

    spiral_tc = TrajectoryCollection.from_arrays([0, 71], spiral_x, spiral_y, spiral_t, coord_mode="planar")
    for method in ("douglas_peucker", "tdtr"):
        simp_tc, mask = spiral_tc.simplify(0.5, method=method, prefer_gpu=prefer_gpu)
        assert len(mask) == 71
        assert int(np.sum(mask)) == 71
        assert simp_tc.num_points == 71

    mpd_spiral = mpd.DouglasPeuckerGeneralizer(spiral_tc.to_movingpandas(crs="EPSG:3857")).generalize(tolerance=0.5)
    assert len(mpd_spiral.trajectories[0].df) == 71

    lengths = [0, 1, 19, 96, 256, 257, 384]
    offsets = [0]
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    ts: list[np.ndarray] = []
    rng = np.random.default_rng(20260412)
    for ti_idx, length in enumerate(lengths):
        offsets.append(offsets[-1] + length)
        if length == 0:
            continue
        k = np.arange(length, dtype=np.float64)
        base_lon = -74.0 + 0.02 * ti_idx
        base_lat = 40.70 + 0.01 * ti_idx
        # Stationary block followed by moving block to exercise both staypoints and simplification across buckets.
        stationary = min(length, 40)
        lon_stat = base_lon + rng.uniform(-1e-4, 1e-4, size=stationary)
        lat_stat = base_lat + rng.uniform(-1e-4, 1e-4, size=stationary)
        rem = length - stationary
        lon_mov = base_lon + 0.001 * np.arange(1, rem + 1, dtype=np.float64)
        lat_mov = base_lat + 0.0007 * np.arange(1, rem + 1, dtype=np.float64) + 0.0003 * np.sin(0.3 * np.arange(rem))
        xs.append(np.concatenate((lon_stat, lon_mov)))
        ys.append(np.concatenate((lat_stat, lat_mov)))
        ts.append((np.arange(length, dtype=np.int64) * 30 + ti_idx * 10) * SEC_NS)

    off_arr = np.asarray(offsets, dtype=np.int64)
    x_arr = np.concatenate(xs)
    y_arr = np.concatenate(ys)
    t_arr = np.concatenate(ts)

    skew_tc = TrajectoryCollection.from_arrays(off_arr, x_arr, y_arr, t_arr, coord_mode="wgs84")
    kin = skew_tc.kinematics(prefer_gpu=prefer_gpu)
    ref_kin = _ref_kinematics("wgs84", off_arr, x_arr, y_arr, t_arr)
    np.testing.assert_allclose(kin["step_dist_m"], ref_kin["step_dist_m"], rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(kin["total_length_m"], ref_kin["total_length_m"], rtol=0.0, atol=1e-5)

    skew_tdf = TrajDataFrame(skew_tc)
    rg = skew_tdf.radius_of_gyration(prefer_gpu=prefer_gpu)
    np.testing.assert_allclose(rg, _ref_radius_of_gyration_m("wgs84", off_arr, x_arr, y_arr), rtol=0.0, atol=1e-6)

    pfs = skew_tdf.to_positionfixes()
    _, ti_sps = pfs.generate_staypoints(
        method="sliding",
        dist_threshold=100.0,
        time_threshold=5.0,
        gap_threshold=15.0,
        include_last=True,
        exclude_duplicate_pfs=False,
    )
    cg_sps = skew_tdf.generate_staypoints(
        dist_threshold=100.0,
        time_threshold=5.0,
        include_last=True,
        gap_threshold=15.0,
        prefer_gpu=prefer_gpu,
    )
    assert len(cg_sps) == len(ti_sps) and len(cg_sps) >= 4
    np.testing.assert_array_equal(cg_sps["user_id"].to_numpy(), ti_sps["user_id"].to_numpy())
    assert list(cg_sps["started_at"]) == list(ti_sps["started_at"])
    assert list(cg_sps["finished_at"]) == list(ti_sps["finished_at"])


@pytest.mark.parametrize("prefer_gpu", [False, True])
def test_movingpandas_live_kinematics_splitter_and_generalizer_parity(prefer_gpu: bool) -> None:
    # 1. Planar kinematics + ObservationGapSplitter + DouglasPeucker + TDTR against MovingPandas 0.23.0.
    planar_rows = pd.DataFrame(
        {
            "traj_id": [1] * 7 + [2] * 5,
            "x": [0.0, 10.0, 100.0, 130.0, 160.0, 200.0, 260.0, 500.0, 520.0, 540.0, 600.0, 650.0],
            "y": [0.0, 0.0, 0.0, 40.0, -25.0, 10.0, 10.0, 100.0, 135.0, 100.0, 100.0, 180.0],
            "t": pd.to_datetime(
                [0, 90, 100, 120, 140, 300, 320, 0, 15, 30, 250, 255],
                unit="s",
            ),
        }
    )
    planar_gdf = gpd.GeoDataFrame(
        planar_rows,
        geometry=gpd.points_from_xy(planar_rows["x"], planar_rows["y"]),
        crs="EPSG:3857",
    )
    mpd_planar_tc = mpd.TrajectoryCollection(planar_gdf.set_index("t"), "traj_id")
    cg_planar_tc = TrajectoryCollection.from_movingpandas(mpd_planar_tc, coord_mode="planar")

    cg_kin = cg_planar_tc.kinematics(prefer_gpu=prefer_gpu)
    for tr_i, tr in enumerate(mpd_planar_tc.trajectories):
        tr_copy = tr.copy()
        tr_copy.add_distance(overwrite=True)
        tr_copy.add_speed(overwrite=True)
        tr_copy.add_direction(overwrite=True)
        tr_copy.add_acceleration(overwrite=True)
        s = int(cg_planar_tc.traj_offsets[tr_i])
        e = int(cg_planar_tc.traj_offsets[tr_i + 1])
        np.testing.assert_allclose(cg_kin["step_dist_m"][s:e], tr_copy.df["distance"].to_numpy(), rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(cg_kin["speed_mps"][s:e], tr_copy.df["speed"].to_numpy(), rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(cg_kin["bearing_deg"][s:e], tr_copy.df["direction"].to_numpy(), rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(
            cg_kin["accel_mps2"][s:e], tr_copy.df["acceleration"].to_numpy(), rtol=0.0, atol=1e-9
        )
        assert abs(float(cg_kin["total_length_m"][tr_i]) - float(tr_copy.get_length())) < 1e-9
        assert abs(float(cg_kin["duration_s"][tr_i]) - float(tr_copy.get_duration().total_seconds())) < 1e-9

    # ObservationGapSplitter exact segment parity (including isolated 1-point fragment removal).
    mpd_split = mpd.ObservationGapSplitter(mpd_planar_tc).split(gap=dt.timedelta(seconds=100))
    cg_split = cg_planar_tc.split_by_observation_gap(dt.timedelta(seconds=100), min_points=2)
    assert cg_split.num_trajectories == len(mpd_split.trajectories)
    for sub_idx, sub_tr in enumerate(mpd_split.trajectories):
        s = int(cg_split.traj_offsets[sub_idx])
        e = int(cg_split.traj_offsets[sub_idx + 1])
        np.testing.assert_allclose(cg_split.x[s:e], sub_tr.df.geometry.x.to_numpy(), rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(cg_split.y[s:e], sub_tr.df.geometry.y.to_numpy(), rtol=0.0, atol=1e-12)
        expected_ns = sub_tr.df.index.as_unit("ns").asi8
        np.testing.assert_array_equal(cg_split.t_ns[s:e], expected_ns)

    # DouglasPeuckerGeneralizer vs TopDownTimeRatioGeneralizer exact vertex mask parity.
    # Notice trajectory 1 starts with (0,0)@(t=0), (10,0)@(t=90), (100,0)@(t=100): collinear spatially, huge TDTR lag.
    for tol in (5.0, 20.0):
        mpd_dp = mpd.DouglasPeuckerGeneralizer(mpd_planar_tc).generalize(tolerance=tol)
        cg_dp, dp_mask = cg_planar_tc.douglas_peucker(tol, prefer_gpu=prefer_gpu)
        assert dp_mask.dtype == bool
        for tr_i, dp_tr in enumerate(mpd_dp.trajectories):
            s = int(cg_dp.traj_offsets[tr_i])
            e = int(cg_dp.traj_offsets[tr_i + 1])
            np.testing.assert_allclose(cg_dp.x[s:e], dp_tr.df.geometry.x.to_numpy(), rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(cg_dp.y[s:e], dp_tr.df.geometry.y.to_numpy(), rtol=0.0, atol=1e-12)
            np.testing.assert_array_equal(cg_dp.t_ns[s:e], dp_tr.df.index.as_unit("ns").asi8)

        mpd_tdtr = mpd.TopDownTimeRatioGeneralizer(mpd_planar_tc).generalize(tolerance=tol)
        cg_tdtr, tdtr_mask = cg_planar_tc.top_down_time_ratio(tol, prefer_gpu=prefer_gpu)
        assert tdtr_mask.sum() > dp_mask.sum()
        for tr_i, tdtr_tr in enumerate(mpd_tdtr.trajectories):
            s = int(cg_tdtr.traj_offsets[tr_i])
            e = int(cg_tdtr.traj_offsets[tr_i + 1])
            np.testing.assert_allclose(cg_tdtr.x[s:e], tdtr_tr.df.geometry.x.to_numpy(), rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(cg_tdtr.y[s:e], tdtr_tr.df.geometry.y.to_numpy(), rtol=0.0, atol=1e-12)
            np.testing.assert_array_equal(cg_tdtr.t_ns[s:e], tdtr_tr.df.index.as_unit("ns").asi8)

    # 2. WGS 84 ellipsoidal kinematics parity (< 1e-6 m) against MovingPandas EPSG:4326 geodesic distances.
    geo_rows = pd.DataFrame(
        {
            "traj_id": [101, 101, 101, 101, 202, 202, 202],
            "lon": [-73.9855, -73.9850, -73.9844, -73.9839, 8.5400, 8.5405, 8.5411],
            "lat": [40.7580, 40.7584, 40.7589, 40.7593, 47.3769, 47.3773, 47.3777],
            "t": pd.to_datetime([0, 12, 30, 55, 100, 125, 175], unit="s"),
        }
    )
    geo_gdf = gpd.GeoDataFrame(
        geo_rows,
        geometry=gpd.points_from_xy(geo_rows["lon"], geo_rows["lat"]),
        crs="EPSG:4326",
    )
    mpd_geo_tc = mpd.TrajectoryCollection(geo_gdf.set_index("t"), "traj_id")
    cg_geo_tc = TrajectoryCollection.from_movingpandas(mpd_geo_tc, coord_mode="wgs84_ellipsoid")
    cg_geo_kin = cg_geo_tc.kinematics(prefer_gpu=prefer_gpu)

    for tr_i, tr in enumerate(mpd_geo_tc.trajectories):
        tr_copy = tr.copy()
        tr_copy.add_distance(overwrite=True)
        tr_copy.add_speed(overwrite=True)
        tr_copy.add_direction(overwrite=True)
        tr_copy.add_acceleration(overwrite=True)
        s = int(cg_geo_tc.traj_offsets[tr_i])
        e = int(cg_geo_tc.traj_offsets[tr_i + 1])
        np.testing.assert_allclose(
            cg_geo_kin["step_dist_m"][s:e], tr_copy.df["distance"].to_numpy(), rtol=0.0, atol=1e-6
        )
        np.testing.assert_allclose(cg_geo_kin["speed_mps"][s:e], tr_copy.df["speed"].to_numpy(), rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(
            cg_geo_kin["bearing_deg"][s:e], tr_copy.df["direction"].to_numpy(), rtol=0.0, atol=1e-6
        )
        np.testing.assert_allclose(
            cg_geo_kin["accel_mps2"][s:e], tr_copy.df["acceleration"].to_numpy(), rtol=0.0, atol=1e-6
        )
        assert abs(float(cg_geo_kin["total_length_m"][tr_i]) - float(tr_copy.get_length())) < 1e-6
        assert abs(float(cg_geo_kin["duration_s"][tr_i]) - float(tr_copy.get_duration().total_seconds())) < 1e-9

    # Verify PyArrow interchange round-trip preserves identical CSR buffers.
    arrow_tbl = cg_geo_tc.to_arrow(include_kinematics=True, prefer_gpu=prefer_gpu)
    assert isinstance(arrow_tbl, pa.Table)
    roundtrip_tc = TrajectoryCollection.from_arrow(arrow_tbl, coord_mode="wgs84_ellipsoid")
    np.testing.assert_allclose(roundtrip_tc.x, cg_geo_tc.x, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(roundtrip_tc.y, cg_geo_tc.y, rtol=0.0, atol=0.0)
    np.testing.assert_array_equal(roundtrip_tc.t_ns, cg_geo_tc.t_ns)


@pytest.mark.parametrize("prefer_gpu", [False, True])
@pytest.mark.parametrize("include_last", [False, True])
def test_trackintel_live_staypoints_parity_and_window_resets(prefer_gpu: bool, include_last: bool) -> None:
    # Multi-user WGS 84 Positionfixes with interior staypoint, transit, gap-interrupted staypoint, and trailing cluster.
    user1_lons = [
        8.54000,
        8.54012,
        8.53992,
        8.54008,  # Staypoint 1: t = 0..6 min (within ~15 m)
        8.55500,  # Transit exit at t = 7 min (~1.1 km away -> finished_at = 7 min)
        8.56000,
        8.56010,  # Pre-gap pings at t = 8, 12 min
        8.56005,
        8.55995,
        8.56012,  # Post-gap pings at t = 33, 36, 40 min (gap 21 min > 15 min resets window to t=33!)
        8.58000,  # Exit at t = 42 min -> Staypoint 2: started_at=33 min, finished_at=42 min, point_count=3
        8.59000,
        8.59008,
        8.58994,  # Trailing staypoint at t = 44, 48, 52 min (emitted iff include_last=True, finished_at=52 min)
    ]
    user1_lats = [
        47.37600,
        47.37608,
        47.37595,
        47.37604,
        47.38200,
        47.39000,
        47.39006,
        47.39002,
        47.38996,
        47.39009,
        47.40000,
        47.41000,
        47.41007,
        47.40993,
    ]
    user1_mins = [0, 2, 4, 6, 7, 8, 12, 33, 36, 40, 42, 44, 48, 52]

    # User 2: failed-duration O(N) anchor reset case on equator (`x_m = [0, 8, 12, 30]`, `t = [0, 50, 400, 600] s`)
    # with dist_threshold = 10 m and time_threshold = 7.5 min (450 s).
    # At start=0 (x=0, t=0), curr=2 (x=12, t=400) exits radius (>=10 m) with dt=400 < 450s -> fails duration!
    # O(N) `start = curr` resets anchor to idx 2 (t=400), so idx 3 (x=30, t=600) has dt=200 < 450s -> 0 staypoints.
    # A buggy `start += 1` advance would try idx 1 (x=8, t=50), keep idx 2 (dist=4 < 10), and emit [50s..600s]!
    deg_per_metre_eq = math.degrees(1.0 / 6_371_004.0)
    reset_lons = [xm * deg_per_metre_eq for xm in (0.0, 8.0, 12.0, 30.0)]
    reset_lats = [0.0, 0.0, 0.0, 0.0]
    reset_secs = [0, 50, 400, 600]

    pfs1_gdf = gpd.GeoDataFrame(
        {
            "user_id": [1] * len(user1_lons),
            "tracked_at": pd.to_datetime([m * 60 for m in user1_mins], unit="s", utc=True),
        },
        geometry=gpd.points_from_xy(user1_lons, user1_lats),
        crs="EPSG:4326",
    )
    pfs1_gdf.index.name = "id"
    ti_pfs1 = ti.Positionfixes(pfs1_gdf)
    ti_pfs1_linked, ti_sps1 = ti_pfs1.generate_staypoints(
        method="sliding",
        dist_threshold=100.0,
        time_threshold=5.0,
        gap_threshold=15.0,
        include_last=include_last,
        exclude_duplicate_pfs=False,
    )

    cg_tdf1 = TrajDataFrame.from_positionfixes(ti_pfs1, coord_mode="wgs84")
    cg_sps1 = cg_tdf1.generate_staypoints(
        dist_threshold=100.0,
        time_threshold=5.0,
        include_last=include_last,
        gap_threshold=15.0,
        prefer_gpu=prefer_gpu,
    )

    assert len(cg_sps1) == len(ti_sps1) == (3 if include_last else 2)
    np.testing.assert_array_equal(cg_sps1["user_id"].to_numpy(), ti_sps1["user_id"].to_numpy())
    assert list(cg_sps1["started_at"]) == list(ti_sps1["started_at"])
    assert list(cg_sps1["finished_at"]) == list(ti_sps1["finished_at"])

    ti_counts = (
        ti_pfs1_linked.dropna(subset=["staypoint_id"])
        .groupby("staypoint_id")
        .size()
        .reindex(ti_sps1.index)
        .to_numpy(dtype=np.int64)
    )
    np.testing.assert_array_equal(cg_sps1["point_count"].to_numpy(), ti_counts)

    for idx_sp in range(len(cg_sps1)):
        cg_pt = cg_sps1.geometry.iloc[idx_sp]
        ti_pt = ti_sps1.geometry.iloc[idx_sp]
        err_m = _ref_distance_m("wgs84", float(cg_pt.x), float(cg_pt.y), float(ti_pt.x), float(ti_pt.y))
        assert err_m < 1e-6, f"staypoint {idx_sp} centroid diverged by {err_m} m"

    # Raising gap_threshold above 21 minutes merges the pre-gap and post-gap cluster in both engines.
    _, ti_sps1_wide_gap = ti_pfs1.generate_staypoints(
        method="sliding",
        dist_threshold=100.0,
        time_threshold=5.0,
        gap_threshold=30.0,
        include_last=include_last,
        exclude_duplicate_pfs=False,
    )
    cg_sps1_wide_gap = cg_tdf1.generate_staypoints(
        dist_threshold=100.0,
        time_threshold=5.0,
        include_last=include_last,
        gap_threshold=30.0,
        prefer_gpu=prefer_gpu,
    )
    assert list(cg_sps1_wide_gap["started_at"]) == list(ti_sps1_wide_gap["started_at"])
    assert list(cg_sps1_wide_gap["finished_at"]) == list(ti_sps1_wide_gap["finished_at"])
    assert cg_sps1_wide_gap["started_at"].iloc[1] < cg_sps1["started_at"].iloc[1]

    # Verify failed-duration O(N) anchor reset against live Trackintel and planar buffer.
    pfs_reset_gdf = gpd.GeoDataFrame(
        {
            "user_id": [2] * 4,
            "tracked_at": pd.to_datetime(reset_secs, unit="s", utc=True),
        },
        geometry=gpd.points_from_xy(reset_lons, reset_lats),
        crs="EPSG:4326",
    )
    pfs_reset_gdf.index.name = "id"
    ti_pfs_reset = ti.Positionfixes(pfs_reset_gdf)
    _, ti_sps_reset = ti_pfs_reset.generate_staypoints(
        method="sliding",
        dist_threshold=10.0,
        time_threshold=7.5,
        gap_threshold=60.0,
        include_last=include_last,
        exclude_duplicate_pfs=False,
    )
    cg_sps_reset = TrajDataFrame.from_positionfixes(ti_pfs_reset).generate_staypoints(
        dist_threshold=10.0,
        time_threshold=7.5,
        include_last=include_last,
        gap_threshold=60.0,
        prefer_gpu=prefer_gpu,
    )
    assert len(ti_sps_reset) == 0
    assert len(cg_sps_reset) == 0

    planar_reset = TrajDataFrame.from_arrays(
        [0, 4],
        [0.0, 8.0, 12.0, 30.0],
        [0.0, 0.0, 0.0, 0.0],
        [s * SEC_NS for s in reset_secs],
        coord_mode="planar",
    )
    assert planar_reset.stay_locations(
        spatial_radius_m=10.0,
        stop_seconds=450.0,
        include_last=include_last,
        prefer_gpu=prefer_gpu,
    ) == []


@pytest.mark.parametrize("prefer_gpu", [False, True])
def test_skmob_metrics_entropies_flows_epr_and_map_match(prefer_gpu: bool) -> None:
    # 1. Radius of gyration (m, km, DataFrame) + random / uncorrelated (raw & normalized) / Lempel-Ziv real entropy.
    rng = np.random.default_rng(713)
    periodic_locs = np.tile(np.array([0, 1, 2, 3], dtype=np.int64), 16)
    shuffled_locs = rng.permutation(periodic_locs)
    singleton_locs = np.array([9], dtype=np.int64)
    seq_offsets = np.array([0, len(periodic_locs), len(periodic_locs) + len(shuffled_locs), 129], dtype=np.int64)
    loc_ids = np.concatenate((periodic_locs, shuffled_locs, singleton_locs))

    rand_e, unc_e, real_e = compute_location_entropies(seq_offsets, loc_ids, prefer_gpu=prefer_gpu)
    ref_rand, ref_unc, ref_real = _ref_entropies(seq_offsets, loc_ids)
    np.testing.assert_allclose(rand_e, ref_rand, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(unc_e, ref_unc, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(real_e, ref_real, rtol=0.0, atol=1e-12)
    assert abs(rand_e[0] - 2.0) < 1e-12 and abs(unc_e[0] - 2.0) < 1e-12
    assert 0.0 < real_e[0] < real_e[1] <= unc_e[1] + 1e-12
    assert (rand_e[2], unc_e[2], real_e[2]) == (0.0, 0.0, 0.0)

    tdf_ent = TrajDataFrame.from_arrays(
        [0, 6, 9],
        [0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 5.0, -5.0, 5.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        np.arange(9, dtype=np.int64) * SEC_NS,
        coord_mode="wgs84",
        traj_ids=[100, 200],
    )
    rg_m = tdf_ent.radius_of_gyration(prefer_gpu=prefer_gpu, unit="m")
    rg_km_df = tdf_ent.radius_of_gyration(prefer_gpu=prefer_gpu, unit="km", as_dataframe=True)
    np.testing.assert_allclose(
        rg_m, _ref_radius_of_gyration_m("wgs84", tdf_ent.to_arrays()["traj_offsets"], tdf_ent.to_arrays()["x"], tdf_ent.to_arrays()["y"]), rtol=0.0, atol=1e-6
    )
    np.testing.assert_allclose(rg_km_df["radius_of_gyration"].to_numpy(), np.asarray(rg_m) * 1e-3, rtol=0.0, atol=1e-9)

    norm_unc = tdf_ent.uncorrelated_entropy(normalize=True, prefer_gpu=prefer_gpu)
    raw_unc = tdf_ent.uncorrelated_entropy(normalize=False, prefer_gpu=prefer_gpu)
    raw_rand = tdf_ent.random_entropy(prefer_gpu=prefer_gpu)
    np.testing.assert_allclose(norm_unc, [u / r for u, r in zip(raw_unc, raw_rand)], rtol=0.0, atol=1e-12)

    # 2. Radiation flows: equidistant 5x5 planar grid around origin tile 0 at (0, 0) -> exact shell mass conservation!
    coords_grid = [(0.0, 0.0)] + [
        (float(gx * 1000), float(gy * 1000))
        for gx in range(-2, 3)
        for gy in range(-2, 3)
        if not (gx == 0 and gy == 0)
    ]
    tx = np.array([c[0] for c in coords_grid], dtype=np.float64)
    ty = np.array([c[1] for c in coords_grid], dtype=np.float64)
    rel = np.array([150.0 + 25.0 * ((i * 7) % 9) for i in range(len(coords_grid))], dtype=np.float64)
    outflows = np.zeros(len(coords_grid), dtype=np.float64)
    outflows[0] = 1_000.0
    outflows[5] = 420.0

    rad_triples = compute_radiation_flows(tx, ty, rel, outflows, coord_mode="planar", min_flow=0.0, prefer_gpu=prefer_gpu)
    rad_map = {(i, j): f for i, j, f in rad_triples}
    ref_rad = _ref_radiation_flows("planar", tx, ty, rel, outflows, 0.0)
    assert set(rad_map.keys()) == set(ref_rad.keys())
    for edge_key, exp_flow in ref_rad.items():
        assert abs(rad_map[edge_key] - exp_flow) < 1e-9

    sum_origin_0 = sum(f for (i, _), f in rad_map.items() if i == 0)
    sum_origin_5 = sum(f for (i, _), f in rad_map.items() if i == 5)
    assert abs(sum_origin_0 - outflows[0]) < 1e-9
    assert abs(sum_origin_5 - outflows[5]) < 1e-9

    tess_df = pd.DataFrame(
        {"tile_ID": [f"T{k}" for k in range(len(tx))], "x": tx, "y": ty, "relevance": rel, "tot_outflow": outflows}
    )
    rad_df = radiation_flows_dataframe(
        tess_df, x_col="x", y_col="y", coord_mode="planar", min_flow=0.0, prefer_gpu=prefer_gpu
    )
    assert abs(float(rad_df.loc[rad_df["origin"] == "T0", "flow"].sum()) - 1_000.0) < 1e-9

    # 3. Singly-constrained Gravity flows (power-law & exponential deterrence).
    for power_law, beta in ((True, 1.4), (False, 0.35)):
        grav_triples = compute_gravity_flows(
            tx,
            ty,
            rel,
            outflows,
            dest_exp=1.2,
            deterrence_beta=beta,
            power_law=power_law,
            coord_mode="planar",
            min_flow=0.0,
            prefer_gpu=prefer_gpu,
        )
        grav_map = {(i, j): f for i, j, f in grav_triples}
        ref_grav = _ref_gravity_flows("planar", tx, ty, rel, outflows, 1.2, beta, power_law, 0.0)
        assert set(grav_map.keys()) == set(ref_grav.keys())
        for edge_key, exp_flow in ref_grav.items():
            assert abs(grav_map[edge_key] - exp_flow) < 1e-9
        assert abs(sum(f for (i, _), f in grav_map.items() if i == 0) - 1_000.0) < 1e-9

    grav_df = gravity_flows_dataframe(
        tess_df,
        dest_exp=1.2,
        deterrence_beta=1.4,
        power_law=True,
        x_col="x",
        y_col="y",
        coord_mode="planar",
        min_flow=0.0,
        prefer_gpu=prefer_gpu,
    )
    assert abs(float(grav_df.loc[grav_df["origin"] == "T5", "flow"].sum()) - 420.0) < 1e-9

    # 4. Philox-4x32-10 Density-EPR determinism and theoretical gamma scaling.
    epr_a = simulate_epr_trajectories(
        tx,
        ty,
        rel,
        num_agents=48,
        t_start=0,
        t_end=60 * 60 * SEC_NS,
        rho=0.6,
        gamma=0.21,
        beta=0.8,
        tau_min_s=60.0,
        max_wait_s=60.0,
        spatial_exp=1.5,
        seed=9001,
        coord_mode="planar",
        prefer_gpu=prefer_gpu,
    )
    epr_b = simulate_epr_trajectories(
        tx,
        ty,
        rel,
        num_agents=48,
        t_start=0,
        t_end=60 * 60 * SEC_NS,
        rho=0.6,
        gamma=0.21,
        beta=0.8,
        tau_min_s=60.0,
        max_wait_s=60.0,
        spatial_exp=1.5,
        seed=9001,
        coord_mode="planar",
        prefer_gpu=prefer_gpu,
    )
    epr_high_gamma = simulate_epr_trajectories(
        tx,
        ty,
        rel,
        num_agents=48,
        t_start=0,
        t_end=60 * 60 * SEC_NS,
        rho=0.6,
        gamma=1.60,
        beta=0.8,
        tau_min_s=60.0,
        max_wait_s=60.0,
        spatial_exp=1.5,
        seed=9001,
        coord_mode="planar",
        prefer_gpu=prefer_gpu,
    )
    np.testing.assert_array_equal(epr_a.traj_offsets, epr_b.traj_offsets)
    np.testing.assert_array_equal(epr_a.x, epr_b.x)
    np.testing.assert_array_equal(epr_a.y, epr_b.y)
    np.testing.assert_array_equal(epr_a.t_ns, epr_b.t_ns)

    def _mean_distinct_sites(tc_epr: TrajectoryCollection) -> float:
        off = tc_epr.traj_offsets
        vals = []
        for ag in range(tc_epr.num_trajectories):
            s, e = int(off[ag]), int(off[ag + 1])
            vals.append(len(set(zip(tc_epr.x[s:e].tolist(), tc_epr.y[s:e].tolist()))))
        return float(np.mean(vals))

    assert _mean_distinct_sites(epr_a) > 1.8 * _mean_distinct_sites(epr_high_gamma)

    # 5. HMM map_match: L-turn (edge 0 -> edge 1) vs closer parallel dead-end street (edge 2).
    # Edge 0: (0, 0) -> (100, 0); Edge 1: (100, 0) -> (100, 100); Edge 2 (dead-end alley): (0, 6) -> (95, 6).
    # Initial pings sit at y = 4.0 (2 m from dead-end alley Edge 2, 4 m from Main St Edge 0), then turn north on Edge 1!
    edges = [
        (0, 1, 0.0, 0.0, 100.0, 0.0),
        (1, 2, 100.0, 0.0, 100.0, 100.0),
        (3, 4, 0.0, 6.0, 95.0, 6.0),
    ]
    mm_tc = TrajectoryCollection.from_arrays(
        [0, 6, 7],
        [20.0, 55.0, 85.0, 101.0, 99.5, 100.2, 999.0],
        [4.0, 4.0, 4.0, 25.0, 60.0, 90.0, 999.0],
        [0, 5 * SEC_NS, 10 * SEC_NS, 15 * SEC_NS, 20 * SEC_NS, 25 * SEC_NS, 0],
        coord_mode="planar",
    )
    mm_res = mm_tc.map_match(
        num_nodes=5,
        edges=edges,
        sigma_z_m=4.07,
        beta_m=5.0,
        search_radius_m=25.0,
        max_candidates=4,
        max_detour_m=200.0,
        prefer_gpu=prefer_gpu,
    )
    np.testing.assert_array_equal(mm_res["matched_edge_ids"][:6], np.array([0, 0, 0, 1, 1, 1], dtype=np.int64))
    assert mm_res["matched_edge_ids"][6] == -1
    assert math.isnan(float(mm_res["snapped_x"][6]))
    assert math.isinf(float(mm_res["log_likelihood"][1])) and float(mm_res["log_likelihood"][1]) < 0.0
    assert int(mm_res["broken_transitions"][0]) == 0
    np.testing.assert_allclose(mm_res["snapped_y"][:3], [0.0, 0.0, 0.0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(mm_res["snapped_x"][3:6], [100.0, 100.0, 100.0], rtol=0.0, atol=1e-12)

    mm_tdf_res = TrajDataFrame(mm_tc).map_match(
        num_nodes=5,
        edges=edges,
        sigma_z_m=4.07,
        beta_m=5.0,
        search_radius_m=25.0,
        max_candidates=40,
        max_detour_m=200.0,
        prefer_gpu=prefer_gpu,
    )
    np.testing.assert_array_equal(mm_tdf_res["matched_edge_ids"], mm_res["matched_edge_ids"])
    np.testing.assert_allclose(
        mm_tdf_res["snapped_x"][:6], mm_res["snapped_x"][:6], rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        mm_tdf_res["log_likelihood"][:1], mm_res["log_likelihood"][:1], rtol=0.0, atol=1e-12
    )

    # Independent exact 2-path Viterbi score check: path [0,0,0,1,1,1] has zero route-length discrepancy after projection.
    # For pings 0..3 on y=0 (d_perp = 4.0) and pings 3..6 on x=100 (d_perp = [1.0, 0.5, 0.2]):
    sigma = 4.07
    beta_m = 5.0
    d_perps = [4.0, 4.0, 4.0, 1.0, 0.5, 0.2]
    snapped_pts = [(20.0, 0.0), (55.0, 0.0), (85.0, 0.0), (100.0, 25.0), (100.0, 60.0), (100.0, 90.0)]
    raw_pts = [(20.0, 4.0), (55.0, 4.0), (85.0, 4.0), (101.0, 25.0), (99.5, 60.0), (100.2, 90.0)]
    net_steps = [35.0, 30.0, 15.0 + 25.0, 35.0, 30.0]
    exp_ll = sum(-0.5 * (dp / sigma) ** 2 for dp in d_perps) + sum(
        -(1.0 / beta_m) * abs(math.hypot(raw_pts[k + 1][0] - raw_pts[k][0], raw_pts[k + 1][1] - raw_pts[k][1]) - net_steps[k])
        for k in range(5)
    )
    assert len(snapped_pts) == 6
    assert abs(float(mm_res["log_likelihood"][0]) - exp_ll) < 1e-9

    # Geodetic WGS 84 Ellipsoid map-matching with an interior unmatched outlier recovery (`broken_transitions == 1`).
    geo_edges = [
        (0, 1, -73.9850, 40.7500, -73.9830, 40.7500),
        (1, 2, -73.9830, 40.7500, -73.9830, 40.7520),
    ]
    geo_mm_tc = TrajectoryCollection.from_arrays(
        [0, 5],
        [-73.9845, -73.9834, -73.9500, -73.98298, -73.98302],
        [40.75002, 40.74998, 40.7900, 40.7507, 40.7516],
        [0, 5 * SEC_NS, 10 * SEC_NS, 15 * SEC_NS, 20 * SEC_NS],
        coord_mode="wgs84_ellipsoid",
    )
    geo_mm = geo_mm_tc.map_match(
        num_nodes=3,
        edges=geo_edges,
        sigma_z_m=4.07,
        beta_m=5.0,
        search_radius_m=50.0,
        max_candidates=8,
        max_detour_m=400.0,
        prefer_gpu=prefer_gpu,
    )
    np.testing.assert_array_equal(geo_mm["matched_edge_ids"], np.array([0, 0, -1, 1, 1], dtype=np.int64))
    assert math.isnan(float(geo_mm["snapped_x"][2])) and math.isnan(float(geo_mm["snapped_y"][2]))
    assert int(geo_mm["broken_transitions"][0]) == 1
    assert math.isfinite(float(geo_mm["log_likelihood"][0]))


@pytest.mark.parametrize("prefer_gpu", [False, True])
def test_boundary_perturbation_guards_and_structured_error_codes(prefer_gpu: bool) -> None:
    # 1. Observation gap boundary: splits strictly on `dt > max_gap_ns`.
    gap_ns = 10 * SEC_NS
    for dt_ns, expected_trajs in ((gap_ns - 1, 1), (gap_ns, 1), (gap_ns + 1, 2)):
        tc = TrajectoryCollection.from_arrays(
            [0, 4],
            [0.0, 10.0, 20.0, 30.0],
            [0.0, 0.0, 0.0, 0.0],
            [0, SEC_NS, SEC_NS + dt_ns, 2 * SEC_NS + dt_ns],
            coord_mode="planar",
        )
        assert tc.split_by_observation_gap(10.0, min_points=2).num_trajectories == expected_trajs

    # 2. Douglas-Peucker & TDTR tolerance boundary: retains vertex strictly on `err > tolerance_m`.
    tol = 4.0
    for offset_y, expected_kept in ((tol - 1e-6, 2), (tol, 2), (tol + 1e-6, 3)):
        tc = TrajectoryCollection.from_arrays(
            [0, 3],
            [0.0, 50.0, 100.0],
            [0.0, offset_y, 0.0],
            [0, 50 * SEC_NS, 100 * SEC_NS],
            coord_mode="planar",
        )
        dp_tc, _ = tc.douglas_peucker(tol, prefer_gpu=prefer_gpu)
        tdtr_tc, _ = tc.top_down_time_ratio(tol, prefer_gpu=prefer_gpu)
        assert dp_tc.num_points == expected_kept
        assert tdtr_tc.num_points == expected_kept

    # 3. Staypoint radius (`delta_dist >= dist_threshold`), duration (`dt >= min_duration_ns`), and gap (`dt > max_gap_ns`).
    for exit_x, expected_sp in ((10.0 - 1e-6, 0), (10.0, 1), (10.0 + 1e-6, 1)):
        tdf_rad = TrajDataFrame.from_arrays(
            [0, 3],
            [0.0, 2.0, exit_x],
            [0.0, 0.0, 0.0],
            [0, 200 * SEC_NS, 400 * SEC_NS],
            coord_mode="planar",
        )
        sps = tdf_rad.stay_locations(
            spatial_radius_m=10.0, stop_seconds=300.0, include_last=False, prefer_gpu=prefer_gpu
        )
        assert len(sps) == expected_sp

    min_dur_ns = 300 * SEC_NS
    for exit_t_ns, expected_sp in ((min_dur_ns - 1, 0), (min_dur_ns, 1), (min_dur_ns + 1, 1)):
        tdf_dur = TrajDataFrame.from_arrays(
            [0, 3],
            [0.0, 1.0, 50.0],
            [0.0, 0.0, 0.0],
            [0, 100 * SEC_NS, exit_t_ns],
            coord_mode="planar",
        )
        sps = tdf_dur.stay_locations(
            spatial_radius_m=10.0, stop_seconds=300.0, include_last=False, prefer_gpu=prefer_gpu
        )
        assert len(sps) == expected_sp

    for gap_step_s, expected_start_ns in ((900, 0), (901, 901 * SEC_NS)):
        tdf_gap = TrajDataFrame.from_arrays(
            [0, 4],
            [0.0, 1.0, 2.0, 50.0],
            [0.0, 0.0, 0.0, 0.0],
            [0, gap_step_s * SEC_NS, (gap_step_s + 200) * SEC_NS, (gap_step_s + 400) * SEC_NS],
            coord_mode="planar",
        )
        sps = tdf_gap.stay_locations(
            spatial_radius_m=10.0,
            stop_seconds=300.0,
            include_last=False,
            gap_threshold=900.0,
            prefer_gpu=prefer_gpu,
        )
        assert len(sps) == 1 and sps[0][3] == expected_start_ns

    # 4. Structured MobilityError & PyMobilityError classification without regex message parsing.
    with pytest.raises(PyMobilityError) as raw_exc_info:
        TrajectoryBuffer([], [], [], [], coord_mode="planar")
    raw_err = raw_exc_info.value
    assert isinstance(raw_err, ValueError)
    assert raw_err.code == "EmptyOffsets"
    assert raw_err.refusal_class == "InvalidInput"

    classified = classify_error(raw_err)
    assert isinstance(classified, MobilityError)
    assert classified.code is ErrorCode.EmptyOffsets
    assert classified.refusal_class is RefusalClass.InvalidInput

    # Fail-closed verification: plain ValueError with spoofed message format MUST raise TypeError!
    with pytest.raises(TypeError):
        classify_error(ValueError("EmptyOffsets (InvalidInput): spoofed string message"))
    with pytest.raises(TypeError):
        classify_error(RuntimeError("unrelated failure"))

    invalid_cases = [
        (lambda: TrajectoryCollection.from_arrays([], [], [], []), ErrorCode.EmptyOffsets),
        (lambda: TrajectoryCollection.from_arrays([0, 2, 1], [0.0], [0.0], [0]), ErrorCode.NonMonotonicOffsets),
        (lambda: TrajectoryCollection.from_arrays([0, 2], [0.0], [0.0, 1.0], [0, 1]), ErrorCode.LengthMismatch),
        (
            lambda: TrajectoryCollection.from_arrays([0, 1], [float("nan")], [0.0], [0], coord_mode="planar"),
            ErrorCode.NonFiniteCoordinate,
        ),
        (
            lambda: TrajectoryCollection.from_arrays([0, 1], [0.0], [91.0], [0], coord_mode="wgs84"),
            ErrorCode.OutOfDomainGeodetic,
        ),
        (
            lambda: TrajectoryCollection.from_arrays([0, 2], [0.0, 1.0], [0.0, 1.0], [10, 9], coord_mode="planar"),
            ErrorCode.DecreasingTimestamp,
        ),
        (
            lambda: TrajectoryCollection.from_arrays([0], [], [], [], coord_mode="planar").simplify(
                -1.0, prefer_gpu=prefer_gpu
            ),
            ErrorCode.NonPositiveThreshold,
        ),
        (
            lambda: TrajectoryCollection.from_arrays([0], [], [], [], coord_mode="mars_grid"),
            ErrorCode.InvalidParameter,
        ),
    ]
    for trigger, expected_code in invalid_cases:
        with pytest.raises(MobilityError) as exc_info:
            trigger()
        assert exc_info.value.code is expected_code
        assert exc_info.value.refusal_class is RefusalClass.InvalidInput


@pytest.mark.parametrize("prefer_gpu", [False, True])
def test_trackintel_triplegs_dbscan_locations_and_trips_parity(prefer_gpu: bool) -> None:
    # 1. Differential parity against live `trackintel==1.4.2` dataset-level DBSCAN (`haversine`).
    t0 = pd.Timestamp("2026-06-01T08:00:00Z")
    sp_lons = [
        # Cluster 0: Zurich HB (3 points within ~25 m)
        8.54019,
        8.54032,
        8.54008,
        # Noise point (isolated in Oerlikon)
        8.54420,
        # Cluster 1: ETH Honggerberg (3 points within ~30 m)
        8.50670,
        8.50692,
        8.50655,
    ]
    sp_lats = [
        47.37818,
        47.37826,
        47.37810,
        47.41150,
        47.40840,
        47.40852,
        47.40831,
    ]
    starts = [t0 + pd.Timedelta(minutes=40 * i) for i in range(len(sp_lons))]
    # Staypoints 0 and 6 are 25-min activities; intermediate stops are 6-min transfer stops.
    durations_min = [25, 6, 6, 6, 6, 6, 25]
    ends = [s + pd.Timedelta(minutes=d) for s, d in zip(starts, durations_min)]

    ti_sp_gdf = gpd.GeoDataFrame(
        {
            "user_id": [1, 1, 2, 1, 2, 1, 1],
            "started_at": starts,
            "finished_at": ends,
            "geom": gpd.points_from_xy(sp_lons, sp_lats, crs="EPSG:4326"),
        },
        geometry="geom",
        crs="EPSG:4326",
    )
    ti_sp_gdf.index.name = "id"
    ti_sp = ti.Staypoints(ti_sp_gdf)
    ti_sp_labeled, ti_locs = ti.preprocessing.generate_locations(
        ti_sp,
        method="dbscan",
        epsilon=80.0,
        num_samples=2,
        distance_metric="haversine",
        agg_level="dataset",
    )

    cg_sp_labeled, cg_locs = cluster_staypoints_dbscan(
        ti_sp_gdf,
        epsilon_m=80.0,
        min_samples=2,
        coord_mode="wgs84",
        prefer_gpu=prefer_gpu,
    )

    ti_sp_aligned = ti_sp_labeled.sort_index()
    assert len(cg_locs) == ti_locs.index.nunique() == 2
    assert cg_sp_labeled["location_id"].isna().tolist() == ti_sp_aligned["location_id"].isna().tolist()
    assert cg_sp_labeled["location_id"].dropna().astype(int).tolist() == ti_sp_aligned["location_id"].dropna().astype(int).tolist()
    # Canonical relabeling: Cluster 0 covers indices {0, 1, 2}, Cluster 1 covers indices {4, 5, 6}, index 3 is NA.
    assert cg_sp_labeled["location_id"].iloc[[0, 1, 2]].tolist() == [0, 0, 0]
    assert pd.isna(cg_sp_labeled["location_id"].iloc[3])
    assert cg_sp_labeled["location_id"].iloc[[4, 5, 6]].tolist() == [1, 1, 1]

    for cid, idxs in ((0, [0, 1, 2]), (1, [4, 5, 6])):
        ti_row = ti_locs.loc[[cid]].iloc[0]
        assert abs(float(cg_locs.loc[cid, "center"].x) - float(ti_row["center"].x)) < 1e-12
        assert abs(float(cg_locs.loc[cid, "center"].y) - float(ti_row["center"].y)) < 1e-12
        assert int(cg_locs.loc[cid, "staypoint_count"]) == 3

    # 1b. Antimeridian `+-180` circular longitude mean parity against live Trackintel `generate_locations`.
    fiji_gdf = gpd.GeoDataFrame(
        {
            "user_id": [1, 2],
            "started_at": [t0, t0 + pd.Timedelta(minutes=30)],
            "finished_at": [t0 + pd.Timedelta(minutes=10), t0 + pd.Timedelta(minutes=40)],
            "geom": gpd.points_from_xy([179.99992, -179.99992], [-16.8, -16.8], crs="EPSG:4326"),
        },
        geometry="geom",
        crs="EPSG:4326",
    )
    fiji_gdf.index.name = "id"
    _, ti_fiji_locs = ti.preprocessing.generate_locations(
        ti.Staypoints(fiji_gdf),
        method="dbscan",
        epsilon=80.0,
        num_samples=2,
        distance_metric="haversine",
        agg_level="dataset",
    )
    _, cg_fiji_locs = cluster_staypoints_dbscan(
        fiji_gdf,
        epsilon_m=80.0,
        min_samples=2,
        coord_mode="wgs84",
        prefer_gpu=prefer_gpu,
    )
    assert len(cg_fiji_locs) == 1
    assert abs(abs(float(cg_fiji_locs.iloc[0]["center"].x)) - 180.0) < 1e-12
    assert abs(abs(float(cg_fiji_locs.iloc[0]["center"].x)) - abs(float(ti_fiji_locs.iloc[0]["center"].x))) < 1e-12
    assert abs(float(cg_fiji_locs.iloc[0]["center"].y) - float(ti_fiji_locs.iloc[0]["center"].y)) < 1e-12

    # 2. Triplegs extraction (`ti.Triplegs.validate` + `gap_threshold` movement splitting) against live Trackintel.
    # Staypoint 0: pings 0..3 (t=0,2,4 -> exit at t=6, dt=6 >= 5 min).
    # Movement run: pings 3..9 (t=6,7,8 -> 4-min gap -> t=12,13,14; 4 min < 5 min so never a staypoint!).
    # Staypoint 1: pings 9..13 (t=15,17,19,21, dt=6 >= 5 min).
    gap_mins = [0, 2, 4, 6, 7, 8, 12, 13, 14, 15, 17, 19, 21]
    gap_lons = [
        8.5400,
        8.54005,
        8.53995,
        8.5450,
        8.5500,
        8.5550,
        8.5600,
        8.5650,
        8.5700,
        8.5800,
        8.58005,
        8.57995,
        8.58002,
    ]
    gap_lats = [47.376] * len(gap_mins)
    gap_pfs_gdf = gpd.GeoDataFrame(
        {
            "user_id": [77] * len(gap_mins),
            "tracked_at": [t0 + pd.Timedelta(minutes=m) for m in gap_mins],
        },
        geometry=gpd.points_from_xy(gap_lons, gap_lats, crs="EPSG:4326"),
        crs="EPSG:4326",
    )
    gap_pfs_gdf.index.name = "id"
    ti_gap_pfs = ti.Positionfixes(gap_pfs_gdf)
    ti_gap_pfs_sp, ti_gap_sps = ti_gap_pfs.generate_staypoints(
        method="sliding",
        dist_threshold=50.0,
        time_threshold=5.0,
        gap_threshold=3.0,
        include_last=True,
        exclude_duplicate_pfs=False,
    )
    _, ti_gap_tpls = ti_gap_pfs_sp.generate_triplegs(ti_gap_sps, method="between_staypoints", gap_threshold=3.0)

    cg_gap_tdf = TrajDataFrame.from_positionfixes(ti_gap_pfs, coord_mode="wgs84")
    cg_gap_tpls = cg_gap_tdf.generate_triplegs(
        dist_threshold=50.0,
        time_threshold=5.0,
        include_last=True,
        gap_threshold=3.0,
        min_points=2,
        prefer_gpu=prefer_gpu,
    )
    ti.Triplegs.validate(cg_gap_tpls)
    assert len(cg_gap_tpls) == len(ti_gap_tpls) == 2
    assert cg_gap_tpls["user_id"].tolist() == ti_gap_tpls["user_id"].tolist() == [77, 77]
    assert list(cg_gap_tpls["started_at"]) == list(ti_gap_tpls["started_at"])
    assert list(cg_gap_tpls["finished_at"]) == list(ti_gap_tpls["finished_at"])
    for idx_tl in range(len(cg_gap_tpls)):
        np.testing.assert_allclose(
            np.asarray(cg_gap_tpls.geometry.iloc[idx_tl].coords),
            np.asarray(ti_gap_tpls.geometry.iloc[idx_tl].coords),
            rtol=0.0,
            atol=1e-12,
        )

    # Disabling `gap_threshold=None` keeps the 6 movement pings as a single unsplit tripleg matching Trackintel `gap_threshold=15.0`.
    _, ti_unsplit_tpls = ti_gap_pfs_sp.generate_triplegs(ti_gap_sps, method="between_staypoints", gap_threshold=15.0)
    cg_unsplit_tpls = cg_gap_tdf.generate_triplegs(
        dist_threshold=50.0,
        time_threshold=5.0,
        include_last=True,
        gap_threshold=None,
        min_points=2,
        prefer_gpu=prefer_gpu,
    )
    ti.Triplegs.validate(cg_unsplit_tpls)
    assert len(cg_unsplit_tpls) == len(ti_unsplit_tpls) == 1
    assert int(cg_unsplit_tpls.iloc[0]["user_id"]) == 77
    assert int(cg_unsplit_tpls.iloc[0]["point_count"]) == 6
    np.testing.assert_allclose(
        np.asarray(cg_unsplit_tpls.geometry.iloc[0].coords),
        np.asarray(ti_unsplit_tpls.geometry.iloc[0].coords),
        rtol=0.0,
        atol=1e-12,
    )

    # 3. Activity-delimited Trips hierarchy on both sorted and chronologically reversed Staypoints.
    user1_sp = ti_sp_gdf[ti_sp_gdf["user_id"] == 1].copy()
    trips_df = cg_gap_tdf.generate_trips(
        user1_sp,
        activity_duration_minutes=15.0,
        gap_threshold_minutes=120.0,
    )
    assert len(trips_df) == 1
    assert int(trips_df.iloc[0]["origin_staypoint_id"]) == int(user1_sp.index[0])
    assert int(trips_df.iloc[0]["destination_staypoint_id"]) == int(user1_sp.index[-1])
    assert int(trips_df.iloc[0]["tripleg_count"]) == 4

    user1_sp_rev = user1_sp.iloc[::-1].copy()
    ti.Staypoints.validate(user1_sp_rev)
    trips_rev_df = cg_gap_tdf.generate_trips(
        user1_sp_rev,
        activity_duration_minutes=15.0,
        gap_threshold_minutes=120.0,
    )
    pd.testing.assert_frame_equal(trips_rev_df, trips_df)



@pytest.mark.parametrize("prefer_gpu", [False, True])
def test_skmob_k_gyration_home_jump_waits_and_doubly_constrained_sinkhorn(prefer_gpu: bool) -> None:
    hour_ns = 3_600 * SEC_NS
    # User 0: visits Home (0, 0) 4 times at night (23:00, 01:00, 02:00, 04:00 UTC),
    #         Work (3000, 4000) [5000 m away] 4 times during day,
    #         and a remote Airport (30000, 40000) [50000 m away] once at 15:00 UTC.
    # User 1: daytime-only pings (12:00..14:00 UTC) at (1000, 2000) x3 and (1500, 2000) x1 -> fallback home (1000, 2000).
    x = [
        0.0,
        0.0,
        3000.0,
        3000.0,
        3000.0,
        3000.0,
        30000.0,
        0.0,
        0.0,
        1000.0,
        1000.0,
        1000.0,
        1500.0,
    ]
    y = [
        0.0,
        0.0,
        4000.0,
        4000.0,
        4000.0,
        4000.0,
        40000.0,
        0.0,
        0.0,
        2000.0,
        2000.0,
        2000.0,
        2000.0,
    ]
    t_ns = [
        1 * hour_ns,
        2 * hour_ns,
        9 * hour_ns,
        11 * hour_ns,
        13 * hour_ns,
        14 * hour_ns,
        15 * hour_ns,
        23 * hour_ns,
        28 * hour_ns,  # next day 04:00 UTC
        12 * hour_ns,
        13 * hour_ns,
        14 * hour_ns,
        15 * hour_ns,
    ]
    loc_ids = [1, 1, 2, 2, 2, 2, 3, 1, 1, 10, 10, 10, 20]
    tdf = TrajDataFrame.from_arrays([0, 9, 13], x, y, t_ns, coord_mode="planar", traj_ids=[101, 202])

    rg_all = tdf.radius_of_gyration(prefer_gpu=prefer_gpu)
    krg_1 = tdf.k_radius_of_gyration(k=1, loc_ids=loc_ids, prefer_gpu=prefer_gpu)
    krg_2 = tdf.k_radius_of_gyration(k=2, loc_ids=loc_ids, prefer_gpu=prefer_gpu)
    krg_5 = tdf.k_radius_of_gyration(k=5, loc_ids=loc_ids, prefer_gpu=prefer_gpu)

    assert krg_1 == [0.0, 0.0]
    # Top-2 locations for User 0 are Home (4x at (0,0)) and Work (4x at (3000,4000)) -> midpoint (1500,2000), RMS = 2500 m.
    assert abs(krg_2[0] - 2500.0) < 1e-9
    assert krg_2[0] < rg_all[0] * 0.25
    np.testing.assert_allclose(krg_5, rg_all, rtol=1e-12, atol=1e-9)

    homes = tdf.home_location(start_night_hour=22, end_night_hour=6, loc_ids=loc_ids, prefer_gpu=prefer_gpu)
    assert homes[0][0] == 1 and abs(homes[0][1] - 0.0) < 1e-12 and abs(homes[0][2] - 0.0) < 1e-12
    assert homes[1][0] == 10 and abs(homes[1][1] - 1000.0) < 1e-12 and abs(homes[1][2] - 2000.0) < 1e-12

    max_d = tdf.max_distance_from_home(start_night_hour=22, end_night_hour=6, loc_ids=loc_ids, prefer_gpu=prefer_gpu)
    np.testing.assert_allclose(max_d, [50000.0, 500.0], rtol=1e-12, atol=1e-9)

    jumps_km = tdf.jump_lengths(unit="km")
    waits_s = tdf.waiting_times()
    assert len(jumps_km) == (9 - 1) + (4 - 1) == 11
    assert len(waits_s) == 11
    assert abs(float(jumps_km[1]) - 5.0) < 1e-9  # (0,0) -> (3000,4000) = 5 km

    # Doubly-constrained Sinkhorn-Knopp Gravity: verify exact row & column marginal conservation.
    tess = pd.DataFrame(
        {
            "tile_ID": ["T0", "T1", "T2", "T3", "T4"],
            "x": [0.0, 2000.0, 5000.0, 0.0, 4000.0],
            "y": [0.0, 0.0, 1000.0, 3000.0, 3500.0],
            "tot_outflow": [300.0, 250.0, 180.0, 220.0, 150.0],
            "tot_inflow": [180.0, 270.0, 240.0, 190.0, 220.0],
        }
    )
    for power_law, beta in ((True, 1.3), (False, 0.35)):
        dc_df = doubly_constrained_gravity_flows_dataframe(
            tess,
            deterrence_beta=beta,
            power_law=power_law,
            max_iters=400,
            tol=1e-10,
            x_col="x",
            y_col="y",
            coord_mode="planar",
            min_flow=0.0,
            prefer_gpu=prefer_gpu,
        )
        out_by_orig = dc_df.groupby("origin")["flow"].sum().reindex(tess["tile_ID"], fill_value=0.0).to_numpy()
        in_by_dest = dc_df.groupby("destination")["flow"].sum().reindex(tess["tile_ID"], fill_value=0.0).to_numpy()
        np.testing.assert_allclose(out_by_orig, tess["tot_outflow"].to_numpy(), rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(in_by_dest, tess["tot_inflow"].to_numpy(), rtol=1e-6, atol=1e-5)

    with pytest.raises(MobilityError) as unbalanced_exc:
        compute_doubly_constrained_gravity_flows(
            [0.0, 1000.0],
            [0.0, 0.0],
            [100.0, 100.0],
            [100.0, 250.0],
            coord_mode="planar",
            prefer_gpu=prefer_gpu,
        )
    assert unbalanced_exc.value.code is ErrorCode.InvalidParameter


@pytest.mark.parametrize("prefer_gpu", [False, True])
def test_kalman_rts_smoother_outlier_cleaner_and_ptrail_features(prefer_gpu: bool) -> None:
    # 1. Speed-outlier filter drops a 2-ping GPS teleport spike and recovers onto the physical path.
    tc_spike = TrajectoryCollection.from_arrays(
        [0, 6],
        [0.0, 10.0, 9000.0, 9010.0, 30.0, 40.0],
        [0.0, 0.0, 9000.0, 9000.0, 0.0, 0.0],
        [0, SEC_NS, 2 * SEC_NS, 3 * SEC_NS, 4 * SEC_NS, 5 * SEC_NS],
        coord_mode="planar",
    )
    cleaned_tc, mask = tc_spike.clean_speed_outliers(25.0, prefer_gpu=prefer_gpu)
    assert mask.tolist() == [True, True, False, False, True, True]
    np.testing.assert_allclose(cleaned_tc.x, [0.0, 10.0, 30.0, 40.0])

    # 2. Constant-velocity Kalman-RTS smoother reduces noisy GPS RMSE by > 55%.
    rng = np.random.default_rng(20261204)
    n_pts = 120
    t_s = np.arange(n_pts, dtype=np.float64)
    true_x = 12.0 * t_s
    true_y = 40.0 * np.sin(0.05 * t_s)
    noisy_x = true_x + rng.normal(0.0, 8.0, size=n_pts)
    noisy_y = true_y + rng.normal(0.0, 8.0, size=n_pts)
    tc_noisy = TrajectoryCollection.from_arrays(
        [0, n_pts],
        noisy_x,
        noisy_y,
        (t_s * SEC_NS).astype(np.int64),
        coord_mode="planar",
    )
    tc_smooth = tc_noisy.smooth_kalman_rts(
        measurement_sigma_m=8.0,
        process_accel_sigma_mps2=0.5,
        prefer_gpu=prefer_gpu,
    )
    raw_rmse = float(np.sqrt(np.mean((noisy_x - true_x) ** 2 + (noisy_y - true_y) ** 2)))
    smooth_rmse = float(np.sqrt(np.mean((tc_smooth.x - true_x) ** 2 + (tc_smooth.y - true_y) ** 2)))
    assert smooth_rmse < 0.45 * raw_rmse

    # 3. PTRAIL higher-order features: cubic trajectory `x(t) = t^3` (`dt = 1s`) -> discrete jerk on interior steps = 6 m/s^3,
    #    plus a semicircle trajectory -> straightness index approaches `2 / pi`.
    t_cubic = np.arange(6, dtype=np.int64)
    x_cubic = (t_cubic.astype(np.float64)) ** 3
    y_cubic = np.zeros(6, dtype=np.float64)

    m_semi = 201
    theta = np.linspace(0.0, math.pi, m_semi)
    x_semi = 100.0 * np.cos(theta)
    y_semi = 100.0 * np.sin(theta)
    t_semi = np.arange(m_semi, dtype=np.int64) * SEC_NS

    tc_pt = TrajectoryCollection.from_arrays(
        [0, 6, 6 + m_semi],
        np.concatenate([x_cubic, x_semi]),
        np.concatenate([y_cubic, y_semi]),
        np.concatenate([t_cubic * SEC_NS, t_semi]),
        coord_mode="planar",
    )
    feat = tc_pt.ptrail_features(prefer_gpu=prefer_gpu)
    # Step speeds on `t^3`: s[1]=1, s[2]=7, s[3]=19, s[4]=37, s[5]=61
    # Step accels: a[2]=6, a[3]=12, a[4]=18, a[5]=24 -> jerk[3]=6, jerk[4]=6, jerk[5]=6!
    np.testing.assert_allclose(feat["jerk_mps3"][3:6], [6.0, 6.0, 6.0], rtol=1e-11, atol=1e-11)
    assert abs(float(feat["straightness_index"][0]) - 1.0) < 1e-12
    assert abs(float(feat["straightness_index"][1]) - (2.0 / math.pi)) < 1e-3


@pytest.mark.parametrize("prefer_gpu", [False, True])
def test_spatial_grid_indexed_map_matching_exact_parity(prefer_gpu: bool) -> None:
    rows, cols = 10, 12
    lon0, lat0 = -74.010, 40.720
    dlon, dlat = 0.0020, 0.0016
    nid = lambda r, c: r * cols + c
    edges = []
    for r in range(rows):
        for c in range(cols):
            u = nid(r, c)
            ux, uy = lon0 + c * dlon, lat0 + r * dlat
            if c + 1 < cols:
                v = nid(r, c + 1)
                vx = lon0 + (c + 1) * dlon
                edges.append((u, v, ux, uy, vx, uy))
                edges.append((v, u, vx, uy, ux, uy))
            if r + 1 < rows:
                v = nid(r + 1, c)
                vy = lat0 + (r + 1) * dlat
                edges.append((u, v, ux, uy, ux, vy))
                edges.append((v, u, ux, vy, ux, uy))

    rng = np.random.default_rng(98765)
    offsets = [0]
    xs: list[float] = []
    ys: list[float] = []
    ts: list[int] = []
    for ti_idx in range(24):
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

    tc = TrajectoryCollection.from_arrays(offsets, xs, ys, ts, coord_mode="wgs84_ellipsoid")
    res_grid = tc.map_match(
        rows * cols,
        edges,
        sigma_z_m=4.5,
        beta_m=6.0,
        search_radius_m=55.0,
        max_candidates=8,
        max_detour_m=400.0,
        prefer_gpu=prefer_gpu,
        use_spatial_grid=True,
    )
    res_brute = tc.map_match(
        rows * cols,
        edges,
        sigma_z_m=4.5,
        beta_m=6.0,
        search_radius_m=55.0,
        max_candidates=8,
        max_detour_m=400.0,
        prefer_gpu=prefer_gpu,
        use_spatial_grid=False,
    )
    np.testing.assert_array_equal(res_grid["matched_edge_ids"], res_brute["matched_edge_ids"])
    np.testing.assert_array_equal(res_grid["broken_transitions"], res_brute["broken_transitions"])
    np.testing.assert_allclose(res_grid["snapped_x"], res_brute["snapped_x"], rtol=0.0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(res_grid["snapped_y"], res_brute["snapped_y"], rtol=0.0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(res_grid["log_likelihood"], res_brute["log_likelihood"], rtol=1e-12, atol=1e-12)
