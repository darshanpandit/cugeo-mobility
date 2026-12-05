# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional upstream differential oracle parity checks against live `movingpandas` and `trackintel`.

Automatically skipped via `pytest.importorskip` when those optional dev-only packages are absent.
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pyarrow as pa
import pytest

from cugeo.mobility import Trajectories, cluster_locations

WGS84_MEAN_RADIUS_M = 6_371_008.8
SEC_NS = 1_000_000_000


def _haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(0.5 * dlat) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(0.5 * dlon) ** 2
    )
    return 2.0 * WGS84_MEAN_RADIUS_M * math.asin(math.sqrt(min(1.0, max(0.0, a))))


@pytest.mark.parametrize("prefer_gpu", [False, True])
def test_movingpandas_live_kinematics_splitter_and_generalizer_parity(prefer_gpu: bool) -> None:
    mpd = pytest.importorskip("movingpandas")
    gpd = pytest.importorskip("geopandas")
    pd = pytest.importorskip("pandas")

    # 1. Planar kinematics, ObservationGapSplitter, Douglas-Peucker, and TDTR parity.
    planar_df = pd.DataFrame(
        {
            "traj_id": [1] * 7 + [2] * 5,
            "x": [0.0, 10.0, 100.0, 130.0, 160.0, 200.0, 260.0, 500.0, 520.0, 540.0, 600.0, 650.0],
            "y": [0.0, 0.0, 0.0, 40.0, -25.0, 10.0, 10.0, 100.0, 135.0, 100.0, 100.0, 180.0],
            "t": pd.to_datetime([0, 90, 100, 120, 140, 300, 320, 0, 15, 30, 250, 255], unit="s"),
        }
    )
    planar_gdf = gpd.GeoDataFrame(
        planar_df,
        geometry=gpd.points_from_xy(planar_df["x"], planar_df["y"]),
        crs="EPSG:3857",
    )
    mpd_planar = mpd.TrajectoryCollection(planar_gdf.set_index("t"), "traj_id")
    cg_planar = Trajectories.from_arrow(pa.Table.from_pandas(planar_df, preserve_index=False), coord_mode="planar")

    kin_pts, kin_sum = cg_planar.kinematics(prefer_gpu=prefer_gpu)
    for tr_i, tr in enumerate(mpd_planar.trajectories):
        tr_c = tr.copy()
        tr_c.add_distance(overwrite=True)
        tr_c.add_speed(overwrite=True)
        tr_c.add_direction(overwrite=True)
        tr_c.add_acceleration(overwrite=True)
        s, e = int(cg_planar.traj_offsets[tr_i]), int(cg_planar.traj_offsets[tr_i + 1])
        np.testing.assert_allclose(kin_pts["step_dist_m"].to_numpy()[s:e], tr_c.df["distance"].to_numpy(), atol=1e-9)
        np.testing.assert_allclose(kin_pts["speed_mps"].to_numpy()[s:e], tr_c.df["speed"].to_numpy(), atol=1e-9)
        np.testing.assert_allclose(kin_pts["bearing_deg"].to_numpy()[s:e], tr_c.df["direction"].to_numpy(), atol=1e-9)
        np.testing.assert_allclose(kin_pts["accel_mps2"].to_numpy()[s:e], tr_c.df["acceleration"].to_numpy(), atol=1e-9)
        assert abs(float(kin_sum["total_length_m"][tr_i].as_py()) - float(tr_c.get_length())) < 1e-9
        assert abs(float(kin_sum["duration_s"][tr_i].as_py()) - float(tr_c.get_duration().total_seconds())) < 1e-9

    mpd_split = mpd.ObservationGapSplitter(mpd_planar).split(gap=dt.timedelta(seconds=100))
    cg_split = cg_planar.split_gaps(dt.timedelta(seconds=100), min_points=2)
    assert cg_split.num_trajectories == len(mpd_split.trajectories)
    for idx, sub_tr in enumerate(mpd_split.trajectories):
        s, e = int(cg_split.traj_offsets[idx]), int(cg_split.traj_offsets[idx + 1])
        np.testing.assert_allclose(cg_split.x[s:e], sub_tr.df.geometry.x.to_numpy(), atol=1e-12)
        np.testing.assert_allclose(cg_split.y[s:e], sub_tr.df.geometry.y.to_numpy(), atol=1e-12)
        np.testing.assert_array_equal(cg_split.t_ns[s:e], sub_tr.df.index.as_unit("ns").asi8)

    for tol in (5.0, 20.0):
        mpd_dp = mpd.DouglasPeuckerGeneralizer(mpd_planar).generalize(tolerance=tol)
        cg_dp, dp_mask = cg_planar.simplify(tol, method="douglas_peucker", return_mask=True, prefer_gpu=prefer_gpu)
        for tr_i, dp_tr in enumerate(mpd_dp.trajectories):
            s, e = int(cg_dp.traj_offsets[tr_i]), int(cg_dp.traj_offsets[tr_i + 1])
            np.testing.assert_allclose(cg_dp.x[s:e], dp_tr.df.geometry.x.to_numpy(), atol=1e-12)
            np.testing.assert_allclose(cg_dp.y[s:e], dp_tr.df.geometry.y.to_numpy(), atol=1e-12)
            np.testing.assert_array_equal(cg_dp.t_ns[s:e], dp_tr.df.index.as_unit("ns").asi8)

        mpd_tdtr = mpd.TopDownTimeRatioGeneralizer(mpd_planar).generalize(tolerance=tol)
        cg_tdtr, tdtr_mask = cg_planar.simplify(tol, method="tdtr", return_mask=True, prefer_gpu=prefer_gpu)
        assert tdtr_mask.sum() > dp_mask.sum()
        for tr_i, tdtr_tr in enumerate(mpd_tdtr.trajectories):
            s, e = int(cg_tdtr.traj_offsets[tr_i]), int(cg_tdtr.traj_offsets[tr_i + 1])
            np.testing.assert_allclose(cg_tdtr.x[s:e], tdtr_tr.df.geometry.x.to_numpy(), atol=1e-12)
            np.testing.assert_allclose(cg_tdtr.y[s:e], tdtr_tr.df.geometry.y.to_numpy(), atol=1e-12)
            np.testing.assert_array_equal(cg_tdtr.t_ns[s:e], tdtr_tr.df.index.as_unit("ns").asi8)

    # 2. WGS 84 ellipsoidal kinematics parity (< 1e-6 m) against MovingPandas EPSG:4326.
    geo_df = pd.DataFrame(
        {
            "traj_id": [101, 101, 101, 101, 202, 202, 202],
            "lon": [-73.9855, -73.9850, -73.9844, -73.9839, 8.5400, 8.5405, 8.5411],
            "lat": [40.7580, 40.7584, 40.7589, 40.7593, 47.3769, 47.3773, 47.3777],
            "t": pd.to_datetime([0, 12, 30, 55, 100, 125, 175], unit="s"),
        }
    )
    geo_gdf = gpd.GeoDataFrame(
        geo_df,
        geometry=gpd.points_from_xy(geo_df["lon"], geo_df["lat"]),
        crs="EPSG:4326",
    )
    mpd_geo = mpd.TrajectoryCollection(geo_gdf.set_index("t"), "traj_id")
    cg_geo = Trajectories.from_arrow(pa.Table.from_pandas(geo_df, preserve_index=False), coord_mode="wgs84_ellipsoid")
    geo_pts, geo_sum = cg_geo.kinematics(prefer_gpu=prefer_gpu)

    for tr_i, tr in enumerate(mpd_geo.trajectories):
        tr_c = tr.copy()
        tr_c.add_distance(overwrite=True)
        tr_c.add_speed(overwrite=True)
        tr_c.add_direction(overwrite=True)
        tr_c.add_acceleration(overwrite=True)
        s, e = int(cg_geo.traj_offsets[tr_i]), int(cg_geo.traj_offsets[tr_i + 1])
        np.testing.assert_allclose(geo_pts["step_dist_m"].to_numpy()[s:e], tr_c.df["distance"].to_numpy(), atol=1e-6)
        np.testing.assert_allclose(geo_pts["speed_mps"].to_numpy()[s:e], tr_c.df["speed"].to_numpy(), atol=1e-6)
        np.testing.assert_allclose(geo_pts["bearing_deg"].to_numpy()[s:e], tr_c.df["direction"].to_numpy(), atol=1e-6)
        np.testing.assert_allclose(geo_pts["accel_mps2"].to_numpy()[s:e], tr_c.df["acceleration"].to_numpy(), atol=1e-6)
        assert abs(float(geo_sum["total_length_m"][tr_i].as_py()) - float(tr_c.get_length())) < 1e-6


@pytest.mark.parametrize("prefer_gpu", [False, True])
@pytest.mark.parametrize("include_last", [False, True])
def test_trackintel_live_staypoints_triplegs_and_dbscan_parity(prefer_gpu: bool, include_last: bool) -> None:
    ti = pytest.importorskip("trackintel")
    gpd = pytest.importorskip("geopandas")
    pd = pytest.importorskip("pandas")

    # 1. Sliding-window staypoints with gap resets and failed-duration O(N) anchor reset.
    user1_lons = [
        8.54000, 8.54012, 8.53992, 8.54008, 8.55500, 8.56000, 8.56010,
        8.56005, 8.55995, 8.56012, 8.58000, 8.59000, 8.59008, 8.58994,
    ]
    user1_lats = [
        47.37600, 47.37608, 47.37595, 47.37604, 47.38200, 47.39000, 47.39006,
        47.39002, 47.38996, 47.39009, 47.40000, 47.41000, 47.41007, 47.40993,
    ]
    user1_mins = [0, 2, 4, 6, 7, 8, 12, 33, 36, 40, 42, 44, 48, 52]

    pfs_df = pd.DataFrame(
        {
            "user_id": [1] * len(user1_lons),
            "lon": user1_lons,
            "lat": user1_lats,
            "tracked_at": pd.to_datetime([m * 60 for m in user1_mins], unit="s", utc=True),
        }
    )
    pfs_gdf = gpd.GeoDataFrame(
        pfs_df[["user_id", "tracked_at"]],
        geometry=gpd.points_from_xy(user1_lons, user1_lats),
        crs="EPSG:4326",
    )
    pfs_gdf.index.name = "id"
    ti_pfs_linked, ti_sps = ti.Positionfixes(pfs_gdf).generate_staypoints(
        method="sliding",
        dist_threshold=100.0,
        time_threshold=5.0,
        gap_threshold=15.0,
        include_last=include_last,
        exclude_duplicate_pfs=False,
    )

    cg_traj = Trajectories.from_arrow(pa.Table.from_pandas(pfs_df, preserve_index=False), coord_mode="wgs84")
    cg_sps = cg_traj.staypoints(100.0, 5.0 * 60.0, max_gap=15.0 * 60.0, include_last=include_last, prefer_gpu=prefer_gpu)

    assert cg_sps.num_rows == len(ti_sps) == (3 if include_last else 2)
    np.testing.assert_array_equal(cg_sps["traj_id"].to_numpy(), ti_sps["user_id"].to_numpy())
    np.testing.assert_array_equal(cg_sps["started_at_ns"].to_numpy(), ti_sps["started_at"].dt.as_unit("ns").astype("int64").to_numpy())
    np.testing.assert_array_equal(cg_sps["finished_at_ns"].to_numpy(), ti_sps["finished_at"].dt.as_unit("ns").astype("int64").to_numpy())

    ti_counts = ti_pfs_linked.dropna(subset=["staypoint_id"]).groupby("staypoint_id").size().reindex(ti_sps.index).to_numpy(dtype=np.int64)
    np.testing.assert_array_equal(cg_sps["point_count"].to_numpy(), ti_counts)

    for idx_sp in range(cg_sps.num_rows):
        ti_pt = ti_sps.geometry.iloc[idx_sp]
        err_m = _haversine_m(float(cg_sps["x"][idx_sp].as_py()), float(cg_sps["y"][idx_sp].as_py()), float(ti_pt.x), float(ti_pt.y))
        assert err_m < 1e-6

    # 2. Live Trackintel DBSCAN location clustering + Fiji +-180 circular longitude mean parity.
    t0 = pd.Timestamp("2026-06-01T08:00:00Z")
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
    _, cg_fiji_locs = cluster_locations([179.99992, -179.99992], [-16.8, -16.8], epsilon_m=80.0, min_samples=2, coord_mode="wgs84", prefer_gpu=prefer_gpu)
    assert cg_fiji_locs.num_rows == ti_fiji_locs.index.nunique() == 1
    assert abs(abs(float(cg_fiji_locs["center_x"][0].as_py())) - abs(float(ti_fiji_locs.iloc[0]["center"].x))) < 1e-12
    assert abs(float(cg_fiji_locs["center_y"][0].as_py()) - float(ti_fiji_locs.iloc[0]["center"].y)) < 1e-12

    # 3. Live Trackintel triplegs parity with gap splitting.
    gap_mins = [0, 2, 4, 6, 7, 8, 12, 13, 14, 15, 17, 19, 21]
    gap_lons = [8.5400, 8.54005, 8.53995, 8.5450, 8.5500, 8.5550, 8.5600, 8.5650, 8.5700, 8.5800, 8.58005, 8.57995, 8.58002]
    gap_lats = [47.376] * len(gap_mins)
    gap_df = pd.DataFrame(
        {
            "user_id": [77] * len(gap_mins),
            "lon": gap_lons,
            "lat": gap_lats,
            "tracked_at": [t0 + pd.Timedelta(minutes=m) for m in gap_mins],
        }
    )
    gap_gdf = gpd.GeoDataFrame(gap_df[["user_id", "tracked_at"]], geometry=gpd.points_from_xy(gap_lons, gap_lats, crs="EPSG:4326"), crs="EPSG:4326")
    gap_gdf.index.name = "id"
    ti_gap_pfs_sp, ti_gap_sps = ti.Positionfixes(gap_gdf).generate_staypoints(
        method="sliding", dist_threshold=50.0, time_threshold=5.0, gap_threshold=3.0, include_last=True, exclude_duplicate_pfs=False
    )
    _, ti_tpls = ti_gap_pfs_sp.generate_triplegs(ti_gap_sps, method="between_staypoints", gap_threshold=3.0)

    cg_gap = Trajectories.from_arrow(pa.Table.from_pandas(gap_df, preserve_index=False), coord_mode="wgs84")
    cg_tpls = cg_gap.triplegs(50.0, 5.0 * 60.0, max_gap=3.0 * 60.0, include_last=True, min_points=2, prefer_gpu=prefer_gpu)
    assert cg_tpls.num_trajectories == len(ti_tpls) == 2
    assert cg_tpls.traj_ids.tolist() == ti_tpls["user_id"].tolist() == [77, 77]
    for idx_tl in range(cg_tpls.num_trajectories):
        s, e = int(cg_tpls.traj_offsets[idx_tl]), int(cg_tpls.traj_offsets[idx_tl + 1])
        cg_coords = np.column_stack((cg_tpls.x[s:e], cg_tpls.y[s:e]))
        ti_coords = np.asarray(ti_tpls.geometry.iloc[idx_tl].coords)
        np.testing.assert_allclose(cg_coords, ti_coords, atol=1e-12)
