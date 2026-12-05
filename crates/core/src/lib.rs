// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `cugeo-mobility-core`: segmented CSR trajectory representation and parallel host reference algorithms.

pub mod arrow_ffi;
pub mod buffer;
pub mod epr;
pub mod error;
pub mod geodesy;
pub mod io;
pub mod kalman_ptrail;
pub mod kinematics;
pub mod mapmatch;
pub mod simplify;
pub mod skmob;
pub mod skmob_ext;
pub mod spatial_grid;
pub mod staypoints;
pub mod trackintel;

pub use arrow_ffi::{
    coord_mode_from_str, coord_mode_to_str, export_record_batch_ffi, flows_to_record_batch,
    import_record_batch_ffi, kinematics_points_to_record_batch, kinematics_summary_to_record_batch,
    locations_to_record_batch, map_match_to_record_batch, ptrail_points_to_record_batch,
    ptrail_summary_to_record_batch, record_batch_to_trajectory_buffer, staypoints_to_record_batch,
    trajectory_buffer_to_record_batch, trips_to_record_batch, ArrowArray, ArrowDeviceArray,
    ArrowSchema, DeviceTrajectoryDescriptor, FFI_ArrowArray, FFI_ArrowSchema, ARROW_DEVICE_CPU,
    ARROW_DEVICE_CUDA, COORD_MODE_METADATA_KEY,
};
pub use buffer::{TrajectoryBuffer, TrajectorySlice};
pub use epr::{generate_epr_trajectories, philox4x32_10, EprParams};
pub use error::{ErrorCode, MobilityError, RefusalClass, Result};
pub use geodesy::CoordMode;
pub use io::{
    read_record_batches_parquet, read_tiles_parquet, read_trajectories_parquet,
    write_record_batch_parquet, write_trajectories_parquet, ParquetColumnSpec, TileTable,
};
pub use kalman_ptrail::{
    clean_speed_outliers, compute_ptrail_features, smooth_kalman_rts, PtrailFeatures,
};
pub use kinematics::{compute_kinematics, split_by_observation_gap, KinematicsResult};
pub use mapmatch::{
    map_match_trajectories, CandidateMatch, MapMatchConfig, MapMatchResult, RoadEdge,
    RoadNetworkCsr, UNMATCHED_EDGE_ID,
};
pub use simplify::{simplify_trajectories, SimplifyMethod};
pub use skmob::{
    gravity_flows_singly_constrained, location_entropies, radiation_flows, radius_of_gyration_m,
};
pub use skmob_ext::{
    gravity_flows_doubly_constrained, home_locations, jump_lengths_and_waiting_times,
    k_radius_of_gyration_m, max_distance_from_home_m,
};
pub use spatial_grid::{
    find_candidates_indexed, map_match_trajectories_indexed, RoadSpatialGridCsr,
    DEFAULT_MAX_GRID_CELLS,
};
pub use staypoints::{detect_staypoints, detect_staypoints_with_gap, StayPoint};
pub use trackintel::{
    canonicalize_dbscan_labels, cluster_staypoints_dbscan, generate_triplegs,
    generate_triplegs_with_gap, generate_trips, LocationCluster, TripRecord,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csr_validation_rejects_malformed_inputs_by_error_code() {
        let err = TrajectoryBuffer::new(vec![], vec![], vec![], vec![], None, CoordMode::PlanarMetres).unwrap_err();
        assert_eq!(err.code, ErrorCode::EmptyOffsets);
        assert_eq!(err.refusal_class, RefusalClass::InvalidInput);

        let err = TrajectoryBuffer::new(
            vec![0, 2, 1],
            vec![0.0],
            vec![0.0],
            vec![0],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::NonMonotonicOffsets);

        let err = TrajectoryBuffer::new(
            vec![0, 2],
            vec![0.0, 1.0],
            vec![95.0, 10.0],
            vec![0, 1],
            None,
            CoordMode::Wgs84Sphere,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::OutOfDomainGeodetic);

        let err = TrajectoryBuffer::new(
            vec![0, 2],
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            vec![10, 5],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::DecreasingTimestamp);
    }

    #[test]
    fn kinematics_and_gap_splitter_verify_bearing_dt_acceleration_and_duration() {
        // Traj 0: empty
        // Traj 1: singleton at (5, 5)
        // Traj 2: (0,0)@0s -> (30,40)@10s [50m, 5m/s] -> (90,120)@15s [100m, 20m/s, accel=+3m/s^2]
        //         -> (90,120)@120s [0m, 0m/s, accel=-20/105 m/s^2] -> (90,120)@120s [dt=0, 0m/s]
        let sec = 1_000_000_000_i64;
        let buf = TrajectoryBuffer::new(
            vec![0, 0, 1, 6],
            vec![5.0, 0.0, 30.0, 90.0, 90.0, 90.0],
            vec![5.0, 0.0, 40.0, 120.0, 120.0, 120.0],
            vec![sec, 0, 10 * sec, 15 * sec, 120 * sec, 120 * sec],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap();

        let kin = compute_kinematics(&buf);
        assert_eq!(kin.total_length_m[0], 0.0);
        assert_eq!(kin.total_length_m[1], 0.0);
        assert!((kin.total_length_m[2] - 150.0).abs() < 1e-12);

        assert_eq!(kin.duration_s[0], 0.0);
        assert_eq!(kin.duration_s[1], 0.0);
        assert!((kin.duration_s[2] - 120.0).abs() < 1e-12);

        // Singleton defaults.
        assert_eq!(kin.step_dist_m[0], 0.0);
        assert_eq!(kin.dt_s[0], 0.0);
        assert_eq!(kin.speed_mps[0], 0.0);
        assert_eq!(kin.accel_mps2[0], 0.0);
        assert_eq!(kin.bearing_deg[0], 0.0);

        // Exact planar bearing atan2(30, 40) = 36.86989764584402 deg propagated to initial ping.
        let expected_bearing = 30.0_f64.atan2(40.0).to_degrees();
        assert!((expected_bearing - 36.869_897_645_844_02).abs() < 1e-12);
        assert!((kin.bearing_deg[1] - expected_bearing).abs() < 1e-12);
        assert!((kin.bearing_deg[2] - expected_bearing).abs() < 1e-12);
        assert!((kin.bearing_deg[3] - expected_bearing).abs() < 1e-12);
        assert_eq!(kin.bearing_deg[4], 0.0);
        assert_eq!(kin.bearing_deg[5], 0.0);

        // Exact step dt_s, speed_mps, and signed accel_mps2.
        assert_eq!(kin.dt_s[1], 0.0);
        assert!((kin.dt_s[2] - 10.0).abs() < 1e-12);
        assert!((kin.dt_s[3] - 5.0).abs() < 1e-12);
        assert!((kin.dt_s[4] - 105.0).abs() < 1e-12);
        assert_eq!(kin.dt_s[5], 0.0);

        assert!((kin.speed_mps[1] - 5.0).abs() < 1e-12);
        assert!((kin.speed_mps[2] - 5.0).abs() < 1e-12);
        assert!((kin.speed_mps[3] - 20.0).abs() < 1e-12);
        assert_eq!(kin.speed_mps[4], 0.0);
        assert_eq!(kin.speed_mps[5], 0.0);

        assert_eq!(kin.accel_mps2[1], 0.0);
        assert!((kin.accel_mps2[2] - 0.0).abs() < 1e-12);
        assert!((kin.accel_mps2[3] - 3.0).abs() < 1e-12); // (20 - 5) / 5 = +3 m/s^2
        assert!((kin.accel_mps2[4] - (-20.0 / 105.0)).abs() < 1e-12);
        assert_eq!(kin.accel_mps2[5], 0.0);

        // Exact gap threshold boundary: gap == 105s does not split at max_gap_ns = 105s, splits at 105s - 1ns.
        let unsplit = split_by_observation_gap(&buf, 105 * sec, 2).unwrap();
        assert_eq!(unsplit.num_trajectories(), 1);
        assert_eq!(unsplit.traj_offsets(), &[0, 5]);

        let split = split_by_observation_gap(&buf, 105 * sec - 1, 2).unwrap();
        assert_eq!(split.num_trajectories(), 2);
        assert_eq!(split.traj_offsets(), &[0, 3, 5]);
    }

    #[test]
    fn staypoints_enforces_exact_trackintel_sliding_thresholds_and_gap_resets() {
        let sec = 1_000_000_000_i64;
        // Cluster around (10, 20) over points 0..4, exiting to (500, 500) at curr=4 (`t = 700s`).
        let buf = TrajectoryBuffer::new(
            vec![0, 5],
            vec![10.0, 12.0, 8.0, 10.0, 500.0],
            vec![20.0, 19.0, 21.0, 20.0, 500.0],
            vec![0, 200 * sec, 400 * sec, 600 * sec, 700 * sec],
            Some(vec![42]),
            CoordMode::PlanarMetres,
        )
        .unwrap();

        // Exact duration boundary: `t[curr] - t[start] == 700s` emits at `min_duration_ns = 700s`, drops at `700s + 1`.
        let sp = detect_staypoints(&buf, 25.0, 700 * sec, false).unwrap();
        assert_eq!(sp.len(), 1);
        assert_eq!(sp[0].traj_id, 42);
        assert_eq!(sp[0].point_count, 4);
        assert!((sp[0].x - 10.0).abs() < 1e-12);
        assert!((sp[0].y - 20.0).abs() < 1e-12);
        assert_eq!(sp[0].started_at_ns, 0);
        assert_eq!(sp[0].finished_at_ns, 700 * sec);
        assert_eq!(sp[0].start_offset, 0);
        assert_eq!(sp[0].end_offset, 4);

        let sp_short = detect_staypoints(&buf, 25.0, 700 * sec + 1, false).unwrap();
        assert!(sp_short.is_empty());

        // Exact spatial distance boundary (`d >= dist_threshold_m` exits cluster; `d < dist_threshold_m` stays in cluster).
        let boundary_buf = TrajectoryBuffer::new(
            vec![0, 3],
            vec![0.0, 24.999, 25.0],
            vec![0.0, 0.0, 0.0],
            vec![0, 300 * sec, 500 * sec],
            Some(vec![9]),
            CoordMode::PlanarMetres,
        )
        .unwrap();

        let sp_exact_dist = detect_staypoints(&boundary_buf, 25.0, 500 * sec, false).unwrap();
        assert_eq!(sp_exact_dist.len(), 1);
        assert_eq!(sp_exact_dist[0].point_count, 2);
        assert!((sp_exact_dist[0].x - 12.4995).abs() < 1e-12);
        assert_eq!(sp_exact_dist[0].started_at_ns, 0);
        assert_eq!(sp_exact_dist[0].finished_at_ns, 500 * sec);
        assert_eq!(sp_exact_dist[0].start_offset, 0);
        assert_eq!(sp_exact_dist[0].end_offset, 2);

        // When `dist_threshold_m = 25.001`, `d = 25.0 < threshold` stays in cluster: empty without `include_last`,
        // trailing 3-point staypoint with `include_last = true` at exact `dt == min_duration_ns`.
        assert!(detect_staypoints(&boundary_buf, 25.001, 500 * sec, false).unwrap().is_empty());
        let sp_trailing = detect_staypoints(&boundary_buf, 25.001, 500 * sec, true).unwrap();
        assert_eq!(sp_trailing.len(), 1);
        assert_eq!(sp_trailing[0].point_count, 3);
        assert_eq!(sp_trailing[0].finished_at_ns, 500 * sec);
        assert_eq!(sp_trailing[0].end_offset, 3);
        assert!(detect_staypoints(&boundary_buf, 25.001, 500 * sec + 1, true).unwrap().is_empty());

        // Linear `start = curr` advance when `d >= dist_threshold_m` without meeting `min_duration_ns`.
        let step_advance_buf = TrajectoryBuffer::new(
            vec![0, 5],
            vec![0.0, 8.0, 12.0, 12.0, 50.0],
            vec![0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0, 100 * sec, 400 * sec, 700 * sec, 800 * sec],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap();
        assert!(detect_staypoints(&step_advance_buf, 10.0, 500 * sec, true).unwrap().is_empty());

        // `detect_staypoints_with_gap`: consecutive step `== max_gap_ns` preserves window; `max_gap_ns - 1` resets `start = curr`.
        let sp_gap_ok = detect_staypoints_with_gap(&buf, 25.0, 500 * sec, Some(200 * sec), false).unwrap();
        assert_eq!(sp_gap_ok.len(), 1);
        let sp_gap_reset = detect_staypoints_with_gap(&buf, 25.0, 500 * sec, Some(200 * sec - 1), false).unwrap();
        assert!(sp_gap_reset.is_empty());

        assert_eq!(
            detect_staypoints_with_gap(&buf, 25.0, 500 * sec, Some(0), false).unwrap_err().code,
            ErrorCode::NonPositiveThreshold
        );
    }

    #[test]
    fn douglas_peucker_and_tdtr_enforce_strict_tolerance_boundary_and_temporal_residuals() {
        let sec = 1_000_000_000_i64;
        // Straight spatial line from (0,0) to (100,0), with point 1 at x=10 at t=90s.
        let lag_buf = TrajectoryBuffer::new(
            vec![0, 3],
            vec![0.0, 10.0, 100.0],
            vec![0.0, 0.0, 0.0],
            vec![0, 90 * sec, 100 * sec],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap();

        let (dp, dp_mask) = simplify_trajectories(&lag_buf, 5.0, SimplifyMethod::DouglasPeucker).unwrap();
        assert_eq!(dp.num_points(), 2);
        assert_eq!(dp_mask, vec![true, false, true]);

        let (tdtr, tdtr_mask) = simplify_trajectories(&lag_buf, 5.0, SimplifyMethod::TopDownTimeRatio).unwrap();
        assert_eq!(tdtr.num_points(), 3);
        assert_eq!(tdtr_mask, vec![true, true, true]);

        // Exact boundary `max_err == tolerance_m` (5.0 m) drops interior vertex because condition is `max_err > tolerance_m`.
        let exact_tol_buf = TrajectoryBuffer::new(
            vec![0, 3],
            vec![0.0, 50.0, 100.0],
            vec![0.0, 5.0, 0.0],
            vec![0, 50 * sec, 100 * sec],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap();
        for method in [SimplifyMethod::DouglasPeucker, SimplifyMethod::TopDownTimeRatio] {
            let (dropped, mask) = simplify_trajectories(&exact_tol_buf, 5.0, method).unwrap();
            assert_eq!(dropped.num_points(), 2);
            assert_eq!(mask, vec![true, false, true]);
        }

        // `max_err == tolerance_m + 1e-6` keeps the interior vertex under both methods.
        let above_tol_buf = TrajectoryBuffer::new(
            vec![0, 3],
            vec![0.0, 50.0, 100.0],
            vec![0.0, 5.0 + 1e-6, 0.0],
            vec![0, 50 * sec, 100 * sec],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap();
        for method in [SimplifyMethod::DouglasPeucker, SimplifyMethod::TopDownTimeRatio] {
            let (kept, mask) = simplify_trajectories(&above_tol_buf, 5.0, method).unwrap();
            assert_eq!(kept.num_points(), 3);
            assert_eq!(mask, vec![true, true, true]);
        }
    }

    #[test]
    fn skmob_gyration_entropies_radiation_ties_and_gravity_models() {
        // Off-origin 4-point rectangle `(100 +- 3, 200 +- 4)` -> distance to centroid `(100, 200)` is 5m at every point -> r_g = 5.0 m.
        let buf = TrajectoryBuffer::new(
            vec![0, 4],
            vec![103.0, 97.0, 103.0, 97.0],
            vec![204.0, 204.0, 196.0, 196.0],
            vec![1, 2, 3, 4],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap();
        let rg = radius_of_gyration_m(&buf);
        assert!((rg[0] - 5.0).abs() < 1e-12);

        // Skewed sequence `[1, 1, 1, 2]` distinguishes random (1 bit), uncorrelated (~0.8113 bits), and LZ real entropy (4/3 bits).
        let (re, ue, lze) = location_entropies(&[0, 4], &[1, 1, 1, 2]).unwrap();
        let expected_ue = -0.75 * 0.75_f64.log2() - 0.25 * 0.25_f64.log2();
        assert!((re[0] - 1.0).abs() < 1e-12);
        assert!((ue[0] - expected_ue).abs() < 1e-12);
        assert!((lze[0] - (4.0 / 3.0)).abs() < 1e-12);

        // Radiation model with 4 equidistant cardinal destinations at d = 1000 m around (0, 0) plus an outer tile at d = 2000 m.
        let cardinal_flows = radiation_flows(
            CoordMode::PlanarMetres,
            &[0.0, 1000.0, -1000.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0, 1000.0, -1000.0],
            &[100.0, 100.0, 200.0, 300.0, 400.0],
            &[500.0, 0.0, 0.0, 0.0, 0.0],
            0.0,
        )
        .unwrap();
        assert_eq!(cardinal_flows.len(), 4);
        let sum_cardinal: f64 = cardinal_flows.iter().map(|&(_, _, f)| f).sum();
        assert!((sum_cardinal - 500.0).abs() < 1e-9);
        for &(i, j, f) in &cardinal_flows {
            assert_eq!(i, 0);
            let expected_f = 0.5 * [100.0, 100.0, 200.0, 300.0, 400.0][j];
            assert!((f - expected_f).abs() < 1e-9);
        }

        let multi_shell_flows = radiation_flows(
            CoordMode::PlanarMetres,
            &[0.0, 1000.0, -1000.0, 0.0, 0.0, 2000.0],
            &[0.0, 0.0, 0.0, 1000.0, -1000.0, 0.0],
            &[100.0, 150.0, 150.0, 150.0, 150.0, 300.0],
            &[600.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            0.0,
        )
        .unwrap();
        let sum_multi_shell: f64 = multi_shell_flows.iter().map(|&(_, _, f)| f).sum();
        assert!((sum_multi_shell - 600.0).abs() < 1e-9);

        // Singly-constrained Gravity model: verify both power-law (`d_km^(-beta)`) and exponential (`exp(-beta * d_km)`) weights and outflow conservation.
        let grav_pow = gravity_flows_singly_constrained(
            CoordMode::PlanarMetres,
            &[0.0, 1000.0, 2000.0],
            &[0.0, 0.0, 0.0],
            &[10.0, 4.0, 9.0],
            &[110.0, 0.0, 0.0],
            0.5,
            2.0,
            true,
            0.0,
        )
        .unwrap();
        // `w_1 = 4^0.5 * 1^(-2) = 2.0`, `w_2 = 9^0.5 * 2^(-2) = 0.75`, `sum_w = 2.75` -> flows = `[80.0, 30.0]`.
        assert_eq!(grav_pow.len(), 2);
        let sum_grav_pow: f64 = grav_pow.iter().map(|&(_, _, f)| f).sum();
        assert!((sum_grav_pow - 110.0).abs() < 1e-9);
        assert!((grav_pow[0].2 - 80.0).abs() < 1e-9);
        assert!((grav_pow[1].2 - 30.0).abs() < 1e-9);

        let grav_pow_filtered = gravity_flows_singly_constrained(
            CoordMode::PlanarMetres,
            &[0.0, 1000.0, 2000.0],
            &[0.0, 0.0, 0.0],
            &[10.0, 4.0, 9.0],
            &[110.0, 0.0, 0.0],
            0.5,
            2.0,
            true,
            50.0,
        )
        .unwrap();
        assert_eq!(grav_pow_filtered.len(), 1);
        assert_eq!(grav_pow_filtered[0].1, 1);

        let grav_exp = gravity_flows_singly_constrained(
            CoordMode::PlanarMetres,
            &[0.0, 1000.0, 2000.0],
            &[0.0, 0.0, 0.0],
            &[10.0, 4.0, 9.0],
            &[110.0, 0.0, 0.0],
            0.5,
            0.5,
            false,
            0.0,
        )
        .unwrap();
        assert_eq!(grav_exp.len(), 2);
        let w1_exp = 2.0 * (-0.5_f64).exp();
        let w2_exp = 3.0 * (-1.0_f64).exp();
        let sum_grav_exp: f64 = grav_exp.iter().map(|&(_, _, f)| f).sum();
        assert!((sum_grav_exp - 110.0).abs() < 1e-9);
        assert!((grav_exp[0].2 - 110.0 * w1_exp / (w1_exp + w2_exp)).abs() < 1e-9);
        assert!((grav_exp[1].2 - 110.0 * w2_exp / (w1_exp + w2_exp)).abs() < 1e-9);
    }
}
