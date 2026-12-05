// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live GPU differential oracle gate for `cugeo-mobility-cuda`.
//!
//! Exit codes:
//! - `0`: All GPU kernels and zero-DtoH `DeviceTrajectoryBuffer` pipelines matched CPU references.
//! - `77`: No capable CUDA driver/GPU present (`RefusalClass::MissingCapability`); reported as `SKIP`.
//! - `1`: Compilation, runtime, or numerical parity failure.

use cugeo_mobility_core::{
    clean_speed_outliers, cluster_staypoints_dbscan, compute_kinematics, compute_ptrail_features,
    geodesy::distance_m, generate_epr_trajectories, gravity_flows_doubly_constrained,
    gravity_flows_singly_constrained, home_locations, k_radius_of_gyration_m, location_entropies,
    map_match_trajectories, map_match_trajectories_indexed, max_distance_from_home_m,
    radiation_flows, radius_of_gyration_m, simplify_trajectories, smooth_kalman_rts, CoordMode,
    EprParams, ErrorCode, MapMatchConfig, MapMatchResult, RefusalClass, RoadEdge, RoadNetworkCsr,
    RoadSpatialGridCsr, SimplifyMethod, StayPoint, TrajectoryBuffer, UNMATCHED_EDGE_ID,
};
use cugeo_mobility_cuda::{
    CudaMobilityContext, DeviceTrajectoryBuffer, PipelineBackend, TrajectoryPipeline,
};
use std::collections::HashSet;
use std::time::Instant;

fn assert_f64_close(actual: f64, expected: f64, tol: f64, label: &str) {
    if expected.is_infinite() && actual.is_infinite() && expected.signum() == actual.signum() {
        return;
    }
    let diff = (actual - expected).abs();
    let scale = expected.abs().max(1.0);
    assert!(
        diff <= tol * scale,
        "{label}: actual={actual} expected={expected} diff={diff} tol={tol}"
    );
}

fn trackintel_staypoints_oracle(
    buf: &TrajectoryBuffer,
    dist_threshold_m: f64,
    min_duration_ns: i64,
    max_gap_ns: Option<i64>,
    include_last: bool,
) -> Vec<StayPoint> {
    let mode = buf.coord_mode();
    let gap_limit = max_gap_ns.unwrap_or(-1);
    let mut out = Vec::new();
    for ti in 0..buf.num_trajectories() {
        let slice = buf.trajectory(ti);
        let base = buf.traj_offsets()[ti] as usize;
        let n = slice.len();
        let mut start = 0usize;
        let mut curr = 1usize;
        while curr < n {
            if gap_limit > 0 && (slice.t_ns[curr] - slice.t_ns[curr - 1]) > gap_limit {
                start = curr;
                curr += 1;
                continue;
            }
            if distance_m(mode, slice.x[start], slice.y[start], slice.x[curr], slice.y[curr])
                >= dist_threshold_m
            {
                if (slice.t_ns[curr] - slice.t_ns[start]) >= min_duration_ns {
                    let count = curr - start;
                    let sx: f64 = slice.x[start..curr].iter().sum();
                    let sy: f64 = slice.y[start..curr].iter().sum();
                    out.push(StayPoint {
                        traj_id: slice.traj_id,
                        x: sx / count as f64,
                        y: sy / count as f64,
                        started_at_ns: slice.t_ns[start],
                        finished_at_ns: slice.t_ns[curr],
                        point_count: count,
                        start_offset: base + start,
                        end_offset: base + curr,
                    });
                }
                start = curr;
            }
            curr += 1;
        }
        if include_last && start < n && (slice.t_ns[n - 1] - slice.t_ns[start]) >= min_duration_ns {
            let count = n - start;
            let sx: f64 = slice.x[start..n].iter().sum();
            let sy: f64 = slice.y[start..n].iter().sum();
            out.push(StayPoint {
                traj_id: slice.traj_id,
                x: sx / count as f64,
                y: sy / count as f64,
                started_at_ns: slice.t_ns[start],
                finished_at_ns: slice.t_ns[n - 1],
                point_count: count,
                start_offset: base + start,
                end_offset: base + n,
            });
        }
    }
    out
}

fn verify_zero_dtoh_device_pipeline(ctx: &CudaMobilityContext) {
    let sec = 1_000_000_000_i64;
    let buf = TrajectoryBuffer::new(
        vec![0, 0, 2, 8],
        vec![
            -73.990, -73.980, -73.985, -73.984, -73.970, -73.965, -73.950, -73.940,
        ],
        vec![
            40.740, 40.750, 40.748, 40.749, 40.755, 40.760, 40.770, 40.780,
        ],
        vec![
            0,
            30 * sec,
            0,
            50 * sec,
            60 * sec,
            120 * sec,
            180 * sec,
            240 * sec,
        ],
        Some(vec![11, 22, 33]),
        CoordMode::Wgs84Ellipsoid,
    )
    .unwrap();

    let d_buf = DeviceTrajectoryBuffer::upload(ctx, &buf).unwrap();
    let desc = d_buf.to_arrow_device_descriptor();
    let borrowed = DeviceTrajectoryBuffer::borrow_from_descriptor(desc).unwrap();
    assert_eq!(borrowed.to_arrow_device_descriptor(), desc);

    let dtoh_before = ctx.dtoh_transfer_count();
    let d_simp = borrowed
        .simplify_device(ctx, 25.0, SimplifyMethod::TopDownTimeRatio)
        .unwrap();
    let d_kin = d_simp.compute_kinematics_device(ctx).unwrap();
    let d_rg = d_simp.radius_of_gyration_device(ctx).unwrap();
    assert_eq!(
        ctx.dtoh_transfer_count(),
        dtoh_before,
        "chained DeviceTrajectoryBuffer stages must execute zero intermediate cuMemcpyDtoH transfers"
    );

    let gpu_simp = d_simp.download(ctx).unwrap();
    let gpu_kin = d_kin.download(ctx).unwrap();
    let gpu_rg = d_rg.download(ctx).unwrap();

    let (cpu_simp, _) =
        simplify_trajectories(&buf, 25.0, SimplifyMethod::TopDownTimeRatio).unwrap();
    let cpu_kin = compute_kinematics(&cpu_simp);
    let cpu_rg = radius_of_gyration_m(&cpu_simp);

    assert_eq!(gpu_simp.traj_offsets(), cpu_simp.traj_offsets());
    assert_eq!(gpu_simp.traj_ids(), cpu_simp.traj_ids());
    assert_eq!(gpu_simp.t_ns(), cpu_simp.t_ns());
    for (g, c) in gpu_simp.x().iter().zip(cpu_simp.x()) {
        assert_f64_close(*g, *c, 1e-12, "device_simp.x");
    }
    for (g, c) in gpu_kin.accel_mps2.iter().zip(&cpu_kin.accel_mps2) {
        assert_f64_close(*g, *c, 1e-9, "device_kin.accel_mps2");
    }
    for (g, c) in gpu_rg.iter().zip(&cpu_rg) {
        assert_f64_close(*g, *c, 1e-9, "device_rg");
    }
}

fn verify_kinematics_and_gyration_all_modes(ctx: &CudaMobilityContext) {
    let sec = 1_000_000_000_i64;
    let mut sphere_len = 0.0;
    let mut ellipsoid_len = 0.0;

    for mode in [
        CoordMode::PlanarMetres,
        CoordMode::Wgs84Sphere,
        CoordMode::Wgs84Ellipsoid,
    ] {
        let (x, y) = match mode {
            CoordMode::PlanarMetres => (
                vec![5.0, 0.0, 30.0, 90.0, 90.0, 150.0],
                vec![5.0, 0.0, 40.0, 120.0, 120.0, 200.0],
            ),
            CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => (
                vec![-73.99, -73.985, -73.975, -73.960, -73.960, -73.940],
                vec![40.74, 40.748, 40.758, 40.768, 40.768, 40.785],
            ),
        };
        let buf = TrajectoryBuffer::new(
            vec![0, 0, 1, 6],
            x,
            y,
            vec![sec, 0, 10 * sec, 25 * sec, 25 * sec, 40 * sec],
            None,
            mode,
        )
        .unwrap();

        let cpu_kin = compute_kinematics(&buf);
        let gpu_kin = ctx.compute_kinematics(&buf).unwrap();
        for i in 0..buf.num_points() {
            assert_f64_close(gpu_kin.step_dist_m[i], cpu_kin.step_dist_m[i], 1e-9, "step_dist_m");
            assert_f64_close(gpu_kin.dt_s[i], cpu_kin.dt_s[i], 1e-12, "dt_s");
            assert_f64_close(gpu_kin.speed_mps[i], cpu_kin.speed_mps[i], 1e-9, "speed_mps");
            assert_f64_close(gpu_kin.accel_mps2[i], cpu_kin.accel_mps2[i], 1e-9, "accel_mps2");
            assert_f64_close(gpu_kin.bearing_deg[i], cpu_kin.bearing_deg[i], 1e-9, "bearing_deg");
        }
        for ti in 0..buf.num_trajectories() {
            assert_f64_close(
                gpu_kin.total_length_m[ti],
                cpu_kin.total_length_m[ti],
                1e-9,
                "total_length_m",
            );
            assert_f64_close(gpu_kin.duration_s[ti], cpu_kin.duration_s[ti], 1e-12, "duration_s");
        }

        let cpu_rg = radius_of_gyration_m(&buf);
        let gpu_rg = ctx.radius_of_gyration_m(&buf).unwrap();
        for (g, c) in gpu_rg.iter().zip(&cpu_rg) {
            assert_f64_close(*g, *c, 1e-9, "radius_of_gyration_m");
        }

        if mode == CoordMode::Wgs84Sphere {
            sphere_len = gpu_kin.total_length_m[2];
        } else if mode == CoordMode::Wgs84Ellipsoid {
            ellipsoid_len = gpu_kin.total_length_m[2];
        }
    }
    assert!(
        (sphere_len - ellipsoid_len).abs() > 0.1,
        "Wgs84Ellipsoid must evaluate Vincenty rather than spherical Haversine"
    );
}

fn verify_simplify_and_spiral_71(ctx: &CudaMobilityContext) {
    let sec = 1_000_000_000_i64;
    let mut sx = Vec::with_capacity(71);
    let mut sy = Vec::with_capacity(71);
    let mut st = Vec::with_capacity(71);
    for i in 0..71usize {
        let r = 10.0 + 5.0 * i as f64;
        let theta = 0.45 * i as f64;
        sx.push(r * theta.cos());
        sy.push(r * theta.sin());
        st.push(i as i64 * sec);
    }
    let spiral =
        TrajectoryBuffer::new(vec![0, 71], sx, sy, st, None, CoordMode::PlanarMetres).unwrap();

    for method in [SimplifyMethod::DouglasPeucker, SimplifyMethod::TopDownTimeRatio] {
        let (_, cpu_mask) = simplify_trajectories(&spiral, 1e-6, method).unwrap();
        let gpu_mask = ctx.simplify_trajectories(&spiral, 1e-6, method).unwrap();
        assert_eq!(gpu_mask.len(), 71);
        assert!(gpu_mask.iter().all(|&k| k), "71-point spiral must retain 71/71 points");
        assert_eq!(gpu_mask, cpu_mask);
    }

    let err = ctx
        .simplify_trajectories(&spiral, -1.0, SimplifyMethod::DouglasPeucker)
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::NonPositiveThreshold);

    for mode in [CoordMode::Wgs84Sphere, CoordMode::Wgs84Ellipsoid] {
        let geo = TrajectoryBuffer::new(
            vec![0, 5],
            vec![-73.990, -73.988, -73.975, -73.962, -73.950],
            vec![40.740, 40.741, 40.760, 40.758, 40.770],
            vec![0, 20 * sec, 90 * sec, 110 * sec, 200 * sec],
            None,
            mode,
        )
        .unwrap();
        for method in [SimplifyMethod::DouglasPeucker, SimplifyMethod::TopDownTimeRatio] {
            let (_, cpu_mask) = simplify_trajectories(&geo, 30.0, method).unwrap();
            let gpu_mask = ctx.simplify_trajectories(&geo, 30.0, method).unwrap();
            assert_eq!(gpu_mask, cpu_mask);
        }
    }
}

fn verify_staypoints_short_and_warp_buckets(ctx: &CudaMobilityContext) {
    let sec = 1_000_000_000_i64;
    let mut x = vec![0.0, 5.0, 10.0, 12.0, 30.0, 31.0, 32.0];
    let mut y = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mut t = vec![0, 150 * sec, 350 * sec, 400 * sec, 420 * sec, 2000 * sec, 2500 * sec];

    let mut cur_t = 0_i64;
    for k in 0..320usize {
        let (px, py) = if k < 65 {
            (100.0 + (k % 3) as f64 * 0.5, 200.0 - (k % 2) as f64 * 0.5)
        } else if k < 100 {
            (100.0 + ((k - 64) as f64) * 30.0, 200.0)
        } else if k < 196 {
            (2000.0 + (k % 4) as f64 * 0.25, -50.0 + (k % 3) as f64 * 0.25)
        } else {
            (5000.0 + (k % 2) as f64 * 0.1, 300.0)
        };
        x.push(px);
        y.push(py);
        if k == 150 {
            cur_t += 900 * sec;
        } else if k > 0 {
            cur_t += 10 * sec;
        }
        t.push(cur_t);
    }

    let buf = TrajectoryBuffer::new(
        vec![0, 7, 327],
        x,
        y,
        t,
        Some(vec![101, 202]),
        CoordMode::PlanarMetres,
    )
    .unwrap();

    let d_buf = DeviceTrajectoryBuffer::upload(ctx, &buf).unwrap();
    for max_gap in [None, Some(500 * sec)] {
        for inc_last in [false, true] {
            let expected = trackintel_staypoints_oracle(&buf, 10.0, 300 * sec, max_gap, inc_last);
            let core_expected = cugeo_mobility_core::detect_staypoints_with_gap(
                &buf,
                10.0,
                300 * sec,
                max_gap,
                inc_last,
            )
            .unwrap();
            assert_eq!(expected, core_expected);
            let actual = ctx
                .detect_staypoints_with_gap(&buf, 10.0, 300 * sec, max_gap, inc_last)
                .unwrap();
            let dev_actual = d_buf
                .detect_staypoints_with_gap_device(ctx, 10.0, 300 * sec, max_gap, inc_last)
                .unwrap();
            assert_eq!(actual, dev_actual);
            assert_eq!(actual.len(), expected.len());
            for (a, e) in actual.iter().zip(&expected) {
                assert_eq!(a.traj_id, e.traj_id);
                assert_eq!(a.started_at_ns, e.started_at_ns);
                assert_eq!(a.finished_at_ns, e.finished_at_ns);
                assert_eq!(a.point_count, e.point_count);
                assert_eq!(a.start_offset, e.start_offset);
                assert_eq!(a.end_offset, e.end_offset);
                assert_f64_close(a.x, e.x, 1e-10, "staypoint.x");
                assert_f64_close(a.y, e.y, 1e-10, "staypoint.y");
            }
        }
    }
}

fn verify_entropies_and_collective_flows(ctx: &CudaMobilityContext) {
    let seq_offsets = vec![0, 0, 1, 9, 25];
    let loc_ids = vec![
        7, // singleton
        1, 2, 1, 2, 1, 2, 1, 2, // 8-step alternating
        10, 20, 10, 30, 10, 20, 40, 10, 20, 10, 30, 50, 10, 20, 30, 10, // 16-step mixed
    ];
    let (cr, cu, clz) = location_entropies(&seq_offsets, &loc_ids).unwrap();
    let (gr, gu, glz) = ctx.location_entropies(&seq_offsets, &loc_ids).unwrap();
    for i in 0..cr.len() {
        assert_f64_close(gr[i], cr[i], 1e-12, "random_entropy");
        assert_f64_close(gu[i], cu[i], 1e-12, "uncorrelated_entropy");
        assert_f64_close(glz[i], clz[i], 1e-12, "real_entropy");
    }

    // 96-tile grid (with equidistant shells) across modes 0, 1, 2.
    for mode in [
        CoordMode::PlanarMetres,
        CoordMode::Wgs84Sphere,
        CoordMode::Wgs84Ellipsoid,
    ] {
        let mut tx = Vec::with_capacity(96);
        let mut ty = Vec::with_capacity(96);
        let mut rel = Vec::with_capacity(96);
        let mut out = Vec::with_capacity(96);
        for idx in 0..96usize {
            let gx = (idx % 12) as f64;
            let gy = (idx / 12) as f64;
            if mode == CoordMode::PlanarMetres {
                tx.push(gx * 1000.0);
                ty.push(gy * 1000.0);
            } else {
                tx.push(-74.10 + gx * 0.02);
                ty.push(40.65 + gy * 0.02);
            }
            rel.push(50.0 + ((idx * 17) % 100) as f64);
            out.push(if idx % 3 == 0 { 200.0 + idx as f64 } else { 0.0 });
        }

        let mut cpu_rad = radiation_flows(mode, &tx, &ty, &rel, &out, 1e-6).unwrap();
        cpu_rad.sort_unstable_by_key(|&(s, d, _)| (s, d));
        let gpu_rad = ctx.radiation_flows(mode, &tx, &ty, &rel, &out, 1e-6).unwrap();
        assert_eq!(gpu_rad.len(), cpu_rad.len());
        for ((gs, gd, gf), (cs, cd, cf)) in gpu_rad.iter().zip(&cpu_rad) {
            assert_eq!((gs, gd), (cs, cd));
            assert_f64_close(*gf, *cf, 1e-8, "radiation_flow");
        }

        for power_law in [true, false] {
            let beta = if power_law { 1.5 } else { 0.25 };
            let mut cpu_grav = gravity_flows_singly_constrained(
                mode, &tx, &ty, &rel, &out, 1.2, beta, power_law, 1e-6,
            )
            .unwrap();
            cpu_grav.sort_unstable_by_key(|&(s, d, _)| (s, d));
            let gpu_grav = ctx
                .gravity_flows_singly_constrained(
                    mode, &tx, &ty, &rel, &out, 1.2, beta, power_law, 1e-6,
                )
                .unwrap();
            assert_eq!(gpu_grav.len(), cpu_grav.len());
            for ((gs, gd, gf), (cs, cd, cf)) in gpu_grav.iter().zip(&cpu_grav) {
                assert_eq!((gs, gd), (cs, cd));
                assert_f64_close(*gf, *cf, 1e-8, "gravity_flow");
            }
        }
    }
}

fn verify_epr_100k_agents_and_gt64_tiles(ctx: &CudaMobilityContext) {
    let sec = 1_000_000_000_i64;
    let num_tiles = 80usize;
    let mut tx = Vec::with_capacity(num_tiles);
    let mut ty = Vec::with_capacity(num_tiles);
    let mut rel = Vec::with_capacity(num_tiles);
    for i in 0..num_tiles {
        tx.push(-74.05 + (i % 10) as f64 * 0.015);
        ty.push(40.70 + (i / 10) as f64 * 0.015);
        rel.push(10.0 + (i % 7) as f64 * 5.0);
    }

    // 1. Force >64 distinct visited tiles per agent on 80 tiles and verify exact parity with CPU.
    let explore_all = EprParams {
        rho: 1.0,
        gamma: 0.001,
        beta: 0.8,
        tau_min_s: 10.0,
        max_wait_s: 10.0,
        spatial_exp: 0.0,
    };
    let cpu_gt64 = generate_epr_trajectories(
        CoordMode::Wgs84Ellipsoid,
        &tx,
        &ty,
        &rel,
        16,
        0,
        1_200 * sec,
        &explore_all,
        9001,
    )
    .unwrap();
    let gpu_gt64 = ctx
        .generate_epr_trajectories(
            CoordMode::Wgs84Ellipsoid,
            &tx,
            &ty,
            &rel,
            16,
            0,
            1_200 * sec,
            &explore_all,
            9001,
        )
        .unwrap();
    assert_eq!(gpu_gt64, cpu_gt64);
    let sl0 = gpu_gt64.trajectory(0);
    let distinct_0: HashSet<(u64, u64)> = (0..sl0.len())
        .map(|k| (sl0.x[k].to_bits(), sl0.y[k].to_bits()))
        .collect();
    assert_eq!(
        distinct_0.len(),
        num_tiles,
        "agent must visit all 80 (>64) distinct tiles without history truncation"
    );

    // 2. Synthesize 100,000 agents on GPU and verify repeatability and CSR/statistical parity.
    let params_100k = EprParams {
        rho: 0.6,
        gamma: 0.21,
        beta: 0.8,
        tau_min_s: 900.0,
        max_wait_s: 900.0,
        spatial_exp: 2.0,
    };
    let gpu_100k = ctx
        .generate_epr_trajectories(
            CoordMode::Wgs84Sphere,
            &tx,
            &ty,
            &rel,
            100_000,
            0,
            4_500 * sec,
            &params_100k,
            4242,
        )
        .unwrap();
    assert_eq!(gpu_100k.num_trajectories(), 100_000);
    assert_eq!(gpu_100k.num_points(), 600_000);

    // First 512 agents share identical stateless Philox streams `(seed=4242, agent_id=0..512)` with CPU.
    let cpu_prefix = generate_epr_trajectories(
        CoordMode::Wgs84Sphere,
        &tx,
        &ty,
        &rel,
        512,
        0,
        4_500 * sec,
        &params_100k,
        4242,
    )
    .unwrap();
    for a in 0..512usize {
        let g = gpu_100k.trajectory(a);
        let c = cpu_prefix.trajectory(a);
        assert_eq!(g.traj_id, c.traj_id);
        assert_eq!(g.t_ns, c.t_ns);
        assert_eq!(g.x, c.x);
        assert_eq!(g.y, c.y);
    }
}

fn assert_map_match_parity(gpu: &MapMatchResult, cpu: &MapMatchResult, label: &str) {
    assert_eq!(gpu.traj_offsets, cpu.traj_offsets, "{label}: traj_offsets");
    assert_eq!(
        gpu.matched_edge_ids, cpu.matched_edge_ids,
        "{label}: matched_edge_ids"
    );
    assert_eq!(
        gpu.broken_transitions, cpu.broken_transitions,
        "{label}: broken_transitions"
    );
    for p in 0..cpu.matched_edge_ids.len() {
        if cpu.matched_edge_ids[p] == UNMATCHED_EDGE_ID {
            assert!(
                gpu.snapped_x[p].is_nan() && gpu.snapped_y[p].is_nan(),
                "{label}: unmatched ping {p} must carry NaN snapped coordinates"
            );
            assert!(cpu.snapped_x[p].is_nan() && cpu.snapped_y[p].is_nan());
        } else {
            let dx = (gpu.snapped_x[p] - cpu.snapped_x[p]).abs();
            let dy = (gpu.snapped_y[p] - cpu.snapped_y[p]).abs();
            assert!(
                dx < 1e-9 && dy < 1e-9,
                "{label}: snapped[{p}] gpu=({}, {}) cpu=({}, {}) diff=({dx}, {dy})",
                gpu.snapped_x[p],
                gpu.snapped_y[p],
                cpu.snapped_x[p],
                cpu.snapped_y[p]
            );
        }
    }
    for ti in 0..cpu.log_likelihood.len() {
        let g_ll = gpu.log_likelihood[ti];
        let c_ll = cpu.log_likelihood[ti];
        if c_ll.is_infinite() && c_ll.is_sign_negative() {
            assert!(
                g_ll.is_infinite() && g_ll.is_sign_negative(),
                "{label}: log_likelihood[{ti}] expected -inf, got {g_ll}"
            );
        } else {
            let dll = (g_ll - c_ll).abs();
            assert!(
                dll < 1e-9,
                "{label}: log_likelihood[{ti}] gpu={g_ll} cpu={c_ll} diff={dll}"
            );
        }
    }
}

fn verify_map_matching_parity(ctx: &CudaMobilityContext) {
    let sec = 1_000_000_000_i64;

    // 1. Planar 6x6 Manhattan grid (60 m blocks) + isolated spur at y = 800 m:
    //    tests empty trajectory, intersection cross-street disambiguation, outlier + disconnected
    //    sub-chain recovery (`broken_transitions == 2`), all-unmatched trajectory, and reverse jitter.
    let rows = 6usize;
    let cols = 6usize;
    let block_m = 60.0_f64;
    let nid = |r: usize, c: usize| -> u32 { (r * cols + c) as u32 };
    let mut planar_edges = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let u = nid(r, c);
            let ux = c as f64 * block_m;
            let uy = r as f64 * block_m;
            if c + 1 < cols {
                let v = nid(r, c + 1);
                let vx = (c + 1) as f64 * block_m;
                planar_edges.push(RoadEdge::from_coords(
                    CoordMode::PlanarMetres,
                    u,
                    v,
                    ux,
                    uy,
                    vx,
                    uy,
                ));
                planar_edges.push(RoadEdge::from_coords(
                    CoordMode::PlanarMetres,
                    v,
                    u,
                    vx,
                    uy,
                    ux,
                    uy,
                ));
            }
            if r + 1 < rows {
                let v = nid(r + 1, c);
                let vy = (r + 1) as f64 * block_m;
                planar_edges.push(RoadEdge::from_coords(
                    CoordMode::PlanarMetres,
                    u,
                    v,
                    ux,
                    uy,
                    ux,
                    vy,
                ));
                planar_edges.push(RoadEdge::from_coords(
                    CoordMode::PlanarMetres,
                    v,
                    u,
                    ux,
                    vy,
                    ux,
                    uy,
                ));
            }
        }
    }
    let spur_u = (rows * cols) as u32;
    let spur_v = spur_u + 1;
    let spur_eid = planar_edges.len() as i64;
    planar_edges.push(RoadEdge::from_coords(
        CoordMode::PlanarMetres,
        spur_u,
        spur_v,
        0.0,
        800.0,
        120.0,
        800.0,
    ));
    let planar_net =
        RoadNetworkCsr::new(rows * cols + 2, planar_edges, CoordMode::PlanarMetres).unwrap();

    let planar_x = vec![
        // Traj 1 (10 pings): East on y=60, North on x=120, East on y=180 (ping 2 at (61, 68) is 1m from x=60 cross-street!)
        12.0, 42.0, 61.0, 95.0, 123.5, 116.5, 122.0, 117.0, 142.0, 170.0,
        // Traj 2 (7 pings): 2 pings on y=0 -> outlier at (60, 450) -> 2 pings on isolated spur y=800 -> jump back to y=0
        15.0, 48.0, 60.0, 20.0, 95.0, 18.0, 52.0,
        // Traj 3 (2 pings): completely outside search radius
        -500.0, -520.0,
        // Traj 4 (4 pings): forward along y=120 with a 1.5 m backward GPS jitter at ping 2
        10.0, 35.0, 33.5, 55.0,
    ];
    let planar_y = vec![
        63.5, 56.0, 68.0, 57.5, 78.0, 108.0, 138.0, 168.0, 184.0, 176.5,
        1.2, -1.1, 450.0, 801.5, 798.8, 0.8, -0.7,
        -500.0, -510.0,
        121.0, 119.2, 120.6, 119.5,
    ];
    let planar_t: Vec<i64> = vec![
        0, 3 * sec, 6 * sec, 9 * sec, 12 * sec, 15 * sec, 18 * sec, 21 * sec, 24 * sec, 27 * sec,
        0, 4 * sec, 8 * sec, 12 * sec, 16 * sec, 20 * sec, 24 * sec,
        0, 5 * sec,
        0, 2 * sec, 4 * sec, 6 * sec,
    ];
    // Traj 0 is empty `[0..0]`.
    let planar_buf = TrajectoryBuffer::new(
        vec![0, 0, 10, 17, 19, 23],
        planar_x,
        planar_y,
        planar_t,
        Some(vec![10, 20, 30, 40, 50]),
        CoordMode::PlanarMetres,
    )
    .unwrap();

    let planar_cfg = MapMatchConfig {
        sigma_z_m: 6.0,
        beta_m: 5.0,
        search_radius_m: 65.0,
        max_candidates: 12,
        max_detour_m: 300.0,
        max_settled_nodes: 128,
        reverse_tolerance_m: 2.5,
    };
    let cpu_planar = map_match_trajectories(&planar_buf, &planar_net, &planar_cfg).unwrap();
    let gpu_planar = ctx
        .map_match_trajectories(&planar_buf, &planar_net, &planar_cfg)
        .unwrap();
    assert_map_match_parity(&gpu_planar, &cpu_planar, "planar_manhattan_grid");
    assert_eq!(gpu_planar.log_likelihood[0], 0.0);
    assert_eq!(gpu_planar.broken_transitions, vec![0, 0, 2, 0, 0]);
    assert_eq!(gpu_planar.matched_edge_ids[12], UNMATCHED_EDGE_ID);
    assert_eq!(gpu_planar.matched_edge_ids[13], spur_eid);
    assert_eq!(gpu_planar.matched_edge_ids[14], spur_eid);
    assert!(gpu_planar.log_likelihood[3].is_infinite() && gpu_planar.log_likelihood[3].is_sign_negative());

    // 2. Geodetic WGS 84 Ellipsoid 10x10 urban network (360 directed edges) across 2,048 noisy
    //    multi-turn trajectories (32,768 pings) + throughput measurement.
    let g_rows = 10usize;
    let g_cols = 10usize;
    let lon_base = -74.000_f64;
    let lat_base = 40.730_f64;
    let dlon = 0.0022_f64;
    let dlat = 0.0018_f64;
    let gnid = |r: usize, c: usize| -> u32 { (r * g_cols + c) as u32 };

    let mut ellip_edges = Vec::new();
    let mut sphere_edges = Vec::new();
    for r in 0..g_rows {
        for c in 0..g_cols {
            let u = gnid(r, c);
            let ux = lon_base + c as f64 * dlon;
            let uy = lat_base + r as f64 * dlat;
            if c + 1 < g_cols {
                let v = gnid(r, c + 1);
                let vx = lon_base + (c + 1) as f64 * dlon;
                ellip_edges.push(RoadEdge::from_coords(
                    CoordMode::Wgs84Ellipsoid,
                    u,
                    v,
                    ux,
                    uy,
                    vx,
                    uy,
                ));
                ellip_edges.push(RoadEdge::from_coords(
                    CoordMode::Wgs84Ellipsoid,
                    v,
                    u,
                    vx,
                    uy,
                    ux,
                    uy,
                ));
                sphere_edges.push(RoadEdge::from_coords(
                    CoordMode::Wgs84Sphere,
                    u,
                    v,
                    ux,
                    uy,
                    vx,
                    uy,
                ));
                sphere_edges.push(RoadEdge::from_coords(
                    CoordMode::Wgs84Sphere,
                    v,
                    u,
                    vx,
                    uy,
                    ux,
                    uy,
                ));
            }
            if r + 1 < g_rows {
                let v = gnid(r + 1, c);
                let vy = lat_base + (r + 1) as f64 * dlat;
                ellip_edges.push(RoadEdge::from_coords(
                    CoordMode::Wgs84Ellipsoid,
                    u,
                    v,
                    ux,
                    uy,
                    ux,
                    vy,
                ));
                ellip_edges.push(RoadEdge::from_coords(
                    CoordMode::Wgs84Ellipsoid,
                    v,
                    u,
                    ux,
                    vy,
                    ux,
                    uy,
                ));
                sphere_edges.push(RoadEdge::from_coords(
                    CoordMode::Wgs84Sphere,
                    u,
                    v,
                    ux,
                    uy,
                    ux,
                    vy,
                ));
                sphere_edges.push(RoadEdge::from_coords(
                    CoordMode::Wgs84Sphere,
                    v,
                    u,
                    ux,
                    vy,
                    ux,
                    uy,
                ));
            }
        }
    }
    let ellip_net =
        RoadNetworkCsr::new(g_rows * g_cols, ellip_edges, CoordMode::Wgs84Ellipsoid).unwrap();
    let sphere_net =
        RoadNetworkCsr::new(g_rows * g_cols, sphere_edges, CoordMode::Wgs84Sphere).unwrap();

    let num_trajs = 2_048usize;
    let pings_per_traj = 16usize;
    let total_pings = num_trajs * pings_per_traj;
    let mut geo_offsets = Vec::with_capacity(num_trajs + 1);
    let mut geo_x = Vec::with_capacity(total_pings);
    let mut geo_y = Vec::with_capacity(total_pings);
    let mut geo_t = Vec::with_capacity(total_pings);
    geo_offsets.push(0_i64);

    let seg_fracs = [0.16_f64, 0.41, 0.66, 0.89];
    for ti in 0..num_trajs {
        let mut r = ti % (g_rows - 4);
        let mut c = (ti / 7) % (g_cols - 4);
        for seg in 0..4usize {
            let go_east = ((ti + seg) & 1) == 0;
            let (nr, nc) = if go_east { (r, c + 1) } else { (r + 1, c) };
            let x0 = lon_base + c as f64 * dlon;
            let y0 = lat_base + r as f64 * dlat;
            let x1 = lon_base + nc as f64 * dlon;
            let y1 = lat_base + nr as f64 * dlat;

            for (pi, &u_frac) in seg_fracs.iter().enumerate() {
                let p_idx = seg * 4 + pi;
                let jitter_phase = ((ti * 31 + p_idx * 17 + 5) % 19) as f64 - 9.0;
                let lat_noise = jitter_phase * 3.5e-6;
                let lon_noise = (((ti * 13 + p_idx * 23 + 3) % 15) as f64 - 7.0) * 3.5e-6;

                if ti % 64 == 63 && p_idx == 8 {
                    // Inject an unmatched GPS outlier every 64th trajectory to exercise broken transitions on WGS 84.
                    geo_x.push(lon_base - 0.05);
                    geo_y.push(lat_base - 0.05);
                } else {
                    geo_x.push(x0 + u_frac * (x1 - x0) + lon_noise);
                    geo_y.push(y0 + u_frac * (y1 - y0) + lat_noise);
                }
                geo_t.push((p_idx as i64) * 5 * sec);
            }
            r = nr;
            c = nc;
        }
        geo_offsets.push(geo_x.len() as i64);
    }

    let ellip_buf = TrajectoryBuffer::new(
        geo_offsets.clone(),
        geo_x.clone(),
        geo_y.clone(),
        geo_t.clone(),
        None,
        CoordMode::Wgs84Ellipsoid,
    )
    .unwrap();
    let sphere_buf = TrajectoryBuffer::new(
        geo_offsets,
        geo_x,
        geo_y,
        geo_t,
        None,
        CoordMode::Wgs84Sphere,
    )
    .unwrap();

    let geo_cfg = MapMatchConfig {
        sigma_z_m: 4.5,
        beta_m: 6.0,
        search_radius_m: 55.0,
        max_candidates: 8,
        max_detour_m: 450.0,
        max_settled_nodes: 128,
        reverse_tolerance_m: 0.0,
    };

    let cpu_ellip = map_match_trajectories(&ellip_buf, &ellip_net, &geo_cfg).unwrap();
    let t0 = Instant::now();
    let gpu_ellip = ctx
        .map_match_trajectories(&ellip_buf, &ellip_net, &geo_cfg)
        .unwrap();
    let gpu_elapsed = t0.elapsed();

    assert_map_match_parity(&gpu_ellip, &cpu_ellip, "wgs84_ellipsoid_grid");
    assert_eq!(gpu_ellip.broken_transitions[63], 1);

    let gpu_sphere = ctx
        .map_match_trajectories(&sphere_buf, &sphere_net, &geo_cfg)
        .unwrap();
    let cpu_sphere = map_match_trajectories(&sphere_buf, &sphere_net, &geo_cfg).unwrap();
    assert_map_match_parity(&gpu_sphere, &cpu_sphere, "wgs84_sphere_grid");
    assert!(
        (gpu_ellip.log_likelihood[0] - gpu_sphere.log_likelihood[0]).abs() > 1e-4,
        "Wgs84Ellipsoid map-matching must evaluate ellipsoidal Vincenty step distances"
    );

    // 3. Refusal and capability-bound checks.
    let mismatch_err = ctx
        .map_match_trajectories(&planar_buf, &ellip_net, &geo_cfg)
        .unwrap_err();
    assert_eq!(mismatch_err.code, ErrorCode::InvalidParameter);
    assert_eq!(mismatch_err.refusal_class, RefusalClass::InvalidInput);

    let over_cand = MapMatchConfig {
        max_candidates: 33,
        ..geo_cfg
    };
    let cap_err = ctx
        .map_match_trajectories(&planar_buf, &planar_net, &over_cand)
        .unwrap_err();
    assert_eq!(cap_err.code, ErrorCode::InvalidParameter);
    assert_eq!(cap_err.refusal_class, RefusalClass::MissingCapability);

    let over_settled = MapMatchConfig {
        max_settled_nodes: 129,
        ..geo_cfg
    };
    let settled_err = ctx
        .map_match_trajectories(&planar_buf, &planar_net, &over_settled)
        .unwrap_err();
    assert_eq!(settled_err.code, ErrorCode::InvalidParameter);
    assert_eq!(settled_err.refusal_class, RefusalClass::MissingCapability);

    let elapsed_s = gpu_elapsed.as_secs_f64().max(1e-9);
    let pings_per_sec = (ellip_buf.num_points() as f64) / elapsed_s;
    println!(
        "INFO map_match_gpu: {} pings ({} trajectories) in {:.3} ms ({:.0} pings/sec)",
        ellip_buf.num_points(),
        ellip_buf.num_trajectories(),
        elapsed_s * 1e3,
        pings_per_sec
    );
}

fn verify_spatial_grid_map_matching_parity(ctx: &CudaMobilityContext) {
    let sec = 1_000_000_000_i64;
    let g_rows = 20usize;
    let g_cols = 20usize;
    let lon_base = -74.020_f64;
    let lat_base = 40.710_f64;
    let dlon = 0.0018_f64;
    let dlat = 0.0015_f64;
    let gnid = |r: usize, c: usize| -> u32 { (r * g_cols + c) as u32 };

    let mut edges = Vec::new();
    for r in 0..g_rows {
        for c in 0..g_cols {
            let u = gnid(r, c);
            let ux = lon_base + c as f64 * dlon;
            let uy = lat_base + r as f64 * dlat;
            if c + 1 < g_cols {
                let v = gnid(r, c + 1);
                let vx = lon_base + (c + 1) as f64 * dlon;
                edges.push(RoadEdge::from_coords(
                    CoordMode::Wgs84Ellipsoid,
                    u,
                    v,
                    ux,
                    uy,
                    vx,
                    uy,
                ));
                edges.push(RoadEdge::from_coords(
                    CoordMode::Wgs84Ellipsoid,
                    v,
                    u,
                    vx,
                    uy,
                    ux,
                    uy,
                ));
            }
            if r + 1 < g_rows {
                let v = gnid(r + 1, c);
                let vy = lat_base + (r + 1) as f64 * dlat;
                edges.push(RoadEdge::from_coords(
                    CoordMode::Wgs84Ellipsoid,
                    u,
                    v,
                    ux,
                    uy,
                    ux,
                    vy,
                ));
                edges.push(RoadEdge::from_coords(
                    CoordMode::Wgs84Ellipsoid,
                    v,
                    u,
                    ux,
                    vy,
                    ux,
                    uy,
                ));
            }
        }
    }
    let net = RoadNetworkCsr::new(g_rows * g_cols, edges, CoordMode::Wgs84Ellipsoid).unwrap();
    let grid = RoadSpatialGridCsr::from_network(&net, 50.0).unwrap();

    let num_trajs = 512usize;
    let mut offsets = Vec::with_capacity(num_trajs + 1);
    let mut px = Vec::with_capacity(num_trajs * 12);
    let mut py = Vec::with_capacity(num_trajs * 12);
    let mut pt = Vec::with_capacity(num_trajs * 12);
    offsets.push(0_i64);
    for ti in 0..num_trajs {
        let mut r = ti % (g_rows - 4);
        let mut c = (ti / 5) % (g_cols - 4);
        for seg in 0..3usize {
            let (nr, nc) = if ((ti + seg) & 1) == 0 {
                (r, c + 1)
            } else {
                (r + 1, c)
            };
            let x0 = lon_base + c as f64 * dlon;
            let y0 = lat_base + r as f64 * dlat;
            let x1 = lon_base + nc as f64 * dlon;
            let y1 = lat_base + nr as f64 * dlat;
            for (pi, &u_frac) in [0.18_f64, 0.44, 0.68, 0.90].iter().enumerate() {
                let idx = seg * 4 + pi;
                let nx_jit = (((ti * 19 + idx * 13) % 13) as f64 - 6.0) * 3.0e-6;
                let ny_jit = (((ti * 23 + idx * 7) % 11) as f64 - 5.0) * 3.0e-6;
                px.push(x0 + u_frac * (x1 - x0) + nx_jit);
                py.push(y0 + u_frac * (y1 - y0) + ny_jit);
                pt.push((idx as i64) * 5 * sec);
            }
            r = nr;
            c = nc;
        }
        offsets.push(px.len() as i64);
    }
    let buf =
        TrajectoryBuffer::new(offsets, px, py, pt, None, CoordMode::Wgs84Ellipsoid).unwrap();
    let cfg = MapMatchConfig {
        sigma_z_m: 4.5,
        beta_m: 6.0,
        search_radius_m: 50.0,
        max_candidates: 8,
        max_detour_m: 400.0,
        max_settled_nodes: 128,
        reverse_tolerance_m: 0.0,
    };

    let cpu_idx = map_match_trajectories_indexed(&buf, &net, &grid, &cfg).unwrap();
    let gpu_unidx = ctx.map_match_trajectories(&buf, &net, &cfg).unwrap();
    let gpu_idx = ctx
        .map_match_trajectories_indexed(&buf, &net, &grid, &cfg)
        .unwrap();
    assert_map_match_parity(&gpu_idx, &cpu_idx, "spatial_grid_gpu_vs_cpu");
    assert_map_match_parity(&gpu_idx, &gpu_unidx, "spatial_grid_gpu_vs_unindexed_gpu");
}

fn verify_trackintel_dbscan_parity(ctx: &CudaMobilityContext) {
    let sec = 1_000_000_000_i64;
    for mode in [
        CoordMode::PlanarMetres,
        CoordMode::Wgs84Sphere,
        CoordMode::Wgs84Ellipsoid,
    ] {
        let mut sps = Vec::new();
        for k in 0..96usize {
            let (x, y) = match mode {
                CoordMode::PlanarMetres => {
                    if k < 30 {
                        (100.0 + (k % 5) as f64 * 4.0, 200.0 + (k / 5) as f64 * 4.0)
                    } else if k < 60 {
                        (1000.0 + (k % 6) as f64 * 3.5, -400.0 + ((k - 30) / 6) as f64 * 3.5)
                    } else if k < 90 {
                        // 30-point chain separated by 18 m steps to exercise multi-round propagation
                        (3000.0 + ((k - 60) as f64) * 18.0, 500.0)
                    } else {
                        // Isolated noise points
                        (9000.0 + ((k - 90) as f64) * 250.0, 9000.0)
                    }
                }
                CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => {
                    if k < 40 {
                        (8.540 + (k % 5) as f64 * 0.00004, 47.376 + (k / 5) as f64 * 0.00004)
                    } else if k < 80 {
                        // Antimeridian cluster spanning +179.9999 and -179.9999
                        let lon = if k % 2 == 0 {
                            179.99995 - ((k - 40) as f64) * 1.0e-6
                        } else {
                            -179.99995 + ((k - 40) as f64) * 1.0e-6
                        };
                        (lon, 12.0 + (k % 4) as f64 * 0.00003)
                    } else {
                        (-73.99 + ((k - 80) as f64) * 0.05, 40.75)
                    }
                }
            };
            sps.push(StayPoint {
                traj_id: (k % 4) as i64,
                x,
                y,
                started_at_ns: (k as i64) * 600 * sec,
                finished_at_ns: (k as i64) * 600 * sec + 300 * sec,
                point_count: 5,
                start_offset: k * 5,
                end_offset: (k + 1) * 5,
            });
        }
        let (cpu_labels, cpu_clusters) = cluster_staypoints_dbscan(mode, &sps, 35.0, 3).unwrap();
        let (gpu_labels, gpu_clusters) = ctx.cluster_staypoints_dbscan(mode, &sps, 35.0, 3).unwrap();
        assert_eq!(gpu_labels, cpu_labels);
        assert_eq!(gpu_clusters.len(), cpu_clusters.len());
        for (gc, cc) in gpu_clusters.iter().zip(&cpu_clusters) {
            assert_eq!(gc.location_id, cc.location_id);
            assert_eq!(gc.staypoint_count, cc.staypoint_count);
            assert_f64_close(gc.center_x, cc.center_x, 1e-11, "dbscan.center_x");
            assert_f64_close(gc.center_y, cc.center_y, 1e-11, "dbscan.center_y");
        }
        if matches!(mode, CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid) {
            assert!(
                gpu_clusters[1].center_x.abs() > 179.999_9,
                "antimeridian cluster center_x must wrap near +-180 deg, got {}",
                gpu_clusters[1].center_x
            );
        }
    }
}

fn verify_skmob_ext_and_sinkhorn_parity(ctx: &CudaMobilityContext) {
    let hour_ns = 3_600_000_000_000_i64;
    // Traj 0: empty; Traj 1: commuter across 3 locations with night wrap-around (23:00 & 02:00 UTC);
    // Traj 2: 40 distinct locations (> SKMOB_EXT_MAX_TOP_K = 32) with daytime-only fallback.
    let mut offsets = vec![0_i64, 0, 7];
    let mut x = vec![
        -73.990, -73.990, -73.990, -73.950, -73.950, -73.920, -73.990,
    ];
    let mut y = vec![
        40.730, 40.730, 40.730, 40.780, 40.780, 40.810, 40.730,
    ];
    let mut t_ns = vec![
        2 * hour_ns,
        3 * hour_ns,
        10 * hour_ns,
        11 * hour_ns,
        14 * hour_ns,
        16 * hour_ns,
        23 * hour_ns,
    ];
    let mut loc_ids = vec![10_i64, 10, 20, 20, 20, 30, 10];
    for s in 0..45usize {
        let lid = (s % 40) as i64 + 100;
        x.push(-74.00 + (lid - 100) as f64 * 0.002);
        y.push(40.70 + (lid - 100) as f64 * 0.0015);
        t_ns.push(12 * hour_ns + (s as i64) * 60_000_000_000);
        loc_ids.push(lid);
    }
    offsets.push(x.len() as i64);

    for mode in [
        CoordMode::PlanarMetres,
        CoordMode::Wgs84Sphere,
        CoordMode::Wgs84Ellipsoid,
    ] {
        for k in [1usize, 2, 5, 32] {
            let cpu_krg = k_radius_of_gyration_m(mode, &offsets, &x, &y, &loc_ids, k).unwrap();
            let gpu_krg = ctx
                .k_radius_of_gyration_m(mode, &offsets, &x, &y, &loc_ids, k)
                .unwrap();
            assert_eq!(gpu_krg.len(), cpu_krg.len());
            for (g, c) in gpu_krg.iter().zip(&cpu_krg) {
                assert_f64_close(*g, *c, 1e-9, "k_radius_of_gyration_m");
            }
        }

        let cpu_md = max_distance_from_home_m(mode, &offsets, &x, &y, &t_ns, &loc_ids, 22, 6).unwrap();
        let gpu_md = ctx
            .max_distance_from_home_m(mode, &offsets, &x, &y, &t_ns, &loc_ids, 22, 6)
            .unwrap();
        for (g, c) in gpu_md.iter().zip(&cpu_md) {
            assert_f64_close(*g, *c, 1e-9, "max_distance_from_home_m");
        }
    }

    let cpu_home = home_locations(&offsets, &x, &y, &t_ns, &loc_ids, 22, 6).unwrap();
    let gpu_home = ctx
        .home_locations(&offsets, &x, &y, &t_ns, &loc_ids, 22, 6)
        .unwrap();
    assert_eq!(gpu_home.len(), cpu_home.len());
    assert_eq!(gpu_home[0].0, -1);
    assert!(gpu_home[0].1.is_nan() && gpu_home[0].2.is_nan());
    for i in 1..cpu_home.len() {
        assert_eq!(gpu_home[i].0, cpu_home[i].0);
        assert_f64_close(gpu_home[i].1, cpu_home[i].1, 1e-11, "home.x");
        assert_f64_close(gpu_home[i].2, cpu_home[i].2, 1e-11, "home.y");
    }

    // Doubly-constrained Sinkhorn-Knopp Gravity on 48 tiles across power-law and exponential deterrence.
    let l = 48usize;
    let mut tx = Vec::with_capacity(l);
    let mut ty = Vec::with_capacity(l);
    let mut outflows = Vec::with_capacity(l);
    let mut inflows = Vec::with_capacity(l);
    for i in 0..l {
        tx.push(-74.05 + (i % 8) as f64 * 0.02);
        ty.push(40.70 + (i / 8) as f64 * 0.02);
        outflows.push(100.0 + ((i * 11) % 37) as f64);
        inflows.push(100.0 + (((l - 1 - i) * 11) % 37) as f64);
    }
    for power_law in [true, false] {
        let beta = if power_law { 1.4 } else { 0.2 };
        let mut cpu_dc = gravity_flows_doubly_constrained(
            CoordMode::Wgs84Ellipsoid,
            &tx,
            &ty,
            &outflows,
            &inflows,
            beta,
            power_law,
            300,
            1e-9,
            0.0,
        )
        .unwrap();
        cpu_dc.sort_unstable_by_key(|&(s, d, _)| (s, d));
        let gpu_dc = ctx
            .gravity_flows_doubly_constrained(
                CoordMode::Wgs84Ellipsoid,
                &tx,
                &ty,
                &outflows,
                &inflows,
                beta,
                power_law,
                300,
                1e-9,
                0.0,
            )
            .unwrap();
        assert_eq!(gpu_dc.len(), cpu_dc.len());
        let mut row_sums = vec![0.0_f64; l];
        let mut col_sums = vec![0.0_f64; l];
        for ((gs, gd, gf), (cs, cd, cf)) in gpu_dc.iter().zip(&cpu_dc) {
            assert_eq!((gs, gd), (cs, cd));
            assert_f64_close(*gf, *cf, 1e-8, "doubly_constrained_gravity_flow");
            row_sums[*gs] += *gf;
            col_sums[*gd] += *gf;
        }
        for i in 0..l {
            assert_f64_close(row_sums[i], outflows[i], 1e-6, "sinkhorn_row_marginal");
            assert_f64_close(col_sums[i], inflows[i], 1e-6, "sinkhorn_col_marginal");
        }
    }
}

fn verify_kalman_rts_outliers_and_ptrail_parity(ctx: &CudaMobilityContext) {
    let sec = 1_000_000_000_i64;
    for mode in [
        CoordMode::PlanarMetres,
        CoordMode::Wgs84Sphere,
        CoordMode::Wgs84Ellipsoid,
    ] {
        let (x, y) = match mode {
            CoordMode::PlanarMetres => (
                vec![
                    7.0, // singleton
                    0.0, 10.0, 5000.0, 20.0, 32.0, 45.0, 45.0, 60.0, // spike at idx 3 + dup ts
                ],
                vec![9.0, 0.0, 5.0, 5000.0, 12.0, 22.0, 35.0, 35.0, 50.0],
            ),
            CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => (
                vec![
                    -73.990,
                    -73.9900, -73.9895, -73.5000, -73.9890, -73.9882, -73.9875, -73.9875, -73.9865,
                ],
                vec![
                    40.740,
                    40.7400, 40.7404, 41.2000, 40.7408, 40.7415, 40.7422, 40.7422, 40.7430,
                ],
            ),
        };
        let t = vec![
            sec,
            0,
            5 * sec,
            6 * sec,
            10 * sec,
            15 * sec,
            20 * sec,
            20 * sec,
            25 * sec,
        ];
        let buf = TrajectoryBuffer::new(vec![0, 0, 1, 9], x, y, t, Some(vec![1, 2, 3]), mode).unwrap();

        let (cpu_clean, cpu_mask) = clean_speed_outliers(&buf, 45.0).unwrap();
        let (gpu_clean, gpu_mask) = ctx.clean_speed_outliers(&buf, 45.0).unwrap();
        assert_eq!(gpu_mask, cpu_mask);
        assert_eq!(gpu_clean, cpu_clean);

        let cpu_smooth = smooth_kalman_rts(&cpu_clean, 6.0, 1.2).unwrap();
        let gpu_smooth = ctx.smooth_kalman_rts(&cpu_clean, 6.0, 1.2).unwrap();
        assert_eq!(gpu_smooth.traj_offsets(), cpu_smooth.traj_offsets());
        for i in 0..cpu_smooth.num_points() {
            assert_f64_close(gpu_smooth.x()[i], cpu_smooth.x()[i], 1e-10, "kalman_rts.x");
            assert_f64_close(gpu_smooth.y()[i], cpu_smooth.y()[i], 1e-10, "kalman_rts.y");
        }

        let cpu_pt = compute_ptrail_features(&cpu_clean);
        let gpu_pt = ctx.compute_ptrail_features(&cpu_clean).unwrap();
        for i in 0..cpu_clean.num_points() {
            assert_f64_close(gpu_pt.jerk_mps3[i], cpu_pt.jerk_mps3[i], 1e-9, "ptrail.jerk");
            assert_f64_close(
                gpu_pt.turn_angle_deg[i],
                cpu_pt.turn_angle_deg[i],
                1e-9,
                "ptrail.turn_angle",
            );
            assert_f64_close(
                gpu_pt.bearing_rate_dps[i],
                cpu_pt.bearing_rate_dps[i],
                1e-9,
                "ptrail.bearing_rate",
            );
        }
        for ti in 0..cpu_clean.num_trajectories() {
            assert_f64_close(
                gpu_pt.straightness_index[ti],
                cpu_pt.straightness_index[ti],
                1e-10,
                "ptrail.straightness",
            );
        }
    }
}

fn verify_vram_chained_pipeline(ctx: &CudaMobilityContext) {
    let sec = 1_000_000_000_i64;

    for mode in [
        CoordMode::PlanarMetres,
        CoordMode::Wgs84Sphere,
        CoordMode::Wgs84Ellipsoid,
    ] {
        let (x, y) = match mode {
            CoordMode::PlanarMetres => (
                vec![
                    12.0, // traj 1: singleton
                    // traj 2: 9-point curving path (~45-65 m per 5 s step)
                    0.0, 48.0, 102.0, 155.0, 210.0, 255.0, 290.0, 305.0, 310.0,
                ],
                vec![
                    -5.0, // traj 1
                    0.0, 4.0, 2.0, 14.0, 35.0, 72.0, 125.0, 185.0, 250.0,
                ],
            ),
            CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => (
                vec![
                    -73.990,
                    -73.9900, -73.9894, -73.9887, -73.9881, -73.9874, -73.9869, -73.9865, -73.9863,
                    -73.9862,
                ],
                vec![
                    40.740,
                    40.7400, 40.74005, 40.74002, 40.74015, 40.74035, 40.74070, 40.74120, 40.74175,
                    40.74235,
                ],
            ),
        };
        let t = vec![
            sec,
            0,
            5 * sec,
            10 * sec,
            15 * sec,
            20 * sec,
            25 * sec,
            30 * sec,
            35 * sec,
            40 * sec,
        ];
        // Traj 0 is empty `[0..0]`, Traj 1 is singleton `[0..1]`, Traj 2 has 9 points `[1..10]`.
        let buf =
            TrajectoryBuffer::new(vec![0, 0, 1, 10], x, y, t, Some(vec![7, 8, 9]), mode).unwrap();

        // 1. Chained 4-stage VRAM pipeline: upload -> smooth_kalman_rts -> kinematics + ptrail + gyration.
        ctx.reset_dtoh_count();
        let d_raw = DeviceTrajectoryBuffer::upload(ctx, &buf).unwrap();
        let raw_offsets_dptr = d_raw.traj_offsets_dptr();
        let raw_t_ns_dptr = d_raw.t_ns_dptr();
        let raw_ids_dptr = d_raw.traj_ids_dptr();
        let raw_x_dptr = d_raw.x_dptr();
        let raw_y_dptr = d_raw.y_dptr();
        let d_smooth = d_raw.smooth_kalman_rts_device(ctx, 6.0, 1.2).unwrap();

        // Immutable CSR metadata must be shared in O(1) via Arc with zero DtoD copies.
        assert_eq!(d_smooth.traj_offsets_dptr(), raw_offsets_dptr);
        assert_eq!(d_smooth.t_ns_dptr(), raw_t_ns_dptr);
        assert_eq!(d_smooth.traj_ids_dptr(), raw_ids_dptr);
        assert_ne!(d_smooth.x_dptr(), raw_x_dptr);
        assert_ne!(d_smooth.y_dptr(), raw_y_dptr);

        // Dropping `d_raw` frees raw `x`/`y` while `Arc` keeps shared metadata alive for downstream kernels.
        drop(d_raw);
        let d_kin = d_smooth.compute_kinematics_device(ctx).unwrap();
        let d_ptrail = d_smooth.ptrail_features_device(ctx).unwrap();
        let d_rg = d_smooth.radius_of_gyration_device(ctx).unwrap();
        assert_eq!(
            ctx.dtoh_count(),
            0,
            "chained 4-stage VRAM pipeline must perform zero DtoH copies"
        );

        // Download once after the chained pipeline and verify parity against CPU references.
        let gpu_smooth = d_smooth.download(ctx).unwrap();
        let gpu_kin = d_kin.download(ctx).unwrap();
        let gpu_ptrail = d_ptrail.download(ctx).unwrap();
        let gpu_rg = d_rg.download(ctx).unwrap();

        let cpu_smooth = smooth_kalman_rts(&buf, 6.0, 1.2).unwrap();
        let cpu_kin = compute_kinematics(&cpu_smooth);
        let cpu_ptrail = compute_ptrail_features(&cpu_smooth);
        let cpu_rg = radius_of_gyration_m(&cpu_smooth);

        assert_eq!(gpu_smooth.traj_offsets(), cpu_smooth.traj_offsets());
        assert_eq!(gpu_smooth.traj_ids(), cpu_smooth.traj_ids());
        assert_eq!(gpu_smooth.t_ns(), cpu_smooth.t_ns());
        for i in 0..cpu_smooth.num_points() {
            assert_f64_close(gpu_smooth.x()[i], cpu_smooth.x()[i], 1e-10, "vram_chain.smooth.x");
            assert_f64_close(gpu_smooth.y()[i], cpu_smooth.y()[i], 1e-10, "vram_chain.smooth.y");
            assert_f64_close(
                gpu_kin.step_dist_m[i],
                cpu_kin.step_dist_m[i],
                1e-7,
                "vram_chain.kin.step_dist_m",
            );
            assert_f64_close(gpu_kin.dt_s[i], cpu_kin.dt_s[i], 1e-12, "vram_chain.kin.dt_s");
            assert_f64_close(
                gpu_kin.speed_mps[i],
                cpu_kin.speed_mps[i],
                1e-7,
                "vram_chain.kin.speed_mps",
            );
            assert_f64_close(
                gpu_kin.accel_mps2[i],
                cpu_kin.accel_mps2[i],
                1e-7,
                "vram_chain.kin.accel_mps2",
            );
            assert_f64_close(
                gpu_kin.bearing_deg[i],
                cpu_kin.bearing_deg[i],
                1e-7,
                "vram_chain.kin.bearing_deg",
            );
            assert_f64_close(
                gpu_ptrail.jerk_mps3[i],
                cpu_ptrail.jerk_mps3[i],
                1e-7,
                "vram_chain.ptrail.jerk_mps3",
            );
            assert_f64_close(
                gpu_ptrail.turn_angle_deg[i],
                cpu_ptrail.turn_angle_deg[i],
                1e-7,
                "vram_chain.ptrail.turn_angle_deg",
            );
            assert_f64_close(
                gpu_ptrail.bearing_rate_dps[i],
                cpu_ptrail.bearing_rate_dps[i],
                1e-7,
                "vram_chain.ptrail.bearing_rate_dps",
            );
        }
        for ti in 0..cpu_smooth.num_trajectories() {
            assert_f64_close(
                gpu_kin.total_length_m[ti],
                cpu_kin.total_length_m[ti],
                1e-7,
                "vram_chain.kin.total_length_m",
            );
            assert_f64_close(
                gpu_kin.duration_s[ti],
                cpu_kin.duration_s[ti],
                1e-12,
                "vram_chain.kin.duration_s",
            );
            assert_f64_close(
                gpu_ptrail.straightness_index[ti],
                cpu_ptrail.straightness_index[ti],
                1e-8,
                "vram_chain.ptrail.straightness_index",
            );
            assert_f64_close(gpu_rg[ti], cpu_rg[ti], 1e-7, "vram_chain.rg");
        }

        // 2. Verify zero-DtoH device mask kernels (`clean_speed_outliers_mask_device`, `simplify_mask_device`).
        let d_raw_mask = DeviceTrajectoryBuffer::upload(ctx, &buf).unwrap();
        ctx.reset_dtoh_count();
        let d_clean_mask = d_raw_mask.clean_speed_outliers_mask_device(ctx, 45.0).unwrap();
        let d_simp_mask = d_smooth
            .simplify_mask_device(ctx, 22.0, SimplifyMethod::DouglasPeucker)
            .unwrap();
        assert_eq!(
            ctx.dtoh_count(),
            0,
            "device mask kernels must perform zero DtoH copies"
        );
        let gpu_clean_mask: Vec<bool> = d_clean_mask
            .download(ctx)
            .unwrap()
            .into_iter()
            .map(|b| b != 0)
            .collect();
        let gpu_simp_mask: Vec<bool> = d_simp_mask
            .download(ctx)
            .unwrap()
            .into_iter()
            .map(|b| b != 0)
            .collect();
        let (_, cpu_clean_mask) = clean_speed_outliers(&buf, 45.0).unwrap();
        let (_, cpu_simp_mask) =
            simplify_trajectories(&cpu_smooth, 22.0, SimplifyMethod::DouglasPeucker).unwrap();
        assert_eq!(gpu_clean_mask, cpu_clean_mask);
        assert_eq!(gpu_simp_mask, cpu_simp_mask);
    }

    // 3. Full `TrajectoryPipeline` (clean -> smooth -> simplify -> kinematics + ptrail + gyration)
    //    with a speed-teleport spike and a sharp L-turn so keep-masks are strictly well-conditioned.
    let noisy = TrajectoryBuffer::new(
        vec![0, 0, 1, 10],
        vec![
            5.0, // singleton
            // East along y = 0 with a 5000 m spike at index 3, then sharp North turn at x = 200 m
            0.0, 50.0, 5000.0, 100.0, 150.0, 200.0, 200.0, 200.0, 200.0,
        ],
        vec![
            5.0,
            0.0, 0.2, 5000.0, -0.2, 0.1, 0.0, 80.0, 160.0, 240.0,
        ],
        vec![
            sec,
            0,
            5 * sec,
            6 * sec,
            10 * sec,
            15 * sec,
            20 * sec,
            25 * sec,
            30 * sec,
            35 * sec,
        ],
        Some(vec![100, 200, 300]),
        CoordMode::PlanarMetres,
    )
    .unwrap();

    let pipeline = TrajectoryPipeline::new()
        .clean_speed_outliers(45.0)
        .smooth_kalman_rts(4.0, 1.5)
        .simplify(25.0, SimplifyMethod::TopDownTimeRatio)
        .with_kinematics()
        .with_ptrail()
        .with_gyration();

    let cpu_out = pipeline.run(&noisy, None).unwrap();
    let gpu_out = pipeline.run(&noisy, Some(ctx)).unwrap();
    assert_eq!(cpu_out.backend, PipelineBackend::CpuRayon);
    assert_eq!(gpu_out.backend, PipelineBackend::CudaVram);
    assert_eq!(
        gpu_out.intermediate_dtoh_count, 0,
        "full clean -> smooth -> simplify -> analytics GPU pipeline must execute zero intermediate DtoH"
    );
    assert_eq!(
        gpu_out.trajectories.traj_offsets(),
        cpu_out.trajectories.traj_offsets()
    );
    assert_eq!(gpu_out.trajectories.t_ns(), cpu_out.trajectories.t_ns());
    for i in 0..cpu_out.trajectories.num_points() {
        assert_f64_close(
            gpu_out.trajectories.x()[i],
            cpu_out.trajectories.x()[i],
            1e-9,
            "pipeline.traj.x",
        );
        assert_f64_close(
            gpu_out.trajectories.y()[i],
            cpu_out.trajectories.y()[i],
            1e-9,
            "pipeline.traj.y",
        );
    }
    let gk = gpu_out.kinematics.as_ref().unwrap();
    let ck = cpu_out.kinematics.as_ref().unwrap();
    let gp = gpu_out.ptrail.as_ref().unwrap();
    let cp = cpu_out.ptrail.as_ref().unwrap();
    let grg = gpu_out.radius_of_gyration_m.as_ref().unwrap();
    let crg = cpu_out.radius_of_gyration_m.as_ref().unwrap();
    for i in 0..ck.speed_mps.len() {
        assert_f64_close(gk.speed_mps[i], ck.speed_mps[i], 1e-7, "pipeline.speed");
        assert_f64_close(gk.accel_mps2[i], ck.accel_mps2[i], 1e-7, "pipeline.accel");
        assert_f64_close(gp.jerk_mps3[i], cp.jerk_mps3[i], 1e-7, "pipeline.jerk");
        assert_f64_close(
            gp.turn_angle_deg[i],
            cp.turn_angle_deg[i],
            1e-7,
            "pipeline.turn_angle",
        );
    }
    for ti in 0..crg.len() {
        assert_f64_close(grg[ti], crg[ti], 1e-7, "pipeline.rg");
        assert_f64_close(
            gp.straightness_index[ti],
            cp.straightness_index[ti],
            1e-8,
            "pipeline.straightness",
        );
    }
}

fn main() {
    let ctx = match CudaMobilityContext::open(0) {
        Ok(ctx) => ctx,
        Err(err) if err.refusal_class == RefusalClass::MissingCapability => {
            eprintln!("SKIP gpu_oracle_gate: {err}");
            std::process::exit(77);
        }
        Err(err) => {
            eprintln!("FAIL gpu_oracle_gate: {err}");
            std::process::exit(1);
        }
    };

    verify_zero_dtoh_device_pipeline(&ctx);
    verify_vram_chained_pipeline(&ctx);
    verify_kinematics_and_gyration_all_modes(&ctx);
    verify_simplify_and_spiral_71(&ctx);
    verify_staypoints_short_and_warp_buckets(&ctx);
    verify_entropies_and_collective_flows(&ctx);
    verify_epr_100k_agents_and_gt64_tiles(&ctx);
    verify_map_matching_parity(&ctx);
    verify_spatial_grid_map_matching_parity(&ctx);
    verify_trackintel_dbscan_parity(&ctx);
    verify_skmob_ext_and_sinkhorn_parity(&ctx);
    verify_kalman_rts_outliers_and_ptrail_parity(&ctx);

    println!(
        "PASS gpu_oracle_gate on SM {}.{} ({} SMs, {} B shmem/block)",
        ctx.props.compute_major,
        ctx.props.compute_minor,
        ctx.props.multiprocessor_count,
        ctx.props.max_shared_mem_per_block
    );
}
