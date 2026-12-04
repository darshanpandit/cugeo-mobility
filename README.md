<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-mobility

GPU-accelerated trajectory analytics and human mobility library written in **Rust + runtime-loaded CUDA Driver/NVRTC (`binary64` `f64` kernels) + PyO3 (`abi3-py312`)**, designed for zero-copy interoperability with [`NVIDIA/cugeo`](https://github.com/NVIDIA/cugeo) (`cugeo-geometry`, `cugeo-proj`, `cugeo-raster`) via Arrow C Data & Arrow C Device buffers (`ARROW_DEVICE_CUDA = 2`).

Provides high-throughput GPU/CPU drop-in adapters for **MovingPandas**, **scikit-mobility**, **Trackintel**, **PTRAIL/PyMove**, and **HMM road-network map-matching** over segmented CSR trajectory buffers.

---

## Capabilities & Kernel Coverage (21 `binary64` CUDA Kernels)

| Ecosystem | Operations | Host Reference (`crates/core`) | CUDA/NVRTC Kernels (`crates/cuda`) |
| :--- | :--- | :--- | :--- |
| **CSR & Zero-Copy FFI** | Segmented `TrajectoryBuffer` (`traj_offsets`, `f64` `x/y`, `i64` `t_ns`), Arrow C Data / Arrow C Device (`ARROW_DEVICE_CUDA = 2`), GeoArrow `geoarrow.linestring` | `buffer.rs`, `arrow_ffi.rs`, `geodesy.rs` (`PlanarMetres`, `Wgs84Sphere`, `Wgs84Ellipsoid` Vincenty) | `DeviceBuffer<T>`, zero-`DtoH` `DeviceTrajectoryBuffer` |
| **MovingPandas** | Step/summary kinematics (distance, duration, speed, acceleration, bearing), observation-gap splitting, iterative Douglas-Peucker & Top-Down Time-Ratio (TDTR) simplification | `kinematics.rs`, `simplify.rs` | `kernels.cu` (`kinematics_step_f64`, `kinematics_summary_f64`, `gyration_f64`, `simplify_csr_f64`) |
| **Kalman-RTS, Outliers & PTRAIL** | Speed-teleport outlier filtering, constant-velocity Kalman Filter + Rauch-Tung-Striebel (RTS) smoother, jerk, turn angle, bearing rate, straightness index | `kalman_ptrail.rs` | `kalman_ptrail_kernel.cu` (`clean_speed_outliers_csr_f64`, `kalman_rts_cv_csr_f64`, `ptrail_features_csr_f64`) |
| **Trackintel** | Sliding-window stay-points (with gap resets), `Triplegs` extraction (with movement gap splitting & `user_id` attribution), 3-stage DBSCAN `Locations` (circular longitude centroids across `±180°`), activity-delimited `Trips` | `staypoints.rs`, `trackintel.rs` | `staypoints_kernel.cu` (`staypoints_short_csr_f64`, `staypoints_warp_csr_f64`), `trackintel_kernel.cu` (`dbscan_core_degree_f64`, `dbscan_propagate_core_labels_f64`, `dbscan_assign_border_f64`) |
| **scikit-mobility** | Radius of gyration, $k$-radius of gyration, random/uncorrelated/Lempel-Ziv real entropy, nighttime home location, max distance from home, jump lengths & waiting times, Radiation flows, singly- & doubly-constrained (Sinkhorn-Knopp) Gravity flows, Philox-4x32-10 Density-EPR | `skmob.rs`, `skmob_ext.rs`, `epr.rs` | `skmob_kernels.cu` (`entropies_csr_f64`, `radiation_tiled_f64`, `gravity_singly_tiled_f64`, `epr_philox_csr_f64`), `skmob_ext_kernel.cu` (`k_gyration_csr_f64`, `home_and_max_dist_csr_f64`, `sinkhorn_gravity_{row,col,emit}_f64`) |
| **HMM Map-Matching** | Directed `RoadNetworkCsr`, 2D CSR spatial-grid top-$k$ candidate prefiltering (antimeridian + polar safe), batched Viterbi decoding with bounded Dijkstra routing & broken-transition recovery | `mapmatch.rs`, `spatial_grid.rs` | `mapmatch_kernel.cu` (`hmm_candidates_emission_f64`, `viterbi_decode_csr_f64`), `spatial_grid_kernel.cu` (`hmm_candidates_grid_emission_f64`) |

---

## Architecture

```mermaid
flowchart TD
    PY["Python Frontends: TrajectoryCollection (MovingPandas) | TrajDataFrame (scikit-mobility / Trackintel)"] --> PYO3["crates/python (PyO3 abi3-py312: cugeo.mobility._rust)"]
    PYO3 --> CORE["crates/core (Segmented CSR TrajectoryBuffer, Arrow C Data/Device FFI, Rayon f64 Reference)"]
    PYO3 --> CUDA["crates/cuda (Runtime CUDA Driver + NVRTC f64 Kernels, DeviceTrajectoryBuffer)"]
    CUDA --> CORE
    CORE <-->|"__arrow_c_device_array__ (ARROW_DEVICE_CUDA = 2)"| CUGEO["NVIDIA/cugeo (cugeo-geometry, cugeo-proj, cugeo-raster)"]
```

---

## Quickstart

### 1. Rust Host Tests & Clippy

```bash
cargo clippy --workspace --all-targets -- -D warnings
RUSTFLAGS="-D warnings" cargo test
```

### 2. Python Extension & Differential Oracle Suite (vs. Live `movingpandas` & `trackintel`)

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python maturin pytest numpy pandas geopandas shapely pyarrow pyproj movingpandas trackintel
VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --release --manifest-path crates/python/Cargo.toml
.venv/bin/pytest -v tests/test_differential_oracle.py
```

### 3. Live NVIDIA GPU Qualification (`ai-beast` & `erebus`)

Run directly on a CUDA-capable host (SM 80+):

```bash
RUSTFLAGS="-D warnings" cargo run --release -p cugeo-mobility-cuda --bin gpu_oracle_gate
compute-sanitizer --tool memcheck --error-exitcode=1 target/release/gpu_oracle_gate
```

Or dispatch across SSH GPU hosts (`ai-beast`, `erebus`) from your Tailscale machine:

```bash
python3 tools/gpu_fleet.py probe --hosts ai-beast,erebus
python3 tools/gpu_fleet.py run --hosts ai-beast,erebus
```

---

## License

Licensed under the [Apache-2.0 License](LICENSE).