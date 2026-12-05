<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-mobility

GPU-native trajectory analytics and human mobility engine written in **Rust + runtime-loaded CUDA Driver/NVRTC (`binary64` `f64` kernels)**, built natively on **Apache Arrow 60, Zstd Parquet, Polars, DuckDB**, and zero-copy **`ARROW_DEVICE_CUDA`** interoperability with [`NVIDIA/cugeo`](https://github.com/NVIDIA/cugeo).

Zero runtime dependency on Pandas, GeoPandas, Shapely, MovingPandas, scikit-mobility, or Trackintel.

---

## Architecture (`Rust -> GPU` + Arrow/Parquet/Polars)

```mermaid
flowchart TD
    CLI["Rust CLI: cugeo-mobility (Parquet -> GPU/CPU -> Parquet)"] --> CORE & CUDA
    PY["Python API: cugeo.mobility (Arrow PyCapsule <-> PyArrow / Polars / DuckDB)"] --> PYO3["crates/python (PyO3 abi3-py312, zero-copy __arrow_c_stream__)"]
    PYO3 --> CORE["crates/core (Arrow 60, Parquet 60, geo 0.34, rstar 0.14, petgraph 0.8, nalgebra 0.35, rayon)"]
    PYO3 --> CUDA["crates/cuda (21 f64 CUDA/NVRTC Kernels + Zero-DtoH VRAM TrajectoryPipeline)"]
    CUDA --> CORE
    CUDA <-->|"__arrow_c_device_array__ (ARROW_DEVICE_CUDA = 2)"| CUGEO["NVIDIA/cugeo (cugeo-geometry, cugeo-proj, cugeo-raster)"]
```

### Core Capabilities (21 `binary64` CUDA Kernels + Standard Rust Crates)
- **Zero-Copy Arrow & Native Parquet I/O (`arrow 60`, `parquet 60`):** Stream Zstd Parquet files directly into CSR `TrajectoryBuffer` with projection pushdown, and pass Arrow tables zero-copy between Rust, **PyArrow**, **Polars**, and **DuckDB** via the Arrow PyCapsule Interface (`__arrow_c_stream__` / `__arrow_c_array__`).
- **VRAM-Resident Chained Pipelines (`TrajectoryPipeline`):** Chain `clean_outliers -> smooth_kalman_rts -> simplify -> kinematics / ptrail / gyration` entirely in GPU VRAM with **`intermediate_dtoh_count == 0`** (`O(1)` `Arc` sharing of immutable CSR metadata across coordinate transforms), falling back transparently to parallel Rayon CPU when no GPU is present.
- **Geodesy, Smoothing & Kinematics (`geo 0.34`, `nalgebra 0.35`):** Planar, WGS 84 sphere, and WGS 84 ellipsoid (Karney/Vincenty) kinematics, observation-gap splitting, speed-outlier filtering, constant-velocity Kalman-RTS smoother, Douglas-Peucker & Top-Down Time-Ratio (TDTR) simplification, and higher-order jerk / turn-angle / bearing-rate / straightness features.
- **Stops, Locations & Trips (`rstar 0.14`):** Sliding-window stay-points (short + warp-ballot GPU kernels), gap-aware triplegs, 3-stage GPU/R*-tree DBSCAN locations with `±180°` circular longitude centroids, and activity-delimited trips.
- **Human Mobility Metrics, OD Flows & Synthetic EPR:** Radius of gyration, $k$-radius of gyration, random/uncorrelated/Lempel-Ziv real entropy, nighttime home & max distance, jump lengths & waiting times, tiled Radiation, singly- and doubly-constrained (Sinkhorn-Knopp) Gravity flows, and stateless Philox-4x32-10 Density-EPR.
- **Road-Network HMM Map-Matching (`petgraph 0.8`, `rstar 0.14`):** Reusable pre-indexed `RoadNetwork` (directed CSR + 2D GPU spatial grid / CPU R*-tree) with batched log-space Viterbi decoding and bounded Dijkstra routing.

---

## Quickstart

### 1. Rust Workspace & Standalone CLI

```bash
cargo clippy --workspace --all-targets -- -D warnings
RUSTFLAGS="-D warnings" cargo test

# Run directly on Parquet files (auto-uses GPU if available, or pass --cpu)
cargo run --release -p cugeo-mobility-cli -- gpu-info
cargo run --release -p cugeo-mobility-cli -- pipeline input.parquet \
  --max-speed-mps 45 --smooth --simplify-m 10 --kinematics --ptrail \
  --staypoints-dist-m 100 --staypoints-min-duration-s 300 --out-dir ./out
```

### 2. Python Engine (PyArrow / Polars / DuckDB)

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python maturin pyarrow polars duckdb pytest
VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --release --manifest-path crates/python/Cargo.toml
.venv/bin/pytest -v tests/test_engine.py
```

```python
import polars as pl
import cugeo.mobility as cm

# Zero-copy ingest from Parquet, Polars, PyArrow, or DuckDB
trajs = cm.Trajectories.from_parquet("gps.parquet", coord_mode="wgs84_ellipsoid")
# Or: trajs = cm.Trajectories.from_arrow(pl.read_parquet("gps.parquet"))

# Chained VRAM-resident GPU pipeline (auto-falls back to Rayon CPU if no GPU)
res = (
    trajs.pipeline()
    .clean_outliers(max_speed_mps=45.0)
    .smooth_kalman_rts(measurement_sigma_m=5.0, process_accel_sigma_mps2=1.0)
    .simplify(tolerance_m=10.0, method="tdtr")
    .with_kinematics()
    .with_ptrail()
    .with_gyration()
    .with_staypoints(dist_threshold_m=100.0, min_duration_s=300.0, gap_s=900.0)
    .run()
)

# Zero-copy Arrow -> Polars / DuckDB
kin_df = pl.from_arrow(res.kinematics_points)
stops_df = pl.from_arrow(res.staypoints)
res.trajectories.to_parquet("cleaned_smoothed.parquet")

# Reusable pre-indexed road network for HMM map-matching
net = cm.RoadNetwork(num_nodes=n_nodes, edges=road_edges, coord_mode="wgs84_ellipsoid")
matched = res.trajectories.map_match(net, search_radius_m=50.0, max_candidates=8)
```

### 3. Live NVIDIA GPU Qualification (`ai-beast` & `erebus`)

```bash
# Directly on an SM 80+ CUDA machine
RUSTFLAGS="-D warnings" cargo run --release -p cugeo-mobility-cuda --bin gpu_oracle_gate
compute-sanitizer --tool memcheck --error-exitcode=1 target/release/gpu_oracle_gate

# Or remotely across your SSH GPU hosts
python3 tools/gpu_fleet.py probe --hosts ai-beast,erebus
python3 tools/gpu_fleet.py run --hosts ai-beast,erebus
```

---

## License

Licensed under the [Apache-2.0 License](LICENSE).