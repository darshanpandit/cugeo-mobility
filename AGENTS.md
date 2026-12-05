<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-mobility contributor guide

`cugeo-mobility` is a standalone Rust + CUDA (`f64` NVRTC) mobility analytics engine built natively on Apache Arrow 60, Zstd Parquet, and zero-copy Arrow PyCapsule / `ARROW_DEVICE_CUDA` interchange.

## Crate Architecture

- **`crates/core`**: Segmented CSR `TrajectoryBuffer`, Arrow 60 C Data / `ARROW_DEVICE_CUDA` FFI, Zstd Parquet I/O (`parquet 60`), and parallel Rayon host algorithms built on standard Rust crates (`geo 0.34`, `rstar 0.14`, `petgraph 0.8`, `nalgebra 0.35`).
- **`crates/cuda`**: Runtime-loaded CUDA Driver + NVRTC `binary64` (`f64`) kernels (`21` kernels across `8` `.cu` modules), `DeviceTrajectoryBuffer`, zero-`DtoH` chained VRAM `TrajectoryPipeline`, and the `gpu_oracle_gate` parity binary.
- **`crates/cli`**: Standalone `cugeo-mobility` Parquet CLI (`clap`) for GPU/CPU trajectory pipelines, stay-points, OD flows, and Density-EPR synthesis.
- **`crates/python` + `python/cugeo/mobility/`**: PyO3 (`abi3-py312`) zero-copy Arrow PyCapsule (`__arrow_c_stream__` / `__arrow_c_array__`) Python frontend for PyArrow, Polars, and DuckDB with zero Pandas/GeoPandas/Shapely runtime dependencies.

## Memory and Numerical Contracts

- **Segmented CSR layout.** `TrajectoryBuffer` stores `M` trajectories across `N` points using `traj_offsets` of length `M + 1` (`0 == traj_offsets[0] <= ... <= traj_offsets[M] == N`), `x` (`f64`), `y` (`f64`), and `t_ns` (`i64` epoch nanoseconds, non-decreasing within each trajectory).
- **`float64` coordinates.** Raw geographic and projected coordinates stay `f64` on host and device to prevent catastrophic cancellation on 1 Hz GPS deltas.
- **Zero-`DtoH` VRAM chaining.** `DeviceTrajectoryBuffer` shares immutable CSR metadata via `Arc<DeviceBuffer<i64>>` so chained transforms (`clean -> smooth_kalman_rts -> simplify -> kinematics / ptrail / gyration`) run without intermediate host round-trips.
- **Hardware-property dispatch.** `crates/cuda` queries runtime device attributes (compute capability, SM count, max shared memory per block) via `libcuda.so.1`. Never branch on GPU marketing names or PCI IDs.
- **Dynamic CUDA loading.** `crates/cuda` loads `libcuda.so.1` and `libnvrtc.so` at run time so host builds and unit tests compile without a local CUDA toolkit. Missing drivers return `ErrorCode::CudaDriverUnavailable` (`RefusalClass::MissingCapability`), and `gpu_oracle_gate` exits `77` (`SKIP`), never a silent pass.

## Verification & Remote GPU Qualification (`ai-beast` and `erebus`)

```bash
# Local Rust + CLI + Arrow/Polars/DuckDB Python checks
cargo clippy --workspace --all-targets -- -D warnings
RUSTFLAGS="-D warnings" cargo test
.venv/bin/pytest -v tests/test_engine.py

# Live SM 80+ GPU qualification (NVRTC parity + compute-sanitizer)
python3 tools/gpu_fleet.py probe --hosts ai-beast,erebus
python3 tools/gpu_fleet.py run --hosts ai-beast,erebus
```
