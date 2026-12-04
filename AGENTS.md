# cugeo-mobility contributor guide

Read the root [`AGENTS.md`](../AGENTS.md) first. All repository rules on simplicity,
meaning-based dispatch, hardware-property dispatch, refusal codes, comments, and
independent oracles apply here.

## Reference engines

| Domain | Reference authority | Semantics |
| --- | --- | --- |
| Trajectory splitting, kinematics, generalization (Douglas-Peucker, TDTR) | `movingpandas` (`>=0.19`) | Planar metric or WGS 84 geodetic coordinates; synchronous Euclidean/geodesic TDTR residuals |
| Individual & collective mobility metrics, Gravity & Radiation flows, EPR | `scikit-mobility` (`>=1.3`) | WGS 84 mean-sphere (`6371008.8 m`) or ellipsoid distances; Lempel-Ziv 76 real entropy |
| Transport hierarchy (`Positionfixes` -> `Staypoints` -> `Triplegs` -> `Locations`) | `trackintel` (`>=1.3`) | Sliding-window spatial diameter and minimum duration thresholds |

Coordinate transformations belong to `cugeo-proj`. Polygon predicates, spatial
joins, road-network nearest-segment queries, and GeoParquet/OSM PBF I/O belong
to `cugeo-geometry`.

## Memory and numerical contracts

- **Segmented CSR layout.** `TrajectoryBuffer` stores `M` trajectories across `N`
  points using `traj_offsets` of length `M + 1` (`0 == traj_offsets[0] <= ... <= traj_offsets[M] == N`),
  `x` (`f64`), `y` (`f64`), and `t_ns` (`i64` epoch nanoseconds, non-decreasing
  within each trajectory).
- **`float64` coordinates.** Raw geographic and projected coordinates stay `f64`
  on host and device to prevent catastrophic cancellation on 1 Hz GPS deltas.
- **Hardware-property dispatch.** `crates/cuda` queries runtime device attributes
  (compute capability, SM count, max shared memory per block) via `libcuda.so.1`.
  Never branch on GPU marketing names or PCI IDs.
- **Dynamic CUDA loading.** `crates/cuda` loads `libcuda.so.1` and `libnvrtc.so`
  at run time so host builds and unit tests compile without a local CUDA toolkit.
  Missing drivers return `ErrorCode::CudaDriverUnavailable` (`RefusalClass::MissingCapability`),
  and GPU-only tests report `SKIP` (exit 77 on CLI runners), never a silent pass.

## Remote GPU verification (`ai-beast` and `erebus`)

Run GPU parity and `compute-sanitizer` checks through `tools/gpu_fleet.py`:

```bash
python3 tools/gpu_fleet.py probe
python3 tools/gpu_fleet.py exec --host auto --subdir cugeo-mobility -- \
  cargo test --release -p cugeo-mobility-cuda
```
