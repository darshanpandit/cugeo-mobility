// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Self-contained NVRTC binary64 stay-point extraction kernels over segmented CSR trajectories.
//
// Contract (Trackintel O(N) sliding-window semantics):
// - Coordinate modes: `0` = PlanarMetres, `1` = Wgs84Sphere (R = 6371008.8 m), `2` = Wgs84Ellipsoid.
// - Units: planar metres or geographic degrees `(lon, lat)`, threshold in metres, timestamps and
//   `max_gap_ns` in `i64` nanoseconds (`max_gap_ns <= 0` disables gap resets).
// - Sliding-window rule per trajectory `[base .. base + n)`:
//   - `start = 0`, `curr = 1`, iterating `curr < n`:
//     - When `max_gap_ns > 0 && (t_ns[base + curr] - t_ns[base + curr - 1]) > max_gap_ns`,
//       reset `start = curr` and advance `curr += 1` without emitting.
//     - When `cugeo_mob_dist_m(mode, p_start, p_curr) >= dist_threshold_m`, emit a stay-point over
//       `[start .. curr)` with `started_at_ns = t_ns[base + start]` and `finished_at_ns = t_ns[base + curr]`
//       if `(t_ns[base + curr] - t_ns[base + start]) >= min_duration_ns`, then reset `start = curr`.
//   - At `curr == n`, when `include_last != 0 && start < n` and
//     `(t_ns[base + n - 1] - t_ns[base + start]) >= min_duration_ns`, emit `[start .. n)` with
//     `finished_at_ns = t_ns[base + n - 1]`.
// - Two-pass zero-atomic pipeline:
//   1. `staypoints_count_csr_f64` / `staypoints_warp_count_csr_f64` compute exact per-trajectory counts.
//   2. Exclusive scan produces `sp_offsets` (`len == num_trajs + 1`).
//   3. `staypoints_emit_csr_f64` / `staypoints_warp_csr_f64` write each trajectory's stay-points into
//      `[sp_offsets[ti], sp_offsets[ti + 1])` in deterministic trajectory order with zero atomics.

#ifndef CUGEO_MOBILITY_GEODESY_CUH
__device__ double cugeo_mob_dist_m(int mode, double x1, double y1, double x2, double y2);
#endif

namespace {

// Overflow-safe non-negative span for monotonic `t_hi >= t_lo`.
__device__ __forceinline__ unsigned long long sp_span_ns(long long t_lo, long long t_hi) {
    return (unsigned long long)t_hi - (unsigned long long)t_lo;
}

__device__ __forceinline__ void sp_scalar_emit_window(
    long long out_idx,
    long long traj_id,
    long long base,
    long long lo,
    long long hi,
    long long finished_ns,
    const double* __restrict__ x,
    const double* __restrict__ y,
    const long long* __restrict__ t_ns,
    long long* __restrict__ out_traj_id,
    double* __restrict__ out_x,
    double* __restrict__ out_y,
    long long* __restrict__ out_started_ns,
    long long* __restrict__ out_finished_ns,
    long long* __restrict__ out_point_count,
    long long* __restrict__ out_start_offset,
    long long* __restrict__ out_end_offset
) {
    double sx = 0.0;
    double sy = 0.0;
    for (long long k = lo; k < hi; ++k) {
        sx += x[base + k];
        sy += y[base + k];
    }
    long long count = hi - lo;
    out_traj_id[out_idx] = traj_id;
    out_x[out_idx] = sx / (double)count;
    out_y[out_idx] = sy / (double)count;
    out_started_ns[out_idx] = t_ns[base + lo];
    out_finished_ns[out_idx] = finished_ns;
    out_point_count[out_idx] = count;
    out_start_offset[out_idx] = base + lo;
    out_end_offset[out_idx] = base + hi;
}

// All 32 lanes of the warp must execute in lockstep with warp-uniform `(base, n, anchor, xa, ya)`.
__device__ __forceinline__ long long sp_warp_find_event(
    int lane,
    int mode,
    double dist_threshold_m,
    long long max_gap_ns,
    long long base,
    long long n,
    long long anchor,
    double xa,
    double ya,
    const double* __restrict__ x,
    const double* __restrict__ y,
    const long long* __restrict__ t_ns,
    bool* out_is_gap
) {
    for (long long base_j = anchor + 1; base_j < n; base_j += 32) {
        long long cand = base_j + (long long)lane;
        bool is_gap = false;
        bool is_exit = false;
        if (cand < n) {
            if (max_gap_ns > 0
                && sp_span_ns(t_ns[base + cand - 1], t_ns[base + cand]) > (unsigned long long)max_gap_ns)
            {
                is_gap = true;
            } else if (cugeo_mob_dist_m(mode, xa, ya, x[base + cand], y[base + cand]) >= dist_threshold_m) {
                is_exit = true;
            }
        }
        unsigned int event_mask = __ballot_sync(0xffffffffu, is_gap || is_exit);
        if (event_mask != 0u) {
            unsigned int gap_mask = __ballot_sync(0xffffffffu, is_gap);
            int first_lane = __ffs((int)event_mask) - 1;
            *out_is_gap = ((gap_mask >> first_lane) & 1u) != 0u;
            return base_j + (long long)first_lane;
        }
    }
    *out_is_gap = false;
    return n;
}

// All 32 lanes of the warp must execute in lockstep with `hi > lo`.
__device__ __forceinline__ void sp_warp_emit_window(
    int lane,
    long long out_idx,
    long long traj_id,
    long long base,
    long long lo,
    long long hi,
    long long finished_ns,
    const double* __restrict__ x,
    const double* __restrict__ y,
    const long long* __restrict__ t_ns,
    long long* __restrict__ out_traj_id,
    double* __restrict__ out_x,
    double* __restrict__ out_y,
    long long* __restrict__ out_started_ns,
    long long* __restrict__ out_finished_ns,
    long long* __restrict__ out_point_count,
    long long* __restrict__ out_start_offset,
    long long* __restrict__ out_end_offset
) {
    double sx = 0.0;
    double sy = 0.0;
    for (long long k = lo + (long long)lane; k < hi; k += 32) {
        sx += x[base + k];
        sy += y[base + k];
    }
    for (int delta = 16; delta > 0; delta >>= 1) {
        sx += __shfl_down_sync(0xffffffffu, sx, (unsigned int)delta);
        sy += __shfl_down_sync(0xffffffffu, sy, (unsigned int)delta);
    }
    if (lane == 0) {
        long long count = hi - lo;
        out_traj_id[out_idx] = traj_id;
        out_x[out_idx] = sx / (double)count;
        out_y[out_idx] = sy / (double)count;
        out_started_ns[out_idx] = t_ns[base + lo];
        out_finished_ns[out_idx] = finished_ns;
        out_point_count[out_idx] = count;
        out_start_offset[out_idx] = base + lo;
        out_end_offset[out_idx] = base + hi;
    }
}

} // namespace

// Pass 1 (thread-per-trajectory): count stay-points for `num_items` trajectories.
extern "C" __global__ void staypoints_count_csr_f64(
    int num_items,
    int mode,
    double dist_threshold_m,
    long long min_duration_ns,
    long long max_gap_ns,
    int include_last,
    const int* __restrict__ traj_indices,
    const long long* __restrict__ offsets,
    const double* __restrict__ x,
    const double* __restrict__ y,
    const long long* __restrict__ t_ns,
    long long* __restrict__ out_counts
) {
    if (num_items <= 0) return;
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (idx >= (unsigned long long)num_items) return;

    int ti = (traj_indices != nullptr) ? traj_indices[idx] : (int)idx;
    long long base = offsets[ti];
    long long end = offsets[ti + 1];
    long long n = end - base;
    unsigned long long min_dur = (unsigned long long)min_duration_ns;

    long long count = 0;
    long long start = 0;
    long long curr = 1;
    while (curr < n) {
        if (max_gap_ns > 0
            && sp_span_ns(t_ns[base + curr - 1], t_ns[base + curr]) > (unsigned long long)max_gap_ns)
        {
            start = curr;
            curr += 1;
            continue;
        }
        if (cugeo_mob_dist_m(mode, x[base + start], y[base + start], x[base + curr], y[base + curr]) >= dist_threshold_m) {
            if (sp_span_ns(t_ns[base + start], t_ns[base + curr]) >= min_dur) {
                ++count;
            }
            start = curr;
        }
        curr += 1;
    }
    if (include_last != 0 && start < n) {
        if (sp_span_ns(t_ns[base + start], t_ns[base + n - 1]) >= min_dur) {
            ++count;
        }
    }
    out_counts[ti] = count;
}

// Pass 1 (warp-per-trajectory): count stay-points on long trajectories (`len > 256`) using
// 32-lane `__ballot_sync` event probing. Requires `blockDim.x` to be a multiple of 32.
extern "C" __global__ void staypoints_warp_count_csr_f64(
    int num_items,
    int mode,
    double dist_threshold_m,
    long long min_duration_ns,
    long long max_gap_ns,
    int include_last,
    const int* __restrict__ traj_indices,
    const long long* __restrict__ offsets,
    const double* __restrict__ x,
    const double* __restrict__ y,
    const long long* __restrict__ t_ns,
    long long* __restrict__ out_counts
) {
    if (num_items <= 0) return;
    unsigned long long global_tid =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    unsigned long long warp_id = global_tid >> 5;
    if (warp_id >= (unsigned long long)num_items) return;

    int lane = (int)(threadIdx.x & 31u);
    int ti = (traj_indices != nullptr) ? traj_indices[warp_id] : (int)warp_id;
    long long base = offsets[ti];
    long long end = offsets[ti + 1];
    long long n = end - base;
    unsigned long long min_dur = (unsigned long long)min_duration_ns;

    long long count = 0;
    long long start = 0;
    while (start + 1 < n) {
        double xs = x[base + start];
        double ys = y[base + start];
        bool is_gap = false;
        long long curr = sp_warp_find_event(
            lane,
            mode,
            dist_threshold_m,
            max_gap_ns,
            base,
            n,
            start,
            xs,
            ys,
            x,
            y,
            t_ns,
            &is_gap
        );
        if (curr < n) {
            if (!is_gap && sp_span_ns(t_ns[base + start], t_ns[base + curr]) >= min_dur) {
                ++count;
            }
            start = curr;
        } else {
            break;
        }
    }
    if (include_last != 0 && start < n) {
        if (sp_span_ns(t_ns[base + start], t_ns[base + n - 1]) >= min_dur) {
            ++count;
        }
    }
    if (lane == 0) {
        out_counts[ti] = count;
    }
}

// Pass 2 (thread-per-trajectory): emit stay-points into `[sp_offsets[ti], sp_offsets[ti + 1])`.
extern "C" __global__ void staypoints_emit_csr_f64(
    int num_items,
    int mode,
    double dist_threshold_m,
    long long min_duration_ns,
    long long max_gap_ns,
    int include_last,
    const int* __restrict__ traj_indices,
    const long long* __restrict__ offsets,
    const double* __restrict__ x,
    const double* __restrict__ y,
    const long long* __restrict__ t_ns,
    const long long* __restrict__ traj_ids,
    const long long* __restrict__ sp_offsets,
    long long* __restrict__ out_traj_id,
    double* __restrict__ out_x,
    double* __restrict__ out_y,
    long long* __restrict__ out_started_ns,
    long long* __restrict__ out_finished_ns,
    long long* __restrict__ out_point_count,
    long long* __restrict__ out_start_offset,
    long long* __restrict__ out_end_offset
) {
    if (num_items <= 0) return;
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (idx >= (unsigned long long)num_items) return;

    int ti = (traj_indices != nullptr) ? traj_indices[idx] : (int)idx;
    long long write_pos = sp_offsets[ti];
    long long sp_end = sp_offsets[ti + 1];
    if (write_pos >= sp_end) return;

    long long base = offsets[ti];
    long long end = offsets[ti + 1];
    long long n = end - base;
    long long traj_id = (traj_ids != nullptr) ? traj_ids[ti] : (long long)ti;
    unsigned long long min_dur = (unsigned long long)min_duration_ns;

    long long start = 0;
    long long curr = 1;
    while (curr < n && write_pos < sp_end) {
        if (max_gap_ns > 0
            && sp_span_ns(t_ns[base + curr - 1], t_ns[base + curr]) > (unsigned long long)max_gap_ns)
        {
            start = curr;
            curr += 1;
            continue;
        }
        if (cugeo_mob_dist_m(mode, x[base + start], y[base + start], x[base + curr], y[base + curr]) >= dist_threshold_m) {
            if (sp_span_ns(t_ns[base + start], t_ns[base + curr]) >= min_dur) {
                sp_scalar_emit_window(
                    write_pos,
                    traj_id,
                    base,
                    start,
                    curr,
                    t_ns[base + curr],
                    x,
                    y,
                    t_ns,
                    out_traj_id,
                    out_x,
                    out_y,
                    out_started_ns,
                    out_finished_ns,
                    out_point_count,
                    out_start_offset,
                    out_end_offset
                );
                ++write_pos;
            }
            start = curr;
        }
        curr += 1;
    }
    if (include_last != 0 && start < n && write_pos < sp_end) {
        if (sp_span_ns(t_ns[base + start], t_ns[base + n - 1]) >= min_dur) {
            sp_scalar_emit_window(
                write_pos,
                traj_id,
                base,
                start,
                n,
                t_ns[base + n - 1],
                x,
                y,
                t_ns,
                out_traj_id,
                out_x,
                out_y,
                out_started_ns,
                out_finished_ns,
                out_point_count,
                out_start_offset,
                out_end_offset
            );
            ++write_pos;
        }
    }
}

// Pass 2 (warp-per-trajectory): emit stay-points on long trajectories (`len > 256`) using
// 32-lane `__ballot_sync` event probing and `__shfl_down_sync` centroid reduction.
// Requires `blockDim.x` to be a multiple of 32.
extern "C" __global__ void staypoints_warp_csr_f64(
    int num_items,
    int mode,
    double dist_threshold_m,
    long long min_duration_ns,
    long long max_gap_ns,
    int include_last,
    const int* __restrict__ traj_indices,
    const long long* __restrict__ offsets,
    const double* __restrict__ x,
    const double* __restrict__ y,
    const long long* __restrict__ t_ns,
    const long long* __restrict__ traj_ids,
    const long long* __restrict__ sp_offsets,
    long long* __restrict__ out_traj_id,
    double* __restrict__ out_x,
    double* __restrict__ out_y,
    long long* __restrict__ out_started_ns,
    long long* __restrict__ out_finished_ns,
    long long* __restrict__ out_point_count,
    long long* __restrict__ out_start_offset,
    long long* __restrict__ out_end_offset
) {
    if (num_items <= 0) return;
    unsigned long long global_tid =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    unsigned long long warp_id = global_tid >> 5;
    if (warp_id >= (unsigned long long)num_items) return;

    int lane = (int)(threadIdx.x & 31u);
    int ti = (traj_indices != nullptr) ? traj_indices[warp_id] : (int)warp_id;
    long long write_pos = sp_offsets[ti];
    long long sp_end = sp_offsets[ti + 1];
    if (write_pos >= sp_end) return;

    long long base = offsets[ti];
    long long end = offsets[ti + 1];
    long long n = end - base;
    long long traj_id = (traj_ids != nullptr) ? traj_ids[ti] : (long long)ti;
    unsigned long long min_dur = (unsigned long long)min_duration_ns;

    long long start = 0;
    while (start + 1 < n && write_pos < sp_end) {
        double xs = x[base + start];
        double ys = y[base + start];
        bool is_gap = false;
        long long curr = sp_warp_find_event(
            lane,
            mode,
            dist_threshold_m,
            max_gap_ns,
            base,
            n,
            start,
            xs,
            ys,
            x,
            y,
            t_ns,
            &is_gap
        );
        if (curr < n) {
            if (!is_gap && sp_span_ns(t_ns[base + start], t_ns[base + curr]) >= min_dur) {
                sp_warp_emit_window(
                    lane,
                    write_pos,
                    traj_id,
                    base,
                    start,
                    curr,
                    t_ns[base + curr],
                    x,
                    y,
                    t_ns,
                    out_traj_id,
                    out_x,
                    out_y,
                    out_started_ns,
                    out_finished_ns,
                    out_point_count,
                    out_start_offset,
                    out_end_offset
                );
                ++write_pos;
            }
            start = curr;
        } else {
            break;
        }
    }
    if (include_last != 0 && start < n && write_pos < sp_end) {
        if (sp_span_ns(t_ns[base + start], t_ns[base + n - 1]) >= min_dur) {
            sp_warp_emit_window(
                lane,
                write_pos,
                traj_id,
                base,
                start,
                n,
                t_ns[base + n - 1],
                x,
                y,
                t_ns,
                out_traj_id,
                out_x,
                out_y,
                out_started_ns,
                out_finished_ns,
                out_point_count,
                out_start_offset,
                out_end_offset
            );
            ++write_pos;
        }
    }
}
