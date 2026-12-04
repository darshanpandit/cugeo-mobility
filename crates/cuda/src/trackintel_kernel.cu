// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Self-contained NVRTC binary64 kernels for deterministic DBSCAN stay-point location clustering.
//
// Contract:
// - Coordinate modes: `0` = PlanarMetres, `1` = Wgs84Sphere (R = 6371008.8 m), `2` = Wgs84Ellipsoid.
// - Units: planar metres or geographic degrees `(lon, lat)`, `epsilon_m` in metres (`> 0.0`).
// - `blockDim.x` must lie in `1..=DBSCAN_TILE_SIZE` (`256`); all threads in a block execute
//   `__syncthreads()` barriers in lockstep across shared-memory tiles.
// - Three-stage deterministic pipeline matching `crates/core/src/trackintel.rs`:
//   1. `dbscan_core_degree_f64`: counts inclusive-of-self neighbors within `<= epsilon_m`, writes
//      `out_is_core[i] = (deg >= min_samples)`, and initializes `out_comp_label[i] = is_core ? i : -1`.
//   2. `dbscan_propagate_core_labels_f64`: synchronous Jacobi min-label propagation across core-to-core
//      edges (`d <= epsilon_m`), setting `*changed = 1` whenever any `out_comp_label[i] < in_comp_label[i]`.
//   3. `dbscan_assign_border_f64`: assigns each non-core point `i` (`is_core[i] == 0`) to the minimum
//      `in_comp_label[j]` among core neighbors `j` within `<= epsilon_m`, or `-1` if none exists.

#ifndef CUGEO_MOBILITY_GEODESY_CUH
__device__ double cugeo_mob_dist_m(int mode, double x1, double y1, double x2, double y2);
#endif

#define DBSCAN_TILE_SIZE 256

extern "C" __global__ void dbscan_core_degree_f64(
    int num_points,
    int mode,
    double epsilon_m,
    int min_samples,
    const double* __restrict__ x,
    const double* __restrict__ y,
    int* __restrict__ out_degree,
    unsigned char* __restrict__ out_is_core,
    long long* __restrict__ out_comp_label
) {
    __shared__ double sh_x[DBSCAN_TILE_SIZE];
    __shared__ double sh_y[DBSCAN_TILE_SIZE];

    if (num_points <= 0 || blockDim.x == 0u || blockDim.x > (unsigned int)DBSCAN_TILE_SIZE) {
        return;
    }
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    long long gid = (long long)blockIdx.x * (long long)bdim + (long long)tid;
    bool active = (gid < (long long)num_points);
    int i = active ? (int)gid : 0;
    double xi = active ? x[i] : 0.0;
    double yi = active ? y[i] : 0.0;
    int deg = 0;

    for (int base = 0; base < num_points; base += bdim) {
        int load_idx = base + tid;
        if (load_idx < num_points) {
            sh_x[tid] = x[load_idx];
            sh_y[tid] = y[load_idx];
        } else {
            sh_x[tid] = 0.0;
            sh_y[tid] = 0.0;
        }
        __syncthreads();

        if (active) {
            int tile_len = num_points - base;
            if (tile_len > bdim) {
                tile_len = bdim;
            }
            for (int k = 0; k < tile_len; ++k) {
                int j = base + k;
                if (j == i || cugeo_mob_dist_m(mode, xi, yi, sh_x[k], sh_y[k]) <= epsilon_m) {
                    ++deg;
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        unsigned char core = (deg >= min_samples) ? 1u : 0u;
        if (out_degree != nullptr) {
            out_degree[i] = deg;
        }
        out_is_core[i] = core;
        out_comp_label[i] = (core != 0u) ? (long long)i : -1LL;
    }
}

extern "C" __global__ void dbscan_propagate_core_labels_f64(
    int num_points,
    int mode,
    double epsilon_m,
    const double* __restrict__ x,
    const double* __restrict__ y,
    const unsigned char* __restrict__ is_core,
    const long long* __restrict__ in_comp_label,
    long long* __restrict__ out_comp_label,
    int* __restrict__ changed
) {
    __shared__ double sh_x[DBSCAN_TILE_SIZE];
    __shared__ double sh_y[DBSCAN_TILE_SIZE];
    __shared__ long long sh_label[DBSCAN_TILE_SIZE];
    __shared__ unsigned char sh_core[DBSCAN_TILE_SIZE];

    if (num_points <= 0 || blockDim.x == 0u || blockDim.x > (unsigned int)DBSCAN_TILE_SIZE) {
        return;
    }
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    long long gid = (long long)blockIdx.x * (long long)bdim + (long long)tid;
    bool active = (gid < (long long)num_points);
    int i = active ? (int)gid : 0;
    bool i_core = active && (is_core[i] != 0u);
    double xi = i_core ? x[i] : 0.0;
    double yi = i_core ? y[i] : 0.0;
    long long cur = active ? in_comp_label[i] : -1LL;
    long long best = cur;

    for (int base = 0; base < num_points; base += bdim) {
        int load_idx = base + tid;
        if (load_idx < num_points) {
            unsigned char c = is_core[load_idx];
            sh_core[tid] = c;
            sh_x[tid] = (c != 0u) ? x[load_idx] : 0.0;
            sh_y[tid] = (c != 0u) ? y[load_idx] : 0.0;
            sh_label[tid] = in_comp_label[load_idx];
        } else {
            sh_core[tid] = 0u;
            sh_x[tid] = 0.0;
            sh_y[tid] = 0.0;
            sh_label[tid] = -1LL;
        }
        __syncthreads();

        if (i_core) {
            int tile_len = num_points - base;
            if (tile_len > bdim) {
                tile_len = bdim;
            }
            for (int k = 0; k < tile_len; ++k) {
                long long cand = sh_label[k];
                if (sh_core[k] != 0u && cand >= 0LL && cand < best) {
                    if (cugeo_mob_dist_m(mode, xi, yi, sh_x[k], sh_y[k]) <= epsilon_m) {
                        best = cand;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        out_comp_label[i] = best;
        if (i_core && best < cur) {
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
            atomicExch(changed, 1);
#else
            *changed = 1;
#endif
        }
    }
}

extern "C" __global__ void dbscan_assign_border_f64(
    int num_points,
    int mode,
    double epsilon_m,
    const double* __restrict__ x,
    const double* __restrict__ y,
    const unsigned char* __restrict__ is_core,
    const long long* __restrict__ in_comp_label,
    long long* __restrict__ out_comp_label
) {
    __shared__ double sh_x[DBSCAN_TILE_SIZE];
    __shared__ double sh_y[DBSCAN_TILE_SIZE];
    __shared__ long long sh_label[DBSCAN_TILE_SIZE];
    __shared__ unsigned char sh_core[DBSCAN_TILE_SIZE];

    if (num_points <= 0 || blockDim.x == 0u || blockDim.x > (unsigned int)DBSCAN_TILE_SIZE) {
        return;
    }
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    long long gid = (long long)blockIdx.x * (long long)bdim + (long long)tid;
    bool active = (gid < (long long)num_points);
    int i = active ? (int)gid : 0;
    bool i_border_cand = active && (is_core[i] == 0u);
    double xi = i_border_cand ? x[i] : 0.0;
    double yi = i_border_cand ? y[i] : 0.0;
    long long best = i_border_cand ? -1LL : (active ? in_comp_label[i] : -1LL);

    for (int base = 0; base < num_points; base += bdim) {
        int load_idx = base + tid;
        if (load_idx < num_points) {
            unsigned char c = is_core[load_idx];
            sh_core[tid] = c;
            sh_x[tid] = (c != 0u) ? x[load_idx] : 0.0;
            sh_y[tid] = (c != 0u) ? y[load_idx] : 0.0;
            sh_label[tid] = in_comp_label[load_idx];
        } else {
            sh_core[tid] = 0u;
            sh_x[tid] = 0.0;
            sh_y[tid] = 0.0;
            sh_label[tid] = -1LL;
        }
        __syncthreads();

        if (i_border_cand) {
            int tile_len = num_points - base;
            if (tile_len > bdim) {
                tile_len = bdim;
            }
            for (int k = 0; k < tile_len; ++k) {
                long long cand = sh_label[k];
                if (sh_core[k] != 0u && cand >= 0LL && (best < 0LL || cand < best)) {
                    if (cugeo_mob_dist_m(mode, xi, yi, sh_x[k], sh_y[k]) <= epsilon_m) {
                        best = cand;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        out_comp_label[i] = best;
    }
}
