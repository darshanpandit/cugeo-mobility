// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Self-contained NVRTC binary64 kernels for scikit-mobility k-radius of gyration,
// nighttime home location, maximum distance from home, and shared-memory tiled
// Sinkhorn-Knopp doubly-constrained Gravity balancing.
// Coordinate modes: 0 = PlanarMetres, 1 = Wgs84Sphere (R = 6371008.8 m), 2 = Wgs84Ellipsoid (WGS 84 Vincenty).

#ifndef CUGEO_MOBILITY_GEODESY_CUH
__device__ double cugeo_mob_pos_inf();
__device__ double cugeo_mob_neg_inf();
__device__ double cugeo_mob_quiet_nan();
__device__ bool cugeo_mob_isfinite(double v);
__device__ double cugeo_mob_dist_m(int mode, double x1, double y1, double x2, double y2);
#endif

#define SKMOB_EXT_MAX_TOP_K 32

__device__ __forceinline__ bool skmob_ext_rank_better(
    long long cnt_a,
    long long id_a,
    long long cnt_b,
    long long id_b
) {
    if (cnt_a != cnt_b) {
        return cnt_a > cnt_b;
    }
    return id_a < id_b;
}

__device__ __forceinline__ bool skmob_ext_is_night_utc(
    long long ts_ns,
    int start_night_hour,
    int end_night_hour
) {
    const long long ns_per_day = 86400000000000LL;
    const long long ns_per_hour = 3600000000000LL;
    long long rem = ts_ns % ns_per_day;
    if (rem < 0LL) {
        rem += ns_per_day;
    }
    int hour = (int)(rem / ns_per_hour);
    if (start_night_hour <= end_night_hour) {
        return (hour >= start_night_hour) && (hour < end_night_hour);
    }
    return (hour >= start_night_hour) || (hour < end_night_hour);
}

__device__ __forceinline__ double skmob_ext_gravity_deterrence(
    int mode,
    double x1,
    double y1,
    double x2,
    double y2,
    double deterrence_beta,
    int power_law
) {
    double d_km = fmax(cugeo_mob_dist_m(mode, x1, y1, x2, y2) * 1.0e-3, 1.0e-6);
    return (power_law != 0) ? pow(d_km, -deterrence_beta) : exp(-deterrence_beta * d_km);
}

// Per-trajectory k-radius of gyration (1 <= k_top <= SKMOB_EXT_MAX_TOP_K) in metres.
// Ranks distinct loc_ids by visit count descending (tie-broken by smaller loc_id), retains all pings
// belonging to the top-k_top locations, and computes RMS distance around their weighted center of mass.
extern "C" __global__ void k_gyration_csr_f64(
    int num_trajs,
    int mode,
    int k_top,
    const long long* __restrict__ offsets,
    const double* __restrict__ x,
    const double* __restrict__ y,
    const long long* __restrict__ loc_ids,
    double* __restrict__ out_krg_m
) {
    int ti = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ti >= num_trajs) {
        return;
    }
    if (k_top <= 0 || k_top > SKMOB_EXT_MAX_TOP_K) {
        out_krg_m[ti] = cugeo_mob_quiet_nan();
        return;
    }

    long long start = offsets[ti];
    long long end = offsets[ti + 1];
    long long n = end - start;
    if (n <= 1) {
        out_krg_m[ti] = 0.0;
        return;
    }

    long long top_id[SKMOB_EXT_MAX_TOP_K];
    long long top_cnt[SKMOB_EXT_MAX_TOP_K];
    int distinct = 0;
    bool overflow = false;

    for (long long p = start; p < end; ++p) {
        long long lid = loc_ids[p];
        int hit = -1;
        for (int c = 0; c < distinct; ++c) {
            if (top_id[c] == lid) {
                hit = c;
                break;
            }
        }
        if (hit >= 0) {
            top_cnt[hit] += 1LL;
        } else if (distinct < SKMOB_EXT_MAX_TOP_K) {
            top_id[distinct] = lid;
            top_cnt[distinct] = 1LL;
            distinct += 1;
        } else {
            overflow = true;
            break;
        }
    }

    int k_eff = 0;
    if (!overflow) {
        if (k_top >= distinct) {
            double sx = 0.0;
            double sy = 0.0;
            for (long long p = start; p < end; ++p) {
                sx += x[p];
                sy += y[p];
            }
            double cx = sx / (double)n;
            double cy = sy / (double)n;
            double sum_sq = 0.0;
            for (long long p = start; p < end; ++p) {
                double d = cugeo_mob_dist_m(mode, x[p], y[p], cx, cy);
                sum_sq += d * d;
            }
            out_krg_m[ti] = sqrt(sum_sq / (double)n);
            return;
        }

        for (int a = 1; a < distinct; ++a) {
            long long cid = top_id[a];
            long long ccnt = top_cnt[a];
            int b = a - 1;
            while (b >= 0 && skmob_ext_rank_better(ccnt, cid, top_cnt[b], top_id[b])) {
                top_id[b + 1] = top_id[b];
                top_cnt[b + 1] = top_cnt[b];
                b -= 1;
            }
            top_id[b + 1] = cid;
            top_cnt[b + 1] = ccnt;
        }
        k_eff = k_top;
    } else {
        // Exact top-k selection for arbitrary distinct location cardinality S > 32.
        int top_len = 0;
        for (long long p = start; p < end; ++p) {
            long long lid = loc_ids[p];
            bool already_top = false;
            for (int c = 0; c < top_len; ++c) {
                if (top_id[c] == lid) {
                    already_top = true;
                    break;
                }
            }
            if (already_top) {
                continue;
            }

            // If p is the first occurrence of lid, its count cannot exceed (end - p).
            long long rem_upper = end - p;
            if (top_len == k_top &&
                !skmob_ext_rank_better(rem_upper, lid, top_cnt[k_top - 1], top_id[k_top - 1])) {
                continue;
            }

            bool seen_before = false;
            for (long long q = start; q < p; ++q) {
                if (loc_ids[q] == lid) {
                    seen_before = true;
                    break;
                }
            }
            if (seen_before) {
                continue;
            }

            long long cnt = 1LL;
            for (long long q = p + 1; q < end; ++q) {
                if (loc_ids[q] == lid) {
                    cnt += 1LL;
                }
            }

            if (top_len < k_top) {
                int pos = top_len;
                while (pos > 0 && skmob_ext_rank_better(cnt, lid, top_cnt[pos - 1], top_id[pos - 1])) {
                    top_id[pos] = top_id[pos - 1];
                    top_cnt[pos] = top_cnt[pos - 1];
                    pos -= 1;
                }
                top_id[pos] = lid;
                top_cnt[pos] = cnt;
                top_len += 1;
            } else if (skmob_ext_rank_better(cnt, lid, top_cnt[k_top - 1], top_id[k_top - 1])) {
                int pos = k_top - 1;
                while (pos > 0 && skmob_ext_rank_better(cnt, lid, top_cnt[pos - 1], top_id[pos - 1])) {
                    top_id[pos] = top_id[pos - 1];
                    top_cnt[pos] = top_cnt[pos - 1];
                    pos -= 1;
                }
                top_id[pos] = lid;
                top_cnt[pos] = cnt;
            }
        }
        k_eff = top_len;
    }

    double sx = 0.0;
    double sy = 0.0;
    long long kept_n = 0LL;
    for (long long p = start; p < end; ++p) {
        long long lid = loc_ids[p];
        bool keep = false;
        for (int c = 0; c < k_eff; ++c) {
            if (top_id[c] == lid) {
                keep = true;
                break;
            }
        }
        if (keep) {
            sx += x[p];
            sy += y[p];
            kept_n += 1LL;
        }
    }

    if (kept_n <= 1LL) {
        out_krg_m[ti] = 0.0;
        return;
    }

    double cx = sx / (double)kept_n;
    double cy = sy / (double)kept_n;
    double sum_sq = 0.0;
    for (long long p = start; p < end; ++p) {
        long long lid = loc_ids[p];
        bool keep = false;
        for (int c = 0; c < k_eff; ++c) {
            if (top_id[c] == lid) {
                keep = true;
                break;
            }
        }
        if (keep) {
            double d = cugeo_mob_dist_m(mode, x[p], y[p], cx, cy);
            sum_sq += d * d;
        }
    }
    out_krg_m[ti] = sqrt(sum_sq / (double)kept_n);
}

// Per-trajectory nighttime home location (out_home_loc_id, out_home_x, out_home_y) and
// maximum distance from home in metres (out_max_dist_m).
// Empty trajectories emit (-1, NaN, NaN) and max_dist_m = 0.0.
extern "C" __global__ void home_and_max_dist_csr_f64(
    int num_trajs,
    int mode,
    int start_night_hour,
    int end_night_hour,
    const long long* __restrict__ offsets,
    const double* __restrict__ x,
    const double* __restrict__ y,
    const long long* __restrict__ t_ns,
    const long long* __restrict__ loc_ids,
    long long* __restrict__ out_home_loc_id,
    double* __restrict__ out_home_x,
    double* __restrict__ out_home_y,
    double* __restrict__ out_max_dist_m
) {
    int ti = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ti >= num_trajs) {
        return;
    }

    double qnan = cugeo_mob_quiet_nan();
    if (start_night_hour < 0 || start_night_hour >= 24 || end_night_hour < 0 || end_night_hour >= 24) {
        if (out_home_loc_id != 0) out_home_loc_id[ti] = -1LL;
        if (out_home_x != 0) out_home_x[ti] = qnan;
        if (out_home_y != 0) out_home_y[ti] = qnan;
        if (out_max_dist_m != 0) out_max_dist_m[ti] = qnan;
        return;
    }

    long long start = offsets[ti];
    long long end = offsets[ti + 1];
    long long n = end - start;
    if (n <= 0) {
        if (out_home_loc_id != 0) out_home_loc_id[ti] = -1LL;
        if (out_home_x != 0) out_home_x[ti] = qnan;
        if (out_home_y != 0) out_home_y[ti] = qnan;
        if (out_max_dist_m != 0) out_max_dist_m[ti] = 0.0;
        return;
    }

    long long cand_id[SKMOB_EXT_MAX_TOP_K];
    long long cand_cnt[SKMOB_EXT_MAX_TOP_K];
    double cand_sx[SKMOB_EXT_MAX_TOP_K];
    double cand_sy[SKMOB_EXT_MAX_TOP_K];

    long long night_total = 0LL;
    int distinct = 0;
    bool overflow = false;

    for (long long p = start; p < end; ++p) {
        if (!skmob_ext_is_night_utc(t_ns[p], start_night_hour, end_night_hour)) {
            continue;
        }
        night_total += 1LL;
        if (!overflow) {
            long long lid = loc_ids[p];
            int hit = -1;
            for (int c = 0; c < distinct; ++c) {
                if (cand_id[c] == lid) {
                    hit = c;
                    break;
                }
            }
            if (hit >= 0) {
                cand_cnt[hit] += 1LL;
                cand_sx[hit] += x[p];
                cand_sy[hit] += y[p];
            } else if (distinct < SKMOB_EXT_MAX_TOP_K) {
                cand_id[distinct] = lid;
                cand_cnt[distinct] = 1LL;
                cand_sx[distinct] = x[p];
                cand_sy[distinct] = y[p];
                distinct += 1;
            } else {
                overflow = true;
            }
        }
    }

    bool use_night = (night_total > 0LL);
    if (!use_night) {
        distinct = 0;
        overflow = false;
        for (long long p = start; p < end; ++p) {
            long long lid = loc_ids[p];
            int hit = -1;
            for (int c = 0; c < distinct; ++c) {
                if (cand_id[c] == lid) {
                    hit = c;
                    break;
                }
            }
            if (hit >= 0) {
                cand_cnt[hit] += 1LL;
                cand_sx[hit] += x[p];
                cand_sy[hit] += y[p];
            } else if (distinct < SKMOB_EXT_MAX_TOP_K) {
                cand_id[distinct] = lid;
                cand_cnt[distinct] = 1LL;
                cand_sx[distinct] = x[p];
                cand_sy[distinct] = y[p];
                distinct += 1;
            } else {
                overflow = true;
                break;
            }
        }
    }

    long long best_id = 0LL;
    long long best_cnt = 0LL;
    double best_sx = 0.0;
    double best_sy = 0.0;

    if (!overflow) {
        for (int c = 0; c < distinct; ++c) {
            if (c == 0 || skmob_ext_rank_better(cand_cnt[c], cand_id[c], best_cnt, best_id)) {
                best_id = cand_id[c];
                best_cnt = cand_cnt[c];
                best_sx = cand_sx[c];
                best_sy = cand_sy[c];
            }
        }
    } else {
        for (long long p = start; p < end; ++p) {
            if (use_night && !skmob_ext_is_night_utc(t_ns[p], start_night_hour, end_night_hour)) {
                continue;
            }
            long long lid = loc_ids[p];
            if (best_cnt > 0LL && lid == best_id) {
                continue;
            }
            long long rem_upper = end - p;
            if (best_cnt > 0LL && !skmob_ext_rank_better(rem_upper, lid, best_cnt, best_id)) {
                continue;
            }

            bool seen_before = false;
            for (long long q = start; q < p; ++q) {
                if (use_night && !skmob_ext_is_night_utc(t_ns[q], start_night_hour, end_night_hour)) {
                    continue;
                }
                if (loc_ids[q] == lid) {
                    seen_before = true;
                    break;
                }
            }
            if (seen_before) {
                continue;
            }

            long long cnt = 1LL;
            double sx = x[p];
            double sy = y[p];
            for (long long q = p + 1; q < end; ++q) {
                if (use_night && !skmob_ext_is_night_utc(t_ns[q], start_night_hour, end_night_hour)) {
                    continue;
                }
                if (loc_ids[q] == lid) {
                    cnt += 1LL;
                    sx += x[q];
                    sy += y[q];
                }
            }
            if (best_cnt == 0LL || skmob_ext_rank_better(cnt, lid, best_cnt, best_id)) {
                best_id = lid;
                best_cnt = cnt;
                best_sx = sx;
                best_sy = sy;
            }
        }
    }

    double inv_cnt = 1.0 / (double)best_cnt;
    double hx = best_sx * inv_cnt;
    double hy = best_sy * inv_cnt;

    if (out_home_loc_id != 0) out_home_loc_id[ti] = best_id;
    if (out_home_x != 0) out_home_x[ti] = hx;
    if (out_home_y != 0) out_home_y[ti] = hy;

    if (out_max_dist_m != 0) {
        if (n <= 1) {
            out_max_dist_m[ti] = 0.0;
        } else {
            double max_d = 0.0;
            for (long long p = start; p < end; ++p) {
                double d = cugeo_mob_dist_m(mode, hx, hy, x[p], y[p]);
                if (d > max_d) {
                    max_d = d;
                }
            }
            out_max_dist_m[ti] = max_d;
        }
    }
}

// Shared-memory tiled Sinkhorn-Knopp row scaling step in O(L) global memory:
// out_a_factor[i] = 1.0 / sum_{j != i} (b_factor[j] * inflows[j] * f(d_ij)) for outflows[i] > 0.
// Launch contract: tile_cap >= 1; dynamic shared memory size >= (24 * tile_cap) bytes.
extern "C" __global__ void sinkhorn_gravity_row_step_f64(
    int num_tiles,
    int mode,
    int tile_cap,
    int power_law,
    double deterrence_beta,
    const double* __restrict__ tile_x,
    const double* __restrict__ tile_y,
    const double* __restrict__ outflows,
    const double* __restrict__ inflows,
    const double* __restrict__ b_factor,
    double* __restrict__ out_a_factor
) {
    extern __shared__ double smem[];
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (num_tiles <= 1 || tile_cap <= 0) {
        if (i < num_tiles) {
            out_a_factor[i] = 0.0;
        }
        return;
    }

    double* sh_x = smem;
    double* sh_y = smem + tile_cap;
    double* sh_bd = smem + 2 * tile_cap;

    double oi = (i < num_tiles) ? outflows[i] : 0.0;
    bool active = (i < num_tiles) && cugeo_mob_isfinite(oi) && (oi > 0.0);
    double xi = active ? tile_x[i] : 0.0;
    double yi = active ? tile_y[i] : 0.0;

    double denom = 0.0;
    for (int base = 0; base < num_tiles; base += tile_cap) {
        int chunk = num_tiles - base;
        if (chunk > tile_cap) {
            chunk = tile_cap;
        }
        for (int u = (int)threadIdx.x; u < chunk; u += (int)blockDim.x) {
            int j = base + u;
            sh_x[u] = tile_x[j];
            sh_y[u] = tile_y[j];
            double dj = inflows[j];
            double bj = b_factor[j];
            sh_bd[u] = (cugeo_mob_isfinite(dj) && dj > 0.0 && cugeo_mob_isfinite(bj) && bj > 0.0)
                ? (bj * dj)
                : 0.0;
        }
        __syncthreads();

        if (active) {
            for (int u = 0; u < chunk; ++u) {
                int j = base + u;
                double bd = sh_bd[u];
                if (j != i && bd > 0.0) {
                    double det = skmob_ext_gravity_deterrence(
                        mode,
                        xi,
                        yi,
                        sh_x[u],
                        sh_y[u],
                        deterrence_beta,
                        power_law
                    );
                    double term = bd * det;
                    if (cugeo_mob_isfinite(term) && term > 0.0) {
                        denom += term;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (i < num_tiles) {
        out_a_factor[i] = (active && cugeo_mob_isfinite(denom) && denom > 0.0) ? (1.0 / denom) : 0.0;
    }
}

// Shared-memory tiled Sinkhorn-Knopp column scaling step in O(L) global memory:
// out_b_factor[j] = 1.0 / sum_{i != j} (a_factor[i] * outflows[i] * f(d_ij)) for inflows[j] > 0.
// Launch contract: tile_cap >= 1; dynamic shared memory size >= (24 * tile_cap) bytes.
extern "C" __global__ void sinkhorn_gravity_col_step_f64(
    int num_tiles,
    int mode,
    int tile_cap,
    int power_law,
    double deterrence_beta,
    const double* __restrict__ tile_x,
    const double* __restrict__ tile_y,
    const double* __restrict__ outflows,
    const double* __restrict__ inflows,
    const double* __restrict__ a_factor,
    double* __restrict__ out_b_factor
) {
    extern __shared__ double smem[];
    int j = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (num_tiles <= 1 || tile_cap <= 0) {
        if (j < num_tiles) {
            out_b_factor[j] = 0.0;
        }
        return;
    }

    double* sh_x = smem;
    double* sh_y = smem + tile_cap;
    double* sh_ao = smem + 2 * tile_cap;

    double dj = (j < num_tiles) ? inflows[j] : 0.0;
    bool active = (j < num_tiles) && cugeo_mob_isfinite(dj) && (dj > 0.0);
    double xj = active ? tile_x[j] : 0.0;
    double yj = active ? tile_y[j] : 0.0;

    double denom = 0.0;
    for (int base = 0; base < num_tiles; base += tile_cap) {
        int chunk = num_tiles - base;
        if (chunk > tile_cap) {
            chunk = tile_cap;
        }
        for (int u = (int)threadIdx.x; u < chunk; u += (int)blockDim.x) {
            int i = base + u;
            sh_x[u] = tile_x[i];
            sh_y[u] = tile_y[i];
            double oi = outflows[i];
            double ai = a_factor[i];
            sh_ao[u] = (cugeo_mob_isfinite(oi) && oi > 0.0 && cugeo_mob_isfinite(ai) && ai > 0.0)
                ? (ai * oi)
                : 0.0;
        }
        __syncthreads();

        if (active) {
            for (int u = 0; u < chunk; ++u) {
                int i = base + u;
                double ao = sh_ao[u];
                if (i != j && ao > 0.0) {
                    double det = skmob_ext_gravity_deterrence(
                        mode,
                        sh_x[u],
                        sh_y[u],
                        xj,
                        yj,
                        deterrence_beta,
                        power_law
                    );
                    double term = ao * det;
                    if (cugeo_mob_isfinite(term) && term > 0.0) {
                        denom += term;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (j < num_tiles) {
        out_b_factor[j] = (active && cugeo_mob_isfinite(denom) && denom > 0.0) ? (1.0 / denom) : 0.0;
    }
}

// Shared-memory tiled Sinkhorn-Knopp sparse flow emission kernel in O(L) global memory:
// emits (i, j, T_ij) where T_ij = (a_factor[i] * outflows[i]) * (b_factor[j] * inflows[j]) * f(d_ij) >= min_flow.
// Launch contract: tile_cap >= 1; dynamic shared memory size >= (24 * tile_cap) bytes.
extern "C" __global__ void sinkhorn_gravity_emit_f64(
    int num_tiles,
    int mode,
    int tile_cap,
    int power_law,
    double deterrence_beta,
    double min_flow,
    const double* __restrict__ tile_x,
    const double* __restrict__ tile_y,
    const double* __restrict__ outflows,
    const double* __restrict__ inflows,
    const double* __restrict__ a_factor,
    const double* __restrict__ b_factor,
    long long max_out_edges,
    int* __restrict__ out_src,
    int* __restrict__ out_dst,
    double* __restrict__ out_flow,
    unsigned long long* __restrict__ out_edge_count
) {
    extern __shared__ double smem[];
    if (num_tiles <= 1 || tile_cap <= 0) {
        return;
    }

    double* sh_x = smem;
    double* sh_y = smem + tile_cap;
    double* sh_bd = smem + 2 * tile_cap;

    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    double ao = 0.0;
    if (i < num_tiles) {
        double oi = outflows[i];
        double ai = a_factor[i];
        if (cugeo_mob_isfinite(oi) && oi > 0.0 && cugeo_mob_isfinite(ai) && ai > 0.0) {
            ao = ai * oi;
        }
    }
    bool active = (ao > 0.0);
    double xi = active ? tile_x[i] : 0.0;
    double yi = active ? tile_y[i] : 0.0;

    for (int base = 0; base < num_tiles; base += tile_cap) {
        int chunk = num_tiles - base;
        if (chunk > tile_cap) {
            chunk = tile_cap;
        }
        for (int u = (int)threadIdx.x; u < chunk; u += (int)blockDim.x) {
            int j = base + u;
            sh_x[u] = tile_x[j];
            sh_y[u] = tile_y[j];
            double dj = inflows[j];
            double bj = b_factor[j];
            sh_bd[u] = (cugeo_mob_isfinite(dj) && dj > 0.0 && cugeo_mob_isfinite(bj) && bj > 0.0)
                ? (bj * dj)
                : 0.0;
        }
        __syncthreads();

        if (active) {
            for (int u = 0; u < chunk; ++u) {
                int j = base + u;
                double bd = sh_bd[u];
                if (j != i && bd > 0.0) {
                    double det = skmob_ext_gravity_deterrence(
                        mode,
                        xi,
                        yi,
                        sh_x[u],
                        sh_y[u],
                        deterrence_beta,
                        power_law
                    );
                    if (cugeo_mob_isfinite(det) && det > 0.0) {
                        double flow = (ao * bd) * det;
                        if (cugeo_mob_isfinite(flow) && flow >= min_flow) {
                            unsigned long long idx = atomicAdd(out_edge_count, 1ULL);
                            if (idx < (unsigned long long)max_out_edges) {
                                out_src[idx] = i;
                                out_dst[idx] = j;
                                out_flow[idx] = flow;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}
