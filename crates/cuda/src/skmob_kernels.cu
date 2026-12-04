// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Self-contained NVRTC binary64 kernels for scikit-mobility individual entropy,
// shared-memory tiled collective Radiation/Gravity flows, and Philox-4x32-10 Density-EPR synthesis.
// Coordinate modes: 0 = PlanarMetres, 1 = Wgs84Sphere (R = 6371008.8 m), 2 = Wgs84Ellipsoid (WGS 84 Vincenty).

#ifndef CUGEO_MOBILITY_GEODESY_CUH
__device__ double cugeo_mob_pos_inf();
__device__ double cugeo_mob_quiet_nan();
__device__ bool cugeo_mob_isfinite(double v);
__device__ double cugeo_mob_dist_m(int mode, double x1, double y1, double x2, double y2);
#endif

__device__ __forceinline__ unsigned long long skmob_shfl_down_u64(
    unsigned int mask,
    unsigned long long v,
    int delta
) {
    unsigned int lo = (unsigned int)v;
    unsigned int hi = (unsigned int)(v >> 32);
    lo = __shfl_down_sync(mask, lo, (unsigned int)delta);
    hi = __shfl_down_sync(mask, hi, (unsigned int)delta);
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
}

__device__ __forceinline__ double skmob_shfl_down_f64(
    unsigned int mask,
    double v,
    int delta
) {
    unsigned long long bits = (unsigned long long)__double_as_longlong(v);
    bits = skmob_shfl_down_u64(mask, bits, delta);
    return __longlong_as_double((long long)bits);
}

__device__ __forceinline__ double skmob_block_sum_f64(double val, double* sh_red) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned int wid = threadIdx.x >> 5;
    unsigned int num_warps = blockDim.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += skmob_shfl_down_f64(0xffffffffu, val, offset);
    }
    if (lane == 0u) {
        sh_red[wid] = val;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        double total = 0.0;
        for (unsigned int w = 0u; w < num_warps; ++w) {
            total += sh_red[w];
        }
        sh_red[0] = total;
    }
    __syncthreads();
    return sh_red[0];
}

// 10-round Philox-4x32 counter bijection matching crates/core/src/epr.rs::philox4x32_10.
__device__ __forceinline__ void philox4x32_10(
    unsigned int c0,
    unsigned int c1,
    unsigned int c2,
    unsigned int c3,
    unsigned int k0,
    unsigned int k1,
    unsigned int* out0,
    unsigned int* out1,
    unsigned int* out2,
    unsigned int* out3
) {
    const unsigned int m0 = 0xD2511F53u;
    const unsigned int m1 = 0xCD9E8D57u;
    const unsigned int w0 = 0x9E3779B9u;
    const unsigned int w1 = 0xBB67AE85u;

    #ifdef __CUDACC__
    #pragma unroll
    #endif
    for (int r = 0; r < 10; ++r) {
        unsigned long long p0 = (unsigned long long)m0 * (unsigned long long)c0;
        unsigned long long p1 = (unsigned long long)m1 * (unsigned long long)c2;
        unsigned int hi0 = (unsigned int)(p0 >> 32);
        unsigned int lo0 = (unsigned int)p0;
        unsigned int hi1 = (unsigned int)(p1 >> 32);
        unsigned int lo1 = (unsigned int)p1;

        unsigned int n0 = hi1 ^ c1 ^ k0;
        unsigned int n1 = lo1;
        unsigned int n2 = hi0 ^ c3 ^ k1;
        unsigned int n3 = lo0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += w0;
        k1 += w1;
    }
    *out0 = c0;
    *out1 = c1;
    *out2 = c2;
    *out3 = c3;
}

__device__ __forceinline__ double skmob_u64_to_unit_f64(unsigned long long bits) {
    const double inv_two_pow_53 = 1.0 / 9007199254740992.0;
    return (double)((bits >> 11) | 1ULL) * inv_two_pow_53;
}

__device__ __forceinline__ void skmob_philox_pair_f64(
    unsigned long long seed,
    unsigned long long agent_id,
    unsigned long long step,
    unsigned int stream,
    double* u0,
    double* u1
) {
    unsigned int r0, r1, r2, r3;
    philox4x32_10(
        (unsigned int)step,
        (unsigned int)(step >> 32),
        (unsigned int)agent_id,
        stream + (unsigned int)(agent_id >> 32),
        (unsigned int)seed,
        (unsigned int)(seed >> 32),
        &r0,
        &r1,
        &r2,
        &r3
    );
    unsigned long long w0 = ((unsigned long long)r1 << 32) | (unsigned long long)r0;
    unsigned long long w1 = ((unsigned long long)r3 << 32) | (unsigned long long)r2;
    *u0 = skmob_u64_to_unit_f64(w0);
    *u1 = skmob_u64_to_unit_f64(w1);
}

// Compute random_entropy (log2 N_distinct), uncorrelated_entropy (-sum p_c log2 p_c),
// and Kontoyiannis Lempel-Ziv real_entropy ((n * log2(n)) / sum_lambda, in bits) per CSR sequence.
// Launch contract: blockDim.x is a positive multiple of 32; one 32-lane warp evaluates one sequence.
extern "C" __global__ void lempel_ziv_entropy_csr_f64(
    int num_seqs,
    const long long* __restrict__ seq_offsets,
    const long long* __restrict__ loc_ids,
    double* __restrict__ out_random_entropy,
    double* __restrict__ out_uncorrelated_entropy,
    double* __restrict__ out_real_entropy
) {
    unsigned int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    unsigned int lane = threadIdx.x & 31u;
    if ((long long)warp_id >= (long long)num_seqs) {
        return;
    }

    long long start = seq_offsets[warp_id];
    long long end = seq_offsets[warp_id + 1];
    long long n = end - start;
    if (n <= 1) {
        if (lane == 0u) {
            out_random_entropy[warp_id] = 0.0;
            out_uncorrelated_entropy[warp_id] = 0.0;
            out_real_entropy[warp_id] = 0.0;
        }
        return;
    }

    unsigned long long local_distinct = 0ULL;
    double local_unc = 0.0;
    double inv_n = 1.0 / (double)n;
    for (long long i = (long long)lane; i < n; i += 32) {
        long long val = loc_ids[start + i];
        bool seen = false;
        for (long long j = 0; j < i; ++j) {
            if (loc_ids[start + j] == val) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            long long count = 1;
            for (long long j = i + 1; j < n; ++j) {
                if (loc_ids[start + j] == val) {
                    count += 1;
                }
            }
            local_distinct += 1ULL;
            double p = (double)count * inv_n;
            local_unc -= p * log2(p);
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        local_distinct += skmob_shfl_down_u64(0xffffffffu, local_distinct, offset);
        local_unc += skmob_shfl_down_f64(0xffffffffu, local_unc, offset);
    }

    unsigned long long sum_lambda = 1ULL;
    for (long long i = 1; i < n; ++i) {
        long long max_k = n - i;
        unsigned long long local_best = 0ULL;
        long long target0 = loc_ids[start + i];

        for (long long j = (long long)lane; j < i; j += 32) {
            if ((unsigned long long)(i - j) <= local_best) {
                break;
            }
            if (loc_ids[start + j] == target0) {
                long long limit = max_k;
                if (i - j < limit) {
                    limit = i - j;
                }
                long long k = 1;
                while (k < limit && loc_ids[start + j + k] == loc_ids[start + i + k]) {
                    k += 1;
                }
                if ((unsigned long long)k > local_best) {
                    local_best = (unsigned long long)k;
                }
            }
        }

        for (int offset = 16; offset > 0; offset >>= 1) {
            unsigned long long other = skmob_shfl_down_u64(0xffffffffu, local_best, offset);
            if (other > local_best) {
                local_best = other;
            }
        }
        if (lane == 0u) {
            sum_lambda += local_best + 1ULL;
        }
    }

    if (lane == 0u) {
        out_random_entropy[warp_id] = log2((double)local_distinct);
        out_uncorrelated_entropy[warp_id] = local_unc;
        out_real_entropy[warp_id] = ((double)n * log2((double)n)) / (double)sum_lambda;
    }
}

__device__ __forceinline__ bool skmob_rad_less(double da, int ja, double db, int jb) {
    if (ja < 0) return false;
    if (jb < 0) return true;
    if (da != db) return da < db;
    return ja < jb;
}

// Shared-memory windowed Radiation collective flow kernel (Simini et al., 2012) in O(L) global memory.
// Launch contract: blockDim.x is a positive multiple of 32 (<= 1024); shmem_cap is a power of two >= 64;
// dynamic shared memory size >= (20 * shmem_cap + 288) bytes.
extern "C" __global__ void radiation_flows_tiled_f64(
    int num_tiles,
    int mode,
    int shmem_cap,
    double total_mass,
    double min_flow,
    const double* __restrict__ tile_x,
    const double* __restrict__ tile_y,
    const double* __restrict__ relevance,
    const double* __restrict__ outflows,
    long long max_out_edges,
    int* __restrict__ out_src,
    int* __restrict__ out_dst,
    double* __restrict__ out_flow,
    unsigned long long* __restrict__ out_edge_count
) {
    extern __shared__ double smem[];
    if (num_tiles <= 1 || total_mass <= 0.0 || shmem_cap < 64 || (shmem_cap & (shmem_cap - 1)) != 0) {
        return;
    }

    const int half_cap = shmem_cap >> 1;
    double* sh_d = smem;
    double* sh_m = smem + shmem_cap;
    double* sh_red = smem + 2 * shmem_cap;
    int* sh_j = (int*)(smem + 2 * shmem_cap + 36);
    const double pos_inf = cugeo_mob_pos_inf();

    for (int i = (int)blockIdx.x; i < num_tiles; i += (int)gridDim.x) {
        double mi = relevance[i];
        double oi = outflows[i];
        if (!cugeo_mob_isfinite(mi) || !cugeo_mob_isfinite(oi) || mi <= 0.0 || oi <= 0.0 || mi >= total_mass) {
            continue;
        }

        double norm = oi / (1.0 - mi / total_mass);
        double xi = tile_x[i];
        double yi = tile_y[i];
        double d_cursor = -1.0;
        double running_s = 0.0;

        for (int window_iter = 0; window_iter <= num_tiles; ++window_iter) {
            for (int u = (int)threadIdx.x; u < half_cap; u += (int)blockDim.x) {
                sh_d[u] = pos_inf;
                sh_m[u] = 0.0;
                sh_j[u] = -1;
            }
            __syncthreads();

            int my_above = 0;
            for (int k_base = 0; k_base < num_tiles; k_base += half_cap) {
                for (int u = (int)threadIdx.x; u < half_cap; u += (int)blockDim.x) {
                    int k = k_base + u;
                    double dv = pos_inf;
                    double mv = 0.0;
                    int jv = -1;
                    if (k < num_tiles && k != i) {
                        double mk = relevance[k];
                        if (mk > 0.0) {
                            double dk = cugeo_mob_dist_m(mode, xi, yi, tile_x[k], tile_y[k]);
                            if (cugeo_mob_isfinite(dk) && dk > d_cursor) {
                                dv = dk;
                                mv = mk;
                                jv = k;
                                my_above += 1;
                            }
                        }
                    }
                    sh_d[half_cap + u] = dv;
                    sh_m[half_cap + u] = mv;
                    sh_j[half_cap + u] = jv;
                }
                __syncthreads();

                for (int size = 2; size <= shmem_cap; size <<= 1) {
                    for (int stride = size >> 1; stride > 0; stride >>= 1) {
                        for (int idx = (int)threadIdx.x; idx < half_cap; idx += (int)blockDim.x) {
                            int pos = 2 * idx - (idx & (stride - 1));
                            int partner = pos ^ stride;
                            bool ascending = ((pos & size) == 0);
                            double dp = sh_d[pos];
                            int jp = sh_j[pos];
                            double dq = sh_d[partner];
                            int jq = sh_j[partner];
                            bool do_swap = ascending
                                ? skmob_rad_less(dq, jq, dp, jp)
                                : skmob_rad_less(dp, jp, dq, jq);
                            if (do_swap) {
                                double mp = sh_m[pos];
                                sh_d[pos] = dq;
                                sh_j[pos] = jq;
                                sh_m[pos] = sh_m[partner];
                                sh_d[partner] = dp;
                                sh_j[partner] = jp;
                                sh_m[partner] = mp;
                            }
                        }
                        __syncthreads();
                    }
                }
            }

            long long total_above = (long long)skmob_block_sum_f64((double)my_above, sh_red);
            if (total_above <= 0) {
                break;
            }

            double d_first = sh_d[0];
            double d_last = sh_d[half_cap - 1];
            bool all_fit = (total_above <= (long long)half_cap);

            if (all_fit || d_first < d_last) {
                if (threadIdx.x == 0u) {
                    int emit_n = all_fit ? (int)total_above : half_cap;
                    if (!all_fit) {
                        while (emit_n > 0 && sh_d[emit_n - 1] == d_last) {
                            emit_n -= 1;
                        }
                    }
                    double cur_s = running_s;
                    int k = 0;
                    while (k < emit_n) {
                        double d_cur = sh_d[k];
                        int tie_end = k + 1;
                        while (tie_end < emit_n && sh_d[tie_end] == d_cur) {
                            tie_end += 1;
                        }
                        double tie_mass = 0.0;
                        for (int t = k; t < tie_end; ++t) {
                            tie_mass += sh_m[t];
                        }
                        for (int t = k; t < tie_end; ++t) {
                            sh_d[half_cap + t] = cur_s;
                            sh_m[half_cap + t] = tie_mass;
                        }
                        cur_s += tie_mass;
                        k = tie_end;
                    }
                    sh_red[32] = cur_s;
                    sh_red[33] = (emit_n > 0) ? sh_d[emit_n - 1] : d_last;
                    sh_red[34] = (double)emit_n;
                }
                __syncthreads();

                int emit_n = (int)sh_red[34];
                running_s = sh_red[32];
                d_cursor = sh_red[33];

                for (int u = (int)threadIdx.x; u < emit_n; u += (int)blockDim.x) {
                    double mj = sh_m[u];
                    double s_ij = sh_d[half_cap + u];
                    double tie_mass = sh_m[half_cap + u];
                    double denom = (mi + s_ij) * (mi + tie_mass + s_ij);
                    if (denom > 0.0) {
                        double flow = norm * (mi * mj) / denom;
                        if (flow >= min_flow) {
                            unsigned long long idx = atomicAdd(out_edge_count, 1ULL);
                            if (idx < (unsigned long long)max_out_edges) {
                                out_src[idx] = i;
                                out_dst[idx] = sh_j[u];
                                out_flow[idx] = flow;
                            }
                        }
                    }
                }
                __syncthreads();

                if (all_fit) {
                    break;
                }
            } else {
                // More than half_cap destinations sit at exact distance d_first; sum tie_mass first, then emit.
                double d_tie = d_first;
                __syncthreads();

                double my_tie_mass = 0.0;
                for (int k = (int)threadIdx.x; k < num_tiles; k += (int)blockDim.x) {
                    if (k != i) {
                        double mj = relevance[k];
                        if (mj > 0.0 && cugeo_mob_dist_m(mode, xi, yi, tile_x[k], tile_y[k]) == d_tie) {
                            my_tie_mass += mj;
                        }
                    }
                }
                double tie_mass = skmob_block_sum_f64(my_tie_mass, sh_red);
                double denom = (mi + running_s) * (mi + tie_mass + running_s);
                if (denom > 0.0) {
                    for (int k = (int)threadIdx.x; k < num_tiles; k += (int)blockDim.x) {
                        if (k != i) {
                            double mj = relevance[k];
                            if (mj > 0.0 && cugeo_mob_dist_m(mode, xi, yi, tile_x[k], tile_y[k]) == d_tie) {
                                double flow = norm * (mi * mj) / denom;
                                if (flow >= min_flow) {
                                    unsigned long long idx = atomicAdd(out_edge_count, 1ULL);
                                    if (idx < (unsigned long long)max_out_edges) {
                                        out_src[idx] = i;
                                        out_dst[idx] = k;
                                        out_flow[idx] = flow;
                                    }
                                }
                            }
                        }
                    }
                }
                __syncthreads();
                running_s += tie_mass;
                d_cursor = d_tie;
            }
        }
    }
}

// Shared-memory tiled singly-constrained Gravity flow kernel in O(L) global memory.
// Launch contract: tile_cap >= 1; dynamic shared memory size >= (24 * tile_cap) bytes.
extern "C" __global__ void gravity_flows_tiled_f64(
    int num_tiles,
    int mode,
    int tile_cap,
    int power_law,
    double dest_exp,
    double deterrence_beta,
    double min_flow,
    const double* __restrict__ tile_x,
    const double* __restrict__ tile_y,
    const double* __restrict__ relevance,
    const double* __restrict__ outflows,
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
    double* sh_mpow = smem + 2 * tile_cap;

    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    double oi = (i < num_tiles) ? outflows[i] : 0.0;
    bool active = (i < num_tiles) && cugeo_mob_isfinite(oi) && (oi > 0.0);
    double xi = active ? tile_x[i] : 0.0;
    double yi = active ? tile_y[i] : 0.0;

    double sum_w = 0.0;
    for (int base = 0; base < num_tiles; base += tile_cap) {
        int chunk = num_tiles - base;
        if (chunk > tile_cap) {
            chunk = tile_cap;
        }
        for (int u = (int)threadIdx.x; u < chunk; u += (int)blockDim.x) {
            int j = base + u;
            sh_x[u] = tile_x[j];
            sh_y[u] = tile_y[j];
            double mj = relevance[j];
            sh_mpow[u] = (cugeo_mob_isfinite(mj) && mj > 0.0) ? pow(mj, dest_exp) : 0.0;
        }
        __syncthreads();

        if (active) {
            for (int u = 0; u < chunk; ++u) {
                int j = base + u;
                double mp = sh_mpow[u];
                if (j != i && mp > 0.0) {
                    double d_km = fmax(cugeo_mob_dist_m(mode, xi, yi, sh_x[u], sh_y[u]) * 1.0e-3, 1.0e-6);
                    double det = (power_law != 0)
                        ? pow(d_km, -deterrence_beta)
                        : exp(-deterrence_beta * d_km);
                    double w = mp * det;
                    if (cugeo_mob_isfinite(w) && w > 0.0) {
                        sum_w += w;
                    }
                }
            }
        }
        __syncthreads();
    }

    bool emit_active = active && cugeo_mob_isfinite(sum_w) && (sum_w > 0.0);
    for (int base = 0; base < num_tiles; base += tile_cap) {
        int chunk = num_tiles - base;
        if (chunk > tile_cap) {
            chunk = tile_cap;
        }
        for (int u = (int)threadIdx.x; u < chunk; u += (int)blockDim.x) {
            int j = base + u;
            sh_x[u] = tile_x[j];
            sh_y[u] = tile_y[j];
            double mj = relevance[j];
            sh_mpow[u] = (cugeo_mob_isfinite(mj) && mj > 0.0) ? pow(mj, dest_exp) : 0.0;
        }
        __syncthreads();

        if (emit_active) {
            for (int u = 0; u < chunk; ++u) {
                int j = base + u;
                double mp = sh_mpow[u];
                if (j != i && mp > 0.0) {
                    double d_km = fmax(cugeo_mob_dist_m(mode, xi, yi, sh_x[u], sh_y[u]) * 1.0e-3, 1.0e-6);
                    double det = (power_law != 0)
                        ? pow(d_km, -deterrence_beta)
                        : exp(-deterrence_beta * d_km);
                    double w = mp * det;
                    if (cugeo_mob_isfinite(w) && w > 0.0) {
                        double flow = oi * (w / sum_w);
                        if (flow >= min_flow) {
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

__device__ __forceinline__ double skmob_sample_truncated_pareto_s(
    double u,
    double beta,
    double tau_min_s,
    double max_wait_s
) {
    if (max_wait_s <= tau_min_s) {
        return tau_min_s;
    }
    double ratio_pow = pow(max_wait_s / tau_min_s, -beta);
    double base = 1.0 - u * (1.0 - ratio_pow);
    double val = tau_min_s * pow(base, -1.0 / beta);
    if (val < tau_min_s) val = tau_min_s;
    if (val > max_wait_s) val = max_wait_s;
    return val;
}

__device__ __forceinline__ bool skmob_epr_is_visited(
    int candidate,
    int s_distinct,
    const int* vis_cache,
    long long written,
    const int* hist_ptr
) {
    int cache_len = (s_distinct < 64) ? s_distinct : 64;
    for (int k = 0; k < cache_len; ++k) {
        if (vis_cache[k] == candidate) {
            return true;
        }
    }
    if (s_distinct > 64 && hist_ptr != 0) {
        for (long long p = 0; p < written; ++p) {
            if (hist_ptr[p] == candidate) {
                return true;
            }
        }
    }
    return false;
}

// Parallel per-agent Density-EPR simulator driven by stateless Philox-4x32-10 streams matching crates/core/src/epr.rs.
// - write_points == 0: counts exact pings per agent in [t_start_ns, t_end_ns] (capped at max_steps_per_agent if > 0) into out_counts[agent].
// - write_points != 0: writes CSR slices [traj_offsets[agent], traj_offsets[agent + 1]) into (out_x, out_y, out_t_ns, out_tile_idx).
//   Requires non-null out_tile_idx workspace whenever num_tiles > 64; missing workspace marks NaN coordinates and -1 count.
// When shmem_tiles == num_tiles, dynamic shared memory (>= 24 * num_tiles bytes) caches (tile_x, tile_y, relevance).
extern "C" __global__ void epr_philox_simulate_f64(
    int num_agents,
    int num_tiles,
    int mode,
    int shmem_tiles,
    int write_points,
    int max_steps_per_agent,
    unsigned long long seed,
    long long t_start_ns,
    long long t_end_ns,
    double rho,
    double gamma,
    double beta,
    double tau_min_s,
    double max_wait_s,
    double spatial_exp,
    const double* __restrict__ tile_x,
    const double* __restrict__ tile_y,
    const double* __restrict__ relevance,
    const long long* __restrict__ traj_offsets,
    long long* __restrict__ out_counts,
    double* __restrict__ out_x,
    double* __restrict__ out_y,
    long long* __restrict__ out_t_ns,
    int* __restrict__ out_tile_idx
) {
    extern __shared__ double smem[];
    bool use_smem = (write_points != 0) && (shmem_tiles == num_tiles) && (num_tiles > 0);
    double* sh_x = smem;
    double* sh_y = smem + (use_smem ? num_tiles : 0);
    double* sh_m = smem + (use_smem ? (2 * num_tiles) : 0);

    if (use_smem) {
        for (int j = (int)threadIdx.x; j < num_tiles; j += (int)blockDim.x) {
            sh_x[j] = tile_x[j];
            sh_y[j] = tile_y[j];
            sh_m[j] = relevance[j];
        }
        __syncthreads();
    }

    int agent_idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (agent_idx >= num_agents || num_tiles <= 0 || t_end_ns < t_start_ns) {
        return;
    }

    const double two_pow_64 = 18446744073709551616.0;
    unsigned long long agent_id = (unsigned long long)agent_idx;

    if (write_points == 0) {
        long long t_cur = t_start_ns;
        long long count = 1;
        unsigned long long step = 1ULL;
        while (max_steps_per_agent <= 0 || count < (long long)max_steps_per_agent) {
            double u_wait, u_unused;
            skmob_philox_pair_f64(seed, agent_id, step, 0u, &u_wait, &u_unused);
            double dt_s = skmob_sample_truncated_pareto_s(u_wait, beta, tau_min_s, max_wait_s);
            unsigned long long rem_ns = (unsigned long long)t_end_ns - (unsigned long long)t_cur;
            double dt_ns_f = dt_s * 1.0e9 + 0.5;
            if (!(dt_ns_f < two_pow_64)) {
                break;
            }
            unsigned long long dt_ns = (unsigned long long)dt_ns_f;
            if (dt_ns < 1ULL) {
                dt_ns = 1ULL;
            }
            if (dt_ns > rem_ns) {
                break;
            }
            t_cur = (long long)((unsigned long long)t_cur + dt_ns);
            count += 1;
            step += 1ULL;
        }
        if (out_counts != 0) {
            out_counts[agent_idx] = count;
        }
        return;
    }

    long long start = traj_offsets[agent_idx];
    long long end = traj_offsets[agent_idx + 1];
    long long cap = end - start;
    if (cap <= 0) {
        return;
    }

    // Fail closed if >64 tiles are simulated without per-step history workspace.
    if (num_tiles > 64 && out_tile_idx == 0) {
        if (out_counts != 0) {
            out_counts[agent_idx] = -1LL;
        }
        double qnan = cugeo_mob_quiet_nan();
        for (long long p = start; p < end; ++p) {
            out_x[p] = qnan;
            out_y[p] = qnan;
            out_t_ns[p] = t_start_ns;
        }
        return;
    }

    const double* tx = use_smem ? sh_x : tile_x;
    const double* ty = use_smem ? sh_y : tile_y;
    const double* tm = use_smem ? sh_m : relevance;

    double total_mass = 0.0;
    int num_valid_tiles = 0;
    int last_valid_tile = 0;
    for (int j = 0; j < num_tiles; ++j) {
        double mj = tm[j];
        if (mj > 0.0) {
            num_valid_tiles += 1;
            last_valid_tile = j;
        }
        total_mass += mj;
    }
    if (total_mass <= 0.0 || num_valid_tiles == 0) {
        return;
    }

    double u_init, u_unused0;
    skmob_philox_pair_f64(seed, agent_id, 0ULL, 0u, &u_init, &u_unused0);
    double init_thresh = u_init * total_mass;
    int cur = last_valid_tile;
    double cum_init = 0.0;
    for (int j = 0; j < num_tiles; ++j) {
        double mj = tm[j];
        cum_init += mj;
        if (mj > 0.0 && cum_init > init_thresh) {
            cur = j;
            break;
        }
    }

    int vis_cache[64];
    int vis_cnt_fallback[64];
    vis_cache[0] = cur;
    vis_cnt_fallback[0] = 1;
    int s_distinct = 1;

    long long t_cur = t_start_ns;
    out_x[start] = tx[cur];
    out_y[start] = ty[cur];
    out_t_ns[start] = t_cur;
    int* hist_ptr = (out_tile_idx != 0) ? (out_tile_idx + start) : 0;
    if (hist_ptr != 0) {
        hist_ptr[0] = cur;
    }
    long long written = 1;

    unsigned long long step = 1ULL;
    while (written < cap) {
        double u_wait, u_mode;
        skmob_philox_pair_f64(seed, agent_id, step, 0u, &u_wait, &u_mode);
        double dt_s = skmob_sample_truncated_pareto_s(u_wait, beta, tau_min_s, max_wait_s);
        unsigned long long rem_ns = (unsigned long long)t_end_ns - (unsigned long long)t_cur;
        double dt_ns_f = dt_s * 1.0e9 + 0.5;
        if (!(dt_ns_f < two_pow_64)) {
            break;
        }
        unsigned long long dt_ns = (unsigned long long)dt_ns_f;
        if (dt_ns < 1ULL) {
            dt_ns = 1ULL;
        }
        if (dt_ns > rem_ns) {
            break;
        }
        t_cur = (long long)((unsigned long long)t_cur + dt_ns);

        double u_dest, u_unused1;
        skmob_philox_pair_f64(seed, agent_id, step, 1u, &u_dest, &u_unused1);
        double p_new = fmin(1.0, rho * pow((double)s_distinct, -gamma));
        bool explore = (s_distinct < num_valid_tiles) && (u_mode < p_new);

        int next_tile = cur;
        if (explore) {
            double sum_w = 0.0;
            int fallback_j = cur;
            double cx = tx[cur];
            double cy = ty[cur];
            for (int j = 0; j < num_tiles; ++j) {
                double mj = tm[j];
                if (mj <= 0.0 || skmob_epr_is_visited(j, s_distinct, vis_cache, written, hist_ptr)) {
                    continue;
                }
                double w = mj;
                if (spatial_exp > 0.0) {
                    double d_m = fmax(cugeo_mob_dist_m(mode, cx, cy, tx[j], ty[j]), 1.0e-3);
                    w *= pow(d_m, -spatial_exp);
                }
                if (cugeo_mob_isfinite(w) && w > 0.0) {
                    sum_w += w;
                    fallback_j = j;
                }
            }

            if (sum_w > 0.0) {
                double thresh = u_dest * sum_w;
                double cum = 0.0;
                int chosen = fallback_j;
                for (int j = 0; j < num_tiles; ++j) {
                    double mj = tm[j];
                    if (mj <= 0.0 || skmob_epr_is_visited(j, s_distinct, vis_cache, written, hist_ptr)) {
                        continue;
                    }
                    double w = mj;
                    if (spatial_exp > 0.0) {
                        double d_m = fmax(cugeo_mob_dist_m(mode, cx, cy, tx[j], ty[j]), 1.0e-3);
                        w *= pow(d_m, -spatial_exp);
                    }
                    if (cugeo_mob_isfinite(w) && w > 0.0) {
                        cum += w;
                        if (cum > thresh) {
                            chosen = j;
                            break;
                        }
                    }
                }
                if (s_distinct < 64) {
                    vis_cache[s_distinct] = chosen;
                    vis_cnt_fallback[s_distinct] = 1;
                }
                s_distinct += 1;
                next_tile = chosen;
            }
        } else if (s_distinct > 1) {
            if (hist_ptr != 0) {
                long long non_cur = 0;
                for (long long p = 0; p < written; ++p) {
                    if (hist_ptr[p] != cur) {
                        non_cur += 1;
                    }
                }
                if (non_cur > 0) {
                    long long target = (long long)(u_dest * (double)non_cur);
                    if (target >= non_cur) {
                        target = non_cur - 1;
                    }
                    long long seen_nc = 0;
                    for (long long p = 0; p < written; ++p) {
                        int tid = hist_ptr[p];
                        if (tid != cur) {
                            if (seen_nc == target) {
                                next_tile = tid;
                                break;
                            }
                            seen_nc += 1;
                        }
                    }
                }
            } else {
                int cache_len = (s_distinct < 64) ? s_distinct : 64;
                long long non_cur = 0;
                for (int k = 0; k < cache_len; ++k) {
                    if (vis_cache[k] != cur) {
                        non_cur += (long long)vis_cnt_fallback[k];
                    }
                }
                if (non_cur > 0) {
                    long long target = (long long)(u_dest * (double)non_cur);
                    if (target >= non_cur) {
                        target = non_cur - 1;
                    }
                    long long acc = 0;
                    for (int k = 0; k < cache_len; ++k) {
                        if (vis_cache[k] != cur) {
                            acc += (long long)vis_cnt_fallback[k];
                            if (acc > target) {
                                next_tile = vis_cache[k];
                                break;
                            }
                        }
                    }
                }
            }
        }
        if (!explore && hist_ptr == 0) {
            int cache_len = (s_distinct < 64) ? s_distinct : 64;
            for (int k = 0; k < cache_len; ++k) {
                if (vis_cache[k] == next_tile) {
                    vis_cnt_fallback[k] += 1;
                    break;
                }
            }
        }

        cur = next_tile;
        out_x[start + written] = tx[cur];
        out_y[start + written] = ty[cur];
        out_t_ns[start + written] = t_cur;
        if (hist_ptr != 0) {
            hist_ptr[written] = cur;
        }
        written += 1;
        step += 1ULL;
    }
}
