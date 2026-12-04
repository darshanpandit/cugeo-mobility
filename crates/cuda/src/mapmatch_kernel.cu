// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Self-contained NVRTC binary64 kernels for HMM road-network candidate emission and batched Viterbi decoding.
// Coordinate modes: 0 = PlanarMetres, 1 = Wgs84Sphere (R = 6371008.8 m), 2 = Wgs84Ellipsoid (WGS 84 Vincenty).

#ifndef CUGEO_MOBILITY_GEODESY_CUH
#define WGS84_MEAN_RADIUS_M 6371008.8
#define DEG_TO_RAD 0.01745329251994329576923690768489
#define RAD_TO_DEG 57.295779513082320876798154814105
__device__ double cugeo_mob_pos_inf();
__device__ double cugeo_mob_neg_inf();
__device__ double cugeo_mob_quiet_nan();
__device__ bool cugeo_mob_isfinite(double v);
__device__ double cugeo_mob_dist_m(int mode, double x1, double y1, double x2, double y2);
#endif

#define MM_MAX_CANDIDATES 32
#define MM_MAX_DIJKSTRA_STATES 128

__device__ __forceinline__ bool mm_bbox_may_intersect(
    int mode,
    double px,
    double py,
    double x1,
    double y1,
    double x2,
    double y2,
    double radius_m
) {
    double min_x = (x1 < x2) ? x1 : x2;
    double max_x = (x1 > x2) ? x1 : x2;
    double min_y = (y1 < y2) ? y1 : y2;
    double max_y = (y1 > y2) ? y1 : y2;

    if (mode == 0) {
        return (px >= min_x - radius_m) && (px <= max_x + radius_m) &&
               (py >= min_y - radius_m) && (py <= max_y + radius_m);
    }
    double dlat_deg = (radius_m / WGS84_MEAN_RADIUS_M) * RAD_TO_DEG * 1.02;
    if (py < min_y - dlat_deg || py > max_y + dlat_deg) {
        return false;
    }
    if (fabs(py) < 85.0) {
        double cos_lat = cos(py * DEG_TO_RAD);
        if (cos_lat < 0.05) cos_lat = 0.05;
        double dlon_deg = dlat_deg / cos_lat;
        if (px < min_x - dlon_deg || px > max_x + dlon_deg) {
            return false;
        }
    }
    return true;
}

/// Evaluate up to `k = min(max_candidates, 32)` nearest road segments within `search_radius_m` per ping.
///
/// Grid sizing: 1 thread per GPS ping `p` in `0..num_points`.
/// Output layout: `[num_points * k_stride]` row-major where `k_stride = max_candidates` (`<= 32`), sorted by
/// `(dist_perp_m, edge_id)` ascending; unused slots (`j >= out_cand_count[p]`) carry `edge = -1`, `NaN` coordinates,
/// and `-INFINITY` emission log-probability.
extern "C" __global__ void hmm_candidates_emission_f64(
    int num_points,
    int num_edges,
    int mode,
    int max_candidates,
    double search_radius_m,
    double sigma_z_m,
    const double* __restrict__ ping_x,
    const double* __restrict__ ping_y,
    const double* __restrict__ edge_x1,
    const double* __restrict__ edge_y1,
    const double* __restrict__ edge_x2,
    const double* __restrict__ edge_y2,
    const double* __restrict__ edge_len_m,
    int* __restrict__ out_cand_count,
    int* __restrict__ out_cand_edge,
    double* __restrict__ out_cand_offset_m,
    double* __restrict__ out_cand_snap_x,
    double* __restrict__ out_cand_snap_y,
    double* __restrict__ out_cand_log_emission
) {
    int p = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (p >= num_points) return;

    int k = max_candidates;
    if (k > MM_MAX_CANDIDATES) k = MM_MAX_CANDIDATES;
    if (k <= 0) {
        out_cand_count[p] = 0;
        return;
    }

    double px = ping_x[p];
    double py = ping_y[p];

    int best_edge[MM_MAX_CANDIDATES];
    double best_dist[MM_MAX_CANDIDATES];
    double best_offset[MM_MAX_CANDIDATES];
    double best_sx[MM_MAX_CANDIDATES];
    double best_sy[MM_MAX_CANDIDATES];

    int count = 0;
    double radius_bound = search_radius_m;

    for (int e = 0; e < num_edges; ++e) {
        double ax_raw = edge_x1[e];
        double ay_raw = edge_y1[e];
        double bx_raw = edge_x2[e];
        double by_raw = edge_y2[e];

        if (!mm_bbox_may_intersect(mode, px, py, ax_raw, ay_raw, bx_raw, by_raw, radius_bound)) {
            continue;
        }

        double lpx = px, lpy = py, lax = ax_raw, lay = ay_raw, lbx = bx_raw, lby = by_raw;
        if (mode != 0) {
            double cos_lat = cos(ay_raw * DEG_TO_RAD);
            lax = 0.0;
            lay = 0.0;
            lpx = WGS84_MEAN_RADIUS_M * ((px - ax_raw) * DEG_TO_RAD) * cos_lat;
            lpy = WGS84_MEAN_RADIUS_M * ((py - ay_raw) * DEG_TO_RAD);
            lbx = WGS84_MEAN_RADIUS_M * ((bx_raw - ax_raw) * DEG_TO_RAD) * cos_lat;
            lby = WGS84_MEAN_RADIUS_M * ((by_raw - ay_raw) * DEG_TO_RAD);
        }

        double dx = lbx - lax;
        double dy = lby - lay;
        double norm_sq = dx * dx + dy * dy;
        double u = 0.0;
        double dist_perp = 0.0;
        if (norm_sq <= 1.0e-24) {
            dist_perp = hypot(lpx - lax, lpy - lay);
        } else {
            u = ((lpx - lax) * dx + (lpy - lay) * dy) / norm_sq;
            if (u < 0.0) u = 0.0;
            if (u > 1.0) u = 1.0;
            dist_perp = hypot(lpx - (lax + u * dx), lpy - (lay + u * dy));
        }

        if (dist_perp > radius_bound) {
            continue;
        }

        int pos = count;
        while (pos > 0) {
            bool strictly_before = (dist_perp < best_dist[pos - 1]) ||
                                   (dist_perp == best_dist[pos - 1] && e < best_edge[pos - 1]);
            if (!strictly_before) break;
            pos--;
        }

        if (pos < k) {
            int limit = (count < k) ? count : (k - 1);
            for (int m = limit; m > pos; --m) {
                best_edge[m] = best_edge[m - 1];
                best_dist[m] = best_dist[m - 1];
                best_offset[m] = best_offset[m - 1];
                best_sx[m] = best_sx[m - 1];
                best_sy[m] = best_sy[m - 1];
            }
            best_edge[pos] = e;
            best_dist[pos] = dist_perp;
            best_offset[pos] = u * edge_len_m[e];
            best_sx[pos] = ax_raw + u * (bx_raw - ax_raw);
            best_sy[pos] = ay_raw + u * (by_raw - ay_raw);
            if (count < k) count++;
            if (count == k) {
                radius_bound = best_dist[k - 1];
            }
        }
    }

    out_cand_count[p] = count;
    long long base = (long long)p * (long long)max_candidates;
    double inv_sigma = 1.0 / sigma_z_m;
    for (int j = 0; j < count; ++j) {
        double z = best_dist[j] * inv_sigma;
        out_cand_edge[base + j] = best_edge[j];
        out_cand_offset_m[base + j] = best_offset[j];
        out_cand_snap_x[base + j] = best_sx[j];
        out_cand_snap_y[base + j] = best_sy[j];
        out_cand_log_emission[base + j] = -0.5 * z * z;
    }
    double qnan = cugeo_mob_quiet_nan();
    double ninf = cugeo_mob_neg_inf();
    for (int j = count; j < max_candidates; ++j) {
        out_cand_edge[base + j] = -1;
        out_cand_offset_m[base + j] = 0.0;
        out_cand_snap_x[base + j] = qnan;
        out_cand_snap_y[base + j] = qnan;
        out_cand_log_emission[base + j] = ninf;
    }
}

/// Bounded-hop, bounded-distance single-source multi-target Dijkstra in thread-local storage.
__device__ void mm_dijkstra_multi_target(
    unsigned int src,
    int num_targets,
    const unsigned int* targets,
    double max_dist_m,
    int max_settled_nodes,
    const long long* __restrict__ node_offsets,
    const unsigned int* __restrict__ csr_targets,
    const double* __restrict__ csr_weights_m,
    double* out_target_dists
) {
    double pinf = cugeo_mob_pos_inf();
    for (int t = 0; t < num_targets; ++t) {
        out_target_dists[t] = pinf;
    }
    if (num_targets <= 0 || max_dist_m < 0.0 || max_settled_nodes <= 0) {
        return;
    }

    unsigned int state_node[MM_MAX_DIJKSTRA_STATES];
    double state_dist[MM_MAX_DIJKSTRA_STATES];
    unsigned char state_closed[MM_MAX_DIJKSTRA_STATES];

    state_node[0] = src;
    state_dist[0] = 0.0;
    state_closed[0] = 0;
    int num_states = 1;

    int settle_cap = max_settled_nodes;
    if (settle_cap > MM_MAX_DIJKSTRA_STATES) {
        settle_cap = MM_MAX_DIJKSTRA_STATES;
    }

    unsigned int settled_target_mask = 0u;
    int remaining_targets = num_targets;

    for (int step = 0; step < settle_cap; ++step) {
        int best_idx = -1;
        double best_d = pinf;
        unsigned int best_node = 0xffffffffu;

        for (int i = 0; i < num_states; ++i) {
            if (!state_closed[i]) {
                double d = state_dist[i];
                unsigned int nd_id = state_node[i];
                if (d < best_d || (d == best_d && nd_id < best_node)) {
                    best_d = d;
                    best_node = nd_id;
                    best_idx = i;
                }
            }
        }

        if (best_idx < 0 || best_d > max_dist_m) {
            break;
        }
        state_closed[best_idx] = 1;

        for (int t = 0; t < num_targets; ++t) {
            if (targets[t] == best_node && ((settled_target_mask >> t) & 1u) == 0u) {
                out_target_dists[t] = best_d;
                settled_target_mask |= (1u << t);
                remaining_targets--;
            }
        }
        if (remaining_targets == 0) {
            break;
        }

        long long row_start = node_offsets[best_node];
        long long row_end = node_offsets[best_node + 1];
        for (long long idx = row_start; idx < row_end; ++idx) {
            unsigned int next = csr_targets[idx];
            double nd = best_d + csr_weights_m[idx];
            if (nd > max_dist_m) continue;

            int found = -1;
            for (int i = 0; i < num_states; ++i) {
                if (state_node[i] == next) {
                    found = i;
                    break;
                }
            }
            if (found >= 0) {
                if (!state_closed[found] && nd < state_dist[found]) {
                    state_dist[found] = nd;
                }
            } else if (num_states < MM_MAX_DIJKSTRA_STATES) {
                state_node[num_states] = next;
                state_dist[num_states] = nd;
                state_closed[num_states] = 0;
                num_states++;
            } else {
                // Evict the worst unclosed frontier entry (largest distance, then largest node ID).
                int worst_idx = -1;
                double worst_d = nd;
                unsigned int worst_node = next;
                for (int i = 0; i < num_states; ++i) {
                    if (!state_closed[i]) {
                        double sd = state_dist[i];
                        unsigned int sn = state_node[i];
                        if (sd > worst_d || (sd == worst_d && sn > worst_node)) {
                            worst_d = sd;
                            worst_node = sn;
                            worst_idx = i;
                        }
                    }
                }
                if (worst_idx >= 0) {
                    state_node[worst_idx] = next;
                    state_dist[worst_idx] = nd;
                    state_closed[worst_idx] = 0;
                }
            }
        }
    }
}

__device__ double mm_commit_viterbi_subchain(
    long long sub_start,
    long long sub_end_incl,
    int k_stride,
    const int* __restrict__ cand_count,
    const int* __restrict__ cand_edge,
    const double* __restrict__ cand_snap_x,
    const double* __restrict__ cand_snap_y,
    const double* dp_last,
    const int* __restrict__ backptr_workspace,
    long long* __restrict__ out_matched_edge_ids,
    double* __restrict__ out_snapped_x,
    double* __restrict__ out_snapped_y
) {
    int last_cnt = cand_count[sub_end_incl];
    int best_j = 0;
    double best_score = cugeo_mob_neg_inf();
    for (int j = 0; j < last_cnt; ++j) {
        if (dp_last[j] > best_score) {
            best_score = dp_last[j];
            best_j = j;
        }
    }
    int cur_j = best_j;
    for (long long p = sub_end_incl; p >= sub_start; --p) {
        long long slot = p * (long long)k_stride + cur_j;
        out_matched_edge_ids[p] = (long long)cand_edge[slot];
        out_snapped_x[p] = cand_snap_x[slot];
        out_snapped_y[p] = cand_snap_y[slot];
        if (p > sub_start) {
            int prev = backptr_workspace[slot];
            cur_j = (prev >= 0) ? prev : 0;
        }
    }
    return best_score;
}

/// Decode batched segmented CSR trajectories via log-domain Viterbi with broken-transition recovery.
///
/// Grid sizing: 1 thread per trajectory `ti` in `0..num_trajs`.
/// Workspace: `backptr_workspace` has length `num_points * max_candidates` (`int`).
/// Outputs: `out_matched_edge_ids` (`-1` when unmatched), `out_snapped_x`, `out_snapped_y` (`NaN` when unmatched)
/// of length `num_points`; `out_log_likelihood` and `out_broken_transitions` of length `num_trajs`.
extern "C" __global__ void viterbi_decode_csr_f64(
    int num_trajs,
    int mode,
    int max_candidates,
    double beta_m,
    double max_detour_m,
    int max_settled_nodes,
    double reverse_tolerance_m,
    const long long* __restrict__ traj_offsets,
    const double* __restrict__ ping_x,
    const double* __restrict__ ping_y,
    const long long* __restrict__ node_offsets,
    const unsigned int* __restrict__ csr_targets,
    const double* __restrict__ csr_weights_m,
    const unsigned int* __restrict__ edge_source,
    const unsigned int* __restrict__ edge_target,
    const double* __restrict__ edge_len_m,
    const int* __restrict__ cand_count,
    const int* __restrict__ cand_edge,
    const double* __restrict__ cand_offset_m,
    const double* __restrict__ cand_snap_x,
    const double* __restrict__ cand_snap_y,
    const double* __restrict__ cand_log_emission,
    int* __restrict__ backptr_workspace,
    long long* __restrict__ out_matched_edge_ids,
    double* __restrict__ out_snapped_x,
    double* __restrict__ out_snapped_y,
    double* __restrict__ out_log_likelihood,
    unsigned int* __restrict__ out_broken_transitions
) {
    int ti = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ti >= num_trajs) return;

    long long start = traj_offsets[ti];
    long long end = traj_offsets[ti + 1];
    if (end <= start) {
        out_log_likelihood[ti] = 0.0;
        out_broken_transitions[ti] = 0u;
        return;
    }

    int k_stride = max_candidates;
    int k_cap = (max_candidates <= MM_MAX_CANDIDATES) ? max_candidates : MM_MAX_CANDIDATES;
    double ninf = cugeo_mob_neg_inf();
    double qnan = cugeo_mob_quiet_nan();
    double inv_beta = 1.0 / beta_m;

    double dp_prev[MM_MAX_CANDIDATES];
    double dp_curr[MM_MAX_CANDIDATES];
    unsigned int unique_sources[MM_MAX_CANDIDATES];
    unsigned int unique_targets[MM_MAX_CANDIDATES];
    double target_dists[MM_MAX_CANDIDATES];
    double route_table[MM_MAX_CANDIDATES * MM_MAX_CANDIDATES];

    bool has_active = false;
    bool ever_matched = false;
    long long sub_start = start;
    double total_ll = 0.0;
    unsigned int broken = 0u;

    for (long long p = start; p < end; ++p) {
        out_matched_edge_ids[p] = -1LL;
        out_snapped_x[p] = qnan;
        out_snapped_y[p] = qnan;

        int c_curr_cnt = cand_count[p];
        if (c_curr_cnt > k_cap) c_curr_cnt = k_cap;

        if (c_curr_cnt <= 0) {
            if (has_active) {
                total_ll += mm_commit_viterbi_subchain(
                    sub_start,
                    p - 1,
                    k_stride,
                    cand_count,
                    cand_edge,
                    cand_snap_x,
                    cand_snap_y,
                    dp_prev,
                    backptr_workspace,
                    out_matched_edge_ids,
                    out_snapped_x,
                    out_snapped_y
                );
                has_active = false;
            }
            continue;
        }

        long long curr_base = p * (long long)k_stride;
        if (!has_active) {
            if (ever_matched) {
                broken++;
            }
            for (int j = 0; j < c_curr_cnt; ++j) {
                dp_prev[j] = cand_log_emission[curr_base + j];
                backptr_workspace[curr_base + j] = -1;
            }
            for (int j = c_curr_cnt; j < k_cap; ++j) {
                dp_prev[j] = ninf;
            }
            sub_start = p;
            has_active = true;
            ever_matched = true;
            continue;
        }

        long long prev_base = (p - 1) * (long long)k_stride;
        int c_prev_cnt = cand_count[p - 1];
        if (c_prev_cnt > k_cap) c_prev_cnt = k_cap;

        double gc_step_m = cugeo_mob_dist_m(mode, ping_x[p - 1], ping_y[p - 1], ping_x[p], ping_y[p]);
        double max_path_m = gc_step_m + max_detour_m;

        int n_src = 0;
        for (int i = 0; i < c_prev_cnt; ++i) {
            if (cugeo_mob_isfinite(dp_prev[i])) {
                unsigned int v_prev = edge_target[cand_edge[prev_base + i]];
                bool seen = false;
                for (int s = 0; s < n_src; ++s) {
                    if (unique_sources[s] == v_prev) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) {
                    unique_sources[n_src++] = v_prev;
                }
            }
        }

        int n_dst = 0;
        for (int j = 0; j < c_curr_cnt; ++j) {
            unsigned int u_curr = edge_source[cand_edge[curr_base + j]];
            bool seen = false;
            for (int d = 0; d < n_dst; ++d) {
                if (unique_targets[d] == u_curr) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                unique_targets[n_dst++] = u_curr;
            }
        }

        for (int s = 0; s < n_src; ++s) {
            mm_dijkstra_multi_target(
                unique_sources[s],
                n_dst,
                unique_targets,
                max_path_m,
                max_settled_nodes,
                node_offsets,
                csr_targets,
                csr_weights_m,
                target_dists
            );
            for (int d = 0; d < n_dst; ++d) {
                route_table[s * n_dst + d] = target_dists[d];
            }
        }

        bool any_reachable = false;
        for (int j = 0; j < c_curr_cnt; ++j) {
            int e_curr = cand_edge[curr_base + j];
            double off_curr = cand_offset_m[curr_base + j];
            double em_curr = cand_log_emission[curr_base + j];
            unsigned int u_curr = edge_source[e_curr];
            int dst_idx = 0;
            for (int d = 0; d < n_dst; ++d) {
                if (unique_targets[d] == u_curr) {
                    dst_idx = d;
                    break;
                }
            }

            double best_score = ninf;
            int best_prev = -1;

            for (int i = 0; i < c_prev_cnt; ++i) {
                double prev_ll = dp_prev[i];
                if (!cugeo_mob_isfinite(prev_ll)) continue;

                int e_prev = cand_edge[prev_base + i];
                double off_prev = cand_offset_m[prev_base + i];
                double net_dist_m;

                if (e_prev == e_curr && off_curr >= off_prev) {
                    net_dist_m = off_curr - off_prev;
                } else if (e_prev == e_curr && (off_prev - off_curr) <= reverse_tolerance_m) {
                    net_dist_m = 0.0;
                } else {
                    unsigned int v_prev = edge_target[e_prev];
                    int src_idx = 0;
                    for (int s = 0; s < n_src; ++s) {
                        if (unique_sources[s] == v_prev) {
                            src_idx = s;
                            break;
                        }
                    }
                    double node_route = route_table[src_idx * n_dst + dst_idx];
                    if (!cugeo_mob_isfinite(node_route)) continue;
                    double rem_prev = edge_len_m[e_prev] - off_prev;
                    if (rem_prev < 0.0) rem_prev = 0.0;
                    net_dist_m = rem_prev + node_route + off_curr;
                }

                if (net_dist_m > max_path_m) continue;
                double log_tr = -inv_beta * fabs(gc_step_m - net_dist_m);
                double score = prev_ll + log_tr + em_curr;
                if (score > best_score) {
                    best_score = score;
                    best_prev = i;
                }
            }

            dp_curr[j] = best_score;
            backptr_workspace[curr_base + j] = best_prev;
            if (cugeo_mob_isfinite(best_score)) {
                any_reachable = true;
            }
        }

        if (any_reachable) {
            for (int j = 0; j < c_curr_cnt; ++j) {
                dp_prev[j] = dp_curr[j];
            }
            for (int j = c_curr_cnt; j < k_cap; ++j) {
                dp_prev[j] = ninf;
            }
        } else {
            total_ll += mm_commit_viterbi_subchain(
                sub_start,
                p - 1,
                k_stride,
                cand_count,
                cand_edge,
                cand_snap_x,
                cand_snap_y,
                dp_prev,
                backptr_workspace,
                out_matched_edge_ids,
                out_snapped_x,
                out_snapped_y
            );
            broken++;
            for (int j = 0; j < c_curr_cnt; ++j) {
                dp_prev[j] = cand_log_emission[curr_base + j];
                backptr_workspace[curr_base + j] = -1;
            }
            for (int j = c_curr_cnt; j < k_cap; ++j) {
                dp_prev[j] = ninf;
            }
            sub_start = p;
        }
    }

    if (has_active) {
        total_ll += mm_commit_viterbi_subchain(
            sub_start,
            end - 1,
            k_stride,
            cand_count,
            cand_edge,
            cand_snap_x,
            cand_snap_y,
            dp_prev,
            backptr_workspace,
            out_matched_edge_ids,
            out_snapped_x,
            out_snapped_y
        );
    }

    out_log_likelihood[ti] = ever_matched ? total_ll : ninf;
    out_broken_transitions[ti] = broken;
}
