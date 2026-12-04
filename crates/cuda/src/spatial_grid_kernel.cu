// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Self-contained headerless NVRTC binary64 kernel for uniform 2D CSR spatial grid HMM candidate emission.
// Coordinate modes: 0 = PlanarMetres, 1 = Wgs84Sphere (R = 6371008.8 m), 2 = Wgs84Ellipsoid (WGS 84 Vincenty).

#ifndef CUGEO_MOBILITY_GEODESY_CUH
#define WGS84_MEAN_RADIUS_M 6371008.8
#define DEG_TO_RAD 0.01745329251994329576923690768489
#define RAD_TO_DEG 57.295779513082320876798154814105

__device__ __forceinline__ double cugeo_mob_neg_inf() {
    union {
        unsigned long long u;
        double d;
    } bits = {0xfff0000000000000ULL};
    return bits.d;
}

__device__ __forceinline__ double cugeo_mob_quiet_nan() {
    union {
        unsigned long long u;
        double d;
    } bits = {0x7ff8000000000000ULL};
    return bits.d;
}

__device__ __forceinline__ bool cugeo_mob_isfinite(double v) {
    union {
        double d;
        unsigned long long u;
    } bits = {v};
    return ((bits.u >> 52) & 0x7ffULL) != 0x7ffULL;
}
#endif

#ifndef MM_MAX_CANDIDATES
#define MM_MAX_CANDIDATES 32
#endif

__device__ __forceinline__ bool sg_isnan(double v) {
    return v != v;
}

__device__ __forceinline__ bool sg_bbox_may_intersect(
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

__device__ __forceinline__ void sg_eval_candidate_edge(
    int e,
    int mode,
    int k,
    double px,
    double py,
    double search_radius_m,
    const double* __restrict__ edge_x1,
    const double* __restrict__ edge_y1,
    const double* __restrict__ edge_x2,
    const double* __restrict__ edge_y2,
    const double* __restrict__ edge_len_m,
    int* count_ptr,
    double* radius_bound_ptr,
    int* best_edge,
    double* best_dist,
    double* best_offset,
    double* best_sx,
    double* best_sy
) {
    double ax_raw = edge_x1[e];
    double ay_raw = edge_y1[e];
    double bx_raw = edge_x2[e];
    double by_raw = edge_y2[e];

    int count = *count_ptr;
    double radius_bound = *radius_bound_ptr;

    if (!sg_bbox_may_intersect(mode, px, py, ax_raw, ay_raw, bx_raw, by_raw, search_radius_m)) {
        return;
    }
    if (count == k) {
        double tight_r = radius_bound * (1.0 + 1.0e-12) + 1.0e-12;
        if (!sg_bbox_may_intersect(mode, px, py, ax_raw, ay_raw, bx_raw, by_raw, tight_r)) {
            return;
        }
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
        return;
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
        *count_ptr = count;
        *radius_bound_ptr = radius_bound;
    }
}

/// Evaluate up to `k = min(max_candidates, 32)` nearest road segments within `search_radius_m` per ping
/// using a uniform 2D CSR spatial hash grid (`origin_x/y`, `cell_size_x/y`, `nx`, `ny`, `cell_offsets`, `cell_edge_ids`).
///
/// Grid sizing: 1 thread per GPS ping `p` in `0..num_points`.
/// Output layout: `[num_points * max_candidates]` row-major sorted by `(dist_perp_m, edge_id)` ascending;
/// unused slots (`j >= out_cand_count[p]`) carry `edge = -1`, `0.0` offset, `NaN` coordinates, and `-INFINITY`
/// emission log-probability, matching `hmm_candidates_emission_f64` for `viterbi_decode_csr_f64`.
extern "C" __global__ void hmm_candidates_grid_emission_f64(
    int num_points,
    int num_edges,
    int mode,
    int max_candidates,
    double search_radius_m,
    double sigma_z_m,
    double origin_x,
    double origin_y,
    double cell_size_x,
    double cell_size_y,
    unsigned int nx,
    unsigned int ny,
    const unsigned int* __restrict__ cell_offsets,
    const unsigned int* __restrict__ cell_edge_ids,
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

    if (num_edges > 0 && cugeo_mob_isfinite(px) && cugeo_mob_isfinite(py) && !sg_isnan(search_radius_m) && search_radius_m >= 0.0) {
        bool use_full_scan = (!cugeo_mob_isfinite(search_radius_m)) ||
                             (nx == 0u) || (ny == 0u) ||
                             !(cell_size_x > 0.0) || !(cell_size_y > 0.0) ||
                             !cugeo_mob_isfinite(origin_x) || !cugeo_mob_isfinite(origin_y) ||
                             !cugeo_mob_isfinite(cell_size_x) || !cugeo_mob_isfinite(cell_size_y);

        bool has_rx = true;
        double rx = search_radius_m;
        double ry = search_radius_m;

        if (!use_full_scan && mode != 0) {
            if (fabs(py) > 89.0) {
                use_full_scan = true;
            } else {
                double dlat_deg = (search_radius_m / WGS84_MEAN_RADIUS_M) * RAD_TO_DEG * 1.02;
                if (!cugeo_mob_isfinite(dlat_deg) || dlat_deg >= 180.0) {
                    use_full_scan = true;
                } else if (fabs(py) >= 85.0) {
                    has_rx = false;
                    ry = dlat_deg;
                } else {
                    double cos_lat = cos(py * DEG_TO_RAD);
                    if (cos_lat < 0.05) cos_lat = 0.05;
                    double dlon_deg = dlat_deg / cos_lat;
                    if (!cugeo_mob_isfinite(dlon_deg) || dlon_deg >= 180.0 ||
                        (px - dlon_deg) < -180.0 || (px + dlon_deg) > 180.0) {
                        use_full_scan = true;
                    } else {
                        has_rx = true;
                        rx = dlon_deg;
                        ry = dlat_deg;
                    }
                }
            }
        }

        unsigned int cx_min = 0u;
        unsigned int cx_max = 0u;
        unsigned int cy_min = 0u;
        unsigned int cy_max = 0u;
        bool in_grid = true;

        if (!use_full_scan) {
            double pad_y = 1.0e-9 * (1.0 + fabs(py) + ry);
            double fy_min = ((py - ry - pad_y - origin_y) / cell_size_y) - 1.0e-7;
            double fy_max = ((py + ry + pad_y - origin_y) / cell_size_y) + 1.0e-7;
            if (fy_max < 0.0 || fy_min >= (double)ny) {
                in_grid = false;
            } else {
                if (fy_min <= 0.0) {
                    cy_min = 0u;
                } else if (fy_min >= (double)(ny - 1u)) {
                    cy_min = ny - 1u;
                } else {
                    cy_min = (unsigned int)floor(fy_min);
                }

                if (fy_max >= (double)(ny - 1u)) {
                    cy_max = ny - 1u;
                } else if (fy_max <= 0.0) {
                    cy_max = 0u;
                } else {
                    cy_max = (unsigned int)floor(fy_max);
                    if (cy_max < cy_min) cy_max = cy_min;
                }
            }

            if (in_grid) {
                if (has_rx) {
                    double pad_x = 1.0e-9 * (1.0 + fabs(px) + rx);
                    double fx_min = ((px - rx - pad_x - origin_x) / cell_size_x) - 1.0e-7;
                    double fx_max = ((px + rx + pad_x - origin_x) / cell_size_x) + 1.0e-7;
                    if (fx_max < 0.0 || fx_min >= (double)nx) {
                        in_grid = false;
                    } else {
                        if (fx_min <= 0.0) {
                            cx_min = 0u;
                        } else if (fx_min >= (double)(nx - 1u)) {
                            cx_min = nx - 1u;
                        } else {
                            cx_min = (unsigned int)floor(fx_min);
                        }

                        if (fx_max >= (double)(nx - 1u)) {
                            cx_max = nx - 1u;
                        } else if (fx_max <= 0.0) {
                            cx_max = 0u;
                        } else {
                            cx_max = (unsigned int)floor(fx_max);
                            if (cx_max < cx_min) cx_max = cx_min;
                        }
                    }
                } else {
                    cx_min = 0u;
                    cx_max = nx - 1u;
                }
            }

            if (in_grid && num_edges > 16) {
                unsigned long long window_cells =
                    (unsigned long long)(cx_max - cx_min + 1u) *
                    (unsigned long long)(cy_max - cy_min + 1u);
                if (window_cells > (unsigned long long)num_edges) {
                    use_full_scan = true;
                }
            }
        }

        if (use_full_scan) {
            for (int e = 0; e < num_edges; ++e) {
                sg_eval_candidate_edge(
                    e,
                    mode,
                    k,
                    px,
                    py,
                    search_radius_m,
                    edge_x1,
                    edge_y1,
                    edge_x2,
                    edge_y2,
                    edge_len_m,
                    &count,
                    &radius_bound,
                    best_edge,
                    best_dist,
                    best_offset,
                    best_sx,
                    best_sy
                );
            }
        } else if (in_grid) {
            for (unsigned int cy = cy_min; cy <= cy_max; ++cy) {
                unsigned long long row_base = (unsigned long long)cy * (unsigned long long)nx;
                for (unsigned int cx = cx_min; cx <= cx_max; ++cx) {
                    unsigned long long cell_idx = row_base + (unsigned long long)cx;
                    unsigned int start = cell_offsets[cell_idx];
                    unsigned int end = cell_offsets[cell_idx + 1];
                    bool check_dup = (cy > cy_min) || (cx > cx_min);
                    for (unsigned int slot = start; slot < end; ++slot) {
                        int e = (int)cell_edge_ids[slot];
                        if (e < 0 || e >= num_edges) continue;
                        if (check_dup) {
                            bool seen = false;
                            for (int m = 0; m < count; ++m) {
                                if (best_edge[m] == e) {
                                    seen = true;
                                    break;
                                }
                            }
                            if (seen) continue;
                        }
                        sg_eval_candidate_edge(
                            e,
                            mode,
                            k,
                            px,
                            py,
                            search_radius_m,
                            edge_x1,
                            edge_y1,
                            edge_x2,
                            edge_y2,
                            edge_len_m,
                            &count,
                            &radius_bound,
                            best_edge,
                            best_dist,
                            best_offset,
                            best_sx,
                            best_sy
                        );
                    }
                }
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
