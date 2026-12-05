// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hidden Markov Model (HMM) road-network map-matching (Newson & Krumm 2009 / `LeuvenMapMatching` / `FMM`).
//!
//! Contracts:
//! - Emission log-likelihood for candidate perpendicular distance $d_\perp$ (metres):
//!   $\log P_{\text{em}} = -\frac{1}{2} (d_\perp / \sigma_z)^2$.
//! - Transition log-likelihood between consecutive pings with great-circle / Euclidean step $d_{\text{gc}}$
//!   and directed shortest-path distance $d_{\text{net}}$ (metres):
//!   $\log P_{\text{tr}} = -\frac{1}{\beta} |d_{\text{gc}} - d_{\text{net}}|$.
//! - Disconnected transitions or candidate-free pings commit the active Viterbi sub-chain and re-initialize
//!   at the next matched ping without discarding earlier path decisions.

use crate::buffer::{TrajectoryBuffer, TrajectorySlice};
use crate::error::{ErrorCode, MobilityError, Result};
use crate::geodesy::{distance_m, to_local_enu_m, CoordMode, WGS84_MEAN_RADIUS_M};
use petgraph::graph::{DiGraph, NodeIndex};
use petgraph::visit::EdgeRef;
use rayon::prelude::*;
use rstar::{RTree, RTreeObject, AABB};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

/// Sentinel edge ID emitted when a GPS ping has zero road candidates within `search_radius_m`.
pub const UNMATCHED_EDGE_ID: i64 = -1;

/// Directed road segment with metric weight and endpoint coordinates in the network's `CoordMode`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RoadEdge {
    pub source: u32,
    pub target: u32,
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
    pub length_m: f64,
}

impl RoadEdge {
    /// Construct a directed edge whose `length_m` is the geometric segment length under `coord_mode`.
    #[inline]
    pub fn from_coords(
        coord_mode: CoordMode,
        source: u32,
        target: u32,
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
    ) -> Self {
        Self {
            source,
            target,
            x1,
            y1,
            x2,
            y2,
            length_m: distance_m(coord_mode, x1, y1, x2, y2),
        }
    }
}

/// Candidate projection of one GPS ping onto a directed road segment.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CandidateMatch {
    pub edge_id: u32,
    pub dist_perp_m: f64,
    pub offset_m: f64,
    pub snapped_x: f64,
    pub snapped_y: f64,
    pub log_emission: f64,
}

#[derive(Debug, Clone, Copy)]
struct EdgeBox {
    edge_id: u32,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
}

impl RTreeObject for EdgeBox {
    type Envelope = AABB<[f64; 2]>;

    #[inline]
    fn envelope(&self) -> Self::Envelope {
        AABB::from_corners([self.min_x, self.min_y], [self.max_x, self.max_y])
    }
}

/// Directed weighted road network in CSR adjacency layout preserving caller edge IDs `0..num_edges()`,
/// backed by a `petgraph::DiGraph` for CPU routing and an `rstar::RTree` for spatial candidate lookup.
#[derive(Debug, Clone)]
pub struct RoadNetworkCsr {
    num_nodes: usize,
    coord_mode: CoordMode,
    node_offsets: Vec<i64>,
    csr_edge_ids: Vec<u32>,
    csr_targets: Vec<u32>,
    csr_weights_m: Vec<f64>,
    edge_source: Vec<u32>,
    edge_target: Vec<u32>,
    x1: Vec<f64>,
    y1: Vec<f64>,
    x2: Vec<f64>,
    y2: Vec<f64>,
    edge_length_m: Vec<f64>,
    net_min_x: f64,
    net_max_x: f64,
    net_min_y: f64,
    net_max_y: f64,
    graph: DiGraph<(), f64, u32>,
    edge_rtree: RTree<EdgeBox>,
}

impl PartialEq for RoadNetworkCsr {
    fn eq(&self, other: &Self) -> bool {
        self.num_nodes == other.num_nodes
            && self.coord_mode == other.coord_mode
            && self.node_offsets == other.node_offsets
            && self.csr_edge_ids == other.csr_edge_ids
            && self.csr_targets == other.csr_targets
            && self.csr_weights_m == other.csr_weights_m
            && self.edge_source == other.edge_source
            && self.edge_target == other.edge_target
            && self.x1 == other.x1
            && self.y1 == other.y1
            && self.x2 == other.x2
            && self.y2 == other.y2
            && self.edge_length_m == other.edge_length_m
    }
}

#[derive(Serialize)]
struct RoadNetworkCsrRef<'a> {
    num_nodes: usize,
    coord_mode: CoordMode,
    edge_source: &'a [u32],
    edge_target: &'a [u32],
    x1: &'a [f64],
    y1: &'a [f64],
    x2: &'a [f64],
    y2: &'a [f64],
    edge_length_m: &'a [f64],
}

#[derive(Deserialize)]
struct RoadNetworkCsrOwned {
    num_nodes: usize,
    coord_mode: CoordMode,
    edge_source: Vec<u32>,
    edge_target: Vec<u32>,
    x1: Vec<f64>,
    y1: Vec<f64>,
    x2: Vec<f64>,
    y2: Vec<f64>,
    edge_length_m: Vec<f64>,
}

impl Serialize for RoadNetworkCsr {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        RoadNetworkCsrRef {
            num_nodes: self.num_nodes,
            coord_mode: self.coord_mode,
            edge_source: &self.edge_source,
            edge_target: &self.edge_target,
            x1: &self.x1,
            y1: &self.y1,
            x2: &self.x2,
            y2: &self.y2,
            edge_length_m: &self.edge_length_m,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for RoadNetworkCsr {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let raw = RoadNetworkCsrOwned::deserialize(deserializer)?;
        let e_count = raw.edge_source.len();
        if raw.edge_target.len() != e_count
            || raw.x1.len() != e_count
            || raw.y1.len() != e_count
            || raw.x2.len() != e_count
            || raw.y2.len() != e_count
            || raw.edge_length_m.len() != e_count
        {
            return Err(serde::de::Error::custom(
                "inconsistent edge column lengths in RoadNetworkCsr",
            ));
        }
        let edges: Vec<RoadEdge> = (0..e_count)
            .map(|i| RoadEdge {
                source: raw.edge_source[i],
                target: raw.edge_target[i],
                x1: raw.x1[i],
                y1: raw.y1[i],
                x2: raw.x2[i],
                y2: raw.y2[i],
                length_m: raw.edge_length_m[i],
            })
            .collect();
        RoadNetworkCsr::new(raw.num_nodes, edges, raw.coord_mode).map_err(serde::de::Error::custom)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct OrderedF64(f64);

impl Eq for OrderedF64 {}

impl Ord for OrderedF64 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl PartialOrd for OrderedF64 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Reusable generation-stamped Dijkstra workspace avoiding `O(V)` resets per step.
struct DijkstraScratch {
    dist: Vec<f64>,
    stamp: Vec<u32>,
    settled_stamp: Vec<u32>,
    cur_stamp: u32,
    heap: BinaryHeap<Reverse<(OrderedF64, u32)>>,
}

impl DijkstraScratch {
    fn new(num_nodes: usize) -> Self {
        Self {
            dist: vec![f64::INFINITY; num_nodes],
            stamp: vec![0; num_nodes],
            settled_stamp: vec![0; num_nodes],
            cur_stamp: 0,
            heap: BinaryHeap::with_capacity(64),
        }
    }

    #[inline]
    fn next_generation(&mut self) {
        self.cur_stamp = self.cur_stamp.wrapping_add(1);
        if self.cur_stamp == 0 {
            self.stamp.fill(0);
            self.settled_stamp.fill(0);
            self.cur_stamp = 1;
        }
        self.heap.clear();
    }

    #[inline]
    fn get_dist(&self, node: usize) -> f64 {
        if self.stamp[node] == self.cur_stamp {
            self.dist[node]
        } else {
            f64::INFINITY
        }
    }

    #[inline]
    fn set_dist(&mut self, node: usize, d: f64) {
        self.stamp[node] = self.cur_stamp;
        self.dist[node] = d;
    }

    #[inline]
    fn mark_settled(&mut self, node: usize) {
        self.settled_stamp[node] = self.cur_stamp;
    }

    #[inline]
    fn get_settled_dist(&self, node: usize) -> f64 {
        if self.settled_stamp[node] == self.cur_stamp {
            self.dist[node]
        } else {
            f64::INFINITY
        }
    }
}

impl RoadNetworkCsr {
    /// Validate endpoints, node bounds, and non-negative weights, and assemble outgoing CSR tables,
    /// a `petgraph::DiGraph` for CPU routing, and an `rstar::RTree` for spatial candidate lookup.
    pub fn new(num_nodes: usize, edges: Vec<RoadEdge>, coord_mode: CoordMode) -> Result<Self> {
        let e_count = edges.len();
        if num_nodes >= u32::MAX as usize || e_count >= u32::MAX as usize {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "road network node or edge count exceeds u32 graph index capacity",
            ));
        }
        let check_lat = matches!(coord_mode, CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid);

        let mut edge_source = Vec::with_capacity(e_count);
        let mut edge_target = Vec::with_capacity(e_count);
        let mut x1 = Vec::with_capacity(e_count);
        let mut y1 = Vec::with_capacity(e_count);
        let mut x2 = Vec::with_capacity(e_count);
        let mut y2 = Vec::with_capacity(e_count);
        let mut edge_length_m = Vec::with_capacity(e_count);
        let mut edge_boxes = Vec::with_capacity(e_count);
        let mut out_degree = vec![0_usize; num_nodes];

        let mut net_min_x = f64::INFINITY;
        let mut net_max_x = f64::NEG_INFINITY;
        let mut net_min_y = f64::INFINITY;
        let mut net_max_y = f64::NEG_INFINITY;

        let mut graph = DiGraph::<(), f64, u32>::with_capacity(num_nodes, e_count);
        for _ in 0..num_nodes {
            graph.add_node(());
        }

        for (eid, edge) in edges.iter().enumerate() {
            if (edge.source as usize) >= num_nodes || (edge.target as usize) >= num_nodes {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    format!(
                        "edge {eid} endpoint ({} -> {}) exceeds num_nodes {num_nodes}",
                        edge.source, edge.target
                    ),
                ));
            }
            if !edge.x1.is_finite()
                || !edge.y1.is_finite()
                || !edge.x2.is_finite()
                || !edge.y2.is_finite()
            {
                return Err(MobilityError::new(
                    ErrorCode::NonFiniteCoordinate,
                    format!("non-finite endpoint coordinate on edge {eid}"),
                ));
            }
            if check_lat && (!(-90.0..=90.0).contains(&edge.y1) || !(-90.0..=90.0).contains(&edge.y2)) {
                return Err(MobilityError::new(
                    ErrorCode::OutOfDomainGeodetic,
                    format!("latitude out of [-90, 90] on edge {eid}"),
                ));
            }
            if !edge.length_m.is_finite() || edge.length_m < 0.0 {
                return Err(MobilityError::new(
                    ErrorCode::InvalidParameter,
                    format!("edge {eid} length_m must be finite and >= 0"),
                ));
            }

            let min_x = edge.x1.min(edge.x2);
            let max_x = edge.x1.max(edge.x2);
            let min_y = edge.y1.min(edge.y2);
            let max_y = edge.y1.max(edge.y2);
            net_min_x = net_min_x.min(min_x);
            net_max_x = net_max_x.max(max_x);
            net_min_y = net_min_y.min(min_y);
            net_max_y = net_max_y.max(max_y);

            out_degree[edge.source as usize] += 1;
            edge_source.push(edge.source);
            edge_target.push(edge.target);
            x1.push(edge.x1);
            y1.push(edge.y1);
            x2.push(edge.x2);
            y2.push(edge.y2);
            edge_length_m.push(edge.length_m);
            edge_boxes.push(EdgeBox {
                edge_id: eid as u32,
                min_x,
                min_y,
                max_x,
                max_y,
            });
            graph.add_edge(
                NodeIndex::new(edge.source as usize),
                NodeIndex::new(edge.target as usize),
                edge.length_m,
            );
        }

        let mut node_offsets = Vec::with_capacity(num_nodes + 1);
        node_offsets.push(0_i64);
        let mut running = 0_i64;
        for &deg in &out_degree {
            running += deg as i64;
            node_offsets.push(running);
        }

        let mut write_cursor: Vec<usize> = node_offsets[..num_nodes]
            .iter()
            .map(|&off| off as usize)
            .collect();
        let mut csr_edge_ids = vec![0_u32; e_count];
        let mut csr_targets = vec![0_u32; e_count];
        let mut csr_weights_m = vec![0.0_f64; e_count];

        for (eid, edge) in edges.iter().enumerate() {
            let slot = write_cursor[edge.source as usize];
            write_cursor[edge.source as usize] = slot + 1;
            csr_edge_ids[slot] = eid as u32;
            csr_targets[slot] = edge.target;
            csr_weights_m[slot] = edge.length_m;
        }

        let edge_rtree = RTree::bulk_load(edge_boxes);

        Ok(Self {
            num_nodes,
            coord_mode,
            node_offsets,
            csr_edge_ids,
            csr_targets,
            csr_weights_m,
            edge_source,
            edge_target,
            x1,
            y1,
            x2,
            y2,
            edge_length_m,
            net_min_x,
            net_max_x,
            net_min_y,
            net_max_y,
            graph,
            edge_rtree,
        })
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    #[inline]
    pub fn num_edges(&self) -> usize {
        self.edge_length_m.len()
    }

    #[inline]
    pub fn coord_mode(&self) -> CoordMode {
        self.coord_mode
    }

    #[inline]
    pub fn node_offsets(&self) -> &[i64] {
        &self.node_offsets
    }

    #[inline]
    pub fn csr_edge_ids(&self) -> &[u32] {
        &self.csr_edge_ids
    }

    #[inline]
    pub fn csr_targets(&self) -> &[u32] {
        &self.csr_targets
    }

    #[inline]
    pub fn csr_weights_m(&self) -> &[f64] {
        &self.csr_weights_m
    }

    #[inline]
    pub fn edge_source(&self) -> &[u32] {
        &self.edge_source
    }

    #[inline]
    pub fn edge_target(&self) -> &[u32] {
        &self.edge_target
    }

    #[inline]
    pub fn x1(&self) -> &[f64] {
        &self.x1
    }

    #[inline]
    pub fn y1(&self) -> &[f64] {
        &self.y1
    }

    #[inline]
    pub fn x2(&self) -> &[f64] {
        &self.x2
    }

    #[inline]
    pub fn y2(&self) -> &[f64] {
        &self.y2
    }

    #[inline]
    pub fn edge_length_m(&self) -> &[f64] {
        &self.edge_length_m
    }

    /// Shortest directed path distance in metres from `u` to `v` within `max_dist_m`, or `None` if unreachable.
    pub fn route_distance_m(&self, u: u32, v: u32, max_dist_m: f64) -> Option<f64> {
        self.route_distance_bounded_m(u, v, max_dist_m, self.num_nodes)
    }

    /// Shortest directed path distance in metres from `u` to `v` bounded by `max_dist_m` and `max_settled_nodes`.
    pub fn route_distance_bounded_m(
        &self,
        u: u32,
        v: u32,
        max_dist_m: f64,
        max_settled_nodes: usize,
    ) -> Option<f64> {
        if (u as usize) >= self.num_nodes
            || (v as usize) >= self.num_nodes
            || !max_dist_m.is_finite()
            || max_dist_m < 0.0
            || max_settled_nodes == 0
        {
            return None;
        }
        if u == v {
            return Some(0.0);
        }
        let mut scratch = DijkstraScratch::new(self.num_nodes);
        self.dijkstra_single_target(&mut scratch, u, v, max_dist_m, max_settled_nodes)
    }

    fn dijkstra_single_target(
        &self,
        scratch: &mut DijkstraScratch,
        src: u32,
        dst: u32,
        max_dist_m: f64,
        max_settled_nodes: usize,
    ) -> Option<f64> {
        if src == dst {
            return Some(0.0);
        }
        scratch.next_generation();
        scratch.set_dist(src as usize, 0.0);
        scratch.heap.push(Reverse((OrderedF64(0.0), src)));

        let mut settled = 0_usize;
        while let Some(Reverse((OrderedF64(d), node))) = scratch.heap.pop() {
            if d > max_dist_m {
                break;
            }
            if d > scratch.get_dist(node as usize) {
                continue;
            }
            if node == dst {
                return Some(d);
            }
            settled += 1;
            if settled >= max_settled_nodes {
                break;
            }
            for edge in self.graph.edges(NodeIndex::new(node as usize)) {
                let next = edge.target().index() as u32;
                let nd = d + *edge.weight();
                if nd <= max_dist_m && nd < scratch.get_dist(next as usize) {
                    scratch.set_dist(next as usize, nd);
                    scratch.heap.push(Reverse((OrderedF64(nd), next)));
                }
            }
        }
        None
    }

    /// Single-source bounded Dijkstra populating `scratch` until all `targets` are settled or bounds are reached.
    fn dijkstra_multi_target(
        &self,
        scratch: &mut DijkstraScratch,
        src: u32,
        targets: &[u32],
        max_dist_m: f64,
        max_settled_nodes: usize,
    ) {
        if max_dist_m < 0.0 || max_settled_nodes == 0 {
            scratch.next_generation();
            return;
        }
        scratch.next_generation();
        scratch.set_dist(src as usize, 0.0);
        scratch.heap.push(Reverse((OrderedF64(0.0), src)));

        let mut remaining_targets = targets.len();
        let mut settled_mask = 0_u64;
        let use_mask = targets.len() <= 64;

        let mut settled = 0_usize;
        while let Some(Reverse((OrderedF64(d), node))) = scratch.heap.pop() {
            if d > max_dist_m {
                break;
            }
            if d > scratch.get_dist(node as usize) {
                continue;
            }
            scratch.mark_settled(node as usize);
            if use_mask {
                for (ti, &t_node) in targets.iter().enumerate() {
                    if t_node == node && ((settled_mask >> ti) & 1) == 0 {
                        settled_mask |= 1_u64 << ti;
                        remaining_targets -= 1;
                    }
                }
                if remaining_targets == 0 {
                    break;
                }
            }
            settled += 1;
            if settled >= max_settled_nodes {
                break;
            }
            for edge in self.graph.edges(NodeIndex::new(node as usize)) {
                let next = edge.target().index() as u32;
                let nd = d + *edge.weight();
                if nd <= max_dist_m && nd < scratch.get_dist(next as usize) {
                    scratch.set_dist(next as usize, nd);
                    scratch.heap.push(Reverse((OrderedF64(nd), next)));
                }
            }
        }
    }

    /// Project `(px, py)` onto `edge_id` and evaluate perpendicular distance, offset, and emission log-probability.
    #[inline]
    pub fn project_point_to_edge(&self, edge_id: usize, px: f64, py: f64, sigma_z_m: f64) -> CandidateMatch {
        let ax_raw = self.x1[edge_id];
        let ay_raw = self.y1[edge_id];
        let bx_raw = self.x2[edge_id];
        let by_raw = self.y2[edge_id];

        let (lpx, lpy, lax, lay, lbx, lby) = match self.coord_mode {
            CoordMode::PlanarMetres => (px, py, ax_raw, ay_raw, bx_raw, by_raw),
            CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => {
                let (epx, epy) = to_local_enu_m(ax_raw, ay_raw, px, py);
                let (ebx, eby) = to_local_enu_m(ax_raw, ay_raw, bx_raw, by_raw);
                (epx, epy, 0.0, 0.0, ebx, eby)
            }
        };

        let dx = lbx - lax;
        let dy = lby - lay;
        let norm_sq = dx * dx + dy * dy;
        let (u, dist_perp_m) = if norm_sq <= 1e-24 {
            (0.0, (lpx - lax).hypot(lpy - lay))
        } else {
            let u_clamped = (((lpx - lax) * dx + (lpy - lay) * dy) / norm_sq).clamp(0.0, 1.0);
            let proj_x = lax + u_clamped * dx;
            let proj_y = lay + u_clamped * dy;
            (u_clamped, (lpx - proj_x).hypot(lpy - proj_y))
        };

        let snapped_x = ax_raw + u * (bx_raw - ax_raw);
        let snapped_y = ay_raw + u * (by_raw - ay_raw);
        let offset_m = u * self.edge_length_m[edge_id];
        let log_emission = emission_log_prob(dist_perp_m, sigma_z_m);

        CandidateMatch {
            edge_id: edge_id as u32,
            dist_perp_m,
            offset_m,
            snapped_x,
            snapped_y,
            log_emission,
        }
    }

    /// Return up to `k` nearest candidate road segments within `search_radius_m`, sorted by `(dist_perp_m, edge_id)`.
    pub fn find_candidates(
        &self,
        px: f64,
        py: f64,
        k: usize,
        search_radius_m: f64,
        sigma_z_m: f64,
    ) -> Vec<CandidateMatch> {
        if k == 0
            || self.num_edges() == 0
            || !px.is_finite()
            || !py.is_finite()
            || search_radius_m.is_nan()
            || search_radius_m < 0.0
        {
            return Vec::new();
        }
        let Some(query_env) = self.candidate_query_envelope(px, py, search_radius_m) else {
            return Vec::new();
        };

        let mut best: Vec<CandidateMatch> = Vec::with_capacity(k.min(32));
        let mut radius_bound = search_radius_m;

        for edge_box in self.edge_rtree.locate_in_envelope_intersecting(query_env) {
            let eid = edge_box.edge_id as usize;
            let cand = self.project_point_to_edge(eid, px, py, sigma_z_m);
            if cand.dist_perp_m > radius_bound {
                continue;
            }
            // Insert into `best` sorted by `(dist_perp_m, edge_id)`.
            let pos = best.partition_point(|c| {
                c.dist_perp_m < cand.dist_perp_m
                    || (c.dist_perp_m == cand.dist_perp_m && c.edge_id < cand.edge_id)
            });
            if pos < k {
                if best.len() == k {
                    best.pop();
                }
                best.insert(pos, cand);
                if best.len() == k {
                    radius_bound = best[k - 1].dist_perp_m;
                }
            }
        }
        best
    }

    #[inline]
    fn candidate_query_envelope(
        &self,
        px: f64,
        py: f64,
        search_radius_m: f64,
    ) -> Option<AABB<[f64; 2]>> {
        if search_radius_m.is_infinite() {
            return Some(AABB::from_corners(
                [self.net_min_x, self.net_min_y],
                [self.net_max_x, self.net_max_y],
            ));
        }
        match self.coord_mode {
            CoordMode::PlanarMetres => {
                let pad = search_radius_m * (1.0 + 1.0e-12) + 1.0e-12;
                Some(AABB::from_corners(
                    [
                        (px - pad).clamp(f64::MIN, f64::MAX),
                        (py - pad).clamp(f64::MIN, f64::MAX),
                    ],
                    [
                        (px + pad).clamp(f64::MIN, f64::MAX),
                        (py + pad).clamp(f64::MIN, f64::MAX),
                    ],
                ))
            }
            CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => {
                let dlat_deg = (search_radius_m / WGS84_MEAN_RADIUS_M).to_degrees() * 1.02 + 1.0e-12;
                if py + dlat_deg < -90.0 || py - dlat_deg > 90.0 {
                    return None;
                }
                let lat_lo = (py - dlat_deg).max(-90.0);
                let lat_hi = (py + dlat_deg).min(90.0);
                let max_abs_lat = py.abs() + dlat_deg;
                let (lon_lo, lon_hi) = if max_abs_lat >= 85.0 {
                    (self.net_min_x, self.net_max_x)
                } else {
                    let cos_lat = max_abs_lat.to_radians().cos().max(0.05);
                    let dlon_deg = dlat_deg / cos_lat + 1.0e-12;
                    if dlon_deg >= 120.0 || (px - dlon_deg) < -180.0 || (px + dlon_deg) > 180.0 {
                        (self.net_min_x, self.net_max_x)
                    } else {
                        (px - dlon_deg, px + dlon_deg)
                    }
                };
                Some(AABB::from_corners([lon_lo, lat_lo], [lon_hi, lat_hi]))
            }
        }
    }
}

/// Gaussian emission log-likelihood $-\frac{1}{2} (d_\perp / \sigma_z)^2$.
#[inline]
pub fn emission_log_prob(dist_perp_m: f64, sigma_z_m: f64) -> f64 {
    let z = dist_perp_m / sigma_z_m;
    -0.5 * z * z
}

/// Exponential transition log-likelihood $-\frac{1}{\beta} |d_{\text{gc}} - d_{\text{net}}|$.
#[inline]
pub fn transition_log_prob(great_circle_step_m: f64, network_path_m: f64, beta_m: f64) -> f64 {
    -(1.0 / beta_m) * (great_circle_step_m - network_path_m).abs()
}

/// HMM map-matching hyperparameters in metric units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MapMatchConfig {
    /// GPS measurement noise standard deviation $\sigma_z$ in metres (`> 0`).
    pub sigma_z_m: f64,
    /// Exponential route-discrepancy scale $\beta$ in metres (`> 0`).
    pub beta_m: f64,
    /// Maximum perpendicular candidate distance in metres (`> 0`).
    pub search_radius_m: f64,
    /// Maximum candidate road segments retained per ping (`>= 1`).
    pub max_candidates: usize,
    /// Maximum network detour above great-circle step distance explored by Dijkstra (`>= 0`).
    pub max_detour_m: f64,
    /// Maximum settled nodes per single-source Dijkstra step (`>= 1`).
    pub max_settled_nodes: usize,
    /// Allowed backward projection jitter along the same directed edge in metres (`>= 0`).
    pub reverse_tolerance_m: f64,
}

impl Default for MapMatchConfig {
    fn default() -> Self {
        Self {
            sigma_z_m: 4.07,
            beta_m: 5.0,
            search_radius_m: 50.0,
            max_candidates: 8,
            max_detour_m: 500.0,
            max_settled_nodes: 128,
            reverse_tolerance_m: 0.0,
        }
    }
}

impl MapMatchConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.sigma_z_m.is_finite() || self.sigma_z_m <= 0.0 {
            return Err(MobilityError::new(
                ErrorCode::NonPositiveThreshold,
                "sigma_z_m must be finite and > 0",
            ));
        }
        if !self.beta_m.is_finite() || self.beta_m <= 0.0 {
            return Err(MobilityError::new(
                ErrorCode::NonPositiveThreshold,
                "beta_m must be finite and > 0",
            ));
        }
        if !self.search_radius_m.is_finite() || self.search_radius_m <= 0.0 {
            return Err(MobilityError::new(
                ErrorCode::NonPositiveThreshold,
                "search_radius_m must be finite and > 0",
            ));
        }
        if self.max_candidates == 0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "max_candidates must be >= 1",
            ));
        }
        if !self.max_detour_m.is_finite() || self.max_detour_m < 0.0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "max_detour_m must be finite and >= 0",
            ));
        }
        if self.max_settled_nodes == 0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "max_settled_nodes must be >= 1",
            ));
        }
        if !self.reverse_tolerance_m.is_finite() || self.reverse_tolerance_m < 0.0 {
            return Err(MobilityError::new(
                ErrorCode::InvalidParameter,
                "reverse_tolerance_m must be finite and >= 0",
            ));
        }
        Ok(())
    }
}

/// Batched Viterbi map-matching output aligned with `TrajectoryBuffer` CSR offsets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MapMatchResult {
    pub traj_offsets: Vec<i64>,
    pub matched_edge_ids: Vec<i64>,
    pub snapped_x: Vec<f64>,
    pub snapped_y: Vec<f64>,
    pub log_likelihood: Vec<f64>,
    pub broken_transitions: Vec<u32>,
}

impl MapMatchResult {
    /// Build a `TrajectoryBuffer` retaining matched pings (`matched_edge_ids[p] >= 0`) with snapped coordinates.
    pub fn to_matched_trajectory_buffer(&self, source: &TrajectoryBuffer) -> Result<TrajectoryBuffer> {
        if self.traj_offsets != source.traj_offsets() {
            return Err(MobilityError::new(
                ErrorCode::LengthMismatch,
                "MapMatchResult offsets do not match source TrajectoryBuffer",
            ));
        }
        let m = source.num_trajectories();
        let mut offsets = Vec::with_capacity(m + 1);
        offsets.push(0_i64);
        let mut sx = Vec::new();
        let mut sy = Vec::new();
        let mut st = Vec::new();
        let src_t = source.t_ns();

        for ti in 0..m {
            let start = self.traj_offsets[ti] as usize;
            let end = self.traj_offsets[ti + 1] as usize;
            for p in start..end {
                if self.matched_edge_ids[p] >= 0 {
                    sx.push(self.snapped_x[p]);
                    sy.push(self.snapped_y[p]);
                    st.push(src_t[p]);
                }
            }
            offsets.push(sx.len() as i64);
        }
        TrajectoryBuffer::new(
            offsets,
            sx,
            sy,
            st,
            Some(source.traj_ids().to_vec()),
            source.coord_mode(),
        )
    }
}

struct SingleTrajMatch {
    edge_ids: Vec<i64>,
    snapped_x: Vec<f64>,
    snapped_y: Vec<f64>,
    log_likelihood: f64,
    broken_transitions: u32,
}

#[allow(clippy::too_many_arguments)]
fn commit_viterbi_subchain(
    sub_start: usize,
    sub_end_incl: usize,
    k: usize,
    candidates: &[Vec<CandidateMatch>],
    dp_last: &[f64],
    backptr: &[i32],
    out_edges: &mut [i64],
    out_sx: &mut [f64],
    out_sy: &mut [f64],
) -> f64 {
    let last_cands = &candidates[sub_end_incl];
    let mut best_j = 0_usize;
    let mut best_score = f64::NEG_INFINITY;
    for (j, &score) in dp_last.iter().take(last_cands.len()).enumerate() {
        if score > best_score {
            best_score = score;
            best_j = j;
        }
    }
    let mut cur_j = best_j;
    for t in (sub_start..=sub_end_incl).rev() {
        let c = &candidates[t][cur_j];
        out_edges[t] = c.edge_id as i64;
        out_sx[t] = c.snapped_x;
        out_sy[t] = c.snapped_y;
        if t > sub_start {
            let prev = backptr[t * k + cur_j];
            cur_j = if prev >= 0 { prev as usize } else { 0 };
        }
    }
    best_score
}

fn match_single_trajectory<F>(
    slice: TrajectorySlice<'_>,
    network: &RoadNetworkCsr,
    config: &MapMatchConfig,
    scratch: &mut DijkstraScratch,
    mut find_cands: F,
) -> SingleTrajMatch
where
    F: FnMut(f64, f64) -> Vec<CandidateMatch>,
{
    let n = slice.len();
    if n == 0 {
        return SingleTrajMatch {
            edge_ids: Vec::new(),
            snapped_x: Vec::new(),
            snapped_y: Vec::new(),
            log_likelihood: 0.0,
            broken_transitions: 0,
        };
    }

    let k = config.max_candidates;
    let mode = network.coord_mode();
    let candidates: Vec<Vec<CandidateMatch>> =
        (0..n).map(|t| find_cands(slice.x[t], slice.y[t])).collect();

    let mut out_edges = vec![UNMATCHED_EDGE_ID; n];
    let mut out_sx = vec![f64::NAN; n];
    let mut out_sy = vec![f64::NAN; n];
    let mut backptr = vec![-1_i32; n * k];
    let mut dp_prev = vec![f64::NEG_INFINITY; k];
    let mut dp_curr = vec![f64::NEG_INFINITY; k];

    let mut has_active = false;
    let mut ever_matched = false;
    let mut sub_start = 0_usize;
    let mut total_ll = 0.0_f64;
    let mut broken_transitions = 0_u32;

    let mut unique_sources: Vec<u32> = Vec::with_capacity(k);
    let mut unique_targets: Vec<u32> = Vec::with_capacity(k);
    // Pairwise routed distances `route_table[src_slot * unique_targets.len() + dst_slot]`.
    let mut route_table: Vec<f64> = Vec::with_capacity(k * k);

    for t in 0..n {
        let cands_t = &candidates[t];
        if cands_t.is_empty() {
            if has_active {
                total_ll += commit_viterbi_subchain(
                    sub_start,
                    t - 1,
                    k,
                    &candidates,
                    &dp_prev,
                    &backptr,
                    &mut out_edges,
                    &mut out_sx,
                    &mut out_sy,
                );
                has_active = false;
            }
            continue;
        }

        if !has_active {
            if ever_matched {
                broken_transitions += 1;
            }
            for (j, c) in cands_t.iter().enumerate() {
                dp_prev[j] = c.log_emission;
                backptr[t * k + j] = -1;
            }
            for slot in dp_prev.iter_mut().skip(cands_t.len()) {
                *slot = f64::NEG_INFINITY;
            }
            sub_start = t;
            has_active = true;
            ever_matched = true;
            continue;
        }

        let cands_prev = &candidates[t - 1];
        let gc_step_m = distance_m(mode, slice.x[t - 1], slice.y[t - 1], slice.x[t], slice.y[t]);
        let max_path_m = gc_step_m + config.max_detour_m;

        // Collect unique outgoing nodes `v_prev` (for reachable `dp_prev[i]`) and incoming nodes `u_curr`.
        unique_sources.clear();
        for (i, c_prev) in cands_prev.iter().enumerate() {
            if dp_prev[i].is_finite() {
                let v_prev = network.edge_target[c_prev.edge_id as usize];
                if !unique_sources.contains(&v_prev) {
                    unique_sources.push(v_prev);
                }
            }
        }
        unique_targets.clear();
        for c_curr in cands_t {
            let u_curr = network.edge_source[c_curr.edge_id as usize];
            if !unique_targets.contains(&u_curr) {
                unique_targets.push(u_curr);
            }
        }

        route_table.clear();
        route_table.resize(unique_sources.len() * unique_targets.len(), f64::INFINITY);
        for (si, &src_node) in unique_sources.iter().enumerate() {
            network.dijkstra_multi_target(
                scratch,
                src_node,
                &unique_targets,
                max_path_m,
                config.max_settled_nodes,
            );
            for (di, &dst_node) in unique_targets.iter().enumerate() {
                route_table[si * unique_targets.len() + di] =
                    scratch.get_settled_dist(dst_node as usize);
            }
        }

        let mut any_reachable = false;
        for (j, c_curr) in cands_t.iter().enumerate() {
            let e_curr = c_curr.edge_id as usize;
            let u_curr = network.edge_source[e_curr];
            let dst_idx = unique_targets.iter().position(|&u| u == u_curr).unwrap();

            let mut best_score = f64::NEG_INFINITY;
            let mut best_prev = -1_i32;

            for (i, c_prev) in cands_prev.iter().enumerate() {
                let prev_ll = dp_prev[i];
                if !prev_ll.is_finite() {
                    continue;
                }
                let e_prev = c_prev.edge_id as usize;
                let net_dist_m = if e_prev == e_curr && c_curr.offset_m >= c_prev.offset_m {
                    c_curr.offset_m - c_prev.offset_m
                } else if e_prev == e_curr
                    && (c_prev.offset_m - c_curr.offset_m) <= config.reverse_tolerance_m
                {
                    0.0
                } else {
                    let v_prev = network.edge_target[e_prev];
                    let src_idx = unique_sources.iter().position(|&v| v == v_prev).unwrap();
                    let node_route = route_table[src_idx * unique_targets.len() + dst_idx];
                    if !node_route.is_finite() {
                        continue;
                    }
                    let rem_prev = (network.edge_length_m[e_prev] - c_prev.offset_m).max(0.0);
                    rem_prev + node_route + c_curr.offset_m
                };

                if net_dist_m > max_path_m {
                    continue;
                }
                let score = prev_ll
                    + transition_log_prob(gc_step_m, net_dist_m, config.beta_m)
                    + c_curr.log_emission;
                if score > best_score {
                    best_score = score;
                    best_prev = i as i32;
                }
            }

            dp_curr[j] = best_score;
            backptr[t * k + j] = best_prev;
            if best_score.is_finite() {
                any_reachable = true;
            }
        }
        for slot in dp_curr.iter_mut().skip(cands_t.len()) {
            *slot = f64::NEG_INFINITY;
        }

        if any_reachable {
            std::mem::swap(&mut dp_prev, &mut dp_curr);
        } else {
            // Broken transition: commit `sub_start..=t - 1` and re-initialize trellis at `t`.
            total_ll += commit_viterbi_subchain(
                sub_start,
                t - 1,
                k,
                &candidates,
                &dp_prev,
                &backptr,
                &mut out_edges,
                &mut out_sx,
                &mut out_sy,
            );
            broken_transitions += 1;
            for (j, c) in cands_t.iter().enumerate() {
                dp_prev[j] = c.log_emission;
                backptr[t * k + j] = -1;
            }
            for slot in dp_prev.iter_mut().skip(cands_t.len()) {
                *slot = f64::NEG_INFINITY;
            }
            sub_start = t;
        }
    }

    if has_active {
        total_ll += commit_viterbi_subchain(
            sub_start,
            n - 1,
            k,
            &candidates,
            &dp_prev,
            &backptr,
            &mut out_edges,
            &mut out_sx,
            &mut out_sy,
        );
    }

    SingleTrajMatch {
        edge_ids: out_edges,
        snapped_x: out_sx,
        snapped_y: out_sy,
        log_likelihood: if ever_matched { total_ll } else { f64::NEG_INFINITY },
        broken_transitions,
    }
}

pub(crate) fn map_match_with_worker_scratch<S, InitFn, CandFn>(
    buf: &TrajectoryBuffer,
    network: &RoadNetworkCsr,
    config: &MapMatchConfig,
    init_scratch: InitFn,
    find_cands: CandFn,
) -> Result<MapMatchResult>
where
    InitFn: Fn() -> S + Sync + Send,
    CandFn: Fn(&mut S, f64, f64) -> Vec<CandidateMatch> + Sync + Send,
{
    config.validate()?;
    if buf.coord_mode() != network.coord_mode() {
        return Err(MobilityError::new(
            ErrorCode::InvalidParameter,
            "TrajectoryBuffer and RoadNetworkCsr must share the same CoordMode",
        ));
    }

    let m = buf.num_trajectories();
    let per_traj: Vec<SingleTrajMatch> = (0..m)
        .into_par_iter()
        .map_init(
            || (DijkstraScratch::new(network.num_nodes()), init_scratch()),
            |(dijkstra_scratch, cand_scratch), ti| {
                match_single_trajectory(
                    buf.trajectory(ti),
                    network,
                    config,
                    dijkstra_scratch,
                    |px, py| find_cands(cand_scratch, px, py),
                )
            },
        )
        .collect();

    let n = buf.num_points();
    let mut matched_edge_ids = Vec::with_capacity(n);
    let mut snapped_x = Vec::with_capacity(n);
    let mut snapped_y = Vec::with_capacity(n);
    let mut log_likelihood = Vec::with_capacity(m);
    let mut broken_transitions = Vec::with_capacity(m);

    for item in per_traj {
        matched_edge_ids.extend_from_slice(&item.edge_ids);
        snapped_x.extend_from_slice(&item.snapped_x);
        snapped_y.extend_from_slice(&item.snapped_y);
        log_likelihood.push(item.log_likelihood);
        broken_transitions.push(item.broken_transitions);
    }

    Ok(MapMatchResult {
        traj_offsets: buf.traj_offsets().to_vec(),
        matched_edge_ids,
        snapped_x,
        snapped_y,
        log_likelihood,
        broken_transitions,
    })
}

/// Map-match all trajectories in `buf` onto `network` in parallel using log-domain Viterbi decoding.
pub fn map_match_trajectories(
    buf: &TrajectoryBuffer,
    network: &RoadNetworkCsr,
    config: &MapMatchConfig,
) -> Result<MapMatchResult> {
    map_match_with_worker_scratch(
        buf,
        network,
        config,
        || (),
        |_, px, py| {
            network.find_candidates(
                px,
                py,
                config.max_candidates,
                config.search_radius_m,
                config.sigma_z_m,
            )
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RefusalClass;

    /// Build a planar `rows x cols` Manhattan grid with spacing `block_m` and bidirectional edges.
    fn build_manhattan_grid(rows: usize, cols: usize, block_m: f64) -> RoadNetworkCsr {
        let node_id = |r: usize, c: usize| -> u32 { (r * cols + c) as u32 };
        let mut edges = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                let u = node_id(r, c);
                let ux = c as f64 * block_m;
                let uy = r as f64 * block_m;
                if c + 1 < cols {
                    let v = node_id(r, c + 1);
                    let vx = (c + 1) as f64 * block_m;
                    edges.push(RoadEdge::from_coords(CoordMode::PlanarMetres, u, v, ux, uy, vx, uy));
                    edges.push(RoadEdge::from_coords(CoordMode::PlanarMetres, v, u, vx, uy, ux, uy));
                }
                if r + 1 < rows {
                    let v = node_id(r + 1, c);
                    let vy = (r + 1) as f64 * block_m;
                    edges.push(RoadEdge::from_coords(CoordMode::PlanarMetres, u, v, ux, uy, ux, vy));
                    edges.push(RoadEdge::from_coords(CoordMode::PlanarMetres, v, u, ux, vy, ux, uy));
                }
            }
        }
        RoadNetworkCsr::new(rows * cols, edges, CoordMode::PlanarMetres).unwrap()
    }

    fn find_directed_edge(net: &RoadNetworkCsr, src: u32, dst: u32) -> i64 {
        for eid in 0..net.num_edges() {
            if net.edge_source()[eid] == src && net.edge_target()[eid] == dst {
                return eid as i64;
            }
        }
        panic!("missing directed edge {src} -> {dst}");
    }

    #[test]
    fn route_distance_respects_directed_weights_and_cutoff() {
        let net = build_manhattan_grid(4, 4, 100.0);
        // Node (0,0)=0 to Node (2,3)=11 requires 2 north + 3 east blocks = 500 m.
        let d = net.route_distance_m(0, 11, 600.0).unwrap();
        assert!((d - 500.0).abs() < 1e-12);
        assert!(net.route_distance_m(0, 11, 450.0).is_none());
        assert_eq!(net.route_distance_m(5, 5, 10.0), Some(0.0));
    }

    #[test]
    fn manhattan_grid_viterbi_snaps_noisy_trace_past_intersections_and_parallel_streets() {
        // 5x5 grid with 60 m blocks (parallel streets only 60 m apart).
        let cols = 5_usize;
        let block = 60.0_f64;
        let net = build_manhattan_grid(5, cols, block);
        let nid = |r: usize, c: usize| -> u32 { (r * cols + c) as u32 };

        // True route:
        // 1) East on row 1 (`y = 60`): (1,0)->(1,1) [e_a], (1,1)->(1,2) [e_b]
        // 2) Turn North on col 2 (`x = 120`): (1,2)->(2,2) [e_c], (2,2)->(3,2) [e_d]
        // 3) Turn East on row 3 (`y = 180`): (3,2)->(3,3) [e_e]
        let e_a = find_directed_edge(&net, nid(1, 0), nid(1, 1));
        let e_b = find_directed_edge(&net, nid(1, 1), nid(1, 2));
        let e_c = find_directed_edge(&net, nid(1, 2), nid(2, 2));
        let e_d = find_directed_edge(&net, nid(2, 2), nid(3, 2));
        let e_e = find_directed_edge(&net, nid(3, 2), nid(3, 3));

        // Notice ping 2 at (61.0, 68.0) is near intersection (60, 60) with +8m northward noise, making the
        // cross-street x=60 (1m away!) closer in pure Euclidean emission than y=60 (8m away!).
        // HMM transition probabilities must reject jumping onto x=60 and back, keeping ping 2 on `e_b`!
        let raw_pts: &[(f64, f64, i64)] = &[
            (12.0, 63.5, e_a),
            (42.0, 56.0, e_a),
            (61.0, 68.0, e_b),
            (95.0, 57.5, e_b),
            (123.5, 78.0, e_c),
            (116.5, 108.0, e_c),
            (122.0, 138.0, e_d),
            (117.0, 168.0, e_d),
            (142.0, 184.0, e_e),
            (170.0, 176.5, e_e),
        ];

        let x: Vec<f64> = raw_pts.iter().map(|p| p.0).collect();
        let y: Vec<f64> = raw_pts.iter().map(|p| p.1).collect();
        let expected_edges: Vec<i64> = raw_pts.iter().map(|p| p.2).collect();
        let t_ns: Vec<i64> = (0..raw_pts.len() as i64).map(|i| i * 3_000_000_000).collect();

        let buf = TrajectoryBuffer::new(
            vec![0, raw_pts.len() as i64],
            x,
            y,
            t_ns,
            Some(vec![7]),
            CoordMode::PlanarMetres,
        )
        .unwrap();

        let cfg = MapMatchConfig {
            sigma_z_m: 6.0,
            beta_m: 5.0,
            search_radius_m: 70.0, // reaches parallel streets 60 m away!
            max_candidates: 10,
            max_detour_m: 300.0,
            max_settled_nodes: 128,
            reverse_tolerance_m: 0.0,
        };

        let res = map_match_trajectories(&buf, &net, &cfg).unwrap();
        assert_eq!(res.matched_edge_ids, expected_edges);
        assert_eq!(res.broken_transitions, vec![0]);
        assert!(res.log_likelihood[0].is_finite());

        // Verify snapped coordinates lie strictly on road centerlines.
        for &sy in &res.snapped_y[0..4] {
            assert!((sy - 60.0).abs() < 1e-12);
        }
        for &sx in &res.snapped_x[4..8] {
            assert!((sx - 120.0).abs() < 1e-12);
        }
        for &sy in &res.snapped_y[8..10] {
            assert!((sy - 180.0).abs() < 1e-12);
        }
    }

    #[test]
    fn broken_transitions_and_unmatched_outliers_recover_without_corrupting_subchains() {
        // Two disconnected East-bound segments separated across an unbridged gap:
        // Edge 0: (0, 0) -> (100, 0) (nodes 0 -> 1)
        // Edge 1: (0, 500) -> (100, 500) (nodes 2 -> 3)
        let edges = vec![
            RoadEdge::from_coords(CoordMode::PlanarMetres, 0, 1, 0.0, 0.0, 100.0, 0.0),
            RoadEdge::from_coords(CoordMode::PlanarMetres, 2, 3, 0.0, 500.0, 100.0, 500.0),
        ];
        let net = RoadNetworkCsr::new(4, edges, CoordMode::PlanarMetres).unwrap();

        // Traj 0: empty
        // Traj 1: 2 pings on Edge 0 -> 1 outlier at (50, 250) -> 2 pings on Edge 1 -> jump directly back to Edge 0
        let buf = TrajectoryBuffer::new(
            vec![0, 0, 7],
            vec![10.0, 60.0, 50.0, 15.0, 75.0, 20.0, 80.0],
            vec![1.0, -1.0, 250.0, 501.0, 499.0, 0.5, -0.5],
            vec![0, 1, 2, 3, 4, 5, 6],
            Some(vec![100, 200]),
            CoordMode::PlanarMetres,
        )
        .unwrap();

        let cfg = MapMatchConfig {
            sigma_z_m: 4.0,
            beta_m: 5.0,
            search_radius_m: 30.0,
            max_candidates: 4,
            max_detour_m: 200.0,
            max_settled_nodes: 64,
            reverse_tolerance_m: 0.0,
        };
        let res = map_match_trajectories(&buf, &net, &cfg).unwrap();

        assert_eq!(res.log_likelihood[0], 0.0);
        assert_eq!(res.broken_transitions[0], 0);

        assert_eq!(res.matched_edge_ids, vec![0, 0, UNMATCHED_EDGE_ID, 1, 1, 0, 0]);
        assert!(res.snapped_x[2].is_nan() && res.snapped_y[2].is_nan());
        // Break 1: resume after outlier at index 3; Break 2: disconnected jump from Edge 1 to Edge 0 at index 5.
        assert_eq!(res.broken_transitions[1], 2);
        assert!(res.log_likelihood[1].is_finite());

        let matched_buf = res.to_matched_trajectory_buffer(&buf).unwrap();
        assert_eq!(matched_buf.traj_offsets(), &[0, 0, 6]);
        assert_eq!(matched_buf.traj_ids(), &[100, 200]);
    }

    #[test]
    fn geodetic_wgs84_map_matching_and_refusal_validation() {
        // Simple 2-segment East-then-North corner in Midtown Manhattan (WGS 84 degrees).
        let (lon0, lat0) = (-73.9850, 40.7500);
        let (lon1, lat1) = (-73.9830, 40.7500);
        let (lon2, lat2) = (-73.9830, 40.7520);
        let edges = vec![
            RoadEdge::from_coords(CoordMode::Wgs84Sphere, 0, 1, lon0, lat0, lon1, lat1),
            RoadEdge::from_coords(CoordMode::Wgs84Sphere, 1, 0, lon1, lat1, lon0, lat0),
            RoadEdge::from_coords(CoordMode::Wgs84Sphere, 1, 2, lon1, lat1, lon2, lat2),
            RoadEdge::from_coords(CoordMode::Wgs84Sphere, 2, 1, lon2, lat2, lon1, lat1),
        ];
        let net = RoadNetworkCsr::new(3, edges, CoordMode::Wgs84Sphere).unwrap();

        let buf = TrajectoryBuffer::new(
            vec![0, 4],
            vec![-73.9845, -73.9834, -73.98298, -73.98302],
            vec![40.75003, 40.74997, 40.7507, 40.7516],
            vec![0, 5_000_000_000, 10_000_000_000, 15_000_000_000],
            None,
            CoordMode::Wgs84Sphere,
        )
        .unwrap();

        let res = map_match_trajectories(&buf, &net, &MapMatchConfig::default()).unwrap();
        assert_eq!(res.matched_edge_ids, vec![0, 0, 2, 2]);
        assert!((res.snapped_y[0] - lat0).abs() < 1e-6);
        assert!((res.snapped_x[3] - lon1).abs() < 1e-6);

        // Mode mismatch returns `ErrorCode::InvalidParameter`.
        let planar_buf = TrajectoryBuffer::new(
            vec![0, 1],
            vec![0.0],
            vec![0.0],
            vec![0],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap();
        let err = map_match_trajectories(&planar_buf, &net, &MapMatchConfig::default()).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidParameter);
        assert_eq!(err.refusal_class, RefusalClass::InvalidInput);

        // Non-positive `sigma_z_m` returns `ErrorCode::NonPositiveThreshold`.
        let bad_cfg = MapMatchConfig {
            sigma_z_m: 0.0,
            ..MapMatchConfig::default()
        };
        let err = map_match_trajectories(&buf, &net, &bad_cfg).unwrap_err();
        assert_eq!(err.code, ErrorCode::NonPositiveThreshold);
    }

    #[test]
    fn max_settled_nodes_ignores_unsettled_tentative_frontier_distances() {
        let edges = vec![
            RoadEdge { source: 0, target: 1, x1: 0.0, y1: 0.0, x2: 50.0, y2: 0.0, length_m: 50.0 },
            RoadEdge { source: 1, target: 2, x1: 50.0, y1: 0.0, x2: 60.0, y2: 10.0, length_m: 10.0 },
            RoadEdge { source: 1, target: 3, x1: 50.0, y1: 0.0, x2: 80.0, y2: 0.0, length_m: 30.0 },
            RoadEdge { source: 2, target: 3, x1: 60.0, y1: 10.0, x2: 80.0, y2: 0.0, length_m: 5.0 },
            RoadEdge { source: 3, target: 4, x1: 80.0, y1: 0.0, x2: 130.0, y2: 0.0, length_m: 50.0 },
        ];
        let net = RoadNetworkCsr::new(5, edges, CoordMode::PlanarMetres).unwrap();
        assert_eq!(net.route_distance_bounded_m(1, 3, 500.0, 2), None);
        assert_eq!(net.route_distance_bounded_m(1, 3, 500.0, 3), Some(15.0));

        let buf = TrajectoryBuffer::new(
            vec![0, 2],
            vec![25.0, 105.0],
            vec![0.0, 0.0],
            vec![0, 5_000_000_000],
            None,
            CoordMode::PlanarMetres,
        )
        .unwrap();
        let cfg_trunc = MapMatchConfig {
            search_radius_m: 10.0,
            max_settled_nodes: 2,
            ..MapMatchConfig::default()
        };
        let res = map_match_trajectories(&buf, &net, &cfg_trunc).unwrap();
        assert_eq!(res.broken_transitions, vec![1]);
    }

    #[test]
    fn rtree_candidates_match_brute_force_and_parallel_edges_route_optimally() {
        let brute_force_candidates =
            |net: &RoadNetworkCsr, px: f64, py: f64, k: usize, radius: f64, sigma: f64| {
                let mut all: Vec<CandidateMatch> = (0..net.num_edges())
                    .map(|eid| net.project_point_to_edge(eid, px, py, sigma))
                    .filter(|c| c.dist_perp_m <= radius)
                    .collect();
                all.sort_by(|a, b| {
                    a.dist_perp_m
                        .total_cmp(&b.dist_perp_m)
                        .then_with(|| a.edge_id.cmp(&b.edge_id))
                });
                all.truncate(k);
                all
            };

        let planar = build_manhattan_grid(6, 6, 50.0);
        for &(px, py, r, k) in &[
            (100.0, 100.0, 60.0, 4),
            (125.0, 75.0, 30.0, 8),
            (-20.0, 20.0, 40.0, 2),
            (100.0, 100.0, f64::INFINITY, 6),
        ] {
            let got = planar.find_candidates(px, py, k, r, 4.0);
            let exp = brute_force_candidates(&planar, px, py, k, r, 4.0);
            assert_eq!(got, exp);
        }

        // Polar and antimeridian geodetic edges.
        let geo_edges = vec![
            RoadEdge::from_coords(CoordMode::Wgs84Ellipsoid, 0, 1, 179.998, 86.0, 179.999, 86.001),
            RoadEdge::from_coords(CoordMode::Wgs84Ellipsoid, 1, 2, -179.999, 86.0, -179.998, 86.001),
            RoadEdge::from_coords(CoordMode::Wgs84Ellipsoid, 0, 2, 179.998, -16.8, 179.999, -16.801),
        ];
        let geo_net = RoadNetworkCsr::new(3, geo_edges, CoordMode::Wgs84Ellipsoid).unwrap();
        for &(px, py, r) in &[
            (179.9985, 86.0005, 250.0),
            (-179.9985, 86.0005, 250.0),
            (179.9985, -16.8005, 250.0),
            (179.9985, 89.5, 250.0),
        ] {
            let got = geo_net.find_candidates(px, py, 4, r, 5.0);
            let exp = brute_force_candidates(&geo_net, px, py, 4, r, 5.0);
            assert_eq!(got, exp);
        }

        // Parallel directed edges between the same endpoints must route along the shorter edge.
        let par_edges = vec![
            RoadEdge { source: 0, target: 1, x1: 0.0, y1: 0.0, x2: 100.0, y2: 0.0, length_m: 120.0 },
            RoadEdge { source: 0, target: 1, x1: 0.0, y1: 0.0, x2: 100.0, y2: 0.0, length_m: 85.0 },
        ];
        let par_net = RoadNetworkCsr::new(2, par_edges, CoordMode::PlanarMetres).unwrap();
        assert_eq!(par_net.route_distance_m(0, 1, 200.0), Some(85.0));
        assert_eq!(par_net, par_net.clone());
    }
}
