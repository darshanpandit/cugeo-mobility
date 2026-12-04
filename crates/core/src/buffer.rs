// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Segmented CSR container for variable-length trajectories.
//!
//! Layout contract:
//! - `traj_offsets` has length `M + 1`, with `traj_offsets[0] == 0`, monotonic non-decreasing,
//!   and `traj_offsets[M] == N`. Empty trajectories (`traj_offsets[i] == traj_offsets[i + 1]`) are valid.
//! - `x`, `y`, and `t_ns` each have length `N`.
//! - Coordinates are finite `f64`. In geographic modes, latitude is in `[-90, 90]`.
//! - Within every trajectory, `t_ns` (`i64` epoch nanoseconds) is non-decreasing.

use crate::error::{ErrorCode, MobilityError, Result};
use crate::geodesy::CoordMode;
use serde::{Deserialize, Serialize};

/// Owned segmented CSR buffer holding `num_trajectories()` tracks across `num_points()` pings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryBuffer {
    traj_offsets: Vec<i64>,
    x: Vec<f64>,
    y: Vec<f64>,
    t_ns: Vec<i64>,
    traj_ids: Vec<i64>,
    coord_mode: CoordMode,
}

/// Borrowed slice view of a single trajectory inside `TrajectoryBuffer`.
#[derive(Debug, Clone, Copy)]
pub struct TrajectorySlice<'a> {
    pub traj_id: i64,
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub t_ns: &'a [i64],
}

impl<'a> TrajectorySlice<'a> {
    #[inline]
    pub fn len(&self) -> usize {
        self.x.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }
}

impl TrajectoryBuffer {
    /// Validate CSR offsets, coordinate finiteness/domain, and per-trajectory timestamp monotonicity.
    pub fn new(
        traj_offsets: Vec<i64>,
        x: Vec<f64>,
        y: Vec<f64>,
        t_ns: Vec<i64>,
        traj_ids: Option<Vec<i64>>,
        coord_mode: CoordMode,
    ) -> Result<Self> {
        if traj_offsets.is_empty() {
            return Err(MobilityError::new(
                ErrorCode::EmptyOffsets,
                "traj_offsets must contain at least [0]",
            ));
        }
        if traj_offsets[0] != 0 {
            return Err(MobilityError::new(
                ErrorCode::NonMonotonicOffsets,
                "traj_offsets[0] must equal 0",
            ));
        }
        for w in traj_offsets.windows(2) {
            if w[1] < w[0] {
                return Err(MobilityError::new(
                    ErrorCode::NonMonotonicOffsets,
                    "traj_offsets must be monotonically non-decreasing",
                ));
            }
        }
        let n = *traj_offsets.last().unwrap() as usize;
        if x.len() != n || y.len() != n || t_ns.len() != n {
            return Err(MobilityError::new(
                ErrorCode::LengthMismatch,
                format!(
                    "point arrays ({}, {}, {}) must match final offset {}",
                    x.len(),
                    y.len(),
                    t_ns.len(),
                    n
                ),
            ));
        }
        let m = traj_offsets.len() - 1;
        let ids = match traj_ids {
            Some(v) => {
                if v.len() != m {
                    return Err(MobilityError::new(
                        ErrorCode::LengthMismatch,
                        format!("traj_ids length {} must match trajectory count {}", v.len(), m),
                    ));
                }
                v
            }
            None => (0..m as i64).collect(),
        };

        let check_lat = matches!(coord_mode, CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid);
        for i in 0..n {
            if !x[i].is_finite() || !y[i].is_finite() {
                return Err(MobilityError::new(
                    ErrorCode::NonFiniteCoordinate,
                    format!("non-finite coordinate at point index {i}"),
                ));
            }
            if check_lat && !(-90.0..=90.0).contains(&y[i]) {
                return Err(MobilityError::new(
                    ErrorCode::OutOfDomainGeodetic,
                    format!("latitude {} outside [-90, 90] at index {i}", y[i]),
                ));
            }
        }

        for traj_idx in 0..m {
            let start = traj_offsets[traj_idx] as usize;
            let end = traj_offsets[traj_idx + 1] as usize;
            for p in (start + 1)..end {
                if t_ns[p] < t_ns[p - 1] {
                    return Err(MobilityError::new(
                        ErrorCode::DecreasingTimestamp,
                        format!(
                            "decreasing timestamp in trajectory {traj_idx} at point {p}: {} < {}",
                            t_ns[p],
                            t_ns[p - 1]
                        ),
                    ));
                }
            }
        }

        Ok(Self {
            traj_offsets,
            x,
            y,
            t_ns,
            traj_ids: ids,
            coord_mode,
        })
    }

    /// Build a `TrajectoryBuffer` from unsorted or grouped `(traj_id, x, y, t_ns)` columns by sorting on `(traj_id, t_ns)`.
    pub fn from_unsorted_rows(
        row_traj_ids: &[i64],
        x: &[f64],
        y: &[f64],
        t_ns: &[i64],
        coord_mode: CoordMode,
    ) -> Result<Self> {
        let n = row_traj_ids.len();
        if x.len() != n || y.len() != n || t_ns.len() != n {
            return Err(MobilityError::new(
                ErrorCode::LengthMismatch,
                "row_traj_ids, x, y, and t_ns must have identical length",
            ));
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&idx| (row_traj_ids[idx], t_ns[idx]));

        let mut offsets = Vec::new();
        offsets.push(0_i64);
        let mut traj_ids = Vec::new();
        let mut sx = Vec::with_capacity(n);
        let mut sy = Vec::with_capacity(n);
        let mut st = Vec::with_capacity(n);

        for (pos, &idx) in order.iter().enumerate() {
            let tid = row_traj_ids[idx];
            if pos == 0 {
                traj_ids.push(tid);
            } else if tid != *traj_ids.last().unwrap() {
                offsets.push(pos as i64);
                traj_ids.push(tid);
            }
            sx.push(x[idx]);
            sy.push(y[idx]);
            st.push(t_ns[idx]);
        }
        if n > 0 {
            offsets.push(n as i64);
        }
        Self::new(offsets, sx, sy, st, Some(traj_ids), coord_mode)
    }

    #[inline]
    pub fn num_trajectories(&self) -> usize {
        self.traj_offsets.len() - 1
    }

    #[inline]
    pub fn num_points(&self) -> usize {
        self.x.len()
    }

    #[inline]
    pub fn coord_mode(&self) -> CoordMode {
        self.coord_mode
    }

    #[inline]
    pub fn traj_offsets(&self) -> &[i64] {
        &self.traj_offsets
    }

    #[inline]
    pub fn x(&self) -> &[f64] {
        &self.x
    }

    #[inline]
    pub fn y(&self) -> &[f64] {
        &self.y
    }

    #[inline]
    pub fn t_ns(&self) -> &[i64] {
        &self.t_ns
    }

    #[inline]
    pub fn traj_ids(&self) -> &[i64] {
        &self.traj_ids
    }

    #[inline]
    pub fn trajectory(&self, idx: usize) -> TrajectorySlice<'_> {
        let start = self.traj_offsets[idx] as usize;
        let end = self.traj_offsets[idx + 1] as usize;
        TrajectorySlice {
            traj_id: self.traj_ids[idx],
            x: &self.x[start..end],
            y: &self.y[start..end],
            t_ns: &self.t_ns[start..end],
        }
    }
}
