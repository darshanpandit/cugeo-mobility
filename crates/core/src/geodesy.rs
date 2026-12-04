// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Geodetic and planar metric primitives in binary64.
//!
//! Units: degrees for geographic longitude/latitude, metres for distances,
//! degrees in `[0, 360)` clockwise from true north (geodetic) or planar +Y for bearing.

use serde::{Deserialize, Serialize};

/// WGS 84 authalic/mean Earth radius in metres matching PostGIS `ST_DistanceSphere` and `scikit-mobility`.
pub const WGS84_MEAN_RADIUS_M: f64 = 6_371_008.8;
pub const WGS84_SEMI_MAJOR_M: f64 = 6_378_137.0;
pub const WGS84_FLATTENING: f64 = 1.0 / 298.257_223_563;

/// Coordinate interpretation mode for `TrajectoryBuffer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CoordMode {
    /// Planar metric `(x, y)` in metres.
    PlanarMetres,
    /// Geographic `(lon_deg, lat_deg)` on WGS 84 mean sphere (`R = 6_371_008.8 m`).
    Wgs84Sphere,
    /// Geographic `(lon_deg, lat_deg)` on WGS 84 ellipsoid via Vincenty/Bowring iteration.
    Wgs84Ellipsoid,
}

/// Great-circle distance in metres on WGS 84 mean sphere; stable for antipodal and sub-millimetre separations.
#[inline]
pub fn haversine_m(lon1_deg: f64, lat1_deg: f64, lon2_deg: f64, lat2_deg: f64) -> f64 {
    let dlat = (lat2_deg - lat1_deg).to_radians();
    let dlon = (lon2_deg - lon1_deg).to_radians();
    let lat1 = lat1_deg.to_radians();
    let lat2 = lat2_deg.to_radians();
    let sin_dlat = (0.5 * dlat).sin();
    let sin_dlon = (0.5 * dlon).sin();
    let a = (sin_dlat * sin_dlat + lat1.cos() * lat2.cos() * sin_dlon * sin_dlon).clamp(0.0, 1.0);
    2.0 * WGS84_MEAN_RADIUS_M * a.sqrt().asin()
}

/// Geodesic distance in metres on the WGS 84 ellipsoid; falls back to `haversine_m` on near-antipodal non-convergence.
#[inline]
pub fn vincenty_wgs84_m(lon1_deg: f64, lat1_deg: f64, lon2_deg: f64, lat2_deg: f64) -> f64 {
    if lon1_deg == lon2_deg && lat1_deg == lat2_deg {
        return 0.0;
    }
    let a = WGS84_SEMI_MAJOR_M;
    let f = WGS84_FLATTENING;
    let b = (1.0 - f) * a;

    let u1 = ((1.0 - f) * lat1_deg.to_radians().tan()).atan();
    let u2 = ((1.0 - f) * lat2_deg.to_radians().tan()).atan();
    let (sin_u1, cos_u1) = u1.sin_cos();
    let (sin_u2, cos_u2) = u2.sin_cos();
    let l = (lon2_deg - lon1_deg).to_radians();

    let mut lambda = l;
    for _ in 0..64 {
        let (sin_lam, cos_lam) = lambda.sin_cos();
        let t1 = cos_u2 * sin_lam;
        let t2 = cos_u1 * sin_u2 - sin_u1 * cos_u2 * cos_lam;
        let sin_sigma = (t1 * t1 + t2 * t2).sqrt();
        if sin_sigma == 0.0 {
            return 0.0;
        }
        let cos_sigma = sin_u1 * sin_u2 + cos_u1 * cos_u2 * cos_lam;
        let sigma = sin_sigma.atan2(cos_sigma);
        let sin_alpha = cos_u1 * cos_u2 * sin_lam / sin_sigma;
        let cos2_alpha = 1.0 - sin_alpha * sin_alpha;
        let cos_2sigma_m = if cos2_alpha.abs() < 1e-15 {
            0.0
        } else {
            cos_sigma - 2.0 * sin_u1 * sin_u2 / cos2_alpha
        };
        let c = (f / 16.0) * cos2_alpha * (4.0 + f * (4.0 - 3.0 * cos2_alpha));
        let prev = lambda;
        lambda = l
            + (1.0 - c)
                * f
                * sin_alpha
                * (sigma
                    + c * sin_sigma
                        * (cos_2sigma_m + c * cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m)));
        if (lambda - prev).abs() <= 1e-12 {
            let u_sq = cos2_alpha * (a * a - b * b) / (b * b);
            let big_a = 1.0 + u_sq / 16384.0 * (4096.0 + u_sq * (-768.0 + u_sq * (320.0 - 175.0 * u_sq)));
            let big_b = u_sq / 1024.0 * (256.0 + u_sq * (-128.0 + u_sq * (74.0 - 47.0 * u_sq)));
            let d_sigma = big_b
                * sin_sigma
                * (cos_2sigma_m
                    + 0.25
                        * big_b
                        * (cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m)
                            - (big_b / 6.0)
                                * cos_2sigma_m
                                * (-3.0 + 4.0 * sin_sigma * sin_sigma)
                                * (-3.0 + 4.0 * cos_2sigma_m * cos_2sigma_m)));
            return b * big_a * (sigma - d_sigma);
        }
    }
    haversine_m(lon1_deg, lat1_deg, lon2_deg, lat2_deg)
}

/// Pairwise distance in metres according to `mode`.
#[inline]
pub fn distance_m(mode: CoordMode, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    match mode {
        CoordMode::PlanarMetres => (x2 - x1).hypot(y2 - y1),
        CoordMode::Wgs84Sphere => haversine_m(x1, y1, x2, y2),
        CoordMode::Wgs84Ellipsoid => vincenty_wgs84_m(x1, y1, x2, y2),
    }
}

/// Initial forward bearing in `[0, 360)` degrees; returns `0.0` for coincident points.
#[inline]
pub fn bearing_deg(mode: CoordMode, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    if x1 == x2 && y1 == y2 {
        return 0.0;
    }
    match mode {
        CoordMode::PlanarMetres => (x2 - x1).atan2(y2 - y1).to_degrees().rem_euclid(360.0),
        CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => {
            let dlon = (x2 - x1).to_radians();
            let lat1 = y1.to_radians();
            let lat2 = y2.to_radians();
            let y = dlon.sin() * lat2.cos();
            let x = lat1.cos() * lat2.sin() - lat1.sin() * lat2.cos() * dlon.cos();
            y.atan2(x).to_degrees().rem_euclid(360.0)
        }
    }
}

/// Project `(lon_deg, lat_deg)` onto local tangent East-North plane in metres around `(lon0_deg, lat0_deg)`.
#[inline]
pub fn to_local_enu_m(lon0_deg: f64, lat0_deg: f64, lon_deg: f64, lat_deg: f64) -> (f64, f64) {
    let dlon = (lon_deg - lon0_deg).to_radians();
    let dlat = (lat_deg - lat0_deg).to_radians();
    let east = WGS84_MEAN_RADIUS_M * dlon * lat0_deg.to_radians().cos();
    let north = WGS84_MEAN_RADIUS_M * dlat;
    (east, north)
}
