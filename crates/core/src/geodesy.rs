// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Geodetic and planar metric primitives in binary64.
//!
//! Units: degrees for geographic longitude/latitude, metres for distances,
//! degrees in `[0, 360)` clockwise from true north (geodetic) or planar +Y for bearing.

use geo::{Bearing, Distance, Euclidean, Geodesic, Haversine, Point};
use serde::{Deserialize, Serialize};

/// WGS 84 authalic/mean Earth radius in metres matching PostGIS `ST_DistanceSphere`, `scikit-mobility`, and `geo::Haversine`.
pub const WGS84_MEAN_RADIUS_M: f64 = 6_371_008.8;
pub const WGS84_SEMI_MAJOR_M: f64 = 6_378_137.0;
pub const WGS84_FLATTENING: f64 = 1.0 / 298.257_223_563;

const _: () = assert!(Haversine.radius() == WGS84_MEAN_RADIUS_M);

/// Coordinate interpretation mode for `TrajectoryBuffer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CoordMode {
    /// Planar metric `(x, y)` in metres.
    PlanarMetres,
    /// Geographic `(lon_deg, lat_deg)` on WGS 84 mean sphere (`R = 6_371_008.8 m`).
    Wgs84Sphere,
    /// Geographic `(lon_deg, lat_deg)` on WGS 84 ellipsoid via Karney's geodesic algorithm (`geo::Geodesic`).
    Wgs84Ellipsoid,
}

/// Great-circle distance in metres on WGS 84 mean sphere; stable for antipodal and sub-millimetre separations.
#[inline]
pub fn haversine_m(lon1_deg: f64, lat1_deg: f64, lon2_deg: f64, lat2_deg: f64) -> f64 {
    Haversine.distance(Point::new(lon1_deg, lat1_deg), Point::new(lon2_deg, lat2_deg))
}

/// Geodesic distance in metres on the WGS 84 ellipsoid via Karney's algorithm (`geo::Geodesic`);
/// converges everywhere including antipodal pairs.
#[inline]
pub fn geodesic_wgs84_m(lon1_deg: f64, lat1_deg: f64, lon2_deg: f64, lat2_deg: f64) -> f64 {
    if lon1_deg == lon2_deg && lat1_deg == lat2_deg {
        return 0.0;
    }
    Geodesic.distance(Point::new(lon1_deg, lat1_deg), Point::new(lon2_deg, lat2_deg))
}

/// Geodesic distance in metres on the WGS 84 ellipsoid (public compatibility wrapper around [`geodesic_wgs84_m`]).
#[inline]
pub fn vincenty_wgs84_m(lon1_deg: f64, lat1_deg: f64, lon2_deg: f64, lat2_deg: f64) -> f64 {
    geodesic_wgs84_m(lon1_deg, lat1_deg, lon2_deg, lat2_deg)
}

/// Pairwise distance in metres according to `mode`.
#[inline]
pub fn distance_m(mode: CoordMode, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    match mode {
        CoordMode::PlanarMetres => Euclidean.distance(Point::new(x1, y1), Point::new(x2, y2)),
        CoordMode::Wgs84Sphere => haversine_m(x1, y1, x2, y2),
        CoordMode::Wgs84Ellipsoid => geodesic_wgs84_m(x1, y1, x2, y2),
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
        CoordMode::Wgs84Sphere | CoordMode::Wgs84Ellipsoid => Haversine
            .bearing(Point::new(x1, y1), Point::new(x2, y2))
            .rem_euclid(360.0),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geo_distances_and_bearings_preserve_contracts() {
        assert_eq!(distance_m(CoordMode::PlanarMetres, 1.0, 2.0, 4.0, 6.0), 5.0);
        assert_eq!(haversine_m(8.54, 47.37, 8.54, 47.37), 0.0);
        assert_eq!(vincenty_wgs84_m(8.54, 47.37, 8.54, 47.37), 0.0);

        // NYC to London: Haversine (~5,570,230 m) vs WGS 84 Karney geodesic (~5,585,234 m).
        let d_hav = haversine_m(-74.006, 40.7128, -0.1278, 51.5074);
        let d_geo = vincenty_wgs84_m(-74.006, 40.7128, -0.1278, 51.5074);
        assert!((d_hav - 5_570_229.83).abs() < 1.0);
        assert!((d_geo - 5_585_233.57).abs() < 1.0);
        assert_eq!(d_geo, geodesic_wgs84_m(-74.006, 40.7128, -0.1278, 51.5074));

        // Antipodal convergence on WGS 84 ellipsoid (~20,003,931.46 m meridional half-circumference).
        let d_anti = geodesic_wgs84_m(0.0, 0.0, 180.0, 0.0);
        assert!((d_anti - 20_003_931.458_625).abs() < 1e-3);

        // Coincident bearings are 0.0; cardinal bearings match `[0, 360)`.
        for mode in [
            CoordMode::PlanarMetres,
            CoordMode::Wgs84Sphere,
            CoordMode::Wgs84Ellipsoid,
        ] {
            assert_eq!(bearing_deg(mode, 1.0, 2.0, 1.0, 2.0), 0.0);
            assert!((bearing_deg(mode, 0.0, 0.0, 0.0, 1.0) - 0.0).abs() < 1e-12);
            assert!((bearing_deg(mode, 0.0, 0.0, 1.0, 0.0) - 90.0).abs() < 1e-12);
            assert!((bearing_deg(mode, 0.0, 0.0, 0.0, -1.0) - 180.0).abs() < 1e-12);
            assert!((bearing_deg(mode, 0.0, 0.0, -1.0, 0.0) - 270.0).abs() < 1e-12);
        }
    }
}
