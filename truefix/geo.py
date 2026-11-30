"""Coordinate conversions shared by the whole project (spec Step 1.4).

Rule: store and send positions as WGS84 lat/lon (EPSG:4326); do all distance,
speed and dead reckoning maths in meters in UTM zone 40N (EPSG:32640).
Every module imports these two functions instead of reprojecting on its own.
"""

from __future__ import annotations

import numpy as np
from pyproj import Transformer

WGS84 = "EPSG:4326"
UTM40N = "EPSG:32640"
SAMPLE_RATE_HZ = 1

# always_xy=True: inputs/outputs are (lon, lat) and (x, y), never (lat, lon).
_TO_UTM = Transformer.from_crs(WGS84, UTM40N, always_xy=True)
_TO_WGS84 = Transformer.from_crs(UTM40N, WGS84, always_xy=True)


def to_utm(lat, lon):
    """WGS84 lat/lon (degrees) -> UTM 40N (x, y) in meters. Accepts scalars or arrays."""
    x, y = _TO_UTM.transform(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
    return x, y


def to_wgs84(x, y):
    """UTM 40N (x, y) in meters -> WGS84 (lat, lon) in degrees. Accepts scalars or arrays."""
    lon, lat = _TO_WGS84.transform(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    return lat, lon
