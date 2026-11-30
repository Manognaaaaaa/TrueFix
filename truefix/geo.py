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


def bearing_deg(dx, dy):
    """Bearing in degrees [0, 360), clockwise from north, of a UTM displacement (dx east, dy north)."""
    return np.degrees(np.arctan2(dx, dy)) % 360.0


def angle_diff_deg(a, b):
    """Signed difference a - b in degrees, wrapped to [-180, 180)."""
    return (np.asarray(a, dtype=float) - np.asarray(b, dtype=float) + 180.0) % 360.0 - 180.0


def load_road_edges(graphml_paths):
    """Load cached osmnx graphs and return all edge geometries as shapely LineStrings in UTM 40N.

    Sole job is file I/O; feature code builds an STRtree from the returned list.
    """
    import osmnx as ox  # imported here so the rest of geo.py stays light

    lines = []
    for path in graphml_paths:
        G = ox.load_graphml(path)
        edges = ox.graph_to_gdfs(G, nodes=False, fill_edge_geometry=True)
        if edges.crs is None or edges.crs.to_epsg() != 32640:
            edges = edges.to_crs(UTM40N)
        lines.extend(edges.geometry.to_list())
    return lines


def load_sea_polygon(geojson_path):
    """Load data/areas/sea.geojson (WGS84) and return one shapely geometry in UTM 40N, or None if missing."""
    from pathlib import Path

    if geojson_path is None or not Path(geojson_path).exists():
        return None
    import geopandas as gpd

    gdf = gpd.read_file(geojson_path)
    if gdf.empty:
        return None
    if gdf.crs is None:
        gdf = gdf.set_crs(WGS84)
    return gdf.to_crs(UTM40N).geometry.union_all()
