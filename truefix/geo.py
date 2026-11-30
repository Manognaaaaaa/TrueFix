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


OVERPASS_ENDPOINTS = (                    # tried in order; the main server is often overloaded
    "https://overpass-api.de/api",
    "https://overpass.kumi.systems/api",
    "https://overpass.private.coffee/api",
)
OVERPASS_TIMEOUT_S = 180                  # osmnx's default; a Dubai-area query can take ~2 minutes


def _overpass(call):
    """Run an osmnx download, falling back to the next public Overpass endpoint on any failure."""
    import osmnx as ox

    errors = []
    ox.settings.requests_timeout = OVERPASS_TIMEOUT_S
    for url in OVERPASS_ENDPOINTS:
        ox.settings.overpass_url = url
        try:
            return call()
        except Exception as exc:  # network errors, HTTP 429/504 from an overloaded server
            errors.append(f"{url}: {type(exc).__name__}")
            print(f"Overpass endpoint failed, trying the next one: {errors[-1]}")
    raise RuntimeError("all Overpass endpoints failed: " + "; ".join(errors))


def download_road_graph(area: dict):
    """Step 2.2: download the drive network for an area bbox, add speeds/travel times/bearings,
    project to UTM 40N. Network I/O only; the caller saves it to data/cache/."""
    import osmnx as ox

    G = _overpass(lambda: ox.graph_from_bbox(bbox=(area["west"], area["south"], area["east"], area["north"]),
                                             network_type="drive"))
    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)
    G = ox.add_edge_bearings(G)
    return ox.project_graph(G, to_crs=UTM40N)


def load_road_graph(graphml_path):
    """Load one cached, projected graph (UTM 40N) from data/cache/."""
    import osmnx as ox

    return ox.load_graphml(graphml_path)


def download_coastline(bbox: dict):
    """OSM natural=coastline ways inside a bbox, as shapely LineStrings in UTM 40N (network I/O)."""
    import osmnx as ox

    gdf = _overpass(lambda: ox.features_from_bbox(bbox=(bbox["west"], bbox["south"], bbox["east"], bbox["north"]),
                                                  tags={"natural": "coastline"}))
    gdf = gdf[gdf.geometry.geom_type.isin(["LineString", "MultiLineString"])].to_crs(UTM40N)
    return gdf.geometry.explode(index_parts=False).to_list()


def sea_polygon_from_coastline(coast_lines, bbox_utm, road_lines, road_buffer_m=50.0):
    """Pure: the open-sea polygon (UTM) inside bbox_utm, built from OSM coastline lines.

    OSM coastline convention: land on the left of the way's direction, water on the right.
    The bbox is cut into faces by the coastline; a face is sea if more coastline
    'right side' probe points fall in it than 'left side' ones. Water within
    road_buffer_m of any road (bridges, marina promenades) is removed so clean GPS
    noise near the shore never counts as "in the sea"; the largest piece is kept.
    """
    import shapely
    from shapely.ops import polygonize, unary_union

    clipped = [g for g in (shapely.intersection(line, bbox_utm) for line in coast_lines) if not g.is_empty]
    faces = list(polygonize(unary_union(clipped + [bbox_utm.boundary])))
    right, left = [], []
    for line in clipped:
        for part in getattr(line, "geoms", [line]):
            c = np.asarray(part.coords)
            if len(c) < 2:
                continue
            mid = (c[1:] + c[:-1]) / 2
            d = c[1:] - c[:-1]
            n = np.hypot(d[:, 0], d[:, 1])
            ok = n > 0
            normal = np.column_stack([d[ok, 1], -d[ok, 0]]) / n[ok, None]   # right-hand normal
            right.append(mid[ok] + 2.0 * normal)
            left.append(mid[ok] - 2.0 * normal)
    right, left = np.vstack(right), np.vstack(left)
    sea_faces = [f for f in faces
                 if shapely.contains_xy(f, right[:, 0], right[:, 1]).sum()
                 > shapely.contains_xy(f, left[:, 0], left[:, 1]).sum()]
    if not sea_faces:
        return None
    sea = unary_union(sea_faces)
    if road_lines:
        sea = sea.difference(unary_union(road_lines).buffer(road_buffer_m))
    parts = list(getattr(sea, "geoms", [sea]))
    return max(parts, key=lambda p: p.area) if parts else None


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
