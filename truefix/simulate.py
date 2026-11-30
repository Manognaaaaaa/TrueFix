"""Synthetic Dubai trips on the real road network (spec Step 2.3).

Input: a cached osmnx drive graph already projected to UTM 40N (Step 2.2).
Output: clean 1 Hz rows in the Step 2.5 schema. All maths in UTM meters; positions
are converted to WGS84 only when the table is written. Every random draw comes
from the numpy Generator passed in, so a run with seed 42 is reproducible.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString

from truefix.geo import bearing_deg, to_wgs84

MIN_LEG_M = 1500.0           # 2.3.1: endpoints at least 1.5 km apart
V_CAP = 22.0                 # m/s, about 80 km/h
ACCEL = (1.5, 2.5)           # m/s^2, also used for braking
TURN_DEG = 45.0              # turns sharper than this...
TURN_SPEED = (4.0, 6.0)      # ...are taken at 4-6 m/s
STOPS = (0, 3)               # stops per trip (inclusive)
STOP_S = (10, 40)            # seconds per stop
TRIP_S = (300, 900)          # 5 to 15 minutes
HEADING_HALF_WINDOW_M = 8.0  # tangent window, spreads a corner over ~3 s like a real car
MIN_CRAWL = 0.5              # m/s, keeps the car creeping into a stop instead of stalling short

GPS_POS_SD = 3.0             # m
ACCURACY = (3.0, 8.0)        # m
ACC_SD = 0.3                 # m/s^2
GYRO_SD = 0.02               # rad/s
GYRO_BIAS = 0.005            # rad/s, per-trip bias in [-b, b]
COMPASS_SD = 8.0             # degrees
GPS_SPEED_SD = 0.3           # m/s
GPS_BEARING_SD = 3.0         # degrees
# Stationary phones (added after live testing: a parked phone repeating its exact fix was
# flagged as 'freeze' because no training data had a still phone with a held fix):
HOLD_FIX_P = 0.5             # per stationary stretch: the phone repeats its last fix exactly
PARKED_START_P = 0.3         # share of trips that begin parked...
PARKED_START_S = (30, 120)   # ...for this many seconds
# Lanes (added for the same reason: OSM edges are road centre lines, but real cars drive and park
# up to ~12 m to the side on wide Dubai roads; without this, clean GPS 11 m off the centre line
# looked like drift):
LANE_OFFSET_M = (1.5, 12.0)  # distance to the right of the centre line
LANE_HOLD_S = (30, 120)      # seconds between lane changes
LANE_CHANGE_S = 4            # a lane change is smoothed over this many seconds


# ---------------------------------------------------------------- routing

def drivable_nodes(G) -> list:
    """Nodes of the largest strongly connected component (every pair is routable)."""
    return sorted(max(nx.strongly_connected_components(G), key=len))


def pick_destination(G, origin, nodes, rng: np.random.Generator, min_dist: float = MIN_LEG_M):
    """Random node at least min_dist (straight line, m) from origin."""
    ox_, oy_ = G.nodes[origin]["x"], G.nodes[origin]["y"]
    xy = np.array([(G.nodes[n]["x"], G.nodes[n]["y"]) for n in nodes])
    far = np.flatnonzero(np.hypot(xy[:, 0] - ox_, xy[:, 1] - oy_) >= min_dist)
    if len(far) == 0:
        raise ValueError("no node far enough from origin; area too small")
    return nodes[int(rng.choice(far))]


def _best_edge(G, u, v) -> dict:
    return min(G.get_edge_data(u, v).values(), key=lambda d: d.get("travel_time", np.inf))


def route_polyline(G, path: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Path of nodes -> (points Nx2, speed limit per segment in m/s, cumulative distance at node indices)."""
    start = (G.nodes[path[0]]["x"], G.nodes[path[0]]["y"])
    pts, limits, node_s = [np.array([start])], [], [0.0]
    for u, v in zip(path[:-1], path[1:]):
        e = _best_edge(G, u, v)
        geom = e.get("geometry")
        coords = np.asarray(geom.coords)[:, :2] if geom is not None else np.array(
            [(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])])
        seg = np.vstack([pts[-1][-1:], coords[1:]])               # continue from where we are
        lengths = np.hypot(*np.diff(seg, axis=0).T)
        keep = lengths > 1e-6                                     # drop zero-length segments
        pts.append(seg[1:][keep])
        limits.extend([min(float(e.get("speed_kph", 50.0)) / 3.6, V_CAP)] * int(keep.sum()))
        node_s.append(node_s[-1] + float(lengths.sum()))
    return np.vstack(pts), np.asarray(limits), np.asarray(node_s)


def plan_route(G, nodes, target_s: float, rng: np.random.Generator) -> list:
    """Chain shortest-by-travel-time legs (each >= 1.5 km) until the route's travel time covers target_s."""
    path = [nodes[int(rng.integers(len(nodes)))]]
    total = 0.0
    while total < target_s:
        for _ in range(20):                      # avoid a U-turn where two legs join
            dest = pick_destination(G, path[-1], nodes, rng)
            leg = nx.shortest_path(G, path[-1], dest, weight="travel_time")
            if len(path) < 2 or leg[1] != path[-2]:
                break
        total += sum(_best_edge(G, u, v)["travel_time"] for u, v in zip(leg[:-1], leg[1:]))
        path.extend(leg[1:])
    return path


# ---------------------------------------------------------------- motion

def speed_cap_profile(points: np.ndarray, seg_limits: np.ndarray, stop_s: np.ndarray,
                      accel: float, rng: np.random.Generator, ds: float = 1.0):
    """Speed cap (m/s) on a 1 m grid along the route: limits, slow turns, stops, braking distance."""
    seg_len = np.hypot(*np.diff(points, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    grid = np.arange(0.0, cum[-1] + ds, ds)
    seg_idx = np.clip(np.searchsorted(cum, grid, side="right") - 1, 0, len(seg_limits) - 1)
    cap = seg_limits[seg_idx].copy()

    hd = bearing_deg(*np.diff(points, axis=0).T)
    turn = np.abs((hd[1:] - hd[:-1] + 180.0) % 360.0 - 180.0)
    for i in np.flatnonzero(turn > TURN_DEG):
        k = int(round(cum[i + 1] / ds))
        cap[max(k - 5, 0):k + 6] = np.minimum(cap[max(k - 5, 0):k + 6], rng.uniform(*TURN_SPEED))
    for s in stop_s:
        cap[min(int(round(s / ds)), len(cap) - 1)] = 0.0
    for i in range(len(cap) - 2, -1, -1):        # braking: v^2 <= v_next^2 + 2 a ds
        cap[i] = min(cap[i], np.sqrt(cap[i + 1] ** 2 + 2 * accel * ds))
    return grid, cap


def drive(grid: np.ndarray, cap: np.ndarray, stop_s: np.ndarray, stop_dur: np.ndarray,
          accel: float, max_seconds: int) -> np.ndarray:
    """Distance along the route at each second (1 Hz), accelerating up to the cap and holding at stops."""
    s, v, out = 0.0, 0.0, [0.0]
    stops = list(zip(stop_s, stop_dur))
    length = grid[-1]
    while len(out) < max_seconds and s < length:
        if stops and s >= stops[0][0] - 1e-6:
            out.extend([s] * int(stops[0][1]))
            stops.pop(0)
            v = 0.0
            continue
        v_new = min(v + accel, float(np.interp(s + v, grid, cap)))   # look one second ahead
        v_new = max(v_new, MIN_CRAWL)
        s_new = min(s + 0.5 * (v + v_new), length)
        if stops and s_new > stops[0][0]:
            s_new = float(stops[0][0])
        s, v = s_new, v_new
        out.append(s)
    return np.asarray(out[:max_seconds])


def headings_along(line: LineString, s: np.ndarray, half: float = HEADING_HALF_WINDOW_M) -> np.ndarray:
    """Heading (deg, clockwise from north) of the route tangent around each distance s."""
    a = shapely.line_interpolate_point(line, np.clip(s - half, 0, line.length))
    b = shapely.line_interpolate_point(line, np.clip(s + half, 0, line.length))
    return bearing_deg(shapely.get_x(b) - shapely.get_x(a), shapely.get_y(b) - shapely.get_y(a))


# ---------------------------------------------------------------- phone model

def phone_readings(tx: np.ndarray, ty: np.ndarray, speed: np.ndarray, heading_deg: np.ndarray,
                   rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Step 2.3.4-6: noisy GPS and motion sensors from the true motion."""
    n = len(tx)
    accel = np.diff(speed, prepend=speed[0])
    turn = np.radians((np.diff(heading_deg, prepend=heading_deg[0]) + 180.0) % 360.0 - 180.0)
    moving = speed > 0.1
    energy = np.where(moving, 0.15 + 0.02 * speed + np.abs(rng.normal(0, 0.05, n)),
                      0.02 + np.abs(rng.normal(0, 0.01, n)))
    gx, gy = tx + rng.normal(0, GPS_POS_SD, n), ty + rng.normal(0, GPS_POS_SD, n)
    gps_speed = np.clip(speed + rng.normal(0, GPS_SPEED_SD, n), 0.0, None)
    gps_bearing = (heading_deg + rng.normal(0, GPS_BEARING_SD, n)) % 360.0
    gx, gy, gps_speed, gps_bearing = hold_fixes_when_still(gx, gy, gps_speed, gps_bearing, moving, rng)
    lat, lon = to_wgs84(gx, gy)
    true_lat, true_lon = to_wgs84(tx, ty)
    return {
        "lat": lat, "lon": lon,
        "gps_speed": gps_speed,
        "gps_bearing": gps_bearing,
        "accuracy": rng.uniform(*ACCURACY, n),
        "acc_fwd": accel + rng.normal(0, ACC_SD, n),
        "acc_energy": energy,
        "gyro_z": turn + rng.normal(0, GYRO_SD, n) + rng.uniform(-GYRO_BIAS, GYRO_BIAS),
        "compass": (heading_deg + rng.normal(0, COMPASS_SD, n)) % 360.0,
        "true_lat": true_lat, "true_lon": true_lon,
    }


def lane_offsets(n: int, rng: np.random.Generator) -> np.ndarray:
    """Per-second distance (m) to the right of the centre line: piecewise constant lanes,
    smoothed so each change takes about LANE_CHANGE_S seconds."""
    out, i = np.empty(n), 0
    while i < n:
        hold = int(rng.integers(LANE_HOLD_S[0], LANE_HOLD_S[1] + 1))
        out[i:i + hold] = rng.uniform(*LANE_OFFSET_M)
        i += hold
    kernel = np.ones(LANE_CHANGE_S) / LANE_CHANGE_S
    padded = np.concatenate([np.full(LANE_CHANGE_S - 1, out[0]), out])
    return np.convolve(padded, kernel, mode="valid")


def offset_right(x: np.ndarray, y: np.ndarray, heading_deg: np.ndarray, offset_m: np.ndarray):
    """Shift points offset_m to the right of the heading (clockwise from north)."""
    h = np.radians(heading_deg)
    return x + offset_m * np.cos(h), y - offset_m * np.sin(h)


def still_runs(moving: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) index pairs of consecutive stationary seconds, end exclusive."""
    runs, start = [], None
    for i, m in enumerate(moving):
        if not m and start is None:
            start = i
        elif m and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(moving)))
    return runs


def hold_fixes_when_still(gx, gy, gps_speed, gps_bearing, moving, rng: np.random.Generator):
    """Many phones repeat the identical fix while stationary. For each stationary stretch, with
    probability HOLD_FIX_P, hold the first fix (position, bearing) and report speed 0."""
    gx, gy, gps_speed, gps_bearing = gx.copy(), gy.copy(), gps_speed.copy(), gps_bearing.copy()
    for a, b in still_runs(moving):
        if rng.uniform() < HOLD_FIX_P:
            gx[a:b], gy[a:b], gps_bearing[a:b] = gx[a], gy[a], gps_bearing[a]
            gps_speed[a:b] = 0.0
    return gx, gy, gps_speed, gps_bearing


# ---------------------------------------------------------------- trips

def simulate_trip(G, nodes, trip_id: str, rng: np.random.Generator) -> pd.DataFrame:
    """One clean trip of 5-15 minutes in the Step 2.5 schema (30% start with the phone parked)."""
    target_s = int(rng.integers(TRIP_S[0], TRIP_S[1] + 1))
    accel = float(rng.uniform(*ACCEL))
    park_s = int(rng.integers(PARKED_START_S[0], PARKED_START_S[1] + 1)) if rng.uniform() < PARKED_START_P else 0
    path = plan_route(G, nodes, target_s, rng)
    points, seg_limits, node_s = route_polyline(G, path)
    line = LineString(points)

    inner = node_s[1:-1]
    k = min(int(rng.integers(STOPS[0], STOPS[1] + 1)), len(inner))
    stop_s = np.sort(rng.choice(inner, size=k, replace=False)) if k else np.array([])
    stop_dur = rng.integers(STOP_S[0], STOP_S[1] + 1, size=k)

    grid, cap = speed_cap_profile(points, seg_limits, stop_s, accel, rng)
    s = drive(grid, cap, stop_s, stop_dur, accel, target_s - park_s)
    s = np.concatenate([np.zeros(park_s), s])[:target_s]      # parked at the start, then drive
    pos = shapely.line_interpolate_point(line, s)
    speed = np.diff(s, prepend=s[0])
    heading = headings_along(line, s)
    tx, ty = offset_right(shapely.get_x(pos), shapely.get_y(pos), heading, lane_offsets(len(s), rng))

    cols = phone_readings(tx, ty, speed, heading, rng)
    df = pd.DataFrame({"trip_id": trip_id, "t": np.arange(len(s)), **cols})
    df["label"] = "clean"
    return df


def simulate_trips(G, n_trips: int, rng: np.random.Generator, prefix: str) -> pd.DataFrame:
    """n_trips clean trips on graph G, ids '<prefix>_000', '<prefix>_001', ..."""
    nodes = drivable_nodes(G)
    return pd.concat([simulate_trip(G, nodes, f"{prefix}_{i:03d}", rng) for i in range(n_trips)],
                     ignore_index=True)
