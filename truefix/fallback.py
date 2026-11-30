"""Fallback positioning (spec Step 6).

Stage 1 (6.1 + 6.2): init_state() and dead_reckon(), plain dead reckoning.
Stage 2 (6.3): RoadNet, init_road_state() and road_step(), the estimate kept on real roads.
6.4: blend_to_gps() for the 3-second hand-back to GPS.

State is a plain dict of numbers in UTM meters / radians. Every function is pure:
it returns a new state and never mutates its input. The maths uses numpy ops only,
so the same dead_reckon() runs on scalars (live mode) or on arrays of many
states at once (features.dr_divergence steps every start point in parallel).

Conventions:
- theta is heading in radians, clockwise from north (0 = north, pi/2 = east).
- gyro_z is yaw rate in rad/s with the same sign as theta (clockwise positive),
  matching the Step 2.3 definition "change in heading per second".
- compass and gps_bearing are degrees, clockwise from north.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shapely

from truefix.geo import angle_diff_deg, bearing_deg, to_utm

V_MAX = 25.0                 # m/s, speed clamp (6.2 step 1)
STILL_ENERGY = 0.05          # m/s^2, acc_energy below this counts as "near zero" (assumption)
STILL_SECONDS = 3            # 6.2 step 1: near-zero energy for 3 s -> stopped
GYRO_WEIGHT = 0.98           # 6.2 step 3 blend
R0_M = 5.0                   # 6.2 step 5
R_GROWTH = 0.08              # 6.2 step 5: 8% of distance travelled
SPEED_WINDOW = 3             # 6.1: last 3 trusted seconds for v and theta
BIAS_WINDOW = 30             # 6.1: last 30 trusted seconds for gyro bias
STRAIGHT_DEG_PER_S = 2.0     # 6.1 "bearing barely changed": below this per second (assumption)

STATE_KEYS = ("x", "y", "v", "theta", "bias", "dist", "r", "still")


def init_state_arrays(rows: pd.DataFrame) -> dict[str, np.ndarray]:
    """For every row, the Step 6.1 start state *as if that row were the last trusted fix*.

    Uses only that row and the rows before it (causal). `rows` is one trip sorted by t.
    """
    lat = rows["lat"].ffill().bfill().to_numpy(dtype=float)
    lon = rows["lon"].ffill().bfill().to_numpy(dtype=float)
    x, y = to_utm(lat, lon)

    speed = rows["gps_speed"].ffill().fillna(0.0)
    v = speed.rolling(SPEED_WINDOW, min_periods=1).mean().to_numpy()

    bearing = rows["gps_bearing"].ffill().fillna(0.0)
    b = np.radians(bearing.to_numpy())
    s = pd.Series(np.sin(b)).rolling(SPEED_WINDOW, min_periods=1).mean().to_numpy()
    c = pd.Series(np.cos(b)).rolling(SPEED_WINDOW, min_periods=1).mean().to_numpy()
    theta = np.arctan2(s, c)

    turn = np.abs(angle_diff_deg(bearing.to_numpy(), bearing.shift(1).to_numpy()))
    straight = turn < STRAIGHT_DEG_PER_S                       # NaN (first row) -> False
    gyro = rows["gyro_z"].to_numpy(dtype=float)
    masked = pd.Series(np.where(straight & np.isfinite(gyro), gyro, 0.0))
    count = pd.Series((straight & np.isfinite(gyro)).astype(float))
    gsum = masked.rolling(BIAS_WINDOW, min_periods=1).sum().to_numpy()
    gcnt = count.rolling(BIAS_WINDOW, min_periods=1).sum().to_numpy()
    bias = np.divide(gsum, gcnt, out=np.zeros_like(gsum), where=gcnt > 0)

    still = _still_run(rows["acc_energy"].to_numpy(dtype=float))

    n = len(rows)
    return {
        "x": np.asarray(x, dtype=float), "y": np.asarray(y, dtype=float),
        "v": v, "theta": theta, "bias": bias,
        "dist": np.zeros(n), "r": np.full(n, R0_M), "still": still,
    }


def init_state(last_trusted_rows: pd.DataFrame) -> dict[str, float]:
    """Step 6.1 start state from the trusted rows ending at the last trusted fix (scalar dict)."""
    rows = last_trusted_rows.sort_values("t").tail(BIAS_WINDOW + 1).reset_index(drop=True)
    arrays = init_state_arrays(rows)
    return {k: float(v[-1]) for k, v in arrays.items()}


def dead_reckon(state: dict, row, dt: float = 1.0) -> dict:
    """One Step 6.2 update. `row` needs acc_fwd, acc_energy, gyro_z, compass (scalars or arrays)."""
    acc = np.nan_to_num(np.asarray(row["acc_fwd"], dtype=float), nan=0.0)
    energy = np.asarray(row["acc_energy"], dtype=float)
    gyro = np.nan_to_num(np.asarray(row["gyro_z"], dtype=float), nan=0.0)
    compass = np.radians(np.asarray(row["compass"], dtype=float))

    # 1. speed, with stop detection
    still = np.where(energy < STILL_ENERGY, state["still"] + 1, 0)
    v = np.clip(state["v"] + acc * dt, 0.0, V_MAX)
    v = np.where(still >= STILL_SECONDS, 0.0, v)

    # 2. heading from gyro with bias removed
    theta_g = state["theta"] + (gyro - state["bias"]) * dt

    # 3. blend with compass on the unit circle (skip blend if compass missing)
    has_c = np.isfinite(compass)
    c = np.where(has_c, compass, 0.0)
    w = np.where(has_c, GYRO_WEIGHT, 1.0)
    theta = np.arctan2(w * np.sin(theta_g) + (1 - w) * np.sin(c),
                       w * np.cos(theta_g) + (1 - w) * np.cos(c))

    # 4. position, theta clockwise from north
    x = state["x"] + v * np.sin(theta) * dt
    y = state["y"] + v * np.cos(theta) * dt

    # 5. confidence radius
    dist = state["dist"] + v * dt
    return {"x": x, "y": y, "v": v, "theta": theta, "bias": state["bias"],
            "dist": dist, "r": R0_M + R_GROWTH * dist, "still": still}


def _still_run(energy: np.ndarray) -> np.ndarray:
    """Consecutive seconds (ending at each row) with acc_energy below STILL_ENERGY."""
    out = np.zeros(len(energy))
    run = 0
    for i, e in enumerate(energy):
        run = run + 1 if e < STILL_ENERGY else 0
        out[i] = run
    return out


# ================================================================ Stage 2: road-constrained (6.3)

R_GROWTH_ROAD = 0.04         # 6.3 step 6: 4% of distance while snapped to a road
MAX_TURN_DEG = 60.0          # 6.3 step 4: no outgoing edge within this of the heading -> sensor only
STRAIGHT_TURN_DEG = 20.0     # 6.3 step 3: gyro turn over the last 5 s below this -> prefer straight
TURN_WINDOW_S = 5
SNAP_DIST_M = 30.0           # (re)snap only to an edge this close (assumption)
BEARING_PROBE_M = 10.0       # edge start/end bearings measured over this length


@dataclass(frozen=True)
class RoadNet:
    """Directed drive network in UTM. Two-way streets are two edges and one-way streets one,
    so following out-edges respects one-way direction (6.3)."""
    geoms: list                 # shapely LineString per edge, in travel direction
    u: np.ndarray               # start node per edge
    v: np.ndarray               # end node per edge
    length: np.ndarray          # m
    start_bearing: np.ndarray   # deg, direction when entering the edge
    end_bearing: np.ndarray     # deg, direction when leaving the edge
    out: dict                   # node -> tuple of edge indices leaving it
    tree: object                # shapely STRtree over geoms


def _line_bearing(line, d0: float, d1: float) -> float:
    a, b = line.interpolate(d0), line.interpolate(d1)
    return float(bearing_deg(b.x - a.x, b.y - a.y))


def build_road_net(graphs) -> RoadNet:
    """RoadNet from one or more osmnx MultiDiGraphs already projected to UTM 40N."""
    geoms, us, vs = [], [], []
    for G in graphs:
        for u, v, data in G.edges(data=True):
            geom = data.get("geometry")
            if geom is None:
                geom = shapely.LineString([(G.nodes[u]["x"], G.nodes[u]["y"]),
                                           (G.nodes[v]["x"], G.nodes[v]["y"])])
            if geom.length <= 0:
                continue
            geoms.append(geom)
            us.append(u)
            vs.append(v)
    length = np.array([g.length for g in geoms])
    probe = np.minimum(BEARING_PROBE_M, length)
    start_b = np.array([_line_bearing(g, 0.0, p) for g, p in zip(geoms, probe)])
    end_b = np.array([_line_bearing(g, L - p, L) for g, p, L in zip(geoms, probe, length)])
    out: dict = {}
    for i, u in enumerate(us):
        out.setdefault(u, []).append(i)
    return RoadNet(geoms, np.array(us, dtype=object), np.array(vs, dtype=object), length, start_b, end_b,
                   {k: tuple(e) for k, e in out.items()}, shapely.STRtree(geoms))


def _ang(a, b) -> float:
    return float(abs(angle_diff_deg(a, b)))


def snap(net: RoadNet | None, x: float, y: float, heading_deg: float,
         max_dist: float = SNAP_DIST_M, max_turn: float = MAX_TURN_DEG):
    """Nearest edge within max_dist whose local direction is within max_turn of the heading.

    The heading test picks the right direction of a two-way street (both edges share a line).
    Returns (edge index, distance along edge) or None.
    """
    if net is None or not (np.isfinite(x) and np.isfinite(y) and np.isfinite(heading_deg)):
        return None          # no position yet (e.g. a live session that starts without a GPS fix)
    pt = shapely.Point(x, y)
    best = None
    for i in net.tree.query(pt, predicate="dwithin", distance=max_dist):
        line = net.geoms[i]
        d = line.project(pt)
        local = _line_bearing(line, max(d - 2.0, 0.0), min(d + 2.0, line.length))
        if _ang(local, heading_deg) > max_turn:
            continue
        dist = line.distance(pt)
        if best is None or dist < best[0]:
            best = (dist, int(i), float(d))
    return None if best is None else (best[1], best[2])


def choose_next_edge(net: RoadNet, edge: int, heading_deg: float, prefer_straight: bool):
    """6.3 steps 3-4: next edge at the end of `edge`, or None if none is within 60 deg of the heading."""
    cands = [c for c in net.out.get(net.v[edge], ())
             if _ang(net.start_bearing[c], heading_deg) <= MAX_TURN_DEG]
    if not cands:
        return None
    ref = net.end_bearing[edge] if prefer_straight else heading_deg
    return min(cands, key=lambda c: _ang(net.start_bearing[c], ref))


def init_road_state(last_trusted_rows: pd.DataFrame, net: RoadNet | None) -> dict:
    """6.1 + 6.3: Stage 1 state at the last trusted fix, plus the nearest edge going our way."""
    dr = init_state(last_trusted_rows)
    hit = snap(net, dr["x"], dr["y"], float(np.degrees(dr["theta"])) % 360.0)
    state = {"dr": dr, "edge": None, "d": 0.0, "x": dr["x"], "y": dr["y"], "r": R0_M,
             "mode": "sensor_only", "turns": ()}
    if hit is not None:
        edge, d = hit
        p = net.geoms[edge].interpolate(d)
        state.update(edge=edge, d=d, x=p.x, y=p.y, mode="road_dr")
    return state


def road_step(state: dict, row, net: RoadNet | None, dt: float = 1.0) -> dict:
    """One second of the road-constrained estimate (6.3). Pure: returns a new state.

    Speed and heading come from Stage 1 dead_reckon (state['dr'], which the detector's exit
    check also uses). On a road: move v*dt along the edge, picking the next edge at each
    intersection. Off a road ('sensor_only'): move along the heading, try to re-snap next second.
    """
    dr = dead_reckon(state["dr"], row, dt)
    v, theta = float(dr["v"]), float(dr["theta"])
    heading = float(np.degrees(theta)) % 360.0
    gyro = float(np.nan_to_num(float(row["gyro_z"]), nan=0.0)) - float(dr["bias"])
    turns = (tuple(state["turns"]) + (float(np.degrees(gyro)) * dt,))[-TURN_WINDOW_S:]
    move = v * dt
    new = {"dr": dr, "turns": turns}

    if state["edge"] is None:                      # off-road last second: move freely, then re-snap
        x = state["x"] + move * np.sin(theta)
        y = state["y"] + move * np.cos(theta)
        hit = snap(net, x, y, heading)
        if hit is None:
            return {**new, "edge": None, "d": 0.0, "x": float(x), "y": float(y),
                    "r": state["r"] + R_GROWTH * move, "mode": "sensor_only"}
        edge, d = hit
        p = net.geoms[edge].interpolate(d)
        return {**new, "edge": edge, "d": d, "x": p.x, "y": p.y,
                "r": state["r"] + R_GROWTH_ROAD * move, "mode": "road_dr"}

    edge, d = state["edge"], state["d"] + move
    prefer_straight = abs(sum(turns)) < STRAIGHT_TURN_DEG
    while d > net.length[edge]:
        nxt = choose_next_edge(net, edge, heading, prefer_straight)
        if nxt is None:                            # 6.3 step 4: plain dead reckoning this second
            end = net.geoms[edge].interpolate(net.length[edge])
            rest = d - net.length[edge]
            return {**new, "edge": None, "d": 0.0,
                    "x": float(end.x + rest * np.sin(theta)), "y": float(end.y + rest * np.cos(theta)),
                    "r": state["r"] + R_GROWTH * move, "mode": "sensor_only"}
        d -= net.length[edge]
        edge = nxt
    p = net.geoms[edge].interpolate(d)
    return {**new, "edge": edge, "d": float(d), "x": p.x, "y": p.y,
            "r": state["r"] + R_GROWTH_ROAD * move, "mode": "road_dr"}


# ================================================================ 6.4: hand back to GPS

BLEND_WEIGHTS = (0.33, 0.66, 1.0)   # GPS weight in the 3 seconds after the attack ends


def blend_to_gps(est_xy, gps_xy, w: float) -> tuple[float, float]:
    """6.4: (1 - w) * estimate + w * GPS, in UTM meters. Missing GPS -> the estimate."""
    ex, ey = est_xy
    gx, gy = gps_xy
    if not (np.isfinite(gx) and np.isfinite(gy)):
        return float(ex), float(ey)
    return float((1 - w) * ex + w * gx), float((1 - w) * ey + w * gy)
