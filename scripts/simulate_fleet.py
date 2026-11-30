"""Simulated fleet for the heatmap demo (spec Step 7.4). The fleet and zones are SIMULATED.

  python scripts/simulate_fleet.py              # posts to API_BASE_URL (default http://localhost:8000)
  python scripts/simulate_fleet.py --riders 50

200 riders drive synthetic trips (Step 2.3) in the two areas. Two interference zones are
planted on purpose to test the aggregation: a 1.5 km circle in Dubai Marina and a 1 km circle
in Downtown. Each minute a rider inside a zone starts an attack with probability 0.6 (outside:
0.01). Attacks use the Step 3 injectors and end when the rider leaves the zone. The real
detector (rules + models + hysteresis + road-constrained fallback) runs on every trip, and
events are reported with the CORRECTED position, never the spoofed GPS fix (7.1).

The API's POST /demo/run_fleet calls run_fleet() in-process with the same code.

Known behaviour, kept on purpose (team decision, explain in the pitch): a zone can spill about
one hexagon past its edge. Attacks end at the zone edge, but the detector stays in attack mode
for 5-30 s more (hysteresis exit), and riders keep driving, so a few reports land just outside.
First full run: 20 of 23 red hexagons overlapped a planted zone, the other 3 were neighbours
31-213 m outside an edge. Reports still carry the corrected on-road position.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from truefix import RANDOM_SEED  # noqa: E402
from truefix.detect import detect_trip  # noqa: E402
from truefix.geo import to_utm  # noqa: E402
from truefix.inject import ATTACK_TYPE_PROBS, ATTACK_TYPES, DURATION_S, INJECTORS, MIN_GAP_CLEAN_S, MIN_LEAD_CLEAN_S  # noqa: E402
from truefix.simulate import drivable_nodes, simulate_trip  # noqa: E402

ZONES = (
    {"name": "Dubai Marina", "area": "marina", "lat": 25.0805, "lon": 55.1403, "radius_m": 1500.0},
    {"name": "Downtown", "area": "downtown", "lat": 25.1972, "lon": 55.2744, "radius_m": 1000.0},
)
N_RIDERS = 200
P_ATTACK_IN_ZONE = 0.60       # per minute
P_ATTACK_OUTSIDE = 0.01       # per minute
MIN_ATTACK_S = 10
REPORT_EVERY_S = 30           # 7.1: once at attack start, then every 30 s
PING_EVERY_S = 300            # 7.2: "active here" ping every 5 minutes
WINDOW_S = 30 * 60            # all trips fall inside the last 30 minutes
TRUTH_COLS = ["true_lat", "true_lon", "label"]


def in_zones(lat: np.ndarray, lon: np.ndarray, zones=ZONES) -> np.ndarray:
    """True where a position is inside any zone circle (UTM meters)."""
    x, y = to_utm(lat, lon)
    inside = np.zeros(len(lat), dtype=bool)
    for z in zones:
        zx, zy = to_utm(z["lat"], z["lon"])
        inside |= np.hypot(np.asarray(x) - float(zx), np.asarray(y) - float(zy)) <= z["radius_m"]
    return inside


def plan_fleet_attacks(inside: np.ndarray, rng: np.random.Generator) -> list[tuple[str, int, int]]:
    """Per-minute attack draws (60% in a zone, 1% outside). Attacks never overlap, keep Step 3's
    30 s clean lead and gaps, and an attack that starts in a zone ends when the rider leaves it."""
    n, plan, free_from = len(inside), [], MIN_LEAD_CLEAN_S
    probs = [ATTACK_TYPE_PROBS[a] for a in ATTACK_TYPES]
    for m0 in range(0, n, 60):
        start = max(m0 + int(rng.integers(0, 60)), free_from)
        if start >= min(n, m0 + 60):
            continue
        p = P_ATTACK_IN_ZONE if inside[start] else P_ATTACK_OUTSIDE
        if rng.uniform() >= p:
            continue
        atype = str(rng.choice(ATTACK_TYPES, p=probs))
        lo, hi = DURATION_S[atype]
        end = min(start + int(rng.integers(lo, hi + 1)), n)
        if inside[start]:
            left = np.flatnonzero(~inside[start:])
            if len(left):
                end = min(end, start + int(left[0]))
        if end - start >= MIN_ATTACK_S:
            plan.append((atype, start, end - start))
            free_from = end + MIN_GAP_CLEAN_S
    return plan


def inject_plan(trip: pd.DataFrame, plan, rng: np.random.Generator, sea=None) -> pd.DataFrame:
    out = trip.copy()
    for atype, start, dur in plan:
        if atype == "spoof_jump":
            out = INJECTORS[atype](out, start, dur, rng, sea_polygon=sea)
        else:
            out = INJECTORS[atype](out, start, dur, rng)
    return out


def reports_from(result: pd.DataFrame, device_hash: str, start_time: datetime) -> tuple[list[dict], list[dict]]:
    """Events (attack start, then every 30 s while in attack mode) and 5-minute pings.
    Positions are the detector's corrected est_lat / est_lon."""
    events, pings = [], []
    am = result["in_attack_mode"].to_numpy()
    ep_start = None
    for i, r in enumerate(result.itertuples(index=False)):
        when = (start_time + timedelta(seconds=float(r.t))).isoformat()
        ok = np.isfinite(r.est_lat) and np.isfinite(r.est_lon)
        if am[i]:
            ep_start = i if (i == 0 or not am[i - 1]) else ep_start
            if ok and (i - ep_start) % REPORT_EVERY_S == 0:
                events.append({"device_hash": device_hash, "t": when, "est_lat": float(r.est_lat),
                               "est_lon": float(r.est_lon), "attack_type": r.attack_type,
                               "p_attack": float(r.p_attack)})
        if ok and i % PING_EVERY_S == 0:
            pings.append({"device_hash": device_hash, "t": when, "lat": float(r.est_lat), "lon": float(r.est_lon)})
    return events, pings


def device_hash(rng: np.random.Generator, day: str) -> str:
    """7.3: SHA-256 of a random ID that resets every day."""
    return hashlib.sha256(rng.bytes(16) + day.encode()).hexdigest()


def run_fleet(assets: dict, n_riders: int = N_RIDERS, on_rider=None, now: datetime | None = None,
              seed: int = RANDOM_SEED) -> dict:
    """Simulate n_riders, run the detector on each, call on_rider(events, pings) per rider.

    assets: graphs {area: projected graph}, bundle, road_tree, sea, road_net.
    """
    rng = np.random.default_rng(seed)
    now = now or datetime.now(timezone.utc)
    areas = list(assets["graphs"])
    nodes = {a: drivable_nodes(assets["graphs"][a]) for a in areas}
    totals = {"riders": 0, "events": 0, "pings": 0, "attacks_in_zone": 0, "attacks_outside": 0}
    for i in range(n_riders):
        area = areas[i % len(areas)]
        trip = simulate_trip(assets["graphs"][area], nodes[area], f"rider_{i:03d}", rng)
        inside = in_zones(trip["true_lat"].to_numpy(), trip["true_lon"].to_numpy())
        plan = plan_fleet_attacks(inside, rng)
        totals["attacks_in_zone"] += int(sum(bool(inside[s]) for _, s, _ in plan))
        totals["attacks_outside"] += int(sum(not inside[s] for _, s, _ in plan))
        attacked = inject_plan(trip, plan, rng, assets["sea"])
        result = detect_trip(assets["bundle"], attacked.drop(columns=TRUTH_COLS), assets["road_tree"],
                             assets["sea"], assets["road_net"])
        dur = float(trip["t"].max()) + 1
        start = now - timedelta(seconds=dur + float(rng.uniform(0, max(WINDOW_S - dur - 60, 0))))
        events, pings = reports_from(result, device_hash(rng, now.date().isoformat()), start)
        totals["riders"] += 1
        totals["events"] += len(events)
        totals["pings"] += len(pings)
        if on_rider is not None:
            on_rider(events, pings)
    return totals


def load_assets(root: Path = ROOT) -> dict:
    """Model, road graphs, road index and sea polygon from disk (same files the API loads)."""
    import joblib

    from truefix.fallback import build_road_net
    from truefix.features import build_road_index
    from truefix.geo import load_road_edges, load_road_graph, load_sea_polygon

    paths = sorted((root / "data/cache").glob("*.graphml"))
    graphs = {p.stem: load_road_graph(p) for p in paths}
    return {"graphs": graphs, "bundle": joblib.load(root / "models/detector.joblib"),
            "road_tree": build_road_index(load_road_edges(paths)), "road_net": build_road_net(graphs.values()),
            "sea": load_sea_polygon(root / "data/areas/sea.geojson")}


def main() -> None:
    import requests
    from dotenv import load_dotenv

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--riders", type=int, default=N_RIDERS)
    args = p.parse_args()
    load_dotenv(ROOT / ".env")
    base = os.environ.get("API_BASE_URL", "http://localhost:8000").rstrip("/")

    def post(events, pings):
        for ping in pings:
            requests.post(f"{base}/ping", json=ping, timeout=10).raise_for_status()
        for ev in events:
            requests.post(f"{base}/report", json=ev, timeout=10).raise_for_status()

    totals = run_fleet(load_assets(), args.riders, on_rider=post)
    print(f"posted to {base}: {totals}")


if __name__ == "__main__":
    main()
