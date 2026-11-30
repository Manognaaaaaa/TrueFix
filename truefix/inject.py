"""Synthetic attack injection (spec Step 3).

Edits only the GPS columns of a clean 1 Hz trip (Step 2.5 schema):
lat, lon, gps_speed, gps_bearing, accuracy. Motion sensors (acc_fwd, acc_energy,
gyro_z, compass) and truth (true_lat, true_lon) are never touched.

All position maths happens in UTM 40N via truefix.geo. Every function takes an
explicit numpy Generator so the dataset is reproducible with seed 42.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shapely

from truefix.geo import bearing_deg, to_utm, to_wgs84

GPS_COLS = ["lat", "lon", "gps_speed", "gps_bearing", "accuracy"]
SENSOR_COLS = ["acc_fwd", "acc_energy", "gyro_z", "compass"]
TRUTH_COLS = ["true_lat", "true_lon"]
ATTACK_TYPES = ["jam", "spoof_jump", "spoof_drift", "freeze"]

# Step 3.1 durations (seconds, inclusive range)
DURATION_S = {
    "jam": (10, 120),
    "spoof_jump": (20, 180),
    "spoof_drift": (60, 300),
    "freeze": (10, 90),
}
# Step 3.2 rules
CLEAN_TRIP_SHARE = 0.30
MIN_LEAD_CLEAN_S = 30
MIN_GAP_CLEAN_S = 30
MIN_DRIFT_SHARE = 0.25
# Drift sampled above the 25% floor (spec 13.4 suggests 35% if drift is missed).
ATTACK_TYPE_PROBS = {"jam": 0.65 / 3, "spoof_jump": 0.65 / 3, "spoof_drift": 0.35, "freeze": 0.65 / 3}


# ---------------------------------------------------------------- helpers

def _window(df: pd.DataFrame, start: int, dur: int) -> np.ndarray:
    """Boolean mask of rows with start <= t < start + dur."""
    t = df["t"].to_numpy()
    return (t >= start) & (t < start + dur)


def _last_fix_before(df: pd.DataFrame, start: int) -> pd.Series:
    """Last row before `start` that has a GPS fix (Step 3.2 guarantees one exists)."""
    prev = df[(df["t"] < start) & df["lat"].notna()]
    return prev.iloc[-1] if len(prev) else df.iloc[0]


def _bearings_from_track(x0: float, y0: float, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """GPS bearing implied by a track: direction from previous point to each point."""
    px = np.concatenate([[x0], x[:-1]])
    py = np.concatenate([[y0], y[:-1]])
    return bearing_deg(x - px, y - py)


def _random_point_in(polygon, rng: np.random.Generator, max_tries: int = 1000):
    """Uniform random point inside a UTM polygon by rejection sampling on its bounds."""
    minx, miny, maxx, maxy = polygon.bounds
    for _ in range(max_tries):
        px, py = rng.uniform(minx, maxx), rng.uniform(miny, maxy)
        if polygon.contains(shapely.Point(px, py)):
            return px, py
    return None


# ---------------------------------------------------------------- attacks

def inject_jam(df: pd.DataFrame, start: int, dur: int, rng: np.random.Generator) -> pd.DataFrame:
    """Jam: accuracy 50-500 m, position scattered 20-200 m around the last fix, ~30% seconds with no fix."""
    out = df.copy()
    m = _window(out, start, dur)
    n = int(m.sum())
    last = _last_fix_before(out, start)
    x0, y0 = to_utm(last["lat"], last["lon"])

    radius = rng.uniform(20.0, 200.0)
    missing_rate = rng.uniform(0.2, 0.4)          # "about 30%"
    acc_level = rng.uniform(50.0, 500.0)

    r = radius * np.sqrt(rng.uniform(0, 1, n))    # uniform inside the disc
    ang = rng.uniform(0, 2 * np.pi, n)
    lat, lon = to_wgs84(x0 + r * np.sin(ang), y0 + r * np.cos(ang))
    accuracy = np.clip(acc_level * rng.uniform(0.7, 1.3, n), 50.0, 500.0)
    speed = np.clip(out.loc[m, "gps_speed"].to_numpy() + rng.normal(0, 2.0, n), 0, None)
    bearing = (out.loc[m, "gps_bearing"].to_numpy() + rng.normal(0, 30.0, n)) % 360.0

    missing = rng.uniform(0, 1, n) < missing_rate
    for arr in (lat, lon, accuracy, speed, bearing):
        arr[missing] = np.nan
    out.loc[m, "lat"], out.loc[m, "lon"] = lat, lon
    out.loc[m, "accuracy"], out.loc[m, "gps_speed"], out.loc[m, "gps_bearing"] = accuracy, speed, bearing
    out.loc[m, "label"] = "jam"
    return out


def inject_spoof_jump(df: pd.DataFrame, start: int, dur: int, rng: np.random.Generator,
                      sea_polygon=None) -> pd.DataFrame:
    """Spoof jump: teleport to a fake point (50% in the sea if a polygon is given, else 50-300 km away), 5 m jitter."""
    out = df.copy()
    m = _window(out, start, dur)
    n = int(m.sum())
    last = _last_fix_before(out, start)
    x0, y0 = to_utm(last["lat"], last["lon"])

    fake = None
    if sea_polygon is not None and rng.uniform() < 0.5:
        fake = _random_point_in(sea_polygon, rng)
    if fake is None:
        d = rng.uniform(50_000.0, 300_000.0)
        a = rng.uniform(0, 2 * np.pi)
        fake = (x0 + d * np.sin(a), y0 + d * np.cos(a))

    jitter = rng.uniform(3.0, 7.0)                # around the spec's 5 m
    x = fake[0] + rng.normal(0, jitter, n)
    y = fake[1] + rng.normal(0, jitter, n)
    lat, lon = to_wgs84(x, y)
    step = np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0]))

    out.loc[m, "lat"], out.loc[m, "lon"] = lat, lon
    out.loc[m, "gps_speed"] = step                # speed the receiver would derive from the jittering fake fix
    out.loc[m, "gps_bearing"] = _bearings_from_track(x0, y0, x, y)
    out.loc[m, "label"] = "spoof_jump"
    return out


def inject_spoof_drift(df: pd.DataFrame, start: int, dur: int, rng: np.random.Generator) -> pd.DataFrame:
    """Spoof drift: offset grows at 0.5-3 m/s in one direction; reported speed stays plausible."""
    out = df.copy()
    m = _window(out, start, dur)
    rate = rng.uniform(0.5, 3.0)
    direction = rng.uniform(0, 2 * np.pi)         # radians, clockwise from north

    x, y = to_utm(out.loc[m, "lat"].to_numpy(), out.loc[m, "lon"].to_numpy())
    k = out.loc[m, "t"].to_numpy() - start        # seconds into the attack
    x = x + rate * k * np.sin(direction)
    y = y + rate * k * np.cos(direction)
    # New bearing = direction of (reported velocity + drift velocity). Deriving it from the
    # noisy 1 Hz positions instead would add ~25 deg of fake noise and make drift trivial.
    b = np.radians(out.loc[m, "gps_bearing"].to_numpy())
    v = out.loc[m, "gps_speed"].to_numpy()
    vx = v * np.sin(b) + rate * np.sin(direction)
    vy = v * np.cos(b) + rate * np.cos(direction)

    out.loc[m, "lat"], out.loc[m, "lon"] = to_wgs84(x, y)
    out.loc[m, "gps_bearing"] = bearing_deg(vx, vy)
    out.loc[m, "label"] = "spoof_drift"
    return out


def inject_freeze(df: pd.DataFrame, start: int, dur: int, rng: np.random.Generator) -> pd.DataFrame:
    """Freeze: position, speed and bearing stuck at the last value while the vehicle keeps moving."""
    out = df.copy()
    m = _window(out, start, dur)
    last = _last_fix_before(out, start)
    for col in ["lat", "lon", "gps_speed", "gps_bearing"]:
        out.loc[m, col] = last[col]
    out.loc[m, "label"] = "freeze"
    return out


INJECTORS = {
    "jam": inject_jam,
    "spoof_jump": inject_spoof_jump,
    "spoof_drift": inject_spoof_drift,
    "freeze": inject_freeze,
}


# ---------------------------------------------------------------- scheduling

def plan_attacks(n_seconds: int, rng: np.random.Generator) -> list[tuple[str, int, int]]:
    """Choose 1-3 non-overlapping attacks (type, start, dur) that fit Step 3.2's clean-gap rules.

    Returns [] if even the shortest attack cannot fit.
    """
    k = int(rng.integers(1, 4))
    types = list(rng.choice(ATTACK_TYPES, size=k, p=[ATTACK_TYPE_PROBS[a] for a in ATTACK_TYPES]))
    durs = [int(rng.integers(DURATION_S[a][0], DURATION_S[a][1] + 1)) for a in types]

    def needed(ds):
        return MIN_LEAD_CLEAN_S + sum(ds) + MIN_GAP_CLEAN_S * (len(ds) - 1)

    while len(durs) > 1 and needed(durs) > n_seconds:
        types.pop()
        durs.pop()
    if needed(durs) > n_seconds:
        room = n_seconds - MIN_LEAD_CLEAN_S
        if room < DURATION_S[types[0]][0]:
            return []
        durs[0] = room

    slack = n_seconds - needed(durs)
    # split the slack randomly into len(durs)+1 parts (before, between, after)
    cuts = np.sort(rng.integers(0, slack + 1, size=len(durs)))
    extra = np.diff(np.concatenate([[0], cuts]))
    plan, cursor = [], MIN_LEAD_CLEAN_S
    for i, (a, d) in enumerate(zip(types, durs)):
        start = cursor + int(extra[i])
        plan.append((str(a), start, d))
        cursor = start + d + MIN_GAP_CLEAN_S
    return plan


def inject_trip(df: pd.DataFrame, rng: np.random.Generator, keep_clean: bool | None = None,
                sea_polygon=None) -> pd.DataFrame:
    """Apply Step 3.2 to one trip. Adds label, attack_id, attack_start_t.

    keep_clean=None draws the 30% clean decision from rng; inject_dataset passes it
    explicitly so exactly 30% of trips per split stay clean.
    """
    out = df.sort_values("t").reset_index(drop=True).copy()
    out["label"] = "clean"
    out["attack_id"] = pd.Series([None] * len(out), dtype="string")
    out["attack_start_t"] = np.nan
    if keep_clean is None:
        keep_clean = rng.uniform() < CLEAN_TRIP_SHARE
    if keep_clean:
        return out

    t0 = int(out["t"].iloc[0])
    n_seconds = int(out["t"].iloc[-1]) - t0 + 1
    trip_id = str(out["trip_id"].iloc[0])
    for i, (atype, rel_start, dur) in enumerate(plan_attacks(n_seconds, rng)):
        start = t0 + rel_start
        if atype == "spoof_jump":
            out = inject_spoof_jump(out, start, dur, rng, sea_polygon=sea_polygon)
        else:
            out = INJECTORS[atype](out, start, dur, rng)
        m = _window(out, start, dur)
        out.loc[m, "attack_id"] = f"{trip_id}:{i}"
        out.loc[m, "attack_start_t"] = float(start)
    return out


def inject_dataset(trips: pd.DataFrame, splits: dict[str, list[str]], rng: np.random.Generator,
                   sea_polygon=None) -> pd.DataFrame:
    """Inject attacks into every trip. Exactly round(30%) of trips in each split stay clean."""
    clean_ids = set()
    for ids in splits.values():
        ids = sorted(ids)
        n_clean = int(round(CLEAN_TRIP_SHARE * len(ids)))
        clean_ids.update(rng.choice(ids, size=n_clean, replace=False).tolist() if n_clean else [])

    parts = []
    for trip_id, g in trips.groupby("trip_id", sort=True):
        parts.append(inject_trip(g, rng, keep_clean=trip_id in clean_ids, sea_polygon=sea_polygon))
    out = pd.concat(parts, ignore_index=True)

    share = drift_share(out)
    if share < MIN_DRIFT_SHARE:
        raise ValueError(f"drift share {share:.3f} is below the required {MIN_DRIFT_SHARE}")
    return out


def drift_share(df: pd.DataFrame) -> float:
    """Share of injected attacks (by attack_id) that are spoof_drift. NaN if no attacks."""
    attacks = df.dropna(subset=["attack_id"]).drop_duplicates("attack_id")
    if attacks.empty:
        return float("nan")
    return float((attacks["label"] == "spoof_drift").mean())


# ---------------------------------------------------------------- split

def split_trips(trip_ids, rng: np.random.Generator, train=0.70, val=0.15) -> dict[str, list[str]]:
    """Step 3.3: split trip ids (not rows) 70/15/15."""
    ids = np.array(sorted(set(map(str, trip_ids))))
    rng.shuffle(ids)
    n_train = int(round(train * len(ids)))
    n_val = int(round(val * len(ids)))
    return {
        "train": sorted(ids[:n_train].tolist()),
        "val": sorted(ids[n_train:n_train + n_val].tolist()),
        "test": sorted(ids[n_train + n_val:].tolist()),
    }
