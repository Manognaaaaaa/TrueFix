"""Per-second feature vectors (spec Step 4).

Every feature at second t uses only rows with time <= t (causal), so the same code
works in the live phone mode. Features are computed one trip at a time, so no
window ever crosses from one trip into another. All distances are UTM meters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shapely

from truefix.fallback import dead_reckon, init_state_arrays
from truefix.geo import angle_diff_deg, to_utm

SHORT_W = 5            # s, fast attacks (jump, freeze)
LONG_W = 30            # s, slow attacks (drift)
MISSING_W = 10         # s, feature 14
DR_HORIZON = 30        # s, feature 15
GPS_MOVING_MPS = 0.5   # feature 6
DEFAULT_IMU_THRESHOLD = 0.15   # m/s^2, only used if tuning on clean data is impossible

ROLL_BASE = ["implied_speed", "speed_gap", "turn_gap", "dist_to_road"]
FEATURE_COLUMNS = [
    "step_dist", "implied_speed", "implied_accel", "speed_gap",
    "imu_moving", "gps_moving", "motion_mismatch", "repeat_count", "turn_gap",
    "dist_to_road", "road_dist_trend", "on_water", "accuracy", "accuracy_jump",
    "missing_rate", "dr_divergence",
] + [f"{f}_{stat}_{w}s" for f in ROLL_BASE for w in (SHORT_W, LONG_W) for stat in ("mean", "max")] + ["warmup"]
META_COLUMNS = ["trip_id", "t", "label", "attack_id", "attack_start_t"]


# ---------------------------------------------------------------- small pure helpers

def _rolling(s: pd.Series, w: int, how: str) -> pd.Series:
    """Trailing window of w seconds; incomplete at trip start (Step 4.2 warmup)."""
    return getattr(s.rolling(w, min_periods=1), how)()


def build_road_index(lines) -> shapely.STRtree | None:
    """STRtree over all road edge geometries (UTM). Build once, query for all points."""
    return shapely.STRtree(lines) if lines else None


def dist_to_road(x: np.ndarray, y: np.ndarray, tree: shapely.STRtree | None) -> np.ndarray:
    """Feature 10: distance (m) from each point to the nearest road edge."""
    if tree is None:
        return np.full(len(x), np.nan)
    pts = shapely.points(x, y)
    idx, dist = tree.query_nearest(pts, return_distance=True, all_matches=False)
    out = np.full(len(x), np.nan)
    out[idx[0]] = dist
    return out


def on_water(x: np.ndarray, y: np.ndarray, sea_polygon) -> np.ndarray:
    """Feature 12: 1 if the point is inside the sea polygon."""
    if sea_polygon is None:
        return np.zeros(len(x))
    return shapely.contains_xy(sea_polygon, x, y).astype(float)


def repeat_count(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Feature 8: consecutive seconds (ending now) whose fix is identical to the previous fix.

    A missing fix breaks the run, so jamming gaps are not mistaken for a freeze.
    """
    same = (lat[1:] == lat[:-1]) & (lon[1:] == lon[:-1])     # NaN == NaN is False
    out = np.zeros(len(lat))
    for i, s in enumerate(same, start=1):
        out[i] = out[i - 1] + 1 if s else 0
    return out


def rolling_slope(y: pd.Series, t: pd.Series, w: int) -> pd.Series:
    """Least-squares slope of y against t over a trailing window (feature 11)."""
    t = t.astype(float)
    mt, my = _rolling(t, w, "mean"), _rolling(y, w, "mean")
    mty, mtt = _rolling(t * y, w, "mean"), _rolling(t * t, w, "mean")
    var = mtt - mt * mt
    slope = (mty - mt * my) / var.where(var > 1e-9)
    return slope.fillna(0.0)


def dr_divergence(rows: pd.DataFrame, x: np.ndarray, y: np.ndarray, horizon: int = DR_HORIZON) -> np.ndarray:
    """Feature 15: distance between the GPS fix at t and dead reckoning started from the fix at t-horizon.

    Vectorised over start points: every start state is advanced together, one
    step per second, so the cost is `horizon` numpy updates per trip instead of
    n * horizon Python calls. For t < horizon the start is the trip's first row.
    """
    n = len(rows)
    out = np.zeros(n)
    if n < 2:
        return out
    starts = init_state_arrays(rows)
    sensors = {c: rows[c].to_numpy(dtype=float) for c in ("acc_fwd", "acc_energy", "gyro_z", "compass")}

    state = {k: v.copy() for k, v in starts.items()}       # state[i] started at row i
    for k in range(1, horizon + 1):
        m = n - k                                           # starts that still have a row k ahead
        if m <= 0:
            break
        state = {key: val[:m] for key, val in state.items()}
        row = {c: arr[k:k + m] for c, arr in sensors.items()}
        state = dead_reckon(state, row)
        if k < horizon:
            out[k] = np.hypot(x[k] - state["x"][0], y[k] - state["y"][0])   # warmup: start = row 0
        else:
            out[k:] = np.hypot(x[k:] - state["x"], y[k:] - state["y"])
    return out


# ---------------------------------------------------------------- one trip

def trip_features(trip: pd.DataFrame, road_tree=None, sea_polygon=None,
                  imu_threshold: float = DEFAULT_IMU_THRESHOLD) -> pd.DataFrame:
    """All Step 4.1 features for one trip (sorted by t). Returns one row per second."""
    trip = trip.sort_values("t").reset_index(drop=True)
    t = trip["t"].astype(float)
    has_fix = trip["lat"].notna() & trip["lon"].notna()

    # Step 4.2: forward-fill positions for distance features, keep missing_rate
    lat_f = trip["lat"].ffill().bfill().to_numpy(dtype=float)
    lon_f = trip["lon"].ffill().bfill().to_numpy(dtype=float)
    x, y = to_utm(lat_f, lon_f)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)

    dt = t.diff().fillna(1.0).clip(lower=1.0).to_numpy()
    f = pd.DataFrame(index=trip.index)
    f["step_dist"] = np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0]))
    f["implied_speed"] = f["step_dist"] / dt
    f["implied_accel"] = f["implied_speed"].diff().fillna(0.0) / dt

    gps_speed = trip["gps_speed"].ffill()
    f["speed_gap"] = (f["implied_speed"] - gps_speed).abs()

    f["imu_moving"] = (_rolling(trip["acc_energy"], SHORT_W, "mean") > imu_threshold).astype(float)
    f["gps_moving"] = (_rolling(f["implied_speed"], SHORT_W, "mean") > GPS_MOVING_MPS).astype(float)
    f["motion_mismatch"] = (f["imu_moving"] != f["gps_moving"]).astype(float)
    f["repeat_count"] = repeat_count(trip["lat"].to_numpy(dtype=float), trip["lon"].to_numpy(dtype=float))

    bearing = trip["gps_bearing"].ffill()
    gps_turn = angle_diff_deg(bearing.to_numpy(), bearing.shift(SHORT_W).bfill().to_numpy())
    gyro_turn = np.degrees(_rolling(trip["gyro_z"].fillna(0.0), SHORT_W, "sum").to_numpy())
    f["turn_gap"] = np.abs(angle_diff_deg(gps_turn, gyro_turn))

    f["dist_to_road"] = dist_to_road(x, y, road_tree)
    f["road_dist_trend"] = rolling_slope(f["dist_to_road"], t, LONG_W)
    f["on_water"] = on_water(x, y, sea_polygon)

    f["accuracy"] = trip["accuracy"]
    f["accuracy_jump"] = trip["accuracy"].ffill().diff().fillna(0.0)
    f["missing_rate"] = _rolling((~has_fix).astype(float), MISSING_W, "mean")
    f["dr_divergence"] = dr_divergence(trip, x, y)

    for col in ROLL_BASE:
        for w in (SHORT_W, LONG_W):
            f[f"{col}_mean_{w}s"] = _rolling(f[col], w, "mean")
            f[f"{col}_max_{w}s"] = _rolling(f[col], w, "max")

    f["warmup"] = (np.arange(len(trip)) < LONG_W).astype(int)

    meta = trip[[c for c in META_COLUMNS if c in trip.columns]]
    return pd.concat([meta, f[FEATURE_COLUMNS]], axis=1)


def build_features(trips: pd.DataFrame, road_tree=None, sea_polygon=None,
                   imu_threshold: float = DEFAULT_IMU_THRESHOLD) -> pd.DataFrame:
    """Features for many trips; each trip processed alone so windows never cross trips."""
    parts = [trip_features(g, road_tree, sea_polygon, imu_threshold)
             for _, g in trips.groupby("trip_id", sort=True)]
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- tuning on clean data

def tune_imu_threshold(trips: pd.DataFrame) -> float:
    """Feature 5 threshold, tuned on clean training rows only.

    Uses the true track to tell stopped (true speed < 0.5 m/s) from moving (> 2 m/s)
    seconds, and returns the midpoint between the median 5 s mean acc_energy of each.
    """
    parts_still, parts_moving = [], []
    all_clean = trips.groupby("trip_id")["label"].transform(lambda s: (s == "clean").all())
    for _, g in trips[all_clean].groupby("trip_id", sort=True):
        g = g.sort_values("t")
        tx, ty = to_utm(g["true_lat"].to_numpy(), g["true_lon"].to_numpy())
        true_speed = np.hypot(np.diff(tx, prepend=tx[0]), np.diff(ty, prepend=ty[0]))
        energy = _rolling(g["acc_energy"].reset_index(drop=True), SHORT_W, "mean").to_numpy()
        parts_still.append(energy[true_speed < 0.5])
        parts_moving.append(energy[true_speed > 2.0])
    still = np.concatenate(parts_still) if parts_still else np.array([])
    moving = np.concatenate(parts_moving) if parts_moving else np.array([])
    if len(still) == 0 or len(moving) == 0:
        return DEFAULT_IMU_THRESHOLD
    return float((np.nanmedian(still) + np.nanmedian(moving)) / 2)
