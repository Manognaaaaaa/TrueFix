"""Fallback positioning (spec Step 6). This phase implements Stage 1 only (6.1 + 6.2).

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

import numpy as np
import pandas as pd

from truefix.geo import angle_diff_deg, to_utm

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
