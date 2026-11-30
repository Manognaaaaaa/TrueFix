"""Shared test fixtures: small hand-made clean trips in the Step 2.5 schema."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from truefix.geo import to_wgs84  # noqa: E402

MARINA_X, MARINA_Y = 325_000.0, 2_775_000.0   # UTM 40N, near Dubai Marina


def make_clean_trip(trip_id="trip_0", n=600, speed=10.0, heading_deg=90.0, seed=42):
    """Straight drive at constant speed with noisy GPS and sensors, label = clean."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    h = np.radians(heading_deg)
    tx = MARINA_X + speed * t * np.sin(h)
    ty = MARINA_Y + speed * t * np.cos(h)
    true_lat, true_lon = to_wgs84(tx, ty)
    lat, lon = to_wgs84(tx + rng.normal(0, 3, n), ty + rng.normal(0, 3, n))
    return pd.DataFrame({
        "trip_id": trip_id, "t": t, "lat": lat, "lon": lon,
        "gps_speed": speed + rng.normal(0, 0.3, n),
        "gps_bearing": (heading_deg + rng.normal(0, 3, n)) % 360,
        "accuracy": rng.uniform(3, 8, n),
        "acc_fwd": rng.normal(0, 0.3, n),
        "acc_energy": 0.3 + np.abs(rng.normal(0, 0.05, n)),
        "gyro_z": rng.normal(0, 0.02, n) + 0.002,
        "compass": (heading_deg + rng.normal(0, 8, n)) % 360,
        "true_lat": true_lat, "true_lon": true_lon, "label": "clean",
    })
