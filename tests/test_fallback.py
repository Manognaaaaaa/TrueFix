"""Step 6.2 dead reckoning sanity checks."""

import numpy as np
from conftest import make_clean_trip

from truefix.fallback import dead_reckon, init_state
from truefix.geo import to_utm


def test_dead_reckon_straight_drive_stays_close():
    trip = make_clean_trip(n=120)
    state = init_state(trip.iloc[:60])
    for _, row in trip.iloc[60:90].iterrows():
        state = dead_reckon(state, row)
    tx, ty = to_utm(trip["true_lat"].iloc[89], trip["true_lon"].iloc[89])
    x0, y0 = to_utm(trip["true_lat"].iloc[59], trip["true_lon"].iloc[59])
    moved_east = state["x"] - x0
    # 30 s at 10 m/s east. Integrating acc_fwd noise (0.3 m/s^2) makes speed a random walk,
    # so only check direction and a loose bound, not precision.
    assert 200 < moved_east < 400
    assert np.hypot(state["x"] - tx, state["y"] - ty) < 100
    assert np.isclose(state["r"], 5 + 0.08 * state["dist"])


def test_dead_reckon_stops_after_three_still_seconds():
    state = {"x": 0.0, "y": 0.0, "v": 10.0, "theta": 0.0, "bias": 0.0, "dist": 0.0, "r": 5.0, "still": 0}
    row = {"acc_fwd": 0.0, "acc_energy": 0.0, "gyro_z": 0.0, "compass": 0.0}
    for _ in range(3):
        state = dead_reckon(state, row)
    assert state["v"] == 0.0


def test_heading_clockwise_from_north():
    state = {"x": 0.0, "y": 0.0, "v": 10.0, "theta": np.pi / 2, "bias": 0.0, "dist": 0.0, "r": 5.0, "still": 0}
    row = {"acc_fwd": 0.0, "acc_energy": 1.0, "gyro_z": 0.0, "compass": 90.0}
    state = dead_reckon(state, row)
    assert np.isclose(state["x"], 10.0) and abs(state["y"]) < 1e-9   # east
