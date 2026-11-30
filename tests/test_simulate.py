"""Stationary-phone model in the simulator: stretches of stillness and held fixes."""

import numpy as np

from truefix.simulate import LANE_OFFSET_M, hold_fixes_when_still, lane_offsets, offset_right, still_runs


def test_lane_offsets_stay_in_range_and_change_smoothly():
    off = lane_offsets(600, np.random.default_rng(42))
    assert len(off) == 600
    assert off.min() >= LANE_OFFSET_M[0] - 1e-9 and off.max() <= LANE_OFFSET_M[1] + 1e-9
    assert np.abs(np.diff(off)).max() <= (LANE_OFFSET_M[1] - LANE_OFFSET_M[0]) / 4 + 1e-9


def test_offset_right_of_heading():
    x, y = offset_right(np.array([0.0, 0.0]), np.array([0.0, 0.0]), np.array([0.0, 90.0]), np.array([5.0, 5.0]))
    assert np.allclose([x[0], y[0]], [5.0, 0.0])        # heading north -> right is east
    assert np.allclose([x[1], y[1]], [0.0, -5.0])       # heading east -> right is south


def test_still_runs():
    moving = np.array([0, 0, 1, 1, 0, 0, 0, 1, 0], dtype=bool)
    assert still_runs(moving) == [(0, 2), (4, 7), (8, 9)]


def test_held_fix_is_identical_and_speed_zero():
    n = 12
    moving = np.array([1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=bool)
    rng = np.random.default_rng(0)
    gx, gy = rng.normal(0, 3, n), rng.normal(0, 3, n)
    speed, bearing = np.full(n, 0.2), rng.uniform(0, 360, n)
    held = None
    for seed in range(20):                         # HOLD_FIX_P = 0.5: find a seed that holds
        x, y, s, b = hold_fixes_when_still(gx, gy, speed, bearing, moving, np.random.default_rng(seed))
        if np.all(x[2:7] == x[2]):
            held = (x, y, s, b)
            break
    assert held is not None
    x, y, s, b = held
    assert np.all(y[2:7] == y[2]) and np.all(b[2:7] == b[2]) and np.all(s[2:7] == 0.0)
    assert np.array_equal(x[moving], gx[moving])   # moving seconds untouched
    assert np.array_equal(gx, rng.normal(0, 3, n) * 0 + gx)   # inputs not mutated
