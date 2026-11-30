"""Step 6.3 / 6.4 checks on a tiny hand-made road network (UTM meters).

        C (0,200)
        |
 E ---> B ---> D (100,100)      E->B is one-way into B
        ^
        |
        A (0,0)
"""

import networkx as nx
import numpy as np
import pytest

from truefix.fallback import (BLEND_WEIGHTS, R_GROWTH, R_GROWTH_ROAD, blend_to_gps, build_road_net,
                              choose_next_edge, road_step, snap)

X0, Y0 = 320_000.0, 2_770_000.0
NODES = {"A": (0, 0), "B": (0, 100), "C": (0, 200), "D": (100, 100), "E": (-100, 100)}
EDGES = [("A", "B"), ("B", "C"), ("B", "D"), ("E", "B")]


@pytest.fixture(scope="module")
def net():
    G = nx.MultiDiGraph()
    for n, (x, y) in NODES.items():
        G.add_node(n, x=X0 + x, y=Y0 + y)
    for u, v in EDGES:
        G.add_edge(u, v)
    return build_road_net([G])


def edge_of(net, u, v):
    return next(i for i in range(len(net.geoms)) if net.u[i] == u and net.v[i] == v)


def state_on(net, u, v, d, heading_deg, speed=10.0, turns=()):
    e = edge_of(net, u, v)
    p = net.geoms[e].interpolate(d)
    dr = {"x": p.x, "y": p.y, "v": speed, "theta": np.radians(heading_deg), "bias": 0.0,
          "dist": 0.0, "r": 5.0, "still": 0.0}
    return {"dr": dr, "edge": e, "d": d, "x": p.x, "y": p.y, "r": 5.0, "mode": "road_dr", "turns": tuple(turns)}


def row(heading_deg, gyro=0.0):
    return {"acc_fwd": 0.0, "acc_energy": 0.4, "gyro_z": gyro, "compass": heading_deg}


def test_moves_along_edge_and_radius_grows_4_percent(net):
    s = road_step(state_on(net, "A", "B", 10.0, 0.0), row(0.0), net)
    assert s["mode"] == "road_dr" and s["edge"] == edge_of(net, "A", "B")
    assert s["d"] == pytest.approx(20.0)
    assert (s["x"], s["y"]) == pytest.approx((X0, Y0 + 20.0))
    assert s["r"] == pytest.approx(5.0 + R_GROWTH_ROAD * 10.0)


def test_heading_picks_the_turn(net):
    s = road_step(state_on(net, "A", "B", 95.0, 90.0), row(90.0), net)   # sensors say east at B
    assert s["edge"] == edge_of(net, "B", "D")
    assert s["d"] == pytest.approx(5.0)


def test_prefer_straight_when_gyro_says_no_turn(net):
    ab = edge_of(net, "A", "B")
    # heading 50 deg: east (40 off) is closer than north (50 off), both within 60
    assert choose_next_edge(net, ab, 50.0, prefer_straight=False) == edge_of(net, "B", "D")
    assert choose_next_edge(net, ab, 50.0, prefer_straight=True) == edge_of(net, "B", "C")
    s = road_step(state_on(net, "A", "B", 95.0, 50.0, turns=(0, 0, 0, 0)), row(50.0), net)
    assert s["edge"] == edge_of(net, "B", "C")                            # gyro turn < 20 deg
    s = road_step(state_on(net, "A", "B", 95.0, 50.0, turns=(10, 10, 10, 10)), row(50.0), net)
    assert s["edge"] == edge_of(net, "B", "D")                            # gyro turned 40 deg


def test_one_way_and_no_edge_within_60_deg_falls_back(net):
    # heading west at B: the only westward street (E->B) is one-way towards B
    s = road_step(state_on(net, "A", "B", 95.0, 270.0), row(270.0), net)
    assert s["mode"] == "sensor_only" and s["edge"] is None
    assert s["x"] == pytest.approx(X0 - 5.0, abs=0.5)                     # 5 m past B, going west
    assert s["r"] == pytest.approx(5.0 + R_GROWTH * 10.0)


def test_snap_picks_direction_matching_heading(net):
    hit = snap(net, X0 - 50.0, Y0 + 103.0, 90.0)                          # on E->B, heading east
    assert hit is not None and hit[0] == edge_of(net, "E", "B")
    assert snap(net, X0 - 50.0, Y0 + 103.0, 270.0) is None               # wrong way on a one-way
    assert snap(net, X0 + 500.0, Y0, 0.0) is None                        # too far from any road


def test_snap_without_position_returns_none(net):
    assert snap(net, np.nan, np.nan, 0.0) is None          # live session before the first GPS fix


def test_resnap_after_sensor_only_second(net):
    off = {"dr": {"x": X0 + 40.0, "y": Y0 + 95.0, "v": 5.0, "theta": np.radians(90.0), "bias": 0.0,
                  "dist": 0.0, "r": 5.0, "still": 0.0},
           "edge": None, "d": 0.0, "x": X0 + 40.0, "y": Y0 + 95.0, "r": 20.0, "mode": "sensor_only", "turns": ()}
    s = road_step(off, row(90.0), net)
    assert s["mode"] == "road_dr" and s["edge"] == edge_of(net, "B", "D")
    assert s["y"] == pytest.approx(Y0 + 100.0)


def test_blend_weights():
    assert BLEND_WEIGHTS == (0.33, 0.66, 1.0)
    assert blend_to_gps((0.0, 0.0), (100.0, 0.0), 0.33) == pytest.approx((33.0, 0.0))
    assert blend_to_gps((0.0, 0.0), (100.0, 50.0), 1.0) == pytest.approx((100.0, 50.0))
    assert blend_to_gps((7.0, 8.0), (np.nan, np.nan), 0.66) == (7.0, 8.0)
