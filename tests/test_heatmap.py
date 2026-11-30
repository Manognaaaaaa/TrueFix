"""Step 7.2 checks: score, colour rules, window, expiry, top attack type, GeoJSON."""

from datetime import datetime, timedelta, timezone

import h3

from truefix.heatmap import HeatmapStore, aggregate, cell_of, colour, make_event, make_ping, to_geojson

NOW = datetime(2026, 12, 1, 5, 40, tzinfo=timezone.utc)
MARINA = (25.0805, 55.1403)
DOWNTOWN = (25.1972, 55.2744)


def ago(minutes):
    return NOW - timedelta(minutes=minutes)


def test_colour_rules():
    assert colour(0.6, 3) == "red"
    assert colour(1.0, 2) == "amber"          # one or two phones can never turn a zone red
    assert colour(0.3, 5) == "red"
    assert colour(0.1, 1) == "amber"
    assert colour(0.05, 1) is None


def test_aggregate_score_and_top_type():
    events = [make_event(f"dev{i:05d}", ago(5), *MARINA, "spoof_jump" if i else "jam", 0.9) for i in range(3)]
    pings = [make_ping(f"dev{i:05d}", ago(4), *MARINA) for i in range(5)]
    pings.append(make_ping("dev99999", ago(4), *DOWNTOWN))
    hexes = {h["cell"]: h for h in aggregate(events, pings, NOW)}
    m = hexes[cell_of(*MARINA)]
    assert (m["n_affected"], m["n_active"], m["score"], m["colour"]) == (3, 5, 0.6, "red")
    assert m["top_attack_type"] == "spoof_jump"
    d = hexes[cell_of(*DOWNTOWN)]
    assert (d["n_affected"], d["score"], d["colour"], d["top_attack_type"]) == (0, 0.0, None, None)


def test_window_and_unique_devices():
    events = [make_event("devA0000", ago(5), *MARINA, "jam", 0.9) for _ in range(10)]   # one phone, many reports
    events.append(make_event("devB0000", ago(45), *MARINA, "jam", 0.9))                  # outside 30 min
    hexes = aggregate(events, [], NOW, minutes=30)
    assert len(hexes) == 1 and hexes[0]["n_affected"] == 1 and hexes[0]["colour"] == "amber"
    assert aggregate(events, [], NOW, minutes=60)[0]["n_affected"] == 2


def test_resolution_8_and_geojson_ring():
    c = cell_of(*MARINA)
    assert h3.get_resolution(c) == 8
    geo = to_geojson(aggregate([make_event("devA0000", ago(1), *MARINA, "jam", 0.9)], [], NOW))
    ring = geo["features"][0]["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1] and len(ring) == 7
    lon, lat = ring[0]
    assert 55.0 < lon < 55.3 and 25.0 < lat < 25.2                     # GeoJSON order is [lon, lat]


def test_store_deletes_after_24h():
    store = HeatmapStore()
    store.add_event(make_event("devA0000", NOW - timedelta(hours=25), *MARINA, "jam", 0.9))
    store.add_event(make_event("devB0000", ago(1), *MARINA, "jam", 0.9))
    store.add_ping(make_ping("devC0000", NOW - timedelta(hours=30), *MARINA))
    events, pings = store.snapshot(NOW)
    assert [e.device_hash for e in events] == ["devB0000"] and pings == []
