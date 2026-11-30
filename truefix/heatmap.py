"""Interference heatmap (spec Step 7): H3 aggregation of anonymous reports.

Events (7.1) carry the CORRECTED position, never the spoofed fix. Positions are rounded
and reduced to an H3 cell when stored, so no trip is ever kept (7.3). Pure functions do
the aggregation; HeatmapStore is a small thread-safe in-memory list with 24 h expiry.
No API code here: api/main.py owns the endpoints.
"""

from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import h3

H3_RES = 8                    # ~0.7 km^2 per cell
WINDOW_MIN = 30               # default aggregation window
RETENTION = timedelta(hours=24)
RED_SCORE, RED_MIN_DEVICES = 0.3, 3
AMBER_SCORE = 0.1
ROUND_DP = 3                  # ~110 m: stored positions are coarse on purpose (7.3)


@dataclass(frozen=True)
class Event:
    device_hash: str
    t: datetime
    cell: str
    attack_type: str
    p_attack: float


@dataclass(frozen=True)
class Ping:
    device_hash: str
    t: datetime
    cell: str


def as_utc(t: datetime | str) -> datetime:
    """ISO string or datetime -> timezone-aware UTC datetime (naive input is taken as UTC)."""
    t = datetime.fromisoformat(t) if isinstance(t, str) else t
    return (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


def cell_of(lat: float, lon: float, res: int = H3_RES) -> str:
    """H3 v4 cell of a rounded WGS84 position."""
    return h3.latlng_to_cell(round(float(lat), ROUND_DP), round(float(lon), ROUND_DP), res)


def make_event(device_hash: str, t, est_lat: float, est_lon: float, attack_type: str, p_attack: float) -> Event:
    return Event(device_hash, as_utc(t), cell_of(est_lat, est_lon), attack_type, float(p_attack))


def make_ping(device_hash: str, t, lat: float, lon: float) -> Ping:
    return Ping(device_hash, as_utc(t), cell_of(lat, lon))


def recent(items, now: datetime, max_age: timedelta) -> list:
    """Items with now - max_age <= t <= now."""
    lo = now - max_age
    return [i for i in items if lo <= i.t <= now]


def colour(score: float, n_affected: int) -> str | None:
    """7.2 step 5: red needs score >= 0.3 AND >= 3 reporting devices; amber if score >= 0.1."""
    if score >= RED_SCORE and n_affected >= RED_MIN_DEVICES:
        return "red"
    if score >= AMBER_SCORE:
        return "amber"
    return None


def aggregate(events, pings, now: datetime, minutes: float = WINDOW_MIN) -> list[dict]:
    """Per-hexagon stats over the last `minutes`.

    score = unique devices with an attack event / unique active devices, where a device is
    active in a cell if it pinged there or reported from there in the window.
    """
    window = timedelta(minutes=minutes)
    affected: dict[str, set] = {}
    active: dict[str, set] = {}
    types: dict[str, Counter] = {}
    for e in recent(events, now, window):
        affected.setdefault(e.cell, set()).add(e.device_hash)
        active.setdefault(e.cell, set()).add(e.device_hash)
        types.setdefault(e.cell, Counter())[e.attack_type] += 1
    for p in recent(pings, now, window):
        active.setdefault(p.cell, set()).add(p.device_hash)

    out = []
    for cell, devs in active.items():
        n_aff = len(affected.get(cell, ()))
        score = n_aff / len(devs)
        top = types[cell].most_common(1)[0][0] if cell in types else None
        out.append({"cell": cell, "score": score, "n_affected": n_aff, "n_active": len(devs),
                    "colour": colour(score, n_aff), "top_attack_type": top})
    return sorted(out, key=lambda h: h["cell"])


def to_geojson(hexes: list[dict]) -> dict:
    """FeatureCollection of hexagon polygons ([lon, lat] rings, closed) with the stats as properties."""
    feats = []
    for h in hexes:
        ring = [[lng, lat] for lat, lng in h3.cell_to_boundary(h["cell"])]
        ring.append(ring[0])
        feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                      "properties": {k: v for k, v in h.items()}})
    return {"type": "FeatureCollection", "features": feats}


class HeatmapStore:
    """In-memory events and pings, deleted after 24 h (7.3). Thread-safe."""

    def __init__(self, retention: timedelta = RETENTION):
        self.retention = retention
        self._events: list[Event] = []
        self._pings: list[Ping] = []
        self._lock = threading.Lock()

    def add_event(self, event: Event) -> None:
        with self._lock:
            self._events.append(event)

    def add_ping(self, ping: Ping) -> None:
        with self._lock:
            self._pings.append(ping)

    def snapshot(self, now: datetime) -> tuple[list[Event], list[Ping]]:
        """Drop anything older than the retention period, return copies of what is left."""
        with self._lock:
            self._events = [e for e in self._events if e.t >= now - self.retention]
            self._pings = [p for p in self._pings if p.t >= now - self.retention]
            return list(self._events), list(self._pings)

    def clear(self) -> None:
        with self._lock:
            self._events, self._pings = [], []
