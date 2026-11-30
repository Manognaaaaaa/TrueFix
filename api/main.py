"""TrueFix API (spec Steps 7-8).

  uvicorn api.main:app --port 8000      then open http://localhost:8000

Endpoints: /health, /demo/trips, /demo/trips/{id}, POST /detect, POST /report, POST /ping,
GET /heatmap, POST /demo/run_fleet, GET /demo/fleet, WS /ws/live.

At startup it loads models/detector.joblib, the cached road graphs (road index + directed
road network for the road-constrained fallback) and the sea polygon once, and precomputes
the detector output for every trip in data/demo/ so the replay never waits on the model.
Heatmap events live in memory only (24 h expiry). The web/ folder is served at /.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import secrets
import threading
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from scripts.simulate_fleet import N_RIDERS, PING_EVERY_S, REPORT_EVERY_S, ZONES, run_fleet
from truefix.detect import Detector, detect_trip, prepare_rows, score_rows
from truefix.features import LONG_W
from truefix.fallback import build_road_net
from truefix.features import build_road_index
from truefix.geo import load_road_edges, load_road_graph, load_sea_polygon, to_utm
from truefix.heatmap import HeatmapStore, aggregate, make_event, make_ping, to_geojson

LOG = logging.getLogger("truefix.api")
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models/detector.joblib"
DEMO_DIR = ROOT / "data/demo"
STATE: dict = {"bundle": None, "road_tree": None, "road_net": None, "graphs": {}, "sea": None,
               "demo_index": [], "demo": {}}
STORE = HeatmapStore()
FLEET: dict = {"running": False, "riders_done": 0, "riders_total": 0, "events": 0, "pings": 0, "error": None}
FLEET_LOCK = threading.Lock()


# ---------------------------------------------------------------- schemas

class Row(BaseModel):
    """One 1 Hz row, Step 2.5 schema without truth columns. lat/lon/accuracy may be null (no fix)."""
    t: float
    lat: float | None = None
    lon: float | None = None
    gps_speed: float | None = None
    gps_bearing: float | None = None
    accuracy: float | None = None
    acc_fwd: float = 0.0
    acc_energy: float = 0.0
    gyro_z: float = 0.0
    compass: float | None = None


class Result(BaseModel):
    t: float
    lat: float | None = None
    lon: float | None = None
    flag: bool
    attack_type: str | None = None
    p_attack: float
    reason: str | None = None
    in_attack_mode: bool
    mode: str = Field(description="gps, road_dr or sensor_only")
    est_lat: float | None = None
    est_lon: float | None = None
    conf_radius_m: float | None = None
    seconds_in_attack: int = 0


class DemoResult(Result):
    true_lat: float | None = None
    true_lon: float | None = None
    label: str = Field(description="injected ground truth for this second")
    raw_err_m: float | None = Field(None, description="raw GPS distance to the true position (UTM m)")
    est_err_m: float | None = Field(None, description="TrueFix distance to the true position (UTM m)")


class DemoTrip(BaseModel):
    trip_id: str
    title: str
    attack_types: list[str]
    duration_s: int


class DemoTripDetail(DemoTrip):
    rows: list[DemoResult]


class Health(BaseModel):
    status: str
    model_loaded: bool


class Report(BaseModel):
    """Step 7.1 event. est_lat/est_lon must be TrueFix's corrected position, not the raw GPS fix."""
    device_hash: str = Field(min_length=8, max_length=128)
    t: datetime
    est_lat: float = Field(ge=-90, le=90)
    est_lon: float = Field(ge=-180, le=180)
    attack_type: Literal["jam", "spoof_jump", "spoof_drift", "freeze"]
    p_attack: float = Field(ge=0, le=1)


class PingIn(BaseModel):
    device_hash: str = Field(min_length=8, max_length=128)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    t: datetime | None = None


class Ok(BaseModel):
    ok: bool


class FleetStatus(BaseModel):
    running: bool
    riders_done: int
    riders_total: int
    events: int
    pings: int
    error: str | None = None
    zones: list[dict]
    note: str = "Simulated fleet; interference zones planted on purpose to test the aggregation."


# ---------------------------------------------------------------- helpers (glue only)

def _clean(v):
    """NaN/inf/numpy -> JSON-safe Python values."""
    if v is None:
        return None
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(float(v)) else float(v)
    return v


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: _clean(v) for k, v in r.items()} for r in df.to_dict("records")]


def _dist_m(lat_a, lon_a, lat_b, lon_b) -> np.ndarray:
    """Distance in UTM meters (spec 1.4); NaN where either point is missing."""
    xa, ya = to_utm(lat_a, lon_a)
    xb, yb = to_utm(lat_b, lon_b)
    return np.hypot(np.asarray(xa) - np.asarray(xb), np.asarray(ya) - np.asarray(yb))


def run(raw: pd.DataFrame) -> pd.DataFrame:
    out = detect_trip(STATE["bundle"], raw, STATE["road_tree"], STATE["sea"], STATE["road_net"])
    return out.merge(raw[["t", "lat", "lon"]], on="t", how="left")


def precompute_demo() -> None:
    index_path = DEMO_DIR / "demo_trips.json"
    STATE["demo_index"] = json.loads(index_path.read_text()) if index_path.exists() else []
    for meta in STATE["demo_index"]:
        raw = pd.read_parquet(DEMO_DIR / f"{meta['trip_id']}.parquet")
        out = run(raw.drop(columns=["true_lat", "true_lon", "label"]))
        out = out.merge(raw[["t", "true_lat", "true_lon", "label"]], on="t", how="left")
        out["raw_err_m"] = _dist_m(out["lat"], out["lon"], out["true_lat"], out["true_lon"])
        out["est_err_m"] = _dist_m(out["est_lat"], out["est_lon"], out["true_lat"], out["true_lon"])
        STATE["demo"][meta["trip_id"]] = _records(out)


def _fleet_worker(n_riders: int) -> None:
    def on_rider(events, pings):
        for p in pings:
            STORE.add_ping(make_ping(p["device_hash"], p["t"], p["lat"], p["lon"]))
        for e in events:
            STORE.add_event(make_event(e["device_hash"], e["t"], e["est_lat"], e["est_lon"],
                                       e["attack_type"], e["p_attack"]))
        with FLEET_LOCK:
            FLEET["riders_done"] += 1
            FLEET["events"] += len(events)
            FLEET["pings"] += len(pings)

    assets = {k: STATE[k] for k in ("graphs", "bundle", "road_tree", "road_net", "sea")}
    try:
        run_fleet(assets, n_riders, on_rider=on_rider)
    except Exception as exc:  # report in /demo/fleet instead of killing the server
        FLEET["error"] = repr(exc)
    finally:
        FLEET["running"] = False


LIVE_BUFFER = LONG_W + 1   # current second + 30 before it: longest feature window and the 30 s DR horizon
DEVICE_HASH_RE = re.compile(r"^[0-9a-f]{16,128}$")


class LiveSession:
    """Per-WebSocket state (Step 8.1): the last rows, a Detector (hysteresis, last trusted fix,
    road-constrained fallback) and when this device last reported / pinged."""

    def __init__(self, device_hash: str):
        self.device_hash = device_hash
        self.rows: deque = deque(maxlen=LIVE_BUFFER)
        self.det = Detector(STATE["bundle"], STATE["road_net"])
        self.last_report_t: float | None = None
        self.last_ping_t: float | None = None

    def step(self, row: dict) -> dict:
        """One phone row in, one result out (same fields as /detect, plus `reported`)."""
        if self.rows and row["t"] <= self.rows[-1]["t"]:
            raise ValueError("t must increase by one row per second")
        self.rows.append(row)
        buf = pd.DataFrame(list(self.rows)).astype(float)
        feats = prepare_rows(STATE["bundle"], buf, STATE["road_tree"], STATE["sea"])
        last = feats.iloc[[-1]]
        p, top, _ = score_rows(STATE["bundle"], last)
        out = {"t": row["t"], "lat": row["lat"], "lon": row["lon"],
               **self.det.step(last.iloc[0].to_dict(), float(p[0]), str(top[0]))}
        out["reported"] = self._report(out)
        self._ping(out)
        return {k: _clean(v) for k, v in out.items()}

    def _has_est(self, out) -> bool:
        return out["est_lat"] is not None and math.isfinite(out["est_lat"]) and math.isfinite(out["est_lon"])

    def _report(self, out: dict) -> bool:
        """Step 7.1: an event when attack mode starts, then every 30 s, with the CORRECTED position."""
        if not out["in_attack_mode"]:
            self.last_report_t = None
            return False
        due = self.last_report_t is None or out["t"] - self.last_report_t >= REPORT_EVERY_S
        if not (due and self._has_est(out)):
            return False
        STORE.add_event(make_event(self.device_hash, datetime.now(timezone.utc), out["est_lat"], out["est_lon"],
                                   out["attack_type"], out["p_attack"]))
        self.last_report_t = out["t"]
        return True

    def _ping(self, out: dict) -> None:
        """Step 7.2: 'active here' every 5 minutes, at TrueFix's position (never the raw spoofed fix)."""
        if (self.last_ping_t is None or out["t"] - self.last_ping_t >= PING_EVERY_S) and self._has_est(out):
            STORE.add_ping(make_ping(self.device_hash, datetime.now(timezone.utc), out["est_lat"], out["est_lon"]))
            self.last_ping_t = out["t"]


def _server_device_hash() -> str:
    """7.3 fallback when the phone sends none: SHA-256 of a random ID plus today's date."""
    day = datetime.now(timezone.utc).date().isoformat()
    return hashlib.sha256(secrets.token_bytes(16) + day.encode()).hexdigest()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if MODEL_PATH.exists():
        STATE["bundle"] = joblib.load(MODEL_PATH)
    paths = sorted((ROOT / "data/cache").glob("*.graphml"))
    if not paths:
        LOG.warning("No road graphs in data/cache/: road features, the road-constrained fallback and the fleet "
                    "simulation are disabled. Run: python scripts/build_dataset.py --stage graphs")
    STATE["graphs"] = {p.stem: load_road_graph(p) for p in paths}
    STATE["road_tree"] = build_road_index(load_road_edges(paths)) if paths else None
    STATE["road_net"] = build_road_net(STATE["graphs"].values()) if paths else None
    STATE["sea"] = load_sea_polygon(ROOT / "data/areas/sea.geojson")
    if STATE["bundle"] is not None:
        precompute_demo()
    yield


# ---------------------------------------------------------------- app

app = FastAPI(title="TrueFix API", version="0.5", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health", response_model=Health)
def health() -> Health:
    return Health(status="ok", model_loaded=STATE["bundle"] is not None)


@app.get("/demo/trips", response_model=list[DemoTrip])
def demo_trips() -> list[dict]:
    return STATE["demo_index"]


@app.get("/demo/trips/{trip_id}", response_model=DemoTripDetail)
def demo_trip(trip_id: str) -> dict:
    meta = next((m for m in STATE["demo_index"] if m["trip_id"] == trip_id), None)
    if meta is None or trip_id not in STATE["demo"]:
        raise HTTPException(status_code=404, detail=f"unknown demo trip {trip_id!r}")
    return {**meta, "rows": STATE["demo"][trip_id]}


@app.post("/detect", response_model=list[Result])
def detect(rows: list[Row]) -> list[dict]:
    if STATE["bundle"] is None:
        raise HTTPException(status_code=503, detail="model not loaded; run scripts/train.py")
    if not rows:
        raise HTTPException(status_code=422, detail="send at least one row")
    raw = pd.DataFrame([r.model_dump() for r in rows]).astype(float)
    if raw["t"].duplicated().any():
        raise HTTPException(status_code=422, detail="duplicate t values; send one row per second")
    return _records(run(raw))


@app.post("/report", response_model=Ok)
def report(ev: Report) -> Ok:
    STORE.add_event(make_event(ev.device_hash, ev.t, ev.est_lat, ev.est_lon, ev.attack_type, ev.p_attack))
    return Ok(ok=True)


@app.post("/ping", response_model=Ok)
def ping(p: PingIn) -> Ok:
    STORE.add_ping(make_ping(p.device_hash, p.t or datetime.now(timezone.utc), p.lat, p.lon))
    return Ok(ok=True)


@app.get("/heatmap")
def heatmap(minutes: float = Query(30, gt=0, le=24 * 60)) -> dict:
    """GeoJSON FeatureCollection of H3 res-8 hexagons: score, colour, n_affected, n_active, top attack type."""
    now = datetime.now(timezone.utc)
    events, pings = STORE.snapshot(now)
    return to_geojson(aggregate(events, pings, now, minutes))


def _fleet_status() -> FleetStatus:
    with FLEET_LOCK:
        return FleetStatus(**FLEET, zones=list(ZONES))


@app.post("/demo/run_fleet", response_model=FleetStatus)
def demo_run_fleet(riders: int = Query(N_RIDERS, ge=1, le=1000)) -> FleetStatus:
    """Start the Step 7.4 fleet simulation in the background; hexagons fill in as riders finish."""
    if STATE["bundle"] is None or not STATE["graphs"]:
        raise HTTPException(status_code=503, detail="model or road graphs not loaded")
    with FLEET_LOCK:
        if not FLEET["running"]:
            STORE.clear()
            FLEET.update(running=True, riders_done=0, riders_total=riders, events=0, pings=0, error=None)
            threading.Thread(target=_fleet_worker, args=(riders,), daemon=True).start()
    return _fleet_status()


@app.get("/demo/fleet", response_model=FleetStatus)
def demo_fleet() -> FleetStatus:
    return _fleet_status()


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket, device_hash: str | None = None) -> None:
    """Live phone mode: one Step 2.5 row per second in (no truth columns), one result per second out."""
    await ws.accept()
    if STATE["bundle"] is None:
        await ws.send_json({"error": "model not loaded; run scripts/train.py"})
        await ws.close()
        return
    dh = device_hash.lower() if device_hash and DEVICE_HASH_RE.match(device_hash.lower()) else _server_device_hash()
    session = LiveSession(dh)
    try:
        while True:
            try:
                msg = json.loads(await ws.receive_text())
                row = Row.model_validate(msg).model_dump()
                out = await run_in_threadpool(session.step, row)
            except (ValueError, ValidationError) as exc:     # bad JSON, schema or time order
                await ws.send_json({"error": str(exc)[:300]})
                continue
            except Exception as exc:                        # never drop a live phone on one bad second
                LOG.exception("live row failed")
                await ws.send_json({"error": f"internal error: {type(exc).__name__}"})
                continue
            await ws.send_json(out)
    except WebSocketDisconnect:
        pass


# Static pages last, so the API routes above take precedence.
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
