"""TrueFix API (spec Step 8). This phase: /health, /demo/trips, /demo/trips/{id}, /detect.

  uvicorn api.main:app --port 8000      then open http://localhost:8000

At startup it loads models/detector.joblib, the cached road graphs and the sea polygon
once, and precomputes the detector output for every trip in data/demo/ so the replay
never waits on the model. The web/ folder is served at / from the same app.
"""

from __future__ import annotations

import json
import math
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from truefix.detect import detect_trip
from truefix.features import build_road_index
from truefix.geo import load_road_edges, load_sea_polygon, to_utm

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models/detector.joblib"
DEMO_DIR = ROOT / "data/demo"
STATE: dict = {"bundle": None, "road_tree": None, "sea": None, "demo_index": [], "demo": {}}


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


# ---------------------------------------------------------------- helpers (no maths beyond glue)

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
    out = detect_trip(STATE["bundle"], raw, STATE["road_tree"], STATE["sea"])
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


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if MODEL_PATH.exists():
        STATE["bundle"] = joblib.load(MODEL_PATH)
    graphs = sorted((ROOT / "data/cache").glob("*.graphml"))
    STATE["road_tree"] = build_road_index(load_road_edges(graphs)) if graphs else None
    STATE["sea"] = load_sea_polygon(ROOT / "data/areas/sea.geojson")
    if STATE["bundle"] is not None:
        precompute_demo()
    yield


# ---------------------------------------------------------------- app

app = FastAPI(title="TrueFix API", version="0.4", lifespan=lifespan)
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


# Static pages last, so the API routes above take precedence.
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
