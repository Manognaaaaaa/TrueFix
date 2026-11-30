"""Pick 4 held-out test trips for the replay demo and save them to data/demo/ (spec Steps 2.5, 9.1).

  python scripts/make_demo_trips.py

Only test-split trips are used (never seen in training or tau tuning):
  1. Marina trip with a spoof_jump whose fake point lies in the sea
  2. Downtown trip with the longest spoof_drift
  3. a trip with a freeze
  4. a fully clean trip
Writes data/demo/<trip_id>.parquet (Step 2.5 schema + attack_id, attack_start_t)
and data/demo/demo_trips.json (titles for the dropdown).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from truefix import RANDOM_SEED  # noqa: E402
from truefix.geo import load_sea_polygon, to_utm  # noqa: E402

KEEP = ["trip_id", "t", "lat", "lon", "gps_speed", "gps_bearing", "accuracy", "acc_fwd", "acc_energy",
        "gyro_z", "compass", "true_lat", "true_lon", "label", "attack_id", "attack_start_t"]
MAX_BYTES = 1_000_000


def attacks_table(trips: pd.DataFrame, sea) -> pd.DataFrame:
    """One row per attack: trip, type, duration, and whether its fixes are in the sea."""
    a = trips.dropna(subset=["attack_id"])
    out = a.groupby("attack_id").agg(trip_id=("trip_id", "first"), label=("label", "first"),
                                     dur=("t", "size")).reset_index()
    jumps = a[a["label"] == "spoof_jump"].dropna(subset=["lat"])
    x, y = to_utm(jumps["lat"].to_numpy(), jumps["lon"].to_numpy())
    in_sea = shapely.contains_xy(sea, x, y) if sea is not None else np.zeros(len(jumps), bool)
    sea_share = pd.Series(in_sea, index=jumps.index).groupby(jumps["attack_id"]).mean()
    out["in_sea"] = out["attack_id"].map(sea_share).fillna(0) > 0.9
    return out


def pick(attacks: pd.DataFrame, trips: pd.DataFrame, rng: np.random.Generator) -> list[tuple[str, str]]:
    """(trip_id, title) for the 4 demo trips."""
    n_attacks = attacks.groupby("trip_id").size()
    single = set(n_attacks[n_attacks == 1].index)             # one attack per trip reads clearest on stage
    def first(df, by=None):
        df = df.sort_values(by, ascending=False) if by else df.sort_values("trip_id")
        pref = df[df["trip_id"].isin(single)]
        if df.empty:
            raise SystemExit("no matching test trip found")
        return str((pref if len(pref) else df).iloc[0]["trip_id"])

    jump = first(attacks[(attacks.label == "spoof_jump") & attacks.in_sea & attacks.trip_id.str.startswith("marina")], "dur")
    drift = first(attacks[(attacks.label == "spoof_drift") & attacks.trip_id.str.startswith("downtown")], "dur")
    freeze = first(attacks[(attacks.label == "freeze") & ~attacks.trip_id.isin([jump, drift])], "dur")
    clean_ids = sorted(set(trips["trip_id"]) - set(attacks["trip_id"]))
    clean = clean_ids[int(rng.integers(len(clean_ids)))]
    area = lambda tid: "Marina" if tid.startswith("marina") else "Downtown"   # noqa: E731
    return [(jump, "Marina, spoof jump into sea"), (drift, "Downtown, slow drift"),
            (freeze, f"{area(freeze)}, freeze"), (clean, f"{area(clean)}, clean trip")]


def main() -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    processed = ROOT / "data/processed"
    splits = json.loads((processed / "splits.json").read_text())
    trips = pd.read_parquet(processed / "trips_injected.parquet")
    trips = trips[trips["trip_id"].isin(splits["test"])]
    attacks = attacks_table(trips, load_sea_polygon(ROOT / "data/areas/sea.geojson"))

    out_dir = ROOT / "data/demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.parquet"):
        old.unlink()
    index = []
    for trip_id, title in pick(attacks, trips, rng):
        df = trips[trips["trip_id"] == trip_id][KEEP].sort_values("t")
        path = out_dir / f"{trip_id}.parquet"
        df.to_parquet(path, index=False)
        size = path.stat().st_size
        if size > MAX_BYTES:
            raise SystemExit(f"{path} is {size} bytes, over the 1 MB limit")
        types = sorted(set(df["label"]) - {"clean"})
        index.append({"trip_id": trip_id, "title": title, "attack_types": types,
                      "duration_s": int(df["t"].max() - df["t"].min() + 1)})
        print(f"{title:32s} {trip_id}  {len(df)} rows  attacks={types}  {size / 1024:.0f} KB")
    (out_dir / "demo_trips.json").write_text(json.dumps(index, indent=2))
    print(f"wrote {out_dir / 'demo_trips.json'}")


if __name__ == "__main__":
    main()
