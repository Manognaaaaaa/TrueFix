"""Build the TrueFix dataset in stages.

  python scripts/build_dataset.py --stage inject     # Step 3: split by trip + inject attacks
  python scripts/build_dataset.py --stage features   # Step 4: per-second feature tables

Input of the inject stage is the clean synthetic trips from Step 2
(data/processed/trips_clean.parquet, Step 2.5 schema). That file is produced by
the Step 2 simulate stage, which is not part of this script yet.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from truefix import RANDOM_SEED  # noqa: E402
from truefix.features import build_features, build_road_index, tune_imu_threshold  # noqa: E402
from truefix.geo import load_road_edges, load_sea_polygon  # noqa: E402
from truefix.inject import drift_share, inject_dataset, split_trips  # noqa: E402

SCHEMA = ["trip_id", "t", "lat", "lon", "gps_speed", "gps_bearing", "accuracy", "acc_fwd",
          "acc_energy", "gyro_z", "compass", "true_lat", "true_lon", "label"]


def stage_inject(args) -> None:
    src = Path(args.clean_trips)
    if not src.exists():
        sys.exit(f"Missing {src}. Generate the clean synthetic trips (Step 2) first.")
    trips = pd.read_parquet(src)
    missing = [c for c in SCHEMA if c not in trips.columns]
    if missing:
        sys.exit(f"{src} is missing Step 2.5 columns: {missing}")

    rng = np.random.default_rng(RANDOM_SEED)
    splits = split_trips(trips["trip_id"].unique(), rng)
    sea = load_sea_polygon(args.sea)
    injected = inject_dataset(trips, splits, rng, sea_polygon=sea)

    out_dir = Path(args.processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "splits.json").write_text(json.dumps(splits, indent=2))
    injected.to_parquet(out_dir / "trips_injected.parquet", index=False)

    attacks = injected.dropna(subset=["attack_id"]).drop_duplicates("attack_id")
    n_clean_trips = int(injected.groupby("trip_id")["attack_id"].apply(lambda s: s.isna().all()).sum())
    print(f"sea polygon: {'loaded' if sea is not None else 'not found, jumps go 50-300 km away'}")
    print(f"trips: {injected['trip_id'].nunique()}  rows: {len(injected)}  clean trips: {n_clean_trips}")
    print("split sizes:", {k: len(v) for k, v in splits.items()})
    print(f"attacks: {len(attacks)}  drift share: {drift_share(injected):.3f}")
    print("attacks per type:", attacks["label"].value_counts().to_dict())
    print("rows per label:", injected["label"].value_counts().to_dict())
    print(f"wrote {out_dir / 'trips_injected.parquet'} and {out_dir / 'splits.json'}")


def stage_features(args) -> None:
    out_dir = Path(args.processed_dir)
    trips = pd.read_parquet(out_dir / "trips_injected.parquet")
    splits = json.loads((out_dir / "splits.json").read_text())

    graphs = sorted(Path(p) for p in args.graphs) if args.graphs else sorted(Path(args.cache_dir).glob("*.graphml"))
    t0 = time.perf_counter()
    lines = load_road_edges(graphs)
    tree = build_road_index(lines)
    print(f"road edges: {len(lines)} from {len(graphs)} graph(s) ({time.perf_counter() - t0:.1f}s)")
    if tree is None:
        print("WARNING: no road graph found, dist_to_road will be NaN")
    sea = load_sea_polygon(args.sea)

    train_trips = trips[trips["trip_id"].isin(splits["train"])]
    imu_thr = tune_imu_threshold(train_trips)
    (out_dir / "feature_params.json").write_text(json.dumps({"imu_threshold": imu_thr}, indent=2))
    print(f"imu_moving threshold (tuned on clean train trips): {imu_thr:.4f} m/s^2")

    for name in ("train", "val", "test"):
        t1 = time.perf_counter()
        part = trips[trips["trip_id"].isin(splits[name])]
        feats = build_features(part, tree, sea, imu_thr)
        path = out_dir / f"features_{name}.parquet"
        feats.to_parquet(path, index=False)
        print(f"{name}: {feats['trip_id'].nunique()} trips, {len(feats)} rows, "
              f"{feats.shape[1]} columns -> {path} ({time.perf_counter() - t1:.1f}s)")
    print(f"features stage total: {time.perf_counter() - t0:.1f}s")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=["inject", "features"])
    p.add_argument("--clean-trips", default=str(ROOT / "data/processed/trips_clean.parquet"))
    p.add_argument("--processed-dir", default=str(ROOT / "data/processed"))
    p.add_argument("--cache-dir", default=str(ROOT / "data/cache"))
    p.add_argument("--graphs", nargs="*", help="graphml files (default: all in --cache-dir)")
    p.add_argument("--sea", default=str(ROOT / "data/areas/sea.geojson"))
    args = p.parse_args()

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    {"inject": stage_inject, "features": stage_features}[args.stage](args)


if __name__ == "__main__":
    main()
