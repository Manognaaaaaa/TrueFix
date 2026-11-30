"""Build the TrueFix dataset in stages.

  python scripts/build_dataset.py                    # all stages below, in order
  python scripts/build_dataset.py --stage graphs     # Step 2.1-2.2: road graphs + sea.geojson (needs internet once)
  python scripts/build_dataset.py --stage simulate   # Step 2.3: clean synthetic trips (Step 2.5 schema)
  python scripts/build_dataset.py --stage inject     # Step 3: split by trip + inject attacks
  python scripts/build_dataset.py --stage features   # Step 4: per-second feature tables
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


def stage_graphs(args) -> None:
    """Step 2.1 + 2.2: download and cache each area's road graph; build sea.geojson for Marina."""
    import geopandas as gpd
    import osmnx as ox
    from shapely.geometry import box

    from truefix.geo import UTM40N, WGS84, download_coastline, download_road_graph, sea_polygon_from_coastline, to_utm

    areas = json.loads(Path(args.areas).read_text())
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    ox.settings.cache_folder = str(cache / "osmnx")   # keep osmnx's HTTP cache inside gitignored data/cache
    for name, area in areas.items():
        path = cache / f"{name}.graphml"
        if path.exists() and not args.force:
            G = ox.load_graphml(path)
            print(f"{name}: cached {path} ({len(G.nodes)} nodes, {len(G.edges)} edges)")
        else:
            t0 = time.perf_counter()
            G = download_road_graph(area)
            ox.save_graphml(G, path)
            print(f"{name}: downloaded {len(G.nodes)} nodes, {len(G.edges)} edges -> {path} "
                  f"({time.perf_counter() - t0:.1f}s)")

        if "sea_bbox" in area and Path(args.sea).exists() and not args.force:
            print(f"{name}: sea polygon already in {args.sea} (committed; --force rebuilds it)")
        elif "sea_bbox" in area:
            sb = area["sea_bbox"]
            x0, y0 = to_utm(sb["south"], sb["west"])
            x1, y1 = to_utm(sb["north"], sb["east"])
            bbox_utm = box(float(x0), float(y0), float(x1), float(y1))
            edges = ox.graph_to_gdfs(G, nodes=False, fill_edge_geometry=True)
            sea = sea_polygon_from_coastline(download_coastline(sb), bbox_utm, edges.geometry.to_list())
            if sea is None:
                print(f"{name}: WARNING could not build a sea polygon from OSM coastline")
                continue
            nodes = ox.graph_to_gdfs(G, edges=False)
            inside = int(nodes.within(sea).sum())
            out = gpd.GeoDataFrame({"name": [f"{name}_sea"]}, geometry=[sea.simplify(20)], crs=UTM40N).to_crs(WGS84)
            out.to_file(args.sea, driver="GeoJSON")
            print(f"{name}: sea polygon {sea.area / 1e6:.1f} km^2, road nodes inside: {inside} -> {args.sea}")


def stage_simulate(args) -> None:
    """Step 2.3: synthetic clean trips on each cached road graph -> trips_clean.parquet."""
    from truefix.geo import load_road_graph
    from truefix.simulate import simulate_trips

    areas = json.loads(Path(args.areas).read_text())
    rng = np.random.default_rng(RANDOM_SEED)
    parts = []
    for name in areas:
        t0 = time.perf_counter()
        G = load_road_graph(Path(args.cache_dir) / f"{name}.graphml")
        df = simulate_trips(G, args.trips_per_area, rng, prefix=name)
        parts.append(df)
        dur = df.groupby("trip_id")["t"].max() + 1
        print(f"{name}: {df['trip_id'].nunique()} trips, {len(df)} rows, trip length "
              f"{dur.min() / 60:.1f}-{dur.max() / 60:.1f} min ({time.perf_counter() - t0:.1f}s)")
    trips = pd.concat(parts, ignore_index=True)[SCHEMA]
    out = Path(args.clean_trips)
    out.parent.mkdir(parents=True, exist_ok=True)
    trips.to_parquet(out, index=False)
    print(f"total: {trips['trip_id'].nunique()} trips, {len(trips)} rows -> {out}")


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
    p.add_argument("--stage", default="all", choices=["all", "graphs", "simulate", "inject", "features"])
    p.add_argument("--areas", default=str(ROOT / "data/areas/areas.json"))
    p.add_argument("--trips-per-area", type=int, default=400)
    p.add_argument("--force", action="store_true", help="re-download cached graphs")
    p.add_argument("--clean-trips", default=str(ROOT / "data/processed/trips_clean.parquet"))
    p.add_argument("--processed-dir", default=str(ROOT / "data/processed"))
    p.add_argument("--cache-dir", default=str(ROOT / "data/cache"))
    p.add_argument("--graphs", nargs="*", help="graphml files (default: all in --cache-dir)")
    p.add_argument("--sea", default=str(ROOT / "data/areas/sea.geojson"))
    args = p.parse_args()

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    stages = {"graphs": stage_graphs, "simulate": stage_simulate, "inject": stage_inject, "features": stage_features}
    for name in (stages if args.stage == "all" else [args.stage]):
        print(f"--- stage: {name}")
        stages[name](args)


if __name__ == "__main__":
    main()
