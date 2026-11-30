"""Train the TrueFix detector (spec Step 5) and save models/detector.joblib.

  python scripts/train.py

Inputs (from scripts/build_dataset.py):
  data/processed/features_train.parquet, features_val.parquet
  data/processed/trips_injected.parquet   (raw columns, for the hysteresis replay)
  data/processed/feature_params.json      (imu_moving threshold, copied into the bundle)

Trains on train only, chooses tau on val only, prints validation metrics.
The test split is never read here.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from truefix import RANDOM_SEED  # noqa: E402
from truefix.detect import (  # noqa: E402
    CLASSES, TARGET_RECALL, apply_rules_frame, choose_threshold, decide, if_fill_values, if_score,
    p_attack_and_type, percentile_table, run_detector, train_classifier, train_isolation_forest,
)
from truefix.features import FEATURE_COLUMNS  # noqa: E402


def report(title: str, y_true, y_pred) -> None:
    print(f"\n== {title} ==")
    print(classification_report(y_true, y_pred, labels=CLASSES, digits=3, zero_division=0))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed-dir", default=str(ROOT / "data/processed"))
    p.add_argument("--out", default=str(ROOT / "models/detector.joblib"))
    p.add_argument("--skip-hysteresis", action="store_true", help="skip the per-second replay on val")
    args = p.parse_args()

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    t0 = time.perf_counter()
    d = Path(args.processed_dir)
    train = pd.read_parquet(d / "features_train.parquet")
    val = pd.read_parquet(d / "features_val.parquet")
    params_path = d / "feature_params.json"
    feature_params = json.loads(params_path.read_text()) if params_path.exists() else {}
    print(f"train: {train['trip_id'].nunique()} trips, {len(train)} rows | "
          f"val: {val['trip_id'].nunique()} trips, {len(val)} rows")
    print("train rows per label:", train["label"].value_counts().to_dict())

    X_tr, X_val = train[FEATURE_COLUMNS], val[FEATURE_COLUMNS]
    clean_tr = train["label"] == "clean"

    # Layer B: Isolation Forest on clean training rows only
    t1 = time.perf_counter()
    fill = if_fill_values(X_tr[clean_tr])
    iso = train_isolation_forest(X_tr[clean_tr], fill)
    ifs_tr, ifs_val = if_score(iso, X_tr, fill), if_score(iso, X_val, fill)
    print(f"\nisolation forest: {int(clean_tr.sum())} clean rows ({time.perf_counter() - t1:.1f}s)")

    # Layer C: classifier on features + if_score
    t1 = time.perf_counter()
    all_nan = [c for c in FEATURE_COLUMNS if X_tr[c].isna().all()]
    if all_nan:   # e.g. dist_to_road when no road graph was cached; the classifier cannot bin it
        print(f"WARNING: dropping all-NaN features from the classifier: {all_nan}")
    model_features = [c for c in FEATURE_COLUMNS if c not in all_nan] + ["if_score"]
    clf = train_classifier(X_tr.assign(if_score=ifs_tr)[model_features], train["label"])
    print(f"classifier: {len(model_features)} inputs, classes {list(clf.classes_)} "
          f"({time.perf_counter() - t1:.1f}s)")

    # Step 5.4: tau on validation only
    proba_val = clf.predict_proba(X_val.assign(if_score=ifs_val)[model_features])
    p_val, top_val = p_attack_and_type(proba_val, clf.classes_)
    y_val = val["label"].to_numpy()
    tau = choose_threshold(p_val, y_val)
    is_attack = y_val != "clean"
    print(f"\ntau = {tau:.4f}  (target per-second val recall >= {TARGET_RECALL}; classifier-only attack recall "
          f"on val at tau: {recall_score(is_attack, p_val >= tau):.3f})")

    # Validation metrics, per second
    report("val: classifier argmax (no rules, no tau)", y_val, clf.classes_[proba_val.argmax(axis=1)])
    rules_val = apply_rules_frame(val)
    fused = decide(rules_val.to_numpy(), p_val, top_val, tau)
    report("val: rules + classifier at tau (per second, before hysteresis)", y_val, fused)

    pct = percentile_table(X_tr[clean_tr])
    bundle = {
        "isolation_forest": iso,
        "if_fill": fill,
        "classifier": clf,
        "tau": tau,
        "target_recall": TARGET_RECALL,
        "features": list(FEATURE_COLUMNS),
        "model_features": model_features,
        "percentiles": pct,                 # rows p50 / p95, clean training rows (Step 5.6)
        "feature_params": feature_params,
        "random_seed": RANDOM_SEED,
    }

    if not args.skip_hysteresis:
        t1 = time.perf_counter()
        raw = pd.read_parquet(d / "trips_injected.parquet")
        extra = [c for c in ["lat", "lon", "gps_speed", "gps_bearing", "acc_fwd", "acc_energy",
                             "gyro_z", "compass"] if c not in val.columns]
        rows = val.merge(raw[["trip_id", "t"] + extra], on=["trip_id", "t"], how="left")
        res = pd.concat([run_detector(bundle, g) for _, g in rows.groupby("trip_id", sort=True)],
                        ignore_index=True)
        res = res.merge(rows[["trip_id", "t", "label"]], on=["trip_id", "t"])
        pred = np.where(res["in_attack_mode"], res["attack_type"].fillna("clean"), "clean")
        report("val: full detector after hysteresis (per second)", res["label"], pred)
        print(f"hysteresis replay: {time.perf_counter() - t1:.1f}s")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out)
    print(f"\nsaved {out} ({out.stat().st_size / 1e6:.1f} MB); total {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
