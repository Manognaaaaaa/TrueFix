"""Evaluate the full TrueFix system (spec Step 10). One command writes every table and figure.

  python scripts/evaluate.py

Runs rules + Isolation Forest + classifier + hysteresis + road-constrained fallback second by
second (the same detect.py code path as the API) on:
  - the synthetic test split (trips never used for training or for choosing tau),
  - the real-sensor test set, if data/processed/real_test.parquet exists,
  - the clean-only trips of each set, for false alarms per hour.
Nothing is tuned here: tau comes from validation (train.py), the IF-only baseline uses the
Isolation Forest's own contamination threshold fitted on clean training rows.

Writes results/metrics.json and results/figures/*.png, and prints Markdown tables.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from truefix import RANDOM_SEED  # noqa: E402
from truefix.detect import CLASSES, prepare_rows, run_detector, score_rows  # noqa: E402
from truefix.fallback import build_road_net  # noqa: E402
from truefix.features import build_road_index  # noqa: E402
from truefix.geo import load_road_edges, load_road_graph, load_sea_polygon, to_utm  # noqa: E402

ATTACKS = ["jam", "spoof_jump", "spoof_drift", "freeze"]
SYSTEMS = ["Rules only", "Isolation Forest only", "Classifier only", "Rules + IF + classifier (TrueFix)"]
BUCKETS = [(0, 30, "0 to 30 s"), (30, 60, "30 to 60 s"), (60, 120, "60 to 120 s"), (120, np.inf, "over 120 s")]
TRUTH_COLS = ["true_lat", "true_lon", "label", "attack_id", "attack_start_t"]
MIN_SAMPLES_PER_SECOND = 30          # error-vs-time curve: drop seconds with fewer attacks than this
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"

DEFINITIONS = {
    "per_second": "after hysteresis: a second is predicted as attack_type while TrueFix is in attack mode, else clean",
    "event_detection_rate": "share of injected attacks with at least one second in attack mode inside the attack",
    "time_to_detect_s": "first second in attack mode minus attack start, detected attacks only",
    "false_alarms_per_hour": "entries into attack mode on clean-only trips / hours of clean-only driving",
    "ablation_macro_f1": "macro F1 over {clean, attack} per second after hysteresis (the IF cannot name attack types)",
    "drift_recall": "share of spoof_drift seconds in attack mode",
    "isolation_forest_only": "flag = IsolationForest.decision_function < 0 (its contamination=0.02 threshold from clean training rows)",
    "raw_gps_error": "distance from the phone's GPS fix to the true position, last fix held when the fix is missing",
    "position_bucket": "by the total duration of the attack the second belongs to",
    "distances": "UTM zone 40N meters",
}


# ================================================================ running the system

def load_assets() -> dict:
    paths = sorted((ROOT / "data/cache").glob("*.graphml"))
    graphs = [load_road_graph(p) for p in paths]
    return {"bundle": joblib.load(ROOT / "models/detector.joblib"),
            "road_tree": build_road_index(load_road_edges(paths)),
            "road_net": build_road_net(graphs),
            "sea": load_sea_polygon(ROOT / "data/areas/sea.geojson")}


def run_trip(assets: dict, raw: pd.DataFrame, ablation: bool) -> dict[str, pd.DataFrame]:
    """Every system on one trip. The truth columns are dropped before the detector sees the data."""
    b = assets["bundle"]
    rows = prepare_rows(b, raw.drop(columns=[c for c in TRUTH_COLS if c in raw.columns]),
                        assets["road_tree"], assets["sea"])
    p, top, ifs = score_rows(b, rows)
    out = {SYSTEMS[3]: run_detector(b, rows, assets["road_net"], p, top)}
    if ablation:
        n = len(rows)
        if_flag = ((ifs - b["isolation_forest"].offset_) < 0).astype(float)
        out[SYSTEMS[0]] = run_detector(b, rows, None, np.full(n, -1.0), top)
        out[SYSTEMS[1]] = run_detector(b, rows, None, if_flag, np.full(n, "anomaly", dtype=object),
                                       tau=0.5, use_rules=False)
        out[SYSTEMS[2]] = run_detector(b, rows, None, p, top, use_rules=False)
    return out


def run_set(assets: dict, trips: pd.DataFrame, ablation: bool) -> dict[str, pd.DataFrame]:
    """Per-second results for every trip, joined back to the truth."""
    parts: dict[str, list] = {}
    for _, raw in trips.groupby("trip_id", sort=True):
        raw = raw.sort_values("t").reset_index(drop=True)
        for system, res in run_trip(assets, raw, ablation).items():
            parts.setdefault(system, []).append(res.merge(raw[["trip_id", "t", "lat", "lon"] + TRUTH_COLS],
                                                          on=["trip_id", "t"], how="left"))
    return {s: pd.concat(v, ignore_index=True) for s, v in parts.items()}


# ================================================================ metrics (pure)

def predicted(res: pd.DataFrame) -> np.ndarray:
    return np.where(res["in_attack_mode"], res["attack_type"].fillna("attack"), "clean")


def clean_trip_mask(res: pd.DataFrame) -> pd.Series:
    return res.groupby("trip_id")["label"].transform(lambda s: (s == "clean").all())


def false_alarms(res: pd.DataFrame) -> dict:
    clean = res[clean_trip_mask(res)]
    am = clean["in_attack_mode"].astype(bool)
    entries = int((am & ~am.groupby(clean["trip_id"]).shift(fill_value=False)).sum())
    hours = len(clean) / 3600.0
    return {"clean_trips": int(clean["trip_id"].nunique()), "clean_hours": round(hours, 3),
            "false_alarm_entries": entries, "false_alarms_per_hour": entries / hours if hours else None,
            "share_of_clean_seconds_in_attack_mode": float(am.mean()) if len(am) else None}


def attack_events(res: pd.DataFrame) -> pd.DataFrame:
    """One row per injected attack: type, duration, detected?, time to detect."""
    a = res.dropna(subset=["attack_id"])
    rows = []
    for aid, g in a.groupby("attack_id"):
        hit = g.loc[g["in_attack_mode"].astype(bool), "t"]
        start = float(g["attack_start_t"].iloc[0])
        rows.append({"attack_id": aid, "type": g["label"].iloc[0], "duration_s": len(g),
                     "detected": len(hit) > 0, "time_to_detect_s": float(hit.min() - start) if len(hit) else np.nan})
    return pd.DataFrame(rows)


def detection_table(res: pd.DataFrame) -> list[dict]:
    """Step 10.2 per attack type."""
    y, yhat = res["label"].to_numpy(), predicted(res)
    p, r, f, s = precision_recall_fscore_support(y, yhat, labels=ATTACKS, zero_division=0)
    ev = attack_events(res)
    out = []
    for i, k in enumerate(ATTACKS):
        e = ev[ev["type"] == k]
        out.append({"attack_type": k, "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                    "support_seconds": int(s[i]), "attacks": int(len(e)),
                    "event_detection_rate": float(e["detected"].mean()) if len(e) else None,
                    "median_time_to_detect_s": float(e["time_to_detect_s"].median()) if e["detected"].any() else None})
    return out


def ablation_row(system: str, res: pd.DataFrame) -> dict:
    y = res["label"].to_numpy() != "clean"
    yhat = res["in_attack_mode"].to_numpy(dtype=bool)
    drift = res["label"].to_numpy() == "spoof_drift"
    fa = false_alarms(res)
    return {"system": system, "macro_f1": float(f1_score(y, yhat, average="macro")),
            "drift_recall": float(yhat[drift].mean()) if drift.any() else None,
            "false_alarms_per_hour": fa["false_alarms_per_hour"]}


def errors(res: pd.DataFrame) -> pd.DataFrame:
    """Raw GPS and TrueFix error (m) for every second, UTM meters."""
    res = res.sort_values(["trip_id", "t"]).copy()
    lat = res.groupby("trip_id")["lat"].ffill()
    lon = res.groupby("trip_id")["lon"].ffill()
    tx, ty = to_utm(res["true_lat"].to_numpy(), res["true_lon"].to_numpy())
    rx, ry = to_utm(lat.to_numpy(), lon.to_numpy())
    ex, ey = to_utm(res["est_lat"].to_numpy(), res["est_lon"].to_numpy())
    res["raw_err_m"] = np.hypot(np.asarray(rx) - tx, np.asarray(ry) - ty)
    res["truefix_err_m"] = np.hypot(np.asarray(ex) - tx, np.asarray(ey) - ty)
    return res


def position_table(res: pd.DataFrame) -> list[dict]:
    """Step 10.4: attack seconds bucketed by attack duration."""
    e = errors(res)
    a = e.dropna(subset=["attack_id"]).copy()
    a["duration_s"] = a.groupby("attack_id")["t"].transform("size")
    out = []
    for lo, hi, name in BUCKETS + [(0, np.inf, "all attacks")]:
        g = a[(a["duration_s"] > lo) & (a["duration_s"] <= hi)] if name != "all attacks" else a
        out.append({"attack_duration": name, "attacks": int(g["attack_id"].nunique()), "seconds": int(len(g)),
                    "raw_gps_median_m": _q(g["raw_err_m"], 0.5), "truefix_median_m": _q(g["truefix_err_m"], 0.5),
                    "truefix_p90_m": _q(g["truefix_err_m"], 0.9)})
    return out


def position_by_type(res: pd.DataFrame) -> list[dict]:
    """Extra breakdown of Step 10.4 by attack type: where the fallback helps and where it does not."""
    a = errors(res).dropna(subset=["attack_id"])
    out = []
    for k in ATTACKS:
        g = a[a["label"] == k]
        out.append({"attack_type": k, "seconds": int(len(g)), "raw_gps_median_m": _q(g["raw_err_m"], 0.5),
                    "truefix_median_m": _q(g["truefix_err_m"], 0.5), "truefix_p90_m": _q(g["truefix_err_m"], 0.9),
                    "share_of_seconds_truefix_closer": float((g["truefix_err_m"] < g["raw_err_m"]).mean()) if len(g) else None})
    return out


def error_vs_time(res: pd.DataFrame) -> list[dict]:
    e = errors(res).dropna(subset=["attack_id"])
    k = (e["t"] - e["attack_start_t"]).astype(int)
    g = e.groupby(k)["truefix_err_m"]
    df = pd.DataFrame({"n": g.size(), "p25": g.quantile(0.25), "median": g.median(), "p75": g.quantile(0.75)})
    df = df[df["n"] >= MIN_SAMPLES_PER_SECOND]
    return [{"seconds_since_attack_start": int(i), **{c: float(v) for c, v in r.items()}} for i, r in df.iterrows()]


def _q(s: pd.Series, q: float):
    s = s.dropna()
    return float(s.quantile(q)) if len(s) else None


def evaluate_set(name: str, results: dict[str, pd.DataFrame]) -> dict:
    full = results[SYSTEMS[3]]
    y, yhat = full["label"].to_numpy(), predicted(full)
    return {
        "name": name,
        "trips": int(full["trip_id"].nunique()), "seconds": int(len(full)),
        "attacks": int(full["attack_id"].nunique()),
        "detection": detection_table(full),
        "macro_f1_5_class": float(f1_score(y, yhat, labels=CLASSES, average="macro", zero_division=0)),
        "false_alarms": false_alarms(full),
        "position_accuracy": position_table(full),
        "position_accuracy_by_type": position_by_type(full),
        "error_vs_time": error_vs_time(full),
        "confusion_matrix": {"labels": CLASSES,
                             "counts": confusion_matrix(y, np.where(yhat == "attack", "clean", yhat), labels=CLASSES).tolist()},
    }


# ================================================================ Markdown

def _f(v, nd=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def md_table(headers, rows) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def md_detection(m: dict) -> str:
    rows = [[d["attack_type"], _f(d["precision"]), _f(d["recall"]), _f(d["f1"]), _f(d["event_detection_rate"]),
             _f(d["median_time_to_detect_s"], 0), str(d["attacks"])] for d in m["detection"]]
    fa = m["false_alarms"]
    return (md_table(["Attack type", "Precision", "Recall", "F1", "Event detection rate",
                      "Median time to detect (s)", "Attacks"], rows)
            + f"\n\nFalse alarms per hour on clean-only trips: **{_f(fa['false_alarms_per_hour'], 2)}** "
              f"({fa['false_alarm_entries']} alarms in {_f(fa['clean_hours'], 2)} h over {fa['clean_trips']} clean trips). "
              f"5-class macro F1 (per second, after hysteresis): {_f(m['macro_f1_5_class'])}.")


def md_ablation(rows: list[dict]) -> str:
    return md_table(["System", "Macro F1 (clean vs attack)", "Drift recall", "False alarms / hour"],
                    [[r["system"], _f(r["macro_f1"]), _f(r["drift_recall"]), _f(r["false_alarms_per_hour"], 2)]
                     for r in rows])


def md_position(m: dict) -> str:
    return md_table(["Attack duration", "Raw GPS median error (m)", "TrueFix median error (m)",
                     "TrueFix 90th percentile (m)", "Attacks", "Seconds"],
                    [[r["attack_duration"], _f(r["raw_gps_median_m"], 0), _f(r["truefix_median_m"], 0),
                      _f(r["truefix_p90_m"], 0), str(r["attacks"]), str(r["seconds"])] for r in m["position_accuracy"]])


def md_position_by_type(m: dict) -> str:
    return md_table(["Attack type", "Raw GPS median error (m)", "TrueFix median error (m)",
                     "TrueFix 90th percentile (m)", "Seconds where TrueFix is closer"],
                    [[r["attack_type"], _f(r["raw_gps_median_m"], 0), _f(r["truefix_median_m"], 0),
                      _f(r["truefix_p90_m"], 0), _f(r["share_of_seconds_truefix_closer"], 2)]
                     for r in m["position_accuracy_by_type"]])


# ================================================================ figures (Step 10.5)

INK, INK_2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e2dc"
BLUE, ORANGE, NEUTRAL, SHADE = "#2a78d6", "#eb6834", "#52514e", "#d9d6ce"
SEQ_BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]


def _style():
    import matplotlib as mpl
    mpl.use("Agg")
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 12, "axes.titlesize": 15,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    })


def fig_confusion(m: dict, path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    counts = np.array(m["confusion_matrix"]["counts"], dtype=float)
    share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    labels = m["confusion_matrix"]["labels"]
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    ax.imshow(share, cmap=LinearSegmentedColormap.from_list("blues", SEQ_BLUES), vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{share[i, j]:.0%}\n{int(counts[i, j]):,}", ha="center", va="center", fontsize=10,
                    color="#ffffff" if share[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(labels)), labels, rotation=20)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted (after hysteresis)")
    ax.set_ylabel("True label")
    ax.grid(False)
    ax.set_title("Confusion matrix, synthetic test\n(share of each true row, count below)", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_error_vs_time(m: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    d = pd.DataFrame(m["error_vs_time"])
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.fill_between(d["seconds_since_attack_start"], d["p25"], d["p75"], color=BLUE, alpha=0.18, linewidth=0)
    ax.plot(d["seconds_since_attack_start"], d["median"], color=BLUE, linewidth=2)
    last = d.iloc[-1]
    ax.annotate(f"median {last['median']:.0f} m at {int(last['seconds_since_attack_start'])} s",
                (last["seconds_since_attack_start"], last["median"]), xytext=(-10, 12),
                textcoords="offset points", ha="right", color=INK_2, fontsize=11)
    ax.set_xlabel("Seconds since attack start")
    ax.set_ylabel("TrueFix error (m)")
    ax.set_ylim(bottom=0)
    ax.set_title("TrueFix position error during attacks\nmedian line, band = 25th to 75th percentile", fontsize=14)
    fig.text(0.01, 0.01, f"Synthetic test. Seconds with fewer than {MIN_SAMPLES_PER_SECOND} attacks are not shown.",
             color=INK_2, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_example_trip(res: pd.DataFrame, trip_id: str, path: Path, caption: str) -> None:
    import matplotlib.pyplot as plt

    e = errors(res[res["trip_id"] == trip_id]).sort_values("t")
    tx, ty = to_utm(e["true_lat"].to_numpy(), e["true_lon"].to_numpy())
    rx, ry = to_utm(e["lat"].to_numpy(), e["lon"].to_numpy())
    ex, ey = to_utm(e["est_lat"].to_numpy(), e["est_lon"].to_numpy())
    x0, y0 = np.nanmin(tx), np.nanmin(ty)
    km = lambda a, o: (np.asarray(a) - o) / 1000.0  # noqa: E731
    attack = e["label"].to_numpy() != "clean"
    a_type = e.loc[attack, "label"].iloc[0] if attack.any() else "none"

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.1, 1]})
    ax.plot(km(tx[attack], x0), km(ty[attack], y0), color=SHADE, linewidth=14, solid_capstyle="round",
            label=f"attack period ({a_type})")
    ax.plot(km(tx, x0), km(ty, y0), color=NEUTRAL, linewidth=1.5, linestyle="--", label="true path")
    ax.plot(km(rx, x0), km(ry, y0), color=ORANGE, linewidth=2, label="raw GPS")
    ax.plot(km(ex, x0), km(ey, y0), color=BLUE, linewidth=2, label="TrueFix")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("East (km)")
    ax.set_ylabel("North (km)")
    ax.set_title(f"Example trip {trip_id}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.suptitle(caption, x=0.01, y=0.995, ha="left", fontsize=12, color=INK_2, fontweight="normal")

    t = e["t"].to_numpy()
    if attack.any():
        ax2.axvspan(t[attack].min(), t[attack].max(), color=SHADE, alpha=0.7, linewidth=0)
        ax2.text(t[attack].min(), 1.0, " attack", transform=ax2.get_xaxis_transform(), va="top", color=INK_2)
    ax2.plot(t, e["raw_err_m"], color=ORANGE, linewidth=2, label="raw GPS")
    ax2.plot(t, e["truefix_err_m"], color=BLUE, linewidth=2, label="TrueFix")
    ax2.set_xlabel("Trip time (s)")
    ax2.set_ylabel("Distance to true position (m)")
    ax2.set_ylim(bottom=0)
    ax2.set_title("Error over the trip")
    ax2.legend(loc="upper left", bbox_to_anchor=(0, 0.93))
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_ablation(rows: list[dict], path: Path) -> None:
    """Three small multiples (no dual axis): macro F1, drift recall, false alarms per hour."""
    import matplotlib.pyplot as plt

    names = [r["system"].replace(" (TrueFix)", "\n(TrueFix)") for r in rows]
    panels = [("macro_f1", "Macro F1 (clean vs attack)", "{:.3f}"), ("drift_recall", "Drift recall", "{:.3f}"),
              ("false_alarms_per_hour", "False alarms per hour (lower is better)", "{:.2f}")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, (key, title, fmt) in zip(axes, panels):
        vals = np.array([r[key] if r[key] is not None else np.nan for r in rows], dtype=float)
        ax.set_axisbelow(True)
        ax.barh(y, vals, height=0.6, color=BLUE)
        top = np.nanmax(vals) if np.isfinite(vals).any() else 0.0
        span = top * 1.25 if top > 0 else 1.0
        for yi, v in zip(y, vals):
            if np.isfinite(v):
                ax.text(v + span * 0.02, yi, fmt.format(abs(v)) if v == 0 else fmt.format(v),
                        va="center", color=INK, fontsize=11)
        ax.set_xlim(0, span)
        ax.set_title(title, fontsize=13)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, names)
    fig.suptitle("Ablation on the synthetic test set: which layer earns its place", x=0.01, ha="left",
                 fontweight="bold", fontsize=15)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def pick_example_trips(res: pd.DataFrame) -> tuple[str, str]:
    """Deterministic picks among test trips with a single spoof_drift attack:
    'typical' = the attack whose median TrueFix error is the median of all of them,
    'long' = the longest such attack (the honest failure case for dead reckoning)."""
    e = errors(res).dropna(subset=["attack_id"])
    per = e.groupby("attack_id").agg(trip_id=("trip_id", "first"), type=("label", "first"),
                                     duration_s=("t", "size"), med_err=("truefix_err_m", "median"))
    n_att = per.groupby("trip_id").size()
    pool = per[(per["type"] == "spoof_drift") & per["trip_id"].map(n_att).eq(1)]
    pool = pool if len(pool) else per
    ranked = pool.sort_values(["med_err", "trip_id"]).reset_index(drop=True)
    typical = str(ranked.iloc[(len(ranked) - 1) // 2]["trip_id"])
    long = str(pool.sort_values(["duration_s", "trip_id"], ascending=[False, True]).iloc[0]["trip_id"])
    return typical, long


# ================================================================ main

def main() -> None:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    t0 = time.perf_counter()
    FIGS.mkdir(parents=True, exist_ok=True)
    assets = load_assets()

    processed = ROOT / "data/processed"
    splits = json.loads((processed / "splits.json").read_text())
    trips = pd.read_parquet(processed / "trips_injected.parquet")
    test = trips[trips["trip_id"].isin(splits["test"])]
    print(f"synthetic test: {test['trip_id'].nunique()} trips, {len(test)} seconds")

    syn = run_set(assets, test, ablation=True)
    synthetic = evaluate_set("synthetic_test", syn)
    ablation = [ablation_row(s, syn[s]) for s in SYSTEMS]
    print(f"systems run in {time.perf_counter() - t0:.0f}s")

    real_path = processed / "real_test.parquet"
    if real_path.exists():
        real = evaluate_set("real_sensor_test", run_set(assets, pd.read_parquet(real_path), ablation=False))
    else:
        real = {"status": f"not run: {real_path.relative_to(ROOT)} does not exist"}
        print(f"real-sensor test skipped: {real_path.relative_to(ROOT)} does not exist")

    metrics = {"generated_by": "scripts/evaluate.py", "tau": float(assets["bundle"]["tau"]),
               "definitions": DEFINITIONS, "synthetic_test": synthetic, "real_sensor_test": real,
               "ablation_synthetic_test": ablation}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    _style()
    example, long_case = pick_example_trips(syn[SYSTEMS[3]])
    fig_confusion(synthetic, FIGS / "confusion_matrix.png")
    fig_error_vs_time(synthetic, FIGS / "error_vs_time.png")
    fig_example_trip(syn[SYSTEMS[3]], example, FIGS / "example_trip.png",
                     "Typical case: the single-drift test trip with the median TrueFix error")
    fig_example_trip(syn[SYSTEMS[3]], long_case, FIGS / "example_trip_long_attack.png",
                     "Limitation: the longest single-drift test trip; dead reckoning error grows with attack length")
    fig_ablation(ablation, FIGS / "ablation.png")
    metrics["example_trips"] = {"typical": example, "longest_drift": long_case}
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print("\n## Detection per attack type (synthetic test, Step 10.2)\n")
    print(md_detection(synthetic))
    print("\n## Ablation (synthetic test, Step 10.3)\n")
    print(md_ablation(ablation))
    print("\n## Position accuracy during attacks (synthetic test, Step 10.4)\n")
    print(md_position(synthetic))
    print("\n## Position accuracy by attack type (synthetic test)\n")
    print(md_position_by_type(synthetic))
    if "detection" in real:
        print("\n## Detection per attack type (real-sensor test)\n")
        print(md_detection(real))
        print("\n## Position accuracy during attacks (real-sensor test)\n")
        print(md_position(real))
        print(md_position_by_type(real))
    else:
        print(f"\n## Real-sensor test\n\n{real['status']}")
    print(f"\nwrote {RESULTS / 'metrics.json'} and 5 figures in {FIGS} "
          f"(example trips: typical {example}, longest drift {long_case}); total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
