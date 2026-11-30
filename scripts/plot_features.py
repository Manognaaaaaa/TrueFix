"""Step 4.3 sanity check: plot implied_speed, dist_to_road and dr_divergence for one
trip per attack type, with the attack window shaded. Saves PNGs to results/figures/.

  python scripts/plot_features.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from truefix.inject import ATTACK_TYPES  # noqa: E402

PANELS = [("implied_speed", "implied speed (m/s)"),
          ("dist_to_road", "distance to road (m)"),
          ("dr_divergence", "GPS vs dead reckoning (m)")]


def pick_trip(feats: pd.DataFrame, atype: str):
    """First trip (by id) containing an attack of this type, or None."""
    hits = feats.loc[feats["label"] == atype, "trip_id"]
    return None if hits.empty else sorted(hits.unique())[0]


def attack_spans(trip: pd.DataFrame):
    """(start_t, end_t, label) for every attack in the trip."""
    a = trip.dropna(subset=["attack_id"])
    return [(g["t"].min(), g["t"].max() + 1, g["label"].iloc[0]) for _, g in a.groupby("attack_id")]


def plot_trip(trip: pd.DataFrame, atype: str, out_path: Path) -> None:
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(11, 7), sharex=True)
    for ax, (col, ylabel) in zip(axes, PANELS):
        ax.plot(trip["t"], trip[col], lw=1, color="#1f4e79")
        for s, e, lab in attack_spans(trip):
            ax.axvspan(s, e, color="#d62728" if lab == atype else "#999999", alpha=0.2, lw=0)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[0].set_title(f"{trip['trip_id'].iloc[0]}: shaded red = {atype} (grey = other attacks in this trip)")
    axes[-1].set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed-dir", default=str(ROOT / "data/processed"))
    p.add_argument("--out-dir", default=str(ROOT / "results/figures"))
    args = p.parse_args()

    files = sorted(Path(args.processed_dir).glob("features_*.parquet"))
    if not files:
        sys.exit("No features_*.parquet found. Run: python scripts/build_dataset.py --stage features")
    feats = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for atype in ATTACK_TYPES:
        trip_id = pick_trip(feats, atype)
        if trip_id is None:
            print(f"{atype}: no trip with this attack")
            continue
        trip = feats[feats["trip_id"] == trip_id].sort_values("t")
        path = out_dir / f"features_{atype}.png"
        plot_trip(trip, atype, path)
        inside = trip["label"] == atype
        summary = ", ".join(f"{c} median {trip.loc[~inside & (trip['label'] == 'clean'), c].median():.1f}"
                            f" -> {trip.loc[inside, c].median():.1f}" for c, _ in PANELS)
        print(f"{atype}: {trip_id} -> {path}  (clean -> attack: {summary})")


if __name__ == "__main__":
    main()
