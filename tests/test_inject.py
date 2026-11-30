"""Spec Step 3.4: labels are right, motion sensors untouched, clean trips have zero attack rows."""

import numpy as np
import pandas as pd
import pytest
from conftest import make_clean_trip

from truefix.inject import (ATTACK_TYPES, DURATION_S, GPS_COLS, INJECTORS, MIN_GAP_CLEAN_S,
                            MIN_LEAD_CLEAN_S, SENSOR_COLS, TRUTH_COLS, drift_share, inject_dataset,
                            inject_trip, split_trips)

UNTOUCHED = SENSOR_COLS + TRUTH_COLS + ["trip_id", "t"]


@pytest.fixture
def trip():
    return make_clean_trip()


@pytest.fixture
def dataset():
    trips = pd.concat([make_clean_trip(f"trip_{i:02d}", n=900, seed=i) for i in range(40)], ignore_index=True)
    rng = np.random.default_rng(42)
    splits = split_trips(trips["trip_id"].unique(), rng)
    return trips, splits, inject_dataset(trips, splits, rng)


@pytest.mark.parametrize("atype", ATTACK_TYPES)
def test_each_attack_labels_only_its_window(trip, atype):
    rng = np.random.default_rng(42)
    out = INJECTORS[atype](trip, 100, 60, rng)
    inside = (out["t"] >= 100) & (out["t"] < 160)
    assert (out.loc[inside, "label"] == atype).all()
    assert (out.loc[~inside, "label"] == "clean").all()
    pd.testing.assert_frame_equal(out.loc[~inside, GPS_COLS], trip.loc[~inside, GPS_COLS])
    assert not out.loc[inside, GPS_COLS].equals(trip.loc[inside, GPS_COLS])


@pytest.mark.parametrize("atype", ATTACK_TYPES)
def test_each_attack_keeps_motion_sensors_and_truth(trip, atype):
    out = INJECTORS[atype](trip, 100, 60, np.random.default_rng(42))
    pd.testing.assert_frame_equal(out[UNTOUCHED], trip[UNTOUCHED])


def test_dataset_labels_match_attack_windows(dataset):
    _, _, out = dataset
    attacked = out[out["attack_id"].notna()]
    assert set(attacked["label"]) <= set(ATTACK_TYPES)
    assert (out.loc[out["attack_id"].isna(), "label"] == "clean").all()
    for _, a in attacked.groupby("attack_id"):
        assert a["label"].nunique() == 1
        assert (a["t"] >= a["attack_start_t"]).all()
        lo, hi = DURATION_S[a["label"].iloc[0]]
        assert len(a) <= hi and (len(a) >= lo or len(a) == a["t"].max() - a["attack_start_t"].iloc[0] + 1)


def test_dataset_motion_sensors_unchanged(dataset):
    trips, _, out = dataset
    key = ["trip_id", "t"]
    merged = trips.merge(out, on=key, suffixes=("_before", "_after"))
    assert len(merged) == len(trips) == len(out)
    for c in SENSOR_COLS + TRUTH_COLS:
        np.testing.assert_array_equal(merged[f"{c}_before"], merged[f"{c}_after"])


def test_clean_trips_have_zero_attack_rows(dataset):
    _, splits, out = dataset
    per_trip = out.groupby("trip_id")["attack_id"].apply(lambda s: s.notna().sum())
    clean_trips = per_trip[per_trip == 0]
    assert len(clean_trips) == sum(round(0.3 * len(v)) for v in splits.values())
    assert (out[out["trip_id"].isin(clean_trips.index)]["label"] == "clean").all()


def test_attack_spacing_rules(dataset):
    _, _, out = dataset
    for _, g in out[out["attack_id"].notna()].groupby("trip_id"):
        spans = g.groupby("attack_id")["t"].agg(["min", "max"]).sort_values("min")
        assert 1 <= len(spans) <= 3
        assert spans["min"].iloc[0] >= MIN_LEAD_CLEAN_S
        gaps = spans["min"].to_numpy()[1:] - spans["max"].to_numpy()[:-1] - 1
        assert (gaps >= MIN_GAP_CLEAN_S).all()


def test_drift_share_and_trip_split(dataset):
    trips, splits, out = dataset
    assert drift_share(out) >= 0.25
    ids = [i for v in splits.values() for i in v]
    assert len(ids) == len(set(ids)) == trips["trip_id"].nunique()


def test_inject_trip_keep_clean(trip):
    out = inject_trip(trip, np.random.default_rng(42), keep_clean=True)
    assert out["attack_id"].isna().all() and (out["label"] == "clean").all()
