"""Step 5 checks: rules, threshold choice, explanations and hysteresis."""

import numpy as np
import pandas as pd
import pytest

from truefix.detect import TARGET_RECALL, Detector, apply_rules, apply_rules_frame, choose_threshold, explain


def feat(**kw):
    base = {"step_dist": 10.0, "implied_speed": 10.0, "on_water": 0.0, "repeat_count": 0.0,
            "imu_moving": 1.0, "missing_rate": 0.0, "accuracy": 5.0}
    base.update(kw)
    return base


def test_rules_fire_with_real_numbers():
    label, reason = apply_rules(feat(step_dist=38_200.0, implied_speed=38_200.0))
    assert label == "spoof_jump" and reason == "Position moved 38.2 km in 1 s"
    assert apply_rules(feat(on_water=1.0))[0] == "spoof_jump"
    label, reason = apply_rules(feat(repeat_count=7.0))
    assert label == "freeze" and reason == "Map frozen for 7 s while the phone is moving"
    assert apply_rules(feat(repeat_count=7.0, imu_moving=0.0)) == (None, None)
    assert apply_rules(feat(accuracy=250.0))[0] == "jam"
    assert apply_rules(feat(missing_rate=0.6))[0] == "jam"
    assert apply_rules(feat(accuracy=np.nan)) == (None, None)
    assert apply_rules(feat()) == (None, None)


def test_rules_frame_matches_rows():
    rows = [feat(), feat(on_water=1.0), feat(repeat_count=6.0), feat(accuracy=300.0, implied_speed=150.0)]
    frame = apply_rules_frame(pd.DataFrame(rows)).tolist()
    assert frame == [apply_rules(r)[0] for r in rows] == [None, "spoof_jump", "freeze", "jam"]


@pytest.mark.parametrize("target", [TARGET_RECALL, 0.95])
def test_choose_threshold_is_highest_tau_meeting_recall(target):
    rng = np.random.default_rng(42)
    p = rng.uniform(0, 1, 1000)
    y = np.where(np.arange(1000) < 400, "spoof_drift", "clean")
    tau = choose_threshold(p, y, target_recall=target)
    attack = p[y != "clean"]
    assert (attack >= tau).mean() >= target
    assert (attack >= np.nextafter(tau, 1.0)).mean() < target


def test_default_recall_target_is_the_team_decision():
    assert TARGET_RECALL == 0.85


def test_explain_picks_features_above_p95():
    pct = pd.DataFrame({"dr_divergence": [5.0, 15.0], "dist_to_road": [2.0, 6.0], "turn_gap": [2.0, 8.0]},
                       index=["p50", "p95"])
    out = explain({"dr_divergence": 64.0, "dist_to_road": 41.0, "turn_gap": 3.0}, pct)
    assert out == ["Position is 41 m from the nearest road",
                   "GPS is 64 m away from where your motion sensors put you"]


def _bundle(tau=0.5):
    pct = pd.DataFrame({"dr_divergence": [5.0, 15.0]}, index=["p50", "p95"])
    return {"tau": tau, "percentiles": pct}


def _drive_rows(n, speed=10.0):
    from tests.conftest import make_clean_trip
    trip = make_clean_trip(n=n, speed=speed)
    rows = trip.to_dict("records")
    for r in rows:
        r.update(feat(accuracy=r["accuracy"]))
        r["dr_divergence"] = 0.0
    return rows


def test_hysteresis_enter_after_two_and_rule_after_one():
    rows = _drive_rows(40)
    det = Detector(_bundle())
    for r in rows[:30]:
        assert not det.step(r, 0.1, "spoof_drift")["in_attack_mode"]
    assert not det.step(rows[30], 0.9, "spoof_drift")["in_attack_mode"]   # 1 flagged second
    out = det.step(rows[31], 0.9, "spoof_drift")                          # 2nd in a row
    assert out["in_attack_mode"] and out["attack_type"] == "spoof_drift"
    assert det.last_trusted_fix["t"] == rows[29]["t"]                     # last unflagged second

    det2 = Detector(_bundle())
    for r in rows[:30]:
        det2.step(r, 0.1, "jam")
    out = det2.step(dict(rows[30], on_water=1.0), 0.1, "jam")
    assert out["in_attack_mode"] and out["attack_type"] == "spoof_jump"


def _in_attack(rows):
    det = Detector(_bundle())
    for r in rows[:30]:
        det.step(r, 0.1, "freeze")
    det.step(rows[30], 0.9, "freeze")
    det.step(rows[31], 0.9, "freeze")
    assert det.in_attack
    return det


def test_exit_after_five_clean_seconds_when_gps_motion_matches_sensors():
    rows = _drive_rows(80)
    det = _in_attack(rows)
    states = [det.step(r, 0.1, "freeze")["in_attack_mode"] for r in rows[32:37]]
    assert states == [True, True, True, True, False]      # leaves on the 5th clean second


def test_no_exit_while_gps_motion_disagrees_until_30_clean_seconds():
    rows = _drive_rows(90)
    det = _in_attack(rows)
    rng = np.random.default_rng(42)
    # GPS hopping ~100 m around: unflagged by the model here, but its motion does not match the sensors
    hop = [dict(r, lat=r["lat"] + rng.normal(0, 0.001), lon=r["lon"] + rng.normal(0, 0.001)) for r in rows[32:62]]
    states = [det.step(r, 0.1, "freeze")["in_attack_mode"] for r in hop]
    assert all(states[:29]) and not states[29]             # E: timeout on the 30th clean second


def test_known_tradeoff_constant_offset_exits_if_unflagged():
    # A fake track that moves exactly like the car (constant 1.1 km offset) passes the motion check.
    # Only the classifier (dist_to_road, dr_divergence) can catch this; documented trade-off of rule D.
    rows = _drive_rows(80)
    det = _in_attack(rows)
    far = [dict(r, lat=r["lat"] + 0.01) for r in rows[32:37]]
    assert [det.step(r, 0.1, "freeze")["in_attack_mode"] for r in far][-1] is False


def test_attack_before_any_gps_fix_does_not_crash():
    """A phone indoors: no fix from the first second, so the jam rule fires with no trusted fix."""
    rows = _drive_rows(10)
    det = Detector(_bundle())
    for r in rows:
        r.update(lat=np.nan, lon=np.nan, accuracy=np.nan, missing_rate=1.0)
        out = det.step(r, 0.1, "jam")
    assert out["in_attack_mode"] and out["attack_type"] == "jam"
    assert not np.isfinite(out["est_lat"])                 # no position to show yet, but no crash


@pytest.mark.parametrize("p", [0.49, 0.5])
def test_flag_uses_tau(p):
    rows = _drive_rows(35)
    det = Detector(_bundle(tau=0.5))
    for r in rows[:30]:
        det.step(r, 0.1, "jam")
    assert det.step(rows[30], p, "jam")["flag"] == (p >= 0.5)
