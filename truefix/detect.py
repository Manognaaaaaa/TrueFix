"""Detector (spec Step 5): physics rules + Isolation Forest + classifier + hysteresis.

Layer A  apply_rules()            physically impossible data, with a human sentence
Layer B  train_isolation_forest() unsupervised, trained on clean rows only -> if_score
Layer C  train_classifier()       HistGradientBoosting on features + if_score
Fusion   decide()                 rule class if a rule fires, else p_attack >= tau
State    Detector.step()          hysteresis (5.5) + last trusted fix + dead reckoning
Explain  explain()                2 features furthest above their clean 95th percentile (5.6)

Everything here is pure maths on rows/arrays. File I/O lives in scripts/train.py;
the API (Step 8) will load the saved bundle and build a Detector from it.
"""

from __future__ import annotations

from collections import deque
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest

from truefix import RANDOM_SEED
from truefix.fallback import BLEND_WEIGHTS, RoadNet, blend_to_gps, init_road_state, road_step
from truefix.features import trip_features
from truefix.geo import to_utm, to_wgs84

CLASSES = ["clean", "jam", "spoof_jump", "spoof_drift", "freeze"]

# Step 5.1 rule thresholds
IMPOSSIBLE_SPEED_MPS = 70.0      # 252 km/h
FREEZE_REPEAT_S = 5
JAM_MISSING_RATE = 0.5
JAM_ACCURACY_M = 100.0

# Step 5.4 / 5.5
TARGET_RECALL = 0.85             # team decision (spec 5.4 says 0.95): with realistic lane offsets the first
                                 # metres of a drift look like a lane change, and 0.95 per-second recall cost
                                 # 48.8 false alarms/h on validation; 0.85 gave 0 while still catching every
                                 # drift attack (validation only)
ENTER_FLAGGED_S = 2              # flagged seconds in a row to enter attack mode
ENTER_RULE_S = 1                 # ... or 1 if a rule fired
EXIT_CLEAN_S = 5                 # clean seconds in a row to leave attack mode
# Exit check (team decision, replaces the spec's "GPS within 50 m of the dead reckoning estimate",
# which almost never passed because the DR estimate drifts hundreds of meters during long attacks):
EXIT_MOTION_WINDOW_S = EXIT_CLEAN_S - 1   # D: across the 5 clean seconds (4 s of motion), GPS displacement must match DR displacement
EXIT_MOTION_TOL_M = 15.0         #    within this many meters (relative motion, not absolute position)
EXIT_TIMEOUT_CLEAN_S = 30        # E: or leave anyway after this many clean seconds in a row
TRUSTED_BUFFER_S = 31            # rows kept for the Step 6.1 start state (30 s gyro bias + current)
GPS_DEFAULT_RADIUS_M = 5.0       # gps-mode radius when the phone reports no accuracy

RAW_COLS = ["t", "lat", "lon", "gps_speed", "gps_bearing", "accuracy",
            "acc_fwd", "acc_energy", "gyro_z", "compass"]


# ---------------------------------------------------------------- Layer A: rules

def _num(x) -> float:
    """Scalar to float, None/NA -> NaN (comparisons with NaN are False)."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _fmt_dist(m: float) -> str:
    return f"{m / 1000:.1f} km" if m >= 1000 else f"{m:.0f} m"


def rule_masks(f) -> list[tuple[str, object]]:
    """The four Step 5.1 conditions, in priority order, as (label, bool or bool array).

    Works on a single row (scalars) or a whole frame (arrays). Order matters when
    several fire: jam first, because jam scatter (up to 200 m in 1 s) can also
    exceed the speed rule, and its accuracy > 100 m is the more specific evidence.
    """
    def col(name):
        v = f[name]
        return np.asarray(v, dtype=float) if not np.isscalar(v) else _num(v)

    return [
        ("jam", (col("missing_rate") > JAM_MISSING_RATE) | (col("accuracy") > JAM_ACCURACY_M)),
        ("spoof_jump", col("on_water") >= 1),
        ("spoof_jump", col("implied_speed") > IMPOSSIBLE_SPEED_MPS),
        ("freeze", (col("repeat_count") >= FREEZE_REPEAT_S) & (col("imu_moving") >= 1)),
    ]


def _rule_reason(idx: int, row: Mapping) -> str:
    """Human sentence for rule number idx (position in rule_masks), with the row's real numbers."""
    if idx == 0:
        miss, acc = _num(row["missing_rate"]), _num(row["accuracy"])
        if miss > JAM_MISSING_RATE:
            return f"GPS signal lost: no fix in {miss * 100:.0f}% of the last 10 s"
        return f"GPS accuracy degraded to {acc:.0f} m"
    if idx == 1:
        return "GPS position is in the sea"
    if idx == 2:
        speed, step = _num(row["implied_speed"]), _num(row["step_dist"])
        dt = step / speed if speed > 0 else 1.0
        return f"Position moved {_fmt_dist(step)} in {dt:.0f} s"
    return f"Map frozen for {_num(row['repeat_count']):.0f} s while the phone is moving"


def apply_rules(row: Mapping) -> tuple[str | None, str | None]:
    """Step 5.1 on one feature row. Returns (label, reason) or (None, None) if no rule fires."""
    for i, (label, fired) in enumerate(rule_masks(row)):
        if bool(fired):
            return label, _rule_reason(i, row)
    return None, None


def apply_rules_frame(features: pd.DataFrame) -> pd.Series:
    """Vectorised apply_rules: rule label per row, None where no rule fires."""
    out = np.full(len(features), None, dtype=object)
    for label, fired in reversed(rule_masks(features)):     # reversed so higher priority wins
        out[np.asarray(fired, dtype=bool)] = label
    return pd.Series(out, index=features.index, dtype=object)


# ---------------------------------------------------------------- Layer B: Isolation Forest

def if_fill_values(X_clean: pd.DataFrame) -> pd.Series:
    """Median of each feature on clean rows, used to fill NaN (IsolationForest rejects NaN)."""
    return X_clean.median().fillna(0.0)


def _fill(X: pd.DataFrame, fill: pd.Series) -> np.ndarray:
    return X.fillna(fill).fillna(0.0).to_numpy(dtype=float)


def train_isolation_forest(X_clean: pd.DataFrame, fill: pd.Series | None = None) -> IsolationForest:
    """Step 5.2: fit on clean training rows only."""
    fill = if_fill_values(X_clean) if fill is None else fill
    model = IsolationForest(n_estimators=200, contamination=0.02, random_state=RANDOM_SEED)
    model.fit(_fill(X_clean, fill))
    return model


def if_score(model: IsolationForest, X: pd.DataFrame, fill: pd.Series) -> np.ndarray:
    """score_samples output (lower = more anomalous), the extra feature `if_score`."""
    return model.score_samples(_fill(X, fill))


# ---------------------------------------------------------------- Layer C: classifier

def train_classifier(X: pd.DataFrame, y: pd.Series) -> HistGradientBoostingClassifier:
    """Step 5.3: X = Step 4 features + if_score, y = 5-class label."""
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, class_weight="balanced",
        early_stopping=False,             # train exactly max_iter rounds; no random row hold-out
        random_state=RANDOM_SEED,
    )
    model.fit(X, y)
    return model


def p_attack_and_type(proba: np.ndarray, classes) -> tuple[np.ndarray, np.ndarray]:
    """p_attack = 1 - P(clean); attack type = most likely non-clean class."""
    classes = np.asarray(classes)
    clean_i = int(np.flatnonzero(classes == "clean")[0])
    p_attack = 1.0 - proba[:, clean_i]
    masked = proba.copy()
    masked[:, clean_i] = -1.0
    return p_attack, classes[masked.argmax(axis=1)]


# ---------------------------------------------------------------- Step 5.4: threshold + fusion

def choose_threshold(p_attack_val, y_val, target_recall: float = TARGET_RECALL) -> float:
    """Highest tau such that recall of `p_attack >= tau` on attack rows stays >= target_recall.

    y_val is either booleans (True = attack) or class labels (anything not 'clean' = attack).
    """
    p = np.asarray(p_attack_val, dtype=float)
    y = np.asarray(y_val)
    is_attack = y.astype(bool) if y.dtype == bool else (y != "clean")
    s = np.sort(p[is_attack])
    if len(s) == 0:
        raise ValueError("no attack rows in validation set")
    allowed_misses = int(np.floor((1.0 - target_recall) * len(s) + 1e-9))
    return float(s[allowed_misses])


def decide(rule_label, p_attack, top_type, tau):
    """Fusion for arrays: rule class if a rule fired, else top_type if p_attack >= tau, else 'clean'."""
    rule_label = np.asarray(rule_label, dtype=object)
    out = np.where(np.asarray(p_attack) >= tau, np.asarray(top_type, dtype=object), "clean").astype(object)
    has_rule = np.array([r is not None for r in rule_label])
    out[has_rule] = rule_label[has_rule]
    return out


# ---------------------------------------------------------------- Step 5.6: explanations

EXPLAIN_TEMPLATES = {
    "dr_divergence": lambda v: f"GPS is {v:.0f} m away from where your motion sensors put you",
    "dist_to_road": lambda v: f"Position is {v:.0f} m from the nearest road",
    "road_dist_trend": lambda v: f"Position is moving away from the road at {v:.1f} m/s",
    "speed_gap": lambda v: f"Reported speed and position change disagree by {v:.1f} m/s",
    "implied_speed": lambda v: f"Position is changing at {v * 3.6:.0f} km/h",
    "step_dist": lambda v: f"Position moved {_fmt_dist(v)} in 1 s",
    "turn_gap": lambda v: f"GPS direction and gyroscope turning disagree by {v:.0f}°",
    "repeat_count": lambda v: f"Position has not changed for {v:.0f} s",
    "motion_mismatch": lambda v: "Motion sensors and GPS disagree on whether you are moving",
    "missing_rate": lambda v: f"No GPS fix in {v * 100:.0f}% of the last 10 s",
    "accuracy": lambda v: f"GPS accuracy is {v:.0f} m",
    "accuracy_jump": lambda v: f"GPS accuracy worsened by {v:.0f} m in 1 s",
}


def percentile_table(X_clean: pd.DataFrame) -> pd.DataFrame:
    """'Normal' per feature on clean training rows: index ['p50', 'p95'], one column per feature."""
    return X_clean.quantile([0.50, 0.95]).set_axis(["p50", "p95"])


def explain(row: Mapping, pct: pd.DataFrame, top: int = 2) -> list[str]:
    """Plain sentences for the `top` features furthest above their clean 95th percentile.

    Distance is measured in units of (p95 - p50) so features with different units
    are comparable; if that spread is 0 the scale falls back to max(|p95|, 1).
    """
    scored = []
    for feat, sentence in EXPLAIN_TEMPLATES.items():
        if feat not in pct.columns or feat not in row:
            continue
        v, p50, p95 = _num(row[feat]), float(pct.at["p50", feat]), float(pct.at["p95", feat])
        if not np.isfinite(v) or not np.isfinite(p95) or v <= p95:
            continue
        spread = p95 - p50 if np.isfinite(p50) and p95 - p50 > 0 else max(abs(p95), 1.0)
        scored.append(((v - p95) / spread, sentence(v)))
    scored.sort(key=lambda s: s[0], reverse=True)
    return [s for _, s in scored[:top]]


# ---------------------------------------------------------------- bundle helpers

def score_rows(bundle: dict, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batch: (p_attack, top non-clean type, if_score) for feature rows, using a saved bundle."""
    X = features[bundle["features"]]
    ifs = if_score(bundle["isolation_forest"], X, bundle["if_fill"])
    Xc = X.assign(if_score=ifs)[bundle["model_features"]]
    clf = bundle["classifier"]
    p_attack, top = p_attack_and_type(clf.predict_proba(Xc), clf.classes_)
    return p_attack, top, ifs


# ---------------------------------------------------------------- Step 5.5: hysteresis

class Detector:
    """Per-second detector with hysteresis. One instance per trip / live connection.

    step(row) takes one 1 Hz row holding the Step 4 feature columns plus the raw
    Step 2.5 columns (t, lat, lon, gps_speed, gps_bearing, accuracy, acc_fwd,
    acc_energy, gyro_z, compass). Pass precomputed `p_attack`/`top_type` to skip
    the model call (batch replay); otherwise the bundle's models score the row.

    With a RoadNet the attack-mode position is the road-constrained estimate (Step 6.3);
    without one it is plain dead reckoning ('sensor_only'). The exit check always uses the
    plain Stage 1 state, so hysteresis behaves the same either way.
    """

    def __init__(self, bundle: dict, road_net: RoadNet | None = None, tau: float | None = None,
                 use_rules: bool = True):
        """tau / use_rules override the bundle only for the Step 10.3 ablation (e.g. classifier only)."""
        self.bundle = bundle
        self.road_net = road_net
        self.use_rules = use_rules
        self.fb: dict | None = None                         # road-constrained fallback state (6.3)
        self.blend: list[float] = []                        # remaining 6.4 GPS weights after an attack
        self.blend_fresh = False
        self.tau = float(bundle["tau"] if tau is None else tau)
        self.pct = bundle["percentiles"]
        self.in_attack = False
        self.attack_type: str | None = None
        self.flag_streak = 0
        self.clean_streak = 0
        self.pending: list[dict] = []                       # flagged rows before entering attack mode
        self.trusted: deque = deque(maxlen=TRUSTED_BUFFER_S)
        self.last_trusted_fix: dict | None = None
        self.dr_state: dict | None = None
        self.motion: deque = deque(maxlen=EXIT_MOTION_WINDOW_S + 1)   # (gps_x, gps_y, dr_x, dr_y) per second
        self.motion_gap_m: float | None = None
        self.seconds_in_attack = 0
        self.last_est: tuple[float, float, float] | None = None   # (lat, lon, radius) in gps mode

    # -- small pieces ------------------------------------------------------
    def _score(self, row: dict) -> tuple[float, str]:
        frame = pd.DataFrame([row])
        p, top, _ = score_rows(self.bundle, frame)
        return float(p[0]), str(top[0])

    def _start_dead_reckoning(self) -> None:
        """Step 6.1 state at the last trusted fix, then advance over the flagged rows so far."""
        base = list(self.trusted) or self.pending[:1]
        rows = self.pending if self.trusted else self.pending[1:]
        last = base[-1]
        self.last_trusted_fix = {"t": last["t"], "lat": last["lat"], "lon": last["lon"]}
        fb = init_road_state(pd.DataFrame(base)[RAW_COLS], self.road_net)
        for r in rows:
            fb = road_step(fb, r, self.road_net)
        self.fb, self.dr_state, self.blend = fb, fb["dr"], []

    def _motion_gap(self, row: dict) -> float:
        """Record this second's GPS and DR positions; return how far GPS motion and DR motion
        over the last EXIT_MOTION_WINDOW_S seconds disagree (m). inf until the window is full
        or if any fix in it is missing."""
        lat, lon = _num(row.get("lat")), _num(row.get("lon"))
        gx, gy = to_utm(lat, lon) if np.isfinite(lat) and np.isfinite(lon) else (np.nan, np.nan)
        self.motion.append((float(gx), float(gy), float(self.dr_state["x"]), float(self.dr_state["y"])))
        if len(self.motion) <= EXIT_MOTION_WINDOW_S:
            return float("inf")
        (gx0, gy0, dx0, dy0), (gx1, gy1, dx1, dy1) = self.motion[0], self.motion[-1]
        gap = float(np.hypot((gx1 - gx0) - (dx1 - dx0), (gy1 - gy0) - (dy1 - dy0)))
        return gap if np.isfinite(gap) else float("inf")

    # -- one second --------------------------------------------------------
    def step(self, row: Mapping, p_attack: float | None = None, top_type: str | None = None) -> dict:
        row = dict(row)
        if p_attack is None:
            p_attack, top_type = self._score(row)

        rule_label, rule_reason = apply_rules(row) if self.use_rules else (None, None)
        if rule_label is not None:
            flag, sec_type, reason = True, rule_label, rule_reason
        elif p_attack >= self.tau:
            flag, sec_type = True, top_type
            reason = "; ".join(explain(row, self.pct)) or "GPS pattern differs from normal driving"
        else:
            flag, sec_type, reason = False, None, None

        if not self.in_attack:
            if flag:
                self.flag_streak += 1
                self.pending.append(row)
                need = ENTER_RULE_S if rule_label is not None else ENTER_FLAGGED_S
                if self.flag_streak >= need:
                    self._start_dead_reckoning()
                    self.motion.clear()
                    self.in_attack, self.attack_type = True, sec_type
                    self.clean_streak, self.pending = 0, []
            else:
                self.flag_streak, self.pending = 0, []
                self.trusted.append(row)
        else:
            self.fb = road_step(self.fb, row, self.road_net)
            self.dr_state = self.fb["dr"]
            if flag:
                self.clean_streak, self.attack_type = 0, sec_type
            else:
                self.clean_streak += 1
            self.motion_gap_m = self._motion_gap(row)
            motion_ok = self.motion_gap_m <= EXIT_MOTION_TOL_M
            if self.clean_streak >= EXIT_CLEAN_S and (motion_ok or self.clean_streak >= EXIT_TIMEOUT_CLEAN_S):
                self.in_attack, self.attack_type = False, None
                self.flag_streak, self.dr_state = 0, None
                self.blend, self.blend_fresh = list(BLEND_WEIGHTS), True    # 6.4 hand-back starts now
                self.trusted.clear()
                self.trusted.append(row)

        self.seconds_in_attack = self.seconds_in_attack + 1 if self.in_attack else 0
        return {
            "flag": flag,
            "attack_type": self.attack_type if self.in_attack else sec_type,
            "p_attack": float(p_attack),
            "reason": reason,
            "in_attack_mode": self.in_attack,
            **self._position(row),
        }

    def _position(self, row: dict) -> dict:
        """Step 6.5 output: mode, est_lat, est_lon, conf_radius_m, seconds_in_attack.

        Attack mode: the fallback estimate ('road_dr' when snapped to a road, else 'sensor_only').
        The 3 seconds after an attack: blend estimate -> GPS with weights 0.33, 0.66, 1.0 (6.4).
        Otherwise the GPS fix, holding the last one if this second has none.
        """
        if self.in_attack and self.fb is not None:
            lat, lon = to_wgs84(float(self.fb["x"]), float(self.fb["y"]))
            return {"mode": self.fb["mode"], "est_lat": float(lat), "est_lon": float(lon),
                    "conf_radius_m": float(self.fb["r"]), "seconds_in_attack": self.seconds_in_attack}

        lat, lon, acc = _num(row.get("lat")), _num(row.get("lon")), _num(row.get("accuracy"))
        has_fix = np.isfinite(lat) and np.isfinite(lon)
        acc = acc if np.isfinite(acc) else GPS_DEFAULT_RADIUS_M
        if self.blend and self.fb is not None:
            if not self.blend_fresh:                      # the exit second already advanced fb
                self.fb = road_step(self.fb, row, self.road_net)
            self.blend_fresh = False
            w = self.blend.pop(0)
            gxy = to_utm(lat, lon) if has_fix else (np.nan, np.nan)
            bx, by = blend_to_gps((self.fb["x"], self.fb["y"]), (float(gxy[0]), float(gxy[1])), w)
            r = (1 - w) * float(self.fb["r"]) + w * acc
            if not self.blend:
                self.fb = None
            if has_fix:
                self.last_est = (lat, lon, acc)
            blat, blon = to_wgs84(bx, by)
            return {"mode": "gps", "est_lat": float(blat), "est_lon": float(blon),
                    "conf_radius_m": float(r), "seconds_in_attack": 0}

        if has_fix:
            self.last_est = (lat, lon, acc)
        lat, lon, r = self.last_est if self.last_est else (float("nan"),) * 3
        return {"mode": "gps", "est_lat": lat, "est_lon": lon, "conf_radius_m": r, "seconds_in_attack": 0}


def run_detector(bundle: dict, trip: pd.DataFrame, road_net: RoadNet | None = None,
                 p_attack=None, top=None, **detector_kwargs) -> pd.DataFrame:
    """Replay one trip (features + raw columns, sorted by t) through a fresh Detector.

    Scores all rows in one batch first so replay does not call the models per row.
    Precomputed p_attack/top (and Detector kwargs) let the ablation swap the decision layer.
    """
    trip = trip.sort_values("t").reset_index(drop=True)
    if p_attack is None:
        p_attack, top, _ = score_rows(bundle, trip)
    det = Detector(bundle, road_net, **detector_kwargs)
    out = [det.step(r, p, tt) for r, p, tt in zip(trip.to_dict("records"), p_attack, top)]
    res = pd.DataFrame(out)
    res.insert(0, "t", trip["t"].to_numpy())
    res.insert(0, "trip_id", trip["trip_id"].to_numpy())
    return res


def detect_trip(bundle: dict, raw: pd.DataFrame, road_tree=None, sea_polygon=None,
                road_net: RoadNet | None = None) -> pd.DataFrame:
    """Raw 1 Hz rows of one trip (Step 2.5 schema, truth columns optional) -> per-second output.

    Features (Step 4) -> detector + hysteresis (Step 5) -> position (Step 6.5). This is the one
    function the API calls, so offline replay and the live endpoint share the same code path.
    """
    return run_detector(bundle, prepare_rows(bundle, raw, road_tree, sea_polygon), road_net)


def prepare_rows(bundle: dict, raw: pd.DataFrame, road_tree=None, sea_polygon=None) -> pd.DataFrame:
    """Raw 1 Hz rows of one trip -> Step 4 features + the raw columns the Detector needs."""
    raw = raw.sort_values("t").reset_index(drop=True)
    if "trip_id" not in raw.columns:
        raw = raw.assign(trip_id="trip")
    imu_thr = bundle.get("feature_params", {}).get("imu_threshold")
    kwargs = {} if imu_thr is None else {"imu_threshold": float(imu_thr)}
    feats = trip_features(raw, road_tree, sea_polygon, **kwargs).drop(columns=["label"], errors="ignore")
    extra = [c for c in RAW_COLS if c not in feats.columns]
    return feats.merge(raw[["trip_id", "t"] + extra], on=["trip_id", "t"], how="left")
