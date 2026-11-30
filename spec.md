# TrueFix: Full Build Spec (Hack After Hours 2026)

Nov 30, 2026 · @Manogna Raju

## Overview

TrueFix detects when a phone's GPS is being jammed or spoofed, keeps giving the rider a usable position from the phone's motion sensors and the road map, and builds a live map of interference zones for delivery platforms and the RTA. Track: **Smart Cities / Urban Mobility**. Submission deadline: Dec 1, 8:00 AM. Pitch: Dec 1, from 9:40 AM.

**Problem in one line.** War-time GPS jamming and spoofing in the UAE has put drivers' locations in the sea or hundreds of km away, and delivery riders report 15 minute trips taking 30 because maps freeze and keep rerouting ([Dawn / AFP](https://www.dawn.com/news/1981534), [Rest of World](https://restofworld.org/2026/gps-disruption-gulf-gig-workers/), [Khaleej Times](https://www.khaleejtimes.com/uae/uae-gps-google-maps-waze-glitches-iran-attack)).

**The three parts of the product:**

1. **Detect.** An ML detector reads the location trace plus motion sensors every second and labels it: clean, jammed, spoofed (jump), spoofed (drift) or frozen.
2. **Recover.** When GPS is not trusted, TrueFix estimates position from the last trusted fix using speed and heading from the sensors, constrained to real roads from OpenStreetMap.
3. **Map.** Every detection is reported anonymously with the corrected position. The backend aggregates reports into hexagons and shows which zones are degraded right now.

**Safety line for the pitch and README.** TrueFix is purely defensive. Attacks are simulated by editing recorded data files. Nothing in this project transmits or generates radio signals.

### Guideline compliance checklist

- [ ] Repo named `hah26-<teamname>`, shared with the organizers before 8:00 AM
- [ ] Fresh repo, first commit after the Day 1 kickoff, no copied old code
- [ ] AI component is central: detector + fallback + interference map all depend on it
- [ ] Runnable prototype with setup steps that work on a clean machine
- [ ] Pitch deck PDF in `/pitch`
- [ ] No API keys or secrets committed (`.env` in `.gitignore`, `.env.example` committed)
- [ ] README covers: problem + track, solution + architecture, AI component (what, why, how tested), datasets / models / libraries / APIs with credits and licenses, team members + roles
- [ ] Pitch fits 5 minutes: Problem 1, Demo 2, AI 1, Impact 1

The architecture diagram below shows how the parts connect.

&#91;embedded content: TrueFix architecture · detect, recover, map\]

The road graph (dashed line) feeds both the features and the fallback. The heatmap receives only corrected positions, never spoofed ones.

## Step 1: Repo setup and folder structure

One person (Person 3) creates the repo in the first 15 minutes so everyone can push in parallel. Python 3.11 for everything except the web frontend, which is plain HTML + JavaScript with no build step.

**1.1 Create the repo**

1. On GitHub create `hah26-<teamname>` (private is fine), add all teammates as collaborators, add the organizers' account before the deadline.
2. Add a `.gitignore` with: `.env`, `__pycache__/`, `.venv/`, `data/raw/`, `data/cache/`, `*.graphml`, `.ipynb_checkpoints/`.
3. Add `.env.example` with placeholder names only, for example `NGROK_AUTHTOKEN=` and `API_BASE_URL=http://localhost:8000`.
4. Add an MIT `LICENSE` file.
5. Commit small and often. Every teammate commits their own work so the history shows real contributions.

**1.2 Folder structure**

```
hah26-<teamname>/
├── README.md
├── LICENSE
├── requirements.txt
├── .env.example
├── pitch/
│   └── TrueFix_pitch.pdf
├── data/
│   ├── raw/              # phone recordings (gitignored)
│   ├── cache/            # osmnx graphs (gitignored)
│   ├── areas/            # sea.geojson, area bounding boxes (committed)
│   ├── processed/        # parquet datasets after injection
│   └── demo/             # 3 to 5 small demo traces (committed)
├── truefix/              # the core Python package
│   ├── __init__.py
│   ├── geo.py            # projections, haversine, road graph loading
│   ├── simulate.py       # synthetic Dubai trajectories
│   ├── inject.py         # attack injection + labels
│   ├── features.py       # per-second feature windows
│   ├── detect.py         # rules + Isolation Forest + classifier + hysteresis
│   ├── fallback.py       # dead reckoning + road snapping
│   └── heatmap.py        # H3 aggregation of reports
├── api/
│   └── main.py           # FastAPI app
├── web/
│   ├── index.html        # replay demo (split maps + heatmap tab)
│   ├── phone.html        # live phone mode
│   └── app.js
├── scripts/
│   ├── build_dataset.py
│   ├── train.py
│   └── evaluate.py
├── models/
│   └── detector.joblib
├── results/
│   ├── metrics.json
│   └── figures/
└── tests/
    └── test_inject.py
```

**1.3 requirements.txt**

```
numpy
pandas
pyarrow
scikit-learn
scipy
joblib
osmnx
geopandas
shapely
pyproj
h3
fastapi
uvicorn[standard]
matplotlib
```

Pin versions with `pip freeze > requirements.txt` once everything installs, so the judges' setup matches yours.

**1.4 Coordinate system rule (agree on this before coding)**

- Store and send positions as WGS84 latitude / longitude (EPSG:4326).
- Do all distance, speed and dead reckoning maths in meters using UTM zone 40N (EPSG:32640), which covers Dubai. Put the two conversion functions in `truefix/geo.py` and make everyone import them.
- Sampling rate everywhere: **1 Hz** (one row per second). Sensor data recorded faster is averaged down to 1 Hz.

## Step 2: Trajectory data

Use two data sources: synthetic Dubai trips generated on the real road network (large, perfectly labelled, used for training), and real phone recordings from your team tonight (small, used to check the model works on real sensor noise). Output: one table of 1 Hz rows per trip, all with the same columns.

**2.1 Pick 2 demo areas and save them**

- **Dubai Marina + JBR** and **Downtown + Business Bay**. Riders named both as problem areas ([Rest of World](https://restofworld.org/2026/gps-disruption-gulf-gig-workers/)), and Marina sits on the coast, so a spoofed point landing in the sea is easy to show.
- Save each area's bounding box (north, south, east, west) in `data/areas/areas.json`.
- Draw a polygon over the sea next to Marina at [geojson.io](https://geojson.io) and save it as `data/areas/sea.geojson`. This is faster and more reliable than extracting coastline from OSM overnight.

**2.2 Download the road network once and cache it**

```python
import osmnx as ox
G = ox.graph_from_bbox(bbox=(west, south, east, north), network_type="drive")
G = ox.add_edge_speeds(G)          # fills speed_kph from maxspeed tags or defaults
G = ox.add_edge_bearings(G)
G_proj = ox.project_graph(G, to_crs="EPSG:32640")
ox.save_graphml(G_proj, "data/cache/marina.graphml")
```

Check the osmnx version you install: the `bbox` argument order changed between versions, so print the graph's node count to confirm it loaded the right area (expect a few thousand nodes, not 0 and not 500,000).

**2.3 Generate synthetic trips (`truefix/simulate.py`)**

For each trip:

1. Pick two random nodes at least 1.5 km apart and compute the shortest path by travel time.
2. Walk along the path's geometry second by second. Speed profile: accelerate at 1.5 to 2.5 m/s² up to the edge's speed limit (cap at 22 m/s, about 80 km/h), slow to 4 to 6 m/s through turns sharper than 45°, add 0 to 3 stops of 10 to 40 s at random intersections (traffic lights).
3. Record the true position every second. This is `true_x`, `true_y`.
4. Make the "phone GPS" from it: add Gaussian noise with 3 m standard deviation, and set `accuracy` to a random value between 3 and 8 m.
5. Make the "phone sensors" from the true motion: forward acceleration = change in speed per second + noise (0.3 m/s² standard deviation); yaw rate from gyro = change in heading per second + noise (0.02 rad/s) + a small constant bias (random between -0.005 and 0.005 rad/s, fixed per trip); compass heading = true heading + noise (8°) since magnetometers are noisy in cars.
6. GPS speed and GPS bearing = the noisy values the phone would report (true speed + 0.3 m/s noise, true bearing + 3° noise).

Generate about **400 trips** per area of 5 to 15 minutes each. That gives roughly 250,000 rows, which trains in under a minute.

**2.4 Record real trips tonight (Person 4)**

- Install **Sensor Logger** (free, iOS and Android). Turn on Location, Accelerometer, Gyroscope, Magnetometer and Orientation. Set sampling to 10 Hz or higher.
- Record 4 to 6 trips of 10 to 20 minutes: as a car passenger, in a taxi, on foot. Any area is fine for this step; Marina or Downtown is best if anyone can get there.
- Export as CSV zip, save to `data/raw/<name>_<date>/`.
- Write a loader that joins the sensor files on timestamp and averages everything down to 1 Hz.
- If any recording already shows jumps or sea positions (real jamming), keep it. Label those seconds by hand and mention it in the pitch: it is real evidence.

**2.5 Common schema (one row per second)**

| Column | Unit | Meaning |
| --- | --- | --- |
| trip\_id | text | which trip |
| t | s | seconds since trip start |
| lat, lon | degrees | GPS position reported by the phone (may be attacked) |
| gps\_speed | m/s | speed reported by GPS |
| gps\_bearing | degrees | direction reported by GPS |
| accuracy | m | accuracy the phone reports |
| acc\_fwd | m/s² | forward acceleration from accelerometer |
| acc\_energy | m/s² | standard deviation of acceleration magnitude in that second |
| gyro\_z | rad/s | yaw rate (turning) |
| compass | degrees | magnetometer heading |
| true\_lat, true\_lon | degrees | real position (synthetic: exact; real trips: the clean recording) |
| label | text | clean, jam, spoof\_jump, spoof\_drift, freeze |

Save each dataset as parquet in `data/processed/`. Commit 3 to 5 short demo trips (under 1 MB) to `data/demo/` so the judges can run the demo without regenerating anything.

## Step 3: Synthetic attack injection

This step creates labelled training data by editing the GPS columns of clean trips. Only `lat`, `lon`, `gps_speed`, `gps_bearing` and `accuracy` change. The motion sensors stay untouched, because jamming affects satellite signals, not the accelerometer or gyroscope. That difference is exactly what the detector learns.

**3.1 The four attack types**

The parameters are based on what people reported: positions in the sea, positions in cities hundreds of km away, frozen maps and constant rerouting.

| Label | What happens to GPS | Duration | Parameters to randomise |
| --- | --- | --- | --- |
| jam | Fix lost or very poor: `accuracy` rises to 50 to 500 m, position scatters 20 to 200 m around the last fix, about 30% of seconds have no fix at all (lat/lon empty) | 10 to 120 s | scatter radius, missing rate |
| spoof\_jump | Position teleports to a fake point and stays near it with 5 m jitter. Fake point is either in the sea polygon or 50 to 300 km away | 20 to 180 s | fake point, jitter |
| spoof\_drift | Offset from the true position grows steadily in one direction at 0.5 to 3 m/s, so it slides off the road slowly. Reported speed stays plausible | 60 to 300 s | drift speed, drift direction |
| freeze | Position, speed and bearing stay at the last value while the vehicle keeps moving | 10 to 90 s | duration |

Drift is the hardest to catch and the most realistic advanced spoof. Make sure at least 25% of injected attacks are drift.

**3.2 Injection rules (`truefix/inject.py`)**

1. Fix the random seed (`np.random.default_rng(42)`) so the dataset is reproducible.
2. Leave 30% of trips fully clean. They are needed to measure false alarms.
3. In the other trips inject 1 to 3 attacks at random start times, never overlapping, with at least 30 s of clean data between attacks and at least 30 s of clean data at the trip start (so the system has a trusted fix to start from).
4. Set `label` for every second inside an attack. Keep `true_lat`, `true_lon` untouched for evaluation.
5. Also store `attack_id` and `attack_start_t` per row, so evaluation can compute time to detect.

Sketch of the drift attack:

```python
def inject_drift(df, start, dur, rng):
    rate = rng.uniform(0.5, 3.0)                   # m/s
    direction = rng.uniform(0, 2 * np.pi)          # radians
    idx = df.index[(df.t >= start) & (df.t < start + dur)]
    k = df.loc[idx, "t"] - start                   # seconds into attack
    df.loc[idx, "x"] += rate * k * np.cos(direction)
    df.loc[idx, "y"] += rate * k * np.sin(direction)
    df.loc[idx, "label"] = "spoof_drift"
    # recompute lat/lon from x/y, and gps_bearing from the new positions
    return df
```

**3.3 Split by trip, not by row**

Split trips 70% train / 15% validation / 15% test using `trip_id`. If rows from the same trip appear in train and test, the scores will look much better than reality and a judge who knows ML will ask about it.

Also keep the real phone recordings from Step 2.4 completely out of training. Inject attacks into them separately and use them only as a second test set called "real-sensor test".

**3.4 Unit test (`tests/test_inject.py`)**

Check three things: injected rows have the right label, motion sensor columns are unchanged after injection, and clean trips have zero attack rows. This takes 10 minutes and protects you from a silent bug that ruins every metric.

## Step 4: Feature engineering

Each second gets one feature vector built only from the current and **past** seconds (never future ones), because the live phone mode cannot see the future. Window sizes: 5 s for fast attacks (jumps, freezes), 30 s for slow ones (drift). All distance maths in UTM meters.

**4.1 Feature list (`truefix/features.py`)**

| # | Feature | How to compute | Catches |
| --- | --- | --- | --- |
| 1 | step\_dist | distance between this fix and the previous fix (m) | jump |
| 2 | implied\_speed | step\_dist / dt (m/s) | jump |
| 3 | implied\_accel | change in implied\_speed per second | jump |
| 4 | speed\_gap | abs(implied\_speed - gps\_speed) | jump, drift |
| 5 | imu\_moving | 1 if acc\_energy over last 5 s is above a threshold tuned on clean data, else 0 | freeze |
| 6 | gps\_moving | 1 if implied\_speed over last 5 s is above 0.5 m/s, else 0 | freeze |
| 7 | motion\_mismatch | imu\_moving XOR gps\_moving | freeze, jump |
| 8 | repeat\_count | number of consecutive seconds with identical lat/lon | freeze |
| 9 | turn\_gap | abs(change in GPS bearing over 5 s - sum of gyro\_z over 5 s), wrapped to 0 to 180° | drift, jump |
| 10 | dist\_to\_road | distance from fix to nearest road edge (m) | drift, jump |
| 11 | road\_dist\_trend | slope of dist\_to\_road over last 30 s (m/s) | drift |
| 12 | on\_water | 1 if fix is inside sea.geojson | jump |
| 13 | accuracy, accuracy\_jump | reported accuracy and its change from last second | jam |
| 14 | missing\_rate | share of last 10 s with no fix | jam |
| 15 | dr\_divergence | distance between GPS fix and the dead reckoning estimate started from the fix 30 s ago (Step 6 function) | drift |
| 16 | rolling stats | mean and max of features 2, 4, 9, 10 over 5 s and 30 s | all |

Feature 15 is the strongest drift signal. GPS slowly sliding away from where the motion sensors say you are is exactly what drift looks like. It depends on Step 6, so build Step 6's `dead_reckon()` function early and share it.

**4.2 Implementation notes**

- Use pandas `groupby("trip_id").rolling(...)` so windows never cross from one trip into another.
- Nearest road distance: build a `shapely.STRtree` of all edge geometries once, then query per point. Do not loop over edges for each point, it will take hours.
- Missing fixes: fill lat/lon forward for distance features, but keep `missing_rate` so the model knows they were missing.
- Wrap all angle differences into 0 to 180° (for example 350° vs 10° is a 20° difference, not 340°).
- First 30 s of each trip: long windows are incomplete. Fill with the values available so far and add a column `warmup = 1` for those seconds.
- Save features to `data/processed/features_{split}.parquet` with the label column, `trip_id` and `t`.

**4.3 Sanity check before training (15 minutes, worth it)**

Plot `implied_speed`, `dist_to_road` and `dr_divergence` over time for one trip with each attack type, with the attack period shaded. If an attack does not visibly change any feature, the model will not catch it either. Fix the feature before moving on. Keep these plots: they are good README and deck material.

## Step 5: Detector models

The detector has three layers that are combined at the end: hard rules for physically impossible data, an unsupervised anomaly model, and a supervised classifier. Showing all three and comparing them is what makes the AI section strong in front of judges.

**5.1 Layer A: physics rules (instant, fully explainable)**

| Rule | Condition | Output |
| --- | --- | --- |
| Impossible speed | implied\_speed above 70 m/s (252 km/h) | spoof\_jump |
| In the sea | on\_water = 1 | spoof\_jump |
| Frozen | repeat\_count of 5 s or more while imu\_moving = 1 | freeze |
| No signal | missing\_rate above 0.5, or accuracy above 100 m | jam |

Each rule also returns a human sentence for the UI, for example: "Position moved 38.2 km in 1 s" or "Map frozen for 7 s while the phone is moving".

**5.2 Layer B: Isolation Forest (unsupervised baseline)**

- Train `sklearn.ensemble.IsolationForest(n_estimators=200, contamination=0.02, random_state=42)` on **clean training rows only**.
- Its `score_samples` output becomes an extra feature called `if_score`, and is also evaluated alone as a baseline.
- Why it matters for the pitch: it needs no attack labels, so it can flag new kinds of interference the team never simulated.

**5.3 Layer C: supervised classifier (main model)**

- `sklearn.ensemble.HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight="balanced", random_state=42)`. It is fast, handles missing values natively, and needs no extra install.
- Input: all Step 4 features + `if_score`. Output: probability for each of the 5 classes.
- `p_attack` = 1 minus P(clean).
- Tune on the validation set only. Things worth trying in order: window sizes, `max_iter`, dropping weak features. Stop tuning by 1 AM.

**5.4 Fusion and the decision**

1. If any rule fires, flag the second with the rule's class.
2. Otherwise flag if `p_attack` is above threshold τ. Choose τ on the validation set as the highest value that still keeps recall at 0.95 or more. Missing an attack is worse than a false alarm for a rider, so the pitch should say recall was prioritised.
3. Attack type shown = the rule's class, or the classifier's most likely non-clean class.

**5.5 Hysteresis (stops the UI flickering)**

- Enter **attack mode** after 2 flagged seconds in a row (1 second if a rule fired, since rules are certain).
- Leave attack mode only after 5 clean seconds in a row **and** the new GPS fix is within 50 m of the dead reckoning estimate. This stops a spoofer from "ending" the attack at a fake place.
- The last second before attack mode begins is stored as the **last trusted fix**, which Step 6 starts from.

**5.6 Explanations**

The UI must say why, not only that an attack was detected. For rules, use the rule sentence. For the classifier, show the 2 features furthest from their normal value, in plain words, for example: "GPS is 64 m away from where your motion sensors put you" (dr\_divergence) or "Position is 41 m from the nearest road" (dist\_to\_road). Compute "normal" as the 95th percentile of each feature on clean training data.

**5.7 Save**

`scripts/train.py` saves one file `models/detector.joblib` containing the Isolation Forest, the classifier, τ, the feature list and the 95th percentile table. The API loads only this file.

## Step 6: Fallback positioning

While in attack mode, TrueFix ignores GPS and estimates position from the last trusted fix using sensor speed and heading, then keeps that estimate on real roads. Build it in two stages: plain dead reckoning first (works by 11 PM), road-constrained version second.

**6.1 Starting state (taken at the last trusted fix)**

- Position (x, y) in UTM meters
- Speed v = average GPS speed over the last 3 trusted seconds
- Heading θ = average GPS bearing over the last 3 trusted seconds
- Current road edge = the edge nearest the last trusted fix
- Gyro bias = average gyro\_z over the last 30 trusted seconds in which GPS bearing barely changed (driving straight). Subtracting it stops the heading slowly rotating.

**6.2 Stage 1: plain dead reckoning (`dead_reckon()`)**

Every second (dt = 1):

1. Speed: v = clamp(v + acc\_fwd × dt, 0, 25). If acc\_energy is near zero for 3 s, set v = 0 (vehicle stopped).
2. Heading from gyro: θ\_gyro = θ + (gyro\_z - bias) × dt.
3. Blend with compass to stop long-term drift: θ = 0.98 × θ\_gyro + 0.02 × compass (blend angles using sin/cos, not raw degrees).
4. Position: x = x + v × sin(θ) × dt, y = y + v × cos(θ) × dt (θ measured clockwise from north).
5. Confidence radius: r = 5 m + 8% of the distance travelled since the trusted fix. Draw this as a circle on the map.

This function is also what Step 4 feature 15 (dr\_divergence) uses, so write it as a pure function in `truefix/fallback.py` with no API or UI code inside.

**6.3 Stage 2: road-constrained estimate (the version shown in the demo)**

Plain dead reckoning slowly leaves the road. Cars only move along roads, so use the road graph as a constraint:

1. Keep the state as (current edge, distance along that edge) instead of free x, y.
2. Each second, move forward along the edge by v × dt.
3. When the end of the edge is reached, look at the next edges leaving that intersection. Pick the one whose bearing is closest to the sensor heading θ. If the heading change from the gyro over the last 5 s is under 20°, prefer the edge that continues straight.
4. If no outgoing edge is within 60° of θ, fall back to plain dead reckoning for that second and mark mode as "sensor only".
5. Output point = the point at that distance along the edge geometry (`shapely` `LineString.interpolate`).
6. Confidence radius as in 6.2, but grow it at 4% instead of 8% while snapped to a road, since the road constraint removes sideways error.

One-way streets: osmnx keeps edge direction for drive networks, so only follow edges in their allowed direction.

**6.4 Returning to GPS**

When Step 5 hysteresis says the attack is over, blend from the estimate to GPS over 3 seconds (weights 0.33, 0.66, 1.0) so the marker does not jump on screen.

**6.5 Output per second**

| Field | Example |
| --- | --- |
| mode | gps, road\_dr, sensor\_only |
| est\_lat, est\_lon | corrected position |
| conf\_radius\_m | 18.4 |
| seconds\_in\_attack | 42 |

**6.6 Honest limitation**

Dead reckoning error grows over time, so a long attack in a dense street grid will eventually pick a wrong turn. Measure this in Step 10 (error against attack duration) and say it in the pitch. A natural next step to mention: phones can also use Wi-Fi and cell tower positioning, which jamming does not affect.

## Step 7: Interference heatmap backend

The heatmap turns many riders' detections into a live map of degraded zones. This is the data insight layer from the guidelines: raw detections become a decision a platform or the RTA can act on.

**7.1 Event a phone reports**

Sent once when attack mode starts, then every 30 s while it lasts:

```json
{
  "device_hash": "a91f...",
  "t": "2026-12-01T09:42:10+04:00",
  "est_lat": 25.0805,
  "est_lon": 55.1403,
  "attack_type": "spoof_jump",
  "p_attack": 0.97
}
```

The position sent is the **corrected estimate**, never the spoofed GPS point. Otherwise every report would land in the sea or in another country.

**7.2 Aggregation (`truefix/heatmap.py`)**

1. Convert each event to an H3 hexagon at resolution 8 (`h3.latlng_to_cell(lat, lon, 8)` in h3 v4). One res-8 hexagon is roughly 0.7 km², about one neighbourhood block.
2. Keep only the last 30 minutes of events.
3. Every phone also sends a lightweight "active here" ping every 5 minutes, so you know how many devices were in each hexagon, not only how many reported problems.
4. Score per hexagon = unique devices with an attack event / unique active devices.
5. Colour: red if score is 0.3 or more **and** at least 3 devices reported; amber if score is 0.1 or more; otherwise no colour. The minimum of 3 devices stops one faulty phone turning a zone red.
6. Also return the most common attack type per hexagon.

**7.3 Privacy rules (put these in the README)**

- `device_hash` = SHA-256 of a random ID that resets every day. No names, no phone numbers.
- No full trips are stored, only single events with a rounded position.
- Events older than 24 hours are deleted.

**7.4 Demo data: simulated fleet**

For the demo nobody will have 200 phones, so `scripts/simulate_fleet.py` creates 200 simulated riders driving synthetic trips (Step 2.3). Mark two interference zones: a 1.5 km circle in Dubai Marina and a 1 km circle in Downtown. Riders inside a zone get attacks injected with 60% probability per minute, riders outside with 1%. Run the detector on all of them and post the resulting events to the backend. The heatmap should then show red in exactly those two zones. This doubles as a test: if the heatmap does not match the zones you planted, something is broken.

In the pitch, say clearly that the fleet is simulated and the zones were planted on purpose to test the aggregation.

**7.5 What a platform does with it (impact slide)**

- Show riders a warning before they enter a red zone.
- Widen promised delivery times for orders going into red zones.
- Give the RTA or telecom regulator a live and historical record of where civilian navigation is affected.

## Step 8: FastAPI endpoints

One FastAPI app in `api/main.py` loads `models/detector.joblib` and the cached road graph once at startup, then serves everything. Run with `uvicorn api.main:app --reload --port 8000`. FastAPI generates interactive docs at `/docs` automatically, which is a quick thing to show if a judge asks about the backend.

| Method | Path | Input | Returns |
| --- | --- | --- | --- |
| GET | /health | nothing | `{"status":"ok","model_loaded":true}` |
| GET | /demo/trips | nothing | list of demo trips with their attack types |
| GET | /demo/trips/{trip\_id} | trip id | the full processed trip: raw GPS, truth, detector output, corrected position per second |
| POST | /detect | JSON list of 1 Hz rows (Step 2.5 schema, no truth columns) | per second: flag, attack\_type, p\_attack, reason, mode, est\_lat, est\_lon, conf\_radius\_m |
| WS | /ws/live | one row per second from the phone | one result per second, same fields as /detect |
| POST | /report | event from Step 7.1 | `{"ok":true}` |
| POST | /ping | device\_hash, lat, lon | `{"ok":true}` |
| GET | /heatmap?minutes=30 | window length | GeoJSON FeatureCollection of hexagons with score, colour, top attack type |

**8.1 Implementation notes**

- Define request and response bodies with Pydantic models, so bad input gets a clear 422 error instead of a crash.
- The live WebSocket keeps a per-connection state object: the last 30 rows, attack mode on or off, the last trusted fix, and the fallback state. Feature computation reuses the same functions as training, so live and offline results match.
- Precompute the demo trips' detector output when the server starts, so the replay demo never waits on the model.
- Store heatmap events in memory (a Python list or SQLite). There is no need for a real database tonight.
- Turn on CORS (`fastapi.middleware.cors.CORSMiddleware`) so the frontend can call the API from another port or from ngrok.
- Serve the `web/` folder from the same app with `StaticFiles`, so one ngrok URL serves both the API and the pages.

## Step 9: Frontend demo

The frontend has three views: a replay view (the main demo), a heatmap view, and a live phone page. Use plain HTML + JavaScript + Leaflet with OpenStreetMap tiles, no framework, so nothing breaks at 4 AM because of a build tool.

**9.1 Replay view (`web/index.html`), the 2 minute demo**

Layout from top to bottom:

1. **Top bar:** TrueFix logo text, a dropdown to pick a demo trip ("Marina, spoof jump into sea", "Downtown, slow drift", "Business Bay, freeze", "Clean trip"), Play / Pause, speed buttons 1x / 5x / 10x.
2. **Two maps side by side, same zoom and centre, moving together:**
   - Left, titled "What your phone shows": raw GPS as a red line and a red marker.
   - Right, titled "What TrueFix shows": the corrected position. Marker is green in GPS mode, amber in road\_dr mode, grey in sensor\_only mode, with the confidence circle around it. The true path is a thin dashed grey line for comparison (label it "actual path").
3. **Alert banner** over the right map when attack mode starts, for example: "Spoofing detected: position moved 38.2 km in 1 s. Using motion sensors + road map." It turns green with "GPS trusted again" when the attack ends.
4. **Timeline strip** under both maps: one row showing where attacks were injected (truth), one row showing where TrueFix flagged them (detected), with a moving playhead. Judges see detection lining up with the real attack at a glance.
5. **Live numbers panel:** current error of raw GPS vs error of TrueFix in meters, seconds in attack, attack type, p\_attack.

To keep the maps in sync, listen to each map's `move` event and call `setView` on the other one with a flag that prevents an infinite loop, or use the Leaflet.Sync plugin.

**9.2 Heatmap view (tab 2)**

- One full-width map of Dubai with the H3 hexagons from `GET /heatmap` drawn as polygons: red / amber fill at 0.5 opacity.
- Click a hexagon: popup with score, number of devices affected, most common attack type.
- Refresh every 10 s, and a button "Run fleet simulation" that triggers Step 7.4, so the hexagons fill in live during the pitch.

**9.3 Live phone page (`web/phone.html`)**

This page lets a judge use TrueFix on their own phone.

1. A big "Start" button. On iPhone, motion sensors need permission requested from a button tap: call `DeviceMotionEvent.requestPermission()` inside the click handler.
2. `navigator.geolocation.watchPosition(cb, err, {enableHighAccuracy: true})` for GPS.
3. `devicemotion` event for acceleration and rotation rate, `deviceorientation` for compass heading.
4. Average everything into one row per second and send it over the WebSocket `/ws/live`. Show the returned mode, position and alert.
5. A "Simulate attack" button that edits the next 30 GPS rows before sending them (adds a 30 km jump). The radio signal is never touched, only the data in the browser, so this is safe to do in the auditorium.

Browsers only allow location and motion sensors on HTTPS pages, so run `ngrok http 8000` and open the https URL ngrok gives you. Put the ngrok token in `.env`, never in the code.

**9.4 Design notes**

- Use OpenStreetMap tiles with the required credit text "© OpenStreetMap contributors" visible in the map corner.
- Big fonts for the banner and numbers: the auditorium screen is far from the judges.
- Test the page on the actual projector resolution if you can get to the auditorium early, or at least at 1920 × 1080 in the browser.
- Red / green alone is hard for colour blind viewers, so the banner text and the marker shape (circle vs triangle) also show the mode.

## Step 10: Evaluation and metrics

`scripts/evaluate.py` runs the full system (rules + models + hysteresis + fallback) on the test sets and writes `results/metrics.json` plus the figures in `results/figures/`. Every number in the README and the deck comes from this script, so it must run end to end in one command. Fill the tables below only with your real output.

**10.1 Test sets**

- **Synthetic test:** the 15% of trips held out in Step 3.3, both areas.
- **Real-sensor test:** your phone recordings with injected attacks (never used in training).
- **Clean-only test:** the clean trips from both sets, for false alarm rate.

**10.2 Detection metrics, per attack type**

| Attack type | Precision | Recall | F1 | Event detection rate | Median time to detect (s) |
| --- | --- | --- | --- | --- | --- |
| jam |  |  |  |  |  |
| spoof\_jump |  |  |  |  |  |
| spoof\_drift |  |  |  |  |  |
| freeze |  |  |  |  |  |

- Precision, recall and F1 are per second, after hysteresis.
- Event detection rate = share of attacks with at least one flagged second inside them.
- Time to detect = seconds from attack start to first flagged second, only for detected attacks.
- Plus one number on the clean-only test: **false alarms per hour** of driving. A rider will turn the feature off if it cries wolf, so this number matters.

**10.3 Ablation: which layer earns its place**

| System | Macro F1 | Drift recall | False alarms / hour |
| --- | --- | --- | --- |
| Rules only |  |  |  |
| Isolation Forest only |  |  |  |
| Classifier only |  |  |  |
| Rules + IF + classifier (TrueFix) |  |  |  |

Expect rules to catch jumps and sea positions well but miss drift completely. That gap is the argument for ML, so state it directly in the pitch.

**10.4 Position accuracy during attacks (headline result)**

For every second inside an attack, measure distance to the true position for raw GPS and for TrueFix. Report median and 90th percentile.

| Attack duration | Raw GPS median error (m) | TrueFix median error (m) | TrueFix 90th percentile (m) |
| --- | --- | --- | --- |
| 0 to 30 s |  |  |  |
| 30 to 60 s |  |  |  |
| 60 to 120 s |  |  |  |
| over 120 s |  |  |  |

Also report results separately for the synthetic and real-sensor test sets. If the real-sensor numbers are worse, say so: it is expected and it shows honest testing.

**10.5 Figures to produce**

1. Confusion matrix of the 5 classes (synthetic test).
2. Line chart: TrueFix error against seconds since attack start, median with a shaded band from 25th to 75th percentile. This shows how long the fallback stays useful.
3. Example trip plot: raw GPS, true path and TrueFix path on one map with the attack shaded (from Step 4.3 plots).
4. Bar chart from the ablation table.

**10.6 Fairness checks a judge may ask about**

- Results come from trips the model never saw (split by trip).
- The threshold τ was chosen on validation, not test.
- Synthetic data is cleaner than reality, which is why the real-sensor test exists.

## Step 11: README

The README must cover the 5 points from the guidelines, in that order, plus setup. Person 4 starts writing it at 11 PM from this doc and fills in numbers after Step 10 runs. Suggested outline:

1. **Title + one line:** "TrueFix: detects GPS jamming and spoofing on phones and keeps riders on the right road." Add a GIF or screenshot of the split-map demo.
2. **Problem and track:** Smart Cities / Urban Mobility. Three sentences on GPS interference in the UAE with links to the news sources, and who is affected (delivery riders, taxi and ride-hailing drivers, anyone navigating).
3. **Solution and architecture:** the three parts (detect, recover, map), the architecture diagram as an image, and a short description of each folder.
4. **AI / data component, with three sub-headings the judges will look for:**
   - *What it does:* rules + Isolation Forest + gradient boosting classifier labelling every second, dead reckoning with road constraints, H3 aggregation.
   - *Why this approach:* rules for physically impossible data; unsupervised model for unknown attack types; supervised model for slow drift that no single threshold catches; road graph because cars only move on roads.
   - *How we tested it:* data splits, the 4 attack types, the tables and figures from Step 10, and the limitations.
5. **Datasets, models, libraries and APIs with credits and licenses:**

| Item | Use | License |
| --- | --- | --- |
| OpenStreetMap data (via osmnx) | road network, map tiles | ODbL, credit "© OpenStreetMap contributors" |
| osmnx | road graph download | MIT |
| scikit-learn | Isolation Forest, classifier, metrics | BSD-3-Clause |
| numpy, pandas, scipy | data processing | BSD |
| geopandas, shapely, pyproj | geometry, projections | BSD / MIT |
| h3 (Uber) | hexagon aggregation | Apache-2.0 |
| FastAPI, uvicorn | API server | MIT / BSD |
| Leaflet | web maps | BSD-2-Clause |
| Sensor Logger app | recording real phone data | free app, credit its author |
| ngrok | HTTPS tunnel for demo | service, free tier |

Check each license on the project's page before submitting, and add anything else you install.

6. **Team members and roles:** names + what each person built.
7. **Setup (must work on a clean laptop):**

```bash
git clone https://github.com/<you>/hah26-<teamname>.git
cd hah26-<teamname>
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/build_dataset.py     # simulate trips, inject attacks, build features
python scripts/train.py             # trains and saves models/detector.joblib
python scripts/evaluate.py          # writes results/metrics.json and figures
uvicorn api.main:app --port 8000    # then open http://localhost:8000
```

Commit the trained `models/detector.joblib` and the demo trips too, so judges can skip straight to the last line.

8. **Safety and privacy:** defensive only, attacks simulated in data, no radio transmission; the privacy rules from Step 7.3.
9. **Limitations and next steps:** drift over long attacks, synthetic training data, adding Wi-Fi / cell positioning, an SDK for delivery apps.

Ask a teammate who did not write it to follow the setup steps on their own laptop at 6 AM. If they get stuck anywhere, fix the README.

## Step 12: Pitch deck and demo script

The pitch is 5 minutes live plus 3 minutes of questions. The deck is a PDF in `/pitch`, 8 slides, made after Step 10 so it uses real numbers. One person presents, one runs the demo laptop.

**12.1 Slides**

| # | Slide | Content | Time |
| --- | --- | --- | --- |
| 1 | Hook | A real screenshot of a car shown in the sea on a map (from the news articles, credited) + "This happened in Dubai this year." | 0:20 |
| 2 | Problem | Who is hurt: delivery riders, taxi and ride-hailing drivers, every resident navigating. One rider quote: a 15 minute delivery took 30. Why: defensive jamming and spoofing during the regional conflict. | 0:40 |
| 3 | Solution | Three icons: Detect, Recover, Map. One sentence each. | 0:20 |
| 4 | Live demo | Switch to the browser (script below). | 2:00 |
| 5 | AI: how it works | Small architecture diagram: features, rules, Isolation Forest, classifier, fallback, heatmap. | 0:30 |
| 6 | AI: how we tested it | Detection table (per attack type), the error vs time chart, one line on the real-sensor test. | 0:30 |
| 7 | Impact | Who uses it: delivery platforms as an SDK, ride-hailing, RTA / regulator dashboard. Next: Wi-Fi and cell positioning, real interference data from a pilot with one platform. | 0:40 |
| 8 | Thank you | Team names, roles, repo link, QR code to `phone.html` so judges can try it. | 0:00, leave up during Q&A |

**12.2 Demo script (2 minutes)**

1. *(0:00)* Pick "Marina, spoof jump into sea", press Play at 5x. Say: "Left is what a normal phone shows. Right is TrueFix."
2. *(0:15)* The attack starts: left marker jumps into the sea, banner appears on the right. Say: "TrueFix caught it in under a second because the phone moved 38 km in one second, which is physically impossible." Use the real number on screen.
3. *(0:35)* Point at the amber marker staying on the road with its circle. "Now it navigates using the motion sensors and the road map."
4. *(0:50)* Switch to "Downtown, slow drift". "This is the hard one: GPS slides off slowly, no single rule catches it. This is where the machine learning model earns its place." Show it flagging after a few seconds.
5. *(1:20)* Switch to the Heatmap tab, press "Run fleet simulation". Red hexagons appear over Marina and Downtown. "Every phone reports anonymously, so the platform sees where navigation is broken right now."
6. *(1:45)* If time allows: invite a judge to scan the QR code and press "Simulate attack" on their own phone.

**12.3 Backup plan**

- At 6 AM, screen-record the full demo (OBS or the built-in screen recorder) and keep the video on the laptop desktop and on a USB stick.
- If the Wi-Fi fails: the replay view works on localhost with no internet only if the map tiles are cached. Open every demo trip once with internet on the morning of the pitch, or keep the video ready.
- Close all other apps and notifications on the demo laptop.

**12.4 Likely judge questions and answers**

| Question | Answer to prepare |
| --- | --- |
| Why not just use Google's fused location? | Fused location still depends heavily on satellite positioning outdoors and does not tell the user or the app that the position is under attack. TrueFix adds an explicit integrity check and a fallback. |
| Your data is synthetic. Does it work in reality? | Show the real-sensor test results. Explain the attack patterns come from what riders reported. Next step is a pilot with real interference data. |
| How long does the fallback stay accurate? | Show the error vs time chart and say the honest number from your results. |
| Can't an attacker spoof slowly enough to avoid detection? | Very slow drift is the hardest case, which is why the motion sensors and road constraint matter. State your drift recall. |
| Is this legal / safe to build? | Fully defensive. Attacks exist only as edited data. No signal is transmitted. |
| Privacy? | Daily-resetting anonymous ID, single events only, deleted after 24 hours. |
| Who pays for it? | Delivery and ride-hailing platforms lose money on late orders and wrong pickups. An SDK is a B2B product. The RTA dashboard is a public-sector use. |
| Why gradient boosting and not deep learning? | Tabular features, small data, needs to run fast on a phone, and explainable for the alert text. A sequence model (GRU) is a next step. |

Rehearse the full pitch with a timer at least twice before 9 AM. Cut words, not the demo.

## Step 13: Timeline, team split, risks

You have about 13 hours to the 8:00 AM deadline. Work in parallel from 7:30 PM and meet at each checkpoint for 10 minutes to merge and check you are on track.

**13.1 Team split**

| Person | Owns | Steps |
| --- | --- | --- |
| 1 | Data + ML: simulation, attack injection, features, detector, evaluation | 2.1 to 2.3, 3, 4, 5, 10 |
| 2 | Fallback positioning + road graph code in `geo.py` | 2.2, 6, help with 4 (feature 15) |
| 3 | Repo, API, frontend, heatmap, deployment | 1, 7, 8, 9 |
| 4 | Real recordings, README, deck, demo video, rehearsal | 2.4, 11, 12 |

With 3 people, Person 4's work is split: Person 3 takes the deck, Person 1 takes the README.

**13.2 Checkpoints (Nov 30 evening to Dec 1 morning)**

1. **7:30 PM:** repo live, folder structure pushed, coordinate rule agreed, road graphs for both areas cached, sea polygon drawn.
2. **9:00 PM:** synthetic trips generating; attack injection working with unit test passing; `dead_reckon()` stage 1 working on a clean trip; API skeleton returns `/health`; Leaflet split map shows one hardcoded trip. Person 4 has recorded at least 2 real trips.
3. **11:00 PM:** full feature table built; rules + Isolation Forest + classifier trained once; first metrics printed. Replay view plays a trip from `/demo/trips/{id}` with the banner. README draft started.
4. **1:00 AM:** road-constrained fallback (stage 2) working; hysteresis done; detector tuned on validation; tuning stops here. Heatmap endpoint returns hexagons from the fleet simulation.
5. **3:00 AM:** `evaluate.py` produces all tables and figures; phone page works over ngrok on at least one iPhone and one Android; demo trips chosen and committed. Short sleep in shifts if possible.
6. **5:30 AM:** README complete with real numbers; deck complete and exported to PDF in `/pitch`.
7. **6:30 AM:** a teammate follows the README setup on a clean laptop; demo video recorded; final bug fixes only.
8. **7:30 AM:** final commit and push. Check on GitHub that `/pitch/*.pdf`, the model file and the demo trips are there and that no `.env` was pushed. Repo shared with organizers.
9. **8:00 AM:** deadline. Nothing pushed after this counts.

**13.3 Cut list (drop in this order if you fall behind)**

1. Live phone page (keep the replay demo, which is the main demo).
2. Real-sensor test set (keep synthetic test, say real data is the next step).
3. Road-constrained fallback (keep plain dead reckoning with the confidence circle).
4. Isolation Forest layer (keep rules + classifier).

Never cut: the detection metrics table, the replay demo, the README AI section.

**13.4 Risks and fixes**

| Risk | Fix |
| --- | --- |
| osmnx download slow or blocked on campus Wi-Fi | Download once from a phone hotspot, save graphml to `data/cache/`, share the file with the team over a drive link |
| Model does not catch drift | Check feature 15 (dr\_divergence) is correct; increase drift share in training to 35%; lower τ on validation |
| Too many false alarms on clean trips | Raise τ; require 3 flagged seconds instead of 2 before entering attack mode |
| Fallback takes wrong turns | Use stage 1 dead reckoning with the confidence circle; mention it as a limitation |
| iPhone blocks motion sensors | Permission must be requested inside a button tap; test on Safari, not Chrome for iOS |
| ngrok down or blocked | Run the replay demo on localhost; it does not need the phone page |
| Projector or Wi-Fi fails during pitch | Play the 6 AM demo video |
| Merge conflicts at 3 AM | Each person owns separate files (13.1); pull before every push |
