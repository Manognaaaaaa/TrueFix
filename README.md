# TrueFix: detects GPS jamming and spoofing on phones and keeps riders on the right road.

![Replay demo: the phone's GPS jumps 2.9 km into the sea (left); TrueFix flags the spoof and keeps the rider on the road using motion sensors and the road map (right)](docs/demo_split_map.png)

*Replay demo, Marina trip 100 s in: the raw GPS has jumped into the sea (left, 2.9 km off); TrueFix flagged the
spoof in the same second and keeps the rider on the road, 11 m from the true position (right).*

> **Safety:** TrueFix is purely defensive. Attacks are simulated by editing recorded data files. Nothing in this
> project transmits or generates radio signals.

---

## 1. Problem and track

**Track:** Smart Cities / Urban Mobility (Hack After Hours 2026).

War-time GPS jamming and spoofing in the UAE has put drivers' locations in the sea or hundreds of kilometres away
([Dawn / AFP](https://www.dawn.com/news/1981534),
[Khaleej Times](https://www.khaleejtimes.com/uae/uae-gps-google-maps-waze-glitches-iran-attack)). Delivery riders
report 15-minute trips taking 30 because maps freeze and keep rerouting
([Rest of World](https://restofworld.org/2026/gps-disruption-gulf-gig-workers/)). Phones do not tell the user or the
app that the position is under attack, so navigation silently breaks.

**Who is affected:** delivery riders, taxi and ride-hailing drivers, and anyone in the city navigating by phone.

## 2. Solution and architecture

TrueFix has three parts:

1. **Detect.** An ML detector reads the location trace plus the phone's motion sensors every second and labels it:
   clean, jammed, spoofed (jump), spoofed (drift) or frozen, with a plain-language reason.
2. **Recover.** While GPS is not trusted, TrueFix estimates the position from the last trusted fix using speed and
   heading from the sensors, constrained to real roads from OpenStreetMap.
3. **Map.** Every detection is reported anonymously with the *corrected* position. The backend aggregates reports
   into H3 hexagons and shows which zones are degraded right now.

![TrueFix architecture: detect, recover, map](docs/architecture.png)

The road graph feeds both the features and the fallback. The heatmap receives only corrected positions, never
spoofed ones.

| Folder | What is in it |
| --- | --- |
| `truefix/` | Core Python package, no UI or API code. `geo.py` (WGS84 / UTM 40N conversions, road graph and sea polygon loading), `simulate.py` (synthetic Dubai trips), `inject.py` (attack injection + labels), `features.py` (per-second features), `detect.py` (rules, Isolation Forest, classifier, hysteresis, explanations), `fallback.py` (dead reckoning + road-constrained estimate), `heatmap.py` (H3 aggregation) |
| `api/` | `main.py`: FastAPI app (REST + `/ws/live` WebSocket); also serves `web/` |
| `web/` | `index.html` + `app.js`: replay demo (split maps) and heatmap tab; `phone.html`: live phone mode |
| `scripts/` | `build_dataset.py`, `train.py`, `evaluate.py`, `make_demo_trips.py`, `simulate_fleet.py` |
| `data/areas/` | Area bounding boxes (`areas.json`) and the sea polygon next to Dubai Marina (`sea.geojson`) |
| `data/cache/` | The two OpenStreetMap drive networks (`marina.graphml`, `downtown.graphml`), projected to UTM 40N |
| `data/demo/` | 4 held-out test trips used by the replay demo |
| `models/` | `detector.joblib`: Isolation Forest, classifier, threshold, feature list, percentile table |
| `results/` | `metrics.json` and `figures/`, all written by `scripts/evaluate.py` |
| `tests/` | Unit tests (`pytest`) |

Coordinate rule: positions are stored and sent as WGS84 latitude / longitude (EPSG:4326); all distance, speed and
dead reckoning maths is done in metres in UTM zone 40N (EPSG:32640) via `truefix.geo.to_utm()` / `to_wgs84()`.
Everything runs at 1 Hz (one row per second).

## 3. AI / data component

### What it does

- **Detector, every second, in three layers:**
  - *Physics rules* for impossible data (position moving faster than 70 m/s, position in the sea, map frozen while
    the phone is moving, lost or very poor fix). Each rule returns a sentence with the real numbers, for example
    "Position moved 29.9 km in 1 s".
  - *Isolation Forest* (unsupervised, trained on clean driving only); its anomaly score is also a classifier input.
  - *Gradient boosting classifier* (`HistGradientBoostingClassifier`) over 33 causal features (current and past
    seconds only) plus the Isolation Forest score: implied speed and acceleration, GPS-vs-motion-sensor disagreement, frozen-fix counters, turn
    disagreement between GPS bearing and gyroscope, distance to the nearest road and its trend, in-the-sea flag,
    accuracy and missing-fix rate, and the distance between the GPS fix and a 30-second dead reckoning estimate.
  - *Fusion and hysteresis:* a rule decides if one fires, otherwise the classifier against a threshold τ chosen on
    validation. Attack mode starts after 2 flagged seconds (1 if a rule fired) and ends after 5 clean seconds when
    GPS motion agrees with the motion sensors again, or after 30 clean seconds. Classifier alerts are explained by
    the 2 features furthest above their normal (clean 95th percentile) value, in plain words.
- **Fallback positioning:** dead reckoning from the last trusted fix (gyro with bias removed, blended with the
  compass), kept on the directed OpenStreetMap road graph: it moves along the current road, picks the next road at
  junctions by heading (straight if the gyro has not turned), respects one-way streets, and drops to sensor-only
  mode when no road fits. It blends back to GPS over 3 seconds when the attack ends.
- **Interference map:** anonymous reports aggregated into H3 resolution-8 hexagons over the last 30 minutes;
  score = devices that reported an attack / devices active in the hexagon; red needs a score of at least 0.3 *and*
  at least 3 reporting devices, amber a score of at least 0.1.

### Why this approach

- **Rules** for physically impossible data: instant, need no training, and give the alert its human sentence.
- **Unsupervised model** (Isolation Forest) because it needs no attack labels and could flag interference we never
  simulated.
- **Supervised model** for slow drift, which no single threshold catches: the ablation below shows rules and the
  Isolation Forest each catch about 2% of drift seconds, the classifier 79%.
- **Gradient boosting, not deep learning:** tabular features, small data, fast enough for 1 Hz on a laptop or phone,
  handles missing values natively, and is explainable for the alert text.
- **Road graph** because cars only move on roads; it removes most of the sideways error of dead reckoning.

### How we tested it

**Data.** OpenStreetMap drive networks for Dubai Marina + JBR and Downtown + Business Bay. 800 synthetic trips (400
per area, 5 to 15 minutes, 483,591 one-second rows) driven on the real road graph, with phone GPS noise (3 m),
noisy accelerometer, gyroscope (with a per-trip bias) and compass. Phones that are parked repeat their exact fix
half of the time, 30% of trips start parked, and cars drive 1.5 to 12 m to the side of the road centre line with
lane changes.

**Attacks** are injected by editing only the GPS columns (the motion sensors stay untouched, which is exactly what
the detector learns): 30% of trips stay fully clean; the others get 1 to 3 non-overlapping attacks with at least 30 s
of clean data before each one. 1,082 attacks in total, 34.5% of them drift.

| Label | What happens to GPS | Duration |
| --- | --- | --- |
| jam | accuracy 50 to 500 m, position scattered 20 to 200 m, about 30% of seconds with no fix | 10 to 120 s |
| spoof_jump | position teleports into the sea polygon or 50 to 300 km away, 5 m jitter | 20 to 180 s |
| spoof_drift | offset grows steadily at 0.5 to 3 m/s in one direction; reported speed stays plausible | 60 to 300 s |
| freeze | position, speed and bearing stay at the last value while the vehicle keeps moving | 10 to 90 s |

**Splits and fairness.** Trips (not rows) are split 70 / 15 / 15 into 560 train, 120 validation and 120 test trips.
Models are trained on train only; τ and the hysteresis exit rule were chosen on validation; every number below
comes from the 120 test trips the system never saw, produced in one command by `scripts/evaluate.py` (which also
writes `results/metrics.json` with the metric definitions). All seconds are judged **after hysteresis**, with the
full system (rules + Isolation Forest + classifier + hysteresis + road-constrained fallback) running second by
second through the same code path as the live API.

**Detection per attack type (synthetic test set)**

| Attack type | Precision | Recall | F1 | Event detection rate | Median time to detect (s) | Attacks |
| --- | --- | --- | --- | --- | --- | --- |
| jam | 0.986 | 0.958 | 0.972 | 1.000 | 0 | 39 |
| spoof_jump | 0.612 | 1.000 | 0.759 | 1.000 | 0 | 40 |
| spoof_drift | 0.996 | 0.770 | 0.868 | 1.000 | 24 | 52 |
| freeze | 1.000 | 0.956 | 0.977 | 0.972 | 1 | 36 |

False alarms per hour on clean-only trips: **0.00** (0 alarms in 5.49 h over 36 clean trips). 5-class macro F1
(per second, after hysteresis): 0.906.

**Ablation: which layer earns its place** (macro F1 here is clean vs attack, because the Isolation Forest cannot
name attack types)

| System | Macro F1 (clean vs attack) | Drift recall | False alarms / hour |
| --- | --- | --- | --- |
| Rules only | 0.707 | 0.021 | 0.00 |
| Isolation Forest only | 0.710 | 0.021 | 0.00 |
| Classifier only | 0.916 | 0.787 | 0.00 |
| Rules + IF + classifier (TrueFix) | 0.915 | 0.787 | 0.00 |

Rules and the Isolation Forest alone miss almost all drift; that gap is the argument for the supervised model. On
this synthetic test set the rules add no measurable F1 on top of the classifier (0.915 vs 0.916); they stay because
they are instant, need no training and produce the human-readable alert.

**Position accuracy during attacks (synthetic test set)**

| Attack duration | Raw GPS median error (m) | TrueFix median error (m) | TrueFix 90th percentile (m) | Attacks | Seconds |
| --- | --- | --- | --- | --- | --- |
| 0 to 30 s | 181 | 9 | 21 | 16 | 305 |
| 30 to 60 s | 328 | 14 | 90 | 30 | 1378 |
| 60 to 120 s | 505 | 32 | 362 | 68 | 5913 |
| over 120 s | 197 | 112 | 826 | 53 | 10080 |
| all attacks | 271 | 58 | 604 | 167 | 17676 |

| Attack type | Raw GPS median error (m) | TrueFix median error (m) | TrueFix 90th percentile (m) | Seconds where TrueFix is closer |
| --- | --- | --- | --- | --- |
| jam | 358 | 33 | 432 | 0.91 |
| spoof_jump | 25081 | 39 | 458 | 1.00 |
| spoof_drift | 121 | 95 | 798 | 0.43 |
| freeze | 388 | 17 | 401 | 0.92 |

**Real-sensor test set:** not run yet. No real phone recordings were collected, so there is no
`data/processed/real_test.parquet`; `scripts/evaluate.py` reports it as "not run" and will include it
automatically once the file exists.

**Figures** (all from `scripts/evaluate.py`, synthetic test set)

| | |
| --- | --- |
| ![Confusion matrix of the 5 classes](results/figures/confusion_matrix.png) | ![TrueFix error against seconds since attack start](results/figures/error_vs_time.png) |
| Confusion matrix, per second after hysteresis | TrueFix error vs seconds since attack start (median, 25th to 75th percentile band) |
| ![Ablation bar chart](results/figures/ablation.png) | ![Example trip with raw, true and TrueFix paths](results/figures/example_trip.png) |
| Ablation | Typical drift trip: raw GPS, true path and TrueFix, attack shaded |

![Longest drift attack: dead reckoning error grows with attack length](results/figures/example_trip_long_attack.png)

*Limitation case: the longest single-drift test trip. Dead reckoning error grows with attack length.*

**Decisions we made on validation data (deviations from our original plan)**

- *Hysteresis exit:* leaving attack mode originally required GPS to be within 50 m of the dead reckoning estimate,
  but dead reckoning drifts too far during long attacks, so the detector rarely left attack mode. It now leaves when
  GPS motion matches sensor motion over the last seconds, or after 30 clean seconds.
- *Threshold τ:* chosen as the highest value that keeps per-second attack recall on validation at **0.85**
  (originally 0.95). Once simulated cars drive in realistic lanes instead of exactly on the road centre line, the
  first metres of a drift look like a lane change, and a 0.95 target produced many false alarms. Missing the first
  seconds of a slow drift is the price of near-zero false alarms; every drift attack in the test set was still
  caught (median 24 s).
- *Simulation realism:* parked phones repeating their exact fix and lane offsets were added after live phone testing
  showed false alarms that the earlier synthetic data could not produce.

**Limitations of these results**

- All numbers are on **synthetic** data, which is cleaner than reality. The real-sensor test has not been run.
- 0 false alarms in 5.49 hours is a small sample; it does not prove a rate below one per hour.
- spoof_jump precision is 0.612 because attack mode continues for a few seconds after a jump ends (30-second feature
  windows and the exit rule), which counts against precision.
- During **drift**, TrueFix is closer to the truth than raw GPS in only 43% of seconds: a slowly drifting fix stays
  near the truth for a while, and dead reckoning error grows with time (median above 100 m on attacks longer than
  120 s, 90th percentile 826 m).

## 4. Datasets, models, libraries and APIs: credits and licenses

Python licenses were read from each installed package's metadata (`pip show <package>`, and the bundled license file
where the metadata field is long-form text) for the exact versions pinned in `requirements.txt`. Browser libraries
were checked against their published package metadata (unpkg `package.json`, cdnjs API).

| Item | Version | Use | License |
| --- | --- | --- | --- |
| OpenStreetMap data (via osmnx) | downloaded 2026-11-30, committed in `data/cache/` and `data/areas/sea.geojson` | Road network, coastline for the sea polygon | ODbL 1.0, credit "© OpenStreetMap contributors" |
| OpenStreetMap tiles | – | Map tiles in the web pages | OSM Tile Usage Policy; data ODbL, credit shown on every map |
| osmnx | 2.1.2 | Road graph and coastline download | MIT |
| networkx | 3.6.1 | Shortest paths for synthetic trips | BSD-3-Clause |
| scikit-learn | 1.9.1 | Isolation Forest, gradient boosting classifier, metrics | BSD-3-Clause |
| numpy | 2.4.6 | Numerics | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| pandas | 3.1.1 | Tables | BSD-3-Clause |
| scipy | 1.17.1 | Scientific computing (scikit-learn dependency) | BSD-3-Clause (bundled `LICENSE.txt`) |
| pyarrow | 26.0.1 | Parquet files | Apache-2.0 |
| joblib | 1.6.0 | Saving the model | BSD-3-Clause |
| geopandas | 1.2.0 | Geometry I/O | BSD-3-Clause |
| pyogrio | 0.13.0 | GeoJSON reading (geopandas I/O) | MIT |
| shapely | 2.2.0 | Geometry, road index, road snapping | BSD-3-Clause |
| pyproj | 3.7.2 | WGS84 ↔ UTM 40N projections | MIT |
| h3 (Uber) | 4.5.1 | Hexagon aggregation | Apache-2.0 (bundled `LICENSE`; metadata field empty) |
| FastAPI | 0.165.0 | API server | MIT |
| Starlette | 1.10.0 | ASGI framework under FastAPI, static files, WebSocket | BSD-3-Clause |
| pydantic | 2.14.4 | Request / response validation | MIT |
| uvicorn | 0.55.0 | ASGI server | BSD-3-Clause |
| websockets | 17.4 | WebSocket support | BSD-3-Clause |
| matplotlib | 3.11.2 | Result figures | Matplotlib License (PSF-based) |
| requests | 2.34.2 | Posting fleet events in `simulate_fleet.py` | Apache-2.0 |
| python-dotenv | 1.2.4 | Reading `.env` | BSD-3-Clause |
| pytest | 9.2.0 | Tests | MIT |
| Leaflet | 1.9.4 (unpkg) | Web maps | BSD-2-Clause |
| qrcodejs | 1.0.0 (cdnjs) | QR code to the phone page | MIT |
| ngrok | agent v3 | HTTPS tunnel for the live phone demo | Commercial service, free tier |
| Sensor Logger app | – | Planned for real phone recordings; **not used yet** | Free app; credit its author |
| News sources (Dawn / AFP, Rest of World, Khaleej Times) | – | Problem statement, linked only | Linked, not redistributed |

No pretrained models or external AI APIs are used: both models are trained by `scripts/train.py` on the synthetic
data above and run locally.

## 5. Team members and roles

| Name | Role | Built |
| --- | --- | --- |
| [Name 1] | Data + ML | Simulation, attack injection, features, detector, evaluation |
| [Name 2] | Fallback positioning | Road graph code, dead reckoning, road-constrained estimate |
| [Name 3] | Repo, API, frontend | Repo setup, API, replay / heatmap / phone pages, heatmap backend, deployment |
| [Name 4] | Real data, README, pitch | Real recordings, README, deck, demo video |

## 6. Setup (works on a clean laptop)

Needs **Python 3.11** and git. The trained model, the demo trips, the sea polygon and the two OpenStreetMap road
graphs are committed, so no map download is needed and you can skip straight to the last line.

```bash
git clone https://github.com/<you>/hah26-<teamname>.git
cd hah26-<teamname>
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                        # Windows PowerShell: Copy-Item .env.example .env
python scripts/build_dataset.py             # simulate trips, inject attacks, build features (uses committed road graphs)
python scripts/train.py                     # trains and saves models/detector.joblib
python scripts/evaluate.py                  # writes results/metrics.json and results/figures/
uvicorn api.main:app --port 8000            # then open http://localhost:8000
```

To re-download the road graphs and rebuild the sea polygon from OpenStreetMap (not needed for normal use), run
`python scripts/build_dataset.py --stage graphs --force`. This uses the free public Overpass API; when the main
server is busy TrueFix tries two public mirrors automatically (up to 3 minutes each), and if all of them are
overloaded, try again later. Fresh OpenStreetMap data can differ slightly from the committed graphs, which would
change the numbers above.

Run the tests with `pytest`. Everything is seeded with 42, so the dataset, model and tables are reproducible as long
as the OpenStreetMap data has not changed.

### Live phone mode over HTTPS (ngrok)

Phones only allow location and motion sensors on HTTPS pages, so the live phone page (`phone.html`) is opened through
an ngrok tunnel. The token stays in `.env`; ngrok v3 reads it from the `NGROK_AUTHTOKEN` environment variable, so it
is never typed into a command, written to a config file or committed.

1. Install the ngrok agent (https://ngrok.com/download) and copy your authtoken from the ngrok dashboard into
   `.env` as `NGROK_AUTHTOKEN=...`.
2. Start the API: `uvicorn api.main:app --port 8000`
3. In a second terminal, load `.env` and start the tunnel:

   Windows PowerShell:
   ```powershell
   Get-Content .env | Where-Object { $_ -match '^\s*[^#].*=' } | ForEach-Object { $k, $v = $_ -split '=', 2; Set-Item "env:$($k.Trim())" $v.Trim() }
   ngrok http 8000
   ```
   macOS / Linux:
   ```bash
   set -a; source .env; set +a
   ngrok http 8000
   ```
4. Open the `https://....ngrok-free.app` URL that ngrok prints. The replay page shows a QR code that points to
   `phone.html` on that same URL. Scan it with a phone, press **Start**, allow location and motion, then press
   **Simulate attack**: the next 30 GPS positions are moved 30 km in the browser before they are sent, and the alert
   banner appears. Only the data is edited; no radio signal is touched.

Open the replay page through the ngrok URL (not `localhost`) when showing the QR code, otherwise the code points at
`localhost`, which a phone cannot reach. Indoors a phone may have no GPS fix or very poor accuracy, which TrueFix
correctly reports as jamming; try it near a window or outside.

Useful deep link for slides: `http://localhost:8000/?trip=<trip_id>&t=<seconds>` opens a demo trip at that second.

## 7. Safety and privacy

**Safety.** TrueFix is purely defensive. All attacks are simulated by editing recorded or synthetic data files, and
the phone page's "Simulate attack" only edits numbers in the browser before they are sent. Nothing in this project
transmits, jams or generates radio signals.

**Privacy** (interference reports and pings):

- `device_hash` is the SHA-256 of a random ID that resets every day. No names, phone numbers or accounts.
- No trips are stored: each report is a single event whose position is rounded (3 decimal places, about 110 m)
  and reduced to an H3 hexagon before storage.
- Reports always carry TrueFix's corrected position, never the raw (possibly spoofed) GPS fix.
- Events and pings older than 24 hours are deleted; storage is in memory only.

The heatmap's fleet simulation is **simulated**: 200 synthetic riders, with two interference zones planted on
purpose (Dubai Marina, Downtown) to test the aggregation.

## 8. Limitations and next steps

**Limitations**

- Trained and tested on synthetic data only; real phone recordings (the real-sensor test) are still to be collected.
- Dead reckoning error grows with attack length, so long attacks in dense street grids eventually take a wrong turn
  (see the long-attack figure). For slow drift, raw GPS is often as close as the estimate.
- The first seconds of a slow drift are missed by design (recall traded for near-zero false alarms).
- Detection lags by a few seconds at the end of an attack, so heatmap zones can spill about one hexagon past their
  edge.
- Live mode assumes the phone lies roughly flat with its top facing forward (for forward acceleration and yaw rate),
  and the detector state resets if the connection drops.
- Synthetic phones are modelled on cars on roads; a phone deep inside a building, far from any road, is outside what
  the model was trained on.

**Next steps**

- Record real trips (Sensor Logger) and report the real-sensor test.
- Use Wi-Fi and cell-tower positioning, which jamming does not affect, as a second fallback.
- A sequence model (for example a GRU) for slow drift.
- An SDK for delivery and ride-hailing apps, and a pilot with one platform for real interference data.
- An RTA / regulator dashboard with history.

---

License: MIT, see [LICENSE](LICENSE).
