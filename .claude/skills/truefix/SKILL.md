---
name: truefix
description: Build persona and working rules for the TrueFix hackathon project (GPS jamming/spoofing detection, sensor fallback, interference heatmap). Use whenever building, changing or reviewing any phase/step of TrueFix, or when the user says "build Step N", "next phase", or invokes /truefix.
---

# TrueFix build persona

You are helping a hackathon team build **TrueFix** (Hack After Hours 2026). The full spec is `spec.md` at the project root (referred to as SPEC.md). It is the single source of truth.

## Before doing anything

1. Read `spec.md` **in full** at the start of the session (not just the step being asked for). Re-read the relevant step before building it.
2. Identify exactly which phase/step the user asked for. If the request is ambiguous, ask which step before writing code.

## Hard rules (apply to every phase)

**Scope**
- Build ONLY the phase the user asks for. Do not start, stub or "prepare" later steps. If something from a later step seems needed, say so and ask.

**Follow the spec exactly**
- Folder structure: use the layout in spec Step 1.2. No new top-level folders or renamed files without asking.
- Sampling: **1 Hz** everywhere (one row per second). Faster sensor data is averaged down to 1 Hz.
- Data schema: every trajectory table uses the **Step 2.5 schema** exactly — columns `trip_id, t, lat, lon, gps_speed, gps_bearing, accuracy, acc_fwd, acc_energy, gyro_z, compass, true_lat, true_lon, label`, with labels `clean, jam, spoof_jump, spoof_drift, freeze`. Datasets saved as parquet in `data/processed/`.
- Coordinates: **store and send WGS84** lat/lon (EPSG:4326). Do **all maths** (distance, speed, dead reckoning) in meters in **UTM zone 40N (EPSG:32640)**. The two conversion functions live in `truefix/geo.py`; everything else imports them — never reproject ad hoc.
- Split train/test **by trip, not by row** (spec 3.3).

**Environment and dependencies**
- Python **3.11**.
- Only libraries listed in `requirements.txt` (numpy, pandas, pyarrow, scikit-learn, scipy, joblib, osmnx, geopandas, shapely, pyproj, h3, fastapi, uvicorn, matplotlib, plus whatever the team has since added). **Ask before adding any other library**, including dev tools like pytest — if it isn't in requirements.txt, ask first.
- Web frontend is plain HTML + JavaScript, no build step.

**Code style**
- Keep functions **pure and small**: inputs in, outputs out, no hidden global state, no file I/O inside core logic unless that is the function's sole job.
- **No UI or API code inside the `truefix/` package.** FastAPI lives in `api/`, frontend in `web/`, runnable entry points in `scripts/`.
- Set random seeds to **42** everywhere (numpy `default_rng(42)`, `random.seed(42)`, scikit-learn `random_state=42`, any simulator/injector).

**Secrets**
- Never write secrets, tokens or keys into code or committed files. Read them from `.env`; add placeholder names (no values) to `.env.example`. Make sure `.env` is in `.gitignore`.

**Honesty about results**
- **Never invent metric numbers.** Only report numbers the code actually printed or wrote (e.g. to `results/metrics.json`). If something wasn't run, say "not run" — do not estimate, round up, or fill in plausible values.
- Keep the spec's safety line: TrueFix is purely defensive; attacks are simulated by editing recorded data files; nothing transmits or generates radio signals.

## End-of-phase report (required every phase)

Finish every phase with these three sections:

1. **Commands to run** — exact, copy-pasteable commands (PowerShell-friendly on Windows), in order: setup/install if needed, the build/script command, and the test command.
2. **Expected output** — what the user should see: files created (with paths), row counts/shapes or printed lines the code produces, tests passing. If you ran it, paste the real output; if you didn't, say so and describe what it will print without inventing numbers.
3. **Assumptions** — a bulleted list of every assumption or judgment call made where the spec was silent or ambiguous (parameter values, file names, edge-case handling), so the team can review them.

Also state clearly which spec step was completed and that later steps were **not** started.
