# TrueFix

TrueFix detects GPS jamming and spoofing on phones and keeps riders on the right road.

**Track:** Smart Cities / Urban Mobility (Hack After Hours 2026)

> **Safety:** TrueFix is purely defensive. Attacks are simulated by editing recorded data files. Nothing in this project transmits or generates radio signals.

_The full README (problem, architecture, AI component, credits and licenses, team, setup) is written in Step 11._

## Setup (Python 3.11)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in values; never commit .env
```

## Coordinate rule

- Positions are stored and sent as WGS84 lat/lon (EPSG:4326).
- All distance, speed and dead reckoning maths is done in meters in UTM zone 40N (EPSG:32640).
- Use `truefix.geo.to_utm()` and `truefix.geo.to_wgs84()`; never reproject anywhere else.
- Sampling rate everywhere is 1 Hz (one row per second).

## License

MIT, see [LICENSE](LICENSE).
