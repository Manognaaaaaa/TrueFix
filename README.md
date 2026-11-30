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

Run the demo (the trained model and demo trips are committed, so this works straight away):

```bash
uvicorn api.main:app --port 8000      # then open http://localhost:8000
```

### Live phone mode over HTTPS (ngrok)

Phones only allow location and motion sensors on HTTPS pages, so the live phone page
(`phone.html`, Step 9.3) is opened through an ngrok tunnel. The token stays in `.env`;
ngrok v3 reads it from the `NGROK_AUTHTOKEN` environment variable, so it is never typed
into a command, written to a config file or committed.

1. Install the ngrok agent (https://ngrok.com/download) and copy your authtoken from the
   ngrok dashboard into `.env` as `NGROK_AUTHTOKEN=...`.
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
4. Open the `https://....ngrok-free.app` URL that ngrok prints. The replay page shows a QR
   code that points to `phone.html` on that same URL. Scan it with a phone, press **Start**,
   allow location and motion, then press **Simulate attack**: the next 30 GPS positions are
   moved 30 km in the browser before they are sent, and the alert banner appears. Only the
   data is edited; no radio signal is touched.

Open the replay page through the ngrok URL (not `localhost`) when showing the QR code,
otherwise the code points at `localhost`, which a phone cannot reach.

## Coordinate rule

- Positions are stored and sent as WGS84 lat/lon (EPSG:4326).
- All distance, speed and dead reckoning maths is done in meters in UTM zone 40N (EPSG:32640).
- Use `truefix.geo.to_utm()` and `truefix.geo.to_wgs84()`; never reproject anywhere else.
- Sampling rate everywhere is 1 Hz (one row per second).

## License

MIT, see [LICENSE](LICENSE).
