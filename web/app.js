// TrueFix replay demo (spec Step 9.1). Plain JS + Leaflet, no build step.
// All distances shown are computed by the API in UTM meters; this file only draws.

const API = "";                       // same origin: FastAPI serves this page
const MODE_COLOR = { gps: "#2fb36a", road_dr: "#f5a524", sensor_only: "#8b96a0" };
const TYPE_COLOR = { jam: "#8e6cef", spoof_jump: "#e5484d", spoof_drift: "#f5a524", freeze: "#3b9eea" };
const TYPE_TITLE = {
  jam: "Jamming detected", spoof_jump: "Spoofing detected",
  spoof_drift: "Spoofing detected (slow drift)", freeze: "Frozen GPS detected",
};
const TYPE_NAME = { jam: "jam", spoof_jump: "spoof jump", spoof_drift: "spoof drift", freeze: "freeze" };
const OSM = "© <a href=\"https://www.openstreetmap.org/copyright\">OpenStreetMap</a> contributors";
const MAX_VIEW_KM = 15;               // fit the view to the trip and nearby fake fixes, not 300 km away

const $ = (id) => document.getElementById(id);
const state = { rows: [], i: 0, speed: 5, timer: null, okUntil: -1 };

// ---------------------------------------------------------------- maps (kept in sync)
function makeMap(id) {
  const m = L.map(id, { zoomControl: true, attributionControl: true });
  m.attributionControl.setPrefix(false);
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19, attribution: OSM }).addTo(m);
  return m;
}
const mapRaw = makeMap("mapRaw");
const mapFix = makeMap("mapFix");
let syncing = false;
function sync(from, to) {
  from.on("move", () => {
    if (syncing) return;
    syncing = true;
    to.setView(from.getCenter(), from.getZoom(), { animate: false });
    syncing = false;
  });
}
sync(mapRaw, mapFix);
sync(mapFix, mapRaw);

// layers
const rawLine = L.polyline([], { color: "#e5484d", weight: 4, opacity: 0.85 }).addTo(mapRaw);
const rawMarker = L.circleMarker([0, 0], { radius: 11, color: "#fff", weight: 3, fillColor: "#e5484d", fillOpacity: 1 });
const truePath = L.polyline([], { color: "#9aa7b3", weight: 2, dashArray: "6 6", opacity: 0.9 }).addTo(mapFix);
truePath.bindTooltip("actual path", { sticky: true });
const confCircle = L.circle([0, 0], { radius: 5, color: "#2fb36a", weight: 2, fillOpacity: 0.15 });
const fixMarker = L.marker([0, 0], { keyboard: false });

function markerIcon(mode) {
  const c = MODE_COLOR[mode] || MODE_COLOR.gps;
  const shape = mode === "gps"
    ? `<circle cx="16" cy="16" r="11" fill="${c}" stroke="#fff" stroke-width="3"/>`
    : `<polygon points="16,3 29,27 3,27" fill="${c}" stroke="#fff" stroke-width="3" stroke-linejoin="round"/>`;
  return L.divIcon({ className: "", iconSize: [32, 32], iconAnchor: [16, 16],
    html: `<svg width="32" height="32" viewBox="0 0 32 32" aria-label="${mode}">${shape}</svg>` });
}

// ---------------------------------------------------------------- loading
async function loadTrips() {
  const trips = await (await fetch(`${API}/demo/trips`)).json();
  $("trip").innerHTML = trips.map((t) => `<option value="${t.trip_id}">${t.title}</option>`).join("");
  // Deep link for slides and screenshots: index.html?trip=<trip_id>&t=<seconds>
  const q = new URLSearchParams(location.search);
  const wanted = trips.find((t) => t.trip_id === q.get("trip"));
  if (trips.length) await loadTrip((wanted || trips[0]).trip_id);
  if (wanted) $("trip").value = wanted.trip_id;
  const t = Number(q.get("t"));
  if (q.has("t") && Number.isFinite(t) && state.rows.length) {
    const i = state.rows.findIndex((r) => r.t >= t);
    state.i = i < 0 ? state.rows.length - 1 : i;
    render();
  }
}

async function loadTrip(id) {
  pause();
  const data = await (await fetch(`${API}/demo/trips/${encodeURIComponent(id)}`)).json();
  state.rows = data.rows;
  state.i = 0;
  state.okUntil = -1;
  truePath.setLatLngs(state.rows.filter((r) => r.true_lat != null).map((r) => [r.true_lat, r.true_lon]));
  drawTimeline();
  fitView();
  render();
}

function fitView() {
  const truth = state.rows.filter((r) => r.true_lat != null);
  if (!truth.length) return;
  const b = L.latLngBounds(truth.map((r) => [r.true_lat, r.true_lon]));
  const centre = b.getCenter();
  for (const r of state.rows) {   // include fake fixes that are near enough to show (e.g. the sea)
    if (r.lat == null) continue;
    const p = L.latLng(r.lat, r.lon);
    if (centre.distanceTo(p) < MAX_VIEW_KM * 1000) b.extend(p);
  }
  mapRaw.fitBounds(b, { padding: [30, 30], animate: false });
}

// ---------------------------------------------------------------- timeline
function segments(rows, keyFn) {
  const segs = [];
  let cur = null;
  rows.forEach((r, i) => {
    const k = keyFn(r);
    if (k && cur && cur.k === k) { cur.end = i; return; }
    if (cur) segs.push(cur);
    cur = k ? { k, start: i, end: i } : null;
  });
  if (cur) segs.push(cur);
  return segs;
}

function drawBar(el, segs) {
  const n = state.rows.length;
  el.innerHTML = segs.map((s) =>
    `<div class="seg" style="left:${(100 * s.start) / n}%;width:${(100 * (s.end - s.start + 1)) / n}%;background:${TYPE_COLOR[s.k] || "#8b96a0"}" title="${TYPE_NAME[s.k] || s.k}"></div>`
  ).join("") + `<div class="playhead"></div>`;
}

function drawTimeline() {
  drawBar($("barTruth"), segments(state.rows, (r) => (r.label !== "clean" ? r.label : null)));
  drawBar($("barDet"), segments(state.rows, (r) => (r.in_attack_mode ? r.attack_type || "attack" : null)));
}

function seekFromBar(ev) {
  const rect = ev.currentTarget.getBoundingClientRect();
  state.i = Math.max(0, Math.min(state.rows.length - 1, Math.round(((ev.clientX - rect.left) / rect.width) * (state.rows.length - 1))));
  state.okUntil = -1;
  render();
}
$("barTruth").addEventListener("click", seekFromBar);
$("barDet").addEventListener("click", seekFromBar);

// ---------------------------------------------------------------- one frame
function fmtM(v) {
  if (v == null) return "–";
  return v >= 1000 ? `${(v / 1000).toFixed(1)} km` : `${Math.round(v)} m`;
}

function entryReason(i) {
  // the reason that put TrueFix into attack mode (first reason of this attack episode)
  let j = i;
  while (j > 0 && state.rows[j - 1].in_attack_mode) j--;
  for (let k = Math.max(0, j - 2); k <= i; k++) if (state.rows[k].reason) return state.rows[k].reason;
  return "GPS pattern differs from normal driving";
}

function renderBanner(i) {
  const r = state.rows[i];
  const prev = i > 0 ? state.rows[i - 1] : null;
  const b = $("banner");
  if (r.in_attack_mode) {
    const using = r.mode === "road_dr" ? "Using motion sensors + road map." : "Using motion sensors.";
    b.className = "alert";
    b.innerHTML = `⚠ ${TYPE_TITLE[r.attack_type] || "GPS attack detected"}: ${entryReason(i)}.<small>${using}</small>`;
    state.okUntil = -1;
  } else if (prev && prev.in_attack_mode) {
    state.okUntil = i + 6;            // show the green banner for ~6 trip seconds
  }
  if (!r.in_attack_mode) {
    if (i <= state.okUntil) { b.className = "ok"; b.innerHTML = "✓ GPS trusted again"; }
    else { b.className = ""; b.innerHTML = ""; }
  }
}

function render() {
  const rows = state.rows;
  if (!rows.length) return;
  const i = state.i;
  const r = rows[i];

  // left: raw GPS trail + marker (skip seconds with no fix)
  const trail = [];
  for (let k = 0; k <= i; k++) if (rows[k].lat != null) trail.push([rows[k].lat, rows[k].lon]);
  rawLine.setLatLngs(trail);
  if (trail.length) rawMarker.setLatLng(trail[trail.length - 1]).addTo(mapRaw);

  // right: TrueFix marker, shape + colour by mode, confidence circle
  if (r.est_lat != null) {
    const ll = [r.est_lat, r.est_lon];
    fixMarker.setLatLng(ll).setIcon(markerIcon(r.mode)).addTo(mapFix);
    confCircle.setLatLng(ll).setRadius(r.conf_radius_m || 5)
      .setStyle({ color: MODE_COLOR[r.mode], fillColor: MODE_COLOR[r.mode] }).addTo(mapFix);
    if (!mapFix.getBounds().pad(-0.15).contains(ll)) mapFix.panTo(ll, { animate: false });
  }

  renderBanner(i);

  // numbers
  $("nRaw").textContent = fmtM(r.raw_err_m);
  $("nRaw").className = "v" + (r.raw_err_m > 50 ? " bad" : "");
  $("nFix").textContent = fmtM(r.est_err_m);
  $("nFix").className = "v" + (r.est_err_m != null && r.raw_err_m > 50 && r.est_err_m < r.raw_err_m ? " good" : "");
  $("nSec").textContent = r.seconds_in_attack;
  $("nType").textContent = r.in_attack_mode ? TYPE_NAME[r.attack_type] || r.attack_type : "none";
  $("nP").textContent = r.p_attack == null ? "–" : r.p_attack.toFixed(2);
  $("clock").textContent = `t = ${Math.round(r.t)} s / ${Math.round(rows[rows.length - 1].t)} s`;

  const pct = `${(100 * (i + 0.5)) / rows.length}%`;
  document.querySelectorAll(".playhead").forEach((p) => (p.style.left = pct));
}

// ---------------------------------------------------------------- playback
function tick() {
  if (state.i >= state.rows.length - 1) { pause(); return; }
  state.i += 1;
  render();
}
function play() {
  if (state.i >= state.rows.length - 1) { state.i = 0; state.okUntil = -1; }
  clearInterval(state.timer);
  state.timer = setInterval(tick, 1000 / state.speed);   // 1 trip second per tick
  $("play").textContent = "❚❚ Pause";
}
function pause() {
  clearInterval(state.timer);
  state.timer = null;
  $("play").textContent = "▶ Play";
}

$("play").addEventListener("click", () => (state.timer ? pause() : play()));
$("trip").addEventListener("change", (e) => loadTrip(e.target.value));
document.querySelectorAll("[data-speed]").forEach((btn) =>
  btn.addEventListener("click", () => {
    state.speed = Number(btn.dataset.speed);
    document.querySelectorAll("[data-speed]").forEach((b) => b.classList.toggle("on", b === btn));
    if (state.timer) play();
  })
);

// ================================================================ heatmap tab (Step 9.2)
const HEAT_FILL = { red: "#e5484d", amber: "#f5a524" };
const REFRESH_MS = 10000;
const HEAT_BOUNDS = [[25.060, 55.115], [25.210, 55.300]];   // Marina to Downtown
let mapHeat = null;
let heatLayer = null;
let zoneLayer = null;
let heatTimer = null;

function showTab(which) {
  const heat = which === "heat";
  $("tabReplay").setAttribute("aria-selected", String(!heat));
  $("tabHeat").setAttribute("aria-selected", String(heat));
  $("viewReplay").hidden = heat;
  $("viewHeat").hidden = !heat;
  document.querySelectorAll(".replay-only").forEach((el) => (el.hidden = heat));
  if (heat) {
    pause();
    const first = !mapHeat;
    if (first) initHeatMap();
    setTimeout(() => {           // size is only known once the tab is visible
      mapHeat.invalidateSize();
      if (first) mapHeat.fitBounds(HEAT_BOUNDS);
    }, 0);
    refreshHeat();
    clearInterval(heatTimer);
    heatTimer = setInterval(refreshHeat, REFRESH_MS);
  } else {
    clearInterval(heatTimer);
    setTimeout(() => { mapRaw.invalidateSize(); mapFix.invalidateSize(); }, 0);
  }
}
$("tabReplay").addEventListener("click", () => showTab("replay"));
$("tabHeat").addEventListener("click", () => showTab("heat"));

function initHeatMap() {
  mapHeat = makeMap("mapHeat");
  mapHeat.setView([25.135, 55.20], 12);
  zoneLayer = L.layerGroup().addTo(mapHeat);
  heatLayer = L.geoJSON(null, {
    filter: (f) => f.properties.colour === "red" || f.properties.colour === "amber",
    style: (f) => ({ color: HEAT_FILL[f.properties.colour], weight: 2, fillColor: HEAT_FILL[f.properties.colour], fillOpacity: 0.5 }),
    onEachFeature: (f, layer) => {
      const p = f.properties;
      layer.bindPopup(
        `<b>${p.colour === "red" ? "Degraded zone" : "Some interference"}</b><br>` +
        `Score: ${(100 * p.score).toFixed(0)}% of active devices<br>` +
        `Devices affected: ${p.n_affected} of ${p.n_active}<br>` +
        `Most common attack: ${TYPE_NAME[p.top_attack_type] || "–"}`
      );
    },
  }).addTo(mapHeat);
}

async function refreshHeat() {
  try {
    const [geo, fleet] = await Promise.all([
      fetch(`${API}/heatmap?minutes=30`).then((r) => r.json()),
      fetch(`${API}/demo/fleet`).then((r) => r.json()),
    ]);
    heatLayer.clearLayers();
    heatLayer.addData(geo);
    drawZones(fleet);
    showFleet(fleet, geo);
  } catch (err) {
    $("fleetStatus").textContent = `Could not reach the TrueFix API: ${err.message}`;
  }
}

function drawZones(fleet) {
  zoneLayer.clearLayers();
  if (!fleet.riders_total) return;   // only show the planted zones once a simulation has run
  for (const z of fleet.zones) {
    L.circle([z.lat, z.lon], { radius: z.radius_m, color: "#3b9eea", weight: 3, dashArray: "8 8", fill: false })
      .bindTooltip(`${z.name}: planted test zone`, { direction: "top" })
      .addTo(zoneLayer);
  }
}

function showFleet(fleet, geo) {
  const red = geo.features.filter((f) => f.properties.colour === "red").length;
  const amber = geo.features.filter((f) => f.properties.colour === "amber").length;
  const btn = $("runFleet");
  btn.disabled = fleet.running;
  btn.textContent = fleet.running ? "Simulation running…" : "Run fleet simulation";
  let msg = `${red} red, ${amber} amber hexagons.`;
  if (fleet.riders_total) {
    msg = `Simulated fleet: ${fleet.riders_done}/${fleet.riders_total} riders, ${fleet.events} reports. ` + msg;
  }
  if (fleet.error) msg += ` Error: ${fleet.error}`;
  $("fleetStatus").textContent = msg;
  if (fleet.running) {   // poll faster while hexagons are filling in
    clearTimeout(showFleet.fast);
    showFleet.fast = setTimeout(refreshHeat, 2000);
  }
}

$("runFleet").addEventListener("click", async () => {
  $("runFleet").disabled = true;
  await fetch(`${API}/demo/run_fleet`, { method: "POST" });
  refreshHeat();
});

// ================================================================ QR code to the live phone page (Step 9.3)
(function drawQr() {
  const url = new URL("phone.html", location.href).href;   // same host as this page, e.g. the ngrok URL
  $("qrLink").href = url;
  $("qrLink").title = url;
  if (typeof QRCode === "undefined") { $("qr").textContent = url; return; }   // CDN blocked: show the link
  new QRCode($("qr"), { text: url, width: 192, height: 192, correctLevel: QRCode.CorrectLevel.M });
})();

loadTrips().catch((err) => {
  $("banner").className = "alert";
  $("banner").textContent = `Could not reach the TrueFix API: ${err.message}`;
});
