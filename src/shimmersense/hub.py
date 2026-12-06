"""Phase 5 real-time multi-device environmental state hub, streamer, and dashboard.

Pure-stdlib asyncio HTTP/SSE server + client streamer:
- Accepts live `SampleRecord` batches via `POST /api/ingest` from Linux, Windows,
  and Android devices on the local LAN (plus optional local collectors).
- Fuses multi-device MIMO Wi-Fi, stationary BLE anchor path crossings, and physical
  sensor events (barometer door pulses, light switches, IMU vibrations) in real time.
- Gracefully handles device dropout (e.g., phone leaving the room).
- Serves a live self-contained dark-mode web dashboard at `/` via SSE (`/api/events`).
"""

from __future__ import annotations

import asyncio
import json
import math
import time
import urllib.error
import urllib.request
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

from shimmersense.collectors import build_platform_collectors, default_device_id
from shimmersense.events import (
    detect_barometer_pulses,
    detect_imu_impulses,
    detect_light_steps,
)
from shimmersense.features import (
    RoomBaseline,
    build_room_baseline,
    extract_ble_window_features,
    extract_thermal_window_features,
    extract_wifi_window_features,
)
from shimmersense.privacy import IdentifierHasher
from shimmersense.schema import SampleRecord, utc_now_iso
from shimmersense.tier2 import score_window_disturbance


@dataclass
class _DeviceBuffer:
    device_id: str
    first_seen_mono: float = field(default_factory=time.monotonic)
    last_seen_mono: float = field(default_factory=time.monotonic)
    streams: dict[str, deque[dict[str, Any]]] = field(
        default_factory=lambda: defaultdict(lambda: deque(maxlen=2500))
    )
    baseline: RoomBaseline | None = None
    last_event_ts: dict[str, int] = field(default_factory=dict)
    total_ingested: int = 0


class EnvironmentalHubEngine:
    """In-memory multi-device state fusion and discrete event engine."""

    def __init__(
        self,
        *,
        baseline_s: float = 10.0,
        window_s: float = 3.0,
        device_timeout_s: float = 12.0,
    ) -> None:
        self.baseline_s = baseline_s
        self.window_s = window_s
        self.device_timeout_s = device_timeout_s
        self._devices: dict[str, _DeviceBuffer] = {}
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=80)
        self._history: deque[dict[str, Any]] = deque(maxlen=120)

    def recalibrate(self) -> None:
        now = time.monotonic()
        for dev in self._devices.values():
            dev.baseline = None
            dev.first_seen_mono = now
            for q in dev.streams.values():
                q.clear()

    def ingest(self, records: list[dict[str, Any]]) -> int:
        """Ingest one or more canonical SampleRecord dicts from any device."""
        now_mono = time.monotonic()
        accepted = 0
        for rec in records:
            if not isinstance(rec, dict):
                continue
            dev_id = rec.get("device_id")
            mod = rec.get("modality")
            data = rec.get("data")
            if not isinstance(dev_id, str) or not isinstance(mod, str) or not isinstance(data, dict):
                continue
            # Stamp server receive monotonic ns for cross-device windowing resilience
            enriched = dict(rec)
            enriched["_rx_mono_ns"] = time.monotonic_ns()
            if "ts_mono_ns" not in enriched:
                enriched["ts_mono_ns"] = enriched["_rx_mono_ns"]
            if "ts_wall_ns" not in enriched:
                enriched["ts_wall_ns"] = time.time_ns()

            buf = self._devices.get(dev_id)
            if buf is None:
                buf = _DeviceBuffer(device_id=dev_id, first_seen_mono=now_mono, last_seen_mono=now_mono)
                self._devices[dev_id] = buf
            buf.last_seen_mono = now_mono
            buf.streams[mod].append(enriched)
            buf.total_ingested += 1
            accepted += 1
        return accepted

    def _detect_device_events(self, buf: _DeviceBuffer) -> None:
        checks = (
            ("barometer", detect_barometer_pulses),
            ("light", detect_light_steps),
            ("imu", detect_imu_impulses),
        )
        for mod, fn in checks:
            recs = list(buf.streams.get(mod, ()))
            if not recs:
                continue
            last_ts = buf.last_event_ts.get(mod, -1)
            for ev in fn(recs):
                if ev.ts_mono_ns > last_ts:
                    buf.last_event_ts[mod] = ev.ts_mono_ns
                    self._recent_events.appendleft(
                        {
                            "device_id": buf.device_id,
                            "utc": utc_now_iso(),
                            **ev.to_dict(),
                        }
                    )

    def snapshot(self) -> dict[str, Any]:
        """Compute current fused room state, per-device metrics, and event feed."""
        now_s = time.monotonic()
        now_ns = time.monotonic_ns()
        win_cutoff_ns = now_ns - int(self.window_s * 1e9)
        prune_cutoff_ns = now_ns - int(max(self.baseline_s * 2.0, self.window_s * 4.0) * 1e9)

        device_states: list[dict[str, Any]] = []
        online_scores: list[float] = []
        active_sources: set[str] = set()
        all_disturbed_anchors: list[dict[str, Any]] = []
        any_calibrating = False

        for dev_id, buf in sorted(self._devices.items()):
            age_s = round(now_s - buf.last_seen_mono, 2)
            online = age_s <= self.device_timeout_s

            # Prune old records once baseline is locked
            if buf.baseline is not None:
                for q in buf.streams.values():
                    while q and int(q[0].get("_rx_mono_ns", 0)) < prune_cutoff_ns:
                        q.popleft()

            # Auto-lock baseline after baseline_s of data
            elapsed_since_start = now_s - buf.first_seen_mono
            if buf.baseline is None and elapsed_since_start >= self.baseline_s:
                buf.baseline = build_room_baseline(
                    list(buf.streams.get("wifi_link", ())),
                    list(buf.streams.get("ble_adv", ())),
                    duration_s=max(elapsed_since_start, 1.0),
                )

            modality_rates: dict[str, float] = {}
            for mod, q in buf.streams.items():
                recent = [r for r in q if int(r.get("_rx_mono_ns", 0)) >= win_cutoff_ns]
                modality_rates[mod] = round(len(recent) / self.window_s, 2)

            self._detect_device_events(buf)

            dev_entry: dict[str, Any] = {
                "device_id": dev_id,
                "online": online,
                "last_seen_s": age_s,
                "total_ingested": buf.total_ingested,
                "calibrated": buf.baseline is not None,
                "calibration_pct": min(100, int((elapsed_since_start / max(self.baseline_s, 0.1)) * 100)),
                "modality_hz": modality_rates,
            }

            if online and buf.baseline is not None:
                w_wifi = [
                    r for r in buf.streams.get("wifi_link", ())
                    if int(r.get("_rx_mono_ns", 0)) >= win_cutoff_ns
                ]
                w_ble = [
                    r for r in buf.streams.get("ble_adv", ())
                    if int(r.get("_rx_mono_ns", 0)) >= win_cutoff_ns
                ]
                w_th = [
                    r for r in buf.streams.get("thermal", ())
                    if int(r.get("_rx_mono_ns", 0)) >= win_cutoff_ns
                ]

                wf = extract_wifi_window_features(
                    w_wifi, window_s=self.window_s, baseline=buf.baseline.wifi
                )
                bf, disturbed = extract_ble_window_features(
                    w_ble, window_s=self.window_s, anchors=buf.baseline.ble_anchors
                )
                tf = extract_thermal_window_features(w_th)
                dist = score_window_disturbance(wf, bf, disturbed)

                dev_entry["disturbance"] = dist
                dev_entry["wifi_chip_temp_c"] = tf.get("thermal_wifi_chip_c")
                dev_entry["anchor_count"] = len(buf.baseline.ble_anchors)
                online_scores.append(dist["combined_score"])
                for s in dist["active_sources"]:
                    active_sources.add(f"{dev_id}:{s}")
                for a in dist["top_disturbed_anchors"]:
                    all_disturbed_anchors.append({"device_id": dev_id, **a})
            elif online:
                any_calibrating = True

            device_states.append(dev_entry)

        if not online_scores:
            fused_state = "CALIBRATING" if any_calibrating else "WAITING_FOR_DEVICES"
            fused_score = 0.0
            confidence = 0.0
        else:
            # RMS fusion across online devices rewards cross-device agreement without letting one offline device zero out
            fused_score = round(
                math.sqrt(sum(s * s for s in online_scores) / len(online_scores)), 2
            )
            peak_score = max(online_scores)
            effective = max(fused_score, round(peak_score * 0.85, 2))
            if effective >= 4.0:
                fused_state = "ACTIVE_MOTION"
            elif effective >= 2.2:
                fused_state = "PERTURBED"
            else:
                fused_state = "CALM"
            fused_score = effective
            confidence = round(min(0.99, 0.55 + 0.1 * len(online_scores) + 0.06 * min(effective, 5.0)), 2)

        all_disturbed_anchors.sort(key=lambda x: x["zscore"], reverse=True)

        snap = {
            "utc": utc_now_iso(),
            "fused_state": fused_state,
            "fused_score": fused_score,
            "confidence": confidence,
            "online_device_count": sum(1 for d in device_states if d["online"]),
            "total_device_count": len(device_states),
            "active_sources": sorted(active_sources),
            "devices": device_states,
            "disturbed_anchors": all_disturbed_anchors[:8],
            "recent_events": list(self._recent_events)[:20],
        }
        self._history.append(
            {
                "utc": snap["utc"],
                "score": fused_score,
                "state": fused_state,
                "online": snap["online_device_count"],
            }
        )
        snap["history"] = list(self._history)[-60:]
        return snap


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Shimmersense — Live Environmental State</title>
<style>
  :root {
    --bg: #0b0e14; --card: #131823; --border: #232c3d; --text: #e6edf3;
    --muted: #8b949e; --calm: #2ea043; --warn: #d29922; --hot: #f85149; --accent: #58a6ff;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
         background: var(--bg); color: var(--text); padding: 20px; }
  .wrap { max-width: 1080px; margin: 0 auto; }
  header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 18px; }
  h1 { margin: 0; font-size: 20px; letter-spacing: 0.4px; }
  .sub { color: var(--muted); font-size: 13px; }
  button { background: var(--card); color: var(--text); border: 1px solid var(--border);
           padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; }
  button:hover { border-color: var(--accent); }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
  .card h2 { margin: 0 0 10px 0; font-size: 14px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.6px; }
  .badge { display: inline-block; padding: 6px 12px; border-radius: 999px; font-weight: 700; font-size: 15px; }
  .CALM { background: rgba(46,160,67,.18); color: #56d364; }
  .PERTURBED { background: rgba(210,153,34,.2); color: #e3b341; }
  .ACTIVE_MOTION { background: rgba(248,81,73,.2); color: #ff7b72; }
  .CALIBRATING, .WAITING_FOR_DEVICES { background: rgba(88,166,255,.15); color: #79c0ff; }
  .big { font-size: 30px; font-weight: 700; margin: 8px 0 2px; font-variant-numeric: tabular-nums; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 6px 4px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 500; }
  code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: #79c0ff; }
  svg { width: 100%; height: 90px; display: block; }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
  .on { background: #3fb950; } .off { background: #6e7681; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Shimmersense Hub</h1>
      <div class="sub">Real-time multi-device RF + physical environmental state engine</div>
    </div>
    <div>
      <button onclick="recalibrate()">Recalibrate Baseline</button>
    </div>
  </header>

  <div class="grid">
    <div class="card">
      <h2>Fused Room State</h2>
      <span id="stateBadge" class="badge WAITING_FOR_DEVICES">CONNECTING</span>
      <div class="big" id="scoreVal">0.00</div>
      <div class="sub" id="metaLine">Devices online: 0 | Sources: none</div>
      <svg id="spark" viewBox="0 0 300 90" preserveAspectRatio="none"></svg>
    </div>

    <div class="card">
      <h2>Connected Devices</h2>
      <table>
        <thead><tr><th>Device</th><th>State</th><th>Rates (Hz)</th><th>Score</th></tr></thead>
        <tbody id="devRows"><tr><td colspan="4" class="sub">Waiting for streams...</td></tr></tbody>
      </table>
    </div>

    <div class="card">
      <h2>Disturbed BLE Anchor Paths</h2>
      <table>
        <thead><tr><th>Anchor</th><th>Device</th><th>Shift</th><th>z</th></tr></thead>
        <tbody id="bleRows"><tr><td colspan="4" class="sub">No disturbed paths</td></tr></tbody>
      </table>
    </div>

    <div class="card">
      <h2>Discrete Physical Event Feed</h2>
      <table>
        <thead><tr><th>Time</th><th>Device</th><th>Event</th><th>Mag</th></tr></thead>
        <tbody id="evRows"><tr><td colspan="4" class="sub">No discrete events yet</td></tr></tbody>
      </table>
    </div>
  </div>
</div>
<script>
async function recalibrate() {
  await fetch('/api/recalibrate', { method: 'POST' });
}
function render(s) {
  const b = document.getElementById('stateBadge');
  b.textContent = s.fused_state;
  b.className = 'badge ' + s.fused_state;
  document.getElementById('scoreVal').textContent = s.fused_score.toFixed(2);
  document.getElementById('metaLine').textContent =
    `Online: ${s.online_device_count}/${s.total_device_count} | Conf: ${(s.confidence*100).toFixed(0)}% | Sources: ${s.active_sources.join(', ') || 'none'}`;

  const hist = s.history || [];
  if (hist.length > 1) {
    const maxV = Math.max(5, ...hist.map(h => h.score));
    const pts = hist.map((h, i) => {
      const x = (i / (hist.length - 1)) * 300;
      const y = 85 - (Math.min(h.score, maxV) / maxV) * 78;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    document.getElementById('spark').innerHTML =
      `<polyline fill="none" stroke="#58a6ff" stroke-width="2" points="${pts}" />`;
  }

  const devTb = document.getElementById('devRows');
  devTb.innerHTML = (s.devices || []).map(d => {
    const rates = Object.entries(d.modality_hz || {}).map(([k,v]) => `${k}:${v}`).join(' ');
    const st = !d.online ? `offline (${d.last_seen_s}s)` : (d.calibrated ? d.disturbance.state : `cal ${d.calibration_pct}%`);
    const sc = d.disturbance ? d.disturbance.combined_score.toFixed(2) : '-';
    return `<tr><td><span class="dot ${d.online?'on':'off'}"></span><code>${d.device_id}</code></td><td>${st}</td><td class="sub">${rates||'-'}</td><td>${sc}</td></tr>`;
  }).join('') || '<tr><td colspan="4" class="sub">No devices yet</td></tr>';

  const bleTb = document.getElementById('bleRows');
  bleTb.innerHTML = (s.disturbed_anchors || []).map(a =>
    `<tr><td><code>${a.addr_hash}</code></td><td>${a.device_id}</td><td>${a.shift_db > 0 ? '+' : ''}${a.shift_db} dB</td><td>${a.zscore}</td></tr>`
  ).join('') || '<tr><td colspan="4" class="sub">All anchors calm</td></tr>';

  const evTb = document.getElementById('evRows');
  evTb.innerHTML = (s.recent_events || []).slice(0, 10).map(e =>
    `<tr><td class="sub">${(e.utc||'').slice(11,19)}</td><td>${e.device_id}</td><td><code>${e.event_type}</code></td><td>${e.magnitude}</td></tr>`
  ).join('') || '<tr><td colspan="4" class="sub">No discrete events yet</td></tr>';
}
const es = new EventSource('/api/events');
es.onmessage = (ev) => render(JSON.parse(ev.data));
</script>
</body>
</html>
"""


class LocalHubServer:
    """Asyncio HTTP + SSE server wrapping EnvironmentalHubEngine."""

    def __init__(
        self,
        engine: EnvironmentalHubEngine,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
    ) -> None:
        self.engine = engine
        self.host = host
        self.port = port
        self._server: asyncio.AbstractServer | None = None
        self.bound_port: int = port

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, self.host, self.port)
        sockets = self._server.sockets or []
        if sockets:
            self.bound_port = int(sockets[0].getsockname()[1])

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _send_response(
        self,
        writer: asyncio.StreamWriter,
        status: str,
        content_type: str,
        body: bytes,
    ) -> None:
        header = (
            f"HTTP/1.1 {status}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Access-Control-Allow-Origin: *\r\n"
            f"Connection: close\r\n\r\n"
        ).encode()
        writer.write(header + body)
        await writer.drain()

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            req_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
            if not req_line:
                return
            parts = req_line.decode("latin-1").strip().split(" ")
            if len(parts) < 2:
                return
            method, path = parts[0].upper(), parts[1].split("?", 1)[0]

            headers: dict[str, str] = {}
            while True:
                line = await asyncio.wait_for(reader.readline(), timeout=5.0)
                if not line or line in (b"\r\n", b"\n"):
                    break
                k, _, v = line.decode("latin-1").partition(":")
                headers[k.strip().lower()] = v.strip()

            body = b""
            clen = int(headers.get("content-length", "0") or "0")
            if clen > 0:
                body = await asyncio.wait_for(reader.readexactly(min(clen, 4_000_000)), timeout=10.0)

            if method == "OPTIONS":
                hdr = (
                    b"HTTP/1.1 204 No Content\r\n"
                    b"Access-Control-Allow-Origin: *\r\n"
                    b"Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                    b"Access-Control-Allow-Headers: Content-Type\r\n"
                    b"Connection: close\r\n\r\n"
                )
                writer.write(hdr)
                await writer.drain()
                return

            if method == "GET" and path == "/":
                await self._send_response(
                    writer, "200 OK", "text/html; charset=utf-8", DASHBOARD_HTML.encode()
                )
            elif method == "GET" and path == "/api/state":
                payload = json.dumps(self.engine.snapshot()).encode()
                await self._send_response(writer, "200 OK", "application/json", payload)
            elif method == "POST" and path == "/api/recalibrate":
                self.engine.recalibrate()
                await self._send_response(writer, "200 OK", "application/json", b'{"ok":true}')
            elif method == "POST" and path == "/api/ingest":
                try:
                    decoded = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    await self._send_response(
                        writer, "400 Bad Request", "application/json", b'{"error":"invalid_json"}'
                    )
                    return
                if isinstance(decoded, dict) and isinstance(decoded.get("records"), list):
                    recs = decoded["records"]
                elif isinstance(decoded, list):
                    recs = decoded
                elif isinstance(decoded, dict):
                    recs = [decoded]
                else:
                    recs = []
                n = self.engine.ingest(recs)
                await self._send_response(
                    writer, "200 OK", "application/json", json.dumps({"accepted": n}).encode()
                )
            elif method == "GET" and path == "/api/events":
                hdr = (
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Cache-Control: no-cache\r\n"
                    b"Access-Control-Allow-Origin: *\r\n"
                    b"Connection: keep-alive\r\n\r\n"
                )
                writer.write(hdr)
                await writer.drain()
                while not writer.is_closing():
                    snap = json.dumps(self.engine.snapshot())
                    writer.write(f"data: {snap}\n\n".encode())
                    await writer.drain()
                    await asyncio.sleep(1.0)
            else:
                await self._send_response(
                    writer, "404 Not Found", "application/json", b'{"error":"not_found"}'
                )
        except (TimeoutError, ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except OSError:
                pass


def post_records_to_hub(hub_url: str, records: list[dict[str, Any]], timeout_s: float = 3.0) -> int:
    """Synchronously POST a batch of SampleRecord dicts to a running hub."""
    endpoint = hub_url.rstrip("/") + "/api/ingest"
    data = json.dumps({"records": records}, separators=(",", ":")).encode()
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        return int(res.get("accepted", 0))


async def run_hub(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    baseline_s: float = 10.0,
    window_s: float = 3.0,
    run_local_collectors: bool = True,
    device_id: str | None = None,
    wifi_interface: str | None = None,
    enable_ble: bool = True,
    duration_s: float | None = None,
) -> None:
    """Run the local real-time Shimmersense hub and dashboard."""
    import sys

    engine = EnvironmentalHubEngine(baseline_s=baseline_s, window_s=window_s)
    server = LocalHubServer(engine, host=host, port=port)
    await server.start()
    print(
        f"Shimmersense Hub listening at http://{host}:{server.bound_port}/ "
        f"(ingest: POST /api/ingest)",
        file=sys.stderr,
        flush=True,
    )

    stop_event = asyncio.Event()
    tasks: list[asyncio.Task[None]] = []
    if run_local_collectors:
        hasher = IdentifierHasher()
        dev_id = device_id or default_device_id()
        cols = build_platform_collectors(
            device_id=dev_id,
            hasher=hasher,
            wifi_interface=wifi_interface,
            wifi_hz=12.0,
            survey_hz=0.5,
            scan_cache_hz=0.2,
            thermal_hz=1.0,
            enable_ble=enable_ble,
            enable_scan_cache=False,
        )
        active = [c for c in cols if c.probe().available]
        tasks = [
            asyncio.create_task(
                c.run(lambda rec: engine.ingest([rec.to_dict()]), stop_event)
            )
            for c in active
        ]

    try:
        if duration_s is not None:
            await asyncio.sleep(duration_s)
        else:
            await stop_event.wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        stop_event.set()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await server.stop()


async def run_streamer(
    *,
    hub_url: str,
    device_id: str | None = None,
    wifi_interface: str | None = None,
    enable_ble: bool = True,
    batch_interval_s: float = 0.5,
    duration_s: float | None = None,
) -> None:
    """Stream live local telemetry from any Linux/Windows node to a Shimmersense Hub."""
    import sys

    hasher = IdentifierHasher()
    dev_id = device_id or default_device_id()
    cols = build_platform_collectors(
        device_id=dev_id,
        hasher=hasher,
        wifi_interface=wifi_interface,
        wifi_hz=12.0,
        survey_hz=0.5,
        scan_cache_hz=0.2,
        thermal_hz=1.0,
        enable_ble=enable_ble,
        enable_scan_cache=False,
    )
    active = [c for c in cols if c.probe().available]
    pending: list[dict[str, Any]] = []
    stop_event = asyncio.Event()

    def _emit(rec: SampleRecord) -> None:
        pending.append(rec.to_dict())

    async def _flush_loop() -> None:
        while not stop_event.is_set():
            await asyncio.sleep(batch_interval_s)
            if not pending:
                continue
            batch = pending[:]
            pending.clear()
            try:
                await asyncio.to_thread(post_records_to_hub, hub_url, batch)
            except (urllib.error.URLError, OSError) as exc:
                print(f"[stream] hub unreachable ({exc}); retrying...", file=sys.stderr, flush=True)

    print(
        f"Streaming `{dev_id}` ({len(active)} collectors) -> {hub_url}",
        file=sys.stderr,
        flush=True,
    )
    tasks = [asyncio.create_task(c.run(_emit, stop_event)) for c in active]
    tasks.append(asyncio.create_task(_flush_loop()))

    try:
        if duration_s is not None:
            await asyncio.sleep(duration_s)
        else:
            await stop_event.wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        stop_event.set()
        await asyncio.gather(*tasks, return_exceptions=True)
