# Shimmersense

Extracting as much information as possible about the physical environment from the Wi-Fi and other radio/sensor chips already built into stock consumer devices.

No custom SDRs, no ESP32 CSI boards, no cameras, and no admin/root hacks required for core collection.

## Status

**End-to-end stack implemented (Phases 1–5 + Phase 6 cross-modal miner); ready for multi-day data collection.**
- **Collectors & unified `v1.0` schema**: unprivileged Linux (`iw` + BlueZ + `hwmon`), Windows (`wlanapi.dll` + WinRT BLE), and Android ([android/](android/): Wi-Fi, BLE, barometer, magnetometer, resting IMU, light/proximity, raw GNSS, cellular, plus RTT/UWB capability probe), all sharing identical local HMAC-SHA256 privacy hashing.
- **Phase 2 collection & sync**: [docs/COLLECTION_PROTOCOL.md](docs/COLLECTION_PROTOCOL.md), interactive live labeling, LAN UDP clock-sync beacons (`sync-ping`), and automated schema/privacy validation.
- **Phase 3 & Tier 2 signal processing**: 9-modality feature engine (2x2 MIMO differential + correlation, stationary BLE anchor path crossings, barometer pressure pulses, magnetometer 50/60 Hz hum, resting-IMU vibration bands, light step/shadow detector, GNSS sky-shadowing, cellular attenuation), RF environment profiler, room/spot fingerprinting, discrete event-level metrics, and leakage-free session/day-held-out ablation harness.
- **Phase 4 multi-device fusion & deep sequence models**: sync-aligned multi-device fusion with sensor-dropout masks, leave-one-device/modality-out ablations, and optional PyTorch 1D-TCN with modality dropout (`uv sync --extra ml`).
- **Phase 5 real-time engine**: local LAN hub (`shimmersense hub`), remote device streamer (`shimmersense stream`), and live dark-mode web dashboard over SSE.
- **Phase 6 probe #1 foundation**: cross-modal self-supervision miner aligning physical events (barometer/light/IMU) with RF step transitions.

## Quickstart (Linux & Windows, unprivileged)

```bash
uv sync
uv run shimmersense info
uv run shimmersense probe --duration 25 --wifi-hz 25

# Tier 2 live tools & 3D RF spatial mapping
uv run shimmersense profile --duration 12
uv run shimmersense fingerprint capture --spot desk_center --duration 15
uv run shimmersense fingerprint match --duration 10
uv run shimmersense watch --baseline 10 --window 3 --duration 30
# Single-device stationary 3D map (RF link-graph + 30 Hz active gateway ping + silent 18.5-21.8 kHz ultrasonic echolocation)
uv run shimmersense map3d live --duration 10 --active-ping --with-sonar --output data/room_map3d.html
uv run shimmersense ping-probe
uv run shimmersense sonar   # strictly silent 18.5-21.8 kHz ultrasonic by default
# Or unlock true 3D RF trilateration by capturing >=3 measured (x,y,z) spots:
uv run shimmersense map3d capture --spot desk --xyz 0,0,0.85
uv run shimmersense map3d capture --spot window --xyz 3.0,0,0.90
uv run shimmersense map3d capture --spot door --xyz 1.5,3.5,0.85
uv run shimmersense map3d build --output data/room_map3d.html

# Phase 5 real-time multi-device hub & LAN streamer
uv run shimmersense hub --host 0.0.0.0 --port 8765
uv run shimmersense stream --hub http://<hub-ip>:8765

# Phase 2 labeled recording & Phase 3/4 leakage-free evaluation
uv run shimmersense record --room office --interactive --sync-port 37890
uv run shimmersense validate data/sessions/<session_id>
uv run shimmersense eval --sessions-dir data/sessions
```

All MAC addresses, BSSIDs, BLE device addresses, SSIDs, and hostnames are HMAC-SHA256 hashed locally using a salt outside the repository (`~/.config/shimmersense/salt` or `SHIMMERSENSE_SALT`). Run `uv run shimmersense salt-id` to confirm multiple devices share the same local salt without printing it.

## Core idea

Everyday consumer devices—phones, laptops, desktops—pack an extraordinary set of radios and micro-sensors: dual-chain Wi-Fi 6E transceivers, Bluetooth LE radios, UWB chips, cellular/GNSS receivers, barometers, magnetometers, high-rate MEMS IMUs, ambient light/color sensors, and internal thermistors.

Most environmental sensing research reaches for specialized hardware (dedicated CSI firmware, SDRs, mmWave radar, or custom sensor arrays). Shimmersense takes the opposite constraint: **how much about a room and its surroundings can be inferred strictly from the chips and OS interfaces that stock consumer hardware already exposes?**

Rather than picking a single narrow task up front, Shimmersense treats each device as a multi-modal environmental probe and measures—empirically and honestly—how much real-world signal each chip yields on its own and when fused across devices.

## What we aim to extract

Targets are tiered by physical feasibility. Every claim must earn its place on held-out days, not just held-out windows.

### Tier 1 — High-confidence room state & events
- **Presence & occupancy**: empty room vs. occupied room.
- **Gross motion & activity level**: still vs. moving, walking, entering/leaving.
- **Door & window events**: barometric pressure pulses, magnetic field shifts, RF step-changes.
- **Lighting, HVAC, & ambient cycles**: daylight vs. artificial light, light shadows, thermal/airflow drift, appliance/fan vibration and magnetic hum.
- **Indoor/outdoor & window proximity**: GNSS satellite sky-view shadowing ($C/N_0$ by elevation/azimuth), cellular signal attenuation, ambient light spectrum.

### Tier 2 — Richer spatial & behavioral inference
- **Coarse activity states**: empty, sitting still, working at desk, walking (line-of-sight vs. non-line-of-sight).
- **Coarse zone & path crossing**: which radio links (multi-AP Wi-Fi, stationary BLE devices, multi-node paths) or vibration/light zones are disturbed.
- **Structural vibrations**: footsteps, chair/desk movement, typing, door slams sensed by resting phone/laptop IMUs.
- **Room & spot fingerprinting**: RF (Wi-Fi + BLE) and magnetic-field signatures that identify where a device sits.
- **RF environment profiling**: channel utilization, noise floor, neighbor AP/BLE density, and interference bursts.

### Tier 3 — Research frontiers (empirically gated)
- **People count** (0 vs. 1 vs. 2+) via multi-link RF + multi-modal fusion.
- **Cross-modal self-supervision**: using sharp, unambiguous sensors (barometer door pulses, light switches, IMU footsteps) to automatically label or align subtler RF transitions.
- **Fine motion / ranging**: only where hardware actually supports richer channels (per-chain MIMO RSSI, Wi-Fi RTT 802.11mc/az, UWB ranging, BLE Channel Sounding, or opt-in ultrasonic sonar)—tested directly and documented negatively if unsupported.
- **Per-chip information accounting**: quantifying the actual marginal information gain (cross-day F1 / mutual information) contributed by each radio and sensor.

## Signals consumer chips actually expose

### 1. Wi-Fi (primary RF channel)

- **Linux (`iw` / `nl80211`, unprivileged managed mode)**:
  - `iw dev <iface> station dump` exposes far more than scalar RSSI: **per-antenna MIMO chain RSSI** (where supported by the driver), average signal, beacon signal average, last/average ACK signal, full Tx/Rx PHY modulation (`HE-MCS`, `HE-NSS`, `HE-GI`, `HE-DCM`, channel width, bitrate), retry/fail/beacon/rx-duration counters, and inactive time—all without root and while staying associated.
  - `iw dev <iface> survey dump` exposes per-channel noise floor (dBm) and active/busy time across 2.4, 5, and 6 GHz—useful both as an RF occupancy signal and as a confounding-traffic covariate (update cadence depends on the driver).
- **Windows (`wlanapi.h`, no admin rights)**:
  - `WlanQueryInterface` with `wlan_intf_opcode_rssi` returns connected-AP RSSI in dBm using `WLAN_READ_ACCESS` (no administrator account, not location-restricted).
  - `wlan_intf_opcode_current_connection` returns `ulRxRate`, `ulTxRate`, and signal quality; may return `ERROR_ACCESS_DENIED` without Windows precise location consent, in which case `netsh wlan show interfaces` serves as a fallback for rates (with Signal reported as 0–100 quality).
  - `wlan_intf_opcode_statistics` (`WLAN_STATISTICS`) exposes MAC/PHY frame, retry, and error counters (driver- and privilege-dependent).
  - `wlan_intf_opcode_channel_number` tracks channel changes.
  - Do not call `WlanScan` to refresh connected-AP RSSI; frequent scans disrupt the active link. Measure the driver's real update rate rather than assuming poll rate equals sample rate.
- **Android**:
  - Connected-link telemetry via `ConnectivityManager` / `NetworkCapabilities.getTransportInfo()` (`WifiInfo` on API 31+): `getRssi()`, `getTxLinkSpeedMbps()`, `getRxLinkSpeedMbps()`, `getFrequency()`, `getWifiStandard()`.
  - Multi-AP ambient scan (`WifiManager.getScanResults()`): respects Android scan throttling (4 scans / 2 min foreground) and is treated as a slow spatial-context channel, never the primary high-rate clock.
  - **Stretch — Wi-Fi RTT (802.11mc / 802.11az)**: `WifiRttManager` ranging if the AP (or a Wi-Fi Aware peer) advertises responder support (`ScanResult.is80211mcResponder()`). Check first; document and stop if unsupported.

### 2. Bluetooth / BLE (ambient 2.4 GHz RF mesh)

- Nearly every room already contains stationary BLE transmitters (TVs, speakers, smart plugs, wearables, peripherals). Passive BLE advertisement scanning turns those transmitters into free extra 2.4 GHz radio paths crossing the room at different angles from the Wi-Fi router.
- **Linux**: BlueZ D-Bus scan (RSSI, advertising address/type, Tx power when present).
- **Windows**: WinRT `BluetoothLEAdvertisementWatcher` (works in user mode without admin).
- **Android**: `BluetoothLeScanner` with low-latency scan mode (foreground/session-scoped).
- **Stretch**: BLE Channel Sounding (Bluetooth 6.0) probe on supported phones with a compatible peer.

### 3. Other phone RF radios (Android)

- **UWB (`android.uwb` / `androidx.core.uwb`)**: centimeter-scale distance, azimuth, and elevation to compatible UWB peers/tags, plus multipath-induced jitter. Stock Android does not expose raw CIR; test what peer/tag ranging adds if hardware is available.
- **GNSS raw measurements (`GnssMeasurements` / `GnssStatus`)**: per-satellite $C/N_0$, elevation, azimuth, and multipath indicators. Strong signal for indoor vs. outdoor, sky-view geometry, and window/wall shadowing.
- **Cellular (`TelephonyManager` / `CellInfo` / `SignalStrength`)**: serving and neighbor cell RSRP, RSRQ, RSSNR, and timing advance—coarse building attenuation and transition context.

### 4. Non-RF embedded chips (physical & environmental context)

- **Barometer (phone)**: sub-millibar pressure pulses reliably catch doors opening/closing, HVAC cycling, window drafts, and elevation changes.
- **Magnetometer (phone)**: 3-axis magnetic field detects metallic doors/furniture moving, appliance/motor currents, 50/60 Hz AC hum, and provides spatial magnetic fingerprints.
- **Resting IMU — Accelerometer & Gyroscope (phone / laptops if present)**: when stationary on a desk or floor, high-rate MEMS accelerometers capture structural vibrations—footsteps, typing, door slams, and fan/compressor harmonics.
- **Ambient Light, Color Spectrum, & Proximity (phone)**: lux and color temperature distinguish daylight vs. artificial lighting, light switches, and shadows cast by people passing a window or lamp.
- **Thermal / `hwmon` sensors (Linux, Windows, Android)**: ambient/chassis drift and HVAC cycles—and critical covariates for compensating slow temperature-induced RSSI drift.
- **Acoustic / Ultrasonic (strictly opt-in, privacy-bounded)**: passive ambient noise-floor/bandpower or active 18–22 kHz ultrasonic Doppler sonar using stock speakers/mics. Disabled by default; if ever explored in a later phase, only low-dimensional features are computed in-memory—never raw audio storage.

## Multi-device fusion as the force multiplier

A single device reading one scalar RSSI is noisy and ambiguous. Multiple stock devices running together (e.g., desktop + laptop + phone) create:
- Multiple spatially separated Wi-Fi paths to the router (including per-chain MIMO RSSI where supported).
- Overlapping passive BLE paths to stationary devices around the room.
- Complementary physical channels (pressure + magnetic + vibration + light + GNSS) that resolve ambiguities RF alone cannot—and can cross-check each other across days.

## Prior work & grounding

This builds on well-established ideas across passive RF and mobile sensing, adapted to unprivileged consumer stacks:
- [Jukić et al., "Detection of presence and number of persons by a Wi-Fi signal: a practical RSSI-based approach"](https://arxiv.org/abs/2308.06773) — shows room presence from RSSI standard deviation and multi-detector counting, while highlighting the sample-rate gap between dedicated 200 Hz detectors and stock client polling.
- [m4g3shw4r/wifi-rssi-presence-detector](https://github.com/m4g3shw4r/wifi-rssi-presence-detector) — laptop Wi-Fi RSSI presence detection via monitor mode (sudo, drops router association), contrasting with our associated-link constraint.
- Classic multi-modal smartphone environmental sensing literature: barometric door-event detection, resting-IMU footstep/vibration sensing, GNSS $C/N_0$ indoor/outdoor classification, and geomagnetic/BLE indoor fingerprinting.

## Honest limits & principles

- **Poll rate is not sample rate**: always measure how often the underlying chip/driver actually updates its value.
- **No CSI illusions**: scalar or 2-chain RSSI does not give subcarrier amplitude/phase. Breathing, pose, identity, and through-wall imaging are out of scope unless a chip demonstrably exposes a channel capable of them.
- **Geometry & drift matter**: RF signals depend on furniture, device placement, router traffic, temperature, and neighboring networks. Every model must be evaluated on held-out days, not randomly split windows.
- **Privacy by design**: Shimmersense is for measuring your own environment on devices you own. Never commit raw MAC addresses, SSIDs, or personal location captures to the repo, and keep any acoustic experiments strictly opt-in and feature-only.

## License

MIT. See [LICENSE](LICENSE).

The phased build, data protocol, and leakage-free evaluation plan are in [ROADMAP.md](ROADMAP.md).
