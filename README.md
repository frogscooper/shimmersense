# Shimmersense

Extracting as much information as possible about the physical environment from the Wi-Fi and other radio/sensor chips already built into stock consumer devices.

No custom SDRs, no ESP32 CSI boards, no cameras, and no admin/root hacks required for core collection.

## Status

Planning. This repository currently holds the project scope, hardware inventory, and phase plan. No logger code is committed yet.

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

## Hardware on hand

- **Linux laptop (Omarchy)**: Qualcomm QCNFA765 Wi-Fi 6E (`ath11k_pci`, 2x2 MIMO, 2.4/5/6 GHz) + integrated Qualcomm Bluetooth controller + `hwmon` thermal sensors (including `ath11k_hwmon`). Note: `ath11k_pci` on this card does not expose monitor mode, making stock managed-mode telemetry the primary path.
- **Windows desktop (no admin rights)**: MediaTek RZ616 (MT7922) Wi-Fi 6E + Bluetooth, associated on 5 GHz.
- **Pixel 10 Pro**: Wi-Fi (including RTT probe), BLE (including Channel Sounding probe), UWB, Cellular, raw GNSS, barometer, magnetometer, accelerometer/gyroscope, ambient light/color/proximity, thermal sensors.
- **RTX 4060**: local model training and multimodal experiments.

## Signals consumer chips actually expose

### 1. Wi-Fi (primary RF channel)

- **Linux (`iw` / `nl80211`, verified unprivileged in managed mode on QCNFA765)**:
  - `iw dev <iface> station dump` exposes far more than scalar RSSI: **per-antenna (2-chain) RSSI**, average signal, beacon signal average, last/average ACK signal, full Tx/Rx PHY modulation (`HE-MCS`, `HE-NSS`, `HE-GI`, `HE-DCM`, channel width, bitrate), retry/fail/beacon/rx-duration counters, and inactive time—all without root and while staying associated.
  - `iw dev <iface> survey dump` exposes per-channel noise floor (dBm) and active/busy time across 2.4, 5, and 6 GHz—useful both as an RF occupancy signal and as a confounding-traffic covariate.
- **Windows (`wlanapi.h`, no admin rights)**:
  - `WlanQueryInterface` with `wlan_intf_opcode_rssi` returns connected-AP RSSI in dBm using `WLAN_READ_ACCESS` (no administrator account, not location-restricted).
  - `wlan_intf_opcode_current_connection` returns `ulRxRate`, `ulTxRate`, and signal quality; may return `ERROR_ACCESS_DENIED` without Windows precise location consent, in which case `netsh wlan show interfaces` serves as a fallback for rates (with Signal reported as 0–100 quality).
  - `wlan_intf_opcode_statistics` (`WLAN_STATISTICS`) exposes MAC/PHY frame, retry, and error counters (verify privilege behavior on the desktop).
  - `wlan_intf_opcode_channel_number` tracks channel changes.
  - Do not call `WlanScan` to refresh connected-AP RSSI; frequent scans disrupt the active link. Measure the driver's real update rate rather than assuming poll rate equals sample rate.
- **Android (Pixel 10 Pro)**:
  - Connected-link telemetry via `ConnectivityManager` / `NetworkCapabilities.getTransportInfo()` (`WifiInfo` on API 31+): `getRssi()`, `getTxLinkSpeedMbps()`, `getRxLinkSpeedMbps()`, `getFrequency()`, `getWifiStandard()`.
  - Multi-AP ambient scan (`WifiManager.getScanResults()`): respects Android scan throttling (4 scans / 2 min foreground) and is treated as a slow spatial-context channel, never the primary high-rate clock.
  - **Stretch — Wi-Fi RTT (802.11mc / 802.11az)**: `WifiRttManager` ranging if the AP (or a Wi-Fi Aware peer) advertises responder support (`ScanResult.is80211mcResponder()`). Check first; document and stop if unsupported.

### 2. Bluetooth / BLE (ambient 2.4 GHz RF mesh)

- Nearly every room already contains stationary BLE transmitters (TVs, speakers, smart plugs, wearables, peripherals). Passive BLE advertisement scanning turns those transmitters into free extra 2.4 GHz radio paths crossing the room at different angles from the Wi-Fi router.
- **Linux**: BlueZ D-Bus passive scan (RSSI, advertising address/type, Tx power when present).
- **Windows**: WinRT `BluetoothLEAdvertisementWatcher` (works in user mode without admin).
- **Android**: `BluetoothLeScanner` with low-latency scan mode (foreground/session-scoped).
- **Stretch**: BLE Channel Sounding (Bluetooth 6.0) probe on Pixel 10 Pro if supported with a compatible peer.

### 3. Other phone RF radios (Pixel 10 Pro)

- **UWB (`android.uwb` / `androidx.core.uwb`)**: centimeter-scale distance, azimuth, and elevation to compatible UWB peers/tags, plus multipath-induced jitter. Stock Android does not expose raw CIR; test what peer/tag ranging adds if hardware is available.
- **GNSS raw measurements (`GnssMeasurements` / `GnssStatus`)**: per-satellite $C/N_0$, elevation, azimuth, and multipath indicators. Strong signal for indoor vs. outdoor, sky-view geometry, and window/wall shadowing.
- **Cellular (`TelephonyManager` / `CellInfo` / `SignalStrength`)**: serving and neighbor cell RSRP, RSRQ, RSSNR, and timing advance—coarse building attenuation and transition context.

### 4. Non-RF embedded chips (physical & environmental context)

- **Barometer (Pixel)**: sub-millibar pressure pulses reliably catch doors opening/closing, HVAC cycling, window drafts, and elevation changes.
- **Magnetometer (Pixel)**: 3-axis magnetic field detects metallic doors/furniture moving, appliance/motor currents, 50/60 Hz AC hum, and provides spatial magnetic fingerprints.
- **Resting IMU — Accelerometer & Gyroscope (Pixel / laptops if present)**: when stationary on a desk or floor, high-rate MEMS accelerometers capture structural vibrations—footsteps, typing, door slams, and fan/compressor harmonics.
- **Ambient Light, Color Spectrum, & Proximity (Pixel)**: lux and color temperature distinguish daylight vs. artificial lighting, light switches, and shadows cast by people passing a window or lamp.
- **Thermal / `hwmon` sensors (Linux, Windows, Pixel)**: ambient/chassis drift and HVAC cycles—and critical covariates for compensating slow temperature-induced RSSI drift (e.g., `ath11k_hwmon`).
- **Acoustic / Ultrasonic (strictly opt-in, privacy-bounded)**: passive ambient noise-floor/bandpower or active 18–22 kHz ultrasonic Doppler sonar using stock speakers/mics. Disabled by default; if ever explored in a later phase, only low-dimensional features are computed in-memory—never raw audio storage.

## Multi-device fusion as the force multiplier

A single device reading one scalar RSSI is noisy and ambiguous. Three stock devices running together (desktop + laptop + phone) create:
- Multiple spatially separated Wi-Fi paths to the router (including 2-chain MIMO RSSI on the Linux laptop).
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
