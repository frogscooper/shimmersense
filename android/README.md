# Shimmersense Android Multi-Modal Logger

Stock unprivileged Android logger (API 31+) writing the exact same `v1.0` JSONL + `manifest.json` telemetry format as the Linux and Windows Python collectors, with optional live streaming to `shimmersense hub`.

## Modalities Collected (Unprivileged Public APIs)

- **Wi-Fi link (`wifi_link`)**: `ConnectivityManager` / `NetworkCapabilities.getTransportInfo()` -> `WifiInfo` RSSI, Tx/Rx Mbps, frequency, Wi-Fi standard, hashed BSSID/SSID.
- **Wi-Fi cached scan (`wifi_scan`)**: read-only `WifiManager.scanResults` (no active scan disruption), including `is80211mcResponder` flag for RTT checks.
- **BLE mesh (`ble_adv`)**: `BluetoothLeScanner` low-latency callback -> hashed address, RSSI, Tx power, manufacturer IDs.
- **Physical sensors**: barometer (`barometer`), 3-axis magnetometer (`magnetometer`), resting accelerometer + gyroscope (`imu`), ambient light + proximity (`light`).
- **Phone RF**: raw `GnssMeasurements` (`gnss`: per-satellite $C/N_0$ and multipath indicator) and `TelephonyManager.allCellInfo` (`cellular`: RSRP, RSRQ, RSSNR, neighbor count).
- **Cosmic-Ray Muon Hunter (`MuonHunter.kt`)**:
  - Uses Camera2 `RAW_SENSOR` (uncompressed 10–12 bit Bayer silicon readout, manual `450 ms` exposure, high ISO, ISP noise reduction & hot-pixel hiding disabled).
  - **Pre-hunt darkness & edge-leak verification gate**: 5-second countdown to lay the phone camera-down on a bed/under a blanket, checks median DN vs. hardware black level, inspects all four border strips for edge light leaks (e.g., around a raised camera bar), and auto-pauses immediately if the phone is lifted.
  - **Hot-pixel masking & track classification**: builds a 10-frame hot-pixel mask (plus dynamic repeat-coordinate masking), runs 8-connected multi-pixel clustering, classifies hits into `MUON_TRACK`, `WORM`, and `SPOT`, and saves zoomed `128×128` false-color PNG crops + `muon_hits.jsonl` (never full frames).
- **One-time chip probe**: checks Wi-Fi RTT (802.11mc), Wi-Fi Aware, UWB, BLE 2M/Coded/Extended Advertising, and all physical sensor resolutions.

## Build & Install

Open `android/` in Android Studio (AGP 8.7+, JDK 17) and run on an API 31+ Android device, or build via Gradle:

```bash
cd android
gradle assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

## Syncing Privacy Salt & Streaming to Hub

1. Paste the same local salt string from `~/.config/shimmersense/salt` into the app's salt field and confirm the 8-character **Salt fingerprint** matches `uv run shimmersense salt-id` on your laptop/desktop.
2. Optionally start the hub on your LAN (`uv run shimmersense hub --host 0.0.0.0 --port 8765`) and enter `http://<hub-lan-ip>:8765` in the app to see live multi-device fusion and physical events in the dashboard.
3. Pull recorded sessions off the phone into `data/sessions/` and validate with `uv run shimmersense validate data/sessions/<session_id>`.
