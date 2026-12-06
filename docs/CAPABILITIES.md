# Shimmersense Phase 1 — Chip Capabilities & Effective-Rate Study

This document records empirical measurements of what each consumer device exposes **without root/admin privileges**, explicitly separating **poll rate** from **effective update rate** (how often the underlying chip/driver actually changes values), quantization step, and overhead.

All raw identifiers (MACs, BSSIDs, BLE addresses, SSIDs, hostnames) are HMAC-SHA256 hashed locally using a persistent salt stored outside the repo (`~/.config/shimmersense/salt` or `SHIMMERSENSE_SALT`).

---

## Unified Telemetry Schema (`v1.0`)

Each recorded session creates a folder under `data/sessions/<session_id>/` (gitignored):

```text
data/sessions/<session_id>/
  manifest.json
  streams/
    wifi_link.jsonl
    wifi_survey.jsonl
    wifi_scan.jsonl
    ble_adv.jsonl
    thermal.jsonl
    marker.jsonl
```

Every JSONL line across all devices and modalities uses the same envelope:

```json
{
  "schema_version": "1.0",
  "ts_wall_ns": 1796544003934825311,
  "ts_mono_ns": 84469431470914,
  "device_id": "linux-laptop",
  "modality": "wifi_link",
  "seq": 1,
  "data": { "...": "..." }
}
```

---

## 1. Linux Host — 2x2 MIMO Wi-Fi 6E (`ath11k_pci`)

Measured via `uv run shimmersense probe --duration 25 --wifi-hz 25 --survey-hz 2 --thermal-hz 2` on Linux (`x86_64`), associated on 5 GHz (`5220 MHz`, 80 MHz channel width, 2x2 MIMO HE).

- **Privilege required**: unprivileged (zero `sudo`, stays associated to Wi-Fi throughout).
- **Total Python CPU overhead** (all 5 collectors running concurrently at high probe rates): **4.53%** (1.13 s CPU over 25.01 s wall).
- **Collector errors**: **0** across all 5 streams.

### Modality Overview

| Modality | Backend | Privilege | Probe Poll Hz | Measured Hz | Effective Signal Rate | Quantization | Recommended Record Hz |
| --- | --- | --- | ---: | ---: | --- | --- | ---: |
| `wifi_link` | `linux_iw_station_dump` | unprivileged | 25.00 | 24.99 | **5.4–6.0 Hz** (RSSI / chains); **9.7 Hz** (beacons); **11.6–11.8 Hz** (rx stats) | 1 dBm (RSSI), 1 MCS | **10–15 Hz** |
| `wifi_survey` | `linux_iw_survey_dump` | unprivileged | 2.00 | 2.00 | **0.0 Hz** during idle associated link (updates only on scans) | 1 dBm / 1 ms | **0.2–0.5 Hz** |
| `wifi_scan` | `linux_iw_scan_dump_cached` | unprivileged | 0.50 | 0.52 | Cached kernel BSS table (17–19 neighbor APs, zero active scan disruption) | 1 dBm | **0.1–0.2 Hz** |
| `thermal` | `linux_sysfs_hwmon` | unprivileged | 2.00 | 2.00 | **0.32 Hz** (Wi-Fi die thermistor), **0.96 Hz** (CPU thermistor) | 1.0 °C (Wi-Fi), 0.125 °C (CPU) | **1.0 Hz** |
| `ble_adv` | `bleak_bluez_dbus` | unprivileged | event | **55.58 pkt/s** | **0.46 Hz** median / **3.75 Hz** max per emitter across **83 unique emitters** (74 repeated >=3x) | 1.0 dBm | **event-driven** |

### Key `wifi_link` Field Measurements (`ath11k_pci`, 25 s @ 25 Hz)

| Field | Changes | Effective Hz | Quantization | Median Inter-Change (ms) | p95 Inter-Change (ms) | Observed Range | Std |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `signal_dbm` | 136 | 5.438 | 1 dBm | 80.7 | 561.1 | -59 to -45 | 4.35 |
| `chain0_rssi_dbm` | 145 | 5.798 | 1 dBm | 80.7 | 560.9 | -62 to -48 | 3.91 |
| `chain1_rssi_dbm` | 134 | 5.358 | 1 dBm | 119.8 | 519.3 | -65 to -48 | 4.89 |
| `chain_diff_dbm` (`c0 - c1`) | 150 | 5.998 | 1 dBm | 118.2 | 543.0 | -2 to +6 | 1.40 |
| `signal_avg_dbm` | 143 | 5.718 | 1 dBm | 120.6 | 517.9 | -59 to -47 | 2.73 |
| `beacon_signal_avg_dbm` | 16 | 0.640 | 1 dBm | 399.9 | 4292.4 | -47 to -44 | 0.49 |
| `last_ack_signal_dbm` | 36 | 1.439 | 1 dBm | 399.8 | 2047.4 | -59 to -46 | 1.41 |
| `ack_minus_beacon_dbm` | 47 | 1.879 | 1 dBm | 260.3 | 1839.4 | -14 to -1 | 1.30 |
| `beacon_rx` | 242 | 9.676 | 1 | 119.1 | 120.7 | +242 beacons | — |
| `rx_packets` / `rx_duration_us` | 296 / 290 | 11.84 / 11.60 | 1 / 65 us | 80.2 | 120.9 | — | — |
| `tx_mcs` / `tx_bitrate_mbps` | 28 / 30 | 1.12 / 1.20 | 1 MCS | 120.6 / 200.8 | 3424.8 | MCS 3–10 (6–1081 Mbps) | 1.18 |
| `rx_mcs` / `rx_bitrate_mbps` | 7 / 7 | 0.28 / 0.28 | 1 MCS | 498.9 | 2440.8 | MCS 9–11 (961–1201 Mbps) | 0.72 |

### Empirical Takeaways (Linux Laptop)

1. **Per-chain 2x2 MIMO RSSI is genuinely live at ~5–6 Hz**: `chain0_rssi_dbm`, `chain1_rssi_dbm`, and `chain_diff_dbm` update roughly every ~80–120 ms (tracked to the 100 TU beacon/RX arrival rhythm) without monitor mode or root.
2. **Polling above ~15 Hz gives diminishing returns**: `iw dev <iface> station dump` executes in ~1.26 ms, and polling at 15 Hz captures every beacon/RSSI transition with ~3 ms timing jitter.
3. **Honest negative on `wifi_survey` (`ath11k_pci`)**: Over 25 seconds of normal associated operation, all 99 channel survey entries remained static (`active_time_ms=150`, `active_busy_ms=20` on 5220 MHz, 0 changes). On `ath11k_pci`, `survey dump` refreshes only when a scan dwells on channels—so treat it as a slow background covariate (0.2–0.5 Hz), not a high-rate channel-busy stream.
4. **Wi-Fi chip temperature moves fast**: `ath11k_hwmon.temp1_c` swung 9 °C (51 °C -> 60 °C) inside 25 seconds. Logging `thermal` alongside `wifi_link` is essential for separating real motion from thermal RSSI drift.
5. **Ambient BLE mesh is dense and fast**: Unprivileged BlueZ D-Bus (`bleak`) captured **55.6 pkt/s** across **83 unique emitters** (74 repeating >=3x) at 1 dBm quantization. Across 50+ minutes, most nearby BLE emitters rotate Random Resolvable Private Addresses (RPAs), so cross-hour/cross-day features should combine static-address anchors with rotation-invariant BLE tier profiles.
6. **Active gateway pinging boosts real Wi-Fi hardware rates 4×–12×**: Sending tiny 16-byte unprivileged ICMP pings to the default gateway at 40 Hz (~0.6 KB/s) boosted `chain_diff_dbm` real update rate from **7.3 Hz -> 28.7 Hz**, `signal_dbm` from **7.0 Hz -> 28.4 Hz**, and `last_ack_signal_dbm` from **0.75 Hz -> 8.80 Hz** (`std = 0.61 dB`, free of beacon-vs-unicast power-switching jitter).
7. **Opt-in silent ultrasonic echolocation (`18.5–21.8 kHz`)**: Stock stereo speakers + dual-DMIC achieved **81.0 dB direct SNR** strictly in memory (zero raw audio written to disk), resolving physical wall/ceiling/near-object reflections down to centimeter scale with independent dual-mic TDOA + L/R speaker bearing agreement.

---

## 2. Windows Host (no admin)

**Status**: Collector implemented (`shimmersense.collectors.windows_wifi` using `ctypes` + `wlanapi.dll` with automatic `netsh` fallback + `bleak` WinRT BLE watcher); awaiting live probe run on Windows.

To run the capability & timing study on Windows (no administrator account required):

```powershell
uv sync
uv run shimmersense info
uv run shimmersense probe --duration 25 --wifi-hz 25 --output-json data/probes/windows_probe.json --output-md data/probes/windows_probe.md
```

Copy the resulting sanitized Markdown summary into this section once measured, noting:
- Effective update rate of `wlan_intf_opcode_rssi` (dBm) vs. poll rate
- Whether `wlan_intf_opcode_current_connection` succeeds or falls back to `netsh` (`ERROR_ACCESS_DENIED`)
- Whether `wlan_intf_opcode_statistics` exposes live MAC/PHY retry & FCS error counters unprivileged
- WinRT `BluetoothLEAdvertisementWatcher` packet rate and unique emitter count

---

## 3. Android Host

**Status**: Multi-modal Kotlin logger app implemented in [`android/`](../android/README.md) writing the exact same `v1.0` JSONL + `manifest.json` schema (with byte-for-byte matching HMAC-SHA256 salt hashing) plus live streaming to `shimmersense hub` and an on-device one-time capability probe (`CapabilityProber`) for barometer, magnetometer, IMU, light/proximity, GNSS, cellular, Wi-Fi RTT (802.11mc), UWB, and BLE 2M/Coded/Extended Advertising; awaiting first on-device APK run.
