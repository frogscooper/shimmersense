# Shimmersense Roadmap

Status: core stack implemented across Phases 1–5 (Linux, Windows, and Android collectors; unified v1.0 schema & validator; Phase 2 collection protocol & LAN sync; 9-modality feature engine, discrete event detectors, RF profiler, spot fingerprinting, leakage-free CV/ablation harness; multi-device fusion & optional PyTorch TCN; local LAN hub & live dashboard). Empirical exit criteria now depend on live Windows/Android probes and multi-day labeled dataset collection.

Work through the phases in order. A phase is done only when its exit criteria are met, not when code merely exists. Numeric targets (minutes of data, window lengths, accuracies) are starting points to be calibrated after Phase 1 measures real per-chip update rates.

## Evaluation & scientific rules (apply throughout)

Environmental time series from a single recording are strongly autocorrelated. Random window splits leak session state (temperature, router load, exact furniture/chair position) and produce fake accuracy.

- **Leakage-free splits**: always report both a **session-held-out split** and a **day-held-out split**. Never shuffle windows from the same session across train and test.
- **No test-set tuning**: never tune thresholds, features, or hyperparameters on the day-held-out set.
- **Per-class & event metrics**: report per-class precision, recall, F1, and confusion matrices for continuous states, and event-level precision/recall + detection latency for discrete events (e.g., door open/close).
- **Information accounting**: whenever a new chip or modality is added, run an ablation comparing it alone and combined with existing channels on the same day split. Keep modalities that add real signal; explicitly document the ones that do not.
- **Context & covariate logging**: every session records start/end time, room and layout notes, device placements, Wi-Fi band/channel/width, ambient notes (other people, fans, HVAC, open doors/windows), and hardware covariates (chip temperature, channel busy ratio).
- **Sanitized repo hygiene**: keep raw session files, BSSIDs/MACs, and SSIDs out of git (raw logs live under ignored `data/` paths; hash/anonymize identifiers in any published samples).

---

## Phase 1: Chip capability probes & unified telemetry schema

Goal: discover and measure everything each consumer device actually exposes without root/admin, and lock down a unified multi-modal logging format.

Deliverables:

- **Unified event/sample schema**: a clean, device-agnostic log format (e.g., JSONL or Parquet/CSV per stream + a shared `manifest.json`) supporting asynchronous multi-rate modalities (`wifi_link`, `wifi_survey`, `wifi_scan`, `ble_adv`, `barometer`, `magnetometer`, `imu`, `light`, `gnss`, `cellular`, `thermal`, `uwb`, `rtt`) with monotonic + wall-clock timestamps and sync markers.
- **Linux probe & logger** (unprivileged managed-mode Wi-Fi + BLE + `hwmon`):
  - Poll `iw dev <iface> station dump` (or direct `nl80211`) in unprivileged managed mode: per-chain RSSI (`signal` + chain values), `signal avg`, `beacon signal avg`, `last/avg ack signal`, Tx/Rx bitrate + MCS/NSS/GI/width, retries/fails/beacon counters, `rx duration`.
  - Poll `iw dev <iface> survey dump` at lower cadence for per-channel noise floor and busy/active ratio.
  - Passive BLE advertisement logger via BlueZ D-Bus (hashed device ID, RSSI, Tx power, interval).
  - Read `hwmon` thermal sensors (including Wi-Fi chip thermistors where exposed) as ambient/drift covariates.
- **Windows probe & logger** (standard user account, no admin):
  - Poll `WlanQueryInterface` with `wlan_intf_opcode_rssi` (dBm), `wlan_intf_opcode_current_connection` (`ulRxRate`, `ulTxRate`, quality; fallback to `netsh wlan show interfaces` on `ERROR_ACCESS_DENIED`), `wlan_intf_opcode_statistics` (frame/retry/error counters), and `wlan_intf_opcode_channel_number`. No `WlanScan` on the primary clock.
  - Passive BLE advertisement logger via WinRT `BluetoothLEAdvertisementWatcher` (user mode).
- **Android probe & logger**:
  - Connected Wi-Fi telemetry (`ConnectivityManager` / `NetworkCapabilities.getTransportInfo()` -> `WifiInfo` RSSI, Tx/Rx link speeds, frequency, standard) + low-rate multi-AP scan respecting OS throttling.
  - Passive BLE scanner (`BluetoothLeScanner`).
  - Non-RF embedded sensors: barometer, 3-axis magnetometer, resting accelerometer + gyroscope, ambient light/color/proximity, battery/skin thermistors.
  - Ambient phone radios: GNSS raw `GnssMeasurements` ($C/N_0$, elevation, azimuth, multipath indicator) and `CellInfo` (RSRP, RSRQ, RSSNR).
  - One-time hardware/AP capability probe for Wi-Fi RTT (802.11mc/az), UWB, and BLE Channel Sounding.
- **Timing & rate study**: for every modality on every device, poll faster than expected and measure the **effective sample rate** (actual value change rate vs. poll rate), quantization step, CPU/battery overhead, and whether polling disturbs Wi-Fi throughput.

Exit criteria:

- At least the Linux laptop and Windows desktop loggers run unprivileged, stay associated to Wi-Fi, and record clean multi-minute sessions in the unified schema (with Android joining in this phase or right after the desktop/laptop schema stabilizes).
- A capability & timing table in the repo documents every probed chip/field, privilege/permission requirements, effective update rate, and quantization.

---

## Phase 2: Multi-modal labeled collection protocol

Goal: build a clean, multi-day, multi-device dataset covering both continuous environmental states and discrete physical events without leakage.

Deliverables:

- A written collection protocol specifying:
  - Room geometry sketch/measurements (router, stationary BLE emitters, PC, laptop, phone positions).
  - **Continuous states**: `empty`, `sitting_still`, `working_at_desk`, `walking_los` (crossing AP-device paths), `walking_nlos` (moving off-axis).
  - **Discrete events**: `door_open`, `door_close`, `window_open_close`, `light_toggle`, `enter_room`, `leave_room`, `hvac_toggle` (where controllable).
  - **Spatial / environment probes**: indoor deep vs. near window vs. outdoor (for GNSS/cellular/light/RF characterization) and multi-spot room fingerprints.
- Clock synchronization across devices (NTP check + explicit start/end sync event such as a simultaneous HTTP/UDP ping or shared physical tap/door mark) so streams align reliably within ~50–100 ms.
- Multi-day recordings: initial target of 10+ minutes per core continuous class and 10+ repetitions per discrete event across at least 2–3 separate days, with layout or environmental changes noted explicitly.
- Validated session manifest (`session_id`, `day`, `devices`, `modalities`, `labels`, `notes`).

Exit criteria:

- Every session in the first benchmark dataset follows the written protocol and passes an automated schema/timestamp/label integrity check.
- All core continuous classes and discrete events appear across multiple separate days, enabling true day-held-out evaluation.

---

## Phase 3: Single-modality baselines & per-chip information audit

Goal: quantify how much environmental information *each individual chip* delivers using transparent, non-neural signal processing before introducing deep models.

Deliverables:

- Per-modality feature extractors and interpretable baselines:
  - **Wi-Fi link**: windowed RSSI mean/stddev/range/z-score vs. empty baseline (following Jukić et al.), **per-chain RSSI difference & correlation** (Linux 2x2 MIMO), ACK vs. beacon RSSI delta, MCS/bitrate drop rate, retry/fail burst rate, normalized against channel busy time and chip temperature.
  - **BLE ambient mesh**: per-emitter RSSI variance and multi-emitter perturbation vector across stationary room BLE devices.
  - **Barometer**: high-pass / derivative pressure-pulse detector for door/window/HVAC events.
  - **Magnetometer**: baseline-subtracted magnitude/vector shift and 50/60 Hz spectral energy.
  - **Resting IMU**: vibration RMS and spectral bandpower for footsteps, desk activity, and appliance hum.
  - **Light / GNSS / Cellular**: lux/color step detectors, GNSS sky-shadowing ratio ($C/N_0$ vs. elevation), cellular attenuation features.
- A unified evaluation harness enforcing session-held-out and day-held-out splits.
- **Per-Chip Information Audit**: a ranked scorecard (table + confusion matrices) showing what each chip can and cannot detect on held-out days, including honest negative results.

Exit criteria:

- Day-held-out metrics are published in the repo for every active modality.
- Each core Tier 1 target has a reproducible non-neural baseline that beats majority-class on the day split—or a documented diagnosis of why a given chip/setup cannot resolve it.

---

## Phase 4: Multi-modal fusion & deep sequence models (local GPU)

Goal: determine how much extra environmental information can be extracted when heterogeneous chips and multiple devices are fused together with temporal sequence models.

Deliverables:

- A single, reproducible training and evaluation entry point driven directly by the session manifest (no manual file copying).
- Two fusion levels evaluated against Phase 3 baselines on the exact same session and day splits:
  - **Single-device multi-chip fusion** (e.g., laptop Wi-Fi + BLE + thermal; phone Wi-Fi + BLE + barometer + magnetometer + IMU + light + GNSS).
  - **Multi-device spatial fusion** (desktop + laptop + phone streams combined).
- Sequence architectures suited to asynchronous multi-rate signals (e.g., 1D CNN / TCN / GRU / lightweight cross-modal Transformer with modality dropout so inference still works if one device leaves the room).
- **Ablation & marginal-gain matrix**: single chip vs. single device vs. multi-device, plus leave-one-modality-out analysis.
- Strict generalization rule: if a deep model beats the baseline on the session split but fails on the day split, classify it as overfitting/drift and investigate domain normalization (baseline calibration, temperature/traffic conditioning) before claiming progress.

Exit criteria:

- Side-by-side baseline vs. fused-model comparison table on day-held-out splits is in the repo.
- Modality-ablation results clearly show where multi-chip and multi-device fusion adds genuine information vs. redundancy.

---

## Phase 5: Real-time environmental state engine

Goal: stream live telemetry from one or more stock devices into a local inference engine that outputs real-time room state and detected events.

Deliverables:

- Lightweight local collector/aggregator (e.g., local UDP/WebSocket/HTTP stream on the LAN from Windows, Linux, and Android devices to a single receiver).
- Live console or local web dashboard showing:
  - Current inferred state (occupancy, activity, confidence) and recent discrete event feed (door/light/entry/exit).
  - Live per-sensor traces, effective sample rates, and sensor-dropout resilience (gracefully degrades when the phone leaves the room).
- Measured end-to-end detection latency (from physical motion or door event to state update) and documented failure modes (drift over hours, false triggers from adjacent rooms, sitting-still ambiguity).

Exit criteria:

- Runs live on stock unprivileged devices while staying normally associated to Wi-Fi.
- Latency measurements and failure-mode notes are committed to the repo.

---

## Phase 6: Frontier sensing probes & self-supervision (empirically gated)

Goal: push the ceiling of consumer-chip environmental sensing with targeted, falsifiable experiments. Every probe begins with a hardware/environment feasibility check and stops early with a documented negative if unsupported.

Probes (independent, tackle in order of expected yield):

1. **Cross-modal self-supervision**: use high-precision physical events (barometer door pulse, light switch, IMU footsteps) to automatically mine and label RF transitions across days, reducing manual labeling effort and testing whether self-supervised RF representations generalize better across days.
2. **Multi-AP Wi-Fi + BLE spatial mapping**: test whether combining slow multi-AP scans with fast stationary BLE RSSI vectors resolves room zones or trajectories.
3. **Wi-Fi RTT (802.11mc / 802.11az) & Wi-Fi Aware ranging**: check AP/peer responder support first; if supported, measure whether ranging + range variance improves presence, zone, or sitting-vs-empty accuracy on held-out days.
4. **UWB ranging & multipath jitter (Android)**: if a second UWB device or tag is available, evaluate centimeter-level range/azimuth/elevation stability as a room-disturbance sensor.
5. **BLE Channel Sounding**: probe Bluetooth 6.0 Channel Sounding support on capable Android hardware when paired with a supported peer.
6. **People count (0 / 1 / 2+)**: evaluate whether multi-device RF + vibration + ambient cues can separate single vs. multiple occupants on held-out days.
7. **Optional privacy-bounded acoustic/ultrasonic probe**: strictly opt-in; test whether inaudible 18–22 kHz ultrasonic Doppler or feature-only ambient bandpower (zero raw audio written to disk) fills the gap for fine motion or sitting-still detection.

Exit criteria (per probe):

- Either a documented negative (unsupported hardware/AP, or zero gain on day-held-out splits) or a reproducible experiment integrated into the per-chip information scorecard.

---

## Out of scope unless explicitly revised

- Custom RF hardware (SDRs, ESP32 CSI rigs, mmWave radar, external sensor kits)
- Monitor mode, root-only Wi-Fi drivers, or admin-privileged Windows hooks for core sensing
- Cameras or raw audio recording
- Biometric identification, breathing/heartbeat claims without a physically capable channel, or through-wall imaging
- Paid cloud GPUs or paid external services unless explicitly approved
