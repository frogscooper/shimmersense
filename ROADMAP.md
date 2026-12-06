# Roadmap

Status: planning. No logger code is in the repo yet.

Work through the phases in order. A phase is done only when its exit criteria are met, not when the code exists. Numbers below (minutes of data, accuracy targets) are starting points and should be revised once Phase 1 measures the real RSSI update rate.

## Evaluation rules (apply from Phase 3 on)

RSSI windows from the same recording are highly correlated. Randomly splitting windows from one session into both train and test will inflate the scores.

- Split on sessions, and also report a split on days. Never shuffle windows from the same session into both sides.
- Keep a held-out session that uses the same room and the same labels, recorded on a different day, as the main generalization check.
- Report per-class precision, recall, and a confusion matrix, not just overall accuracy. Empty vs walking can look strong while sitting collapses into empty.
- Log enough context with every session that a later split can condition on it: start and end time, room, band and frequency if known, device and interface, activity label, number of people, and notes (fans, other people walking past, doors).
- Do not tune thresholds or models on the day-held-out set.

## Phase 1: Windows RSSI logger and real sample rate

Goal: a user-level logger on the Windows desktop (MediaTek RZ616 / MT7922, no admin).

Deliverables:

- Poll `WlanQueryInterface` with `wlan_intf_opcode_rssi` for the connected interface. Record timestamp and RSSI in dBm.
- Also try `wlan_intf_opcode_current_connection` for `ulRxRate`, `ulTxRate`, and signal quality. If the call returns `ERROR_ACCESS_DENIED`, fall back to parsing `netsh wlan show interfaces` for Receive-rate and Transmit-rate, and note that Signal there is 0-100 quality, not dBm.
- Do not use `WlanScan` on this path.
- Run a timing study: poll faster than the driver is likely to update, then measure how often the RSSI value (and the rates) actually change, and whether polling itself affects throughput. The effective sample rate is the change rate, not the poll rate.
- Write sessions to a simple text or CSV log with a header that names the columns and the machine.

Exit criteria:

- The logger runs as a normal (non-admin) user on this desktop and records a multi-minute session.
- A short write-up in the repo states the measured effective RSSI update rate, the rate-field source that worked (API vs netsh), and whether location consent was required for rates.
- No packet-scan path is used for the connected-AP RSSI.

## Phase 2: Labeled collection protocol

Goal: data for empty, sitting, and walking that can be evaluated without leakage.

Deliverables:

- A written protocol: room layout (where the PC and the router are), class definitions, session length, rest between classes, and what to write in the notes field.
- Classes, at minimum: `empty`, `sitting`, `walking`. Sitting means one person in a chair in a fixed spot, not fidgeting around the room. Walking means one person moving in the room, including paths that cross the PC-to-router line and paths that do not.
- Several sessions of each class, on at least two different days. A reasonable first target is 10 minutes per class per day, across two or more days, with the same furniture layout called out if it changes.
- One file per session, plus a manifest (session id, label, day, device).

Exit criteria:

- The protocol is in the repo and was followed for every session in the first dataset.
- There is enough data to do a session split and a day split, with all three labels present on more than one day.
- No session is missing a label or a timestamp range.

## Phase 3: Baselines

Goal: a simple detector that does not need a neural net, so later models have something to beat.

Deliverables:

- Window the RSSI series (window length chosen after Phase 1; start with a few seconds if the update rate is near 1 Hz, shorter if it is faster).
- Features such as window standard deviation, range, and a z-score against an empty-room baseline, in the spirit of the stddev presence test in Jukić et al.
- A threshold rule for empty vs not-empty, and a second rule or a small feature classifier for sitting vs walking if the first rule is not enough.
- An evaluation script that respects the session and day splits.

Exit criteria:

- Metrics are reported on a session-held-out split and a day-held-out split.
- The empty vs not-empty threshold is better than a majority-class baseline on the day split. If it is not, the write-up says so and names the likely cause (update rate, geometry, label noise).
- Sitting vs walking is reported separately, even if it is weak.

## Phase 4: Small model

Goal: a 1D CNN or GRU on short windows of RSSI, and link rate if it varies with motion, trained on the 4060.

Deliverables:

- A single, documented training entry point.
- The same session and day splits as Phase 3. No window-level shuffle across the split.
- A comparison table against the Phase 3 baseline on those splits.
- If the model only wins on the session split and not on the day split, treat that as a failure of generalization, not a win.

Exit criteria:

- Day-held-out metrics are in the repo, with the baseline next to them.
- The training script can be rerun from a session manifest without hand-copying files.

## Phase 5: Real-time demo

Goal: live labels on the Windows desktop from the Phase 1 logger and the better of the Phase 3 or Phase 4 models.

Deliverables:

- A live view or console output of the current window's label and, if easy, the recent RSSI trace.
- A measured end-to-end latency (time from a walk starting to the label changing), taken by hand is fine.

Exit criteria:

- The demo runs on the same desktop, still without admin rights, while the machine stays associated to the router.
- Latency and a short note on failure modes (false triggers from other motion, lag, sitting missed) are written down.

## Phase 6: Android logger and two-sensor fusion

Goal: a second radio path from the Pixel, then a fused model.

Deliverables:

- An Android logger that records connected-network RSSI (`WifiInfo.getRssi()` via `ConnectivityManager` on API 31+) and link speed if available, on a clock that can be aligned with the PC logs. NTP or a shared handshake mark at the start of a session is enough; do not assume the two clocks stay within a millisecond.
- Confirm on the Pixel whether location permission is required for RSSI, and whether scan throttling is involved (it should not be, if we are not calling `startScan`).
- A collection pass with both devices logging at once, same labels and protocol as Phase 2.
- A fusion experiment: PC only, phone only, and both, on a session or day split.

Exit criteria:

- Time-aligned two-device sessions exist for all three labels, on more than one day.
- Fusion results are reported against the single-device baselines. If two devices do not help, say that.

## Phase 7: Linux laptop path

Goal: the same associated-link logger on the Omarchy laptop, no monitor mode.

Deliverables:

- Identify the WiFi chip and whether `iw dev <iface> link` (signal dBm, tx bitrate) works without root in managed mode.
- A logger that writes the same column format as Windows, so sessions can be mixed in the manifest.
- At least one labeled session on the laptop, even if a full second dataset comes later.

Exit criteria:

- Chip, privilege needs, and effective sample rate are documented.
- The laptop can produce a log that the existing evaluation scripts will accept.
- Monitor mode is not required.

## Phase 8: RTT stretch (optional, stop early if unsupported)

Goal: use Android Wi-Fi RTT only if the access point actually supports it.

Deliverables:

- A one-time check: is the associated (or visible) Spectrum AP an 802.11mc responder (`ScanResult.is80211mcResponder()`)?
- If no, write that result in the repo and leave this phase. Do not invent a fallback that pretends to be RTT.
- If yes, collect ranging samples with `WifiRttManager` during the same empty/sitting/walking protocol, and see whether range adds anything on the day split.

Exit criteria:

- Either a documented negative (AP is not a responder, or ranging fails), or a documented evaluation of range as an extra feature.

## Out of scope unless the plan changes

- CSI, ESP32 boards, and other special firmware
- Monitor mode or admin-only Windows drivers
- Breathing, heartbeat, pose, identification, or counting large crowds
- Spending money on paid proxies, extra radios, or cloud GPUs unless that is approved separately
