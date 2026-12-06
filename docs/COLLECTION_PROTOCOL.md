# Shimmersense Multi-Modal Collection Protocol (Phase 2)

This protocol defines how to collect clean, multi-day, leakage-free datasets for **Tier 1** and **Tier 2** environmental inference across one or more stock consumer devices.

## Scientific & Anti-Leakage Rules

1. **Never split windows from the same recording across train and test.** Environmental RF and physical streams are strongly autocorrelated; random window splits measure session state (temperature, chair position, router load), not generalization.
2. **Collect across at least 2–3 separate calendar days.** Every core class and discrete event must appear on multiple days so all models can be evaluated on both **session-held-out** and **day-held-out** splits.
3. **Log environmental context on every session.** Always fill `--room`, `--placement`, `--layout`, and `--notes` (fans/HVAC, open/closed doors, other people nearby).
4. **Share one local privacy salt across devices** (`SHIMMERSENSE_SALT` or `~/.config/shimmersense/salt`). Verify with `uv run shimmersense salt-id` that all devices print the exact same 8-char fingerprint so stationary BLE emitters and APs align across devices without storing raw MACs.

---

## Target Taxonomy

### Continuous States (Tier 1 & Tier 2)

| Label | Definition | Initial Target |
| --- | --- | --- |
| `empty` | Nobody in the room; doors/windows in documented state. Leave room before marking start. | 10+ min across >=2 days |
| `sitting_still` | One person seated quietly (minimal torso/arm movement, not typing). | 10+ min across >=2 days |
| `working_at_desk` | Normal desk work (typing, mouse, posture shifts, reaching). | 10+ min across >=2 days |
| `walking_los` | Walking across the direct line-of-sight path between the device(s) and Wi-Fi AP / primary stationary BLE anchors. | 5–10+ min across >=2 days |
| `walking_nlos` | Walking off-axis / behind furniture / away from the primary AP-device line-of-sight. | 5–10+ min across >=2 days |

### Discrete Events

Record 10+ repetitions across multiple days, separated by at least 15–20 seconds of calm baseline before and after each event:
- `door_open`, `door_close`
- `window_open`, `window_close`
- `light_toggle`
- `enter_room`, `leave_room`
- `hvac_toggle` (where controllable)

### Room & Spot Fingerprints (Tier 2)

Choose 3–5 repeatable spots (e.g., `desk_center`, `bed_left`, `window_sill`, `hallway_entry`, `living_table`). Capture 20–30 s per spot across >=2 days using:

```bash
uv run shimmersense fingerprint capture --spot desk_center --duration 20
```

---

## Multi-Device Clock Synchronization

1. Confirm OS NTP clock sync is active on each device (`timedatectl status` on Linux, `w32tm /query /status` on Windows).
2. Run a local LAN sync beacon during multi-device sessions so all devices record simultaneous `sync_marker` events with sub-50 ms alignment:
   - On one host, send a UDP broadcast sync pulse (or run `shimmersense sync-ping --count 3`) while `shimmersense record --sync-port 37890` is active on every participating device.
   - Alternatively, use an explicit physical shared marker (e.g., closing the door or tapping the desk while pressing the marker key) at session start and end.

---

## Recommended Recording Commands

### Interactive labeled session (single device)

```bash
uv run shimmersense record \
  --room office \
  --placement "desk center, lid open" \
  --layout "router 3m north, door 2.5m east" \
  --notes "door closed, fan off" \
  --interactive
```

In interactive mode, type a state label (e.g., `empty`, `sitting_still`, `working_at_desk`, `walking_los`, `walking_nlos`) or `event:<name>` (e.g., `event:door_open`) and press Enter to stamp a monotonic + wall-clock marker into `streams/marker.jsonl`. Type `quit` or press `Ctrl+C` to end cleanly.

### Fixed-duration single-label session

```bash
uv run shimmersense record --duration 300 --room office --label empty
```

### Validate every session immediately after recording

```bash
uv run shimmersense validate data/sessions/<session_id>
```

A session is accepted into the benchmark dataset only when `validate` returns `"valid": true` with zero errors and zero privacy leaks.
