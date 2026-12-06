"""Discrete physical event detectors, event-level scoring, and cross-modal alignment.

Implements:
- Barometric pressure-pulse detector (doors opening/closing, HVAC bursts).
- Ambient light step & passing-shadow detector (light switches, window shadows).
- Resting-IMU structural vibration impulse detector (footsteps, door slams, chair/desk bumps).
- Event-level precision/recall/F1 + median detection latency evaluator (Phase 3 rule).
- Cross-modal self-supervision miner (Phase 6 probe #1): pairs unambiguous physical
  events with simultaneous Wi-Fi MIMO / BLE perturbations to measure lead/lag and
  auto-mine RF transition examples.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class DetectedEvent:
    event_type: str
    modality: str
    ts_mono_ns: int
    ts_wall_ns: int
    magnitude: float
    polarity: int = 0  # +1 rising/positive pulse, -1 falling/negative pulse, 0 unsigned
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EventEvalMetrics:
    event_type: str
    tolerance_s: float
    true_count: int
    detected_count: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    median_latency_ms: float | None = None
    p95_latency_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def goertzel_power(samples: list[float], sample_rate_hz: float, target_hz: float) -> float:
    """Compute single-frequency power via Goertzel algorithm (O(N), pure Python)."""
    n = len(samples)
    if n < 4 or sample_rate_hz <= 0 or target_hz <= 0 or target_hz >= sample_rate_hz / 2.0:
        return 0.0
    mean_x = statistics.fmean(samples)
    omega = 2.0 * math.pi * target_hz / sample_rate_hz
    coeff = 2.0 * math.cos(omega)
    s_prev = 0.0
    s_prev2 = 0.0
    for x in samples:
        s = (x - mean_x) + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s
    power = s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2
    return max(0.0, power / (n * n))


def detect_barometer_pulses(
    records: list[dict[str, Any]],
    *,
    baseline_window_s: float = 8.0,
    threshold_hpa: float = 0.06,
    min_separation_s: float = 4.0,
) -> list[DetectedEvent]:
    """Detect sharp sub-millibar barometric pressure pulses (doors, windows, HVAC)."""
    pts: list[tuple[int, int, float]] = []
    for rec in records:
        d = rec.get("data", rec)
        p = d.get("pressure_hpa")
        if isinstance(p, (int, float)) and not isinstance(p, bool):
            pts.append((int(rec["ts_mono_ns"]), int(rec.get("ts_wall_ns", 0)), float(p)))
    if len(pts) < 5:
        return []

    win_ns = int(baseline_window_s * 1e9)
    sep_ns = int(min_separation_s * 1e9)

    # Compute running causal baseline residual (high-pass filter)
    residuals: list[tuple[int, int, float]] = []
    left = 0
    for idx, (ts_m, ts_w, p) in enumerate(pts):
        while left < idx and (ts_m - pts[left][0]) > win_ns:
            left += 1
        # Exclude the most recent 1.0s from baseline so the pulse itself doesn't inflate baseline
        base_vals = [pts[j][2] for j in range(left, idx) if (ts_m - pts[j][0]) >= 1_000_000_000]
        if len(base_vals) < 3:
            continue
        base = statistics.median(base_vals)
        residuals.append((ts_m, ts_w, p - base))

    events: list[DetectedEvent] = []
    last_ev_ts = -sep_ns
    for idx, (ts_m, ts_w, res) in enumerate(residuals):
        if abs(res) < threshold_hpa:
            continue
        # Local extremum check in immediate neighborhood
        prev_abs = abs(residuals[idx - 1][2]) if idx > 0 else 0.0
        next_abs = abs(residuals[idx + 1][2]) if idx + 1 < len(residuals) else 0.0
        if abs(res) < prev_abs or abs(res) < next_abs:
            continue
        if (ts_m - last_ev_ts) < sep_ns:
            # Keep the stronger peak within the refractory window
            if events and abs(res) > events[-1].magnitude:
                events[-1] = DetectedEvent(
                    event_type="barometer_pulse",
                    modality="barometer",
                    ts_mono_ns=ts_m,
                    ts_wall_ns=ts_w,
                    magnitude=round(abs(res), 4),
                    polarity=1 if res > 0 else -1,
                    details={"delta_hpa": round(res, 4)},
                )
                last_ev_ts = ts_m
            continue
        events.append(
            DetectedEvent(
                event_type="barometer_pulse",
                modality="barometer",
                ts_mono_ns=ts_m,
                ts_wall_ns=ts_w,
                magnitude=round(abs(res), 4),
                polarity=1 if res > 0 else -1,
                details={"delta_hpa": round(res, 4)},
            )
        )
        last_ev_ts = ts_m
    return events


def detect_light_steps(
    records: list[dict[str, Any]],
    *,
    step_ratio_log10: float = 0.25,
    min_delta_lux: float = 15.0,
    min_separation_s: float = 2.0,
) -> list[DetectedEvent]:
    """Detect abrupt ambient light transitions (light toggles, curtains, close shadows)."""
    pts: list[tuple[int, int, float]] = []
    for rec in records:
        d = rec.get("data", rec)
        lux = d.get("lux")
        if isinstance(lux, (int, float)) and not isinstance(lux, bool) and lux >= 0:
            pts.append((int(rec["ts_mono_ns"]), int(rec.get("ts_wall_ns", 0)), float(lux)))
    if len(pts) < 2:
        return []

    sep_ns = int(min_separation_s * 1e9)
    events: list[DetectedEvent] = []
    last_ts = -sep_ns
    for idx in range(1, len(pts)):
        ts_m, ts_w, cur = pts[idx]
        prev = pts[idx - 1][2]
        delta = cur - prev
        log_delta = math.log10(cur + 1.0) - math.log10(prev + 1.0)
        if abs(delta) >= min_delta_lux and abs(log_delta) >= step_ratio_log10:
            if (ts_m - last_ts) < sep_ns:
                continue
            events.append(
                DetectedEvent(
                    event_type="light_toggle" if abs(log_delta) >= 0.4 else "light_shadow",
                    modality="light",
                    ts_mono_ns=ts_m,
                    ts_wall_ns=ts_w,
                    magnitude=round(abs(delta), 2),
                    polarity=1 if delta > 0 else -1,
                    details={
                        "prev_lux": round(prev, 2),
                        "cur_lux": round(cur, 2),
                        "log10_delta": round(log_delta, 3),
                    },
                )
            )
            last_ts = ts_m
    return events


def detect_imu_impulses(
    records: list[dict[str, Any]],
    *,
    threshold_z: float = 5.0,
    min_peak_ms2: float = 0.15,
    min_separation_s: float = 0.35,
) -> list[DetectedEvent]:
    """Detect structural vibration impulses (footsteps, door slams, desk bumps) on a resting IMU."""
    pts: list[tuple[int, int, float]] = []
    for rec in records:
        d = rec.get("data", rec)
        ax, ay, az = d.get("ax"), d.get("ay"), d.get("az")
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (ax, ay, az)):
            mag = math.sqrt(float(ax) ** 2 + float(ay) ** 2 + float(az) ** 2)
            pts.append((int(rec["ts_mono_ns"]), int(rec.get("ts_wall_ns", 0)), mag))
    if len(pts) < 10:
        return []

    mags = [p[2] for p in pts]
    med = statistics.median(mags)
    abs_devs = [abs(m - med) for m in mags]
    mad = statistics.median(abs_devs)
    robust_std = max(1.4826 * mad, 0.01)

    sep_ns = int(min_separation_s * 1e9)
    events: list[DetectedEvent] = []
    last_ts = -sep_ns
    for ts_m, ts_w, mag in pts:
        dev = abs(mag - med)
        z = dev / robust_std
        if dev >= min_peak_ms2 and z >= threshold_z:
            if (ts_m - last_ts) < sep_ns:
                if events and dev > events[-1].magnitude:
                    events[-1] = DetectedEvent(
                        event_type="imu_impulse",
                        modality="imu",
                        ts_mono_ns=ts_m,
                        ts_wall_ns=ts_w,
                        magnitude=round(dev, 4),
                        details={"zscore": round(z, 2), "accel_mag_ms2": round(mag, 4)},
                    )
                    last_ts = ts_m
                continue
            events.append(
                DetectedEvent(
                    event_type="imu_impulse",
                    modality="imu",
                    ts_mono_ns=ts_m,
                    ts_wall_ns=ts_w,
                    magnitude=round(dev, 4),
                    details={"zscore": round(z, 2), "accel_mag_ms2": round(mag, 4)},
                )
            )
            last_ts = ts_m
    return events


def evaluate_discrete_events(
    true_timestamps_ns: list[int],
    detected_events: list[DetectedEvent],
    *,
    event_type: str,
    tolerance_s: float = 3.0,
) -> EventEvalMetrics:
    """Compute event-level precision, recall, F1, and detection latency (greedy 1-to-1 match)."""
    tol_ns = int(tolerance_s * 1e9)
    true_sorted = sorted(true_timestamps_ns)
    det_sorted = sorted(detected_events, key=lambda e: e.ts_mono_ns)

    used_det: set[int] = set()
    latencies_ms: list[float] = []
    tp = 0

    for t_true in true_sorted:
        best_idx: int | None = None
        best_abs = tol_ns + 1
        for idx, ev in enumerate(det_sorted):
            if idx in used_det:
                continue
            diff = abs(ev.ts_mono_ns - t_true)
            if diff <= tol_ns and diff < best_abs:
                best_abs = diff
                best_idx = idx
        if best_idx is not None:
            used_det.add(best_idx)
            tp += 1
            latencies_ms.append((det_sorted[best_idx].ts_mono_ns - t_true) / 1e6)

    fp = len(det_sorted) - tp
    fn = len(true_sorted) - tp
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    med_lat: float | None = None
    p95_lat: float | None = None
    if latencies_ms:
        sl = sorted(latencies_ms)
        med_lat = round(statistics.median(sl), 2)
        p95_idx = min(len(sl) - 1, math.ceil(0.95 * (len(sl) - 1)))
        p95_lat = round(sl[p95_idx], 2)

    return EventEvalMetrics(
        event_type=event_type,
        tolerance_s=tolerance_s,
        true_count=len(true_sorted),
        detected_count=len(det_sorted),
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1, 4),
        median_latency_ms=med_lat,
        p95_latency_ms=p95_lat,
    )


def mine_cross_modal_rf_transitions(
    physical_events: list[DetectedEvent],
    wifi_records: list[dict[str, Any]],
    *,
    pre_window_s: float = 4.0,
    post_window_s: float = 4.0,
) -> list[dict[str, Any]]:
    """Cross-modal self-supervision miner (Phase 6 probe #1).

    Uses sharp, unambiguous physical events (barometer door pulse, light switch,
    IMU slam) as anchor timestamps to measure before-vs-after Wi-Fi MIMO and
    beacon RSSI step changes without manual labeling.
    """
    pre_ns = int(pre_window_s * 1e9)
    post_ns = int(post_window_s * 1e9)
    mined: list[dict[str, Any]] = []

    for ev in physical_events:
        t0 = ev.ts_mono_ns
        pre = [r.get("data", r) for r in wifi_records if (t0 - pre_ns) <= int(r["ts_mono_ns"]) < t0]
        post = [r.get("data", r) for r in wifi_records if t0 < int(r["ts_mono_ns"]) <= (t0 + post_ns)]
        if len(pre) < 3 or len(post) < 3:
            continue

        shifts: dict[str, float] = {}
        for key in ("chain_diff_dbm", "chain0_rssi_dbm", "chain1_rssi_dbm", "beacon_signal_avg_dbm", "signal_dbm"):
            v_pre = [float(d[key]) for d in pre if isinstance(d.get(key), (int, float))]
            v_post = [float(d[key]) for d in post if isinstance(d.get(key), (int, float))]
            if v_pre and v_post:
                shifts[f"delta_{key}"] = round(statistics.fmean(v_post) - statistics.fmean(v_pre), 3)
                shifts[f"std_post_{key}"] = round(
                    statistics.pstdev(v_post) if len(v_post) > 1 else 0.0, 3
                )

        mined.append(
            {
                "anchor_event": ev.to_dict(),
                "pre_samples": len(pre),
                "post_samples": len(post),
                "rf_shifts": shifts,
            }
        )
    return mined
