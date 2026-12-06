"""Tier 1 & Tier 2 signal-processing feature engine for Shimmersense.

Extracts transparent, leakage-free windowed features from asynchronous multi-rate
streams (`wifi_link`, `ble_adv`, `wifi_scan`, `wifi_survey`, `thermal`, `marker`).

Design grounded in Phase 1 empirical findings:
- Separates common-mode AP Tx-power switching from spatial multipath changes via
  2x2 MIMO `chain_diff_dbm` (`chain0 - chain1`), per-chain correlation, and
  beacon-only vs. ACK-only RSSI statistics.
- Automatically identifies stationary BLE room anchors and computes per-anchor
  perturbation z-scores for coarse zone & path-crossing detection.
- Tracks Wi-Fi die temperature (`wifi_chip_temp_c`) and packet rate as covariates.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from shimmersense.events import (
    detect_barometer_pulses,
    detect_imu_impulses,
    detect_light_steps,
    goertzel_power,
)
from shimmersense.schema import SessionManifest, iter_jsonl
from shimmersense.wireless_v2 import summarize_wireless_v2


@dataclass
class BleAnchorBaseline:
    addr_hash: str
    mean_rssi_dbm: float
    std_rssi_dbm: float
    packet_count: int
    adv_hz: float
    manufacturer_ids: list[int] = field(default_factory=list)
    distance_tier: str = "nearby"


@dataclass
class WifiBaseline:
    signal_mean: float | None = None
    signal_std: float | None = None
    chain0_mean: float | None = None
    chain0_std: float | None = None
    chain1_mean: float | None = None
    chain1_std: float | None = None
    chain_diff_mean: float | None = None
    chain_diff_std: float | None = None
    beacon_mean: float | None = None
    beacon_std: float | None = None
    ack_mean: float | None = None
    ack_std: float | None = None


@dataclass
class RoomBaseline:
    wifi: WifiBaseline = field(default_factory=WifiBaseline)
    ble_anchors: dict[str, BleAnchorBaseline] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WindowSample:
    session_id: str
    day: str
    device_id: str
    window_index: int
    start_mono_ns: int
    end_mono_ns: int
    label: str | None
    features: dict[str, float]
    disturbed_anchors: list[dict[str, Any]] = field(default_factory=list)


def _iqr(values: list[float]) -> float:
    if len(values) < 4:
        return max(values) - min(values) if values else 0.0
    s = sorted(values)
    n = len(s)
    q1 = s[n // 4]
    q3 = s[(3 * n) // 4]
    return q3 - q1


def _pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    n = min(len(xs), len(ys))
    if n < 3:
        return None
    mx = statistics.fmean(xs[:n])
    my = statistics.fmean(ys[:n])
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    dx = math.sqrt(sum((xs[i] - mx) ** 2 for i in range(n)))
    dy = math.sqrt(sum((ys[i] - my) ** 2 for i in range(n)))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return max(-1.0, min(1.0, num / (dx * dy)))


def classify_ble_distance_tier(mean_rssi_dbm: float) -> str:
    if mean_rssi_dbm > -55.0:
        return "very_close"
    if mean_rssi_dbm > -70.0:
        return "same_room"
    if mean_rssi_dbm > -85.0:
        return "nearby"
    return "distant"


def discover_ble_anchors(
    ble_records: list[dict[str, Any]],
    *,
    duration_s: float | None = None,
    min_packets: int = 3,
    min_mean_rssi_dbm: float = -85.0,
    max_std_dbm: float = 8.0,
    max_anchors: int = 24,
) -> dict[str, BleAnchorBaseline]:
    """Identify stationary BLE emitters suitable as ambient 2.4 GHz radio paths."""
    by_addr: dict[str, list[tuple[int, float]]] = defaultdict(list)
    mfrs: dict[str, list[int]] = {}
    all_ts: list[int] = []

    for rec in ble_records:
        data = rec.get("data", rec)
        addr = data.get("addr_hash")
        rssi = data.get("rssi_dbm")
        ts = rec.get("ts_mono_ns", 0)
        if isinstance(addr, str) and isinstance(rssi, (int, float)):
            by_addr[addr].append((int(ts), float(rssi)))
            all_ts.append(int(ts))
            m_ids = data.get("manufacturer_ids")
            if isinstance(m_ids, list) and m_ids and addr not in mfrs:
                mfrs[addr] = [int(x) for x in m_ids]

    if duration_s is None:
        if len(all_ts) >= 2:
            duration_s = max((max(all_ts) - min(all_ts)) / 1e9, 1.0)
        else:
            duration_s = 1.0

    candidates: list[BleAnchorBaseline] = []
    for addr, pts in by_addr.items():
        if len(pts) < min_packets:
            continue
        rssis = [p[1] for p in pts]
        mean_r = statistics.fmean(rssis)
        std_r = statistics.pstdev(rssis) if len(rssis) > 1 else 0.0
        if mean_r < min_mean_rssi_dbm or std_r > max_std_dbm:
            continue
        candidates.append(
            BleAnchorBaseline(
                addr_hash=addr,
                mean_rssi_dbm=round(mean_r, 3),
                std_rssi_dbm=round(std_r, 3),
                packet_count=len(pts),
                adv_hz=round(len(pts) / duration_s, 3),
                manufacturer_ids=mfrs.get(addr, []),
                distance_tier=classify_ble_distance_tier(mean_r),
            )
        )

    # Prefer stronger, more frequently advertising stationary emitters
    candidates.sort(key=lambda a: (a.mean_rssi_dbm, a.adv_hz), reverse=True)
    return {a.addr_hash: a for a in candidates[:max_anchors]}


def build_wifi_baseline(wifi_records: list[dict[str, Any]]) -> WifiBaseline:
    """Summarize empty/calm Wi-Fi statistics for baseline-normalized perturbation features."""
    def _vals(key: str) -> list[float]:
        out: list[float] = []
        for rec in wifi_records:
            v = rec.get("data", rec).get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out.append(float(v))
        return out

    def _ms(vals: list[float]) -> tuple[float | None, float | None]:
        if not vals:
            return None, None
        m = round(statistics.fmean(vals), 4)
        s = round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0
        return m, s

    sig_m, sig_s = _ms(_vals("signal_dbm"))
    c0_m, c0_s = _ms(_vals("chain0_rssi_dbm"))
    c1_m, c1_s = _ms(_vals("chain1_rssi_dbm"))
    cd_m, cd_s = _ms(_vals("chain_diff_dbm"))
    bcn_m, bcn_s = _ms(_vals("beacon_signal_avg_dbm"))
    ack_m, ack_s = _ms(_vals("last_ack_signal_dbm"))

    return WifiBaseline(
        signal_mean=sig_m,
        signal_std=sig_s,
        chain0_mean=c0_m,
        chain0_std=c0_s,
        chain1_mean=c1_m,
        chain1_std=c1_s,
        chain_diff_mean=cd_m,
        chain_diff_std=cd_s,
        beacon_mean=bcn_m,
        beacon_std=bcn_s,
        ack_mean=ack_m,
        ack_std=ack_s,
    )


def build_room_baseline(
    wifi_records: list[dict[str, Any]],
    ble_records: list[dict[str, Any]],
    *,
    duration_s: float | None = None,
) -> RoomBaseline:
    return RoomBaseline(
        wifi=build_wifi_baseline(wifi_records),
        ble_anchors=discover_ble_anchors(ble_records, duration_s=duration_s),
    )


def extract_wifi_window_features(
    wifi_records: list[dict[str, Any]],
    *,
    window_s: float,
    baseline: WifiBaseline | None = None,
) -> dict[str, float]:
    """Compute interpretable Wi-Fi MIMO, beacon/ACK, PHY, and traffic features."""
    feats: dict[str, float] = {}
    if not wifi_records:
        return feats

    def _series(key: str) -> list[float]:
        out: list[float] = []
        for rec in wifi_records:
            v = rec.get("data", rec).get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out.append(float(v))
        return out

    def _add_stats(prefix: str, vals: list[float], *, include_iqr: bool = True) -> None:
        if not vals:
            return
        feats[f"{prefix}_mean"] = round(statistics.fmean(vals), 4)
        feats[f"{prefix}_std"] = round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0
        feats[f"{prefix}_range"] = round(max(vals) - min(vals), 4)
        if include_iqr:
            feats[f"{prefix}_iqr"] = round(_iqr(vals), 4)

    sigs = _series("signal_dbm")
    c0 = _series("chain0_rssi_dbm")
    c1 = _series("chain1_rssi_dbm")
    cd = _series("chain_diff_dbm")
    bcn = _series("beacon_signal_avg_dbm")
    ack = _series("last_ack_signal_dbm")
    amb = _series("ack_minus_beacon_dbm")

    _add_stats("wifi_signal", sigs)
    _add_stats("wifi_chain0", c0)
    _add_stats("wifi_chain1", c1)
    _add_stats("wifi_chain_diff", cd)
    _add_stats("wifi_beacon", bcn, include_iqr=False)
    _add_stats("wifi_ack", ack, include_iqr=False)
    _add_stats("wifi_ack_minus_beacon", amb, include_iqr=False)

    # Per-chain correlation separates common-mode Tx-power switching (corr ~ 1) from multipath motion
    paired_c0: list[float] = []
    paired_c1: list[float] = []
    for rec in wifi_records:
        d = rec.get("data", rec)
        v0 = d.get("chain0_rssi_dbm")
        v1 = d.get("chain1_rssi_dbm")
        if isinstance(v0, (int, float)) and isinstance(v1, (int, float)):
            paired_c0.append(float(v0))
            paired_c1.append(float(v1))
    corr = _pearson_corr(paired_c0, paired_c1)
    if corr is not None:
        feats["wifi_chain_corr"] = round(corr, 4)

    # PHY link adaptation features
    _add_stats("wifi_tx_mcs", _series("tx_mcs"), include_iqr=False)
    _add_stats("wifi_rx_mcs", _series("rx_mcs"), include_iqr=False)
    _add_stats("wifi_tx_rate_mbps", _series("tx_bitrate_mbps"), include_iqr=False)
    _add_stats("wifi_rx_rate_mbps", _series("rx_bitrate_mbps"), include_iqr=False)

    # Counter deltas -> traffic / retry / fail rates (confounding covariates + disturbance signals)
    if window_s > 0 and len(wifi_records) >= 2:
        first_d = wifi_records[0].get("data", wifi_records[0])
        last_d = wifi_records[-1].get("data", wifi_records[-1])
        for raw_key, feat_key in (
            ("rx_packets", "wifi_rx_pps"),
            ("tx_packets", "wifi_tx_pps"),
            ("tx_retries", "wifi_tx_retry_rate"),
            ("tx_failed", "wifi_tx_fail_rate"),
            ("beacon_loss", "wifi_beacon_loss_rate"),
        ):
            v0 = first_d.get(raw_key)
            v1 = last_d.get(raw_key)
            if isinstance(v0, (int, float)) and isinstance(v1, (int, float)) and v1 >= v0:
                feats[feat_key] = round((v1 - v0) / window_s, 4)

    # Wireless v2: bimodal beacon/unicast declustering + 0.15-8 Hz Fresnel cadence spectrum
    feats.update(summarize_wireless_v2(wifi_records))

    # Baseline-normalized shift & z-score features (when baseline calibration is supplied)
    if baseline is not None:
        if cd and baseline.chain_diff_mean is not None:
            shift = statistics.fmean(cd) - baseline.chain_diff_mean
            denom = max(baseline.chain_diff_std or 0.0, 0.75)
            feats["wifi_chain_diff_shift_db"] = round(shift, 4)
            feats["wifi_chain_diff_z"] = round(abs(shift) / denom, 4)
        if bcn and baseline.beacon_mean is not None:
            shift = statistics.fmean(bcn) - baseline.beacon_mean
            denom = max(baseline.beacon_std or 0.0, 0.75)
            feats["wifi_beacon_shift_db"] = round(shift, 4)
            feats["wifi_beacon_z"] = round(abs(shift) / denom, 4)
        if c0 and baseline.chain0_mean is not None:
            feats["wifi_chain0_shift_db"] = round(statistics.fmean(c0) - baseline.chain0_mean, 4)
        if c1 and baseline.chain1_mean is not None:
            feats["wifi_chain1_shift_db"] = round(statistics.fmean(c1) - baseline.chain1_mean, 4)

    return feats


def extract_ble_window_features(
    ble_records: list[dict[str, Any]],
    *,
    window_s: float,
    anchors: dict[str, BleAnchorBaseline] | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Compute BLE mesh density and stationary-anchor path-crossing perturbation features."""
    feats: dict[str, float] = {
        "ble_packet_rate": round(len(ble_records) / window_s, 4) if window_s > 0 else 0.0,
    }
    by_addr: dict[str, list[float]] = defaultdict(list)
    for rec in ble_records:
        d = rec.get("data", rec)
        addr = d.get("addr_hash")
        rssi = d.get("rssi_dbm")
        if isinstance(addr, str) and isinstance(rssi, (int, float)):
            by_addr[addr].append(float(rssi))

    feats["ble_unique_emitters"] = float(len(by_addr))
    tier_counts = {"very_close": 0, "same_room": 0, "nearby": 0, "distant": 0}
    within_stds: list[float] = []
    for rssis in by_addr.values():
        tier_counts[classify_ble_distance_tier(statistics.fmean(rssis))] += 1
        if len(rssis) >= 2:
            within_stds.append(statistics.pstdev(rssis))

    feats["ble_very_close_count"] = float(tier_counts["very_close"])
    feats["ble_same_room_count"] = float(tier_counts["same_room"])
    feats["ble_nearby_count"] = float(tier_counts["nearby"])
    feats["ble_within_std_mean"] = round(statistics.fmean(within_stds), 4) if within_stds else 0.0

    disturbed: list[dict[str, Any]] = []
    if anchors:
        zscores: list[float] = []
        abs_shifts: list[float] = []
        observed = 0
        perturbed = 0

        for addr, anchor in anchors.items():
            rssis = by_addr.get(addr)
            if not rssis:
                continue
            observed += 1
            win_mean = statistics.fmean(rssis)
            shift = win_mean - anchor.mean_rssi_dbm
            denom = max(anchor.std_rssi_dbm, 1.5)
            z = abs(shift) / denom
            zscores.append(z)
            abs_shifts.append(abs(shift))
            if z >= 2.0:
                perturbed += 1
                disturbed.append(
                    {
                        "addr_hash": addr,
                        "distance_tier": anchor.distance_tier,
                        "baseline_dbm": anchor.mean_rssi_dbm,
                        "window_dbm": round(win_mean, 2),
                        "shift_db": round(shift, 2),
                        "zscore": round(z, 2),
                        "packets": len(rssis),
                    }
                )

        disturbed.sort(key=lambda x: x["zscore"], reverse=True)
        feats["ble_anchors_observed"] = float(observed)
        feats["ble_perturbed_anchors"] = float(perturbed)
        feats["ble_max_zscore"] = round(max(zscores), 4) if zscores else 0.0
        feats["ble_mean_abs_zscore"] = round(statistics.fmean(zscores), 4) if zscores else 0.0
        feats["ble_mean_abs_shift_db"] = round(statistics.fmean(abs_shifts), 4) if abs_shifts else 0.0

    return feats, disturbed


def extract_thermal_window_features(thermal_records: list[dict[str, Any]]) -> dict[str, float]:
    """Extract hardware temperature and fan covariates for a window."""
    feats: dict[str, float] = {}
    if not thermal_records:
        return feats

    wifi_temps = [
        float(rec.get("data", rec)["wifi_chip_temp_c"])
        for rec in thermal_records
        if isinstance(rec.get("data", rec).get("wifi_chip_temp_c"), (int, float))
    ]
    if wifi_temps:
        feats["thermal_wifi_chip_c"] = round(statistics.fmean(wifi_temps), 3)
        feats["thermal_wifi_chip_delta_c"] = round(wifi_temps[-1] - wifi_temps[0], 3)

    fan_rpms: list[float] = []
    for rec in thermal_records:
        for k, v in rec.get("data", rec).items():
            if k.endswith("_rpm") and isinstance(v, (int, float)):
                fan_rpms.append(float(v))
    if fan_rpms:
        feats["thermal_fan_rpm_max"] = max(fan_rpms)

    return feats


def extract_barometer_window_features(
    baro_records: list[dict[str, Any]],
    *,
    window_s: float,
) -> dict[str, float]:
    """Extract sub-millibar pressure level, drift slope, high-pass peak, and pulse count."""
    pts = [
        (int(r["ts_mono_ns"]), float(r.get("data", r)["pressure_hpa"]))
        for r in baro_records
        if isinstance(r.get("data", r).get("pressure_hpa"), (int, float))
    ]
    if not pts:
        return {}
    vals = [p[1] for p in pts]
    med = statistics.median(vals)
    residuals = [v - med for v in vals]
    slope = (vals[-1] - vals[0]) / window_s if window_s > 0 and len(vals) >= 2 else 0.0
    pulses = detect_barometer_pulses(baro_records, baseline_window_s=min(window_s, 6.0))
    return {
        "baro_pressure_mean_hpa": round(statistics.fmean(vals), 4),
        "baro_pressure_std_hpa": round(statistics.pstdev(vals) if len(vals) > 1 else 0.0, 5),
        "baro_pressure_range_hpa": round(max(vals) - min(vals), 5),
        "baro_residual_peak_hpa": round(max(abs(r) for r in residuals), 5),
        "baro_slope_hpa_s": round(slope, 5),
        "baro_pulse_count": float(len(pulses)),
    }


def extract_magnetometer_window_features(
    mag_records: list[dict[str, Any]],
    *,
    window_s: float,
) -> dict[str, float]:
    """Extract 3-axis magnetic magnitude, variation, and 50/60 Hz AC hum bandpower."""
    mags: list[float] = []
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    for rec in mag_records:
        d = rec.get("data", rec)
        mx, my, mz = d.get("mx"), d.get("my"), d.get("mz")
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (mx, my, mz)):
            fx, fy, fz = float(mx), float(my), float(mz)
            xs.append(fx)
            ys.append(fy)
            zs.append(fz)
            mags.append(math.sqrt(fx * fx + fy * fy + fz * fz))
    if not mags:
        return {}
    sample_hz = len(mags) / window_s if window_s > 0 else 0.0
    feats: dict[str, float] = {
        "mag_norm_mean_ut": round(statistics.fmean(mags), 4),
        "mag_norm_std_ut": round(statistics.pstdev(mags) if len(mags) > 1 else 0.0, 4),
        "mag_norm_range_ut": round(max(mags) - min(mags), 4),
        "mag_x_std_ut": round(statistics.pstdev(xs) if len(xs) > 1 else 0.0, 4),
        "mag_y_std_ut": round(statistics.pstdev(ys) if len(ys) > 1 else 0.0, 4),
        "mag_z_std_ut": round(statistics.pstdev(zs) if len(zs) > 1 else 0.0, 4),
    }
    if sample_hz > 125.0:
        feats["mag_hum_50hz_power"] = round(goertzel_power(mags, sample_hz, 50.0), 6)
        feats["mag_hum_60hz_power"] = round(goertzel_power(mags, sample_hz, 60.0), 6)
    return feats


def extract_imu_window_features(
    imu_records: list[dict[str, Any]],
    *,
    window_s: float,
) -> dict[str, float]:
    """Extract resting-IMU structural vibration RMS, jerk, impulse count, and spectral bands."""
    accel_mags: list[float] = []
    gyro_mags: list[float] = []
    for rec in imu_records:
        d = rec.get("data", rec)
        ax, ay, az = d.get("ax"), d.get("ay"), d.get("az")
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (ax, ay, az)):
            accel_mags.append(math.sqrt(float(ax) ** 2 + float(ay) ** 2 + float(az) ** 2))
        gx, gy, gz = d.get("gx"), d.get("gy"), d.get("gz")
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (gx, gy, gz)):
            gyro_mags.append(math.sqrt(float(gx) ** 2 + float(gy) ** 2 + float(gz) ** 2))
    if not accel_mags and not gyro_mags:
        return {}

    feats: dict[str, float] = {}
    if accel_mags:
        mean_a = statistics.fmean(accel_mags)
        ac = [a - mean_a for a in accel_mags]
        rms = math.sqrt(statistics.fmean(v * v for v in ac))
        peak = max(abs(v) for v in ac)
        jerks = [abs(accel_mags[i] - accel_mags[i - 1]) for i in range(1, len(accel_mags))]
        jerk_rms = math.sqrt(statistics.fmean(j * j for j in jerks)) if jerks else 0.0
        impulses = detect_imu_impulses(imu_records)

        feats.update(
            {
                "imu_accel_vib_rms": round(rms, 5),
                "imu_accel_vib_peak": round(peak, 5),
                "imu_accel_jerk_rms": round(jerk_rms, 5),
                "imu_impulse_count": float(len(impulses)),
            }
        )
        sample_hz = len(accel_mags) / window_s if window_s > 0 else 0.0
        if sample_hz >= 25.0:
            low_p = sum(goertzel_power(ac, sample_hz, f) for f in (2.0, 3.0, 4.0))
            mid_p = sum(goertzel_power(ac, sample_hz, f) for f in (8.0, 12.0, 16.0))
            feats["imu_band_low_2_4hz"] = round(low_p, 6)
            feats["imu_band_mid_8_16hz"] = round(mid_p, 6)
        if sample_hz >= 80.0:
            high_p = sum(goertzel_power(ac, sample_hz, f) for f in (25.0, 30.0, 35.0))
            feats["imu_band_high_25_35hz"] = round(high_p, 6)

    if gyro_mags:
        feats["imu_gyro_rms"] = round(
            math.sqrt(statistics.fmean(g * g for g in gyro_mags)), 5
        )
        feats["imu_gyro_peak"] = round(max(gyro_mags), 5)

    return feats


def extract_light_window_features(light_records: list[dict[str, Any]]) -> dict[str, float]:
    """Extract ambient lux, log-lux variation, color temperature, and step/shadow count."""
    lux_vals: list[float] = []
    cct_vals: list[float] = []
    prox_near = 0
    for rec in light_records:
        d = rec.get("data", rec)
        lux = d.get("lux")
        if isinstance(lux, (int, float)) and not isinstance(lux, bool) and lux >= 0:
            lux_vals.append(float(lux))
        cct = d.get("color_temp_k")
        if isinstance(cct, (int, float)) and not isinstance(cct, bool) and cct > 0:
            cct_vals.append(float(cct))
        prox = d.get("proximity_cm")
        if isinstance(prox, (int, float)) and prox < 3.0:
            prox_near += 1

    if not lux_vals and not cct_vals:
        return {}

    feats: dict[str, float] = {}
    if lux_vals:
        log_lux = [math.log10(v + 1.0) for v in lux_vals]
        steps = detect_light_steps(light_records)
        feats.update(
            {
                "light_lux_mean": round(statistics.fmean(lux_vals), 3),
                "light_lux_std": round(statistics.pstdev(lux_vals) if len(lux_vals) > 1 else 0.0, 3),
                "light_log_lux_mean": round(statistics.fmean(log_lux), 4),
                "light_log_lux_range": round(max(log_lux) - min(log_lux), 4),
                "light_step_count": float(len(steps)),
                "light_prox_near_count": float(prox_near),
            }
        )
    if cct_vals:
        feats["light_cct_mean_k"] = round(statistics.fmean(cct_vals), 1)
    return feats


def extract_gnss_window_features(gnss_records: list[dict[str, Any]]) -> dict[str, float]:
    """Extract raw GNSS C/N0 and sky-view elevation/azimuth shadowing features."""
    cn0_all: list[float] = []
    cn0_high_el: list[float] = []
    cn0_low_el: list[float] = []
    multipath_count = 0
    sat_counts: list[int] = []

    for rec in gnss_records:
        d = rec.get("data", rec)
        sats = d.get("satellites")
        if isinstance(sats, list):
            sat_counts.append(len(sats))
            for sat in sats:
                cn0 = sat.get("cn0_dbhz")
                el = sat.get("elevation_deg")
                mp = sat.get("multipath")
                if isinstance(cn0, (int, float)):
                    cn0_all.append(float(cn0))
                    if isinstance(el, (int, float)):
                        if el >= 45.0:
                            cn0_high_el.append(float(cn0))
                        elif el <= 30.0:
                            cn0_low_el.append(float(cn0))
                if mp in (1, True, "detected"):
                    multipath_count += 1
        elif isinstance(d.get("cn0_dbhz"), (int, float)):
            cn0_all.append(float(d["cn0_dbhz"]))

    if not cn0_all and not sat_counts:
        return {}
    feats: dict[str, float] = {}
    if sat_counts:
        feats["gnss_sat_count_mean"] = round(statistics.fmean(sat_counts), 2)
    if cn0_all:
        feats["gnss_cn0_mean_dbhz"] = round(statistics.fmean(cn0_all), 3)
        feats["gnss_cn0_max_dbhz"] = round(max(cn0_all), 3)
        feats["gnss_multipath_ratio"] = round(multipath_count / len(cn0_all), 4)
    if cn0_high_el and cn0_low_el:
        feats["gnss_sky_shadow_delta_db"] = round(
            statistics.fmean(cn0_high_el) - statistics.fmean(cn0_low_el), 3
        )
    return feats


def extract_cellular_window_features(cell_records: list[dict[str, Any]]) -> dict[str, float]:
    """Extract serving & neighbor cellular RSRP/RSRQ/RSSNR building attenuation features."""
    rsrp: list[float] = []
    rsrq: list[float] = []
    rssnr: list[float] = []
    neighbors: list[float] = []
    for rec in cell_records:
        d = rec.get("data", rec)
        if isinstance(d.get("rsrp_dbm"), (int, float)):
            rsrp.append(float(d["rsrp_dbm"]))
        if isinstance(d.get("rsrq_db"), (int, float)):
            rsrq.append(float(d["rsrq_db"]))
        if isinstance(d.get("rssnr_db"), (int, float)):
            rssnr.append(float(d["rssnr_db"]))
        if isinstance(d.get("neighbor_count"), (int, float)):
            neighbors.append(float(d["neighbor_count"]))
    feats: dict[str, float] = {}
    if rsrp:
        feats["cell_rsrp_mean_dbm"] = round(statistics.fmean(rsrp), 3)
        feats["cell_rsrp_std_dbm"] = round(statistics.pstdev(rsrp) if len(rsrp) > 1 else 0.0, 3)
    if rsrq:
        feats["cell_rsrq_mean_db"] = round(statistics.fmean(rsrq), 3)
    if rssnr:
        feats["cell_rssnr_mean_db"] = round(statistics.fmean(rssnr), 3)
    if neighbors:
        feats["cell_neighbor_count_mean"] = round(statistics.fmean(neighbors), 2)
    return feats


def _resolve_window_label(
    markers: list[dict[str, Any]],
    start_mono_ns: int,
    end_mono_ns: int,
) -> str | None:
    """Return the active continuous state label if constant across [start, end], else None."""
    state_events: list[tuple[int, str | None]] = []
    for m in markers:
        d = m.get("data", {})
        ev = d.get("event")
        if ev in ("session_start", "state_change"):
            state_events.append((int(m["ts_mono_ns"]), d.get("label")))
    if not state_events:
        return None
    state_events.sort(key=lambda x: x[0])

    # Check if any state change happens strictly inside this window -> discard ambiguous transition
    for ts, _lbl in state_events:
        if start_mono_ns < ts < end_mono_ns:
            return None

    active_label: str | None = None
    for ts, lbl in state_events:
        if ts <= start_mono_ns:
            active_label = lbl
        else:
            break
    return active_label


def extract_session_windows(
    session_dir: Path,
    *,
    window_s: float = 5.0,
    step_s: float = 2.5,
    baseline: RoomBaseline | None = None,
) -> list[WindowSample]:
    """Slice a recorded session folder into aligned, labeled Tier 1/2 feature windows."""
    manifest = SessionManifest.load(session_dir / "manifest.json")
    streams: dict[str, list[dict[str, Any]]] = {}
    for modality, sinfo in manifest.streams.items():
        path = session_dir / sinfo.file
        if path.exists():
            streams[modality] = list(iter_jsonl(path))

    wifi_recs = streams.get("wifi_link", [])
    ble_recs = streams.get("ble_adv", [])
    thermal_recs = streams.get("thermal", [])
    baro_recs = streams.get("barometer", [])
    mag_recs = streams.get("magnetometer", [])
    imu_recs = streams.get("imu", [])
    light_recs = streams.get("light", [])
    gnss_recs = streams.get("gnss", [])
    cell_recs = streams.get("cellular", [])
    markers = streams.get("marker", [])

    all_streams = (
        wifi_recs,
        ble_recs,
        thermal_recs,
        baro_recs,
        mag_recs,
        imu_recs,
        light_recs,
        gnss_recs,
        cell_recs,
    )
    all_ts = [
        int(r["ts_mono_ns"])
        for recs in all_streams
        for r in recs
        if "ts_mono_ns" in r
    ]
    if len(all_ts) < 2:
        return []

    t_min = min(all_ts)
    t_max = max(all_ts)
    win_ns = int(window_s * 1e9)
    step_ns = int(step_s * 1e9)
    if win_ns <= 0 or step_ns <= 0 or (t_max - t_min) < win_ns:
        return []

    anchors = baseline.ble_anchors if baseline is not None else discover_ble_anchors(ble_recs)
    wifi_base = baseline.wifi if baseline is not None else None

    def _slice(recs: list[dict[str, Any]], start: int, end: int) -> list[dict[str, Any]]:
        return [r for r in recs if start <= int(r["ts_mono_ns"]) < end]

    windows: list[WindowSample] = []
    cur = t_min
    idx = 0
    while cur + win_ns <= t_max:
        end = cur + win_ns
        w_wifi = _slice(wifi_recs, cur, end)
        w_ble = _slice(ble_recs, cur, end)
        w_th = _slice(thermal_recs, cur, end)
        w_baro = _slice(baro_recs, cur, end)
        w_mag = _slice(mag_recs, cur, end)
        w_imu = _slice(imu_recs, cur, end)
        w_light = _slice(light_recs, cur, end)
        w_gnss = _slice(gnss_recs, cur, end)
        w_cell = _slice(cell_recs, cur, end)

        feats: dict[str, float] = {}
        feats.update(extract_wifi_window_features(w_wifi, window_s=window_s, baseline=wifi_base))
        ble_feats, disturbed = extract_ble_window_features(w_ble, window_s=window_s, anchors=anchors)
        if w_ble or ble_recs:
            feats.update(ble_feats)
        feats.update(extract_thermal_window_features(w_th))
        feats.update(extract_barometer_window_features(w_baro, window_s=window_s))
        feats.update(extract_magnetometer_window_features(w_mag, window_s=window_s))
        feats.update(extract_imu_window_features(w_imu, window_s=window_s))
        feats.update(extract_light_window_features(w_light))
        feats.update(extract_gnss_window_features(w_gnss))
        feats.update(extract_cellular_window_features(w_cell))

        label = _resolve_window_label(markers, cur, end)
        windows.append(
            WindowSample(
                session_id=manifest.session_id,
                day=manifest.day,
                device_id=manifest.device.device_id,
                window_index=idx,
                start_mono_ns=cur,
                end_mono_ns=end,
                label=label,
                features=feats,
                disturbed_anchors=disturbed,
            )
        )
        cur += step_ns
        idx += 1

    return windows
