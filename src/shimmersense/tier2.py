"""Tier 2 environmental inference: RF profiler, spot fingerprinting, and live watcher.

Implements three immediately usable Tier 2 capabilities on stock unprivileged devices:
1. RF environment profiling: channel congestion, noise floor, MIMO geometry,
   neighbor AP density, BLE distance tiers, stationary anchor discovery, and burstiness.
2. Room & spot fingerprinting: captures and matches multi-modal RF signatures
   (2x2 MIMO Wi-Fi geometry + multi-AP RSSI vector + stationary BLE anchor vector).
3. Live disturbance & path-crossing watcher: calibrates a short baseline, then
   tracks live MIMO differential shifts and per-anchor BLE path crossings.
"""

from __future__ import annotations

import asyncio
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from shimmersense.collectors import (
    build_device_info,
    build_platform_collectors,
    default_device_id,
)
from shimmersense.features import (
    RoomBaseline,
    build_room_baseline,
    classify_ble_distance_tier,
    discover_ble_anchors,
    extract_ble_window_features,
    extract_thermal_window_features,
    extract_wifi_window_features,
)
from shimmersense.privacy import IdentifierHasher
from shimmersense.schema import SampleRecord, local_day_str, utc_now_iso

DEFAULT_FINGERPRINT_DB = Path("data/fingerprints.json")


async def _collect_live_buffer(
    *,
    duration_s: float,
    device_id: str | None = None,
    wifi_interface: str | None = None,
    wifi_hz: float = 15.0,
    survey_hz: float = 1.0,
    scan_cache_hz: float = 1.0,
    thermal_hz: float = 1.0,
    enable_ble: bool = True,
    enable_active_ping: bool = False,
    ping_hz: float = 30.0,
    hasher: IdentifierHasher | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], float]:
    hasher = hasher or IdentifierHasher()
    dev_id = device_id or default_device_id()
    dev_info = build_device_info(
        device_id=dev_id,
        hasher=hasher,
        wifi_interface=wifi_interface,
    )
    collectors = build_platform_collectors(
        device_id=dev_id,
        hasher=hasher,
        wifi_interface=wifi_interface,
        wifi_hz=wifi_hz,
        survey_hz=survey_hz,
        scan_cache_hz=scan_cache_hz,
        thermal_hz=thermal_hz,
        enable_ble=enable_ble,
        enable_scan_cache=True,
        enable_active_ping=enable_active_ping,
        ping_hz=ping_hz,
    )
    active = [c for c in collectors if c.probe().available]
    buffers: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def _emit(rec: SampleRecord) -> None:
        buffers[rec.modality].append(rec.to_dict())

    stop_event = asyncio.Event()
    t0 = time.monotonic()
    tasks = [asyncio.create_task(c.run(_emit, stop_event)) for c in active]
    try:
        await asyncio.sleep(duration_s)
    finally:
        stop_event.set()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
    actual_s = max(time.monotonic() - t0, 1e-6)
    return dict(buffers), asdict(dev_info), actual_s


# ---------------------------------------------------------------------------
# 1. Tier 2: RF Environment Profiling
# ---------------------------------------------------------------------------


@dataclass
class RfEnvironmentProfile:
    created_utc: str
    duration_s: float
    device_id: str
    salt_fingerprint: str
    wifi_link: dict[str, Any] = field(default_factory=dict)
    wifi_spectrum: dict[str, Any] = field(default_factory=dict)
    ble_mesh: dict[str, Any] = field(default_factory=dict)
    thermal: dict[str, Any] = field(default_factory=dict)
    stationary_ble_anchors: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_rf_profile_from_buffers(
    buffers: dict[str, list[dict[str, Any]]],
    *,
    duration_s: float,
    device_id: str,
    salt_fingerprint: str,
) -> RfEnvironmentProfile:
    """Compute a comprehensive Tier 2 RF environment profile from collected streams."""
    wifi_recs = buffers.get("wifi_link", [])
    survey_recs = buffers.get("wifi_survey", [])
    scan_recs = buffers.get("wifi_scan", [])
    ble_recs = buffers.get("ble_adv", [])
    th_recs = buffers.get("thermal", [])

    # Wi-Fi link & MIMO geometry
    wifi_feats = extract_wifi_window_features(wifi_recs, window_s=duration_s)
    wifi_summary: dict[str, Any] = dict(wifi_feats)
    if wifi_recs:
        last_d = wifi_recs[-1].get("data", {})
        for k in ("freq_mhz", "channel", "channel_width_mhz", "tx_power_dbm", "bssid_hash"):
            if k in last_d:
                wifi_summary[k] = last_d[k]
        # Flag beacon-vs-unicast power-control spread diagnostic
        sig_std = wifi_feats.get("wifi_signal_std", 0.0)
        cd_std = wifi_feats.get("wifi_chain_diff_std", 0.0)
        corr = wifi_feats.get("wifi_chain_corr")
        if sig_std >= 2.0 and cd_std <= 1.5 and (corr is None or corr >= 0.7):
            wifi_summary["power_switching_note"] = (
                "High scalar RSSI spread with tight chain_diff & high chain correlation "
                "(likely common-mode AP beacon/unicast Tx-power switching)."
            )

    # Spectrum & neighbor AP density
    spectrum: dict[str, Any] = {}
    if survey_recs:
        sv = survey_recs[-1].get("data", {})
        for k in (
            "active_freq_mhz",
            "active_noise_dbm",
            "active_busy_ratio",
            "band_2g_busy_mean",
            "band_5g_busy_mean",
            "band_6g_busy_mean",
            "channel_count",
        ):
            if k in sv:
                spectrum[k] = sv[k]
    if scan_recs:
        ap_rssis: dict[str, list[float]] = defaultdict(list)
        ap_freqs: dict[str, int] = {}
        for rec in scan_recs:
            for ap in rec.get("data", {}).get("aps", []):
                bh = ap.get("bssid_hash")
                sig = ap.get("signal_dbm")
                if isinstance(bh, str) and isinstance(sig, (int, float)):
                    ap_rssis[bh].append(float(sig))
                    if "freq_mhz" in ap:
                        ap_freqs[bh] = int(ap["freq_mhz"])
        band_counts = {"2g": 0, "5g": 0, "6g": 0}
        for bh in ap_rssis:
            f = ap_freqs.get(bh, 0)
            if 2400 <= f < 2500:
                band_counts["2g"] += 1
            elif 5000 <= f < 5900:
                band_counts["5g"] += 1
            elif f >= 5900:
                band_counts["6g"] += 1
        top_aps = sorted(
            (
                {
                    "bssid_hash": bh,
                    "freq_mhz": ap_freqs.get(bh),
                    "mean_signal_dbm": round(statistics.fmean(vals), 1),
                }
                for bh, vals in ap_rssis.items()
            ),
            key=lambda x: x["mean_signal_dbm"],
            reverse=True,
        )
        spectrum["neighbor_ap_count"] = len(ap_rssis)
        spectrum["neighbor_aps_by_band"] = band_counts
        spectrum["top_aps"] = top_aps[:8]

    # Ambient BLE mesh, burstiness & stationary anchors
    anchors = discover_ble_anchors(ble_recs, duration_s=duration_s)
    by_addr: dict[str, list[float]] = defaultdict(list)
    per_sec_counts: Counter[int] = Counter()
    t0_mono = min((int(r["ts_mono_ns"]) for r in ble_recs), default=0)
    for rec in ble_recs:
        d = rec.get("data", {})
        addr = d.get("addr_hash")
        rssi = d.get("rssi_dbm")
        if isinstance(addr, str) and isinstance(rssi, (int, float)):
            by_addr[addr].append(float(rssi))
        sec_bin = int((int(rec["ts_mono_ns"]) - t0_mono) // 1_000_000_000)
        per_sec_counts[sec_bin] += 1

    tier_counts = {"very_close": 0, "same_room": 0, "nearby": 0, "distant": 0}
    for vals in by_addr.values():
        tier_counts[classify_ble_distance_tier(statistics.fmean(vals))] += 1

    sec_vals = list(per_sec_counts.values())
    ble_summary: dict[str, Any] = {
        "total_packets": len(ble_recs),
        "packet_rate_hz": round(len(ble_recs) / duration_s, 2) if duration_s > 0 else 0.0,
        "unique_emitters": len(by_addr),
        "stationary_anchor_count": len(anchors),
        "distance_tiers": tier_counts,
        "median_pkt_per_sec": round(statistics.median(sec_vals), 2) if sec_vals else 0.0,
        "peak_pkt_per_sec": max(sec_vals) if sec_vals else 0,
    }

    # Thermal summary
    thermal_summary = extract_thermal_window_features(th_recs)

    return RfEnvironmentProfile(
        created_utc=utc_now_iso(),
        duration_s=round(duration_s, 2),
        device_id=device_id,
        salt_fingerprint=salt_fingerprint,
        wifi_link=wifi_summary,
        wifi_spectrum=spectrum,
        ble_mesh=ble_summary,
        thermal=thermal_summary,
        stationary_ble_anchors=[asdict(a) for a in anchors.values()],
    )


async def run_rf_profile(
    *,
    duration_s: float = 15.0,
    device_id: str | None = None,
    wifi_interface: str | None = None,
    enable_ble: bool = True,
    hasher: IdentifierHasher | None = None,
) -> RfEnvironmentProfile:
    hasher = hasher or IdentifierHasher()
    buffers, dev_info, actual_s = await _collect_live_buffer(
        duration_s=duration_s,
        device_id=device_id,
        wifi_interface=wifi_interface,
        enable_ble=enable_ble,
        hasher=hasher,
    )
    return build_rf_profile_from_buffers(
        buffers,
        duration_s=actual_s,
        device_id=dev_info["device_id"],
        salt_fingerprint=hasher.salt_fingerprint,
    )


def render_rf_profile_markdown(profile: RfEnvironmentProfile) -> str:
    wl = profile.wifi_link
    sp = profile.wifi_spectrum
    bm = profile.ble_mesh
    th = profile.thermal
    lines = [
        f"## Tier 2 RF Environment Profile (`{profile.device_id}`, {profile.duration_s:.1f}s)",
        "",
        f"- **Timestamp (UTC)**: {profile.created_utc} | **Salt**: `{profile.salt_fingerprint}`",
    ]
    if wl:
        lines.extend(
            [
                "",
                "### Wi-Fi Link & 2x2 MIMO Geometry",
                f"- **Channel**: {wl.get('freq_mhz')} MHz (ch {wl.get('channel')}, {wl.get('channel_width_mhz')} MHz width)",
                f"- **Scalar RSSI**: mean {wl.get('wifi_signal_mean')} dBm (std {wl.get('wifi_signal_std')} dB, range {wl.get('wifi_signal_range')} dB)",
                f"- **Per-chain MIMO**: chain0 {wl.get('wifi_chain0_mean')} dBm, chain1 {wl.get('wifi_chain1_mean')} dBm | **chain_diff** {wl.get('wifi_chain_diff_mean')} +/- {wl.get('wifi_chain_diff_std')} dB (corr={wl.get('wifi_chain_corr')})",
                f"- **Beacon vs ACK**: beacon {wl.get('wifi_beacon_mean')} dBm, ACK {wl.get('wifi_ack_mean')} dBm",
                f"- **PHY rates**: Tx {wl.get('wifi_tx_rate_mbps_mean')} Mbps (MCS {wl.get('wifi_tx_mcs_mean')}), Rx {wl.get('wifi_rx_rate_mbps_mean')} Mbps (MCS {wl.get('wifi_rx_mcs_mean')})",
            ]
        )
        if "power_switching_note" in wl:
            lines.append(f"- **Diagnostic**: {wl['power_switching_note']}")

    if sp:
        lines.extend(
            [
                "",
                "### Spectrum & Neighbor APs",
                f"- **Noise floor**: {sp.get('active_noise_dbm')} dBm | **Band busy means**: 2.4G={sp.get('band_2g_busy_mean')}, 5G={sp.get('band_5g_busy_mean')}, 6G={sp.get('band_6g_busy_mean')}",
                f"- **Cached neighbor APs**: {sp.get('neighbor_ap_count')} ({sp.get('neighbor_aps_by_band')})",
            ]
        )

    if bm:
        lines.extend(
            [
                "",
                "### Ambient BLE Mesh & Stationary Anchors",
                f"- **Traffic**: {bm.get('total_packets')} pkts ({bm.get('packet_rate_hz')} pkt/s; median {bm.get('median_pkt_per_sec')}/s, peak {bm.get('peak_pkt_per_sec')}/s)",
                f"- **Emitters**: {bm.get('unique_emitters')} unique | **Stationary anchors**: {bm.get('stationary_anchor_count')} | **Tiers**: {bm.get('distance_tiers')}",
            ]
        )
        if profile.stationary_ble_anchors:
            lines.extend(
                [
                    "",
                    "| Anchor Hash | Tier | Mean RSSI (dBm) | Std (dB) | Adv Hz | Mfr IDs |",
                    "| --- | --- | ---: | ---: | ---: | --- |",
                ]
            )
            for a in profile.stationary_ble_anchors[:10]:
                lines.append(
                    f"| `{a['addr_hash']}` | {a['distance_tier']} | {a['mean_rssi_dbm']:.1f} | "
                    f"{a['std_rssi_dbm']:.2f} | {a['adv_hz']:.2f} | {a['manufacturer_ids']} |"
                )

    if th:
        lines.extend(
            [
                "",
                "### Thermal Covariates",
                f"- **Wi-Fi chip temp**: {th.get('thermal_wifi_chip_c')} C (delta {th.get('thermal_wifi_chip_delta_c')} C) | **Max fan**: {th.get('thermal_fan_rpm_max')} RPM",
            ]
        )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 2. Tier 2: Room & Spot Fingerprinting
# ---------------------------------------------------------------------------


@dataclass
class SpotFingerprint:
    spot: str
    day: str
    created_utc: str
    device_id: str
    salt_fingerprint: str
    duration_s: float
    wifi_mimo: dict[str, float] = field(default_factory=dict)
    wifi_aps: dict[str, float] = field(default_factory=dict)
    ble_anchors: dict[str, float] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SpotFingerprint:
        return cls(**raw)


@dataclass
class SpotMatchCandidate:
    spot: str
    day: str
    created_utc: str
    composite_distance: float
    ble_distance: float | None
    wifi_ap_distance: float | None
    wifi_mimo_distance: float | None
    ble_overlap: int
    wifi_ap_overlap: int


def build_spot_fingerprint_from_buffers(
    buffers: dict[str, list[dict[str, Any]]],
    *,
    spot: str,
    duration_s: float,
    device_id: str,
    salt_fingerprint: str,
    notes: str = "",
) -> SpotFingerprint:
    """Build a multi-modal RF spot signature (Wi-Fi MIMO + multi-AP + BLE mesh)."""
    wifi_recs = buffers.get("wifi_link", [])
    scan_recs = buffers.get("wifi_scan", [])
    ble_recs = buffers.get("ble_adv", [])

    wifi_feats = extract_wifi_window_features(wifi_recs, window_s=duration_s)
    mimo_keys = (
        "wifi_chain0_mean",
        "wifi_chain1_mean",
        "wifi_chain_diff_mean",
        "wifi_beacon_mean",
        "wifi_signal_mean",
    )
    wifi_mimo = {k: wifi_feats[k] for k in mimo_keys if k in wifi_feats}

    ap_rssis: dict[str, list[float]] = defaultdict(list)
    for rec in scan_recs:
        for ap in rec.get("data", {}).get("aps", []):
            bh = ap.get("bssid_hash")
            sig = ap.get("signal_dbm")
            if isinstance(bh, str) and isinstance(sig, (int, float)):
                ap_rssis[bh].append(float(sig))
    wifi_aps = {bh: round(statistics.fmean(vals), 2) for bh, vals in ap_rssis.items()}

    anchors = discover_ble_anchors(
        ble_recs,
        duration_s=duration_s,
        min_packets=2,
        min_mean_rssi_dbm=-90.0,
        max_std_dbm=10.0,
        max_anchors=40,
    )
    ble_vec = {addr: round(a.mean_rssi_dbm, 2) for addr, a in anchors.items()}

    return SpotFingerprint(
        spot=spot,
        day=local_day_str(),
        created_utc=utc_now_iso(),
        device_id=device_id,
        salt_fingerprint=salt_fingerprint,
        duration_s=round(duration_s, 2),
        wifi_mimo=wifi_mimo,
        wifi_aps=wifi_aps,
        ble_anchors=ble_vec,
        notes=notes,
    )


def _rf_vector_distance(
    vec_a: dict[str, float],
    vec_b: dict[str, float],
    *,
    floor_dbm: float,
    missing_threshold_dbm: float | None = None,
) -> tuple[float | None, int]:
    """Weighted L1 distance in dB over shared emitters + strong missing emitters.

    Slow-advertising faint emitters near the noise floor often drop out of short
    capture windows. When `missing_threshold_dbm` is set, only emitters stronger
    than that threshold are penalized if absent from one side.
    """
    shared = set(vec_a) & set(vec_b)
    keys = set(shared)
    for k in set(vec_a) ^ set(vec_b):
        val = vec_a[k] if k in vec_a else vec_b[k]
        if missing_threshold_dbm is None or val >= missing_threshold_dbm:
            keys.add(k)
    if not keys:
        return None, 0
    total_w = 0.0
    total_d = 0.0
    for k in keys:
        va = vec_a.get(k, floor_dbm)
        vb = vec_b.get(k, floor_dbm)
        peak = max(va, vb)
        weight = max(0.25, (peak - floor_dbm) / 30.0)
        total_d += weight * abs(va - vb)
        total_w += weight
    return round(total_d / total_w, 3) if total_w > 0 else None, len(shared)


def _ble_tier_profile(ble_anchors: dict[str, float]) -> dict[str, int]:
    tiers = {"very_close": 0, "same_room": 0, "nearby": 0, "distant": 0}
    for rssi in ble_anchors.values():
        tiers[classify_ble_distance_tier(rssi)] += 1
    return tiers


def match_spot_fingerprint(
    query: SpotFingerprint,
    database: list[SpotFingerprint],
) -> list[SpotMatchCandidate]:
    """Rank stored spot fingerprints by multi-modal RF distance (lower is closer).

    Weights Wi-Fi 2x2 MIMO + Multi-AP higher than raw BLE addresses because modern
    BLE devices rotate Random Resolvable Private Addresses (RPAs) every ~15 minutes.
    When BLE address overlap is low (cross-hour/cross-day), falls back cleanly to
    rotation-invariant BLE distance-tier profile similarity.
    """
    candidates: list[SpotMatchCandidate] = []
    q_tiers = _ble_tier_profile(query.ble_anchors)
    for ref in database:
        ble_raw_dist, ble_ov = _rf_vector_distance(
            query.ble_anchors,
            ref.ble_anchors,
            floor_dbm=-95.0,
            missing_threshold_dbm=-72.0,
        )
        r_tiers = _ble_tier_profile(ref.ble_anchors)
        tier_l1 = sum(abs(q_tiers[k] - r_tiers[k]) for k in q_tiers)
        ble_tier_dist = round(tier_l1 * 1.2, 3)

        # Trust exact BLE address distance only when >=4 anchors still share addresses;
        # otherwise blend toward rotation-invariant tier profile.
        if ble_raw_dist is None:
            ble_dist = None
        elif ble_ov >= 4:
            ble_dist = ble_raw_dist
        elif ble_ov >= 1:
            ble_dist = round(0.35 * ble_raw_dist + 0.65 * ble_tier_dist, 3)
        else:
            ble_dist = ble_tier_dist

        ap_dist, ap_ov = _rf_vector_distance(
            query.wifi_aps,
            ref.wifi_aps,
            floor_dbm=-95.0,
            missing_threshold_dbm=-75.0,
        )

        mimo_shared = set(query.wifi_mimo) & set(ref.wifi_mimo)
        mimo_dist: float | None = None
        if mimo_shared:
            mimo_dist = round(
                statistics.fmean(abs(query.wifi_mimo[k] - ref.wifi_mimo[k]) for k in mimo_shared),
                3,
            )

        # Composite weighted average favoring RPA-immune Wi-Fi MIMO + Multi-AP
        parts: list[tuple[float, float]] = []
        if mimo_dist is not None:
            parts.append((mimo_dist, 0.40))
        if ap_dist is not None:
            parts.append((ap_dist, 0.35))
        if ble_dist is not None:
            parts.append((ble_dist, 0.25))

        if not parts:
            continue
        w_sum = sum(w for _, w in parts)
        comp = round(sum(d * w for d, w in parts) / w_sum, 3)

        candidates.append(
            SpotMatchCandidate(
                spot=ref.spot,
                day=ref.day,
                created_utc=ref.created_utc,
                composite_distance=comp,
                ble_distance=ble_dist,
                wifi_ap_distance=ap_dist,
                wifi_mimo_distance=mimo_dist,
                ble_overlap=ble_ov,
                wifi_ap_overlap=ap_ov,
            )
        )

    candidates.sort(key=lambda c: c.composite_distance)
    return candidates


def load_fingerprint_db(path: Path = DEFAULT_FINGERPRINT_DB) -> list[SpotFingerprint]:
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [SpotFingerprint.from_dict(item) for item in raw.get("fingerprints", [])]


def save_fingerprint_db(
    fingerprints: list[SpotFingerprint],
    path: Path = DEFAULT_FINGERPRINT_DB,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.0",
        "updated_utc": utc_now_iso(),
        "fingerprints": [fp.to_dict() for fp in fingerprints],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


async def capture_spot_fingerprint(
    *,
    spot: str,
    duration_s: float = 15.0,
    notes: str = "",
    device_id: str | None = None,
    wifi_interface: str | None = None,
    enable_ble: bool = True,
    hasher: IdentifierHasher | None = None,
) -> SpotFingerprint:
    hasher = hasher or IdentifierHasher()
    buffers, dev_info, actual_s = await _collect_live_buffer(
        duration_s=duration_s,
        device_id=device_id,
        wifi_interface=wifi_interface,
        enable_ble=enable_ble,
        hasher=hasher,
    )
    return build_spot_fingerprint_from_buffers(
        buffers,
        spot=spot,
        duration_s=actual_s,
        device_id=dev_info["device_id"],
        salt_fingerprint=hasher.salt_fingerprint,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# 3. Tier 2: Live Disturbance & Path-Crossing Watcher
# ---------------------------------------------------------------------------


def score_window_disturbance(
    wifi_feats: dict[str, float],
    ble_feats: dict[str, float],
    disturbed_anchors: list[dict[str, Any]],
) -> dict[str, Any]:
    """Transparent rule-based Tier 2 disturbance & path-crossing summary."""
    cd_z = wifi_feats.get("wifi_chain_diff_z", 0.0)
    cd_std = wifi_feats.get("wifi_chain_diff_std", 0.0)
    bcn_z = wifi_feats.get("wifi_beacon_z", 0.0)
    wifi_score = max(cd_z, bcn_z, cd_std / 1.5)

    ble_max_z = ble_feats.get("ble_max_zscore", 0.0)
    ble_perturbed = int(ble_feats.get("ble_perturbed_anchors", 0))
    ble_score = ble_max_z * (1.0 + 0.15 * min(ble_perturbed, 5))

    sources: list[str] = []
    if wifi_score >= 2.0:
        sources.append("wifi_mimo")
    if ble_perturbed >= 1 and ble_max_z >= 2.0:
        sources.append("ble_mesh")

    combined = round(math.hypot(wifi_score, ble_score), 2)
    if combined >= 4.0 or (len(sources) == 2 and combined >= 3.0):
        state = "ACTIVE_MOTION"
    elif combined >= 2.2 or sources:
        state = "PERTURBED"
    else:
        state = "CALM"

    return {
        "state": state,
        "combined_score": combined,
        "wifi_score": round(wifi_score, 2),
        "ble_score": round(ble_score, 2),
        "active_sources": sources,
        "chain_diff_shift_db": wifi_feats.get("wifi_chain_diff_shift_db"),
        "chain_diff_std_db": wifi_feats.get("wifi_chain_diff_std"),
        "chain_corr": wifi_feats.get("wifi_chain_corr"),
        "beacon_shift_db": wifi_feats.get("wifi_beacon_shift_db"),
        "ble_perturbed_anchors": ble_perturbed,
        "top_disturbed_anchors": disturbed_anchors[:3],
    }


async def run_live_watch(
    *,
    baseline_s: float = 12.0,
    window_s: float = 3.0,
    duration_s: float | None = 30.0,
    device_id: str | None = None,
    wifi_interface: str | None = None,
    enable_ble: bool = True,
    hasher: IdentifierHasher | None = None,
) -> list[dict[str, Any]]:
    """Calibrate a calm baseline, then stream live Tier 2 disturbance & path-crossing alerts."""
    import sys

    hasher = hasher or IdentifierHasher()
    dev_id = device_id or default_device_id()

    print(
        f"[watch] Calibrating baseline for {baseline_s:.1f}s (keep the room calm)...",
        file=sys.stderr,
        flush=True,
    )
    base_bufs, _, actual_base_s = await _collect_live_buffer(
        duration_s=baseline_s,
        device_id=dev_id,
        wifi_interface=wifi_interface,
        enable_ble=enable_ble,
        hasher=hasher,
    )
    baseline: RoomBaseline = build_room_baseline(
        base_bufs.get("wifi_link", []),
        base_bufs.get("ble_adv", []),
        duration_s=actual_base_s,
    )
    print(
        f"[watch] Baseline locked: chain_diff={baseline.wifi.chain_diff_mean} +/- "
        f"{baseline.wifi.chain_diff_std} dB, beacon={baseline.wifi.beacon_mean} dBm, "
        f"{len(baseline.ble_anchors)} stationary BLE anchors.",
        file=sys.stderr,
        flush=True,
    )

    collectors = build_platform_collectors(
        device_id=dev_id,
        hasher=hasher,
        wifi_interface=wifi_interface,
        wifi_hz=15.0,
        survey_hz=0.5,
        scan_cache_hz=0.2,
        thermal_hz=1.0,
        enable_ble=enable_ble,
        enable_scan_cache=False,
        modalities={"wifi_link", "ble_adv", "thermal"},
    )
    active = [c for c in collectors if c.probe().available]
    ring: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def _emit(rec: SampleRecord) -> None:
        ring[rec.modality].append(rec.to_dict())

    stop_event = asyncio.Event()
    tasks = [asyncio.create_task(c.run(_emit, stop_event)) for c in active]
    history: list[dict[str, Any]] = []
    t_start = time.monotonic()

    try:
        while not stop_event.is_set():
            await asyncio.sleep(window_s)
            now_mono = time.monotonic_ns()
            cutoff = now_mono - int(window_s * 1e9)

            w_wifi = [r for r in ring["wifi_link"] if int(r["ts_mono_ns"]) >= cutoff]
            w_ble = [r for r in ring["ble_adv"] if int(r["ts_mono_ns"]) >= cutoff]
            # Prune old records beyond 2x window
            prune = now_mono - int(window_s * 2e9)
            for mod in list(ring.keys()):
                ring[mod] = [r for r in ring[mod] if int(r["ts_mono_ns"]) >= prune]

            wf = extract_wifi_window_features(w_wifi, window_s=window_s, baseline=baseline.wifi)
            bf, disturbed = extract_ble_window_features(
                w_ble, window_s=window_s, anchors=baseline.ble_anchors
            )
            summary = score_window_disturbance(wf, bf, disturbed)
            summary["elapsed_s"] = round(time.monotonic() - t_start, 1)
            history.append(summary)

            anchor_txt = ", ".join(
                f"{a['addr_hash']}({a['shift_db']:+.1f}dB z={a['zscore']})"
                for a in summary["top_disturbed_anchors"]
            )
            print(
                f"t={summary['elapsed_s']:5.1f}s | {summary['state']:13s} | "
                f"score={summary['combined_score']:4.2f} (wifi={summary['wifi_score']:4.2f}, "
                f"ble={summary['ble_score']:4.2f}) | "
                f"cd_shift={summary['chain_diff_shift_db']} dB | "
                f"BLE paths: {anchor_txt or 'none'}",
                flush=True,
            )

            if duration_s is not None and (time.monotonic() - t_start) >= duration_s:
                break
    finally:
        stop_event.set()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    return history
