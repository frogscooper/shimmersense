"""Passive RF Link-Graph correlation and Multi-Band wall-attenuation profiler.

Single-device stationary spatial inference without moving the laptop:
1. RF Link-Graph: tracks temporal cross-correlations across 2x2 MIMO Wi-Fi chains
   and repeated stationary BLE emitters. Links that fluctuate together share a
   physical propagation corridor or moving scatterer.
2. Multi-Band Attenuation Profiler: classifies visible 2.4/5/6 GHz Wi-Fi APs and
   2.4 GHz BLE emitters into physical wall-loss regimes (same-room LOS, 1-wall NLOS,
   multi-wall neighbor) and measures the inter-unit RF attenuation cliff.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class LinkGraphEdge:
    source: str
    target: str
    correlation: float
    shared_bins: int


@dataclass
class LinkGraphSummary:
    bin_s: float
    bin_count: int
    tracked_links: int
    perturbed_links: list[str] = field(default_factory=list)
    edges: list[LinkGraphEdge] = field(default_factory=list)
    link_stds_db: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_wall_regime(rssi_dbm: float, *, kind: str) -> str:
    """Classify an emitter into an indoor wall-attenuation regime."""
    if kind in ("wifi_associated", "wifi_ap"):
        if rssi_dbm >= -52.0:
            return "same_room_los"
        if rssi_dbm >= -68.0:
            return "single_wall_nlos"
        return "multi_wall_neighbor"
    # 2.4 GHz BLE
    if rssi_dbm >= -60.0:
        return "same_room_los"
    if rssi_dbm >= -76.0:
        return "single_wall_nlos"
    return "multi_wall_neighbor"


def build_rf_link_graph(
    buffers: dict[str, list[dict[str, Any]]],
    *,
    bin_s: float = 0.5,
    min_ble_packets: int = 4,
    min_abs_corr: float = 0.45,
    max_ble_links: int = 20,
) -> LinkGraphSummary:
    """Build a temporal cross-correlation graph across MIMO Wi-Fi and BLE links."""
    wifi_recs = buffers.get("wifi_link", [])
    ble_recs = buffers.get("ble_adv", [])
    all_ts = [int(r["ts_mono_ns"]) for r in wifi_recs + ble_recs if "ts_mono_ns" in r]
    if len(all_ts) < 4:
        return LinkGraphSummary(bin_s=bin_s, bin_count=0, tracked_links=0)

    t0 = min(all_ts)
    t1 = max(all_ts)
    bin_ns = int(bin_s * 1e9)
    n_bins = max(1, int((t1 - t0) // bin_ns) + 1)

    # Bin series into dict[link_name, dict[bin_idx, list[float]]]
    binned: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in wifi_recs:
        b = int((int(r["ts_mono_ns"]) - t0) // bin_ns)
        d = r.get("data", {})
        for key, name in (
            ("chain_diff_dbm", "wifi:chain_diff"),
            ("beacon_signal_avg_dbm", "wifi:beacon"),
            ("chain0_rssi_dbm", "wifi:chain0"),
            ("chain1_rssi_dbm", "wifi:chain1"),
        ):
            v = d.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                binned[name][b].append(float(v))

    ble_counts: dict[str, int] = defaultdict(int)
    for r in ble_recs:
        addr = r.get("data", {}).get("addr_hash")
        if isinstance(addr, str):
            ble_counts[addr] += 1

    top_ble = [
        addr
        for addr, cnt in sorted(ble_counts.items(), key=lambda kv: kv[1], reverse=True)
        if cnt >= min_ble_packets
    ][:max_ble_links]
    top_ble_set = set(top_ble)

    for r in ble_recs:
        d = r.get("data", {})
        addr = d.get("addr_hash")
        rssi = d.get("rssi_dbm")
        if isinstance(addr, str) and addr in top_ble_set and isinstance(rssi, (int, float)):
            b = int((int(r["ts_mono_ns"]) - t0) // bin_ns)
            binned[addr][b].append(float(rssi))

    # Convert to dense bin arrays with NaN for missing bins
    series: dict[str, np.ndarray] = {}
    link_stds: dict[str, float] = {}
    perturbed: list[str] = []

    for name, bmap in binned.items():
        arr = np.full(n_bins, np.nan, dtype=np.float64)
        for b_idx, vals in bmap.items():
            if 0 <= b_idx < n_bins:
                arr[b_idx] = float(np.mean(vals))
        valid = arr[~np.isnan(arr)]
        if len(valid) < 4:
            continue
        std_v = float(np.std(valid))
        series[name] = arr
        link_stds[name] = round(std_v, 3)
        if std_v >= 1.5:
            perturbed.append(name)

    names = sorted(series.keys())
    edges: list[LinkGraphEdge] = []
    for i in range(len(names)):
        ni = names[i]
        ai = series[ni]
        for j in range(i + 1, len(names)):
            nj = names[j]
            # Skip trivial chain0/chain1 internal Wi-Fi pairs so graph highlights cross-link corridors
            if ni.startswith("wifi:") and nj.startswith("wifi:"):
                continue
            aj = series[nj]
            mask = (~np.isnan(ai)) & (~np.isnan(aj))
            shared = int(np.sum(mask))
            if shared < 5:
                continue
            xi = ai[mask]
            xj = aj[mask]
            if float(np.std(xi)) < 1e-6 or float(np.std(xj)) < 1e-6:
                continue
            corr = float(np.corrcoef(xi, xj)[0, 1])
            if abs(corr) >= min_abs_corr:
                edges.append(
                    LinkGraphEdge(
                        source=ni,
                        target=nj,
                        correlation=round(corr, 3),
                        shared_bins=shared,
                    )
                )

    edges.sort(key=lambda e: abs(e.correlation), reverse=True)
    return LinkGraphSummary(
        bin_s=bin_s,
        bin_count=n_bins,
        tracked_links=len(names),
        perturbed_links=sorted(perturbed),
        edges=edges[:20],
        link_stds_db=link_stds,
    )


def analyze_multiband_attenuation(buffers: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Summarize 2.4/5/6 GHz RF wall-attenuation regimes and inter-unit isolation cliff."""
    scan_recs = buffers.get("wifi_scan", [])
    survey_recs = buffers.get("wifi_survey", [])
    ble_recs = buffers.get("ble_adv", [])

    ap_rssis: dict[str, list[float]] = defaultdict(list)
    ap_assoc: dict[str, bool] = {}
    for rec in scan_recs:
        for ap in rec.get("data", {}).get("aps", []):
            bh = ap.get("bssid_hash")
            sig = ap.get("signal_dbm")
            if isinstance(bh, str) and isinstance(sig, (int, float)):
                ap_rssis[bh].append(float(sig))
                if ap.get("associated"):
                    ap_assoc[bh] = True

    wifi_regimes = {"same_room_los": 0, "single_wall_nlos": 0, "multi_wall_neighbor": 0}
    assoc_rssi: float | None = None
    neighbor_rssis: list[float] = []
    for bh, vals in ap_rssis.items():
        m = statistics.fmean(vals)
        is_assoc = ap_assoc.get(bh, False)
        wifi_regimes[classify_wall_regime(m, kind="wifi_associated" if is_assoc else "wifi_ap")] += 1
        if is_assoc:
            assoc_rssi = round(m, 1)
        elif m < -50.0:
            neighbor_rssis.append(m)

    # Inter-unit isolation cliff = own AP RSSI minus strongest neighbor AP RSSI
    wall_cliff_db: float | None = None
    if assoc_rssi is not None and neighbor_rssis:
        wall_cliff_db = round(assoc_rssi - max(neighbor_rssis), 1)

    ble_by_addr: dict[str, list[float]] = defaultdict(list)
    for rec in ble_recs:
        d = rec.get("data", {})
        addr = d.get("addr_hash")
        rssi = d.get("rssi_dbm")
        if isinstance(addr, str) and isinstance(rssi, (int, float)):
            ble_by_addr[addr].append(float(rssi))

    ble_regimes = {"same_room_los": 0, "single_wall_nlos": 0, "multi_wall_neighbor": 0}
    for vals in ble_by_addr.values():
        ble_regimes[classify_wall_regime(statistics.fmean(vals), kind="ble")] += 1

    band_busy: dict[str, float] = {}
    if survey_recs:
        sv = survey_recs[-1].get("data", {})
        for k in ("band_2g_busy_mean", "band_5g_busy_mean", "band_6g_busy_mean", "active_noise_dbm"):
            if k in sv:
                band_busy[k] = sv[k]

    return {
        "wifi_wall_regimes": wifi_regimes,
        "ble_wall_regimes": ble_regimes,
        "associated_ap_rssi_dbm": assoc_rssi,
        "strongest_neighbor_ap_dbm": round(max(neighbor_rssis), 1) if neighbor_rssis else None,
        "inter_unit_isolation_db": wall_cliff_db,
        "band_survey": band_busy,
    }
