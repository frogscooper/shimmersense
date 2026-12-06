"""3D RF spatial mapping, multi-node/multi-spot 3D trilateration, and voxel field engine.

Designed with strict physical honesty:
- Mode 1 (Single stationary node): computes log-distance radial shells with explicit
  uncertainty bands and 2x2 MIMO antenna asymmetry. Bearing/azimuth is explicitly
  marked as unknown (arranged deterministically for readability, never presented
  as measured walls or angles).
- Mode 2 (Multi-spot walk-around or multi-device >=3 known (x,y,z) anchors): solves
  weighted nonlinear least-squares 3D trilateration (Gauss-Newton / damped LM) to
  recover actual (x, y, z) coordinates + residual error (meters) for every shared
  Wi-Fi AP and stationary BLE emitter, plus 3D volumetric RF attenuation interpolation.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from shimmersense.features import classify_ble_distance_tier, extract_wifi_window_features
from shimmersense.privacy import IdentifierHasher
from shimmersense.schema import local_day_str, utc_now_iso
from shimmersense.tier2 import _collect_live_buffer

DEFAULT_MAP3D_DB = Path("data/map3d_scans.json")

# Common Bluetooth SIG company IDs for readable RF inventory labels (non-identifying)
BLE_COMPANY_LABELS: dict[int, str] = {
    6: "Microsoft",
    76: "Apple",
    117: "Samsung",
    224: "Google",
    301: "Sony",
    89: "Nordic",
    741: "Espressif",
}


@dataclass
class RadialEstimate:
    distance_m: float
    min_m: float
    max_m: float
    confidence: str


@dataclass
class PositionedScan:
    spot: str
    position_xyz: tuple[float, float, float]
    day: str
    created_utc: str
    device_id: str
    duration_s: float
    wifi_mimo: dict[str, float] = field(default_factory=dict)
    wifi_aps: dict[str, dict[str, Any]] = field(default_factory=dict)
    ble_emitters: dict[str, dict[str, Any]] = field(default_factory=dict)
    barometer_hpa: float | None = None
    magnetometer_ut: tuple[float, float, float] | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PositionedScan:
        pos = tuple(float(v) for v in raw["position_xyz"])
        mag = raw.get("magnetometer_ut")
        return cls(
            spot=raw["spot"],
            position_xyz=(pos[0], pos[1], pos[2]),
            day=raw["day"],
            created_utc=raw["created_utc"],
            device_id=raw["device_id"],
            duration_s=float(raw["duration_s"]),
            wifi_mimo=dict(raw.get("wifi_mimo", {})),
            wifi_aps=dict(raw.get("wifi_aps", {})),
            ble_emitters=dict(raw.get("ble_emitters", {})),
            barometer_hpa=raw.get("barometer_hpa"),
            magnetometer_ut=(float(mag[0]), float(mag[1]), float(mag[2])) if mag else None,
            notes=raw.get("notes", ""),
        )


@dataclass
class MappedEmitter3D:
    emitter_id: str
    kind: str  # "wifi_associated", "wifi_ap", "ble"
    position_xyz: tuple[float, float, float]
    position_mode: str  # "trilaterated" or "radial_shell_only"
    distance_m: float
    uncertainty_m: float
    rssi_dbm: float
    rssi_std_db: float = 0.0
    freq_mhz: int | None = None
    vendor: str = ""
    tier: str = ""
    anchor_count: int = 1
    packet_count: int = 1


def barometer_delta_z_m(pressure_hpa: float, ref_pressure_hpa: float) -> float:
    """Estimate vertical elevation difference (meters) from barometric pressure delta."""
    # Standard sea-level approximation: ~0.1186 hPa/m -> ~8.43 m per hPa drop
    return round(-8.43 * (pressure_hpa - ref_pressure_hpa), 2)


def estimate_radial_distance_m(
    rssi_dbm: float,
    *,
    kind: str = "ble",
    tx_power_1m_dbm: float | None = None,
    path_loss_exp: float | None = None,
    shadow_db: float = 5.0,
) -> RadialEstimate:
    """Log-distance path-loss estimator returning (d, d_min, d_max) in meters.

    Indoor RSSI has high log-normal shadowing (~4-6 dB), so we always expose the
    honest uncertainty interval alongside the nominal distance.
    """
    if tx_power_1m_dbm is not None and -90 <= tx_power_1m_dbm <= -20:
        p0 = float(tx_power_1m_dbm)
    elif kind in ("wifi_associated", "wifi_ap"):
        p0 = -38.0
    else:
        p0 = -52.0

    if path_loss_exp is not None:
        n = path_loss_exp
    elif kind in ("wifi_associated", "wifi_ap"):
        n = 3.1
    else:
        n = 2.7

    def _d(rssi: float) -> float:
        raw = 10.0 ** ((p0 - rssi) / (10.0 * n))
        return max(0.25, min(35.0, raw))

    d_nom = _d(rssi_dbm)
    d_lo = _d(rssi_dbm + shadow_db)
    d_hi = _d(rssi_dbm - shadow_db)
    conf = "high" if d_nom <= 2.5 else ("medium" if d_nom <= 7.0 else "low")
    return RadialEstimate(
        distance_m=round(d_nom, 2),
        min_m=round(d_lo, 2),
        max_m=round(d_hi, 2),
        confidence=conf,
    )


def _solve_3x3(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Gaussian elimination with partial pivoting for a 3x3 linear system."""
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            return None
        m[col], m[pivot] = m[pivot], m[col]
        div = m[col][col]
        for j in range(col, 4):
            m[col][j] /= div
        for r in range(3):
            if r == col:
                continue
            factor = m[r][col]
            for j in range(col, 4):
                m[r][j] -= factor * m[col][j]
    return [m[0][3], m[1][3], m[2][3]]


def trilaterate_3d(
    anchors_xyz: list[tuple[float, float, float]],
    distances_m: list[float],
    weights: list[float] | None = None,
    *,
    max_iters: int = 40,
) -> tuple[tuple[float, float, float], float] | None:
    """Weighted damped Gauss-Newton 3D trilateration from >=3 anchor positions.

    Returns `((x, y, z), rms_residual_m)` or None if underdetermined.
    When all anchors lie in nearly the same horizontal plane (z variance < 0.05m),
    z is softly regularized toward the mean anchor z to prevent mirror-plane blowup.
    """
    n = len(anchors_xyz)
    if n < 3 or len(distances_m) != n:
        return None
    w = weights if weights is not None else [1.0 / max(d, 0.5) for d in distances_m]
    w_sum = sum(w) or 1.0

    # Initialize at weighted centroid of anchors (offset slightly in z if coplanar)
    x = sum(anchors_xyz[i][0] * w[i] for i in range(n)) / w_sum
    y = sum(anchors_xyz[i][1] * w[i] for i in range(n)) / w_sum
    mean_z = sum(anchors_xyz[i][2] * w[i] for i in range(n)) / w_sum
    z = mean_z + 0.05

    z_vals = [p[2] for p in anchors_xyz]
    coplanar = (max(z_vals) - min(z_vals)) < 0.15
    lam = 1e-3

    def _cost(px: float, py: float, pz: float) -> float:
        c = 0.0
        for i in range(n):
            ax, ay, az = anchors_xyz[i]
            ri = math.sqrt((px - ax) ** 2 + (py - ay) ** 2 + (pz - az) ** 2)
            err = ri - distances_m[i]
            c += w[i] * err * err
        if coplanar:
            c += 0.25 * (pz - mean_z) ** 2
        return c

    cur_cost = _cost(x, y, z)
    for _ in range(max_iters):
        jtj = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        jtr = [0.0, 0.0, 0.0]

        for i in range(n):
            ax, ay, az = anchors_xyz[i]
            dx, dy, dz = x - ax, y - ay, z - az
            ri = math.sqrt(dx * dx + dy * dy + dz * dz)
            ri = max(ri, 1e-6)
            err = ri - distances_m[i]
            jac = (dx / ri, dy / ri, dz / ri)
            wi = w[i]
            for r in range(3):
                jtr[r] -= wi * jac[r] * err
                for c in range(3):
                    jtj[r][c] += wi * jac[r] * jac[c]

        if coplanar:
            jtj[2][2] += 0.25
            jtr[2] -= 0.25 * (z - mean_z)

        # Levenberg-Marquardt damping
        for r in range(3):
            jtj[r][r] += lam

        step = _solve_3x3(jtj, jtr)
        if step is None:
            lam *= 10.0
            continue

        nx, ny, nz = x + step[0], y + step[1], z + step[2]
        new_cost = _cost(nx, ny, nz)
        if new_cost < cur_cost:
            x, y, z = nx, ny, nz
            cur_cost = new_cost
            lam = max(1e-6, lam * 0.5)
            if math.sqrt(step[0] ** 2 + step[1] ** 2 + step[2] ** 2) < 1e-5:
                break
        else:
            lam *= 5.0

    residuals = [
        abs(math.sqrt((x - ax) ** 2 + (y - ay) ** 2 + (z - az) ** 2) - distances_m[i])
        for i, (ax, ay, az) in enumerate(anchors_xyz)
    ]
    rms = math.sqrt(sum(r * r for r in residuals) / n)
    return (round(x, 3), round(y, 3), round(z, 3)), round(rms, 3)


def build_rf_voxel_field(
    scans: list[PositionedScan],
    *,
    room_size_xyz: tuple[float, float, float] = (5.0, 4.5, 2.7),
    grid_n: tuple[int, int, int] = (5, 5, 3),
) -> list[dict[str, Any]]:
    """Interpolate a 3D volumetric Wi-Fi RSSI field across room voxels (IDW)."""
    pts: list[tuple[tuple[float, float, float], float]] = []
    for sc in scans:
        bcn = sc.wifi_mimo.get("wifi_beacon_mean") or sc.wifi_mimo.get("wifi_signal_mean")
        if bcn is not None:
            pts.append((sc.position_xyz, float(bcn)))
    if not pts:
        return []

    rx, ry, rz = room_size_xyz
    nx, ny, nz = grid_n
    voxels: list[dict[str, Any]] = []
    for ix in range(nx):
        vx = ((ix + 0.5) / nx - 0.5) * rx
        for iy in range(ny):
            vy = ((iy + 0.5) / ny - 0.5) * ry
            for iz in range(nz):
                vz = ((iz + 0.5) / nz) * rz
                num = 0.0
                den = 0.0
                for (px, py, pz), val in pts:
                    d2 = (vx - px) ** 2 + (vy - py) ** 2 + (vz - pz) ** 2
                    w = 1.0 / (d2 + 0.15)
                    num += w * val
                    den += w
                voxels.append(
                    {
                        "xyz": [round(vx, 2), round(vy, 2), round(vz, 2)],
                        "rssi_dbm": round(num / den, 2),
                    }
                )
    return voxels


def _deterministic_shell_xyz(
    key: str,
    radius_m: float,
    index: int,
    total: int,
    *,
    z_band: tuple[float, float] = (0.3, 2.2),
) -> tuple[float, float, float]:
    """Deterministic Golden-angle placement on a radial shell (bearing explicitly unknown)."""
    # Hash-seeded azimuth offset + golden angle avoids clustering while staying reproducible
    golden = 2.399963229728653
    seed_angle = (sum(ord(c) * (i + 1) for i, c in enumerate(key)) % 360) * (math.pi / 180.0)
    theta = (index * golden + seed_angle * 0.15) % (2.0 * math.pi)
    frac = ((index + 0.5) / max(total, 1))
    z_lo, z_hi = z_band
    z = z_lo + frac * (z_hi - z_lo)
    dz = z - 0.85
    horiz = math.sqrt(max(0.04, radius_m * radius_m - min(dz * dz, radius_m * radius_m * 0.6)))
    return (round(horiz * math.cos(theta), 2), round(horiz * math.sin(theta), 2), round(z, 2))


def build_positioned_scan_from_buffers(
    buffers: dict[str, list[dict[str, Any]]],
    *,
    spot: str,
    position_xyz: tuple[float, float, float],
    duration_s: float,
    device_id: str,
    notes: str = "",
) -> PositionedScan:
    """Summarize live buffers into a PositionedScan for 3D mapping."""
    wifi_recs = buffers.get("wifi_link", [])
    scan_recs = buffers.get("wifi_scan", [])
    ble_recs = buffers.get("ble_adv", [])
    baro_recs = buffers.get("barometer", [])
    mag_recs = buffers.get("magnetometer", [])

    wf = extract_wifi_window_features(wifi_recs, window_s=duration_s)
    mimo = {
        k: wf[k]
        for k in (
            "wifi_signal_mean",
            "wifi_signal_std",
            "wifi_chain0_mean",
            "wifi_chain1_mean",
            "wifi_chain_diff_mean",
            "wifi_chain_diff_std",
            "wifi_chain_corr",
            "wifi_beacon_mean",
            "wifi_ack_mean",
        )
        if k in wf
    }
    assoc_bssid = wifi_recs[-1].get("data", {}).get("bssid_hash") if wifi_recs else None

    ap_rssis: dict[str, list[float]] = defaultdict(list)
    ap_meta: dict[str, dict[str, Any]] = {}
    for rec in scan_recs:
        for ap in rec.get("data", {}).get("aps", []):
            bh = ap.get("bssid_hash")
            sig = ap.get("signal_dbm")
            if isinstance(bh, str) and isinstance(sig, (int, float)):
                ap_rssis[bh].append(float(sig))
                ap_meta[bh] = {
                    "freq_mhz": ap.get("freq_mhz"),
                    "associated": bool(ap.get("associated") or bh == assoc_bssid),
                }
    # Ensure associated AP is always present even if scan dump wasn't populated
    if isinstance(assoc_bssid, str) and assoc_bssid not in ap_rssis and "wifi_beacon_mean" in mimo:
        ap_rssis[assoc_bssid].append(mimo["wifi_beacon_mean"])
        ap_meta[assoc_bssid] = {
            "freq_mhz": wifi_recs[-1].get("data", {}).get("freq_mhz"),
            "associated": True,
        }

    wifi_aps: dict[str, dict[str, Any]] = {}
    for bh, vals in ap_rssis.items():
        wifi_aps[bh] = {
            "rssi_dbm": round(statistics.fmean(vals), 2),
            "std_db": round(statistics.pstdev(vals) if len(vals) > 1 else 0.0, 2),
            "freq_mhz": ap_meta.get(bh, {}).get("freq_mhz"),
            "associated": ap_meta.get(bh, {}).get("associated", False),
            "samples": len(vals),
        }

    ble_rssis: dict[str, list[float]] = defaultdict(list)
    ble_tx: dict[str, int] = {}
    ble_mfr: dict[str, list[int]] = {}
    for rec in ble_recs:
        d = rec.get("data", {})
        addr = d.get("addr_hash")
        rssi = d.get("rssi_dbm")
        if isinstance(addr, str) and isinstance(rssi, (int, float)):
            ble_rssis[addr].append(float(rssi))
            if isinstance(d.get("tx_power_dbm"), int) and -90 <= d["tx_power_dbm"] <= 20:
                ble_tx[addr] = d["tx_power_dbm"]
            if d.get("manufacturer_ids") and addr not in ble_mfr:
                ble_mfr[addr] = [int(x) for x in d["manufacturer_ids"]]

    ble_emitters: dict[str, dict[str, Any]] = {}
    for addr, vals in ble_rssis.items():
        mids = ble_mfr.get(addr, [])
        vendor = next((BLE_COMPANY_LABELS[m] for m in mids if m in BLE_COMPANY_LABELS), "")
        ble_emitters[addr] = {
            "rssi_dbm": round(statistics.fmean(vals), 2),
            "std_db": round(statistics.pstdev(vals) if len(vals) > 1 else 0.0, 2),
            "tx_power_dbm": ble_tx.get(addr),
            "manufacturer_ids": mids,
            "vendor": vendor,
            "samples": len(vals),
        }

    baro_hpa: float | None = None
    if baro_recs:
        ps = [
            float(r.get("data", r)["pressure_hpa"])
            for r in baro_recs
            if isinstance(r.get("data", r).get("pressure_hpa"), (int, float))
        ]
        if ps:
            baro_hpa = round(statistics.fmean(ps), 4)

    mag_ut: tuple[float, float, float] | None = None
    if mag_recs:
        mxs = [float(r.get("data", r)["mx"]) for r in mag_recs if isinstance(r.get("data", r).get("mx"), (int, float))]
        mys = [float(r.get("data", r)["my"]) for r in mag_recs if isinstance(r.get("data", r).get("my"), (int, float))]
        mzs = [float(r.get("data", r)["mz"]) for r in mag_recs if isinstance(r.get("data", r).get("mz"), (int, float))]
        if mxs and mys and mzs:
            mag_ut = (round(statistics.fmean(mxs), 2), round(statistics.fmean(mys), 2), round(statistics.fmean(mzs), 2))

    return PositionedScan(
        spot=spot,
        position_xyz=position_xyz,
        day=local_day_str(),
        created_utc=utc_now_iso(),
        device_id=device_id,
        duration_s=round(duration_s, 2),
        wifi_mimo=mimo,
        wifi_aps=wifi_aps,
        ble_emitters=ble_emitters,
        barometer_hpa=baro_hpa,
        magnetometer_ut=mag_ut,
        notes=notes,
    )


def build_spatial3d_scene(
    scans: list[PositionedScan],
    *,
    room_size_xyz: tuple[float, float, float] | None = None,
    max_ble_nodes: int = 50,
    sonar_report: dict[str, Any] | None = None,
    link_graph: dict[str, Any] | None = None,
    multiband: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a complete 3D RF + optional acoustic room scene."""
    if not scans:
        raise ValueError("At least one PositionedScan is required")

    if room_size_xyz is None:
        if sonar_report and sonar_report.get("inferred_room_xyz_m"):
            r = sonar_report["inferred_room_xyz_m"]
            room_size_xyz = (float(r[0]), float(r[1]), float(r[2]))
        else:
            room_size_xyz = (5.0, 4.5, 2.7)

    distinct_positions = {sc.position_xyz for sc in scans}
    can_trilaterate = len(distinct_positions) >= 3
    has_sonar = bool(sonar_report and sonar_report.get("reflectors"))
    if can_trilaterate:
        mode = "trilaterated_3d"
    elif has_sonar:
        mode = "single_node_acoustic_plus_rf"
    else:
        mode = "single_node_radial_shells"

    emitters: list[MappedEmitter3D] = []

    if can_trilaterate:
        # Group observations of every AP and BLE emitter across positioned scans
        ap_obs: dict[str, list[tuple[tuple[float, float, float], dict[str, Any]]]] = defaultdict(list)
        ble_obs: dict[str, list[tuple[tuple[float, float, float], dict[str, Any]]]] = defaultdict(list)
        for sc in scans:
            for bh, info in sc.wifi_aps.items():
                ap_obs[bh].append((sc.position_xyz, info))
            for addr, info in sc.ble_emitters.items():
                ble_obs[addr].append((sc.position_xyz, info))

        for bh, obs in ap_obs.items():
            # Deduplicate by anchor position (average RSSI at identical xyz)
            by_pos: dict[tuple[float, float, float], list[dict[str, Any]]] = defaultdict(list)
            for pos, info in obs:
                by_pos[pos].append(info)
            if len(by_pos) < 3:
                continue
            anchors = list(by_pos.keys())
            mean_rssis = [statistics.fmean(x["rssi_dbm"] for x in by_pos[p]) for p in anchors]
            is_assoc = any(x.get("associated") for x in by_pos[anchors[0]])
            kind = "wifi_associated" if is_assoc else "wifi_ap"
            dists = [estimate_radial_distance_m(r, kind=kind).distance_m for r in mean_rssis]
            solved = trilaterate_3d(anchors, dists)
            if solved is None:
                continue
            xyz, rms = solved
            emitters.append(
                MappedEmitter3D(
                    emitter_id=bh,
                    kind=kind,
                    position_xyz=xyz,
                    position_mode="trilaterated",
                    distance_m=round(math.sqrt(xyz[0] ** 2 + xyz[1] ** 2 + (xyz[2] - 0.85) ** 2), 2),
                    uncertainty_m=max(0.5, rms),
                    rssi_dbm=round(max(mean_rssis), 1),
                    freq_mhz=by_pos[anchors[0]][0].get("freq_mhz"),
                    tier="associated" if is_assoc else "neighbor_ap",
                    anchor_count=len(anchors),
                    packet_count=sum(int(x.get("samples", 1)) for _, info in obs for x in [info]),
                )
            )

        for addr, obs in ble_obs.items():
            by_pos = defaultdict(list)
            for pos, info in obs:
                by_pos[pos].append(info)
            if len(by_pos) < 3:
                continue
            anchors = list(by_pos.keys())
            mean_rssis = [statistics.fmean(x["rssi_dbm"] for x in by_pos[p]) for p in anchors]
            dists = [estimate_radial_distance_m(r, kind="ble").distance_m for r in mean_rssis]
            solved = trilaterate_3d(anchors, dists)
            if solved is None:
                continue
            xyz, rms = solved
            first = by_pos[anchors[0]][0]
            emitters.append(
                MappedEmitter3D(
                    emitter_id=addr,
                    kind="ble",
                    position_xyz=xyz,
                    position_mode="trilaterated",
                    distance_m=round(math.sqrt(xyz[0] ** 2 + xyz[1] ** 2 + (xyz[2] - 0.85) ** 2), 2),
                    uncertainty_m=max(0.5, rms),
                    rssi_dbm=round(max(mean_rssis), 1),
                    vendor=str(first.get("vendor", "")),
                    tier=classify_ble_distance_tier(max(mean_rssis)),
                    anchor_count=len(anchors),
                    packet_count=sum(int(info.get("samples", 1)) for _, info in obs),
                )
            )
    else:
        # Honest single-node radial shell placement
        sc = scans[-1]
        ox, oy, oz = sc.position_xyz

        # Wi-Fi APs sorted strongest first
        ap_items = sorted(sc.wifi_aps.items(), key=lambda kv: kv[1]["rssi_dbm"], reverse=True)
        for idx, (bh, info) in enumerate(ap_items):
            kind = "wifi_associated" if info.get("associated") else "wifi_ap"
            est = estimate_radial_distance_m(info["rssi_dbm"], kind=kind)
            if kind == "wifi_associated":
                # Place associated router along +Y reference axis at its radial shell
                xyz = (round(ox, 2), round(oy + est.distance_m, 2), round(oz + 0.35, 2))
            else:
                rx, ry, rz = _deterministic_shell_xyz(bh, est.distance_m, idx, len(ap_items), z_band=(0.5, 2.5))
                xyz = (round(ox + rx, 2), round(oy + ry, 2), round(rz, 2))
            emitters.append(
                MappedEmitter3D(
                    emitter_id=bh,
                    kind=kind,
                    position_xyz=xyz,
                    position_mode="radial_shell_only",
                    distance_m=est.distance_m,
                    uncertainty_m=round((est.max_m - est.min_m) * 0.5, 2),
                    rssi_dbm=round(float(info["rssi_dbm"]), 1),
                    rssi_std_db=round(float(info.get("std_db", 0.0)), 2),
                    freq_mhz=info.get("freq_mhz"),
                    tier="associated" if kind == "wifi_associated" else "neighbor_ap",
                    anchor_count=1,
                    packet_count=int(info.get("samples", 1)),
                )
            )

        # BLE emitters sorted strongest first, capped for clean visual legibility
        ble_items = sorted(sc.ble_emitters.items(), key=lambda kv: kv[1]["rssi_dbm"], reverse=True)[:max_ble_nodes]
        for idx, (addr, info) in enumerate(ble_items):
            est = estimate_radial_distance_m(info["rssi_dbm"], kind="ble")
            rx, ry, rz = _deterministic_shell_xyz(addr, est.distance_m, idx, len(ble_items), z_band=(0.15, 2.3))
            xyz = (round(ox + rx, 2), round(oy + ry, 2), round(rz, 2))
            emitters.append(
                MappedEmitter3D(
                    emitter_id=addr,
                    kind="ble",
                    position_xyz=xyz,
                    position_mode="radial_shell_only",
                    distance_m=est.distance_m,
                    uncertainty_m=round((est.max_m - est.min_m) * 0.5, 2),
                    rssi_dbm=round(float(info["rssi_dbm"]), 1),
                    rssi_std_db=round(float(info.get("std_db", 0.0)), 2),
                    vendor=str(info.get("vendor", "")),
                    tier=classify_ble_distance_tier(float(info["rssi_dbm"])),
                    anchor_count=1,
                    packet_count=int(info.get("samples", 1)),
                )
            )

    voxels = build_rf_voxel_field(scans, room_size_xyz=room_size_xyz) if len(scans) >= 2 else []
    latest = scans[-1]

    if can_trilaterate:
        honesty_note = "True 3D trilaterated coordinates solved from >=3 positioned receiver anchors."
    elif has_sonar:
        honesty_note = (
            "Stationary single-device fusion: cyan wall/ceiling reflector arcs and room volume/RT60 are "
            "PHYSICALLY MEASURED via active acoustic RIR echolocation + dual-mic TDOA (zero audio saved). "
            "Wi-Fi/BLE dots show log-distance radial shells + link-graph correlations (RF bearing remains unmeasured)."
        )
    else:
        honesty_note = (
            "Single stationary laptop: radial distances are log-distance estimates from RSSI; "
            "angles/bearings and walls are NOT measured by scalar RSSI. Run `--with-sonar` for active "
            "acoustic wall distances or capture >=3 positioned spots for 3D RF trilateration."
        )

    return {
        "schema_version": "1.0",
        "created_utc": utc_now_iso(),
        "mode": mode,
        "bearing_measured": can_trilaterate,
        "acoustic_measured": has_sonar,
        "honesty_note": honesty_note,
        "room_size_xyz": list(room_size_xyz),
        "receivers": [
            {
                "spot": sc.spot,
                "device_id": sc.device_id,
                "xyz": list(sc.position_xyz),
                "wifi_mimo": sc.wifi_mimo,
            }
            for sc in scans
        ],
        "latest_mimo": latest.wifi_mimo,
        "emitters": [asdict(e) for e in emitters],
        "voxels": voxels,
        "sonar": sonar_report,
        "link_graph": link_graph,
        "multiband": multiband,
        "summary": {
            "receiver_count": len(scans),
            "wifi_ap_count": sum(1 for e in emitters if e.kind != "ble"),
            "ble_count": sum(1 for e in emitters if e.kind == "ble"),
            "very_close_ble": sum(1 for e in emitters if e.kind == "ble" and e.tier == "very_close"),
            "same_room_ble": sum(1 for e in emitters if e.kind == "ble" and e.tier == "same_room"),
            "acoustic_reflectors": len(sonar_report.get("reflectors", [])) if sonar_report else 0,
            "link_graph_edges": len(link_graph.get("edges", [])) if link_graph else 0,
        },
    }


def load_map3d_scans(path: Path = DEFAULT_MAP3D_DB) -> list[PositionedScan]:
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [PositionedScan.from_dict(item) for item in raw.get("scans", [])]


def save_map3d_scans(scans: list[PositionedScan], path: Path = DEFAULT_MAP3D_DB) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.0",
        "updated_utc": utc_now_iso(),
        "scans": [s.to_dict() for s in scans],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


async def capture_positioned_scan(
    *,
    spot: str,
    position_xyz: tuple[float, float, float] = (0.0, 0.0, 0.85),
    duration_s: float = 10.0,
    notes: str = "",
    device_id: str | None = None,
    wifi_interface: str | None = None,
    enable_ble: bool = True,
    hasher: IdentifierHasher | None = None,
) -> PositionedScan:
    hasher = hasher or IdentifierHasher()
    bufs, dev_info, actual_s = await _collect_live_buffer(
        duration_s=duration_s,
        device_id=device_id,
        wifi_interface=wifi_interface,
        enable_ble=enable_ble,
        hasher=hasher,
    )
    return build_positioned_scan_from_buffers(
        bufs,
        spot=spot,
        position_xyz=position_xyz,
        duration_s=actual_s,
        device_id=dev_info["device_id"],
        notes=notes,
    )


def render_spatial3d_html(scene: dict[str, Any]) -> str:
    """Render a self-contained, theme-aware interactive 3D Acoustic + RF spatial viewer."""
    scene_json = json.dumps(scene, separators=(",", ":"))
    is_trilaterated = bool(scene.get("bearing_measured"))
    has_sonar = bool(scene.get("acoustic_measured"))
    if is_trilaterated:
        mode_badge = "3D TRILATERATED"
        badge_bg = "var(--success, #2ea043)"
    elif has_sonar:
        mode_badge = "ACOUSTIC WALLS + RF 3D (1 DEVICE)"
        badge_bg = "var(--info, #39c5cf)"
    else:
        mode_badge = "RADIAL SHELLS (1 NODE)"
        badge_bg = "var(--warning, #d29922)"

    s = scene.get("summary", {})
    mimo = scene.get("latest_mimo", {})
    sonar = scene.get("sonar") or {}
    mb = scene.get("multiband") or {}
    c0 = mimo.get("wifi_chain0_mean")
    c1 = mimo.get("wifi_chain1_mean")
    cd = mimo.get("wifi_chain_diff_mean")
    bcn = mimo.get("wifi_beacon_mean")
    mimo_str = (
        f"Chain0 {c0:.1f} dBm · Chain1 {c1:.1f} dBm · Δ {cd:+.1f} dB · Beacon {bcn:.1f} dBm"
        if all(isinstance(v, (int, float)) for v in (c0, c1, cd, bcn))
        else "Single-chain or unavailable"
    )
    room_dims = scene.get("room_size_xyz", [5.0, 4.5, 2.7])
    room_str = f"{room_dims[0]:.1f} × {room_dims[1]:.1f} × {room_dims[2]:.1f} m"
    rt60_val = sonar.get("rt60_s")
    vol_val = sonar.get("inferred_volume_m3")
    rt_str = f"{rt60_val:.2f}s / ~{vol_val:.0f}m³" if rt60_val and vol_val else "—"
    iso_db = mb.get("inter_unit_isolation_db")
    iso_str = f"{iso_db:.0f} dB" if isinstance(iso_db, (int, float)) else "—"

    echogram_section = ""
    if has_sonar:
        echogram_section = """
  <div class="echo-box">
    <div class="echo-head">
      <span class="stat-k">Acoustic Room Impulse Response (RIR) Echogram · 0–7 m (Measured Physical Echoes)</span>
      <span class="sub" id="echoMeta"></span>
    </div>
    <canvas id="echoCanvas" width="700" height="115"></canvas>
  </div>"""

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Shimmersense 3D Room Spatial Map</title>
<style>
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; font-family: var(--font-sans, system-ui, -apple-system, sans-serif); color: var(--foreground, #e6edf3); }}
  .shell {{ display: flex; flex-direction: column; gap: 10px; }}
  .top {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; padding: 12px 14px; background: var(--card, #131823); border: 1px solid var(--border, #263042); border-radius: var(--radius, 10px); }}
  .title-row {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .title {{ font-size: 14px; font-weight: 700; letter-spacing: 0.2px; }}
  .badge {{ font-size: 10px; font-weight: 700; letter-spacing: 0.5px; padding: 3px 8px; border-radius: 999px; background: {badge_bg}; color: #0b0e14; }}
  .sub {{ font-size: 11px; color: var(--muted-foreground, #8b949e); line-height: 1.4; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
  .btn {{ background: var(--secondary, #1c2433); color: var(--foreground, #e6edf3); border: 1px solid var(--border, #2b364a); border-radius: 6px; padding: 4px 9px; font-size: 11px; cursor: pointer; font-family: inherit; }}
  .btn.active {{ border-color: var(--accent, #58a6ff); color: var(--accent, #58a6ff); }}
  .stage-box {{ position: relative; background: var(--card, #111622); border: 1px solid var(--border, #263042); border-radius: var(--radius, 10px); overflow: hidden; }}
  #c {{ display: block; width: 100%; height: 400px; cursor: grab; }}
  #c:active {{ cursor: grabbing; }}
  .echo-box {{ background: var(--card, #131823); border: 1px solid var(--border, #263042); border-radius: var(--radius, 10px); padding: 10px 12px; }}
  .echo-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; flex-wrap: wrap; }}
  #echoCanvas {{ display: block; width: 100%; height: 115px; }}
  .hud {{ position: absolute; left: 10px; bottom: 10px; background: rgba(11,14,20,0.86); border: 1px solid var(--border, #263042); border-radius: 8px; padding: 8px 10px; font-size: 11px; max-width: 320px; pointer-events: none; }}
  .hud code {{ font-family: var(--font-mono, ui-monospace, monospace); font-size: 11px; color: var(--chart-1, #58a6ff); }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 11px; font-size: 11px; color: var(--muted-foreground, #8b949e); padding: 0 2px; }}
  .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }}
  .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 8px; }}
  .stat {{ background: var(--card, #131823); border: 1px solid var(--border, #263042); border-radius: var(--radius, 8px); padding: 9px 11px; }}
  .stat-k {{ font-size: 10px; text-transform: uppercase; letter-spacing: 0.5px; color: var(--muted-foreground, #8b949e); }}
  .stat-v {{ font-size: 15px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }}
  .note {{ font-size: 11px; color: var(--muted-foreground, #8b949e); padding: 8px 12px; background: var(--card, #131823); border: 1px solid var(--border, #263042); border-radius: var(--radius, 8px); line-height: 1.45; }}
</style>
</head>
<body>
<div class="shell">
  <div class="top">
    <div>
      <div class="title-row">
        <span class="title">Shimmersense 3D Room &amp; RF Map</span>
        <span class="badge">{mode_badge}</span>
      </div>
      <div class="sub">{mimo_str}</div>
    </div>
    <div class="controls">
      <button class="btn active" id="btnSonar" onclick="toggleLayer('sonar')">Acoustic Walls</button>
      <button class="btn active" id="btnWifi" onclick="toggleLayer('wifi')">Wi-Fi APs</button>
      <button class="btn active" id="btnBle" onclick="toggleLayer('ble')">BLE Mesh</button>
      <button class="btn active" id="btnGraph" onclick="toggleLayer('graph')">Link Graph</button>
      <button class="btn active" id="btnShells" onclick="toggleLayer('shells')">Room Box</button>
      <button class="btn active" id="btnSpin" onclick="toggleSpin()">Auto-Orbit</button>
      <button class="btn" onclick="resetCam()">Reset</button>
    </div>
  </div>

  <div class="stage-box">
    <canvas id="c" width="700" height="400"></canvas>
    <div class="hud" id="hud">Drag to orbit · Scroll to zoom · Hover any wall echo or RF node</div>
  </div>

  <div class="legend">
    <span><span class="dot" style="background:#58a6ff"></span>Laptop</span>
    <span><span class="dot" style="background:#39c5cf"></span>Measured Acoustic Echo</span>
    <span><span class="dot" style="background:#3fb950"></span>Associated AP</span>
    <span><span class="dot" style="background:#a371f7"></span>Neighbor APs</span>
    <span><span class="dot" style="background:#f78166"></span>Close BLE</span>
    <span><span class="dot" style="background:#e3b341"></span>Same-Room BLE</span>
  </div>
{echogram_section}
  <div class="stats">
    <div class="stat"><div class="stat-k">Est. Room Box</div><div class="stat-v">{room_str}</div></div>
    <div class="stat"><div class="stat-k">RT60 / Volume</div><div class="stat-v">{rt_str}</div></div>
    <div class="stat"><div class="stat-k">Acoustic Echoes</div><div class="stat-v">{s.get('acoustic_reflectors', 0)}</div></div>
    <div class="stat"><div class="stat-k">Wall Isolation</div><div class="stat-v">{iso_str}</div></div>
    <div class="stat"><div class="stat-k">RF Link Edges</div><div class="stat-v">{s.get('link_graph_edges', 0)}</div></div>
  </div>

  <div class="note" id="noteBox"></div>
</div>

<script>
const SCENE = {scene_json};
document.getElementById('noteBox').textContent = SCENE.honesty_note;

const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');
const hud = document.getElementById('hud');

const layers = {{ sonar: true, wifi: true, ble: true, graph: true, shells: true }};
let autoSpin = true;
let yaw = 0.65, pitch = 0.44, zoom = 32;
let dragging = false, lastX = 0, lastY = 0;
let hovered = null;
let projectedNodes = [];

function resize() {{
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(300, Math.floor(rect.width * dpr));
  canvas.height = Math.floor(400 * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  drawEchogram();
}}
window.addEventListener('resize', resize);

function toggleLayer(k) {{
  layers[k] = !layers[k];
  const map = {{ sonar: 'btnSonar', wifi: 'btnWifi', ble: 'btnBle', graph: 'btnGraph', shells: 'btnShells' }};
  document.getElementById(map[k]).classList.toggle('active', layers[k]);
}}
function toggleSpin() {{
  autoSpin = !autoSpin;
  document.getElementById('btnSpin').classList.toggle('active', autoSpin);
}}
function resetCam() {{ yaw = 0.65; pitch = 0.44; zoom = 32; }}

canvas.addEventListener('pointerdown', (e) => {{
  dragging = true; autoSpin = false;
  document.getElementById('btnSpin').classList.remove('active');
  lastX = e.clientX; lastY = e.clientY;
}});
window.addEventListener('pointerup', () => {{ dragging = false; }});
window.addEventListener('pointermove', (e) => {{
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  if (dragging) {{
    yaw += (e.clientX - lastX) * 0.008;
    pitch = Math.max(-1.2, Math.min(1.35, pitch + (e.clientY - lastY) * 0.008));
    lastX = e.clientX; lastY = e.clientY;
    return;
  }}
  let best = null, bestD = 16;
  for (const p of projectedNodes) {{
    const d = Math.hypot(p.sx - mx, p.sy - my);
    if (d < bestD) {{ bestD = d; best = p; }}
  }}
  hovered = best;
  if (best && best.kind === 'reflector') {{
    const r = best.node;
    hud.innerHTML = `<code>Echo #${{r.index}} (${{r.surface_hint}})</code><br>` +
      `Measured distance: <b>${{r.distance_m}} m</b> · Azimuth: <b>${{r.azimuth_deg}}°</b> (${{r.side}})<br>` +
      `SNR: <b>${{r.snr_db}} dB</b> · TDOA: ${{r.tdoa_us}} μs · L/R spk: ${{r.lr_speaker_db}} dB<br>` +
      `<span style="color:#39c5cf">Physically measured via ${{r.band}} RIR sonar</span>`;
  }} else if (best) {{
    const n = best.node;
    const vendor = n.vendor ? ` (${{n.vendor}})` : '';
    const freq = n.freq_mhz ? ` · ${{n.freq_mhz}} MHz` : '';
    const modeTxt = n.position_mode === 'trilaterated' ? 'Trilaterated 3D' : 'Radial shell only (RF bearing unknown)';
    hud.innerHTML = `<code>${{n.emitter_id}}</code>${{vendor}}<br>` +
      `${{n.kind}} · <b>${{n.rssi_dbm}} dBm</b>${{freq}}<br>` +
      `Est. radius: <b>${{n.distance_m}}m</b> (±${{n.uncertainty_m}}m) · ${{n.packet_count}} pkts<br>` +
      `<span style="color:#8b949e">${{modeTxt}}</span>`;
  }} else {{
    hud.textContent = 'Drag to orbit · Scroll to zoom · Hover any wall echo or RF node';
  }}
}});
canvas.addEventListener('wheel', (e) => {{
  e.preventDefault();
  zoom = Math.max(8, Math.min(80, zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
}}, {{ passive: false }});

function project(x, y, z, w, h) {{
  const cz = z - 1.0;
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = x * cy - y * sy;
  const y1 = x * sy + y * cy;
  const y2 = y1 * cp - cz * sp;
  const z2 = y1 * sp + cz * cp;
  const camDist = 26;
  const persp = camDist / Math.max(4, camDist - y2);
  return {{
    sx: w * 0.5 + x1 * zoom * persp,
    sy: h * 0.55 - z2 * zoom * persp,
    depth: y2,
    scale: persp,
  }};
}}

function drawLine3D(a, b, w, h, color, width = 1, dash = []) {{
  const pa = project(a[0], a[1], a[2], w, h);
  const pb = project(b[0], b[1], b[2], w, h);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  if (dash.length) ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(pa.sx, pa.sy);
  ctx.lineTo(pb.sx, pb.sy);
  ctx.stroke();
  ctx.restore();
}}

function drawRing(radius, z, w, h, color, label) {{
  const segs = 48;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 0; i <= segs; i++) {{
    const a = (i / segs) * Math.PI * 2;
    const p = project(Math.cos(a) * radius, Math.sin(a) * radius, z, w, h);
    if (i === 0) ctx.moveTo(p.sx, p.sy);
    else ctx.lineTo(p.sx, p.sy);
  }}
  ctx.stroke();
  if (label) {{
    const lp = project(radius, 0, z, w, h);
    ctx.fillStyle = 'rgba(139,148,158,0.85)';
    ctx.font = '10px ui-monospace, monospace';
    ctx.fillText(label, lp.sx + 4, lp.sy - 2);
  }}
  ctx.restore();
}}

function drawReflectorPatch(r, w, h) {{
  const [cx, cy, cz] = r.position_xyz;
  const az = (r.azimuth_deg || 0) * Math.PI / 180;
  // Build a translucent planar wall/ceiling patch oriented tangent to the echo ray
  const isCeil = r.surface_hint === 'ceiling_or_front_wall';
  const pw = Math.min(1.6, Math.max(0.6, r.distance_m * 0.45));
  const ph = isCeil ? pw : 1.1;
  let pts;
  if (isCeil) {{
    pts = [[cx-pw, cy-pw, cz], [cx+pw, cy-pw, cz], [cx+pw, cy+pw, cz], [cx-pw, cy+pw, cz]];
  }} else {{
    const tx = Math.cos(az) * pw * 0.65;
    const ty = -Math.sin(az) * pw * 0.65;
    pts = [
      [cx-tx, cy-ty, Math.max(0.1, cz-ph*0.55)],
      [cx+tx, cy+ty, Math.max(0.1, cz-ph*0.55)],
      [cx+tx, cy+ty, cz+ph*0.55],
      [cx-tx, cy-ty, cz+ph*0.55],
    ];
  }}
  const p2d = pts.map(pt => project(pt[0], pt[1], pt[2], w, h));
  ctx.save();
  ctx.fillStyle = 'rgba(57,197,207,0.16)';
  ctx.strokeStyle = 'rgba(57,197,207,0.75)';
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  p2d.forEach((p, idx) => idx === 0 ? ctx.moveTo(p.sx, p.sy) : ctx.lineTo(p.sx, p.sy));
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}}

function drawEchogram() {{
  const ec = document.getElementById('echoCanvas');
  if (!ec || !SCENE.sonar) return;
  const band = (SCENE.sonar.broadband && SCENE.sonar.broadband.usable) ? SCENE.sonar.broadband : SCENE.sonar.ultrasonic;
  if (!band || !band.echogram_dist_m || !band.echogram_dist_m.length) return;
  const meta = document.getElementById('echoMeta');
  if (meta) {{
    const u = SCENE.sonar.ultrasonic;
    const uTxt = u ? `Ultrasonic 17-21.5kHz: ${{u.usable ? u.direct_snr_db + ' dB SNR' : 'rolled off (' + u.direct_snr_db + ' dB)'}}` : '';
    meta.textContent = `Broadband ${{band.f_start_hz/1000}}-${{band.f_end_hz/1000}}kHz: ${{band.direct_snr_db}} dB SNR · ${{uTxt}}`;
  }}
  const rect = ec.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(300, rect.width || 680), h = 115;
  ec.width = Math.floor(w * dpr);
  ec.height = Math.floor(h * dpr);
  const g = ec.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);

  const padL = 34, padR = 12, padT = 10, padB = 22;
  const pw = w - padL - padR, ph = h - padT - padB;
  const ds = band.echogram_dist_m, dbs = band.echogram_db;
  const maxD = ds[ds.length - 1] || 7.0;
  const minDb = -55, maxDb = 0;

  // Grid lines
  g.strokeStyle = 'rgba(139,148,158,0.16)';
  g.fillStyle = 'rgba(139,148,158,0.8)';
  g.font = '10px ui-monospace, monospace';
  for (let m = 0; m <= Math.floor(maxD); m++) {{
    const x = padL + (m / maxD) * pw;
    g.beginPath(); g.moveTo(x, padT); g.lineTo(x, padT + ph); g.stroke();
    g.fillText(`${{m}}m`, x - 6, h - 6);
  }}
  for (const db of [0, -25, -50]) {{
    const y = padT + ((maxDb - db) / (maxDb - minDb)) * ph;
    g.beginPath(); g.moveTo(padL, y); g.lineTo(padL + pw, y); g.stroke();
    g.fillText(`${{db}}`, 4, y + 3);
  }}

  // Echogram curve
  g.strokeStyle = '#39c5cf';
  g.lineWidth = 1.6;
  g.beginPath();
  ds.forEach((d, i) => {{
    const x = padL + (d / maxD) * pw;
    const clamped = Math.max(minDb, Math.min(maxDb, dbs[i]));
    const y = padT + ((maxDb - clamped) / (maxDb - minDb)) * ph;
    if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
  }});
  g.stroke();

  // Detected reflector peak markers (stagger label heights to avoid overlap)
  (SCENE.sonar.reflectors || []).forEach((r, idx) => {{
    const x = padL + (r.distance_m / maxD) * pw;
    g.strokeStyle = 'rgba(247,129,102,0.85)';
    g.setLineDash([2, 2]);
    g.beginPath(); g.moveTo(x, padT); g.lineTo(x, padT + ph); g.stroke();
    g.setLineDash([]);
    g.fillStyle = '#f78166';
    const ly = padT + (idx % 2 === 0 ? 10 : 22);
    g.fillText(`${{r.distance_m}}m`, x + 2, ly);
  }});
}}

function emitterColor(e) {{
  if (e.kind === 'wifi_associated') return '#3fb950';
  if (e.kind === 'wifi_ap') return '#a371f7';
  if (e.tier === 'very_close') return '#f78166';
  if (e.tier === 'same_room') return '#e3b341';
  return '#6e7681';
}}

function renderFrame() {{
  const rect = canvas.getBoundingClientRect();
  const w = rect.width || 700, h = 400;
  ctx.clearRect(0, 0, w, h);

  if (autoSpin) yaw += 0.0038;

  if (layers.shells) {{
    const [rx, ry, rz] = SCENE.room_size_xyz;
    const hx = rx / 2, hy = ry / 2;
    const corners = [
      [-hx,-hy,0],[hx,-hy,0],[hx,hy,0],[-hx,hy,0],
      [-hx,-hy,rz],[hx,-hy,rz],[hx,hy,rz],[-hx,hy,rz]
    ];
    const edges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
    for (const [i,j] of edges) {{
      drawLine3D(corners[i], corners[j], w, h, 'rgba(57,197,207,0.26)', 1, [4, 4]);
    }}
    drawRing(1.5, 0, w, h, 'rgba(247,129,102,0.20)', '1.5m');
    drawRing(3.5, 0, w, h, 'rgba(227,179,65,0.18)', '3.5m');
    drawRing(7.0, 0, w, h, 'rgba(163,113,247,0.14)', '7m');
  }}

  const recOrigin = SCENE.receivers && SCENE.receivers[0] ? SCENE.receivers[0].xyz : [0,0,0.85];
  const emitterMap = {{}};
  for (const e of (SCENE.emitters || [])) emitterMap[e.emitter_id] = e;

  // Draw RF Link-Graph correlation edges
  if (layers.graph && SCENE.link_graph && SCENE.link_graph.edges) {{
    for (const edge of SCENE.link_graph.edges) {{
      const ea = emitterMap[edge.source];
      const eb = emitterMap[edge.target];
      const pa = ea ? ea.position_xyz : (edge.source.startsWith('wifi:') ? recOrigin : null);
      const pb = eb ? eb.position_xyz : (edge.target.startsWith('wifi:') ? recOrigin : null);
      if (pa && pb) {{
        const alpha = Math.min(0.65, Math.abs(edge.correlation) * 0.7);
        const col = edge.correlation > 0 ? `rgba(227,179,65,${{alpha.toFixed(2)}})` : `rgba(248,81,73,${{alpha.toFixed(2)}})`;
        drawLine3D(pa, pb, w, h, col, 1.3, [2, 3]);
      }}
    }}
  }}

  const drawList = [];
  for (const r of (SCENE.receivers || [])) {{
    drawList.push({{ type: 'receiver', p: project(r.xyz[0], r.xyz[1], r.xyz[2], w, h), data: r }});
  }}
  if (layers.sonar && SCENE.sonar && SCENE.sonar.reflectors) {{
    for (const ref of SCENE.sonar.reflectors) {{
      const [x, y, z] = ref.position_xyz;
      drawList.push({{ type: 'reflector', p: project(x, y, z, w, h), data: ref }});
    }}
  }}
  for (const e of (SCENE.emitters || [])) {{
    if (e.kind === 'ble' && !layers.ble) continue;
    if (e.kind !== 'ble' && !layers.wifi) continue;
    const [x, y, z] = e.position_xyz;
    drawList.push({{ type: 'emitter', p: project(x, y, z, w, h), data: e }});
  }}
  drawList.sort((a, b) => a.p.depth - b.p.depth);

  projectedNodes = [];
  for (const item of drawList) {{
    if (item.type === 'receiver') {{
      const r = item.data;
      drawLine3D(r.xyz, [r.xyz[0], r.xyz[1], 0], w, h, 'rgba(88,166,255,0.45)', 1.5);
      ctx.fillStyle = '#58a6ff';
      ctx.beginPath();
      ctx.arc(item.p.sx, item.p.sy, 6.5 * item.p.scale, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5; ctx.stroke();
      ctx.fillStyle = '#e6edf3'; ctx.font = 'bold 11px ui-monospace, monospace';
      ctx.fillText(r.spot || r.device_id, item.p.sx + 9, item.p.sy + 3);
    }} else if (item.type === 'reflector') {{
      const ref = item.data;
      drawReflectorPatch(ref, w, h);
      drawLine3D(recOrigin, ref.position_xyz, w, h, 'rgba(57,197,207,0.42)', 1.2, [3, 3]);
      ctx.fillStyle = '#39c5cf';
      ctx.beginPath();
      ctx.arc(item.p.sx, item.p.sy, 5 * item.p.scale, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.2; ctx.stroke();
      ctx.fillStyle = '#9be9f0'; ctx.font = '10px ui-monospace, monospace';
      ctx.fillText(`${{ref.side[0].toUpperCase()}} ${{ref.distance_m}}m`, item.p.sx + 7, item.p.sy + 3);
      projectedNodes.push({{ sx: item.p.sx, sy: item.p.sy, kind: 'reflector', node: ref }});
    }} else {{
      const e = item.data;
      const col = emitterColor(e);
      const isHot = hovered && hovered.kind === 'emitter' && hovered.node.emitter_id === e.emitter_id;
      if (e.kind === 'wifi_associated') {{
        drawLine3D(recOrigin, e.position_xyz, w, h, 'rgba(63,185,80,0.45)', 1.4, [3, 3]);
      }}
      const baseR = e.kind === 'wifi_associated' ? 6.2 : (e.tier === 'very_close' ? 4.8 : (e.kind === 'wifi_ap' ? 4.2 : 3.2));
      const rad = baseR * item.p.scale * (isHot ? 1.45 : 1.0);
      ctx.fillStyle = col;
      ctx.globalAlpha = e.tier === 'distant' ? 0.5 : 0.92;
      ctx.beginPath();
      ctx.arc(item.p.sx, item.p.sy, rad, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = 1.0;
      if (isHot || e.kind === 'wifi_associated') {{
        ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.3; ctx.stroke();
      }}
      if (e.kind === 'wifi_associated') {{
        ctx.fillStyle = '#e6edf3'; ctx.font = '10px ui-monospace, monospace';
        ctx.fillText(`AP ${{e.rssi_dbm}}dBm`, item.p.sx + rad + 4, item.p.sy + 3);
      }}
      projectedNodes.push({{ sx: item.p.sx, sy: item.p.sy, kind: 'emitter', node: e }});
    }}
  }}
  requestAnimationFrame(renderFrame);
}}
resize();
requestAnimationFrame(renderFrame);
</script>
</body>
</html>
"""
