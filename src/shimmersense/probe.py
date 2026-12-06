"""Chip capability & timing/rate study engine for Shimmersense Phase 1.

Measures what each chip actually exposes without root/admin, and distinguishes
*poll rate* from *effective sample rate* (how often underlying values change),
quantization step, inter-change intervals, and CPU overhead.
"""

from __future__ import annotations

import asyncio
import math
import statistics
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

from shimmersense.collectors import (
    BaseCollector,
    build_device_info,
    build_platform_collectors,
    default_device_id,
)
from shimmersense.privacy import IdentifierHasher
from shimmersense.schema import SampleRecord, utc_now_iso


@dataclass
class FieldRateStats:
    field: str
    sample_count: int
    change_count: int
    effective_hz: float
    quantization_step: float | None
    median_inter_change_ms: float | None
    p95_inter_change_ms: float | None
    min_val: float
    max_val: float
    mean: float
    std: float
    unique_count: int


@dataclass
class BleProbeSummary:
    total_packets: int
    packets_per_sec: float
    unique_devices: int
    repeated_devices_ge3: int
    rssi_quantization_step: float | None
    median_device_adv_hz: float | None
    max_device_adv_hz: float | None


@dataclass
class ModalityProbeReport:
    modality: str
    backend: str
    available: bool
    privilege_required: str
    configured_hz: float | None
    measured_poll_hz: float
    sample_count: int
    error_count: int
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    field_stats: list[FieldRateStats] = field(default_factory=list)
    ble_summary: BleProbeSummary | None = None


@dataclass
class HostProbeReport:
    created_utc: str
    duration_s: float
    cpu_time_s: float
    cpu_overhead_pct: float
    device: dict[str, Any]
    salt_fingerprint: str
    modalities: list[ModalityProbeReport]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    frac = idx - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def analyze_numeric_series(
    field_name: str,
    timestamps_ns: list[int],
    values: list[float],
    duration_s: float,
) -> FieldRateStats:
    """Compute effective update rate, inter-change timing, and quantization step."""
    n = len(values)
    change_ts: list[int] = []
    nonzero_deltas: list[float] = []

    prev = values[0]
    for idx in range(1, n):
        cur = values[idx]
        if cur != prev:
            change_ts.append(timestamps_ns[idx])
            delta = abs(cur - prev)
            if delta > 0:
                nonzero_deltas.append(round(delta, 9))
            prev = cur

    change_count = len(change_ts)
    effective_hz = round(change_count / duration_s, 3) if duration_s > 0 else 0.0

    inter_ms: list[float] = []
    for idx in range(1, len(change_ts)):
        dt_ms = (change_ts[idx] - change_ts[idx - 1]) / 1e6
        if dt_ms >= 0:
            inter_ms.append(dt_ms)
    inter_ms.sort()

    quantization_step = min(nonzero_deltas) if nonzero_deltas else None
    median_ms = round(statistics.median(inter_ms), 2) if inter_ms else None
    p95_ms = round(_percentile(inter_ms, 95.0), 2) if inter_ms else None
    mean_v = round(statistics.fmean(values), 4)
    std_v = round(statistics.pstdev(values), 4) if n > 1 else 0.0

    return FieldRateStats(
        field=field_name,
        sample_count=n,
        change_count=change_count,
        effective_hz=effective_hz,
        quantization_step=round(quantization_step, 6) if quantization_step is not None else None,
        median_inter_change_ms=median_ms,
        p95_inter_change_ms=p95_ms,
        min_val=round(min(values), 4),
        max_val=round(max(values), 4),
        mean=mean_v,
        std=std_v,
        unique_count=len(set(values)),
    )


def analyze_ble_records(records: list[SampleRecord], duration_s: float) -> BleProbeSummary:
    """Summarize BLE advertisement rates, unique devices, and RSSI quantization."""
    by_addr: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for rec in records:
        addr = rec.data.get("addr_hash")
        rssi = rec.data.get("rssi_dbm")
        if isinstance(addr, str) and isinstance(rssi, (int, float)):
            by_addr[addr].append((rec.ts_mono_ns, int(rssi)))

    rssi_deltas: list[float] = []
    dev_rates: list[float] = []
    repeated_ge3 = 0

    for events in by_addr.values():
        if len(events) >= 3:
            repeated_ge3 += 1
        if len(events) >= 2:
            span_s = (events[-1][0] - events[0][0]) / 1e9
            if span_s > 0.1:
                dev_rates.append((len(events) - 1) / span_s)
        for idx in range(1, len(events)):
            diff = abs(events[idx][1] - events[idx - 1][1])
            if diff > 0:
                rssi_deltas.append(float(diff))

    return BleProbeSummary(
        total_packets=len(records),
        packets_per_sec=round(len(records) / duration_s, 3) if duration_s > 0 else 0.0,
        unique_devices=len(by_addr),
        repeated_devices_ge3=repeated_ge3,
        rssi_quantization_step=min(rssi_deltas) if rssi_deltas else None,
        median_device_adv_hz=round(statistics.median(dev_rates), 3) if dev_rates else None,
        max_device_adv_hz=round(max(dev_rates), 3) if dev_rates else None,
    )


async def run_capability_probe(
    *,
    duration_s: float = 20.0,
    device_id: str | None = None,
    wifi_interface: str | None = None,
    wifi_hz: float = 25.0,
    survey_hz: float = 2.0,
    scan_cache_hz: float = 0.5,
    thermal_hz: float = 2.0,
    enable_ble: bool = True,
    enable_scan_cache: bool = True,
    enable_active_ping: bool = False,
    ping_hz: float = 40.0,
    modalities: set[str] | None = None,
    hasher: IdentifierHasher | None = None,
) -> HostProbeReport:
    """Probe all available collectors at high cadence to measure real chip rates."""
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
        enable_scan_cache=enable_scan_cache,
        enable_active_ping=enable_active_ping,
        ping_hz=ping_hz,
        modalities=modalities,
    )

    probe_results = {c.modality: c.probe() for c in collectors}
    active_collectors: list[BaseCollector] = [
        c for c in collectors if probe_results[c.modality].available
    ]

    buffers: dict[str, list[SampleRecord]] = {c.modality: [] for c in collectors}
    errors: dict[str, list[str]] = {c.modality: [] for c in collectors}

    def _emit(record: SampleRecord) -> None:
        buffers[record.modality].append(record)

    def _on_error(modality: str, exc: Exception) -> None:
        errors[modality].append(f"{type(exc).__name__}: {exc}")

    stop_event = asyncio.Event()
    t_wall_start = time.monotonic()
    t_cpu_start = time.process_time()

    tasks = [
        asyncio.create_task(c.run(_emit, stop_event, _on_error), name=f"probe-{c.modality}")
        for c in active_collectors
    ]

    try:
        await asyncio.sleep(duration_s)
    finally:
        stop_event.set()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    actual_duration_s = max(time.monotonic() - t_wall_start, 1e-6)
    cpu_time_s = max(time.process_time() - t_cpu_start, 0.0)
    cpu_pct = round((cpu_time_s / actual_duration_s) * 100.0, 2)

    modality_reports: list[ModalityProbeReport] = []
    for c in collectors:
        pres = probe_results[c.modality]
        recs = buffers[c.modality]
        errs = errors[c.modality]
        measured_poll_hz = round(len(recs) / actual_duration_s, 3)

        field_stats: list[FieldRateStats] = []
        ble_summary: BleProbeSummary | None = None

        if c.modality == "ble_adv":
            ble_summary = analyze_ble_records(recs, actual_duration_s)
        elif recs:
            # Group numeric fields across records
            numeric_series: dict[str, tuple[list[int], list[float]]] = {}
            for rec in recs:
                for key, val in rec.data.items():
                    if isinstance(val, bool) or not isinstance(val, (int, float)):
                        continue
                    if key not in numeric_series:
                        numeric_series[key] = ([], [])
                    numeric_series[key][0].append(rec.ts_mono_ns)
                    numeric_series[key][1].append(float(val))

            for key in sorted(numeric_series.keys()):
                ts_list, val_list = numeric_series[key]
                if len(val_list) >= 2:
                    field_stats.append(
                        analyze_numeric_series(key, ts_list, val_list, actual_duration_s)
                    )

        modality_reports.append(
            ModalityProbeReport(
                modality=c.modality,
                backend=c.backend,
                available=pres.available,
                privilege_required=pres.privilege_required,
                configured_hz=c.hz,
                measured_poll_hz=measured_poll_hz,
                sample_count=len(recs),
                error_count=len(errs),
                details=pres.details or {},
                error=pres.error or (errs[0] if errs else None),
                field_stats=field_stats,
                ble_summary=ble_summary,
            )
        )

    return HostProbeReport(
        created_utc=utc_now_iso(),
        duration_s=round(actual_duration_s, 3),
        cpu_time_s=round(cpu_time_s, 3),
        cpu_overhead_pct=cpu_pct,
        device=asdict(dev_info),
        salt_fingerprint=hasher.salt_fingerprint,
        modalities=modality_reports,
    )


def render_probe_markdown(report: HostProbeReport) -> str:
    """Render a sanitized Markdown summary table of a HostProbeReport."""
    dev = report.device
    lines = [
        f"## Probe Report: `{dev.get('device_id')}`",
        "",
        f"- **Timestamp (UTC)**: {report.created_utc}",
        f"- **Platform**: `{dev.get('platform')}` (`{dev.get('os_release')}`)",
        f"- **Wi-Fi interface / driver**: `{dev.get('wifi_interface')}` / `{dev.get('wifi_driver')}`",
        f"- **Duration**: {report.duration_s:.2f} s | **Python CPU overhead**: {report.cpu_overhead_pct:.2f}% ({report.cpu_time_s:.2f} s)",
        f"- **Salt fingerprint**: `{report.salt_fingerprint}` (all MACs/BSSIDs/SSIDs hashed)",
        "",
        "### Modality Summary",
        "",
        "| Modality | Backend | Available | Privilege | Configured Hz | Measured Hz | Samples | Errors |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for m in report.modalities:
        cfg = f"{m.configured_hz:.2f}" if m.configured_hz is not None else "event"
        lines.append(
            f"| `{m.modality}` | `{m.backend}` | {'yes' if m.available else 'no'} | "
            f"{m.privilege_required} | {cfg} | {m.measured_poll_hz:.2f} | "
            f"{m.sample_count} | {m.error_count} |"
        )

    for m in report.modalities:
        if m.ble_summary is not None:
            b = m.ble_summary
            lines.extend(
                [
                    "",
                    f"### `{m.modality}` (`{m.backend}`)",
                    "",
                    f"- **Total packets**: {b.total_packets} ({b.packets_per_sec:.2f} pkt/s)",
                    f"- **Unique hashed emitters**: {b.unique_devices} (repeated >=3x: {b.repeated_devices_ge3})",
                    f"- **RSSI quantization step**: {b.rssi_quantization_step} dBm",
                    f"- **Per-emitter adv rate (median / max)**: {b.median_device_adv_hz} Hz / {b.max_device_adv_hz} Hz",
                ]
            )
        elif m.field_stats:
            lines.extend(
                [
                    "",
                    f"### `{m.modality}` Field Effective Rates (`{m.backend}`)",
                    "",
                    "| Field | Changes | Effective Hz | Quantization | Median dt (ms) | p95 dt (ms) | Min | Max | Std |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for f in m.field_stats:
                q = f"{f.quantization_step:g}" if f.quantization_step is not None else "-"
                med = f"{f.median_inter_change_ms:.1f}" if f.median_inter_change_ms is not None else "-"
                p95 = f"{f.p95_inter_change_ms:.1f}" if f.p95_inter_change_ms is not None else "-"
                lines.append(
                    f"| `{f.field}` | {f.change_count} | {f.effective_hz:.3f} | "
                    f"{q} | {med} | {p95} | {f.min_val:g} | {f.max_val:g} | {f.std:.4f} |"
                )
        elif m.error:
            lines.extend(["", f"### `{m.modality}` — unavailable: {m.error}"])

    return "\n".join(lines) + "\n"
