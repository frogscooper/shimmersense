"""Command-line interface for Shimmersense Phase 1 probing, recording, and validation."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path

from shimmersense.collectors import (
    build_device_info,
    build_platform_collectors,
    default_device_id,
)
from shimmersense.privacy import IdentifierHasher
from shimmersense.probe import render_probe_markdown, run_capability_probe
from shimmersense.recorder import SessionRecorder
from shimmersense.schema import SessionContext
from shimmersense.validator import validate_session


def _parse_modalities(raw: str | None) -> set[str] | None:
    if not raw:
        return None
    return {item.strip() for item in raw.split(",") if item.strip()}


def _cmd_info(args: argparse.Namespace) -> int:
    hasher = IdentifierHasher()
    device_id = args.device_id or default_device_id()
    info = build_device_info(device_id=device_id, hasher=hasher, wifi_interface=args.iface)
    collectors = build_platform_collectors(
        device_id=device_id,
        hasher=hasher,
        wifi_interface=args.iface,
    )
    probes = [asdict(c.probe()) for c in collectors]
    out = {
        "device": asdict(info),
        "salt_fingerprint": hasher.salt_fingerprint,
        "collectors": probes,
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_salt_id(_args: argparse.Namespace) -> int:
    hasher = IdentifierHasher()
    print(hasher.salt_fingerprint)
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    report = asyncio.run(
        run_capability_probe(
            duration_s=args.duration,
            device_id=args.device_id,
            wifi_interface=args.iface,
            wifi_hz=args.wifi_hz,
            survey_hz=args.survey_hz,
            scan_cache_hz=args.scan_cache_hz,
            thermal_hz=args.thermal_hz,
            enable_ble=not args.no_ble,
            enable_scan_cache=not args.no_scan_cache,
            modalities=_parse_modalities(args.modalities),
        )
    )
    md = render_probe_markdown(report)
    print(md)

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report to {out_json}", file=sys.stderr)

    if args.output_md:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
        print(f"Wrote Markdown report to {out_md}", file=sys.stderr)

    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    context = SessionContext(
        room=args.room or "",
        layout_notes=args.layout or "",
        device_placement=args.placement or "",
        ambient_notes=args.notes or "",
        tags=list(args.tag or []),
    )
    recorder = SessionRecorder(
        out_root=Path(args.out_dir),
        device_id=args.device_id,
        session_id=args.session_id,
        wifi_interface=args.iface,
        wifi_hz=args.wifi_hz,
        survey_hz=args.survey_hz,
        scan_cache_hz=args.scan_cache_hz,
        thermal_hz=args.thermal_hz,
        enable_ble=not args.no_ble,
        enable_scan_cache=not args.no_scan_cache,
        modalities=_parse_modalities(args.modalities),
        context=context,
        hardware_notes=args.hardware_notes or "",
    )
    print(
        f"Recording session {recorder.session_id} -> {recorder.session_dir} "
        f"(duration={'Ctrl+C' if args.duration is None else f'{args.duration}s'})",
        file=sys.stderr,
    )
    manifest = asyncio.run(
        recorder.record(
            duration_s=args.duration,
            initial_label=args.label,
        )
    )
    print(
        json.dumps(
            {
                "session_id": manifest.session_id,
                "session_dir": str(recorder.session_dir),
                "duration_s": manifest.duration_s,
                "streams": {k: asdict(v) for k, v in manifest.streams.items()},
            },
            indent=2,
        )
    )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    report = validate_session(Path(args.session_dir))
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.valid else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shimmersense",
        description="Multi-modal environmental sensing from stock consumer device chips.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show detected hardware, collectors, and salt fingerprint.")
    p_info.add_argument("--device-id", help="Override device identifier label.")
    p_info.add_argument("--iface", help="Override Wi-Fi interface name (Linux).")
    p_info.set_defaults(func=_cmd_info)

    p_salt = sub.add_parser("salt-id", help="Print the 8-char local privacy salt fingerprint.")
    p_salt.set_defaults(func=_cmd_salt_id)

    p_probe = sub.add_parser(
        "probe",
        help="Run high-rate capability, effective update rate, and quantization study.",
    )
    p_probe.add_argument("--duration", type=float, default=20.0, help="Probe duration in seconds.")
    p_probe.add_argument("--device-id", help="Override device identifier label.")
    p_probe.add_argument("--iface", help="Override Wi-Fi interface name (Linux).")
    p_probe.add_argument("--wifi-hz", type=float, default=25.0, help="Wi-Fi link poll rate (Hz).")
    p_probe.add_argument("--survey-hz", type=float, default=2.0, help="Wi-Fi survey poll rate (Hz).")
    p_probe.add_argument("--scan-cache-hz", type=float, default=0.5, help="Cached Wi-Fi scan poll rate (Hz).")
    p_probe.add_argument("--thermal-hz", type=float, default=2.0, help="Thermal hwmon poll rate (Hz).")
    p_probe.add_argument("--no-ble", action="store_true", help="Disable BLE advertisement collector.")
    p_probe.add_argument("--no-scan-cache", action="store_true", help="Disable cached Wi-Fi scan collector.")
    p_probe.add_argument("--modalities", help="Comma-separated subset of modalities to probe.")
    p_probe.add_argument("--output-json", help="Optional path to save JSON probe report.")
    p_probe.add_argument("--output-md", help="Optional path to save Markdown probe report.")
    p_probe.set_defaults(func=_cmd_probe)

    p_rec = sub.add_parser("record", help="Record a unified multi-modal telemetry session.")
    p_rec.add_argument("--duration", type=float, default=None, help="Duration in seconds (default: until Ctrl+C).")
    p_rec.add_argument("--out-dir", default="data/sessions", help="Root directory for session folders.")
    p_rec.add_argument("--device-id", help="Override device identifier label.")
    p_rec.add_argument("--session-id", help="Override generated session ID.")
    p_rec.add_argument("--iface", help="Override Wi-Fi interface name (Linux).")
    p_rec.add_argument("--wifi-hz", type=float, default=10.0, help="Wi-Fi link poll rate (Hz).")
    p_rec.add_argument("--survey-hz", type=float, default=1.0, help="Wi-Fi survey poll rate (Hz).")
    p_rec.add_argument("--scan-cache-hz", type=float, default=0.2, help="Cached Wi-Fi scan poll rate (Hz).")
    p_rec.add_argument("--thermal-hz", type=float, default=1.0, help="Thermal hwmon poll rate (Hz).")
    p_rec.add_argument("--no-ble", action="store_true", help="Disable BLE advertisement collector.")
    p_rec.add_argument("--no-scan-cache", action="store_true", help="Disable cached Wi-Fi scan collector.")
    p_rec.add_argument("--modalities", help="Comma-separated subset of modalities to record.")
    p_rec.add_argument("--room", help="Room name/label for manifest context.")
    p_rec.add_argument("--placement", help="Device placement description.")
    p_rec.add_argument("--layout", help="Room/furniture/router layout notes.")
    p_rec.add_argument("--notes", help="Ambient notes (HVAC, fans, open doors, etc.).")
    p_rec.add_argument("--hardware-notes", help="Optional hardware notes.")
    p_rec.add_argument("--label", help="Initial activity/state label recorded in start/end markers.")
    p_rec.add_argument("--tag", action="append", help="Optional repeatable session tag.")
    p_rec.set_defaults(func=_cmd_record)

    p_val = sub.add_parser("validate", help="Validate session schema, continuity, and privacy.")
    p_val.add_argument("session_dir", help="Path to a recorded session directory.")
    p_val.set_defaults(func=_cmd_validate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
