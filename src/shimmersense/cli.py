"""Command-line interface for Shimmersense probing, recording, Tier 2 tools, and evaluation."""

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
from shimmersense.evaluate import render_ablation_markdown, run_ablation_suite
from shimmersense.hub import run_hub, run_streamer
from shimmersense.linkgraph import analyze_multiband_attenuation, build_rf_link_graph
from shimmersense.pinger import probe_lan_neighbors
from shimmersense.privacy import IdentifierHasher
from shimmersense.probe import render_probe_markdown, run_capability_probe
from shimmersense.recorder import SessionRecorder
from shimmersense.schema import SessionContext
from shimmersense.sonar import run_room_sonar
from shimmersense.spatial3d import (
    DEFAULT_MAP3D_DB,
    build_positioned_scan_from_buffers,
    build_spatial3d_scene,
    capture_positioned_scan,
    load_map3d_scans,
    render_spatial3d_html,
    save_map3d_scans,
)
from shimmersense.sync import DEFAULT_SYNC_PORT, send_sync_ping
from shimmersense.tier2 import (
    DEFAULT_FINGERPRINT_DB,
    _collect_live_buffer,
    capture_spot_fingerprint,
    load_fingerprint_db,
    match_spot_fingerprint,
    render_rf_profile_markdown,
    run_live_watch,
    run_rf_profile,
    save_fingerprint_db,
)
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
            enable_active_ping=args.active_ping,
            ping_hz=args.ping_hz,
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
            interactive=args.interactive,
            sync_port=args.sync_port,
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


def _cmd_sync_ping(args: argparse.Namespace) -> int:
    sent = send_sync_ping(
        host=args.host,
        port=args.port,
        tag=args.tag,
        count=args.count,
        interval_s=args.interval,
    )
    print(json.dumps({"sent": sent}, indent=2))
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    profile = asyncio.run(
        run_rf_profile(
            duration_s=args.duration,
            device_id=args.device_id,
            wifi_interface=args.iface,
            enable_ble=not args.no_ble,
        )
    )
    if args.json:
        print(json.dumps(profile.to_dict(), indent=2))
    else:
        print(render_rf_profile_markdown(profile))
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(profile.to_dict(), indent=2) + "\n", encoding="utf-8")
    return 0


def _cmd_fingerprint(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if args.fp_action == "list":
        fps = load_fingerprint_db(db_path)
        summary = [
            {
                "spot": f.spot,
                "day": f.day,
                "created_utc": f.created_utc,
                "wifi_aps": len(f.wifi_aps),
                "ble_anchors": len(f.ble_anchors),
                "chain_diff_mean": f.wifi_mimo.get("wifi_chain_diff_mean"),
                "notes": f.notes,
            }
            for f in fps
        ]
        print(json.dumps({"db": str(db_path), "count": len(fps), "spots": summary}, indent=2))
        return 0

    if args.fp_action == "capture":
        fp = asyncio.run(
            capture_spot_fingerprint(
                spot=args.spot,
                duration_s=args.duration,
                notes=args.notes or "",
                device_id=args.device_id,
                wifi_interface=args.iface,
                enable_ble=not args.no_ble,
            )
        )
        fps = load_fingerprint_db(db_path)
        fps.append(fp)
        save_fingerprint_db(fps, db_path)
        print(
            json.dumps(
                {
                    "saved_to": str(db_path),
                    "spot": fp.spot,
                    "day": fp.day,
                    "wifi_mimo": fp.wifi_mimo,
                    "wifi_ap_count": len(fp.wifi_aps),
                    "ble_anchor_count": len(fp.ble_anchors),
                },
                indent=2,
            )
        )
        return 0

    if args.fp_action == "match":
        fps = load_fingerprint_db(db_path)
        if not fps:
            print(
                f"No fingerprints stored in {db_path}. Run `shimmersense fingerprint capture --spot <name>` first.",
                file=sys.stderr,
            )
            return 1
        query = asyncio.run(
            capture_spot_fingerprint(
                spot="__query__",
                duration_s=args.duration,
                device_id=args.device_id,
                wifi_interface=args.iface,
                enable_ble=not args.no_ble,
            )
        )
        ranked = match_spot_fingerprint(query, fps)
        best = ranked[0] if ranked else None
        margin = (
            round(ranked[1].composite_distance - ranked[0].composite_distance, 3)
            if len(ranked) >= 2
            else None
        )
        print(
            json.dumps(
                {
                    "predicted_spot": best.spot if best else None,
                    "best_distance_db": best.composite_distance if best else None,
                    "margin_to_second_db": margin,
                    "ranked": [asdict(c) for c in ranked[:5]],
                },
                indent=2,
            )
        )
        return 0

    return 1


def _cmd_watch(args: argparse.Namespace) -> int:
    asyncio.run(
        run_live_watch(
            baseline_s=args.baseline,
            window_s=args.window,
            duration_s=args.duration,
            device_id=args.device_id,
            wifi_interface=args.iface,
            enable_ble=not args.no_ble,
        )
    )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    if args.model == "tcn":
        from shimmersense.features import extract_session_windows
        from shimmersense.train_torch import SequenceTrainConfig, train_and_evaluate_tcn

        session_dirs = sorted(p.parent for p in Path(args.sessions_dir).glob("*/manifest.json"))
        windows = []
        for sdir in session_dirs:
            windows.extend(extract_session_windows(sdir, window_s=args.window, step_s=args.step))
        cfg = SequenceTrainConfig(seq_len=args.seq_len, epochs=args.epochs)
        out = {}
        for mode in ("session", "day"):
            res = train_and_evaluate_tcn(windows, split_mode=mode, config=cfg)
            out[mode] = res.to_dict() if res is not None else None
        print(json.dumps(out, indent=2))
        return 0

    report = run_ablation_suite(
        Path(args.sessions_dir),
        window_s=args.window,
        step_s=args.step,
        model=args.model,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_ablation_markdown(report))
    return 0


def _cmd_hub(args: argparse.Namespace) -> int:
    asyncio.run(
        run_hub(
            host=args.host,
            port=args.port,
            baseline_s=args.baseline,
            window_s=args.window,
            run_local_collectors=not args.no_local,
            device_id=args.device_id,
            wifi_interface=args.iface,
            enable_ble=not args.no_ble,
            duration_s=args.duration,
        )
    )
    return 0


def _parse_xyz(raw: str) -> tuple[float, float, float]:
    parts = [float(x.strip()) for x in raw.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 comma-separated floats 'x,y,z', got {raw!r}")
    return (parts[0], parts[1], parts[2])


def _cmd_map3d(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    room_xyz = _parse_xyz(args.room_size)

    if args.map_action == "list":
        scans = load_map3d_scans(db_path)
        print(
            json.dumps(
                {
                    "db": str(db_path),
                    "scan_count": len(scans),
                    "trilateration_ready": len({s.position_xyz for s in scans}) >= 3,
                    "scans": [
                        {
                            "spot": s.spot,
                            "xyz": list(s.position_xyz),
                            "day": s.day,
                            "wifi_aps": len(s.wifi_aps),
                            "ble_emitters": len(s.ble_emitters),
                        }
                        for s in scans
                    ],
                },
                indent=2,
            )
        )
        return 0

    if args.map_action == "capture":
        xyz = _parse_xyz(args.xyz)
        scan = asyncio.run(
            capture_positioned_scan(
                spot=args.spot,
                position_xyz=xyz,
                duration_s=args.duration,
                notes=args.notes or "",
                device_id=args.device_id,
                wifi_interface=args.iface,
                enable_ble=not args.no_ble,
            )
        )
        scans = load_map3d_scans(db_path)
        scans.append(scan)
        save_map3d_scans(scans, db_path)
        distinct = len({s.position_xyz for s in scans})
        print(
            json.dumps(
                {
                    "saved_to": str(db_path),
                    "spot": scan.spot,
                    "xyz": list(scan.position_xyz),
                    "wifi_aps": len(scan.wifi_aps),
                    "ble_emitters": len(scan.ble_emitters),
                    "distinct_positions": distinct,
                    "trilateration_ready": distinct >= 3,
                },
                indent=2,
            )
        )
        return 0

    if args.map_action == "build":
        scans = load_map3d_scans(db_path)
        if not scans:
            print(
                f"No scans in {db_path}. Run `shimmersense map3d capture` or `shimmersense map3d live` first.",
                file=sys.stderr,
            )
            return 1
        scene = build_spatial3d_scene(scans, room_size_xyz=room_xyz)
    elif args.map_action == "live":
        hasher = IdentifierHasher()
        bufs, dev_info, actual_s = asyncio.run(
            _collect_live_buffer(
                duration_s=args.duration,
                device_id=args.device_id,
                wifi_interface=args.iface,
                wifi_hz=30.0 if args.active_ping else 15.0,
                enable_ble=not args.no_ble,
                enable_active_ping=args.active_ping,
                ping_hz=args.ping_hz,
                hasher=hasher,
            )
        )
        scan = build_positioned_scan_from_buffers(
            bufs,
            spot=args.spot,
            position_xyz=(0.0, 0.0, 0.85),
            duration_s=actual_s,
            device_id=dev_info["device_id"],
        )
        link_graph = build_rf_link_graph(bufs).to_dict()
        multiband = analyze_multiband_attenuation(bufs)
        if args.active_ping:
            multiband["lan_neighbors"] = probe_lan_neighbors(hasher=hasher)
        sonar_dict = None
        if args.with_sonar:
            sonar_dict = run_room_sonar(
                include_ultrasonic=not args.no_ultrasonic,
                include_broadband=args.audible,
                broadband_amplitude=args.volume,
            ).to_dict()
        scene = build_spatial3d_scene(
            [scan],
            room_size_xyz=None if sonar_dict else room_xyz,
            sonar_report=sonar_dict,
            link_graph=link_graph,
            multiband=multiband,
        )
    else:
        return 1

    out_html = Path(args.output)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(render_spatial3d_html(scene), encoding="utf-8")
    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "mode": scene["mode"],
                "bearing_measured": scene["bearing_measured"],
                "html": str(out_html),
                "summary": scene["summary"],
            },
            indent=2,
        )
    )
    return 0


def _cmd_sonar(args: argparse.Namespace) -> int:
    report = run_room_sonar(
        include_ultrasonic=not args.no_ultrasonic,
        include_broadband=args.audible,
        broadband_amplitude=args.volume,
    )
    print(json.dumps(report.to_dict(), indent=2))
    return 0


def _cmd_ping_probe(args: argparse.Namespace) -> int:
    report = probe_lan_neighbors(count_per_host=args.count, interval_s=args.interval)
    print(json.dumps(report, indent=2))
    return 0


def _cmd_stream(args: argparse.Namespace) -> int:
    asyncio.run(
        run_streamer(
            hub_url=args.hub,
            device_id=args.device_id,
            wifi_interface=args.iface,
            enable_ble=not args.no_ble,
            batch_interval_s=args.interval,
            duration_s=args.duration,
        )
    )
    return 0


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
    p_probe.add_argument("--active-ping", action="store_true", help="Enable active gateway ICMP+UDP probing to boost MIMO/ACK update rates.")
    p_probe.add_argument("--ping-hz", type=float, default=40.0, help="Active gateway probe rate (Hz).")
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
    p_rec.add_argument("--wifi-hz", type=float, default=15.0, help="Wi-Fi link poll rate (Hz).")
    p_rec.add_argument("--survey-hz", type=float, default=0.5, help="Wi-Fi survey poll rate (Hz).")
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
    p_rec.add_argument("--interactive", action="store_true", help="Type state/event labels live during recording.")
    p_rec.add_argument("--sync-port", type=int, default=None, help=f"Listen for LAN UDP sync pings (e.g. {DEFAULT_SYNC_PORT}).")
    p_rec.add_argument("--tag", action="append", help="Optional repeatable session tag.")
    p_rec.set_defaults(func=_cmd_record)

    p_val = sub.add_parser("validate", help="Validate session schema, continuity, and privacy.")
    p_val.add_argument("session_dir", help="Path to a recorded session directory.")
    p_val.set_defaults(func=_cmd_validate)

    p_sync = sub.add_parser("sync-ping", help="Broadcast LAN UDP sync markers for multi-device alignment.")
    p_sync.add_argument("--host", default="255.255.255.255", help="Target host or broadcast address.")
    p_sync.add_argument("--port", type=int, default=DEFAULT_SYNC_PORT, help="UDP sync port.")
    p_sync.add_argument("--tag", default="sync", help="Marker tag string.")
    p_sync.add_argument("--count", type=int, default=3, help="Number of sync pulses.")
    p_sync.add_argument("--interval", type=float, default=0.5, help="Seconds between pulses.")
    p_sync.set_defaults(func=_cmd_sync_ping)

    p_prof = sub.add_parser("profile", help="Tier 2: Run live RF environment profile & BLE anchor discovery.")
    p_prof.add_argument("--duration", type=float, default=12.0, help="Profile window in seconds.")
    p_prof.add_argument("--device-id", help="Override device identifier label.")
    p_prof.add_argument("--iface", help="Override Wi-Fi interface name (Linux).")
    p_prof.add_argument("--no-ble", action="store_true", help="Disable BLE scanning.")
    p_prof.add_argument("--json", action="store_true", help="Print JSON instead of Markdown.")
    p_prof.add_argument("--output-json", help="Optional path to save JSON profile.")
    p_prof.set_defaults(func=_cmd_profile)

    p_fp = sub.add_parser("fingerprint", help="Tier 2: Capture, list, or match room/spot RF fingerprints.")
    p_fp.add_argument("--db", default=str(DEFAULT_FINGERPRINT_DB), help="Path to local fingerprint DB JSON.")
    fp_sub = p_fp.add_subparsers(dest="fp_action", required=True)

    p_fp_cap = fp_sub.add_parser("capture", help="Capture and store a named spot RF fingerprint.")
    p_fp_cap.add_argument("--spot", required=True, help="Spot name (e.g., desk_center, window_sill).")
    p_fp_cap.add_argument("--duration", type=float, default=12.0, help="Capture duration in seconds.")
    p_fp_cap.add_argument("--notes", help="Optional placement notes.")
    p_fp_cap.add_argument("--device-id", help="Override device identifier label.")
    p_fp_cap.add_argument("--iface", help="Override Wi-Fi interface name (Linux).")
    p_fp_cap.add_argument("--no-ble", action="store_true", help="Disable BLE scanning.")

    p_fp_match = fp_sub.add_parser("match", help="Capture a live snapshot and match against stored spots.")
    p_fp_match.add_argument("--duration", type=float, default=10.0, help="Query duration in seconds.")
    p_fp_match.add_argument("--device-id", help="Override device identifier label.")
    p_fp_match.add_argument("--iface", help="Override Wi-Fi interface name (Linux).")
    p_fp_match.add_argument("--no-ble", action="store_true", help="Disable BLE scanning.")

    fp_sub.add_parser("list", help="List stored spot fingerprints.")
    p_fp.set_defaults(func=_cmd_fingerprint)

    p_watch = sub.add_parser("watch", help="Tier 2: Live MIMO + BLE path-crossing disturbance monitor.")
    p_watch.add_argument("--baseline", type=float, default=10.0, help="Initial calm baseline seconds.")
    p_watch.add_argument("--window", type=float, default=3.0, help="Live sliding window seconds.")
    p_watch.add_argument("--duration", type=float, default=30.0, help="Total watch seconds after baseline.")
    p_watch.add_argument("--device-id", help="Override device identifier label.")
    p_watch.add_argument("--iface", help="Override Wi-Fi interface name (Linux).")
    p_watch.add_argument("--no-ble", action="store_true", help="Disable BLE scanning.")
    p_watch.set_defaults(func=_cmd_watch)

    p_eval = sub.add_parser("eval", help="Phase 3/4: Run leakage-free session & day-held-out ablation suite.")
    p_eval.add_argument("--sessions-dir", default="data/sessions", help="Root folder containing recorded sessions.")
    p_eval.add_argument("--window", type=float, default=5.0, help="Feature window seconds.")
    p_eval.add_argument("--step", type=float, default=2.5, help="Window stride seconds.")
    p_eval.add_argument("--model", choices=["nearest_centroid", "knn", "tcn"], default="nearest_centroid", help="Classifier or PyTorch TCN.")
    p_eval.add_argument("--seq-len", type=int, default=8, help="TCN sequence length (when --model tcn).")
    p_eval.add_argument("--epochs", type=int, default=35, help="TCN training epochs (when --model tcn).")
    p_eval.add_argument("--json", action="store_true", help="Print JSON instead of Markdown.")
    p_eval.set_defaults(func=_cmd_eval)

    p_hub = sub.add_parser("hub", help="Phase 5: Start live multi-device environmental state hub & dashboard.")
    p_hub.add_argument("--host", default="127.0.0.1", help="Bind address (use 0.0.0.0 for LAN devices).")
    p_hub.add_argument("--port", type=int, default=8765, help="HTTP/SSE port.")
    p_hub.add_argument("--baseline", type=float, default=10.0, help="Per-device calm baseline seconds.")
    p_hub.add_argument("--window", type=float, default=3.0, help="Live sliding window seconds.")
    p_hub.add_argument("--no-local", action="store_true", help="Do not run local collectors on the hub host.")
    p_hub.add_argument("--device-id", help="Override local device ID.")
    p_hub.add_argument("--iface", help="Override Wi-Fi interface (Linux).")
    p_hub.add_argument("--no-ble", action="store_true", help="Disable local BLE scanning.")
    p_hub.add_argument("--duration", type=float, default=None, help="Optional duration in seconds.")
    p_hub.set_defaults(func=_cmd_hub)

    p_stream = sub.add_parser("stream", help="Phase 5: Stream local device telemetry live to a Shimmersense Hub.")
    p_stream.add_argument("--hub", required=True, help="Hub base URL (e.g. http://192.168.1.10:8765).")
    p_stream.add_argument("--device-id", help="Override device identifier label.")
    p_stream.add_argument("--iface", help="Override Wi-Fi interface (Linux).")
    p_stream.add_argument("--no-ble", action="store_true", help="Disable BLE scanning.")
    p_stream.add_argument("--interval", type=float, default=0.5, help="HTTP batch upload interval (s).")
    p_stream.add_argument("--duration", type=float, default=None, help="Optional duration in seconds.")
    p_stream.set_defaults(func=_cmd_stream)

    p_m3 = sub.add_parser("map3d", help="3D RF spatial map (single-node radial shells or >=3-spot 3D trilateration).")
    p_m3.add_argument("--db", default=str(DEFAULT_MAP3D_DB), help="Path to positioned 3D scans JSON.")
    p_m3.add_argument("--room-size", default="5.0,4.5,2.7", help="Reference room dimensions x,y,z in meters.")
    m3_sub = p_m3.add_subparsers(dest="map_action", required=True)

    p_m3_live = m3_sub.add_parser("live", help="Capture a live snapshot and render a 3D room/RF map HTML.")
    p_m3_live.add_argument("--spot", default="laptop", help="Receiver label.")
    p_m3_live.add_argument("--duration", type=float, default=10.0, help="RF capture duration in seconds.")
    p_m3_live.add_argument("--with-sonar", action="store_true", help="Opt-in silent 18.5-21.8 kHz ultrasonic room echolocation (in-memory only, zero saved audio).")
    p_m3_live.add_argument("--audible", action="store_true", help="With --with-sonar, also include soft audible broadband sweep.")
    p_m3_live.add_argument("--no-ultrasonic", action="store_true", help="With --with-sonar, skip ultrasonic chirp.")
    p_m3_live.add_argument("--volume", type=float, default=0.14, help="Broadband chirp amplitude (when --audible is set).")
    p_m3_live.add_argument("--active-ping", action="store_true", help="Active 30 Hz gateway ping (4x-12x MIMO/ACK rate boost) + LAN neighbor probe.")
    p_m3_live.add_argument("--ping-hz", type=float, default=30.0, help="Gateway ping rate when --active-ping is enabled.")
    p_m3_live.add_argument("--output", default="data/room_map3d.html", help="Output interactive HTML path.")
    p_m3_live.add_argument("--output-json", help="Optional path to save scene JSON.")
    p_m3_live.add_argument("--device-id", help="Override device identifier label.")
    p_m3_live.add_argument("--iface", help="Override Wi-Fi interface (Linux).")
    p_m3_live.add_argument("--no-ble", action="store_true", help="Disable BLE scanning.")

    p_m3_cap = m3_sub.add_parser("capture", help="Capture a positioned (x,y,z) scan for 3D trilateration.")
    p_m3_cap.add_argument("--spot", required=True, help="Spot name (e.g., desk, window, door).")
    p_m3_cap.add_argument("--xyz", required=True, help="Receiver coordinates x,y,z in meters (e.g., 0,0,0.85).")
    p_m3_cap.add_argument("--duration", type=float, default=10.0, help="Capture duration in seconds.")
    p_m3_cap.add_argument("--notes", help="Optional notes.")
    p_m3_cap.add_argument("--device-id", help="Override device identifier label.")
    p_m3_cap.add_argument("--iface", help="Override Wi-Fi interface (Linux).")
    p_m3_cap.add_argument("--no-ble", action="store_true", help="Disable BLE scanning.")

    p_m3_bld = m3_sub.add_parser("build", help="Build 3D HTML map from stored positioned scans.")
    p_m3_bld.add_argument("--output", default="data/room_map3d.html", help="Output interactive HTML path.")
    p_m3_bld.add_argument("--output-json", help="Optional path to save scene JSON.")

    m3_sub.add_parser("list", help="List stored positioned 3D scans.")
    p_m3.set_defaults(func=_cmd_map3d)

    p_sonar = sub.add_parser("sonar", help="Opt-in silent 18.5-21.8 kHz ultrasonic room echolocation (in-memory only).")
    p_sonar.add_argument("--audible", action="store_true", help="Also run soft audible broadband sweep.")
    p_sonar.add_argument("--no-ultrasonic", action="store_true", help="Skip ultrasonic chirp.")
    p_sonar.add_argument("--volume", type=float, default=0.14, help="Broadband chirp amplitude (when --audible is set).")
    p_sonar.set_defaults(func=_cmd_sonar)

    p_ping = sub.add_parser("ping-probe", help="Probe local gateway and LAN neighbors (wired vs Wi-Fi vs power-save).")
    p_ping.add_argument("--count", type=int, default=8, help="ICMP pings per LAN host.")
    p_ping.add_argument("--interval", type=float, default=0.06, help="Seconds between pings.")
    p_ping.set_defaults(func=_cmd_ping_probe)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
