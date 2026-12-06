"""Async multi-modal session recorder writing unified JSONL streams + manifest.json."""

from __future__ import annotations

import asyncio
import secrets
import signal
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from shimmersense.collectors import (
    BaseCollector,
    build_device_info,
    build_platform_collectors,
    default_device_id,
)
from shimmersense.privacy import IdentifierHasher
from shimmersense.schema import (
    JsonlStreamWriter,
    PrivacyInfo,
    SampleRecord,
    SessionContext,
    SessionManifest,
    local_day_str,
    utc_now_iso,
)
from shimmersense.sync import listen_sync_pings


def make_session_id(device_id: str) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    suffix = secrets.token_hex(3)
    safe_dev = "".join(c if c.isalnum() or c in "-_" else "_" for c in device_id)
    return f"{stamp}_{safe_dev}_{suffix}"


class SessionRecorder:
    """Coordinates concurrent collectors and writes a complete session folder."""

    def __init__(
        self,
        *,
        out_root: Path = Path("data/sessions"),
        device_id: str | None = None,
        session_id: str | None = None,
        wifi_interface: str | None = None,
        wifi_hz: float = 10.0,
        survey_hz: float = 1.0,
        scan_cache_hz: float = 0.2,
        thermal_hz: float = 1.0,
        enable_ble: bool = True,
        enable_scan_cache: bool = True,
        modalities: set[str] | None = None,
        context: SessionContext | None = None,
        hardware_notes: str = "",
        hasher: IdentifierHasher | None = None,
    ) -> None:
        self.hasher = hasher or IdentifierHasher()
        self.device_id = device_id or default_device_id()
        self.session_id = session_id or make_session_id(self.device_id)
        self.session_dir = out_root / self.session_id
        self.streams_dir = self.session_dir / "streams"
        self.context = context or SessionContext()

        self.device_info = build_device_info(
            device_id=self.device_id,
            hasher=self.hasher,
            wifi_interface=wifi_interface,
            hardware_notes=hardware_notes,
        )
        self.collectors: list[BaseCollector] = build_platform_collectors(
            device_id=self.device_id,
            hasher=self.hasher,
            wifi_interface=wifi_interface,
            wifi_hz=wifi_hz,
            survey_hz=survey_hz,
            scan_cache_hz=scan_cache_hz,
            thermal_hz=thermal_hz,
            enable_ble=enable_ble,
            enable_scan_cache=enable_scan_cache,
            modalities=modalities,
        )

        self._writers: dict[str, JsonlStreamWriter] = {}
        self._marker_seq = 0
        self._manifest = SessionManifest(
            session_id=self.session_id,
            day=local_day_str(),
            created_utc=utc_now_iso(),
            device=self.device_info,
            context=self.context,
            privacy=PrivacyInfo(
                identifiers_hashed=True,
                salt_fingerprint=self.hasher.salt_fingerprint,
                raw_identifiers_stored=False,
            ),
        )

    def emit_marker(self, event: str, label: str | None = None, extra: dict[str, Any] | None = None) -> None:
        """Write a monotonic + wall-clock sync or label marker into streams/marker.jsonl."""
        writer = self._writers.get("marker")
        if writer is None:
            writer = JsonlStreamWriter(self.streams_dir / "marker.jsonl", modality="marker")
            writer.open()
            self._writers["marker"] = writer
        self._marker_seq += 1
        payload: dict[str, Any] = {"event": event}
        if label is not None:
            payload["label"] = label
        if extra:
            payload.update(extra)
        writer.write(
            SampleRecord.now(
                device_id=self.device_id,
                modality="marker",
                seq=self._marker_seq,
                data=payload,
            )
        )

    async def record(
        self,
        *,
        duration_s: float | None = None,
        initial_label: str | None = None,
        interactive: bool = False,
        sync_port: int | None = None,
        install_signal_handlers: bool = True,
    ) -> SessionManifest:
        """Run all available collectors until duration_s elapses or stop signal arrives."""
        self.streams_dir.mkdir(parents=True, exist_ok=True)
        self._manifest.save(self.session_dir / "manifest.json")

        active: list[BaseCollector] = []
        for collector in self.collectors:
            pres = collector.probe()
            if pres.available:
                active.append(collector)
                writer = JsonlStreamWriter(
                    self.streams_dir / f"{collector.modality}.jsonl",
                    modality=collector.modality,
                    configured_hz=collector.hz,
                )
                writer.open()
                self._writers[collector.modality] = writer

        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        installed_signals: list[signal.Signals] = []
        if install_signal_handlers:
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    loop.add_signal_handler(sig, stop_event.set)
                    installed_signals.append(sig)
                except (NotImplementedError, RuntimeError):
                    # Windows event loops do not support add_signal_handler.
                    pass

        def _emit(record: SampleRecord) -> None:
            writer = self._writers.get(record.modality)
            if writer is not None:
                writer.write(record)

        def _on_error(modality: str, _exc: Exception) -> None:
            writer = self._writers.get(modality)
            if writer is not None:
                writer.error_count += 1

        t_start = time.monotonic()
        self.emit_marker("session_start", label=initial_label)

        tasks = [
            asyncio.create_task(c.run(_emit, stop_event, _on_error), name=f"rec-{c.modality}")
            for c in active
        ]

        if sync_port is not None:
            def _on_sync(payload: dict[str, Any]) -> None:
                self.emit_marker("sync_ping", extra=payload)

            tasks.append(
                asyncio.create_task(
                    listen_sync_pings(port=sync_port, on_sync=_on_sync, stop_event=stop_event),
                    name="rec-sync-listener",
                )
            )

        if interactive:
            async def _interactive_loop() -> None:
                import sys

                print(
                    "Interactive labeling active. Type a state label (e.g. empty, sitting_still, "
                    "working_at_desk, walking_los, walking_nlos), 'event:<name>', or 'quit':",
                    file=sys.stderr,
                    flush=True,
                )
                while not stop_event.is_set():
                    line = await asyncio.to_thread(sys.stdin.readline)
                    if not line:
                        stop_event.set()
                        break
                    text = line.strip()
                    if not text:
                        continue
                    if text.lower() in {"quit", "exit", "q", "stop"}:
                        stop_event.set()
                        break
                    if text.startswith("event:"):
                        ev_name = text[len("event:") :].strip()
                        if ev_name:
                            self.emit_marker("discrete_event", label=ev_name)
                            print(f"  [stamped event: {ev_name}]", file=sys.stderr, flush=True)
                    else:
                        self.emit_marker("state_change", label=text)
                        print(f"  [stamped state: {text}]", file=sys.stderr, flush=True)

            tasks.append(asyncio.create_task(_interactive_loop(), name="rec-interactive"))

        try:
            if duration_s is not None:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=duration_s)
                except TimeoutError:
                    pass
            else:
                await stop_event.wait()
        finally:
            stop_event.set()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            self.emit_marker("session_end", label=initial_label)

            for sig in installed_signals:
                try:
                    loop.remove_signal_handler(sig)
                except (NotImplementedError, RuntimeError):
                    pass

            for modality, writer in self._writers.items():
                writer.close()
                rel = f"streams/{modality}.jsonl"
                self._manifest.streams[modality] = writer.to_stream_info(rel)

            self._manifest.ended_utc = utc_now_iso()
            self._manifest.duration_s = round(time.monotonic() - t_start, 3)
            self._manifest.save(self.session_dir / "manifest.json")

        return self._manifest
