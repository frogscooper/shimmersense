"""Unified multi-modal telemetry schema and JSONL/manifest I/O for Shimmersense.

Every device (Linux laptop, Windows desktop, Android phone) writes asynchronous,
multi-rate sensor streams in the exact same envelope format:

    data/sessions/<session_id>/
      manifest.json
      streams/
        wifi_link.jsonl
        wifi_survey.jsonl
        wifi_scan.jsonl
        ble_adv.jsonl
        thermal.jsonl
        markers.jsonl
        ... (barometer, magnetometer, imu, light, gnss, cellular, uwb, rtt)
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

SCHEMA_VERSION = "1.0"

MODALITY_NAMES: tuple[str, ...] = (
    "wifi_link",
    "wifi_survey",
    "wifi_scan",
    "ble_adv",
    "barometer",
    "magnetometer",
    "imu",
    "light",
    "gnss",
    "cellular",
    "thermal",
    "uwb",
    "rtt",
    "marker",
)

REQUIRED_SAMPLE_KEYS: frozenset[str] = frozenset(
    {"schema_version", "ts_wall_ns", "ts_mono_ns", "device_id", "modality", "seq", "data"}
)


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def local_day_str() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d")


@dataclass(slots=True)
class SampleRecord:
    """Canonical envelope for a single telemetry sample or event."""

    ts_wall_ns: int
    ts_mono_ns: int
    device_id: str
    modality: str
    seq: int
    data: dict[str, Any]
    schema_version: str = SCHEMA_VERSION

    @classmethod
    def now(
        cls,
        *,
        device_id: str,
        modality: str,
        seq: int,
        data: dict[str, Any],
    ) -> SampleRecord:
        return cls(
            ts_wall_ns=time.time_ns(),
            ts_mono_ns=time.monotonic_ns(),
            device_id=device_id,
            modality=modality,
            seq=seq,
            data=data,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "ts_wall_ns": self.ts_wall_ns,
            "ts_mono_ns": self.ts_mono_ns,
            "device_id": self.device_id,
            "modality": self.modality,
            "seq": self.seq,
            "data": self.data,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"), ensure_ascii=True)


@dataclass
class DeviceInfo:
    device_id: str
    platform: str
    os_release: str
    python_version: str
    hostname_hash: str | None = None
    wifi_interface: str | None = None
    wifi_driver: str | None = None
    bt_available: bool = False
    hardware_notes: str = ""


@dataclass
class SessionContext:
    room: str = ""
    layout_notes: str = ""
    device_placement: str = ""
    ambient_notes: str = ""
    tags: list[str] = field(default_factory=list)


@dataclass
class StreamInfo:
    file: str
    modality: str
    configured_hz: float | None = None
    sample_count: int = 0
    first_ts_wall_ns: int | None = None
    last_ts_wall_ns: int | None = None
    first_ts_mono_ns: int | None = None
    last_ts_mono_ns: int | None = None
    effective_hz: float | None = None
    error_count: int = 0


@dataclass
class PrivacyInfo:
    identifiers_hashed: bool = True
    salt_fingerprint: str = ""
    raw_identifiers_stored: bool = False


@dataclass
class SessionManifest:
    session_id: str
    day: str
    created_utc: str
    device: DeviceInfo
    context: SessionContext = field(default_factory=SessionContext)
    streams: dict[str, StreamInfo] = field(default_factory=dict)
    privacy: PrivacyInfo = field(default_factory=PrivacyInfo)
    ended_utc: str | None = None
    duration_s: float | None = None
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> SessionManifest:
        raw = json.loads(path.read_text(encoding="utf-8"))
        device = DeviceInfo(**raw["device"])
        context = SessionContext(**raw.get("context", {}))
        privacy = PrivacyInfo(**raw.get("privacy", {}))
        streams = {
            name: StreamInfo(**info)
            for name, info in raw.get("streams", {}).items()
        }
        return cls(
            schema_version=raw.get("schema_version", SCHEMA_VERSION),
            session_id=raw["session_id"],
            day=raw["day"],
            created_utc=raw["created_utc"],
            ended_utc=raw.get("ended_utc"),
            duration_s=raw.get("duration_s"),
            device=device,
            context=context,
            streams=streams,
            privacy=privacy,
        )


class JsonlStreamWriter:
    """Line-buffered JSONL writer that tracks stream counts and timestamps."""

    def __init__(self, path: Path, modality: str, configured_hz: float | None = None) -> None:
        self.path = path
        self.modality = modality
        self.configured_hz = configured_hz
        self._fh = None
        self.sample_count = 0
        self.error_count = 0
        self.first_ts_wall_ns: int | None = None
        self.last_ts_wall_ns: int | None = None
        self.first_ts_mono_ns: int | None = None
        self.last_ts_mono_ns: int | None = None

    def open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8", buffering=1)

    def write(self, record: SampleRecord) -> None:
        if self._fh is None:
            self.open()
        assert self._fh is not None
        self._fh.write(record.to_json() + "\n")
        self.sample_count += 1
        if self.first_ts_wall_ns is None:
            self.first_ts_wall_ns = record.ts_wall_ns
            self.first_ts_mono_ns = record.ts_mono_ns
        self.last_ts_wall_ns = record.ts_wall_ns
        self.last_ts_mono_ns = record.ts_mono_ns

    def close(self) -> None:
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = None

    def to_stream_info(self, rel_path: str) -> StreamInfo:
        effective_hz: float | None = None
        if (
            self.sample_count >= 2
            and self.first_ts_mono_ns is not None
            and self.last_ts_mono_ns is not None
        ):
            dt_s = (self.last_ts_mono_ns - self.first_ts_mono_ns) / 1e9
            if dt_s > 0:
                effective_hz = round((self.sample_count - 1) / dt_s, 3)
        return StreamInfo(
            file=rel_path,
            modality=self.modality,
            configured_hz=self.configured_hz,
            sample_count=self.sample_count,
            first_ts_wall_ns=self.first_ts_wall_ns,
            last_ts_wall_ns=self.last_ts_wall_ns,
            first_ts_mono_ns=self.first_ts_mono_ns,
            last_ts_mono_ns=self.last_ts_mono_ns,
            effective_hz=effective_hz,
            error_count=self.error_count,
        )

    def __enter__(self) -> Self:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield decoded JSON objects from a JSONL stream file."""
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            yield json.loads(stripped)
