"""Automated schema, timestamp, continuity, and privacy validator for sessions."""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from shimmersense.privacy import find_privacy_leaks
from shimmersense.schema import (
    MODALITY_NAMES,
    REQUIRED_SAMPLE_KEYS,
    SCHEMA_VERSION,
    SessionManifest,
)


@dataclass
class StreamValidationSummary:
    modality: str
    file: str
    sample_count: int
    manifest_count: int
    median_dt_ms: float | None = None
    max_dt_ms: float | None = None
    errors: list[str] = field(default_factory=list)


@dataclass
class ValidationReport:
    session_dir: str
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    privacy_leaks: list[str] = field(default_factory=list)
    streams: list[StreamValidationSummary] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_session(session_dir: Path) -> ValidationReport:
    """Validate manifest, stream schemas, monotonicity, and privacy hygiene."""
    report = ValidationReport(session_dir=str(session_dir), valid=True)
    manifest_path = session_dir / "manifest.json"
    if not manifest_path.exists():
        report.errors.append(f"Missing manifest.json in {session_dir}")
        report.valid = False
        return report

    manifest_text = manifest_path.read_text(encoding="utf-8")
    for leak in find_privacy_leaks(manifest_text):
        report.privacy_leaks.append(f"manifest.json: {leak}")

    try:
        manifest = SessionManifest.load(manifest_path)
    except Exception as exc:  # noqa: BLE001
        report.errors.append(f"Failed to parse manifest.json: {exc}")
        report.valid = False
        return report

    if manifest.schema_version != SCHEMA_VERSION:
        report.warnings.append(
            f"Manifest schema_version={manifest.schema_version!r} != expected {SCHEMA_VERSION!r}"
        )
    if not manifest.streams:
        report.warnings.append("Manifest lists zero recorded streams")

    for modality, sinfo in manifest.streams.items():
        stream_path = session_dir / sinfo.file
        summary = StreamValidationSummary(
            modality=modality,
            file=sinfo.file,
            sample_count=0,
            manifest_count=sinfo.sample_count,
        )
        if not stream_path.exists():
            msg = f"Missing stream file: {sinfo.file}"
            summary.errors.append(msg)
            report.errors.append(msg)
            report.streams.append(summary)
            continue

        prev_seq = 0
        prev_mono: int | None = None
        dts_ms: list[float] = []

        with stream_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue

                for leak in find_privacy_leaks(stripped):
                    report.privacy_leaks.append(f"{sinfo.file}:{line_no}: {leak}")

                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    summary.errors.append(f"Line {line_no}: invalid JSON ({exc})")
                    continue

                if not isinstance(obj, dict):
                    summary.errors.append(f"Line {line_no}: record is not a JSON object")
                    continue

                missing = REQUIRED_SAMPLE_KEYS - obj.keys()
                if missing:
                    summary.errors.append(f"Line {line_no}: missing keys {sorted(missing)}")
                    continue

                if obj["modality"] != modality:
                    summary.errors.append(
                        f"Line {line_no}: modality={obj['modality']!r} != {modality!r}"
                    )
                if obj["modality"] not in MODALITY_NAMES:
                    summary.errors.append(f"Line {line_no}: unknown modality {obj['modality']!r}")

                seq = obj["seq"]
                if not isinstance(seq, int) or seq <= prev_seq:
                    summary.errors.append(
                        f"Line {line_no}: non-increasing seq={seq!r} (prev={prev_seq})"
                    )
                else:
                    prev_seq = seq

                mono = obj["ts_mono_ns"]
                wall = obj["ts_wall_ns"]
                if not isinstance(mono, int) or not isinstance(wall, int):
                    summary.errors.append(f"Line {line_no}: timestamps must be integer nanoseconds")
                else:
                    if prev_mono is not None:
                        if mono < prev_mono:
                            summary.errors.append(
                                f"Line {line_no}: ts_mono_ns went backwards ({mono} < {prev_mono})"
                            )
                        else:
                            dts_ms.append((mono - prev_mono) / 1e6)
                    prev_mono = mono

                if not isinstance(obj["data"], dict):
                    summary.errors.append(f"Line {line_no}: data must be a JSON object")

                summary.sample_count += 1

        if summary.sample_count != sinfo.sample_count:
            summary.errors.append(
                f"Sample count mismatch: file has {summary.sample_count}, manifest says {sinfo.sample_count}"
            )

        if dts_ms:
            summary.median_dt_ms = round(statistics.median(dts_ms), 2)
            summary.max_dt_ms = round(max(dts_ms), 2)

        if summary.errors:
            report.errors.extend(f"{modality}: {e}" for e in summary.errors[:10])
        report.streams.append(summary)

    if report.privacy_leaks:
        report.errors.append(f"Detected {len(report.privacy_leaks)} privacy leak(s) in session")

    report.valid = len(report.errors) == 0
    return report
