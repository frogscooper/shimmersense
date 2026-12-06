"""Tests for privacy hashing, leak detection, and schema/validator behavior."""

from __future__ import annotations

from pathlib import Path

from shimmersense.privacy import IdentifierHasher, find_privacy_leaks
from shimmersense.schema import (
    DeviceInfo,
    JsonlStreamWriter,
    PrivacyInfo,
    SampleRecord,
    SessionManifest,
)
from shimmersense.validator import validate_session


def test_identifier_hasher_deterministic_and_case_insensitive_mac() -> None:
    h1 = IdentifierHasher(salt="test-salt-1")
    h2 = IdentifierHasher(salt="test-salt-1")
    h3 = IdentifierHasher(salt="test-salt-2")

    a = h1.hash_bssid("AA:BB:CC:DD:EE:FF")
    b = h2.hash_bssid("aa-bb-cc-dd-ee-ff")
    c = h3.hash_bssid("aa:bb:cc:dd:ee:ff")

    assert a is not None
    assert a.startswith("bssid_")
    assert a == b
    assert a != c
    assert "aa" not in a.lower() or len(a) == len("bssid_") + 12
    assert h1.salt_fingerprint == h2.salt_fingerprint
    assert h1.salt_fingerprint != h3.salt_fingerprint


def test_find_privacy_leaks_detects_raw_macs() -> None:
    clean = '{"bssid_hash":"bssid_9f4e2a1b8c0d","signal_dbm":-52}'
    assert find_privacy_leaks(clean) == []

    leaked = '{"bssid":"00:11:22:33:44:55","ble":"aa-bb-cc-dd-ee-ff"}'
    leaks = find_privacy_leaks(leaked)
    assert len(leaks) == 2


def test_validate_session_passes_and_catches_leaks(tmp_path: Path) -> None:
    session_dir = tmp_path / "sess_ok"
    stream_path = session_dir / "streams" / "wifi_link.jsonl"

    with JsonlStreamWriter(stream_path, modality="wifi_link", configured_hz=10.0) as w:
        w.write(
            SampleRecord(
                ts_wall_ns=1_700_000_000_000_000_000,
                ts_mono_ns=1_000_000_000,
                device_id="test-dev",
                modality="wifi_link",
                seq=1,
                data={"bssid_hash": "bssid_1234567890ab", "signal_dbm": -55},
            )
        )
        w.write(
            SampleRecord(
                ts_wall_ns=1_700_000_000_100_000_000,
                ts_mono_ns=1_100_000_000,
                device_id="test-dev",
                modality="wifi_link",
                seq=2,
                data={"bssid_hash": "bssid_1234567890ab", "signal_dbm": -54},
            )
        )
        sinfo = w.to_stream_info("streams/wifi_link.jsonl")

    manifest = SessionManifest(
        session_id="sess_ok",
        day="2026-12-06",
        created_utc="2026-12-06T00:00:00.000+00:00",
        ended_utc="2026-12-06T00:00:00.100+00:00",
        duration_s=0.1,
        device=DeviceInfo(
            device_id="test-dev",
            platform="linux",
            os_release="test",
            python_version="3.12",
        ),
        streams={"wifi_link": sinfo},
        privacy=PrivacyInfo(identifiers_hashed=True, salt_fingerprint="abcd1234"),
    )
    manifest.save(session_dir / "manifest.json")

    rep = validate_session(session_dir)
    assert rep.valid is True
    assert rep.errors == []
    assert rep.privacy_leaks == []
    assert rep.streams[0].median_dt_ms == 100.0

    # Inject a raw MAC leak and verify validator rejects it
    with stream_path.open("a", encoding="utf-8") as fh:
        fh.write(
            SampleRecord(
                ts_wall_ns=1_700_000_000_200_000_000,
                ts_mono_ns=1_200_000_000,
                device_id="test-dev",
                modality="wifi_link",
                seq=3,
                data={"raw_bssid": "02:11:22:33:44:55"},
            ).to_json()
            + "\n"
        )
    rep_bad = validate_session(session_dir)
    assert rep_bad.valid is False
    assert len(rep_bad.privacy_leaks) == 1
