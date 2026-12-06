"""Unit tests for probe effective-rate & quantization math."""

from __future__ import annotations

from shimmersense.probe import analyze_ble_records, analyze_numeric_series
from shimmersense.schema import SampleRecord


def test_analyze_numeric_series_detects_real_rate_and_quantization() -> None:
    # Polled at 10 Hz for 1.0 s (11 samples), but value only changes every 200 ms by 1 or 2 dBm
    ts = [i * 100_000_000 for i in range(11)]
    vals = [-50.0, -50.0, -51.0, -51.0, -49.0, -49.0, -50.0, -50.0, -52.0, -52.0, -51.0]
    stats = analyze_numeric_series("signal_dbm", ts, vals, duration_s=1.0)
    assert stats.sample_count == 11
    assert stats.change_count == 5
    assert stats.effective_hz == 5.0
    assert stats.quantization_step == 1.0
    assert stats.median_inter_change_ms == 200.0
    assert stats.min_val == -52.0
    assert stats.max_val == -49.0


def test_analyze_ble_records() -> None:
    recs = [
        SampleRecord(0, 0, "dev", "ble_adv", 1, {"addr_hash": "ble_a", "rssi_dbm": -70}),
        SampleRecord(0, 500_000_000, "dev", "ble_adv", 2, {"addr_hash": "ble_a", "rssi_dbm": -72}),
        SampleRecord(0, 1_000_000_000, "dev", "ble_adv", 3, {"addr_hash": "ble_a", "rssi_dbm": -71}),
        SampleRecord(0, 800_000_000, "dev", "ble_adv", 4, {"addr_hash": "ble_b", "rssi_dbm": -85}),
    ]
    summary = analyze_ble_records(recs, duration_s=2.0)
    assert summary.total_packets == 4
    assert summary.unique_devices == 2
    assert summary.repeated_devices_ge3 == 1
    assert summary.rssi_quantization_step == 1.0
    assert summary.median_device_adv_hz == 2.0
