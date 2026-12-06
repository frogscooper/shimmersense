"""Unit tests for Wireless v2: nl80211 parser, BLE address stability, bimodal declustering, and cadence FFT."""

from __future__ import annotations

import math
import struct

from shimmersense.collectors.ble import classify_ble_address_stability
from shimmersense.collectors.linux_nl80211 import (
    NL80211_STA_INFO_ACK_SIGNAL,
    NL80211_STA_INFO_BEACON_SIGNAL_AVG,
    NL80211_STA_INFO_CHAIN_SIGNAL,
    NL80211_STA_INFO_SIGNAL,
    _pack_nla,
    parse_sta_info_nlas,
)
from shimmersense.wireless_v2 import decluster_bimodal_rssi, extract_rf_cadence_spectrum


def test_parse_sta_info_nlas_decodes_chains_beacon_and_ack() -> None:
    chain_nested = _pack_nla(0, struct.pack("=b", -52)) + _pack_nla(1, struct.pack("=b", -45))
    sta_buf = (
        _pack_nla(NL80211_STA_INFO_SIGNAL, struct.pack("=b", -46))
        + _pack_nla(NL80211_STA_INFO_BEACON_SIGNAL_AVG, struct.pack("=b", -44))
        + _pack_nla(NL80211_STA_INFO_ACK_SIGNAL, struct.pack("=b", -56))
        + _pack_nla(NL80211_STA_INFO_CHAIN_SIGNAL, chain_nested)
    )
    parsed = parse_sta_info_nlas(sta_buf)
    assert parsed["signal_dbm"] == -46
    assert parsed["beacon_signal_avg_dbm"] == -44
    assert parsed["last_ack_signal_dbm"] == -56
    assert parsed["chain0_rssi_dbm"] == -52
    assert parsed["chain1_rssi_dbm"] == -45
    assert parsed["chain_diff_dbm"] == -7
    assert parsed["ack_minus_beacon_dbm"] == -12


def test_classify_ble_address_stability_spec_compliant() -> None:
    assert classify_ble_address_stability("00:11:22:33:44:55", "public") == ("public", True)
    assert classify_ble_address_stability("D4:11:22:33:44:55", "random") == ("random_static", True)
    assert classify_ble_address_stability("5A:11:22:33:44:55", "random") == ("rpa", False)
    assert classify_ble_address_stability("1A:11:22:33:44:55", "random") == ("nrpa", False)


def test_bimodal_declustering_removes_10db_ap_power_switching() -> None:
    # Mix -46 dBm beacons (±0.2 dB) with -57 dBm unicast frames (±0.2 dB)
    vals = [-46.0, -46.2, -45.8, -46.0, -57.0, -57.2, -56.8, -57.0] * 10
    res = decluster_bimodal_rssi(vals)
    assert res["bimodal_detected"] == 1.0
    assert abs(res["mode_separation_db"] - 11.0) < 0.2
    assert res["declustered_std_db"] < 0.25


def test_rf_cadence_spectrum_detects_walking_frequency() -> None:
    # 4 seconds at 40 Hz with a 1.8 Hz walking Fresnel oscillation
    fs = 40.0
    n = 160
    ts = [int((i / fs) * 1e9) for i in range(n)]
    vals = [-6.0 + 2.5 * math.sin(2.0 * math.pi * 1.8 * (i / fs)) for i in range(n)]
    spec = extract_rf_cadence_spectrum(ts, vals, target_fs_hz=fs)
    assert abs(spec["wifi_cadence_peak_hz"] - 1.8) < 0.25
    assert spec["wifi_cadence_walk_0p5_3hz"] > spec["wifi_cadence_fast_3_8hz"] * 10.0
