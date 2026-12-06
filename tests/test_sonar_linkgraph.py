"""Unit tests for Farina RIR sonar deconvolution, dual-mic TDOA, RT60, and RF link-graph."""

from __future__ import annotations

import math

import numpy as np

from shimmersense.linkgraph import analyze_multiband_attenuation, build_rf_link_graph
from shimmersense.pinger import classify_lan_link, parse_ping_rtts
from shimmersense.sonar import (
    SPEED_OF_SOUND_MS,
    analyze_rir_pair,
    deconvolve_rir,
    estimate_tdoa_us,
    generate_exp_sweep,
)


def test_farina_sweep_deconvolution_recovers_exact_wall_distances_and_tdoa() -> None:
    sr = 48000
    sweep, inv = generate_exp_sweep(500.0, 14000.0, 0.25, sample_rate=sr, amplitude=0.3)

    # Synthesize a room with direct path + 2 physical walls:
    # Wall 1 at 1.80 m (left: arrives at L mic 6 samples earlier => negative lag)
    # Wall 2 at 3.40 m (right: arrives at R mic 5 samples earlier => positive lag)
    total_len = len(sweep) + int(0.25 * sr)
    rec_l = np.zeros(total_len, dtype=np.float64)
    rec_r = np.zeros(total_len, dtype=np.float64)

    d0 = 1000
    lag1 = round((2.0 * 1.80 / SPEED_OF_SOUND_MS) * sr)
    lag2 = round((2.0 * 3.40 / SPEED_OF_SOUND_MS) * sr)

    rec_l[d0 : d0 + len(sweep)] += sweep
    rec_r[d0 : d0 + len(sweep)] += sweep

    # Wall 1 (left side: L leads R by 6 samples)
    rec_l[d0 + lag1 : d0 + lag1 + len(sweep)] += 0.25 * sweep
    rec_r[d0 + lag1 + 6 : d0 + lag1 + 6 + len(sweep)] += 0.25 * sweep

    # Wall 2 (right side: R leads L by 5 samples)
    rec_l[d0 + lag2 + 5 : d0 + lag2 + 5 + len(sweep)] += 0.16 * sweep
    rec_r[d0 + lag2 : d0 + lag2 + len(sweep)] += 0.16 * sweep

    rng = np.random.default_rng(42)
    rec_l += rng.normal(0.0, 1e-4, size=total_len)
    rec_r += rng.normal(0.0, 1e-4, size=total_len)

    rir_l = deconvolve_rir(rec_l, inv, sample_rate=sr, f_lo=500.0, f_hi=14000.0)
    rir_r = deconvolve_rir(rec_r, inv, sample_rate=sr, f_lo=500.0, f_hi=14000.0)

    res = analyze_rir_pair(
        rir_l,
        rir_r,
        band="broadband",
        f_start_hz=500.0,
        f_end_hz=14000.0,
        audible=True,
        sample_rate=sr,
    )
    assert res.usable is True
    assert res.direct_snr_db > 30.0
    dists = [r.distance_m for r in res.reflectors]
    assert any(abs(d - 1.80) < 0.08 for d in dists), f"Missed 1.80m wall in {dists}"
    assert any(abs(d - 3.40) < 0.08 for d in dists), f"Missed 3.40m wall in {dists}"

    w1 = min(res.reflectors, key=lambda r: abs(r.distance_m - 1.80))
    w2 = min(res.reflectors, key=lambda r: abs(r.distance_m - 3.40))
    assert w1.side == "left"
    assert w2.side == "right"


def test_estimate_tdoa_us_sub_sample_sign() -> None:
    sr = 48000
    t = np.arange(512) / sr
    pulse = np.sin(2.0 * math.pi * 2500.0 * t) * np.hanning(512)
    # Delay L by 4 samples relative to R => sound arrives at R first => positive TDOA
    sig_r = pulse
    sig_l = np.roll(pulse, 4)
    tdoa = estimate_tdoa_us(sig_l, sig_r, sample_rate=sr)
    expected = (4.0 / sr) * 1e6
    assert abs(tdoa - expected) < 8.0


def test_rf_link_graph_and_multiband_attenuation() -> None:
    # Build two BLE anchors that co-vary strongly with wifi:chain_diff
    wifi_recs = []
    ble_recs = []
    for i in range(16):
        ts = i * 500_000_000
        wave = 4.0 * math.sin(i * 0.7)
        wifi_recs.append(
            {
                "ts_mono_ns": ts,
                "data": {"chain_diff_dbm": -6.0 + wave, "beacon_signal_avg_dbm": -42.0},
            }
        )
        ble_recs.append({"ts_mono_ns": ts, "data": {"addr_hash": "ble_corridor", "rssi_dbm": -55.0 + wave}})
        ble_recs.append({"ts_mono_ns": ts, "data": {"addr_hash": "ble_calm", "rssi_dbm": -72.0}})

    scan_recs = [
        {
            "ts_mono_ns": 0,
            "data": {
                "aps": [
                    {"bssid_hash": "bssid_own", "signal_dbm": -41.0, "associated": True},
                    {"bssid_hash": "bssid_neigh", "signal_dbm": -65.0, "associated": False},
                ]
            },
        }
    ]
    bufs = {"wifi_link": wifi_recs, "ble_adv": ble_recs, "wifi_scan": scan_recs}

    lg = build_rf_link_graph(bufs, bin_s=0.5, min_ble_packets=4)
    assert lg.tracked_links >= 2
    assert any(
        {e.source, e.target} == {"wifi:chain_diff", "ble_corridor"} and e.correlation > 0.9
        for e in lg.edges
    )

    mb = analyze_multiband_attenuation(bufs)
    assert mb["inter_unit_isolation_db"] == 24.0
    assert mb["wifi_wall_regimes"]["same_room_los"] == 1
    assert mb["wifi_wall_regimes"]["single_wall_nlos"] == 1


def test_ping_parser_and_lan_link_classifier() -> None:
    sample = (
        "64 bytes from 192.0.2.1: icmp_seq=1 ttl=64 time=1.37 ms\n"
        "64 bytes from 192.0.2.1: icmp_seq=2 ttl=64 time=3.65 ms\n"
        "Reply from 192.0.2.2: bytes=16 time<1ms TTL=64\n"
    )
    rtts = parse_ping_rtts(sample)
    assert rtts == [1.37, 3.65, 1.0]
    assert classify_lan_link(is_gateway=True, min_ms=1.4, p95_ms=7.0, jitter_ms=2.0) == "gateway"
    assert classify_lan_link(is_gateway=False, min_ms=0.6, p95_ms=1.2, jitter_ms=0.3) == "wired_ethernet"
    assert classify_lan_link(is_gateway=False, min_ms=3.2, p95_ms=8.5, jitter_ms=1.9) == "active_wifi"
    assert classify_lan_link(is_gateway=False, min_ms=4.0, p95_ms=48.0, jitter_ms=15.0) == "powersave_wifi"
