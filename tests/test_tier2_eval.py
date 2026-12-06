"""Unit tests for Tier 2 features, spot fingerprinting, RF profiling, and leakage-free CV."""

from __future__ import annotations

from shimmersense.evaluate import evaluate_grouped_cv
from shimmersense.features import (
    WindowSample,
    build_room_baseline,
    extract_ble_window_features,
    extract_wifi_window_features,
)
from shimmersense.tier2 import (
    SpotFingerprint,
    build_rf_profile_from_buffers,
    match_spot_fingerprint,
    score_window_disturbance,
)


def test_wifi_mimo_features_separate_common_mode_vs_differential() -> None:
    # Common-mode AP Tx-power drop (-10 dB on BOTH chains simultaneously):
    # scalar signal_std is high (~5 dB), but chain_diff_std is 0.0 and chain_corr is +1.0!
    recs = []
    for idx in range(10):
        shift = -10 if idx >= 5 else 0
        recs.append(
            {
                "ts_mono_ns": idx * 100_000_000,
                "data": {
                    "signal_dbm": -45 + shift,
                    "chain0_rssi_dbm": -50 + shift,
                    "chain1_rssi_dbm": -44 + shift,
                    "chain_diff_dbm": -6,
                    "beacon_signal_avg_dbm": -44,
                    "last_ack_signal_dbm": -54,
                    "rx_packets": 100 + idx * 10,
                    "tx_packets": 50 + idx * 2,
                },
            }
        )
    feats = extract_wifi_window_features(recs, window_s=1.0)
    assert feats["wifi_signal_std"] == 5.0
    assert feats["wifi_chain_diff_std"] == 0.0
    assert feats["wifi_chain_corr"] == 1.0
    assert feats["wifi_rx_pps"] == 90.0


def test_ble_anchor_discovery_and_path_crossing_perturbation() -> None:
    base_ble = [
        {"ts_mono_ns": i * 500_000_000, "data": {"addr_hash": "ble_desk", "rssi_dbm": -50, "manufacturer_ids": [6]}}
        for i in range(6)
    ] + [
        {"ts_mono_ns": i * 500_000_000, "data": {"addr_hash": "ble_door", "rssi_dbm": -65, "manufacturer_ids": []}}
        for i in range(6)
    ]
    baseline = build_room_baseline([], base_ble, duration_s=3.0)
    assert "ble_desk" in baseline.ble_anchors
    assert "ble_door" in baseline.ble_anchors

    # Simulate person crossing the ble_door path (-65 -> -75 dBm) while ble_desk stays calm
    win_ble = [
        {"ts_mono_ns": 5_000_000_000, "data": {"addr_hash": "ble_desk", "rssi_dbm": -50}},
        {"ts_mono_ns": 5_500_000_000, "data": {"addr_hash": "ble_door", "rssi_dbm": -75}},
        {"ts_mono_ns": 6_000_000_000, "data": {"addr_hash": "ble_door", "rssi_dbm": -76}},
    ]
    bf, disturbed = extract_ble_window_features(win_ble, window_s=2.0, anchors=baseline.ble_anchors)
    assert bf["ble_perturbed_anchors"] == 1.0
    assert disturbed[0]["addr_hash"] == "ble_door"
    assert disturbed[0]["shift_db"] < -9.0

    score = score_window_disturbance({}, bf, disturbed)
    assert score["state"] == "ACTIVE_MOTION"
    assert "ble_mesh" in score["active_sources"]


def test_spot_fingerprint_matching_prefers_true_spot() -> None:
    desk = SpotFingerprint(
        spot="desk_center",
        day="2026-12-06",
        created_utc="2026-12-06T00:00:00Z",
        device_id="dev",
        salt_fingerprint="abcd1234",
        duration_s=10.0,
        wifi_mimo={"wifi_chain0_mean": -52.0, "wifi_chain1_mean": -45.0, "wifi_chain_diff_mean": -7.0},
        wifi_aps={"bssid_a": -42.0, "bssid_b": -68.0},
        ble_anchors={"ble_1": -44.0, "ble_2": -52.0, "ble_3": -78.0},
    )
    window = SpotFingerprint(
        spot="window_sill",
        day="2026-12-06",
        created_utc="2026-12-06T00:05:00Z",
        device_id="dev",
        salt_fingerprint="abcd1234",
        duration_s=10.0,
        wifi_mimo={"wifi_chain0_mean": -64.0, "wifi_chain1_mean": -62.0, "wifi_chain_diff_mean": -2.0},
        wifi_aps={"bssid_a": -60.0, "bssid_b": -55.0},
        ble_anchors={"ble_1": -72.0, "ble_2": -76.0, "ble_3": -58.0},
    )
    query = SpotFingerprint(
        spot="__query__",
        day="2026-12-07",
        created_utc="2026-12-07T00:00:00Z",
        device_id="dev",
        salt_fingerprint="abcd1234",
        duration_s=10.0,
        wifi_mimo={"wifi_chain0_mean": -53.0, "wifi_chain1_mean": -46.0, "wifi_chain_diff_mean": -7.0},
        wifi_aps={"bssid_a": -43.0, "bssid_b": -67.0},
        ble_anchors={"ble_1": -45.0, "ble_2": -53.0, "ble_3": -77.0},
    )
    ranked = match_spot_fingerprint(query, [desk, window])
    assert ranked[0].spot == "desk_center"
    assert ranked[0].composite_distance < ranked[1].composite_distance


def test_rf_profile_flags_common_mode_power_switching() -> None:
    bufs = {
        "wifi_link": [
            {
                "ts_mono_ns": i * 100_000_000,
                "data": {
                    "freq_mhz": 5220,
                    "channel": 44,
                    "channel_width_mhz": 80,
                    "signal_dbm": -42 if i % 2 == 0 else -54,
                    "chain0_rssi_dbm": -48 if i % 2 == 0 else -60,
                    "chain1_rssi_dbm": -42 if i % 2 == 0 else -54,
                    "chain_diff_dbm": -6,
                },
            }
            for i in range(10)
        ],
        "ble_adv": [],
    }
    prof = build_rf_profile_from_buffers(bufs, duration_s=1.0, device_id="dev", salt_fingerprint="abcd1234")
    assert "power_switching_note" in prof.wifi_link


def test_grouped_day_and_session_cv_prevents_leakage() -> None:
    windows: list[WindowSample] = []
    # Two separate days, two sessions per day, two separable classes
    for day_idx, day in enumerate(("2026-12-06", "2026-12-07")):
        for sess_idx in range(2):
            sid = f"{day}_s{sess_idx}"
            for i in range(6):
                lbl = "empty" if i < 3 else "walking_los"
                feats = {
                    "wifi_chain_diff_std": (0.4 + 0.05 * i) if lbl == "empty" else (3.5 + 0.1 * i),
                    "ble_max_zscore": (0.6 + 0.1 * day_idx) if lbl == "empty" else (4.2 + 0.2 * day_idx),
                }
                windows.append(
                    WindowSample(
                        session_id=sid,
                        day=day,
                        device_id="dev",
                        window_index=i,
                        start_mono_ns=i * 1_000_000_000,
                        end_mono_ns=(i + 1) * 1_000_000_000,
                        label=lbl,
                        features=feats,
                    )
                )

    res_sess = evaluate_grouped_cv(windows, split_mode="session", feature_set="all_combined")
    res_day = evaluate_grouped_cv(windows, split_mode="day", feature_set="all_combined")
    assert res_sess is not None and res_sess.accuracy == 1.0 and res_sess.beats_majority
    assert res_day is not None and res_day.accuracy == 1.0 and res_day.folds_evaluated == 2
