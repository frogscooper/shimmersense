"""Unit tests for 3D RF trilateration, path-loss shells, voxel fields, and HTML rendering."""

from __future__ import annotations

import math

from shimmersense.spatial3d import (
    PositionedScan,
    barometer_delta_z_m,
    build_rf_voxel_field,
    build_spatial3d_scene,
    estimate_radial_distance_m,
    render_spatial3d_html,
    trilaterate_3d,
)
from shimmersense.tier2 import SpotFingerprint, match_spot_fingerprint


def test_trilaterate_3d_recovers_exact_coordinates_from_non_coplanar_anchors() -> None:
    true_pos = (1.8, 2.4, 1.6)
    anchors = [
        (0.0, 0.0, 0.8),
        (3.5, 0.2, 0.9),
        (0.4, 3.8, 1.1),
        (3.2, 3.6, 2.2),
    ]
    dists = [
        math.sqrt((true_pos[0] - a[0]) ** 2 + (true_pos[1] - a[1]) ** 2 + (true_pos[2] - a[2]) ** 2)
        for a in anchors
    ]
    solved = trilaterate_3d(anchors, dists)
    assert solved is not None
    (x, y, z), rms = solved
    assert rms < 0.01
    assert abs(x - true_pos[0]) < 0.02
    assert abs(y - true_pos[1]) < 0.02
    assert abs(z - true_pos[2]) < 0.02


def test_barometer_delta_z_and_radial_distance_uncertainty() -> None:
    # 0.35 hPa drop -> roughly +2.95 m higher (about 1 floor up)
    dz = barometer_delta_z_m(1012.90, 1013.25)
    assert 2.5 < dz < 3.4

    close = estimate_radial_distance_m(-42.0, kind="wifi_associated")
    far = estimate_radial_distance_m(-78.0, kind="wifi_ap")
    assert close.min_m < close.distance_m < close.max_m
    assert far.distance_m > close.distance_m * 4.0


def test_build_spatial3d_scene_single_vs_multi_spot_and_html_render() -> None:
    s1 = PositionedScan(
        spot="desk",
        position_xyz=(0.0, 0.0, 0.85),
        day="2026-12-06",
        created_utc="2026-12-06T00:00:00Z",
        device_id="laptop",
        duration_s=10.0,
        wifi_mimo={"wifi_chain0_mean": -51.5, "wifi_chain1_mean": -44.8, "wifi_chain_diff_mean": -6.7, "wifi_beacon_mean": -41.0},
        wifi_aps={"bssid_main": {"rssi_dbm": -42.0, "freq_mhz": 5220, "associated": True, "samples": 5}},
        ble_emitters={"ble_a": {"rssi_dbm": -50.0, "vendor": "Microsoft", "samples": 10}},
    )
    single_scene = build_spatial3d_scene([s1])
    assert single_scene["mode"] == "single_node_radial_shells"
    assert single_scene["bearing_measured"] is False
    html = render_spatial3d_html(single_scene)
    assert "RADIAL SHELLS (1 NODE)" in html
    assert "bssid_main" in html

    # Multi-spot (>=3 distinct receiver positions) unlocks true 3D trilateration + voxels
    s2 = PositionedScan(
        spot="window",
        position_xyz=(3.2, 0.0, 0.90),
        day="2026-12-06",
        created_utc="2026-12-06T00:05:00Z",
        device_id="laptop",
        duration_s=10.0,
        wifi_mimo={"wifi_beacon_mean": -52.0},
        wifi_aps={"bssid_main": {"rssi_dbm": -52.0, "freq_mhz": 5220, "associated": True, "samples": 5}},
        ble_emitters={"ble_a": {"rssi_dbm": -62.0, "vendor": "Microsoft", "samples": 10}},
    )
    s3 = PositionedScan(
        spot="door",
        position_xyz=(1.4, 3.5, 1.15),
        day="2026-12-06",
        created_utc="2026-12-06T00:10:00Z",
        device_id="laptop",
        duration_s=10.0,
        wifi_mimo={"wifi_beacon_mean": -56.0},
        wifi_aps={"bssid_main": {"rssi_dbm": -56.0, "freq_mhz": 5220, "associated": True, "samples": 5}},
        ble_emitters={"ble_a": {"rssi_dbm": -68.0, "vendor": "Microsoft", "samples": 10}},
    )
    tri_scene = build_spatial3d_scene([s1, s2, s3])
    assert tri_scene["mode"] == "trilaterated_3d"
    assert tri_scene["bearing_measured"] is True
    assert len(tri_scene["emitters"]) == 2
    assert all(e["position_mode"] == "trilaterated" for e in tri_scene["emitters"])
    assert len(tri_scene["voxels"]) == 5 * 5 * 3
    assert build_rf_voxel_field([s1, s2, s3])


def test_cross_hour_spot_matching_resilient_to_ble_rpa_rotation() -> None:
    ref = SpotFingerprint(
        spot="desk",
        day="2026-12-06",
        created_utc="2026-12-06T08:00:00Z",
        device_id="dev",
        salt_fingerprint="abcd1234",
        duration_s=10.0,
        wifi_mimo={"wifi_chain0_mean": -52.0, "wifi_chain1_mean": -45.0, "wifi_chain_diff_mean": -7.0},
        wifi_aps={"bssid_1": -42.0, "bssid_2": -67.0},
        ble_anchors={"ble_old_1": -46.0, "ble_old_2": -53.0, "ble_old_3": -64.0},
    )
    # 1 hour later: exact same desk, but all 3 BLE devices rotated their RPA MACs!
    query = SpotFingerprint(
        spot="__query__",
        day="2026-12-06",
        created_utc="2026-12-06T09:00:00Z",
        device_id="dev",
        salt_fingerprint="abcd1234",
        duration_s=10.0,
        wifi_mimo={"wifi_chain0_mean": -51.8, "wifi_chain1_mean": -44.8, "wifi_chain_diff_mean": -7.0},
        wifi_aps={"bssid_1": -41.5, "bssid_2": -66.5},
        ble_anchors={"ble_new_1": -47.0, "ble_new_2": -52.0, "ble_new_3": -63.0},
    )
    ranked = match_spot_fingerprint(query, [ref])
    assert ranked[0].spot == "desk"
    assert ranked[0].composite_distance < 2.0
