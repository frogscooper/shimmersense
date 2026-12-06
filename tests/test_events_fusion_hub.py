"""Tests for physical/phone features, discrete event detectors, cross-modal miner,
multi-device fusion/ablations, and the live HTTP/SSE EnvironmentalHubEngine.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
import urllib.request
from pathlib import Path

from shimmersense.events import (
    detect_barometer_pulses,
    detect_imu_impulses,
    detect_light_steps,
    evaluate_discrete_events,
    goertzel_power,
    mine_cross_modal_rf_transitions,
)
from shimmersense.features import (
    extract_barometer_window_features,
    extract_cellular_window_features,
    extract_gnss_window_features,
    extract_imu_window_features,
    extract_light_window_features,
    extract_magnetometer_window_features,
)
from shimmersense.fusion import (
    align_multi_device_sessions,
    estimate_sync_clock_offset_ns,
    run_multi_device_ablation,
)
from shimmersense.hub import EnvironmentalHubEngine, LocalHubServer, post_records_to_hub
from shimmersense.schema import (
    DeviceInfo,
    JsonlStreamWriter,
    PrivacyInfo,
    SampleRecord,
    SessionManifest,
)


def test_barometer_door_pulse_detection_and_event_metrics() -> None:
    # 15 seconds at 5 Hz with two sharp door pulses at t=6.0s (+0.18 hPa) and t=12.0s (-0.15 hPa)
    recs = []
    for i in range(75):
        t_s = i * 0.2
        p = 1013.25
        if abs(t_s - 6.0) < 0.05:
            p += 0.18
        elif abs(t_s - 6.2) < 0.05:
            p += 0.10
        if abs(t_s - 12.0) < 0.05:
            p -= 0.15
        recs.append({"ts_mono_ns": int(t_s * 1e9), "ts_wall_ns": int(t_s * 1e9), "data": {"pressure_hpa": p}})

    events = detect_barometer_pulses(recs, threshold_hpa=0.06, min_separation_s=3.0)
    assert len(events) == 2
    assert events[0].polarity == 1
    assert events[1].polarity == -1

    metrics = evaluate_discrete_events(
        [6_000_000_000, 12_000_000_000],
        events,
        event_type="barometer_pulse",
        tolerance_s=1.0,
    )
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.f1 == 1.0
    assert metrics.median_latency_ms == 0.0

    feats = extract_barometer_window_features(recs, window_s=15.0)
    assert feats["baro_pulse_count"] == 2.0
    assert feats["baro_residual_peak_hpa"] >= 0.15


def test_light_imu_magnetometer_gnss_cellular_features_and_cross_modal_miner() -> None:
    # Light step: dark -> bright light switch at t=5s
    light_recs = [
        {"ts_mono_ns": i * 500_000_000, "ts_wall_ns": 0, "data": {"lux": 10.0 if i < 10 else 320.0, "color_temp_k": 4000.0}}
        for i in range(20)
    ]
    light_evs = detect_light_steps(light_recs)
    assert len(light_evs) == 1
    assert light_evs[0].event_type == "light_toggle"
    lf = extract_light_window_features(light_recs)
    assert lf["light_step_count"] == 1.0
    assert lf["light_cct_mean_k"] == 4000.0

    # Resting IMU with 50 Hz sampling + sharp footstep/slam at sample 100
    imu_recs = []
    for i in range(200):
        az = 9.81 + (0.6 if i == 100 else 0.005 * math.sin(2 * math.pi * 10.0 * (i / 50.0)))
        imu_recs.append(
            {"ts_mono_ns": int(i * 20_000_000), "ts_wall_ns": 0, "data": {"ax": 0.0, "ay": 0.0, "az": az, "gx": 0.0, "gy": 0.0, "gz": 0.01}}
        )
    imu_evs = detect_imu_impulses(imu_recs)
    assert len(imu_evs) == 1
    imuf = extract_imu_window_features(imu_recs, window_s=4.0)
    assert imuf["imu_impulse_count"] == 1.0
    assert imuf["imu_accel_vib_peak"] > 0.5

    # Magnetometer with 60 Hz hum at 200 Hz sample rate
    fs = 200.0
    mag_recs = [
        {
            "ts_mono_ns": int(i * (1e9 / fs)),
            "data": {"mx": 20.0, "my": 30.0, "mz": 40.0 + 1.5 * math.sin(2 * math.pi * 60.0 * (i / fs))},
        }
        for i in range(200)
    ]
    mf = extract_magnetometer_window_features(mag_recs, window_s=1.0)
    assert mf["mag_hum_60hz_power"] > mf["mag_hum_50hz_power"] * 5.0
    assert goertzel_power([math.sin(2 * math.pi * 60 * i / 200) for i in range(200)], 200.0, 60.0) > 0.2

    # GNSS sky-shadowing & cellular
    gnss_recs = [
        {
            "ts_mono_ns": 0,
            "data": {
                "satellites": [
                    {"cn0_dbhz": 38.0, "elevation_deg": 70.0, "multipath": 0},
                    {"cn0_dbhz": 22.0, "elevation_deg": 18.0, "multipath": 1},
                ]
            },
        }
    ]
    gf = extract_gnss_window_features(gnss_recs)
    assert gf["gnss_sky_shadow_delta_db"] == 16.0
    assert gf["gnss_multipath_ratio"] == 0.5

    cf = extract_cellular_window_features([{"ts_mono_ns": 0, "data": {"rsrp_dbm": -98, "rsrq_db": -10, "rssnr_db": 12, "neighbor_count": 4}}])
    assert cf["cell_rsrp_mean_dbm"] == -98.0

    # Cross-modal self-supervision miner aligns light toggle (t=5.0s) with Wi-Fi step change
    wifi_recs = [
        {
            "ts_mono_ns": i * 250_000_000,
            "data": {
                "signal_dbm": -45 if i < 20 else -50,
                "chain_diff_dbm": -6 if i < 20 else -2,
                "beacon_signal_avg_dbm": -44 if i < 20 else -49,
            },
        }
        for i in range(40)
    ]
    mined = mine_cross_modal_rf_transitions(light_evs, wifi_recs, pre_window_s=3.0, post_window_s=3.0)
    assert len(mined) == 1
    assert mined[0]["rf_shifts"]["delta_chain_diff_dbm"] == 4.0


def _write_synthetic_device_session(
    root: Path,
    *,
    session_id: str,
    day: str,
    device_id: str,
    wall_base_ns: int,
    clock_skew_ns: int = 0,
) -> Path:
    sdir = root / session_id
    streams: dict[str, object] = {}

    # 30s session: first 15s empty, next 15s walking_los
    with JsonlStreamWriter(sdir / "streams" / "marker.jsonl", modality="marker") as mw:
        mw.write(SampleRecord(wall_base_ns + clock_skew_ns, 0, device_id, "marker", 1, {"event": "session_start", "label": "empty"}))
        mw.write(SampleRecord(wall_base_ns + clock_skew_ns + 5_000_000_000, 5_000_000_000, device_id, "marker", 2, {"event": "sync_ping", "nonce": "n1"}))
        mw.write(SampleRecord(wall_base_ns + clock_skew_ns + 15_000_000_000, 15_000_000_000, device_id, "marker", 3, {"event": "state_change", "label": "walking_los"}))
        streams["marker"] = mw.to_stream_info("streams/marker.jsonl")

    with JsonlStreamWriter(sdir / "streams" / "wifi_link.jsonl", modality="wifi_link", configured_hz=2.0) as ww:
        for i in range(60):
            t_ns = i * 500_000_000
            walking = t_ns >= 15_000_000_000
            cd = (-6 + (4 if i % 2 == 0 else -4)) if walking else -6
            ww.write(
                SampleRecord(
                    wall_base_ns + clock_skew_ns + t_ns,
                    t_ns,
                    device_id,
                    "wifi_link",
                    i + 1,
                    {
                        "signal_dbm": -45 if not walking else (-45 + (5 if i % 2 else -5)),
                        "chain0_rssi_dbm": -50 + (cd + 6),
                        "chain1_rssi_dbm": -44,
                        "chain_diff_dbm": cd,
                        "beacon_signal_avg_dbm": -44,
                    },
                )
            )
        streams["wifi_link"] = ww.to_stream_info("streams/wifi_link.jsonl")

    manifest = SessionManifest(
        session_id=session_id,
        day=day,
        created_utc=f"{day}T00:00:00.000+00:00",
        ended_utc=f"{day}T00:00:30.000+00:00",
        duration_s=30.0,
        device=DeviceInfo(device_id=device_id, platform="linux", os_release="test", python_version="3.12"),
        streams=streams,  # type: ignore[arg-type]
        privacy=PrivacyInfo(identifiers_hashed=True, salt_fingerprint="abcd1234"),
    )
    manifest.save(sdir / "manifest.json")
    return sdir


def test_multi_device_sync_alignment_and_day_held_out_ablation(tmp_path: Path) -> None:
    fused_all = []
    for idx, day in enumerate(("2026-12-06", "2026-12-07")):
        base_wall = 1_796_500_000_000_000_000 + idx * 86_400_000_000_000
        d1 = _write_synthetic_device_session(tmp_path, session_id=f"{day}_laptop", day=day, device_id="laptop", wall_base_ns=base_wall, clock_skew_ns=0)
        d2 = _write_synthetic_device_session(tmp_path, session_id=f"{day}_phone", day=day, device_id="phone", wall_base_ns=base_wall, clock_skew_ns=2_000_000_000)

        m1 = [json.loads(line) for line in (d1 / "streams/marker.jsonl").read_text().splitlines()]
        m2 = [json.loads(line) for line in (d2 / "streams/marker.jsonl").read_text().splitlines()]
        assert estimate_sync_clock_offset_ns(m1, m2) == 2_000_000_000

        fused = align_multi_device_sessions([d1, d2], group_session_id=f"fused_{day}", window_s=5.0, step_s=2.5)
        assert fused
        assert any(w.features.get("laptop__present") == 1.0 and w.features.get("phone__present") == 1.0 for w in fused)
        fused_all.extend(fused)

    ablation = run_multi_device_ablation(fused_all, split_mode="day")
    by_name = {r.feature_set: r for r in ablation}
    assert "all_devices_fused" in by_name
    assert "device_only:laptop" in by_name
    assert "without_device:phone" in by_name
    assert by_name["all_devices_fused"].accuracy == 1.0


def test_hub_http_ingest_fusion_event_detection_and_dropout() -> None:
    async def _run() -> None:
        engine = EnvironmentalHubEngine(baseline_s=0.15, window_s=2.0, device_timeout_s=5.0)
        server = LocalHubServer(engine, host="127.0.0.1", port=0)
        await server.start()
        base_url = f"http://127.0.0.1:{server.bound_port}"
        try:
            # 1. Ingest calm baseline from laptop + phone
            t0 = time.monotonic_ns()
            calm_batch = [
                {
                    "device_id": "laptop",
                    "modality": "wifi_link",
                    "ts_mono_ns": t0 + i * 20_000_000,
                    "data": {"signal_dbm": -45, "chain0_rssi_dbm": -50, "chain1_rssi_dbm": -44, "chain_diff_dbm": -6, "beacon_signal_avg_dbm": -44},
                }
                for i in range(5)
            ]
            accepted = await asyncio.to_thread(post_records_to_hub, base_url, calm_batch)
            assert accepted == 5

            await asyncio.sleep(0.2)
            # Trigger baseline lock
            snap1 = engine.snapshot()
            assert snap1["devices"][0]["calibrated"] is True

            # 2. Ingest strong perturbation + barometer door pulse from a second device ("phone")
            t1 = time.monotonic_ns()
            motion_batch = [
                {
                    "device_id": "laptop",
                    "modality": "wifi_link",
                    "ts_mono_ns": t1 + i * 20_000_000,
                    "data": {"signal_dbm": -55, "chain0_rssi_dbm": -46, "chain1_rssi_dbm": -54, "chain_diff_dbm": 8, "beacon_signal_avg_dbm": -52},
                }
                for i in range(5)
            ] + [
                {
                    "device_id": "phone",
                    "modality": "barometer",
                    "ts_mono_ns": t1 + i * 400_000_000,
                    "data": {"pressure_hpa": 1013.25 + (0.20 if i == 6 else 0.0)},
                }
                for i in range(10)
            ]
            await asyncio.to_thread(post_records_to_hub, base_url, motion_batch)

            def _get_json(path: str) -> dict:
                with urllib.request.urlopen(base_url + path, timeout=3.0) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            state = await asyncio.to_thread(_get_json, "/api/state")
            assert state["fused_state"] == "ACTIVE_MOTION"
            assert state["online_device_count"] == 2
            assert any(e["event_type"] == "barometer_pulse" for e in state["recent_events"])

            # Verify dashboard HTML serves cleanly
            def _get_html() -> str:
                with urllib.request.urlopen(base_url + "/", timeout=3.0) as resp:
                    return resp.read().decode("utf-8")

            html = await asyncio.to_thread(_get_html)
            assert "Shimmersense Hub" in html
        finally:
            await server.stop()

    asyncio.run(_run())
