"""Unit tests for Linux iw and hwmon parsers using anonymized fixtures."""

from __future__ import annotations

from pathlib import Path

from shimmersense.collectors.linux_thermal import read_hwmon_snapshot
from shimmersense.collectors.linux_wifi import (
    parse_iw_info,
    parse_iw_scan_dump,
    parse_iw_station_dump,
    parse_iw_survey_dump,
)

SAMPLE_IW_INFO = """\
Interface wlan0
\tifindex 4
\twdev 0x1
\taddr 02:00:00:00:00:01
\tssid LabTestNet
\ttype managed
\tchannel 44 (5220 MHz), width: 80 MHz, center1: 5210 MHz
\ttxpower 13.00 dBm
"""

SAMPLE_IW_STATION = """\
Station 02:00:00:00:00:aa (on wlan0)
\tinactive time:\t19 ms
\trx bytes:\t1183975554
\trx packets:\t2007861
\ttx bytes:\t595501739
\ttx packets:\t772478
\ttx retries:\t12
\ttx failed:\t149
\tbeacon loss:\t0
\t\tbeacon rx:\t436673
\trx drop misc:\t3
\tsignal:  \t-56 [-65, -57] dBm
\tsignal avg:\t-49 dBm
\tbeacon signal avg:\t-44 dBm
\ttx bitrate:\t960.7 MBit/s 80MHz HE-MCS 9 HE-NSS 2 HE-GI 0 HE-DCM 0
\ttx duration:\t0 us
\trx bitrate:\t1200.9 MBit/s 80MHz HE-MCS 11 HE-NSS 2 HE-GI 0 HE-DCM 0
\trx duration:\t297511480 us
\tlast ack signal:-55 dBm
\tavg ack signal:\t-54 dBm
\tDTIM period:\t2
\tbeacon interval:100
\tconnected time:\t46028 seconds
\tcurrent time:\t1796543496396 ms
"""

SAMPLE_IW_SURVEY = """\
Survey data from wlan0
\tfrequency:\t\t\t2412 MHz
\tnoise:\t\t\t\t-96 dBm
\tchannel active time:\t\t50 ms
\tchannel busy time:\t\t25 ms
Survey data from wlan0
\tfrequency:\t\t\t5220 MHz [in use]
\tnoise:\t\t\t\t-95 dBm
\tchannel active time:\t\t200 ms
\tchannel busy time:\t\t40 ms
"""

SAMPLE_IW_SCAN = """\
BSS 02:00:00:00:00:aa(on wlan0) -- associated
\tfreq: 5220.0
\tsignal: -44.00 dBm
\tlast seen: 32 ms ago
\tSSID: LabTestNet
BSS 02:00:00:00:00:bb(on wlan0)
\tfreq: 2437.0
\tsignal: -71.00 dBm
\tlast seen: 1420 ms ago
\tSSID: NeighborNet
"""


def test_parse_iw_info() -> None:
    parsed = parse_iw_info(SAMPLE_IW_INFO)
    assert parsed["interface"] == "wlan0"
    assert parsed["ssid"] == "LabTestNet"
    assert parsed["channel"] == 44
    assert parsed["freq_mhz"] == 5220
    assert parsed["channel_width_mhz"] == 80
    assert parsed["tx_power_dbm"] == 13.0


def test_parse_iw_station_dump_mimo_and_phy() -> None:
    parsed = parse_iw_station_dump(SAMPLE_IW_STATION)
    assert parsed is not None
    assert parsed["bssid"] == "02:00:00:00:00:aa"
    assert parsed["signal_dbm"] == -56
    assert parsed["chain_rssi_dbm"] == [-65, -57]
    assert parsed["chain_diff_dbm"] == -8
    assert parsed["signal_avg_dbm"] == -49
    assert parsed["beacon_signal_avg_dbm"] == -44
    assert parsed["last_ack_signal_dbm"] == -55
    assert parsed["avg_ack_signal_dbm"] == -54
    assert parsed["ack_minus_beacon_dbm"] == -11
    assert parsed["tx_bitrate_mbps"] == 960.7
    assert parsed["tx_phy_mode"] == "HE"
    assert parsed["tx_mcs"] == 9
    assert parsed["tx_nss"] == 2
    assert parsed["rx_bitrate_mbps"] == 1200.9
    assert parsed["rx_mcs"] == 11
    assert parsed["rx_duration_us"] == 297511480
    assert parsed["tx_retries"] == 12
    assert parsed["beacon_rx"] == 436673


def test_parse_iw_survey_dump() -> None:
    chs = parse_iw_survey_dump(SAMPLE_IW_SURVEY)
    assert len(chs) == 2
    assert chs[0]["freq_mhz"] == 2412
    assert chs[0]["busy_ratio"] == 0.5
    assert chs[1]["freq_mhz"] == 5220
    assert chs[1]["in_use"] is True
    assert chs[1]["busy_ratio"] == 0.2


def test_parse_iw_scan_dump() -> None:
    aps = parse_iw_scan_dump(SAMPLE_IW_SCAN)
    assert len(aps) == 2
    assert aps[0]["associated"] is True
    assert aps[0]["freq_mhz"] == 5220
    assert aps[0]["signal_dbm"] == -44.0
    assert aps[1]["associated"] is False
    assert aps[1]["last_seen_ms"] == 1420


def test_read_hwmon_snapshot(tmp_path: Path) -> None:
    wifi_dir = tmp_path / "hwmon0"
    wifi_dir.mkdir()
    (wifi_dir / "name").write_text("ath11k_hwmon\n", encoding="utf-8")
    (wifi_dir / "temp1_input").write_text("49500\n", encoding="utf-8")

    cpu_dir = tmp_path / "hwmon1"
    cpu_dir.mkdir()
    (cpu_dir / "name").write_text("thinkpad\n", encoding="utf-8")
    (cpu_dir / "temp1_input").write_text("42000\n", encoding="utf-8")
    (cpu_dir / "temp1_label").write_text("CPU\n", encoding="utf-8")
    (cpu_dir / "fan1_input").write_text("2100\n", encoding="utf-8")

    snap = read_hwmon_snapshot(tmp_path)
    assert snap["ath11k_hwmon.temp1_c"] == 49.5
    assert snap["wifi_chip_temp_c"] == 49.5
    assert snap["thinkpad.cpu_c"] == 42.0
    assert snap["thinkpad.fan1_rpm"] == 2100
