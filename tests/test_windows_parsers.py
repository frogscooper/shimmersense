"""Unit tests for Windows netsh fallback parser and wlanapi ctypes struct sizes."""

from __future__ import annotations

import ctypes

from shimmersense.collectors.windows_wifi import (
    WLAN_ASSOCIATION_ATTRIBUTES,
    WLAN_CONNECTION_ATTRIBUTES,
    WLAN_MAC_FRAME_STATISTICS,
    WLAN_PHY_FRAME_STATISTICS,
    WLAN_STATISTICS,
    channel_to_approx_freq_mhz,
    parse_netsh_wlan_interfaces,
)

SAMPLE_NETSH = """\
There is 1 interface on the system:

    Name                   : Wi-Fi
    Description            : Generic Wi-Fi 6E Adapter
    GUID                   : 11111111-2222-3333-4444-555555555555
    Physical address       : 02:00:00:00:00:02
    Interface type         : Primary
    State                  : connected
    SSID                   : LabTestNet
    AP BSSID               : 02:00:00:00:00:aa
    Band                   : 5 GHz
    Channel                : 44
    Network type           : Infrastructure
    Radio type             : 802.11ax
    Authentication         : WPA2-Personal
    Cipher                 : CCMP
    Connection mode        : Auto Connect
    Receive rate (Mbps)    : 1201
    Transmit rate (Mbps)   : 960.7
    Signal                 : 88%
    Profile                : LabTestNet
"""


def test_parse_netsh_wlan_interfaces() -> None:
    parsed = parse_netsh_wlan_interfaces(SAMPLE_NETSH)
    assert parsed is not None
    assert parsed["ssid"] == "LabTestNet"
    assert parsed["bssid"] == "02:00:00:00:00:aa"
    assert parsed["channel"] == 44
    assert parsed["freq_mhz"] == 5220
    assert parsed["rx_bitrate_mbps"] == 1201.0
    assert parsed["tx_bitrate_mbps"] == 960.7
    assert parsed["signal_quality_pct"] == 88
    assert parsed["radio_type"] == "802.11ax"


def test_channel_to_approx_freq() -> None:
    assert channel_to_approx_freq_mhz(1) == 2412
    assert channel_to_approx_freq_mhz(6) == 2437
    assert channel_to_approx_freq_mhz(44) == 5220
    assert channel_to_approx_freq_mhz(149) == 5745


def test_wlanapi_struct_sizes_sanity() -> None:
    # Verify key Win32 wlanapi structs have expected minimum sizes and alignment
    assert ctypes.sizeof(WLAN_MAC_FRAME_STATISTICS) == 12 * 8
    assert ctypes.sizeof(WLAN_PHY_FRAME_STATISTICS) == 18 * 8
    assert WLAN_STATISTICS.PhyCounters.offset >= 3 * 8 + 2 * (12 * 8) + 4
    assert ctypes.sizeof(WLAN_ASSOCIATION_ATTRIBUTES) >= 36 + 4 + 6 + 20
    assert ctypes.sizeof(WLAN_CONNECTION_ATTRIBUTES) > ctypes.sizeof(WLAN_ASSOCIATION_ATTRIBUTES)
