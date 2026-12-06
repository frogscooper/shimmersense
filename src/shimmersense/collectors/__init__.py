"""Platform collector factory and registry."""

from __future__ import annotations

import platform
import socket
import sys

from shimmersense.collectors.base import BaseCollector, CapabilityProbeResult
from shimmersense.collectors.ble import BleAdvCollector
from shimmersense.collectors.linux_nl80211 import LinuxNl80211WifiCollector
from shimmersense.collectors.linux_thermal import LinuxThermalCollector
from shimmersense.collectors.linux_wifi import (
    LinuxWifiLinkCollector,
    LinuxWifiScanCacheCollector,
    LinuxWifiSurveyCollector,
    detect_linux_wifi_driver,
    detect_linux_wifi_interface,
)
from shimmersense.collectors.windows_wifi import WindowsWifiLinkCollector
from shimmersense.pinger import ActiveGatewayPingCollector
from shimmersense.privacy import IdentifierHasher
from shimmersense.schema import DeviceInfo


def default_device_id() -> str:
    if sys.platform.startswith("linux"):
        return "linux-laptop"
    if sys.platform == "win32":
        return "windows-desktop"
    return f"{sys.platform}-device"


def build_device_info(
    *,
    device_id: str,
    hasher: IdentifierHasher,
    wifi_interface: str | None = None,
    hardware_notes: str = "",
) -> DeviceInfo:
    iface = wifi_interface
    driver: str | None = None
    if sys.platform.startswith("linux"):
        iface = iface or detect_linux_wifi_interface()
        if iface:
            driver = detect_linux_wifi_driver(iface)

    ble_probe = BleAdvCollector(device_id=device_id, hasher=hasher).probe()
    return DeviceInfo(
        device_id=device_id,
        platform=sys.platform,
        os_release=platform.platform(),
        python_version=platform.python_version(),
        hostname_hash=hasher.hash_hostname(socket.gethostname()),
        wifi_interface=iface,
        wifi_driver=driver,
        bt_available=ble_probe.available,
        hardware_notes=hardware_notes,
    )


def build_platform_collectors(
    *,
    device_id: str,
    hasher: IdentifierHasher,
    wifi_interface: str | None = None,
    wifi_hz: float = 10.0,
    survey_hz: float = 1.0,
    scan_cache_hz: float = 0.2,
    thermal_hz: float = 1.0,
    enable_ble: bool = True,
    enable_scan_cache: bool = True,
    enable_active_ping: bool = False,
    ping_hz: float = 30.0,
    modalities: set[str] | None = None,
) -> list[BaseCollector]:
    """Instantiate all collectors supported on the current OS."""
    collectors: list[BaseCollector] = []

    if sys.platform.startswith("linux"):
        # Prefer zero-fork direct nl80211 netlink socket for high-rate polling (>=25 Hz);
        # falls back cleanly to `iw` subprocess collector if netlink is unavailable.
        wifi_col: BaseCollector = LinuxWifiLinkCollector(
            device_id=device_id,
            hasher=hasher,
            interface=wifi_interface,
            hz=wifi_hz,
        )
        if wifi_hz >= 25.0:
            nl_col = LinuxNl80211WifiCollector(
                device_id=device_id,
                hasher=hasher,
                interface=wifi_interface,
                hz=wifi_hz,
            )
            if nl_col.probe().available:
                wifi_col = nl_col
        collectors.append(wifi_col)
        collectors.append(
            LinuxWifiSurveyCollector(
                device_id=device_id,
                hasher=hasher,
                interface=wifi_interface,
                hz=survey_hz,
            )
        )
        if enable_scan_cache:
            collectors.append(
                LinuxWifiScanCacheCollector(
                    device_id=device_id,
                    hasher=hasher,
                    interface=wifi_interface,
                    hz=scan_cache_hz,
                )
            )
        collectors.append(
            LinuxThermalCollector(
                device_id=device_id,
                hasher=hasher,
                hz=thermal_hz,
            )
        )
    elif sys.platform == "win32":
        collectors.append(
            WindowsWifiLinkCollector(
                device_id=device_id,
                hasher=hasher,
                hz=wifi_hz,
            )
        )

    if enable_ble:
        collectors.append(
            BleAdvCollector(
                device_id=device_id,
                hasher=hasher,
            )
        )

    if enable_active_ping:
        collectors.append(
            ActiveGatewayPingCollector(
                device_id=device_id,
                hasher=hasher,
                hz=ping_hz,
            )
        )

    if modalities is not None:
        collectors = [c for c in collectors if c.modality in modalities]

    return collectors


__all__ = [
    "BaseCollector",
    "BleAdvCollector",
    "CapabilityProbeResult",
    "LinuxThermalCollector",
    "LinuxWifiLinkCollector",
    "LinuxWifiScanCacheCollector",
    "LinuxWifiSurveyCollector",
    "WindowsWifiLinkCollector",
    "build_device_info",
    "build_platform_collectors",
    "default_device_id",
]
