"""Windows unprivileged Wi-Fi collector via `wlanapi.dll` (`ctypes`) + `netsh` fallback.

Designed for standard user accounts with no administrator rights:
- Uses `WlanQueryInterface` with `wlan_intf_opcode_rssi` (dBm, WLAN_READ_ACCESS).
- Queries `wlan_intf_opcode_channel_number`, `wlan_intf_opcode_current_connection`,
  and `wlan_intf_opcode_statistics` when permitted; records exact Win32 error codes
  and falls back cleanly to `netsh wlan show interfaces` if `current_connection`
  returns `ERROR_ACCESS_DENIED` (e.g., Windows precise location off).
- Never calls `WlanScan` on the primary clock.
"""

from __future__ import annotations

import ctypes
import re
import subprocess
import sys
from ctypes import wintypes
from typing import Any

from shimmersense.collectors.base import CapabilityProbeResult, PollingCollector
from shimmersense.privacy import IdentifierHasher

# WLAN_INTF_OPCODE values from Microsoft wlanapi.h
WLAN_INTF_OPCODE_CURRENT_CONNECTION = 7
WLAN_INTF_OPCODE_CHANNEL_NUMBER = 8
WLAN_INTF_OPCODE_STATISTICS = 0x10000101
WLAN_INTF_OPCODE_RSSI = 0x10000102

WLAN_INTERFACE_STATE_CONNECTED = 1

ERROR_SUCCESS = 0
ERROR_ACCESS_DENIED = 5
ERROR_NOT_SUPPORTED = 50

DOT11_PHY_TYPE_NAMES: dict[int, str] = {
    0: "unknown",
    1: "fhss",
    2: "dsss",
    3: "irbaseband",
    4: "ofdm_a",
    5: "hrdsss_b",
    6: "erp_g",
    7: "ht_n",
    8: "vht_ac",
    9: "dmg",
    10: "he_ax",
    11: "eht_be",
}


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class WLAN_INTERFACE_INFO(ctypes.Structure):
    _fields_ = [
        ("InterfaceGuid", GUID),
        ("strInterfaceDescription", ctypes.c_wchar * 256),
        ("isState", ctypes.c_uint32),
    ]


class WLAN_INTERFACE_INFO_LIST(ctypes.Structure):
    _fields_ = [
        ("dwNumberOfItems", ctypes.c_uint32),
        ("dwIndex", ctypes.c_uint32),
        ("InterfaceInfo", WLAN_INTERFACE_INFO * 1),
    ]


class DOT11_SSID(ctypes.Structure):
    _fields_ = [
        ("uSSIDLength", ctypes.c_uint32),
        ("ucSSID", ctypes.c_ubyte * 32),
    ]


class WLAN_ASSOCIATION_ATTRIBUTES(ctypes.Structure):
    _fields_ = [
        ("dot11Ssid", DOT11_SSID),
        ("dot11BssType", ctypes.c_uint32),
        ("dot11Bssid", ctypes.c_ubyte * 6),
        ("dot11PhyType", ctypes.c_uint32),
        ("uDot11PhyIndex", ctypes.c_uint32),
        ("wlanSignalQuality", ctypes.c_uint32),
        ("ulRxRate", ctypes.c_uint32),
        ("ulTxRate", ctypes.c_uint32),
    ]


class WLAN_SECURITY_ATTRIBUTES(ctypes.Structure):
    _fields_ = [
        ("bSecurityEnabled", ctypes.c_int32),
        ("bOneXEnabled", ctypes.c_int32),
        ("dot11AuthAlgorithm", ctypes.c_uint32),
        ("dot11CipherAlgorithm", ctypes.c_uint32),
    ]


class WLAN_CONNECTION_ATTRIBUTES(ctypes.Structure):
    _fields_ = [
        ("isState", ctypes.c_uint32),
        ("wlanConnectionMode", ctypes.c_uint32),
        ("strProfileName", ctypes.c_wchar * 256),
        ("wlanAssociationAttributes", WLAN_ASSOCIATION_ATTRIBUTES),
        ("wlanSecurityAttributes", WLAN_SECURITY_ATTRIBUTES),
    ]


class WLAN_MAC_FRAME_STATISTICS(ctypes.Structure):
    _fields_ = [
        ("ullTransmittedFrameCount", ctypes.c_uint64),
        ("ullReceivedFrameCount", ctypes.c_uint64),
        ("ullWEPExcludedCount", ctypes.c_uint64),
        ("ullTKIPLocalMICFailures", ctypes.c_uint64),
        ("ullTKIPReplays", ctypes.c_uint64),
        ("ullTKIPICVErrorCount", ctypes.c_uint64),
        ("ullCCMPReplays", ctypes.c_uint64),
        ("ullCCMPDecryptErrors", ctypes.c_uint64),
        ("ullWEPUndecryptableCount", ctypes.c_uint64),
        ("ullWEPICVErrorCount", ctypes.c_uint64),
        ("ullDecryptSuccessCount", ctypes.c_uint64),
        ("ullDecryptFailureCount", ctypes.c_uint64),
    ]


class WLAN_PHY_FRAME_STATISTICS(ctypes.Structure):
    _fields_ = [
        ("ullTransmittedFrameCount", ctypes.c_uint64),
        ("ullMulticastTransmittedFrameCount", ctypes.c_uint64),
        ("ullFailedCount", ctypes.c_uint64),
        ("ullRetryCount", ctypes.c_uint64),
        ("ullMultipleRetryCount", ctypes.c_uint64),
        ("ullMaxTXLifetimeExceededCount", ctypes.c_uint64),
        ("ullTransmittedFragmentCount", ctypes.c_uint64),
        ("ullRTSSuccessCount", ctypes.c_uint64),
        ("ullRTSFailureCount", ctypes.c_uint64),
        ("ullACKFailureCount", ctypes.c_uint64),
        ("ullReceivedFrameCount", ctypes.c_uint64),
        ("ullMulticastReceivedFrameCount", ctypes.c_uint64),
        ("ullPromiscuousReceivedFrameCount", ctypes.c_uint64),
        ("ullMaxRXLifetimeExceededCount", ctypes.c_uint64),
        ("ullFrameDuplicateCount", ctypes.c_uint64),
        ("ullReceivedFragmentCount", ctypes.c_uint64),
        ("ullPromiscuousReceivedFragmentCount", ctypes.c_uint64),
        ("ullFCSErrorCount", ctypes.c_uint64),
    ]


class WLAN_STATISTICS(ctypes.Structure):
    _fields_ = [
        ("ullFourWayHandshakeFailures", ctypes.c_uint64),
        ("ullTKIPCounterMeasuresInvoked", ctypes.c_uint64),
        ("ullReserved", ctypes.c_uint64),
        ("MacUcastCounters", WLAN_MAC_FRAME_STATISTICS),
        ("MacMcastCounters", WLAN_MAC_FRAME_STATISTICS),
        ("dwNumberOfPhys", ctypes.c_uint32),
        ("PhyCounters", WLAN_PHY_FRAME_STATISTICS * 1),
    ]


def channel_to_approx_freq_mhz(channel: int) -> int | None:
    """Convert standard 2.4/5 GHz Wi-Fi channel number to center frequency (MHz)."""
    if 1 <= channel <= 13:
        return 2407 + channel * 5
    if channel == 14:
        return 2484
    if 32 <= channel <= 177:
        return 5000 + channel * 5
    return None


def parse_netsh_wlan_interfaces(text: str) -> dict[str, Any] | None:
    """Parse `netsh wlan show interfaces` output for the first connected adapter."""
    blocks: list[dict[str, str]] = []
    current: dict[str, str] = {}

    for raw_line in text.splitlines():
        if ":" not in raw_line:
            continue
        key, _, val = raw_line.partition(":")
        k = key.strip().lower()
        v = val.strip()
        if k == "name":
            if current:
                blocks.append(current)
            current = {"name": v}
        elif current:
            current[k] = v

    if current:
        blocks.append(current)

    chosen = next((b for b in blocks if b.get("state", "").lower() == "connected"), None)
    if chosen is None:
        return None

    out: dict[str, Any] = {
        "interface_name": chosen.get("name"),
        "description": chosen.get("description"),
        "radio_type": chosen.get("radio type"),
        "band": chosen.get("band"),
    }
    if chosen.get("ssid"):
        out["ssid"] = chosen["ssid"]
    bssid = chosen.get("ap bssid") or chosen.get("bssid")
    if bssid:
        out["bssid"] = bssid.lower()

    if "channel" in chosen:
        m = re.search(r"\d+", chosen["channel"])
        if m:
            ch = int(m.group(0))
            out["channel"] = ch
            freq = channel_to_approx_freq_mhz(ch)
            if freq is not None:
                out["freq_mhz"] = freq

    if "receive rate (mbps)" in chosen:
        m = re.search(r"\d+(?:\.\d+)?", chosen["receive rate (mbps)"])
        if m:
            out["rx_bitrate_mbps"] = float(m.group(0))
    if "transmit rate (mbps)" in chosen:
        m = re.search(r"\d+(?:\.\d+)?", chosen["transmit rate (mbps)"])
        if m:
            out["tx_bitrate_mbps"] = float(m.group(0))
    if "signal" in chosen:
        m = re.search(r"\d+", chosen["signal"])
        if m:
            out["signal_quality_pct"] = int(m.group(0))

    return out


class _WlanApiClient:
    """Thin ctypes wrapper around Windows `wlanapi.dll`."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise OSError("wlanapi.dll is only available on Windows")
        self._dll = ctypes.WinDLL("wlanapi.dll")

        self._dll.WlanOpenHandle.argtypes = [
            wintypes.DWORD,
            ctypes.c_void_p,
            ctypes.POINTER(wintypes.DWORD),
            ctypes.POINTER(wintypes.HANDLE),
        ]
        self._dll.WlanOpenHandle.restype = wintypes.DWORD

        self._dll.WlanCloseHandle.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
        self._dll.WlanCloseHandle.restype = wintypes.DWORD

        self._dll.WlanEnumInterfaces.argtypes = [
            wintypes.HANDLE,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._dll.WlanEnumInterfaces.restype = wintypes.DWORD

        self._dll.WlanQueryInterface.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(GUID),
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(wintypes.DWORD),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self._dll.WlanQueryInterface.restype = wintypes.DWORD

        self._dll.WlanFreeMemory.argtypes = [ctypes.c_void_p]
        self._dll.WlanFreeMemory.restype = None

        self._handle = wintypes.HANDLE()
        negotiated = wintypes.DWORD()
        err = self._dll.WlanOpenHandle(2, None, ctypes.byref(negotiated), ctypes.byref(self._handle))
        if err != ERROR_SUCCESS:
            raise OSError(f"WlanOpenHandle failed with Win32 error {err}")

    def close(self) -> None:
        if self._handle:
            self._dll.WlanCloseHandle(self._handle, None)
            self._handle = wintypes.HANDLE()

    def get_connected_interface(self) -> tuple[GUID, str] | None:
        ptr = ctypes.c_void_p()
        err = self._dll.WlanEnumInterfaces(self._handle, None, ctypes.byref(ptr))
        if err != ERROR_SUCCESS or not ptr:
            raise OSError(f"WlanEnumInterfaces failed with Win32 error {err}")
        try:
            header = ctypes.cast(ptr, ctypes.POINTER(WLAN_INTERFACE_INFO_LIST)).contents
            count = header.dwNumberOfItems
            base_addr = ptr.value + WLAN_INTERFACE_INFO_LIST.InterfaceInfo.offset
            item_size = ctypes.sizeof(WLAN_INTERFACE_INFO)
            first_any: tuple[GUID, str] | None = None
            for idx in range(count):
                info = WLAN_INTERFACE_INFO.from_address(base_addr + idx * item_size)
                guid_copy = GUID.from_buffer_copy(info.InterfaceGuid)
                desc = info.strInterfaceDescription
                if first_any is None:
                    first_any = (guid_copy, desc)
                if info.isState == WLAN_INTERFACE_STATE_CONNECTED:
                    return (guid_copy, desc)
            return first_any
        finally:
            self._dll.WlanFreeMemory(ptr)

    def _query(self, guid: GUID, opcode: int) -> tuple[int, ctypes.c_void_p, int]:
        data_size = wintypes.DWORD()
        data_ptr = ctypes.c_void_p()
        val_type = ctypes.c_uint32()
        err = self._dll.WlanQueryInterface(
            self._handle,
            ctypes.byref(guid),
            opcode,
            None,
            ctypes.byref(data_size),
            ctypes.byref(data_ptr),
            ctypes.byref(val_type),
        )
        return int(err), data_ptr, int(data_size.value)

    def query_rssi(self, guid: GUID) -> tuple[int, int | None]:
        err, ptr, size = self._query(guid, WLAN_INTF_OPCODE_RSSI)
        if err != ERROR_SUCCESS or not ptr:
            return err, None
        try:
            if size < ctypes.sizeof(ctypes.c_int32):
                return err, None
            return err, int(ctypes.c_int32.from_address(ptr.value).value)
        finally:
            self._dll.WlanFreeMemory(ptr)

    def query_channel(self, guid: GUID) -> tuple[int, int | None]:
        err, ptr, size = self._query(guid, WLAN_INTF_OPCODE_CHANNEL_NUMBER)
        if err != ERROR_SUCCESS or not ptr:
            return err, None
        try:
            if size < ctypes.sizeof(ctypes.c_uint32):
                return err, None
            return err, int(ctypes.c_uint32.from_address(ptr.value).value)
        finally:
            self._dll.WlanFreeMemory(ptr)

    def query_current_connection(self, guid: GUID) -> tuple[int, dict[str, Any] | None]:
        err, ptr, size = self._query(guid, WLAN_INTF_OPCODE_CURRENT_CONNECTION)
        if err != ERROR_SUCCESS or not ptr:
            return err, None
        try:
            if size < ctypes.sizeof(WLAN_CONNECTION_ATTRIBUTES):
                return err, None
            attrs = WLAN_CONNECTION_ATTRIBUTES.from_address(ptr.value)
            assoc = attrs.wlanAssociationAttributes
            ssid_len = min(int(assoc.dot11Ssid.uSSIDLength), 32)
            ssid_raw = bytes(assoc.dot11Ssid.ucSSID[:ssid_len]).decode("utf-8", errors="replace")
            bssid_raw = ":".join(f"{b:02x}" for b in assoc.dot11Bssid)
            return err, {
                "ssid": ssid_raw,
                "bssid": bssid_raw,
                "phy_type": DOT11_PHY_TYPE_NAMES.get(int(assoc.dot11PhyType), str(assoc.dot11PhyType)),
                "signal_quality_pct": int(assoc.wlanSignalQuality),
                "rx_bitrate_mbps": round(int(assoc.ulRxRate) / 1000.0, 3),
                "tx_bitrate_mbps": round(int(assoc.ulTxRate) / 1000.0, 3),
            }
        finally:
            self._dll.WlanFreeMemory(ptr)

    def query_statistics(self, guid: GUID) -> tuple[int, dict[str, Any] | None]:
        err, ptr, size = self._query(guid, WLAN_INTF_OPCODE_STATISTICS)
        if err != ERROR_SUCCESS or not ptr:
            return err, None
        try:
            phy_offset = WLAN_STATISTICS.PhyCounters.offset
            if size < phy_offset:
                return err, None
            stats = WLAN_STATISTICS.from_address(ptr.value)
            mac_u = stats.MacUcastCounters
            mac_m = stats.MacMcastCounters

            out: dict[str, Any] = {
                "tx_packets": int(mac_u.ullTransmittedFrameCount),
                "rx_packets": int(mac_u.ullReceivedFrameCount),
                "mcast_tx_packets": int(mac_m.ullTransmittedFrameCount),
                "mcast_rx_packets": int(mac_m.ullReceivedFrameCount),
                "decrypt_failures": int(mac_u.ullDecryptFailureCount + mac_m.ullDecryptFailureCount),
                "ccmp_decrypt_errors": int(mac_u.ullCCMPDecryptErrors + mac_m.ullCCMPDecryptErrors),
            }

            phy_count = int(stats.dwNumberOfPhys)
            phy_size = ctypes.sizeof(WLAN_PHY_FRAME_STATISTICS)
            max_phys = max(0, (size - phy_offset) // phy_size)
            usable_phys = min(phy_count, max_phys)

            if usable_phys > 0:
                tx_failed = 0
                tx_retries = 0
                tx_multi_retries = 0
                ack_failures = 0
                fcs_errors = 0
                rx_duplicates = 0
                phy_tx = 0
                phy_rx = 0
                for idx in range(usable_phys):
                    phy = WLAN_PHY_FRAME_STATISTICS.from_address(ptr.value + phy_offset + idx * phy_size)
                    phy_tx += int(phy.ullTransmittedFrameCount)
                    phy_rx += int(phy.ullReceivedFrameCount)
                    tx_failed += int(phy.ullFailedCount)
                    tx_retries += int(phy.ullRetryCount)
                    tx_multi_retries += int(phy.ullMultipleRetryCount)
                    ack_failures += int(phy.ullACKFailureCount)
                    fcs_errors += int(phy.ullFCSErrorCount)
                    rx_duplicates += int(phy.ullFrameDuplicateCount)
                out.update(
                    {
                        "phy_count": usable_phys,
                        "phy_tx_frames": phy_tx,
                        "phy_rx_frames": phy_rx,
                        "tx_failed": tx_failed,
                        "tx_retries": tx_retries,
                        "tx_multi_retries": tx_multi_retries,
                        "ack_failures": ack_failures,
                        "fcs_errors": fcs_errors,
                        "rx_duplicates": rx_duplicates,
                    }
                )
            return err, out
        finally:
            self._dll.WlanFreeMemory(ptr)


class WindowsWifiLinkCollector(PollingCollector):
    """Unprivileged Windows Wi-Fi link collector using `wlanapi.dll` + `netsh` fallback."""

    modality = "wifi_link"
    backend = "windows_wlanapi"

    def __init__(
        self,
        *,
        device_id: str,
        hasher: IdentifierHasher,
        hz: float = 10.0,
        netsh_refresh_every: int = 20,
    ) -> None:
        super().__init__(device_id=device_id, hasher=hasher, hz=hz)
        self._client: _WlanApiClient | None = None
        self._guid: GUID | None = None
        self._iface_desc: str | None = None
        self._conn_denied = False
        self._stats_unavailable = False
        self._channel_unavailable = False
        self._opcode_errors: dict[str, int] = {}
        self._netsh_refresh_every = max(1, netsh_refresh_every)
        self._poll_count = 0
        self._cached_netsh: dict[str, Any] = {}

    def _ensure_open(self) -> bool:
        if self._client is not None and self._guid is not None:
            return True
        try:
            self._client = _WlanApiClient()
            found = self._client.get_connected_interface()
            if found is None:
                return False
            self._guid, self._iface_desc = found
            return True
        except OSError:
            return False

    def _refresh_netsh(self) -> None:
        try:
            proc = subprocess.run(
                ["netsh", "wlan", "show", "interfaces"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=True,
            )
            parsed = parse_netsh_wlan_interfaces(proc.stdout)
            if parsed:
                self._cached_netsh = {
                    "ssid_hash": self.hasher.hash_ssid(parsed.get("ssid")),
                    "bssid_hash": self.hasher.hash_bssid(parsed.get("bssid")),
                    "rx_bitrate_mbps": parsed.get("rx_bitrate_mbps"),
                    "tx_bitrate_mbps": parsed.get("tx_bitrate_mbps"),
                    "signal_quality_pct": parsed.get("signal_quality_pct"),
                    "channel": parsed.get("channel"),
                    "freq_mhz": parsed.get("freq_mhz"),
                    "radio_type": parsed.get("radio_type"),
                }
        except (subprocess.SubprocessError, OSError):
            pass

    def probe(self) -> CapabilityProbeResult:
        if sys.platform != "win32":
            return CapabilityProbeResult(
                modality=self.modality,
                available=False,
                backend=self.backend,
                error="Not running on Windows",
            )
        if not self._ensure_open():
            return CapabilityProbeResult(
                modality=self.modality,
                available=False,
                backend=self.backend,
                error="Could not open wlanapi.dll or find a connected Wi-Fi adapter",
            )
        sample = self.read_sample()
        if sample is None:
            return CapabilityProbeResult(
                modality=self.modality,
                available=False,
                backend=self.backend,
                error="wlanapi queries returned no telemetry",
            )
        return CapabilityProbeResult(
            modality=self.modality,
            available=True,
            backend=self.backend,
            privilege_required="unprivileged (WLAN_READ_ACCESS)",
            details={
                "adapter": self._iface_desc,
                "current_connection_denied": self._conn_denied,
                "statistics_available": not self._stats_unavailable,
                "channel_available": not self._channel_unavailable,
                "opcode_errors": dict(self._opcode_errors),
                "fields": sorted(sample.keys()),
            },
        )

    def read_sample(self) -> dict[str, Any] | None:
        if not self._ensure_open() or self._client is None or self._guid is None:
            return None

        payload: dict[str, Any] = {}
        err_rssi, rssi = self._client.query_rssi(self._guid)
        if err_rssi == ERROR_SUCCESS and rssi is not None:
            payload["signal_dbm"] = rssi
        else:
            self._opcode_errors["rssi"] = err_rssi

        if not self._channel_unavailable:
            err_ch, ch = self._client.query_channel(self._guid)
            if err_ch == ERROR_SUCCESS and ch is not None:
                payload["channel"] = ch
                freq = channel_to_approx_freq_mhz(ch)
                if freq is not None:
                    payload["freq_mhz"] = freq
            else:
                self._opcode_errors["channel_number"] = err_ch
                if err_ch in (ERROR_ACCESS_DENIED, ERROR_NOT_SUPPORTED):
                    self._channel_unavailable = True

        if not self._conn_denied:
            err_conn, conn = self._client.query_current_connection(self._guid)
            if err_conn == ERROR_SUCCESS and conn is not None:
                payload["ssid_hash"] = self.hasher.hash_ssid(conn.get("ssid"))
                payload["bssid_hash"] = self.hasher.hash_bssid(conn.get("bssid"))
                payload["phy_type"] = conn.get("phy_type")
                payload["signal_quality_pct"] = conn.get("signal_quality_pct")
                payload["rx_bitrate_mbps"] = conn.get("rx_bitrate_mbps")
                payload["tx_bitrate_mbps"] = conn.get("tx_bitrate_mbps")
            else:
                self._opcode_errors["current_connection"] = err_conn
                if err_conn == ERROR_ACCESS_DENIED:
                    self._conn_denied = True

        if self._conn_denied:
            if self._poll_count % self._netsh_refresh_every == 0 or not self._cached_netsh:
                self._refresh_netsh()
            for key, val in self._cached_netsh.items():
                if val is not None and key not in payload:
                    payload[key] = val

        if not self._stats_unavailable:
            err_st, stats = self._client.query_statistics(self._guid)
            if err_st == ERROR_SUCCESS and stats is not None:
                payload.update(stats)
            else:
                self._opcode_errors["statistics"] = err_st
                if err_st in (ERROR_ACCESS_DENIED, ERROR_NOT_SUPPORTED):
                    self._stats_unavailable = True

        self._poll_count += 1
        return payload or None
