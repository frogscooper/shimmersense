"""Linux unprivileged Wi-Fi collectors via `iw` (nl80211 managed mode).

Works without root/sudo and without disturbing the active router association.
Exposes per-antenna MIMO chain RSSI, ACK/beacon RSSI, PHY modulation (HE/VHT/HT
MCS/NSS/GI/DCM/width), frame/retry/fail/beacon counters, channel survey noise
floor and busy ratio, and read-only cached neighbor BSS dumps.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from shimmersense.collectors.base import CapabilityProbeResult, PollingCollector
from shimmersense.privacy import IdentifierHasher

_SIGNAL_RE = re.compile(
    r"^\s*signal:\s*(-?\d+)\s*(?:\[([^\]]+)\])?\s*dBm",
)
_SIMPLE_DBM_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*dBm")
_BITRATE_MBPS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*MBit/s")
_WIDTH_MHZ_RE = re.compile(r"(\d+)\s*MHz")
_PHY_MCS_RE = re.compile(r"\b(EHT|HE|VHT|HT)?-?MCS\s+(\d+)")
_PHY_NSS_RE = re.compile(r"\b(?:EHT|HE|VHT)-NSS\s+(\d+)")
_PHY_GI_RE = re.compile(r"\b(?:EHT|HE)-GI\s+(\d+)")
_PHY_DCM_RE = re.compile(r"\b(?:EHT|HE)-DCM\s+(\d+)")
_SHORT_GI_RE = re.compile(r"\bshort GI\b")
_CHANNEL_RE = re.compile(
    r"channel\s+(\d+)\s+\((\d+)\s*MHz\)(?:,\s*width:\s*(\d+)\s*MHz)?(?:,\s*center1:\s*(\d+)\s*MHz)?"
)
_STATION_HEADER_RE = re.compile(r"^Station\s+([0-9a-fA-F:]{17})\s+\(on\s+([^)]+)\)")
_BSS_HEADER_RE = re.compile(
    r"^BSS\s+([0-9a-fA-F:]{17})\(on\s+([^)]+)\)(?:\s+--\s+(\S+))?"
)


def _run_iw(args: list[str], timeout: float = 2.0) -> str:
    proc = subprocess.run(
        ["iw", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    return proc.stdout


def detect_linux_wifi_interface() -> str | None:
    """Return the first managed-mode wireless interface from `iw dev`."""
    if shutil.which("iw") is None:
        return None
    try:
        out = _run_iw(["dev"])
    except (subprocess.SubprocessError, OSError):
        return None

    current_iface: str | None = None
    first_iface: str | None = None
    for raw_line in out.splitlines():
        line = raw_line.strip()
        if line.startswith("Interface "):
            current_iface = line.split()[1]
            if first_iface is None:
                first_iface = current_iface
        elif line.startswith("type ") and current_iface is not None and line.split()[1] == "managed":
            return current_iface
    return first_iface


def detect_linux_wifi_driver(interface: str) -> str | None:
    """Read the kernel driver name from sysfs for a wireless interface."""
    driver_link = Path(f"/sys/class/net/{interface}/device/driver")
    try:
        if driver_link.exists():
            return driver_link.resolve().name
    except OSError:
        pass
    return None


def parse_iw_info(text: str) -> dict[str, Any]:
    """Parse `iw dev <iface> info` output."""
    info: dict[str, Any] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("Interface "):
            info["interface"] = line.split()[1]
        elif line.startswith("ssid "):
            info["ssid"] = line[len("ssid ") :].strip()
        elif line.startswith("type "):
            info["type"] = line.split()[1]
        elif line.startswith("channel "):
            m = _CHANNEL_RE.search(line)
            if m:
                info["channel"] = int(m.group(1))
                info["freq_mhz"] = int(m.group(2))
                if m.group(3):
                    info["channel_width_mhz"] = int(m.group(3))
                if m.group(4):
                    info["center1_mhz"] = int(m.group(4))
        elif line.startswith("txpower "):
            m = _SIMPLE_DBM_RE.search(line)
            if m:
                info["tx_power_dbm"] = float(m.group(1))
    return info


def _parse_bitrate_line(value: str, prefix: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m_rate = _BITRATE_MBPS_RE.search(value)
    if m_rate:
        out[f"{prefix}_bitrate_mbps"] = float(m_rate.group(1))
    m_width = _WIDTH_MHZ_RE.search(value)
    if m_width:
        out[f"{prefix}_width_mhz"] = int(m_width.group(1))
    m_mcs = _PHY_MCS_RE.search(value)
    if m_mcs:
        out[f"{prefix}_phy_mode"] = m_mcs.group(1) or "HT"
        out[f"{prefix}_mcs"] = int(m_mcs.group(2))
    m_nss = _PHY_NSS_RE.search(value)
    if m_nss:
        out[f"{prefix}_nss"] = int(m_nss.group(1))
    m_gi = _PHY_GI_RE.search(value)
    if m_gi:
        out[f"{prefix}_gi"] = int(m_gi.group(1))
    elif _SHORT_GI_RE.search(value):
        out[f"{prefix}_gi"] = 1
    m_dcm = _PHY_DCM_RE.search(value)
    if m_dcm:
        out[f"{prefix}_dcm"] = int(m_dcm.group(1))
    return out


def _first_int(value: str) -> int | None:
    m = re.search(r"-?\d+", value)
    return int(m.group(0)) if m else None


def parse_iw_station_dump(text: str) -> dict[str, Any] | None:
    """Parse `iw dev <iface> station dump` for the primary associated AP."""
    result: dict[str, Any] = {}
    found_station = False

    for raw_line in text.splitlines():
        if raw_line.startswith("Station "):
            if found_station:
                # Only parse the first associated AP station in managed mode.
                break
            m = _STATION_HEADER_RE.match(raw_line)
            if m:
                found_station = True
                result["bssid"] = m.group(1).lower()
                result["interface"] = m.group(2)
            continue

        if not found_station or ":" not in raw_line:
            continue

        # Special case: signal with per-chain RSSI brackets
        m_sig = _SIGNAL_RE.match(raw_line)
        if m_sig:
            result["signal_dbm"] = int(m_sig.group(1))
            if m_sig.group(2):
                chains = [int(x.strip()) for x in m_sig.group(2).split(",") if x.strip()]
                if chains:
                    result["chain_rssi_dbm"] = chains
                    if len(chains) >= 2:
                        result["chain_diff_dbm"] = chains[0] - chains[1]
            continue

        key, _, val = raw_line.partition(":")
        key = key.strip().lower()
        val = val.strip()

        if key == "signal avg":
            v = _first_int(val)
            if v is not None:
                result["signal_avg_dbm"] = v
        elif key == "beacon signal avg":
            v = _first_int(val)
            if v is not None:
                result["beacon_signal_avg_dbm"] = v
        elif key == "last ack signal":
            v = _first_int(val)
            if v is not None:
                result["last_ack_signal_dbm"] = v
        elif key == "avg ack signal":
            v = _first_int(val)
            if v is not None:
                result["avg_ack_signal_dbm"] = v
        elif key == "inactive time":
            v = _first_int(val)
            if v is not None:
                result["inactive_time_ms"] = v
        elif key == "rx bytes":
            v = _first_int(val)
            if v is not None:
                result["rx_bytes"] = v
        elif key == "rx packets":
            v = _first_int(val)
            if v is not None:
                result["rx_packets"] = v
        elif key == "tx bytes":
            v = _first_int(val)
            if v is not None:
                result["tx_bytes"] = v
        elif key == "tx packets":
            v = _first_int(val)
            if v is not None:
                result["tx_packets"] = v
        elif key == "tx retries":
            v = _first_int(val)
            if v is not None:
                result["tx_retries"] = v
        elif key == "tx failed":
            v = _first_int(val)
            if v is not None:
                result["tx_failed"] = v
        elif key == "beacon loss":
            v = _first_int(val)
            if v is not None:
                result["beacon_loss"] = v
        elif key == "beacon rx":
            v = _first_int(val)
            if v is not None:
                result["beacon_rx"] = v
        elif key == "rx drop misc":
            v = _first_int(val)
            if v is not None:
                result["rx_drop_misc"] = v
        elif key == "tx bitrate":
            result.update(_parse_bitrate_line(val, "tx"))
        elif key == "rx bitrate":
            result.update(_parse_bitrate_line(val, "rx"))
        elif key == "tx duration":
            v = _first_int(val)
            if v is not None:
                result["tx_duration_us"] = v
        elif key == "rx duration":
            v = _first_int(val)
            if v is not None:
                result["rx_duration_us"] = v
        elif key == "dtim period":
            v = _first_int(val)
            if v is not None:
                result["dtim_period"] = v
        elif key == "beacon interval":
            v = _first_int(val)
            if v is not None:
                result["beacon_interval_tu"] = v
        elif key == "connected time":
            v = _first_int(val)
            if v is not None:
                result["connected_time_s"] = v
        elif key == "current time":
            v = _first_int(val)
            if v is not None:
                result["driver_current_time_ms"] = v

    if not found_station:
        return None

    # Derived differential RF features when both fields exist
    if "last_ack_signal_dbm" in result and "beacon_signal_avg_dbm" in result:
        result["ack_minus_beacon_dbm"] = (
            result["last_ack_signal_dbm"] - result["beacon_signal_avg_dbm"]
        )
    return result


def parse_iw_survey_dump(text: str) -> list[dict[str, Any]]:
    """Parse `iw dev <iface> survey dump` into per-channel survey dictionaries."""
    channels: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    for raw_line in text.splitlines():
        if raw_line.startswith("Survey data from "):
            if current is not None and "freq_mhz" in current:
                channels.append(current)
            current = {"in_use": False}
            continue
        if current is None or ":" not in raw_line:
            continue

        key, _, val = raw_line.partition(":")
        key = key.strip().lower()
        val = val.strip()

        if key == "frequency":
            v = _first_int(val)
            if v is not None:
                current["freq_mhz"] = v
            if "[in use]" in val:
                current["in_use"] = True
        elif key == "noise":
            v = _first_int(val)
            if v is not None:
                current["noise_dbm"] = v
        elif key == "channel active time":
            v = _first_int(val)
            if v is not None:
                current["active_ms"] = v
        elif key == "channel busy time":
            v = _first_int(val)
            if v is not None:
                current["busy_ms"] = v
        elif key == "extension channel busy time":
            v = _first_int(val)
            if v is not None:
                current["ext_busy_ms"] = v
        elif key == "channel receive time":
            v = _first_int(val)
            if v is not None:
                current["rx_ms"] = v
        elif key == "channel transmit time":
            v = _first_int(val)
            if v is not None:
                current["tx_ms"] = v

    if current is not None and "freq_mhz" in current:
        channels.append(current)

    for ch in channels:
        active = ch.get("active_ms")
        busy = ch.get("busy_ms")
        if active and busy is not None and active > 0:
            ch["busy_ratio"] = round(busy / active, 4)

    return channels


def parse_iw_scan_dump(text: str) -> list[dict[str, Any]]:
    """Parse `iw dev <iface> scan dump` (read-only cached neighbor BSS table)."""
    entries: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    for raw_line in text.splitlines():
        if raw_line.startswith("BSS "):
            if current is not None:
                entries.append(current)
            m = _BSS_HEADER_RE.match(raw_line)
            if m:
                current = {
                    "bssid": m.group(1).lower(),
                    "associated": m.group(3) == "associated",
                }
            else:
                current = None
            continue
        if current is None or ":" not in raw_line:
            continue

        key, _, val = raw_line.partition(":")
        key = key.strip().lower()
        val = val.strip()

        if key == "freq":
            try:
                current["freq_mhz"] = int(float(val))
            except ValueError:
                pass
        elif key == "signal":
            m = _SIMPLE_DBM_RE.search(val)
            if m:
                current["signal_dbm"] = float(m.group(1))
        elif key == "last seen":
            v = _first_int(val)
            if v is not None:
                current["last_seen_ms"] = v
        elif key == "ssid":
            current["ssid"] = val

    if current is not None:
        entries.append(current)
    return entries


class LinuxWifiLinkCollector(PollingCollector):
    """High-rate connected-AP link telemetry via `iw dev <iface> station dump`."""

    modality = "wifi_link"
    backend = "linux_iw_station_dump"

    def __init__(
        self,
        *,
        device_id: str,
        hasher: IdentifierHasher,
        interface: str | None = None,
        hz: float = 10.0,
        info_refresh_every: int = 50,
    ) -> None:
        super().__init__(device_id=device_id, hasher=hasher, hz=hz)
        self.interface = interface or detect_linux_wifi_interface()
        self._info_refresh_every = max(1, info_refresh_every)
        self._poll_count = 0
        self._cached_info: dict[str, Any] = {}

    def _refresh_info(self) -> None:
        if not self.interface:
            return
        try:
            raw = _run_iw(["dev", self.interface, "info"])
            parsed = parse_iw_info(raw)
            self._cached_info = {
                "channel": parsed.get("channel"),
                "freq_mhz": parsed.get("freq_mhz"),
                "channel_width_mhz": parsed.get("channel_width_mhz"),
                "tx_power_dbm": parsed.get("tx_power_dbm"),
                "ssid_hash": self.hasher.hash_ssid(parsed.get("ssid")),
            }
        except (subprocess.SubprocessError, OSError):
            pass

    def probe(self) -> CapabilityProbeResult:
        if shutil.which("iw") is None:
            return CapabilityProbeResult(
                modality=self.modality,
                available=False,
                backend=self.backend,
                error="`iw` binary not found in PATH",
            )
        if not self.interface:
            return CapabilityProbeResult(
                modality=self.modality,
                available=False,
                backend=self.backend,
                error="No wireless interface detected via `iw dev`",
            )
        sample = self.read_sample()
        if sample is None:
            return CapabilityProbeResult(
                modality=self.modality,
                available=False,
                backend=self.backend,
                error=f"Interface {self.interface} is not currently associated to an AP",
            )
        driver = detect_linux_wifi_driver(self.interface)
        return CapabilityProbeResult(
            modality=self.modality,
            available=True,
            backend=self.backend,
            privilege_required="unprivileged",
            details={
                "interface": self.interface,
                "driver": driver,
                "has_per_chain_rssi": "chain_rssi_dbm" in sample,
                "chain_count": len(sample.get("chain_rssi_dbm", [])),
                "freq_mhz": sample.get("freq_mhz"),
                "channel_width_mhz": sample.get("channel_width_mhz"),
                "fields": sorted(sample.keys()),
            },
        )

    def read_sample(self) -> dict[str, Any] | None:
        if not self.interface:
            return None
        if self._poll_count % self._info_refresh_every == 0 or not self._cached_info:
            self._refresh_info()
        self._poll_count += 1

        raw = _run_iw(["dev", self.interface, "station", "dump"])
        parsed = parse_iw_station_dump(raw)
        if parsed is None:
            return None

        raw_bssid = parsed.pop("bssid", None)
        parsed.pop("interface", None)
        parsed["bssid_hash"] = self.hasher.hash_bssid(raw_bssid)

        for key, val in self._cached_info.items():
            if val is not None:
                parsed[key] = val

        # Flatten individual chain RSSI values so timing/rate analysis tracks each chain
        chains = parsed.get("chain_rssi_dbm")
        if isinstance(chains, list):
            for idx, rssi in enumerate(chains):
                parsed[f"chain{idx}_rssi_dbm"] = rssi

        return parsed


class LinuxWifiSurveyCollector(PollingCollector):
    """Per-channel noise floor and busy/active ratio via `iw dev <iface> survey dump`."""

    modality = "wifi_survey"
    backend = "linux_iw_survey_dump"

    def __init__(
        self,
        *,
        device_id: str,
        hasher: IdentifierHasher,
        interface: str | None = None,
        hz: float = 1.0,
    ) -> None:
        super().__init__(device_id=device_id, hasher=hasher, hz=hz)
        self.interface = interface or detect_linux_wifi_interface()
        self._prev_active_channel: tuple[int, int, int] | None = None

    def probe(self) -> CapabilityProbeResult:
        if shutil.which("iw") is None or not self.interface:
            return CapabilityProbeResult(
                modality=self.modality,
                available=False,
                backend=self.backend,
                error="No `iw` or wireless interface available",
            )
        sample = self.read_sample()
        if sample is None:
            return CapabilityProbeResult(
                modality=self.modality,
                available=False,
                backend=self.backend,
                error="Survey dump returned no channel data",
            )
        return CapabilityProbeResult(
            modality=self.modality,
            available=True,
            backend=self.backend,
            privilege_required="unprivileged",
            details={
                "interface": self.interface,
                "channel_count": sample.get("channel_count"),
                "active_freq_mhz": sample.get("active_freq_mhz"),
                "active_noise_dbm": sample.get("active_noise_dbm"),
            },
        )

    def read_sample(self) -> dict[str, Any] | None:
        if not self.interface:
            return None
        info = parse_iw_info(_run_iw(["dev", self.interface, "info"]))
        active_freq = info.get("freq_mhz")

        channels = parse_iw_survey_dump(_run_iw(["dev", self.interface, "survey", "dump"]))
        if not channels:
            return None

        active_entry = next((c for c in channels if c.get("in_use")), None)
        if active_entry is None and active_freq is not None:
            active_entry = next((c for c in channels if c.get("freq_mhz") == active_freq), None)

        payload: dict[str, Any] = {
            "channel_count": len(channels),
            "active_freq_mhz": active_freq,
        }
        if active_entry is not None:
            payload["active_noise_dbm"] = active_entry.get("noise_dbm")
            payload["active_time_ms"] = active_entry.get("active_ms")
            payload["active_busy_ms"] = active_entry.get("busy_ms")
            payload["active_busy_ratio"] = active_entry.get("busy_ratio")

            a_freq = active_entry.get("freq_mhz")
            a_time = active_entry.get("active_ms")
            a_busy = active_entry.get("busy_ms")
            if a_freq is not None and a_time is not None and a_busy is not None:
                if self._prev_active_channel is not None and self._prev_active_channel[0] == a_freq:
                    d_active = a_time - self._prev_active_channel[1]
                    d_busy = a_busy - self._prev_active_channel[2]
                    if d_active > 0 and d_busy >= 0:
                        payload["delta_active_ms"] = d_active
                        payload["delta_busy_ms"] = d_busy
                        payload["delta_busy_ratio"] = round(d_busy / d_active, 4)
                self._prev_active_channel = (a_freq, a_time, a_busy)

        # Compact per-band summary (2.4 GHz, 5 GHz, 6 GHz)
        for band_name, lo, hi in (("2g", 2400, 2500), ("5g", 5000, 5900), ("6g", 5900, 7200)):
            band_chs = [c for c in channels if lo <= c.get("freq_mhz", 0) < hi]
            if not band_chs:
                continue
            noises = [c["noise_dbm"] for c in band_chs if "noise_dbm" in c]
            ratios = [c["busy_ratio"] for c in band_chs if "busy_ratio" in c]
            if noises:
                payload[f"band_{band_name}_noise_mean_dbm"] = round(sum(noises) / len(noises), 2)
            if ratios:
                payload[f"band_{band_name}_busy_mean"] = round(sum(ratios) / len(ratios), 4)
            payload[f"band_{band_name}_channels"] = len(band_chs)

        return payload


class LinuxWifiScanCacheCollector(PollingCollector):
    """Read-only neighbor AP snapshot via `iw dev <iface> scan dump`.

    Never triggers an active scan; only reads the kernel's already-cached BSS table
    so it causes zero Wi-Fi link disruption.
    """

    modality = "wifi_scan"
    backend = "linux_iw_scan_dump_cached"

    def __init__(
        self,
        *,
        device_id: str,
        hasher: IdentifierHasher,
        interface: str | None = None,
        hz: float = 0.2,
    ) -> None:
        super().__init__(device_id=device_id, hasher=hasher, hz=hz)
        self.interface = interface or detect_linux_wifi_interface()

    def probe(self) -> CapabilityProbeResult:
        if shutil.which("iw") is None or not self.interface:
            return CapabilityProbeResult(
                modality=self.modality,
                available=False,
                backend=self.backend,
                error="No `iw` or wireless interface available",
            )
        sample = self.read_sample()
        if sample is None:
            return CapabilityProbeResult(
                modality=self.modality,
                available=False,
                backend=self.backend,
                error="Cached scan dump returned empty",
            )
        return CapabilityProbeResult(
            modality=self.modality,
            available=True,
            backend=self.backend,
            privilege_required="unprivileged",
            details={
                "interface": self.interface,
                "cached_ap_count": sample.get("ap_count", 0),
            },
        )

    def read_sample(self) -> dict[str, Any] | None:
        if not self.interface:
            return None
        entries = parse_iw_scan_dump(_run_iw(["dev", self.interface, "scan", "dump"]))
        sanitized: list[dict[str, Any]] = []
        for entry in entries:
            item: dict[str, Any] = {
                "bssid_hash": self.hasher.hash_bssid(entry.get("bssid")),
                "associated": bool(entry.get("associated", False)),
            }
            if "freq_mhz" in entry:
                item["freq_mhz"] = entry["freq_mhz"]
            if "signal_dbm" in entry:
                item["signal_dbm"] = entry["signal_dbm"]
            if "last_seen_ms" in entry:
                item["last_seen_ms"] = entry["last_seen_ms"]
            if "ssid" in entry:
                item["ssid_hash"] = self.hasher.hash_ssid(entry["ssid"])
            sanitized.append(item)

        return {
            "ap_count": len(sanitized),
            "aps": sanitized,
        }
