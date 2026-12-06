"""Pure-Python unprivileged Linux `nl80211` netlink socket collector (100-200 Hz).

Talks directly to the Linux kernel `nl80211` Generic Netlink family via stdlib
`socket.AF_NETLINK`—eliminating `iw` subprocess fork/exec overhead (~0.06 ms/call
vs ~1.3 ms/call) while remaining 100% unprivileged and associated to Wi-Fi.

Exposes per-chain 2x2 MIMO RSSI (`chain0`, `chain1`, `chain_diff`), per-chain
average RSSI (`chain_avg`), beacon/ACK RSSI, and packet/retry/duration counters.
"""

from __future__ import annotations

import socket
import struct
from typing import Any

from shimmersense.collectors.base import CapabilityProbeResult, PollingCollector
from shimmersense.collectors.linux_wifi import (
    _run_iw,
    detect_linux_wifi_driver,
    detect_linux_wifi_interface,
    parse_iw_info,
)
from shimmersense.privacy import IdentifierHasher

# Netlink & Generic Netlink constants (linux/netlink.h, linux/genetlink.h)
NETLINK_GENERIC = 16
NLM_F_REQUEST = 0x0001
NLM_F_ROOT = 0x0100
NLM_F_MATCH = 0x0200
NLM_F_DUMP = NLM_F_ROOT | NLM_F_MATCH
NLMSG_ERROR = 2
NLMSG_DONE = 3

GENL_ID_CTRL = 0x10
CTRL_CMD_GETFAMILY = 3
CTRL_ATTR_FAMILY_ID = 1
CTRL_ATTR_FAMILY_NAME = 2

# nl80211 constants (linux/nl80211.h)
NL80211_CMD_GET_STATION = 17
NL80211_ATTR_IFINDEX = 3
NL80211_ATTR_MAC = 6
NL80211_ATTR_STA_INFO = 21

# nl80211_sta_info attribute IDs (linux/nl80211.h)
NL80211_STA_INFO_INACTIVE_TIME = 1
NL80211_STA_INFO_RX_BYTES = 2
NL80211_STA_INFO_TX_BYTES = 3
NL80211_STA_INFO_SIGNAL = 7
NL80211_STA_INFO_RX_PACKETS = 9
NL80211_STA_INFO_TX_PACKETS = 10
NL80211_STA_INFO_TX_RETRIES = 11
NL80211_STA_INFO_TX_FAILED = 12
NL80211_STA_INFO_SIGNAL_AVG = 13
NL80211_STA_INFO_BEACON_LOSS = 18
NL80211_STA_INFO_CONNECTED_TIME = 16
NL80211_STA_INFO_RX_BYTES64 = 23
NL80211_STA_INFO_TX_BYTES64 = 24
NL80211_STA_INFO_CHAIN_SIGNAL = 25
NL80211_STA_INFO_CHAIN_SIGNAL_AVG = 26
NL80211_STA_INFO_RX_DROP_MISC = 28
NL80211_STA_INFO_BEACON_RX = 29
NL80211_STA_INFO_BEACON_SIGNAL_AVG = 30
NL80211_STA_INFO_RX_DURATION = 32
NL80211_STA_INFO_ACK_SIGNAL = 34
NL80211_STA_INFO_ACK_SIGNAL_AVG = 35
NL80211_STA_INFO_RX_MPDUS = 36
NL80211_STA_INFO_FCS_ERROR_COUNT = 37
NL80211_STA_INFO_TX_DURATION = 39

NLA_TYPE_MASK = 0x3FFF


def _align4(n: int) -> int:
    return (n + 3) & ~3


def _pack_nla(attr_type: int, payload: bytes) -> bytes:
    nla_len = 4 + len(payload)
    pad = _align4(nla_len) - nla_len
    return struct.pack("=HH", nla_len, attr_type) + payload + (b"\x00" * pad)


def parse_nlas(buf: bytes) -> dict[int, bytes]:
    """Parse a buffer of Netlink attributes into `{attr_type: payload}`."""
    attrs: dict[int, bytes] = {}
    offset = 0
    total = len(buf)
    while offset + 4 <= total:
        nla_len, nla_type = struct.unpack_from("=HH", buf, offset)
        if nla_len < 4 or offset + nla_len > total:
            break
        attrs[nla_type & NLA_TYPE_MASK] = buf[offset + 4 : offset + nla_len]
        offset += _align4(nla_len)
    return attrs


def _parse_chain_nla(buf: bytes) -> list[int]:
    chains: list[int] = []
    offset = 0
    total = len(buf)
    while offset + 4 <= total:
        nla_len, _nla_type = struct.unpack_from("=HH", buf, offset)
        if nla_len < 5 or offset + nla_len > total:
            break
        val = struct.unpack_from("=b", buf, offset + 4)[0]
        chains.append(int(val))
        offset += _align4(nla_len)
    return chains


def parse_sta_info_nlas(sta_buf: bytes) -> dict[str, Any]:
    """Decode `NL80211_ATTR_STA_INFO` nested attributes into Shimmersense fields."""
    attrs = parse_nlas(sta_buf)
    out: dict[str, Any] = {}

    def _i8(k: int) -> int | None:
        raw = attrs.get(k)
        return int(struct.unpack_from("=b", raw, 0)[0]) if raw and len(raw) >= 1 else None

    def _u32(k: int) -> int | None:
        raw = attrs.get(k)
        return int(struct.unpack_from("=I", raw, 0)[0]) if raw and len(raw) >= 4 else None

    def _u64(k: int) -> int | None:
        raw = attrs.get(k)
        return int(struct.unpack_from("=Q", raw, 0)[0]) if raw and len(raw) >= 8 else None

    for attr_id, key in (
        (NL80211_STA_INFO_SIGNAL, "signal_dbm"),
        (NL80211_STA_INFO_SIGNAL_AVG, "signal_avg_dbm"),
        (NL80211_STA_INFO_BEACON_SIGNAL_AVG, "beacon_signal_avg_dbm"),
        (NL80211_STA_INFO_ACK_SIGNAL, "last_ack_signal_dbm"),
        (NL80211_STA_INFO_ACK_SIGNAL_AVG, "avg_ack_signal_dbm"),
    ):
        v = _i8(attr_id)
        if v is not None:
            out[key] = v

    for attr_id, key in (
        (NL80211_STA_INFO_INACTIVE_TIME, "inactive_time_ms"),
        (NL80211_STA_INFO_RX_PACKETS, "rx_packets"),
        (NL80211_STA_INFO_TX_PACKETS, "tx_packets"),
        (NL80211_STA_INFO_TX_RETRIES, "tx_retries"),
        (NL80211_STA_INFO_TX_FAILED, "tx_failed"),
        (NL80211_STA_INFO_BEACON_LOSS, "beacon_loss"),
        (NL80211_STA_INFO_CONNECTED_TIME, "connected_time_s"),
    ):
        v = _u32(attr_id)
        if v is not None:
            out[key] = v

    for attr_id, key in (
        (NL80211_STA_INFO_RX_BYTES64, "rx_bytes"),
        (NL80211_STA_INFO_TX_BYTES64, "tx_bytes"),
        (NL80211_STA_INFO_BEACON_RX, "beacon_rx"),
        (NL80211_STA_INFO_RX_DROP_MISC, "rx_drop_misc"),
        (NL80211_STA_INFO_RX_DURATION, "rx_duration_us"),
        (NL80211_STA_INFO_TX_DURATION, "tx_duration_us"),
    ):
        v = _u64(attr_id)
        if v is not None:
            out[key] = v

    if "rx_bytes" not in out:
        v = _u32(NL80211_STA_INFO_RX_BYTES)
        if v is not None:
            out["rx_bytes"] = v
    if "tx_bytes" not in out:
        v = _u32(NL80211_STA_INFO_TX_BYTES)
        if v is not None:
            out["tx_bytes"] = v

    if NL80211_STA_INFO_CHAIN_SIGNAL in attrs:
        chains = _parse_chain_nla(attrs[NL80211_STA_INFO_CHAIN_SIGNAL])
        if chains:
            out["chain_rssi_dbm"] = chains
            for idx, rssi in enumerate(chains):
                out[f"chain{idx}_rssi_dbm"] = rssi
            if len(chains) >= 2:
                out["chain_diff_dbm"] = chains[0] - chains[1]

    if NL80211_STA_INFO_CHAIN_SIGNAL_AVG in attrs:
        chains_avg = _parse_chain_nla(attrs[NL80211_STA_INFO_CHAIN_SIGNAL_AVG])
        if chains_avg:
            out["chain_avg_rssi_dbm"] = chains_avg
            for idx, rssi in enumerate(chains_avg):
                out[f"chain{idx}_avg_rssi_dbm"] = rssi
            if len(chains_avg) >= 2:
                out["chain_avg_diff_dbm"] = chains_avg[0] - chains_avg[1]

    if "last_ack_signal_dbm" in out and "beacon_signal_avg_dbm" in out:
        out["ack_minus_beacon_dbm"] = out["last_ack_signal_dbm"] - out["beacon_signal_avg_dbm"]

    return out


class Nl80211Client:
    """Persistent unprivileged Generic Netlink client for `nl80211` station dumps."""

    def __init__(self, interface: str) -> None:
        self.interface = interface
        self.ifindex = socket.if_nametoindex(interface)
        self._sock = socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, NETLINK_GENERIC)
        self._sock.settimeout(1.0)
        self._sock.bind((0, 0))
        self._seq = 0
        self.family_id = self._resolve_family("nl80211")

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _build_genl_msg(self, nlmsg_type: int, flags: int, cmd: int, payload: bytes) -> bytes:
        genl_hdr = struct.pack("=BBH", cmd, 1, 0)
        msg_len = 16 + len(genl_hdr) + len(payload)
        nl_hdr = struct.pack("=IHHII", msg_len, nlmsg_type, flags, self._next_seq(), 0)
        return nl_hdr + genl_hdr + payload

    def _resolve_family(self, name: str) -> int:
        attr = _pack_nla(CTRL_ATTR_FAMILY_NAME, name.encode() + b"\x00")
        msg = self._build_genl_msg(GENL_ID_CTRL, NLM_F_REQUEST, CTRL_CMD_GETFAMILY, attr)
        self._sock.send(msg)
        resp = self._sock.recv(16384)
        if len(resp) < 20:
            raise OSError("Short netlink response resolving nl80211 family")
        _mlen, mtype, _flags, _seq, _pid = struct.unpack_from("=IHHII", resp, 0)
        if mtype == NLMSG_ERROR:
            err = struct.unpack_from("=i", resp, 16)[0]
            raise OSError(f"Netlink error {err} resolving nl80211")
        attrs = parse_nlas(resp[20:])
        raw_id = attrs.get(CTRL_ATTR_FAMILY_ID)
        if not raw_id or len(raw_id) < 2:
            raise OSError("nl80211 family ID not found")
        return int(struct.unpack_from("=H", raw_id, 0)[0])

    def get_station(self) -> dict[str, Any] | None:
        """Fetch primary associated AP station info in ~0.06 ms without spawning subprocesses."""
        attr = _pack_nla(NL80211_ATTR_IFINDEX, struct.pack("=I", self.ifindex))
        msg = self._build_genl_msg(
            self.family_id,
            NLM_F_REQUEST | NLM_F_DUMP,
            NL80211_CMD_GET_STATION,
            attr,
        )
        self._sock.send(msg)

        result: dict[str, Any] | None = None
        while True:
            resp = self._sock.recv(65536)
            offset = 0
            done = False
            while offset + 16 <= len(resp):
                mlen, mtype, _flags, _seq, _pid = struct.unpack_from("=IHHII", resp, offset)
                if mlen < 16 or offset + mlen > len(resp):
                    done = True
                    break
                if mtype == NLMSG_DONE:
                    done = True
                    break
                if mtype == NLMSG_ERROR:
                    done = True
                    break
                if mtype == self.family_id and result is None and mlen > 20:
                    top = parse_nlas(resp[offset + 20 : offset + mlen])
                    if NL80211_ATTR_STA_INFO in top:
                        parsed = parse_sta_info_nlas(top[NL80211_ATTR_STA_INFO])
                        mac_raw = top.get(NL80211_ATTR_MAC)
                        if mac_raw and len(mac_raw) == 6:
                            parsed["bssid"] = ":".join(f"{b:02x}" for b in mac_raw)
                        result = parsed
                offset += _align4(mlen)
            if done:
                break
        return result


class LinuxNl80211WifiCollector(PollingCollector):
    """High-rate (up to 100-200 Hz) unprivileged direct `nl80211` Wi-Fi collector."""

    modality = "wifi_link"
    backend = "linux_nl80211_socket"

    def __init__(
        self,
        *,
        device_id: str,
        hasher: IdentifierHasher,
        interface: str | None = None,
        hz: float = 50.0,
        info_refresh_every: int = 250,
    ) -> None:
        super().__init__(device_id=device_id, hasher=hasher, hz=hz)
        self.interface = interface or detect_linux_wifi_interface()
        self._client: Nl80211Client | None = None
        self._info_refresh_every = max(1, info_refresh_every)
        self._poll_count = 0
        self._cached_info: dict[str, Any] = {}

    def _ensure_client(self) -> Nl80211Client | None:
        if self._client is not None:
            return self._client
        if not self.interface:
            return None
        try:
            self._client = Nl80211Client(self.interface)
            return self._client
        except OSError:
            return None

    def _refresh_info(self) -> None:
        if not self.interface:
            return
        try:
            parsed = parse_iw_info(_run_iw(["dev", self.interface, "info"]))
            self._cached_info = {
                "channel": parsed.get("channel"),
                "freq_mhz": parsed.get("freq_mhz"),
                "channel_width_mhz": parsed.get("channel_width_mhz"),
                "tx_power_dbm": parsed.get("tx_power_dbm"),
                "ssid_hash": self.hasher.hash_ssid(parsed.get("ssid")),
            }
        except OSError:
            return

    def probe(self) -> CapabilityProbeResult:
        if not self.interface:
            return CapabilityProbeResult(
                modality=self.modality,
                available=False,
                backend=self.backend,
                error="No wireless interface detected",
            )
        client = self._ensure_client()
        if client is None:
            return CapabilityProbeResult(
                modality=self.modality,
                available=False,
                backend=self.backend,
                error="Could not open unprivileged nl80211 netlink socket",
            )
        sample = self.read_sample()
        if sample is None:
            return CapabilityProbeResult(
                modality=self.modality,
                available=False,
                backend=self.backend,
                error=f"Interface {self.interface} not associated",
            )
        return CapabilityProbeResult(
            modality=self.modality,
            available=True,
            backend=self.backend,
            privilege_required="unprivileged (AF_NETLINK)",
            details={
                "interface": self.interface,
                "driver": detect_linux_wifi_driver(self.interface),
                "has_per_chain_rssi": "chain_rssi_dbm" in sample,
                "has_per_chain_avg": "chain_avg_rssi_dbm" in sample,
                "fields": sorted(sample.keys()),
            },
        )

    def read_sample(self) -> dict[str, Any] | None:
        client = self._ensure_client()
        if client is None:
            return None
        if self._poll_count % self._info_refresh_every == 0 or not self._cached_info:
            self._refresh_info()
        self._poll_count += 1

        parsed = client.get_station()
        if parsed is None:
            return None

        raw_bssid = parsed.pop("bssid", None)
        parsed["bssid_hash"] = self.hasher.hash_bssid(raw_bssid)
        for k, v in self._cached_info.items():
            if v is not None:
                parsed[k] = v
        return parsed
