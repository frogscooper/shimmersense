"""Active unprivileged LAN & gateway ping probing for Shimmersense.

Serves two physically distinct purposes on stock unprivileged devices:
1. **Wi-Fi Telemetry Rate Booster (`GatewayPinger`)**:
   Sends tiny 16-byte ICMP echo packets to the default Wi-Fi gateway at 20-40 Hz
   (~0.6 KB/s). Each reply forces fresh unicast 802.11 ACK/data exchanges, boosting
   `ath11k_pci` real per-chain MIMO (`chain_diff_dbm`) updates from ~7 Hz to ~29 Hz
   and `last_ack_signal_dbm` updates from ~0.8 Hz to ~8.8 Hz without root.
2. **LAN Neighbor Perturbation & Link-Class Probe (`probe_lan_neighbors`)**:
   Discovers reachable devices on the local subnet via OS ARP/neighbor cache
   (`ip neigh` / `arp -a`), hashes every IP and MAC locally (zero raw addresses
   stored), and measures RTT min/median/p95/jitter to classify wired vs. active
   Wi-Fi vs. power-save battery devices and detect wireless contention bursts.

Honest physics limit: ICMP RTT (~1-10 ms) is dominated by MAC scheduling/OS jitter
(1 ms * c = 300 km), so ping latency measures RF medium contention and device
state, NOT metric distance to walls.
"""

from __future__ import annotations

import asyncio
import re
import socket
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any

from shimmersense.collectors.base import (
    BaseCollector,
    CapabilityProbeResult,
    EmitCallback,
    ErrorCallback,
)
from shimmersense.privacy import IdentifierHasher

_PING_RTT_RE = re.compile(r"time[=<](\d+(?:\.\d+)?)\s*ms", re.IGNORECASE)
_IPV4_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")


@dataclass
class LanNeighborProfile:
    host_hash: str
    is_gateway: bool
    samples: int
    loss_pct: float
    min_rtt_ms: float | None
    median_rtt_ms: float | None
    p95_rtt_ms: float | None
    jitter_ms: float | None
    link_class: str  # "gateway", "wired_ethernet", "active_wifi", "powersave_wifi", "unreachable"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_default_gateway() -> str | None:
    """Return the IPv4 default gateway address unprivileged."""
    try:
        if sys.platform.startswith("linux"):
            out = subprocess.check_output(["ip", "route", "show", "default"], text=True, timeout=2.0)
            for line in out.splitlines():
                parts = line.split()
                if "via" in parts:
                    idx = parts.index("via")
                    if idx + 1 < len(parts) and _IPV4_RE.match(parts[idx + 1]):
                        return parts[idx + 1]
        elif sys.platform == "win32":
            out = subprocess.check_output(["route", "print", "0.0.0.0"], text=True, timeout=2.0)
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 3 and parts[0] == "0.0.0.0" and _IPV4_RE.match(parts[2]):
                    return parts[2]
    except (subprocess.SubprocessError, OSError):
        return None
    return None


def discover_lan_neighbor_ips(*, max_hosts: int = 12) -> list[str]:
    """Return reachable/stale IPv4 neighbors from the local ARP cache (unprivileged)."""
    ips: list[str] = []
    seen: set[str] = set()
    try:
        if sys.platform.startswith("linux"):
            out = subprocess.check_output(["ip", "-4", "neigh"], text=True, timeout=2.0)
            for line in out.splitlines():
                parts = line.split()
                if not parts or not _IPV4_RE.match(parts[0]):
                    continue
                state = parts[-1].upper()
                if state in ("REACHABLE", "STALE", "DELAY", "PROBE") and parts[0] not in seen:
                    seen.add(parts[0])
                    ips.append(parts[0])
        elif sys.platform == "win32":
            out = subprocess.check_output(["arp", "-a"], text=True, timeout=2.0)
            for line in out.splitlines():
                parts = line.split()
                if (
                    len(parts) >= 3
                    and _IPV4_RE.match(parts[0])
                    and parts[2].lower() == "dynamic"
                    and parts[0] not in seen
                ):
                    seen.add(parts[0])
                    ips.append(parts[0])
    except (subprocess.SubprocessError, OSError):
        return []
    return ips[:max_hosts]


def classify_lan_link(
    *,
    is_gateway: bool,
    min_ms: float | None,
    p95_ms: float | None,
    jitter_ms: float | None,
) -> str:
    if min_ms is None or p95_ms is None:
        return "unreachable"
    if is_gateway:
        return "gateway"
    if min_ms < 1.5 and p95_ms < 4.0 and (jitter_ms or 0.0) < 1.5:
        return "wired_ethernet"
    if p95_ms > 20.0 or (jitter_ms or 0.0) > 8.0:
        return "powersave_wifi"
    return "active_wifi"


def parse_ping_rtts(stdout: str) -> list[float]:
    return [float(m.group(1)) for m in _PING_RTT_RE.finditer(stdout)]


def ping_host_burst(
    host: str,
    *,
    count: int = 8,
    interval_s: float = 0.08,
    payload_bytes: int = 16,
    timeout_s: float = 3.0,
) -> list[float]:
    """Send a lightweight unprivileged ICMP ping burst and return RTTs in ms."""
    if sys.platform.startswith("linux"):
        cmd = [
            "ping",
            "-n",
            "-c",
            str(count),
            "-i",
            f"{max(0.02, interval_s):.3f}",
            "-s",
            str(payload_bytes),
            "-W",
            "1",
            host,
        ]
    else:
        cmd = ["ping", "-n", str(count), "-l", str(payload_bytes), "-w", "1000", host]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        return parse_ping_rtts(proc.stdout)
    except (subprocess.SubprocessError, OSError):
        return []


def probe_lan_neighbors(
    *,
    hasher: IdentifierHasher | None = None,
    count_per_host: int = 8,
    interval_s: float = 0.06,
) -> dict[str, Any]:
    """Probe the local gateway and reachable LAN neighbors (all IPs hashed before return)."""
    hasher = hasher or IdentifierHasher()
    gw = detect_default_gateway()
    ips = discover_lan_neighbor_ips()
    if gw and gw not in ips:
        ips.insert(0, gw)

    profiles: list[LanNeighborProfile] = []
    for ip in ips:
        is_gw = ip == gw
        rtts = ping_host_burst(ip, count=count_per_host, interval_s=interval_s)
        loss = round((1.0 - len(rtts) / max(count_per_host, 1)) * 100.0, 1)
        if rtts:
            sr = sorted(rtts)
            min_ms = round(sr[0], 2)
            med_ms = round(statistics.median(sr), 2)
            p95_ms = round(sr[min(len(sr) - 1, int(0.95 * (len(sr) - 1)))], 2)
            jit_ms = round(statistics.pstdev(sr), 2) if len(sr) > 1 else 0.0
        else:
            min_ms = med_ms = p95_ms = jit_ms = None

        profiles.append(
            LanNeighborProfile(
                host_hash=hasher.hash_id("lan", ip) or "lan_unknown",
                is_gateway=is_gw,
                samples=len(rtts),
                loss_pct=loss,
                min_rtt_ms=min_ms,
                median_rtt_ms=med_ms,
                p95_rtt_ms=p95_ms,
                jitter_ms=jit_ms,
                link_class=classify_lan_link(
                    is_gateway=is_gw, min_ms=min_ms, p95_ms=p95_ms, jitter_ms=jit_ms
                ),
            )
        )

    return {
        "neighbor_count": len(profiles),
        "neighbors": [p.to_dict() for p in profiles],
    }


class ActiveGatewayPingCollector(BaseCollector):
    """Streams gateway RTT samples while boosting Wi-Fi MIMO/ACK telemetry to ~25-40 Hz."""

    modality = "rtt"
    backend = "icmp_gateway_ping"

    def __init__(
        self,
        *,
        device_id: str,
        hasher: IdentifierHasher,
        target_host: str | None = None,
        hz: float = 30.0,
        payload_bytes: int = 16,
    ) -> None:
        super().__init__(device_id=device_id, hasher=hasher, hz=hz)
        self.target_host = target_host or detect_default_gateway()
        self.payload_bytes = payload_bytes

    def probe(self) -> CapabilityProbeResult:
        if not self.target_host:
            return CapabilityProbeResult(
                modality=self.modality,
                available=False,
                backend=self.backend,
                error="Could not detect default gateway IPv4 address",
            )
        return CapabilityProbeResult(
            modality=self.modality,
            available=True,
            backend=self.backend,
            privilege_required="unprivileged",
            details={
                "target_hash": self.hasher.hash_id("lan", self.target_host),
                "configured_hz": self.hz,
                "payload_bytes": self.payload_bytes,
            },
        )

    async def run(
        self,
        emit: EmitCallback,
        stop_event: asyncio.Event,
        on_error: ErrorCallback | None = None,
    ) -> None:
        if not self.target_host:
            return
        interval_s = max(0.02, 1.0 / (self.hz or 30.0))
        target_hash = self.hasher.hash_id("lan", self.target_host)

        if sys.platform.startswith("linux"):
            cmd = [
                "ping",
                "-n",
                "-i",
                f"{interval_s:.3f}",
                "-s",
                str(self.payload_bytes),
                self.target_host,
            ]
        else:
            cmd = ["ping", "-t", "-l", str(self.payload_bytes), self.target_host]

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        assert proc.stdout is not None

        # Companion tiny 8-byte UDP pulse stream to gateway port 9 (discard) drives
        # hardware 802.11 MAC ACK updates (`last_ack_signal_dbm`) alongside ICMP RX frames.
        async def _udp_ack_pulser() -> None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                while not stop_event.is_set():
                    try:
                        sock.sendto(b"shmr0001", (self.target_host, 9))
                    except OSError:
                        pass
                    await asyncio.sleep(interval_s)
            finally:
                sock.close()

        udp_task = asyncio.create_task(_udp_ack_pulser())
        try:
            while not stop_event.is_set():
                try:
                    raw_line = await asyncio.wait_for(proc.stdout.readline(), timeout=0.5)
                except TimeoutError:
                    continue
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="ignore")
                m = _PING_RTT_RE.search(line)
                if m:
                    emit(
                        self.next_record(
                            {
                                "target_hash": target_hash,
                                "rtt_ms": float(m.group(1)),
                                "payload_bytes": self.payload_bytes,
                            }
                        )
                    )
        except Exception as exc:  # noqa: BLE001
            if on_error is not None:
                on_error(self.modality, exc)
        finally:
            udp_task.cancel()
            await asyncio.gather(udp_task, return_exceptions=True)
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                proc.kill()
