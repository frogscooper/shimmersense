"""Lightweight LAN UDP sync beacon for multi-device clock alignment.

Allows multiple stock devices (Linux, Windows, Android) recording concurrently on
the same LAN to stamp simultaneous `sync_marker` records into `streams/marker.jsonl`
for sub-50 ms cross-device alignment alongside OS NTP wall clocks.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import socket
import time
from collections.abc import Callable
from typing import Any

DEFAULT_SYNC_PORT = 37890


def send_sync_ping(
    *,
    host: str = "255.255.255.255",
    port: int = DEFAULT_SYNC_PORT,
    tag: str = "sync",
    count: int = 3,
    interval_s: float = 0.5,
) -> list[dict[str, Any]]:
    """Broadcast one or more UDP sync pulses on the local LAN."""
    sent: list[dict[str, Any]] = []
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        for seq in range(1, count + 1):
            payload = {
                "type": "shimmersense_sync",
                "nonce": secrets.token_hex(6),
                "seq": seq,
                "tag": tag,
                "sender_wall_ns": time.time_ns(),
            }
            raw = json.dumps(payload, separators=(",", ":")).encode()
            sock.sendto(raw, (host, port))
            sent.append(payload)
            if seq < count and interval_s > 0:
                time.sleep(interval_s)
    finally:
        sock.close()
    return sent


class _SyncUdpProtocol(asyncio.DatagramProtocol):
    def __init__(self, on_sync: Callable[[dict[str, Any]], None]) -> None:
        self._on_sync = on_sync

    def datagram_received(self, data: bytes, _addr: tuple[str, int]) -> None:
        try:
            obj = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
        if isinstance(obj, dict) and obj.get("type") == "shimmersense_sync":
            self._on_sync(obj)


async def listen_sync_pings(
    *,
    port: int,
    on_sync: Callable[[dict[str, Any]], None],
    stop_event: asyncio.Event,
) -> None:
    """Listen for LAN UDP sync pulses until stop_event is set."""
    loop = asyncio.get_running_loop()
    transport, _ = await loop.create_datagram_endpoint(
        lambda: _SyncUdpProtocol(on_sync),
        local_addr=("0.0.0.0", port),
        allow_broadcast=True,
    )
    try:
        await stop_event.wait()
    finally:
        transport.close()
