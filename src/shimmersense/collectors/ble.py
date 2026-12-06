"""Cross-platform unprivileged BLE advertisement collector via `bleak`.

Uses BlueZ D-Bus on Linux and WinRT `BluetoothLEAdvertisementWatcher` on Windows,
requiring no root/admin privileges. All device addresses and names are hashed with
the local Shimmersense salt before emission.
"""

from __future__ import annotations

import asyncio
import sys
from typing import Any

from shimmersense.collectors.base import (
    BaseCollector,
    CapabilityProbeResult,
    EmitCallback,
    ErrorCallback,
)
from shimmersense.privacy import IdentifierHasher


def _bleak_available() -> bool:
    try:
        import bleak  # noqa: F401
    except ImportError:
        return False
    return True


def classify_ble_address_stability(
    raw_address: str | None,
    address_type: str | None,
) -> tuple[str, bool]:
    """Classify BLE address per Bluetooth Core Spec Vol 6 Part B §1.3.2 BEFORE hashing.

    Returns `(subtype, is_static)`:
    - `public` -> permanent non-rotating IEEE address (`is_static=True`)
    - `random_static` (top 2 bits == 11, first hex nibble C-F) -> non-rotating (`is_static=True`)
    - `rpa` (top 2 bits == 01, first hex nibble 4-7) -> rotates every ~15 min (`is_static=False`)
    - `nrpa` (top 2 bits == 00, first hex nibble 0-3) -> non-resolvable rotating (`is_static=False`)
    """
    atype = (address_type or "").strip().lower()
    if atype == "public":
        return "public", True
    if raw_address:
        cleaned = raw_address.strip().lower().replace("-", ":")
        if len(cleaned) >= 2:
            try:
                first_byte = int(cleaned[:2], 16)
                top2 = (first_byte >> 6) & 0x03
                if atype == "random" or not atype:
                    if top2 == 0b11:
                        return "random_static", True
                    if top2 == 0b01:
                        return "rpa", False
                    if top2 == 0b00:
                        return "nrpa", False
            except ValueError:
                pass
    return (atype or "unknown"), False


class BleAdvCollector(BaseCollector):
    """Event-driven BLE advertisement RSSI collector."""

    modality = "ble_adv"
    backend = "bleak_bluez_dbus" if sys.platform.startswith("linux") else "bleak_winrt"

    def __init__(
        self,
        *,
        device_id: str,
        hasher: IdentifierHasher,
        scanning_mode: str = "active",
    ) -> None:
        # BLE advertisements arrive asynchronously; hz is None (event-driven).
        super().__init__(device_id=device_id, hasher=hasher, hz=None)
        self.scanning_mode = scanning_mode

    def probe(self) -> CapabilityProbeResult:
        if not _bleak_available():
            return CapabilityProbeResult(
                modality=self.modality,
                available=False,
                backend=self.backend,
                error="`bleak` package is not installed",
            )
        return CapabilityProbeResult(
            modality=self.modality,
            available=True,
            backend=self.backend,
            privilege_required="unprivileged",
            details={
                "scanning_mode": self.scanning_mode,
                "platform": sys.platform,
            },
        )

    async def run(
        self,
        emit: EmitCallback,
        stop_event: asyncio.Event,
        on_error: ErrorCallback | None = None,
    ) -> None:
        try:
            from bleak import BleakScanner
        except ImportError as exc:
            if on_error is not None:
                on_error(self.modality, exc)
            return

        def _on_detection(device: Any, adv_data: Any) -> None:
            try:
                rssi = getattr(adv_data, "rssi", None)
                if rssi is None:
                    rssi = getattr(device, "rssi", None)
                tx_power = getattr(adv_data, "tx_power", None)
                local_name = getattr(adv_data, "local_name", None) or getattr(device, "name", None)
                mfr_data = getattr(adv_data, "manufacturer_data", None) or {}
                svc_uuids = getattr(adv_data, "service_uuids", None) or []
                svc_data = getattr(adv_data, "service_data", None) or {}

                raw_addr = getattr(device, "address", None)
                details = getattr(device, "details", None)
                raw_atype = None
                if isinstance(details, dict):
                    props = details.get("props")
                    if isinstance(props, dict):
                        raw_atype = props.get("AddressType")
                addr_subtype, is_static = classify_ble_address_stability(raw_addr, raw_atype)

                payload: dict[str, Any] = {
                    "addr_hash": self.hasher.hash_ble_addr(raw_addr),
                    "address_type": addr_subtype,
                    "is_static_address": is_static,
                    "rssi_dbm": int(rssi) if rssi is not None else None,
                    "tx_power_dbm": int(tx_power) if tx_power is not None else None,
                    "name_hash": self.hasher.hash_name(local_name),
                    "manufacturer_ids": sorted(int(k) for k in mfr_data),
                    "service_uuid_count": len(svc_uuids),
                    "service_data_count": len(svc_data),
                }
                emit(self.next_record(payload))
            except Exception as exc:  # noqa: BLE001
                if on_error is not None:
                    on_error(self.modality, exc)

        scanner = BleakScanner(
            detection_callback=_on_detection,
            scanning_mode=self.scanning_mode,
        )
        try:
            await scanner.start()
            await stop_event.wait()
        except Exception as exc:  # noqa: BLE001
            if on_error is not None:
                on_error(self.modality, exc)
        finally:
            try:
                await scanner.stop()
            except Exception as exc:  # noqa: BLE001
                if on_error is not None:
                    on_error(self.modality, exc)
