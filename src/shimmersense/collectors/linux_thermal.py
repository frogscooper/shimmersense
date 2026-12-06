"""Linux `hwmon` thermal, fan, and power covariate collector.

Reads `/sys/class/hwmon/hwmon*` without root. Captures Wi-Fi radio die temperature
(e.g., `ath11k_hwmon`, `iwlwifi_1`, `mt7921`) alongside chassis/ambient/CPU sensors
for temperature-drift compensation and HVAC/thermal cycle tracking.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from shimmersense.collectors.base import CapabilityProbeResult, PollingCollector
from shimmersense.privacy import IdentifierHasher

_WIFI_HWMON_HINTS = ("ath11k", "ath12k", "iwlwifi", "mt792", "rtw89", "brcmfmac")


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned or "sensor"


def read_hwmon_snapshot(hwmon_root: Path = Path("/sys/class/hwmon")) -> dict[str, Any]:
    """Read temperatures (C), fans (RPM), and power (W) from all hwmon devices."""
    if not hwmon_root.exists():
        return {}

    readings: dict[str, Any] = {}
    wifi_chip_temp_c: float | None = None
    wifi_chip_source: str | None = None

    for dev_dir in sorted(hwmon_root.glob("hwmon*")):
        name_file = dev_dir / "name"
        try:
            dev_name = _slug(name_file.read_text(encoding="utf-8"))
        except OSError:
            continue

        # Temperatures (millidegrees Celsius -> Celsius)
        for temp_file in sorted(dev_dir.glob("temp*_input")):
            stem = temp_file.name[: -len("_input")]
            label_file = dev_dir / f"{stem}_label"
            label = stem
            if label_file.exists():
                try:
                    raw_label = label_file.read_text(encoding="utf-8").strip()
                    if raw_label:
                        label = _slug(raw_label)
                except OSError:
                    pass
            try:
                milli_c = int(temp_file.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                continue
            temp_c = round(milli_c / 1000.0, 3)
            key = f"{dev_name}.{label}_c"
            # Disambiguate duplicate labels on the same device
            if key in readings:
                key = f"{dev_name}.{stem}_{label}_c"
            readings[key] = temp_c

            if wifi_chip_temp_c is None and any(h in dev_name for h in _WIFI_HWMON_HINTS):
                wifi_chip_temp_c = temp_c
                wifi_chip_source = key

        # Fans (RPM)
        for fan_file in sorted(dev_dir.glob("fan*_input")):
            stem = fan_file.name[: -len("_input")]
            try:
                rpm = int(fan_file.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                continue
            readings[f"{dev_name}.{stem}_rpm"] = rpm

        # Power (microwatts -> watts)
        for pwr_file in sorted(dev_dir.glob("power*_input")):
            stem = pwr_file.name[: -len("_input")]
            try:
                micro_w = int(pwr_file.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                continue
            readings[f"{dev_name}.{stem}_w"] = round(micro_w / 1_000_000.0, 3)

    if wifi_chip_temp_c is not None:
        readings["wifi_chip_temp_c"] = wifi_chip_temp_c
        readings["wifi_chip_temp_source"] = wifi_chip_source
    return readings


class LinuxThermalCollector(PollingCollector):
    """Polls Linux sysfs `hwmon` sensors as environmental/drift covariates."""

    modality = "thermal"
    backend = "linux_sysfs_hwmon"

    def __init__(
        self,
        *,
        device_id: str,
        hasher: IdentifierHasher,
        hz: float = 1.0,
        hwmon_root: Path = Path("/sys/class/hwmon"),
    ) -> None:
        super().__init__(device_id=device_id, hasher=hasher, hz=hz)
        self.hwmon_root = hwmon_root

    def probe(self) -> CapabilityProbeResult:
        snapshot = read_hwmon_snapshot(self.hwmon_root)
        if not snapshot:
            return CapabilityProbeResult(
                modality=self.modality,
                available=False,
                backend=self.backend,
                error=f"No readable hwmon sensors found under {self.hwmon_root}",
            )
        numeric_keys = [k for k, v in snapshot.items() if isinstance(v, (int, float))]
        return CapabilityProbeResult(
            modality=self.modality,
            available=True,
            backend=self.backend,
            privilege_required="unprivileged",
            details={
                "sensor_count": len(numeric_keys),
                "has_wifi_chip_temp": "wifi_chip_temp_c" in snapshot,
                "wifi_chip_temp_source": snapshot.get("wifi_chip_temp_source"),
                "sensors": sorted(numeric_keys),
            },
        )

    def read_sample(self) -> dict[str, Any] | None:
        snapshot = read_hwmon_snapshot(self.hwmon_root)
        return snapshot or None
