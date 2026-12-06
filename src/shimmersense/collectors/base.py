"""Base collector protocol and shared async polling utilities."""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from shimmersense.privacy import IdentifierHasher
from shimmersense.schema import SampleRecord

EmitCallback = Callable[[SampleRecord], None]
ErrorCallback = Callable[[str, Exception], None]


@dataclass
class CapabilityProbeResult:
    modality: str
    available: bool
    backend: str
    privilege_required: str = "unprivileged"
    details: dict[str, Any] | None = None
    error: str | None = None


class BaseCollector(ABC):
    """Abstract async telemetry collector."""

    modality: str
    backend: str

    def __init__(
        self,
        *,
        device_id: str,
        hasher: IdentifierHasher,
        hz: float | None = None,
    ) -> None:
        self.device_id = device_id
        self.hasher = hasher
        self.hz = hz
        self._seq = 0

    def next_record(self, data: dict[str, Any]) -> SampleRecord:
        self._seq += 1
        return SampleRecord.now(
            device_id=self.device_id,
            modality=self.modality,
            seq=self._seq,
            data=data,
        )

    @abstractmethod
    def probe(self) -> CapabilityProbeResult:
        """Check whether this collector can run on the current machine."""

    @abstractmethod
    async def run(
        self,
        emit: EmitCallback,
        stop_event: asyncio.Event,
        on_error: ErrorCallback | None = None,
    ) -> None:
        """Stream telemetry samples until stop_event is set."""


class PollingCollector(BaseCollector):
    """Collector that polls a synchronous read_sample() method on a fixed cadence."""

    def __init__(
        self,
        *,
        device_id: str,
        hasher: IdentifierHasher,
        hz: float,
    ) -> None:
        if hz <= 0:
            raise ValueError(f"hz must be positive, got {hz}")
        super().__init__(device_id=device_id, hasher=hasher, hz=hz)
        self._period_s = 1.0 / hz

    @abstractmethod
    def read_sample(self) -> dict[str, Any] | None:
        """Read one sample payload synchronously (runs in worker thread)."""

    async def run(
        self,
        emit: EmitCallback,
        stop_event: asyncio.Event,
        on_error: ErrorCallback | None = None,
    ) -> None:
        next_tick = time.monotonic()
        while not stop_event.is_set():
            try:
                payload = await asyncio.to_thread(self.read_sample)
                if payload is not None:
                    emit(self.next_record(payload))
            except Exception as exc:  # noqa: BLE001
                if on_error is not None:
                    on_error(self.modality, exc)

            next_tick += self._period_s
            now = time.monotonic()
            # Avoid catching up infinitely if a poll stalls.
            if next_tick < now - self._period_s:
                next_tick = now + self._period_s
            delay = max(0.0, next_tick - now)
            if delay > 0:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=delay)
                except TimeoutError:
                    pass
