"""Privacy-by-design identifier hashing and leak detection for Shimmersense.

Raw MAC addresses, BSSIDs, BLE device addresses, and SSIDs must never be written
to session logs or committed to git. All identifying strings are HMAC-SHA256 hashed
with a local deployment salt (stored outside the repository) so stationary emitters
remain consistent across sessions and devices sharing the same salt without exposing
raw addresses.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
from pathlib import Path

SALT_ENV_VAR = "SHIMMERSENSE_SALT"
DEFAULT_SALT_PATH = Path.home() / ".config" / "shimmersense" / "salt"

# Matches standard colon- or hyphen-delimited 6-byte MAC addresses
_MAC_RE = re.compile(
    r"(?<![0-9a-fA-F])(?:[0-9a-fA-F]{2}[:-]){5}[0-9a-fA-F]{2}(?![0-9a-fA-F])"
)


class IdentifierHasher:
    """Deterministic local HMAC-SHA256 hasher for radio/device identifiers."""

    def __init__(self, salt: str | None = None, salt_path: Path | None = None) -> None:
        self._salt_path = salt_path or DEFAULT_SALT_PATH
        if salt is not None:
            self._salt = salt.strip()
        else:
            self._salt = self._load_or_create_salt()
        self._key = self._salt.encode("utf-8")

    def _load_or_create_salt(self) -> str:
        env_salt = os.environ.get(SALT_ENV_VAR, "").strip()
        if env_salt:
            return env_salt

        if self._salt_path.exists():
            content = self._salt_path.read_text(encoding="utf-8").strip()
            if content:
                return content

        self._salt_path.parent.mkdir(parents=True, exist_ok=True)
        new_salt = secrets.token_hex(32)
        self._salt_path.write_text(new_salt + "\n", encoding="utf-8")
        try:
            os.chmod(self._salt_path, 0o600)
        except OSError:
            # Windows may ignore POSIX chmod semantics.
            pass
        return new_salt

    @property
    def salt_fingerprint(self) -> str:
        """Non-reversible 8-hex-char fingerprint to verify salt consistency across devices."""
        digest = hashlib.sha256(f"shimmersense-salt-fp:{self._salt}".encode()).hexdigest()
        return digest[:8]

    def hash_id(self, namespace: str, raw_value: str | None, *, normalize_mac: bool = False) -> str | None:
        """Return a stable, non-reversible `<namespace>_<12hex>` identifier."""
        if raw_value is None:
            return None
        cleaned = raw_value.strip()
        if not cleaned:
            return None
        if normalize_mac:
            cleaned = cleaned.lower().replace("-", ":")
        msg = f"{namespace}:{cleaned}".encode()
        digest = hmac.new(self._key, msg, hashlib.sha256).hexdigest()
        return f"{namespace}_{digest[:12]}"

    def hash_bssid(self, bssid: str | None) -> str | None:
        return self.hash_id("bssid", bssid, normalize_mac=True)

    def hash_ssid(self, ssid: str | None) -> str | None:
        return self.hash_id("ssid", ssid)

    def hash_ble_addr(self, address: str | None) -> str | None:
        return self.hash_id("ble", address, normalize_mac=True)

    def hash_name(self, name: str | None) -> str | None:
        return self.hash_id("name", name)

    def hash_hostname(self, hostname: str | None) -> str | None:
        return self.hash_id("host", hostname)


def find_privacy_leaks(text: str) -> list[str]:
    """Scan serialized text for accidental raw MAC addresses or unhashed identifiers."""
    leaks: list[str] = []
    for match in _MAC_RE.finditer(text):
        leaks.append(f"raw_mac:{match.group(0)}")
    return leaks
