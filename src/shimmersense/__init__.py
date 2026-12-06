"""Shimmersense: multi-modal environmental sensing from stock consumer device chips."""

from shimmersense.privacy import IdentifierHasher, find_privacy_leaks
from shimmersense.schema import (
    MODALITY_NAMES,
    SCHEMA_VERSION,
    DeviceInfo,
    JsonlStreamWriter,
    PrivacyInfo,
    SampleRecord,
    SessionContext,
    SessionManifest,
    StreamInfo,
)

__version__ = "0.1.0"

__all__ = [
    "MODALITY_NAMES",
    "SCHEMA_VERSION",
    "DeviceInfo",
    "IdentifierHasher",
    "JsonlStreamWriter",
    "PrivacyInfo",
    "SampleRecord",
    "SessionContext",
    "SessionManifest",
    "StreamInfo",
    "__version__",
    "find_privacy_leaks",
]
