from __future__ import annotations

from types import MappingProxyType
from typing import Final

from .base import OutputProtocol
from .localization_json import (
    LOCALIZATION_JSON_PROTOCOL_ID,
    LocalizationJsonProtocol,
)
from .structured_vulnerability_json import (
    STRUCTURED_VULNERABILITY_MULTI_JSON_PROTOCOL_ID,
    STRUCTURED_VULNERABILITY_SINGLE_JSON_PROTOCOL_ID,
    StructuredVulnerabilityJsonProtocol,
)


_PROTOCOLS: Final = MappingProxyType(
    {
        LOCALIZATION_JSON_PROTOCOL_ID: LocalizationJsonProtocol(),
        STRUCTURED_VULNERABILITY_SINGLE_JSON_PROTOCOL_ID: (
            StructuredVulnerabilityJsonProtocol("single")
        ),
        STRUCTURED_VULNERABILITY_MULTI_JSON_PROTOCOL_ID: (
            StructuredVulnerabilityJsonProtocol("multi")
        ),
    }
)


def output_protocol_ids() -> tuple[str, ...]:
    """Return the immutable, deterministic set of supported protocol IDs."""

    return tuple(sorted(_PROTOCOLS))


def get_output_protocol(protocol_id: str) -> OutputProtocol:
    """Resolve a protocol from the closed built-in registry.

    Unknown IDs are configuration errors and therefore fail immediately.  The
    module intentionally exposes no runtime registration hook.
    """

    if not isinstance(protocol_id, str):
        raise TypeError("protocol_id must be a string")
    if not protocol_id or protocol_id != protocol_id.strip():
        raise ValueError("protocol_id must be a non-empty stripped string")
    try:
        return _PROTOCOLS[protocol_id]
    except KeyError as exc:
        raise KeyError(
            f"unknown output protocol {protocol_id!r}; "
            f"available={output_protocol_ids()!r}"
        ) from exc
