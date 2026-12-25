from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any


ARCHITECTURE_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
TARGET_PATTERN = re.compile(
    r"^(infer\.vllm_models(?:\.[A-Za-z_][A-Za-z0-9_]*)+)"
    r":([A-Za-z_][A-Za-z0-9_]*)$"
)


def validate_model_class_overrides(
    value: Any,
    *,
    location: str,
) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{location} must be an object/table")
    normalized: dict[str, str] = {}
    for architecture, target in value.items():
        if (
            not isinstance(architecture, str)
            or ARCHITECTURE_PATTERN.fullmatch(architecture) is None
        ):
            raise ValueError(
                f"{location} architecture keys must be Python class names"
            )
        if not isinstance(target, str) or target != target.strip():
            raise TypeError(f"{location}.{architecture} must be a stripped string")
        if TARGET_PATTERN.fullmatch(target) is None:
            raise ValueError(
                f"{location}.{architecture} must reference a tracked "
                "diagvul.modeling.infer.vllm_models module as 'module:ClassName'"
            )
        normalized[architecture] = target
    return {key: normalized[key] for key in sorted(normalized)}


__all__ = ["validate_model_class_overrides"]
