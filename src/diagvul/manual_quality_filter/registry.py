from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


EXPECTED_FIELDS = {
    "sample_id",
    "source_id",
    "label",
    "code",
    "decision",
    "decided_at",
    "note",
}
SUPPORTED_DECISIONS = {"exclude"}


@dataclass(frozen=True)
class LowQualitySample:
    sample_id: str
    source_id: str
    label: bool
    code: str
    decision: str
    decided_at: str
    note: str


def _require_str(value: Any, *, field: str, sample_hint: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{sample_hint}: `{field}` must be a non-empty string.")
    return value


def _require_bool(value: Any, *, field: str, sample_hint: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{sample_hint}: `{field}` must be a boolean.")
    return value


def load_low_quality_samples(path: Path) -> list[LowQualitySample]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Manual quality filter table not found: {path}")

    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: top-level YAML value must be a mapping.")
    raw_samples = payload.get("samples")
    if not isinstance(raw_samples, list):
        raise ValueError(f"{path}: `samples` must be a list.")

    samples: list[LowQualitySample] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_samples, start=1):
        sample_hint = f"{path}: samples[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{sample_hint} must be a mapping.")
        extra_fields = set(raw) - EXPECTED_FIELDS
        missing_fields = EXPECTED_FIELDS - set(raw)
        if missing_fields:
            raise ValueError(f"{sample_hint}: missing fields: {sorted(missing_fields)}")
        if extra_fields:
            raise ValueError(f"{sample_hint}: unknown fields: {sorted(extra_fields)}")

        sample_id = _require_str(raw["sample_id"], field="sample_id", sample_hint=sample_hint)
        if sample_id in seen_ids:
            raise ValueError(f"{sample_hint}: duplicate sample_id `{sample_id}`.")
        seen_ids.add(sample_id)

        decision = _require_str(raw["decision"], field="decision", sample_hint=sample_hint)
        if decision not in SUPPORTED_DECISIONS:
            raise ValueError(
                f"{sample_hint}: unsupported decision `{decision}`; "
                f"expected one of {sorted(SUPPORTED_DECISIONS)}."
            )

        samples.append(
            LowQualitySample(
                sample_id=sample_id,
                source_id=_require_str(raw["source_id"], field="source_id", sample_hint=sample_hint),
                label=_require_bool(raw["label"], field="label", sample_hint=sample_hint),
                code=_require_str(raw["code"], field="code", sample_hint=sample_hint),
                decision=decision,
                decided_at=_require_str(raw["decided_at"], field="decided_at", sample_hint=sample_hint),
                note=_require_str(raw["note"], field="note", sample_hint=sample_hint),
            )
        )

    return samples
