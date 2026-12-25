"""Strict configuration for building scoped annotation candidates."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import re
from typing import Any, Mapping

import yaml

from diagvul.common.resources import resource_path

from diagvul.collection.config import (
    DateRange,
    _as_mapping,
    _expand_path,
    _positive_int,
    _reject_unknown,
    _required_string,
    _utc_iso,
)


CANDIDATE_BUILD_CONFIG_SCHEMA_VERSION = (
    "cvedata_collect.candidate_build.config.v1"
)
DEFAULT_CANDIDATE_BUILD_CONFIG_PATH = resource_path(
    "configs/cvedata_collect/candidate_build.example.yaml"
)
DEFAULT_TOKENIZER_NAME = "gpt2"
DEFAULT_MAX_SRC_TOKENS = 12_000
DEFAULT_NONVUL_PER_CVE = 7
DEFAULT_NONVUL_TARGET_MIN = 5
DEFAULT_MAX_WORKERS = 16

_COLLECTION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_UTC_ISO = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z$"
)
_ALLOWED_KEYS = {
    "schema_version",
    "data_root",
    "rollup_collection_id",
    "date_start",
    "date_end",
    "tokenizer_name",
    "max_src_tokens",
    "nonvul_per_cve",
    "nonvul_target_min",
    "max_workers",
}
_REQUIRED_KEYS = {
    "data_root",
    "rollup_collection_id",
    "date_start",
    "date_end",
}


def _strict_utc_iso(value: Any, field: str) -> datetime:
    text = _required_string(value, field)
    if not _UTC_ISO.fullmatch(text):
        raise ValueError(
            f"`{field}` must be a strict UTC ISO datetime ending in `Z`: {value!r}."
        )
    try:
        parsed = datetime.fromisoformat(f"{text[:-1]}+00:00")
    except ValueError as exc:
        raise ValueError(
            f"`{field}` is not a valid UTC ISO datetime: {value!r}."
        ) from exc
    if parsed.utcoffset() is None or parsed.utcoffset().total_seconds() != 0:
        raise ValueError(f"`{field}` must use UTC: {value!r}.")
    return parsed.astimezone(timezone.utc)


@dataclass(frozen=True, slots=True)
class CandidateBuildConfig:
    """Immutable policy for one rollup-scoped candidate build."""

    data_root: Path
    rollup_collection_id: str
    date_start: datetime
    date_end: datetime
    tokenizer_name: str = DEFAULT_TOKENIZER_NAME
    max_src_tokens: int = DEFAULT_MAX_SRC_TOKENS
    nonvul_per_cve: int = DEFAULT_NONVUL_PER_CVE
    nonvul_target_min: int = DEFAULT_NONVUL_TARGET_MIN
    max_workers: int = DEFAULT_MAX_WORKERS
    schema_version: str = CANDIDATE_BUILD_CONFIG_SCHEMA_VERSION

    def validate(self) -> None:
        if self.schema_version != CANDIDATE_BUILD_CONFIG_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported candidate-build config `{self.schema_version}`; "
                f"expected `{CANDIDATE_BUILD_CONFIG_SCHEMA_VERSION}`."
            )
        if not isinstance(self.data_root, Path) or not self.data_root.is_absolute():
            raise ValueError(f"`data_root` must be an absolute path: {self.data_root}")
        if (
            not isinstance(self.rollup_collection_id, str)
            or not _COLLECTION_ID.fullmatch(self.rollup_collection_id)
        ):
            raise ValueError(
                f"Invalid `rollup_collection_id`: {self.rollup_collection_id!r}."
            )
        for field, value in (
            ("date_start", self.date_start),
            ("date_end", self.date_end),
        ):
            if not isinstance(value, datetime) or value.tzinfo is None:
                raise ValueError(f"`{field}` must be a timezone-aware datetime.")
            if value.utcoffset() is None or value.utcoffset().total_seconds() != 0:
                raise ValueError(f"`{field}` must use UTC.")
        self.date_range.validate()
        if _required_string(self.tokenizer_name, "tokenizer_name") != "gpt2":
            raise ValueError("`tokenizer_name` must remain `gpt2` for this contract.")
        max_src_tokens = _positive_int(self.max_src_tokens, "max_src_tokens")
        if max_src_tokens > DEFAULT_MAX_SRC_TOKENS:
            raise ValueError("`max_src_tokens` must not exceed 12000.")
        nonvul_per_cve = _positive_int(self.nonvul_per_cve, "nonvul_per_cve")
        if nonvul_per_cve != DEFAULT_NONVUL_PER_CVE:
            raise ValueError("`nonvul_per_cve` must remain 7 for this contract.")
        target_min = _positive_int(self.nonvul_target_min, "nonvul_target_min")
        if target_min != DEFAULT_NONVUL_TARGET_MIN:
            raise ValueError("`nonvul_target_min` must remain 5 for this contract.")
        if target_min > nonvul_per_cve:  # pragma: no cover - fixed policy invariant
            raise ValueError("`nonvul_target_min` must not exceed `nonvul_per_cve`.")
        _positive_int(self.max_workers, "max_workers")

    @property
    def date_range(self) -> DateRange:
        return DateRange(start=self.date_start, end=self.date_end)

    @property
    def rollup_dir(self) -> Path:
        self.validate()
        return self.data_root / "processed" / self.rollup_collection_id

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "data_root": str(self.data_root),
            "rollup_collection_id": self.rollup_collection_id,
            "date_start": _utc_iso(self.date_start),
            "date_end": _utc_iso(self.date_end),
            "tokenizer_name": self.tokenizer_name,
            "max_src_tokens": self.max_src_tokens,
            "nonvul_per_cve": self.nonvul_per_cve,
            "nonvul_target_min": self.nonvul_target_min,
            "max_workers": self.max_workers,
        }

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
        *,
        env: Mapping[str, str] | None = None,
    ) -> CandidateBuildConfig:
        environment = os.environ if env is None else env
        raw = dict(_as_mapping(value, "candidate-build config"))
        _reject_unknown(raw, _ALLOWED_KEYS, "candidate-build config")
        missing = sorted(_REQUIRED_KEYS - set(raw))
        if missing:
            raise ValueError(f"Missing candidate-build config keys: {missing}")
        result = cls(
            schema_version=_required_string(
                raw.get(
                    "schema_version", CANDIDATE_BUILD_CONFIG_SCHEMA_VERSION
                ),
                "schema_version",
            ),
            data_root=_expand_path(raw["data_root"], "data_root", environment),
            rollup_collection_id=_required_string(
                raw["rollup_collection_id"], "rollup_collection_id"
            ),
            date_start=_strict_utc_iso(raw["date_start"], "date_start"),
            date_end=_strict_utc_iso(raw["date_end"], "date_end"),
            tokenizer_name=_required_string(
                raw.get("tokenizer_name", DEFAULT_TOKENIZER_NAME),
                "tokenizer_name",
            ),
            max_src_tokens=_positive_int(
                raw.get("max_src_tokens", DEFAULT_MAX_SRC_TOKENS),
                "max_src_tokens",
            ),
            nonvul_per_cve=_positive_int(
                raw.get("nonvul_per_cve", DEFAULT_NONVUL_PER_CVE),
                "nonvul_per_cve",
            ),
            nonvul_target_min=_positive_int(
                raw.get("nonvul_target_min", DEFAULT_NONVUL_TARGET_MIN),
                "nonvul_target_min",
            ),
            max_workers=_positive_int(
                raw.get("max_workers", DEFAULT_MAX_WORKERS), "max_workers"
            ),
        )
        result.validate()
        return result


def load_candidate_build_config(
    path: str | Path | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> CandidateBuildConfig:
    """Load a strict flat YAML mapping, optionally applying CLI overrides."""

    config_path = (
        DEFAULT_CANDIDATE_BUILD_CONFIG_PATH if path is None else Path(path)
    )
    if not config_path.is_file():
        raise FileNotFoundError(f"Candidate-build config not found: {config_path}")
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw = dict(_as_mapping(loaded, "candidate-build config"))
    raw.update(dict(overrides or {}))
    return CandidateBuildConfig.from_mapping(raw, env=env)


__all__ = [
    "CANDIDATE_BUILD_CONFIG_SCHEMA_VERSION",
    "CandidateBuildConfig",
    "DEFAULT_CANDIDATE_BUILD_CONFIG_PATH",
    "load_candidate_build_config",
]
