from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping


COHORT_MANIFEST_SCHEMA_VERSION = "diagvul.inference-cohort.v1"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _exact_keys(
    value: Mapping[str, Any], *, location: str, expected: set[str]
) -> None:
    missing = sorted(expected - set(value))
    unknown = sorted(set(value) - expected)
    if missing or unknown:
        raise ValueError(
            f"{location} keys mismatch: missing={missing}, unknown={unknown}"
        )


def _object(value: Any, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{location} must be an object")
    return value


def _string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise TypeError(f"{location} must be a non-empty stripped string")
    return value


def _positive_integer(value: Any, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise TypeError(f"{location} must be an integer >= 1")
    return value


def _ordered_nonnegative_integers(value: Any, location: str) -> tuple[int, ...]:
    if (
        not isinstance(value, list)
        or not value
        or any(
            isinstance(item, bool) or not isinstance(item, int) or item < 0
            for item in value
        )
        or len(value) != len(set(value))
    ):
        raise ValueError(
            f"{location} must be a non-empty unique non-negative integer array"
        )
    return tuple(value)


def _sha256(value: Any, location: str) -> str:
    parsed = _string(value, location)
    if not SHA256_PATTERN.fullmatch(parsed):
        raise ValueError(f"{location} must be a lowercase SHA-256")
    return parsed


@dataclass(frozen=True, slots=True)
class CohortDataset:
    relative_path: str
    split: str
    fingerprint: str
    row_count: int


@dataclass(frozen=True, slots=True)
class Cohort:
    name: str
    count: int
    ordered_dataset_indices: tuple[int, ...]
    ordered_ids: tuple[int, ...]
    index_sequence_sha256: str
    id_sequence_sha256: str


@dataclass(frozen=True, slots=True)
class CohortManifest:
    path: Path
    sha256: str
    name: str
    dataset: CohortDataset
    cohorts: Mapping[str, Cohort]

    def select(self, name: str) -> Cohort:
        try:
            return self.cohorts[name]
        except KeyError as exc:
            raise ValueError(
                f"unknown cohort {name!r}; available={sorted(self.cohorts)!r}"
            ) from exc


def load_cohort_manifest(path: Path, expected_sha256: str) -> CohortManifest:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"cohort manifest not found: {path}")
    expected_sha256 = _sha256(expected_sha256, "cohort manifest SHA-256")
    actual_sha256 = file_sha256(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            "cohort manifest SHA-256 mismatch: "
            f"expected={expected_sha256}, actual={actual_sha256}"
        )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid cohort manifest JSON: {path}") from exc
    root = _object(raw, "cohort manifest")
    _exact_keys(
        root,
        location="cohort manifest",
        expected={"schema_version", "name", "dataset", "cohorts"},
    )
    if root["schema_version"] != COHORT_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            "cohort manifest schema mismatch: "
            f"expected={COHORT_MANIFEST_SCHEMA_VERSION!r}, "
            f"actual={root['schema_version']!r}"
        )
    manifest_name = _string(root["name"], "cohort manifest.name")

    dataset_raw = _object(root["dataset"], "cohort manifest.dataset")
    _exact_keys(
        dataset_raw,
        location="cohort manifest.dataset",
        expected={"relative_path", "split", "fingerprint", "row_count"},
    )
    relative_path = _string(
        dataset_raw["relative_path"], "cohort manifest.dataset.relative_path"
    )
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(
            "cohort manifest.dataset.relative_path must be a safe relative path"
        )
    dataset = CohortDataset(
        relative_path=relative.as_posix(),
        split=_string(dataset_raw["split"], "cohort manifest.dataset.split"),
        fingerprint=_string(
            dataset_raw["fingerprint"], "cohort manifest.dataset.fingerprint"
        ),
        row_count=_positive_integer(
            dataset_raw["row_count"], "cohort manifest.dataset.row_count"
        ),
    )

    cohorts_raw = _object(root["cohorts"], "cohort manifest.cohorts")
    if not cohorts_raw:
        raise ValueError("cohort manifest.cohorts must not be empty")
    parsed_cohorts: dict[str, Cohort] = {}
    for raw_name, raw_cohort in cohorts_raw.items():
        name = _string(raw_name, "cohort manifest.cohorts key")
        item = _object(raw_cohort, f"cohort manifest.cohorts.{name}")
        _exact_keys(
            item,
            location=f"cohort manifest.cohorts.{name}",
            expected={
                "count",
                "ordered_dataset_indices",
                "ordered_ids",
                "index_sequence_sha256",
                "id_sequence_sha256",
            },
        )
        count = _positive_integer(
            item["count"], f"cohort manifest.cohorts.{name}.count"
        )
        indices = _ordered_nonnegative_integers(
            item["ordered_dataset_indices"],
            f"cohort manifest.cohorts.{name}.ordered_dataset_indices",
        )
        ordered_ids = _ordered_nonnegative_integers(
            item["ordered_ids"],
            f"cohort manifest.cohorts.{name}.ordered_ids",
        )
        if len(indices) != count or len(ordered_ids) != count:
            raise ValueError(
                f"cohort manifest.cohorts.{name} count does not match its arrays"
            )
        index_sha256 = _sha256(
            item["index_sequence_sha256"],
            f"cohort manifest.cohorts.{name}.index_sequence_sha256",
        )
        id_sha256 = _sha256(
            item["id_sequence_sha256"],
            f"cohort manifest.cohorts.{name}.id_sequence_sha256",
        )
        actual_index_sha256 = canonical_json_sha256(list(indices))
        actual_id_sha256 = canonical_json_sha256(list(ordered_ids))
        if actual_index_sha256 != index_sha256:
            raise ValueError(
                f"cohort manifest.cohorts.{name} index sequence SHA-256 mismatch"
            )
        if actual_id_sha256 != id_sha256:
            raise ValueError(
                f"cohort manifest.cohorts.{name} ID sequence SHA-256 mismatch"
            )
        if any(index >= dataset.row_count for index in indices):
            raise ValueError(
                f"cohort manifest.cohorts.{name} contains an out-of-range index"
            )
        parsed_cohorts[name] = Cohort(
            name=name,
            count=count,
            ordered_dataset_indices=indices,
            ordered_ids=ordered_ids,
            index_sequence_sha256=index_sha256,
            id_sequence_sha256=id_sha256,
        )
    return CohortManifest(
        path=path,
        sha256=actual_sha256,
        name=manifest_name,
        dataset=dataset,
        cohorts=MappingProxyType(parsed_cohorts),
    )


__all__ = [
    "COHORT_MANIFEST_SCHEMA_VERSION",
    "Cohort",
    "CohortDataset",
    "CohortManifest",
    "canonical_json_sha256",
    "file_sha256",
    "load_cohort_manifest",
]
