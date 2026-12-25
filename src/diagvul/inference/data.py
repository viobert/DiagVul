from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml
from datasets import Dataset, DatasetDict, load_from_disk

from .config import FIXED_REFERENCE_PROFILE, ISSUE_MATCHING_PROFILES, RunConfig, canonical_json, sha256_file, sha256_json


@dataclass(frozen=True, slots=True)
class Sample:
    dataset_index: int
    selection_position: int
    row: dict[str, Any]

    @property
    def id(self) -> Any:
        return self.row["id"]

    @property
    def code(self) -> str:
        value = self.row["code"]
        if not isinstance(value, str) or not value:
            raise ValueError(f"dataset index {self.dataset_index}: code must be non-empty text")
        return value

    @property
    def line_count(self) -> int:
        return len(self.code.splitlines())


def load_dataset(config: RunConfig) -> Dataset:
    dataset_path = config.path(str(config.dataset["path"]))
    loaded = load_from_disk(str(dataset_path))
    split = str(config.dataset["split"])
    if not isinstance(loaded, DatasetDict) or split not in loaded:
        raise ValueError(f"{dataset_path}: expected DatasetDict split {split!r}")
    dataset = loaded[split]
    expected_rows = int(config.dataset["rows"])
    if len(dataset) != expected_rows:
        raise ValueError(
            f"{dataset_path}[{split}]: rows={len(dataset)}, expected={expected_rows}"
        )
    fingerprint = getattr(dataset, "_fingerprint", None)
    expected_fingerprint = str(config.dataset["fingerprint"])
    if fingerprint != expected_fingerprint:
        raise ValueError(
            f"{dataset_path}[{split}]: fingerprint={fingerprint!r}, "
            f"expected={expected_fingerprint!r}"
        )
    required = {"id", "source_id", "code", "label"}
    if config.task == "structured_vulnerability":
        required.add("info_vul")
    missing = sorted(required - set(dataset.column_names))
    if missing:
        raise ValueError(f"{dataset_path}[{split}]: missing columns {missing}")
    ids = set()
    positives = 0
    for index, row in enumerate(dataset):
        if "split" in row and row["split"] != split:
            raise ValueError(f"dataset index {index}: row split conflicts with locked split")
        if type(row["label"]) is not bool:
            raise TypeError(f"dataset index {index}: label must be bool")
        if not isinstance(row["code"], str) or not row["code"]:
            raise ValueError(f"dataset index {index}: code must be non-empty text")
        if row["id"] in ids:
            raise ValueError(f"dataset index {index}: duplicate id {row['id']!r}")
        ids.add(row["id"])
        positives += row["label"]
    for field, actual in (("positive_count", positives), ("negative_count", len(dataset) - positives)):
        if field in config.dataset and config.dataset[field] != actual:
            raise ValueError(f"{dataset_path}[{split}]: {field}={actual}, expected={config.dataset[field]}")
    return dataset


def _binary_smoke_indices(dataset: Dataset, count: int) -> list[int]:
    if count not in {2, 4}:
        raise ValueError("binary deterministic smoke contract requires 2 or 4 rows")
    by_label: dict[bool, list[tuple[int, int]]] = {False: [], True: []}
    for index, row in enumerate(dataset):
        label = row["label"]
        if type(label) is not bool:
            raise TypeError(f"dataset index {index}: label must be bool")
        code = row["code"]
        if not isinstance(code, str) or not code:
            raise ValueError(f"dataset index {index}: code must be non-empty text")
        by_label[label].append((len(code), index))
    selected: list[int] = []
    for label in (False, True):
        ranked = sorted(by_label[label])
        if len(ranked) < count:
            raise ValueError(f"not enough label={label} rows for smoke")
        positions = (
            (len(ranked) // 2,)
            if count == 2
            else (len(ranked) // 4, (3 * len(ranked)) // 4)
        )
        selected.extend(ranked[position][1] for position in positions)
    return selected


def _cohort_indices(config: RunConfig, dataset: Dataset) -> tuple[list[int], dict[str, Any]]:
    cohort_config = config.raw["cohort_manifest"]
    path = config.path(str(cohort_config["path"]))
    expected_sha = str(cohort_config["sha256"])
    actual_sha = sha256_file(path)
    if actual_sha != expected_sha:
        raise ValueError(f"{path}: sha256={actual_sha}, expected={expected_sha}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "diagvul.inference-cohort.v1":
        raise ValueError(f"{path}: unsupported cohort schema")
    dataset_lock = manifest.get("dataset")
    if not isinstance(dataset_lock, dict):
        raise ValueError(f"{path}: dataset lock must be an object")
    expected_dataset = {
        "split": config.dataset["split"],
        "fingerprint": config.dataset["fingerprint"],
        "row_count": len(dataset),
    }
    for key, value in expected_dataset.items():
        if dataset_lock.get(key) != value:
            raise ValueError(
                f"{path}: dataset.{key}={dataset_lock.get(key)!r}, expected={value!r}"
            )
    cohort_name = str(cohort_config.get("cohort", "main"))
    cohorts = manifest.get("cohorts")
    cohort = cohorts.get(cohort_name) if isinstance(cohorts, dict) else None
    if not isinstance(cohort, dict):
        raise ValueError(f"{path}: missing cohort {cohort_name!r}")
    indices = cohort.get("ordered_dataset_indices")
    if not isinstance(indices, list) or any(
        isinstance(index, bool) or not isinstance(index, int) for index in indices
    ):
        raise ValueError(f"{path}: cohort indices must be integers")
    if cohort.get("count") != len(indices):
        raise ValueError(f"{path}: cohort count does not match index count")
    if len(indices) != len(set(indices)):
        raise ValueError(f"{path}: duplicate cohort dataset index")
    if any(index < 0 or index >= len(dataset) for index in indices):
        raise ValueError(f"{path}: cohort dataset index out of range")
    multi_issue = config.raw.get("evaluation", {}).get("profile") in ISSUE_MATCHING_PROFILES
    for index in indices:
        row = dataset[index]
        issues = row["info_vul"]
        if row["label"] is not True or not isinstance(issues, list) or not issues:
            raise ValueError(f"{path}: dataset index {index} violates vulnerable cohort")
        if not multi_issue and len(issues) != 1:
            raise ValueError(
                f"{path}: dataset index {index} violates vulnerable single-issue cohort"
            )
        if multi_issue:
            # Validate evidence before any provider call, without selecting a target.
            from .multi_issue import match_issue
            match_issue(issues, [], [])
            line_count = len(row["code"].splitlines())
            if any(entry["line"] > line_count for issue in issues for entry in issue["line_localization"]):
                raise ValueError(f"{path}: dataset index {index} has out-of-bounds reference lines")
    if config.raw.get("evaluation", {}).get("profile") == FIXED_REFERENCE_PROFILE:
        from .fixed_reference import validate_population
        validate_population(config, dataset, indices)
    identity = {
        "path": str(cohort_config["path"]),
        "sha256": actual_sha,
        "name": manifest.get("name"),
        "cohort": cohort_name,
        "count": len(indices),
        "ordered_dataset_indices_sha256": sha256_json(indices),
        "ordered_ids_sha256": sha256_json([dataset[index]["id"] for index in indices]),
    }
    return indices, identity


def select_samples(
    config: RunConfig,
    dataset: Dataset,
    *,
    smoke_count: int | None,
) -> tuple[list[Sample], dict[str, Any]]:
    if config.task == "binary_semantic":
        formal_indices = list(range(len(dataset)))
        cohort_identity: dict[str, Any] = {
            "kind": "full_split",
            "count": len(formal_indices),
            "ordered_dataset_indices_sha256": sha256_json(formal_indices),
        }
        indices = (
            _binary_smoke_indices(dataset, smoke_count)
            if smoke_count is not None
            else formal_indices
        )
    else:
        formal_indices, cohort_identity = _cohort_indices(config, dataset)
        if smoke_count is None:
            indices = formal_indices
        else:
            if smoke_count not in {2, 4}:
                raise ValueError(
                    "structured deterministic smoke contract requires 2 or 4 rows"
                )
            positions = (
                [0, len(formal_indices) - 1]
                if smoke_count == 2
                else [0, 1, len(formal_indices) // 2, len(formal_indices) - 1]
            )
            indices = [formal_indices[position] for position in positions]
    samples = [
        Sample(
            dataset_index=index,
            selection_position=position,
            row=dict(dataset[index]),
        )
        for position, index in enumerate(indices)
    ]
    selection = {
        "kind": "deterministic_smoke" if smoke_count is not None else "formal",
        "count": len(samples),
        "ordered_dataset_indices": indices,
        "ordered_dataset_indices_sha256": sha256_json(indices),
        "ordered_ids_sha256": sha256_json([sample.id for sample in samples]),
        "formal_cohort": cohort_identity,
    }
    return samples, selection


def load_prompt(config: RunConfig, prompt_config: dict[str, Any]) -> list[dict[str, str]]:
    path = config.path(str(prompt_config["path"]))
    actual_sha = sha256_file(path)
    expected_sha = str(prompt_config["sha256"])
    if actual_sha != expected_sha:
        raise ValueError(f"{path}: sha256={actual_sha}, expected={expected_sha}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: prompt must be a non-empty message list")
    messages: list[dict[str, str]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict) or set(item) != {"role", "content"}:
            raise ValueError(f"{path}[{index}]: expected exactly role/content")
        role, content = item["role"], item["content"]
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            raise ValueError(f"{path}[{index}]: invalid role/content")
        messages.append({"role": role, "content": content})
    return messages


def render_messages(
    template: list[dict[str, str]],
    *,
    placeholder: str,
    value: str,
) -> list[dict[str, str]]:
    occurrences = sum(message["content"].count(placeholder) for message in template)
    if occurrences != 1:
        raise ValueError(
            f"prompt placeholder {placeholder!r} occurs {occurrences} times, expected 1"
        )
    return [
        {"role": message["role"], "content": message["content"].replace(placeholder, value)}
        for message in template
    ]


def transform_code(code: str, transform: str) -> str:
    if transform == "raw":
        return code
    if transform == "line_numbered_unpadded":
        return "\n".join(
            f"{line_number} | {line}"
            for line_number, line in enumerate(code.splitlines(), start=1)
        )
    raise ValueError(f"unsupported prompt transform {transform!r}")


def prompt_sha256(messages: Iterable[dict[str, str]]) -> str:
    return sha256_json(list(messages))


__all__ = [
    "Sample",
    "load_dataset",
    "load_prompt",
    "prompt_sha256",
    "render_messages",
    "select_samples",
    "transform_code",
]
