from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tomllib

from diagvul.modeling.infer.prompts import PromptLock, load_prompt_lock


EVALUATION_CONTRACT_SCHEMA = "diagvul.evaluation-contract.v1"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
IDENTIFIER_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


@dataclass(frozen=True)
class ResultContract:
    schema_version: str
    artifact_mode: str


@dataclass(frozen=True)
class TaskContract:
    schema_version: str
    name: str
    config_path: Path
    configured_path: str
    sha256: str


@dataclass(frozen=True)
class PromptContract:
    lock_path: Path
    configured_path: str
    lock_sha256: str
    identity_sha256: str
    lock: PromptLock


@dataclass(frozen=True)
class DatasetContract:
    fingerprint: str
    split: str
    rows: int
    positive_count: int
    negative_count: int


@dataclass(frozen=True)
class StrategyContract:
    strategy_id: str
    outcome_kind: str
    score_semantics: str


@dataclass(frozen=True)
class EvaluationContract:
    config_path: Path
    config_sha256: str
    schema_version: str
    name: str
    result: ResultContract
    task: TaskContract
    prompt: PromptContract
    dataset: DatasetContract
    strategy: StrategyContract
    identity_sha256: str


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _check_keys(
    value: Mapping[str, Any],
    *,
    location: str,
    required: set[str],
) -> None:
    missing = sorted(required - set(value))
    unknown = sorted(set(value) - required)
    if missing or unknown:
        raise ValueError(
            f"{location} keys mismatch: missing={missing}, unknown={unknown}"
        )


def _table(value: Any, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{location} must be a table")
    return value


def _string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise TypeError(f"{location} must be a non-empty, trimmed string")
    return value


def _identifier(value: Any, location: str) -> str:
    result = _string(value, location)
    if not IDENTIFIER_PATTERN.fullmatch(result):
        raise ValueError(
            f"{location} must contain only lowercase letters, numbers, '.', '_' or '-'"
        )
    return result


def _sha256(value: Any, location: str) -> str:
    result = _string(value, location)
    if not SHA256_PATTERN.fullmatch(result):
        raise ValueError(f"{location} must be a lowercase SHA-256 digest")
    return result


def _nonnegative_int(value: Any, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TypeError(f"{location} must be a non-negative integer")
    return value


def _positive_int(value: Any, location: str) -> int:
    result = _nonnegative_int(value, location)
    if result == 0:
        raise ValueError(f"{location} must be positive")
    return result


def _project_file(project_root: Path, raw: Any, location: str) -> tuple[Path, str]:
    configured = _string(raw, location)
    configured_path = Path(configured)
    if configured_path.is_absolute():
        raise ValueError(f"{location} must be project-relative")
    path = (project_root / configured_path).resolve()
    try:
        path.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(f"{location} must stay inside the project root") from exc
    if not path.is_file():
        raise FileNotFoundError(f"{location} does not exist: {path}")
    return path, configured_path.as_posix()


def _require_project_config(path: Path, project_root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(
            "evaluation contract config must stay inside the project root"
        ) from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"evaluation contract config not found: {resolved}")
    return resolved


def _load_task_identity(path: Path) -> tuple[str, str]:
    try:
        with path.open("rb") as handle:
            value = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"invalid task config TOML: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise TypeError(f"task config must be a TOML table: {path}")
    schema_version = value.get("schema_version")
    name = value.get("name")
    return (
        _string(schema_version, "referenced task.schema_version"),
        _string(name, "referenced task.name"),
    )


def load_evaluation_contract(
    path: Path,
    project_root: Path,
) -> EvaluationContract:
    project_root = project_root.resolve()
    if not project_root.is_dir():
        raise NotADirectoryError(f"project root not found: {project_root}")
    path = _require_project_config(path, project_root)
    try:
        with path.open("rb") as handle:
            raw = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"invalid evaluation contract TOML: {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise TypeError("evaluation contract must be a TOML table")
    _check_keys(
        raw,
        location="evaluation contract",
        required={
            "schema_version",
            "name",
            "result",
            "task",
            "prompt",
            "dataset",
            "strategy",
        },
    )
    schema_version = _string(raw["schema_version"], "schema_version")
    if schema_version != EVALUATION_CONTRACT_SCHEMA:
        raise ValueError(
            "unsupported evaluation contract schema: "
            f"expected={EVALUATION_CONTRACT_SCHEMA!r}, actual={schema_version!r}"
        )
    name = _identifier(raw["name"], "name")

    raw_result = _table(raw["result"], "result")
    _check_keys(
        raw_result,
        location="result",
        required={"schema_version", "artifact_mode"},
    )
    result = ResultContract(
        schema_version=_string(raw_result["schema_version"], "result.schema_version"),
        artifact_mode=_identifier(raw_result["artifact_mode"], "result.artifact_mode"),
    )
    if result.artifact_mode != "formal_inference":
        raise ValueError("result.artifact_mode must be 'formal_inference'")

    raw_task = _table(raw["task"], "task")
    _check_keys(
        raw_task,
        location="task",
        required={"schema_version", "name", "config_path", "sha256"},
    )
    task_path, task_configured_path = _project_file(
        project_root,
        raw_task["config_path"],
        "task.config_path",
    )
    task_sha256 = _sha256(raw_task["sha256"], "task.sha256")
    actual_task_sha256 = file_sha256(task_path)
    if actual_task_sha256 != task_sha256:
        raise ValueError(
            "task config SHA-256 mismatch: "
            f"expected={task_sha256}, actual={actual_task_sha256}"
        )
    task_schema = _string(raw_task["schema_version"], "task.schema_version")
    task_name = _string(raw_task["name"], "task.name")
    referenced_task_schema, referenced_task_name = _load_task_identity(task_path)
    if (referenced_task_schema, referenced_task_name) != (task_schema, task_name):
        raise ValueError(
            "task contract identity disagrees with the referenced task config: "
            f"contract={(task_schema, task_name)!r}, "
            f"referenced={(referenced_task_schema, referenced_task_name)!r}"
        )
    task = TaskContract(
        schema_version=task_schema,
        name=task_name,
        config_path=task_path,
        configured_path=task_configured_path,
        sha256=task_sha256,
    )

    raw_prompt = _table(raw["prompt"], "prompt")
    _check_keys(
        raw_prompt,
        location="prompt",
        required={"lock_path", "lock_sha256", "identity_sha256"},
    )
    prompt_path, prompt_configured_path = _project_file(
        project_root,
        raw_prompt["lock_path"],
        "prompt.lock_path",
    )
    prompt_lock_sha256 = _sha256(raw_prompt["lock_sha256"], "prompt.lock_sha256")
    actual_prompt_lock_sha256 = file_sha256(prompt_path)
    if actual_prompt_lock_sha256 != prompt_lock_sha256:
        raise ValueError(
            "prompt lock SHA-256 mismatch: "
            f"expected={prompt_lock_sha256}, actual={actual_prompt_lock_sha256}"
        )
    prompt_identity_sha256 = _sha256(
        raw_prompt["identity_sha256"], "prompt.identity_sha256"
    )
    prompt_lock = load_prompt_lock(prompt_path, project_root)
    if prompt_lock.identity_sha256 != prompt_identity_sha256:
        raise ValueError(
            "prompt identity SHA-256 mismatch: "
            f"expected={prompt_identity_sha256}, "
            f"actual={prompt_lock.identity_sha256}"
        )
    prompt = PromptContract(
        lock_path=prompt_path,
        configured_path=prompt_configured_path,
        lock_sha256=prompt_lock_sha256,
        identity_sha256=prompt_identity_sha256,
        lock=prompt_lock,
    )

    raw_dataset = _table(raw["dataset"], "dataset")
    _check_keys(
        raw_dataset,
        location="dataset",
        required={
            "fingerprint",
            "split",
            "rows",
            "positive_count",
            "negative_count",
        },
    )
    dataset = DatasetContract(
        fingerprint=_string(raw_dataset["fingerprint"], "dataset.fingerprint"),
        split=_identifier(raw_dataset["split"], "dataset.split"),
        rows=_positive_int(raw_dataset["rows"], "dataset.rows"),
        positive_count=_nonnegative_int(
            raw_dataset["positive_count"], "dataset.positive_count"
        ),
        negative_count=_nonnegative_int(
            raw_dataset["negative_count"], "dataset.negative_count"
        ),
    )
    if dataset.positive_count + dataset.negative_count != dataset.rows:
        raise ValueError(
            "dataset positive_count + negative_count must equal dataset.rows"
        )

    raw_strategy = _table(raw["strategy"], "strategy")
    _check_keys(
        raw_strategy,
        location="strategy",
        required={"id", "outcome_kind", "score_semantics"},
    )
    strategy = StrategyContract(
        strategy_id=_identifier(raw_strategy["id"], "strategy.id"),
        outcome_kind=_identifier(raw_strategy["outcome_kind"], "strategy.outcome_kind"),
        score_semantics=_identifier(
            raw_strategy["score_semantics"], "strategy.score_semantics"
        ),
    )

    identity = {
        "schema_version": schema_version,
        "name": name,
        "result": {
            "schema_version": result.schema_version,
            "artifact_mode": result.artifact_mode,
        },
        "task": {
            "schema_version": task.schema_version,
            "name": task.name,
            "config_path": task.configured_path,
            "sha256": task.sha256,
        },
        "prompt": {
            "lock_path": prompt.configured_path,
            "lock_sha256": prompt.lock_sha256,
            "identity_sha256": prompt.identity_sha256,
        },
        "dataset": {
            "fingerprint": dataset.fingerprint,
            "split": dataset.split,
            "rows": dataset.rows,
            "positive_count": dataset.positive_count,
            "negative_count": dataset.negative_count,
        },
        "strategy": {
            "id": strategy.strategy_id,
            "outcome_kind": strategy.outcome_kind,
            "score_semantics": strategy.score_semantics,
        },
    }
    return EvaluationContract(
        config_path=path,
        config_sha256=file_sha256(path),
        schema_version=schema_version,
        name=name,
        result=result,
        task=task,
        prompt=prompt,
        dataset=dataset,
        strategy=strategy,
        identity_sha256=canonical_json_sha256(identity),
    )
