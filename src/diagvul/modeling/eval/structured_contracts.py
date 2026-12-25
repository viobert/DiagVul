from __future__ import annotations

import hashlib
import json
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from diagvul.modeling.infer.cohorts import load_cohort_manifest
from diagvul.modeling.infer.config import load_task_config
from diagvul.modeling.infer.prompts import load_prompt_lock


STRUCTURED_EVALUATION_CONTRACT_SCHEMA = "diagvul.structured-evaluation-contract.v2"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class FileIdentity:
    path: Path
    configured_path: str
    sha256: str


@dataclass(frozen=True, slots=True)
class PromptIdentity:
    lock: FileIdentity
    source: FileIdentity
    identity_sha256: str
    placeholder: str
    input_field: str
    transform: str


@dataclass(frozen=True, slots=True)
class ResultIdentity:
    prediction_schema_version: str
    metadata_schema_version: str
    metrics_schema_version: str
    sample_score_schema_version: str
    artifact_mode: str


@dataclass(frozen=True, slots=True)
class RecipeIdentity:
    file: FileIdentity
    schema_version: str
    name: str
    raw: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class TaskIdentity:
    file: FileIdentity
    schema_version: str
    name: str
    mode: str
    strategy_id: str
    max_protocol_corrections: int


@dataclass(frozen=True, slots=True)
class ProtocolIdentity:
    protocol_id: str
    schema_sha256: str
    structured_outputs_backend: str
    requires_return_token_ids: bool
    sample_return_token_ids: bool


@dataclass(frozen=True, slots=True)
class DatasetIdentity:
    relative_path: str
    fingerprint: str
    split: str
    rows: int
    columns: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class SelectionIdentity:
    mode: str
    manifest: FileIdentity
    manifest_name: str
    cohort_name: str
    count: int
    index_sequence_sha256: str
    id_sequence_sha256: str


@dataclass(frozen=True, slots=True)
class RuntimeIdentity:
    resolved_schema_version: str
    protocol_schema_version: str
    execution_schema_version: str
    model_verification: str
    thinking_enabled: bool
    reasoning_effort: str
    reasoning_parser: str
    model_weights_hashed: bool
    sample_io_schema_version: str
    serving: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class ScoringResources:
    profile: FileIdentity
    cwe_graph: FileIdentity


@dataclass(frozen=True, slots=True)
class StructuredEvaluationContract:
    source: FileIdentity
    schema_version: str
    name: str
    result: ResultIdentity
    recipe: RecipeIdentity
    task: TaskIdentity
    initial_prompt: PromptIdentity
    correction_prompt: PromptIdentity
    protocol: ProtocolIdentity
    generation: Mapping[str, Any]
    dataset: DatasetIdentity
    selection: SelectionIdentity
    runtime: RuntimeIdentity
    scoring: ScoringResources
    identity_sha256: str


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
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


def _exact_keys(
    value: Mapping[str, Any],
    *,
    location: str,
    expected: set[str],
) -> None:
    missing = sorted(expected - set(value))
    unknown = sorted(set(value) - expected)
    if missing or unknown:
        raise ValueError(
            f"{location} keys mismatch: missing={missing}, unknown={unknown}"
        )


def _table(value: Any, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{location} must be a TOML table")
    return value


def _string(value: Any, location: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or value != value.strip():
        raise TypeError(f"{location} must be a stripped string")
    if not allow_empty and not value:
        raise ValueError(f"{location} must not be empty")
    return value


def _sha256(value: Any, location: str) -> str:
    result = _string(value, location)
    if SHA256_PATTERN.fullmatch(result) is None:
        raise ValueError(f"{location} must be a lowercase SHA-256")
    return result


def _integer(value: Any, location: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise TypeError(f"{location} must be an integer >= {minimum}")
    return value


def _boolean(value: Any, location: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{location} must be boolean")
    return value


def _assert_exact(actual: Any, expected: Any, location: str) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise ValueError(f"{location} must be an object")
        _exact_keys(actual, location=location, expected=set(expected))
        for key, value in expected.items():
            _assert_exact(actual[key], value, f"{location}.{key}")
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"{location} array changed")
        for index, value in enumerate(expected):
            _assert_exact(actual[index], value, f"{location}[{index}]")
        return
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(
            f"{location} changed: expected={expected!r}, actual={actual!r}"
        )


def _project_file(
    project_root: Path,
    raw_path: Any,
    expected_sha256: Any,
    location: str,
) -> FileIdentity:
    configured_path = Path(_string(raw_path, f"{location}.path"))
    if configured_path.is_absolute() or ".." in configured_path.parts:
        raise ValueError(f"{location}.path must be project-relative")
    path = (project_root / configured_path).resolve()
    try:
        path.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(f"{location}.path escapes the project") from exc
    if not path.is_file():
        raise FileNotFoundError(f"{location} not found: {path}")
    expected = _sha256(expected_sha256, f"{location}.sha256")
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(
            f"{location} SHA-256 mismatch: expected={expected}, actual={actual}"
        )
    return FileIdentity(
        path=path,
        configured_path=configured_path.as_posix(),
        sha256=actual,
    )


def _prompt_identity(
    raw: Any,
    *,
    project_root: Path,
    location: str,
) -> PromptIdentity:
    table = _table(raw, location)
    _exact_keys(
        table,
        location=location,
        expected={
            "lock_path",
            "lock_sha256",
            "source_path",
            "source_sha256",
            "identity_sha256",
            "placeholder",
            "input_field",
            "transform",
        },
    )
    lock = _project_file(
        project_root,
        table["lock_path"],
        table["lock_sha256"],
        f"{location}.lock",
    )
    source = _project_file(
        project_root,
        table["source_path"],
        table["source_sha256"],
        f"{location}.source",
    )
    identity_sha256 = _sha256(
        table["identity_sha256"],
        f"{location}.identity_sha256",
    )
    prompt_lock = load_prompt_lock(lock.path, project_root)
    actual = {
        "source_path": prompt_lock.source_path,
        "source_sha256": prompt_lock.source_sha256,
        "identity_sha256": prompt_lock.identity_sha256,
        "placeholder": prompt_lock.binding.placeholder,
        "input_field": prompt_lock.binding.input_field,
        "transform": prompt_lock.binding.transform,
    }
    expected = {
        "source_path": source.path,
        "source_sha256": source.sha256,
        "identity_sha256": identity_sha256,
        "placeholder": _string(table["placeholder"], f"{location}.placeholder"),
        "input_field": _string(table["input_field"], f"{location}.input_field"),
        "transform": _string(table["transform"], f"{location}.transform"),
    }
    _assert_exact(actual, expected, f"{location} referenced prompt lock")
    return PromptIdentity(
        lock=lock,
        source=source,
        identity_sha256=identity_sha256,
        placeholder=expected["placeholder"],
        input_field=expected["input_field"],
        transform=expected["transform"],
    )


def load_structured_evaluation_contract(
    path: Path,
    expected_sha256: str,
    project_root: Path,
) -> StructuredEvaluationContract:
    project_root = project_root.resolve()
    if not project_root.is_dir():
        raise NotADirectoryError(f"project root not found: {project_root}")
    path = path.resolve()
    try:
        relative_contract_path = path.relative_to(project_root).as_posix()
    except ValueError as exc:
        raise ValueError("contract must stay inside the project") from exc
    if not path.is_file():
        raise FileNotFoundError(f"structured evaluation contract not found: {path}")
    expected_sha256 = _sha256(expected_sha256, "contract expected SHA-256")
    actual_sha256 = file_sha256(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            "structured evaluation contract SHA-256 mismatch: "
            f"expected={expected_sha256}, actual={actual_sha256}"
        )
    try:
        with path.open("rb") as handle:
            raw = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"invalid structured evaluation contract: {path}") from exc
    _exact_keys(
        raw,
        location="contract",
        expected={
            "schema_version",
            "name",
            "result",
            "recipe",
            "task",
            "prompts",
            "protocol",
            "generation",
            "dataset",
            "selection",
            "runtime",
            "scoring",
        },
    )
    schema_version = _string(raw["schema_version"], "contract.schema_version")
    if schema_version != STRUCTURED_EVALUATION_CONTRACT_SCHEMA:
        raise ValueError(
            "unsupported structured evaluation contract schema: "
            f"{schema_version!r}"
        )
    name = _string(raw["name"], "contract.name")

    result_raw = _table(raw["result"], "contract.result")
    _exact_keys(
        result_raw,
        location="contract.result",
        expected={
            "prediction_schema_version",
            "metadata_schema_version",
            "metrics_schema_version",
            "sample_score_schema_version",
            "artifact_mode",
        },
    )
    result = ResultIdentity(
        prediction_schema_version=_string(
            result_raw["prediction_schema_version"],
            "contract.result.prediction_schema_version",
        ),
        metadata_schema_version=_string(
            result_raw["metadata_schema_version"],
            "contract.result.metadata_schema_version",
        ),
        metrics_schema_version=_string(
            result_raw["metrics_schema_version"],
            "contract.result.metrics_schema_version",
        ),
        sample_score_schema_version=_string(
            result_raw["sample_score_schema_version"],
            "contract.result.sample_score_schema_version",
        ),
        artifact_mode=_string(
            result_raw["artifact_mode"],
            "contract.result.artifact_mode",
        ),
    )

    recipe_raw = _table(raw["recipe"], "contract.recipe")
    recipe_keys = {
        "config_path",
        "sha256",
        "schema_version",
        "name",
        "task_config_path",
        "dataset_relative_path",
        "expected_dataset_fingerprint",
        "expected_split_rows",
        "split",
        "cohort_manifest_path",
        "cohort_manifest_sha256",
    }
    _exact_keys(recipe_raw, location="contract.recipe", expected=recipe_keys)
    recipe_file = _project_file(
        project_root,
        recipe_raw["config_path"],
        recipe_raw["sha256"],
        "contract.recipe.config",
    )
    with recipe_file.path.open("rb") as handle:
        referenced_recipe = tomllib.load(handle)
    recipe_expected = {
        key: recipe_raw[key]
        for key in recipe_keys - {"config_path", "sha256"}
    }
    _assert_exact(referenced_recipe, recipe_expected, "referenced recipe")
    recipe = RecipeIdentity(
        file=recipe_file,
        schema_version=_string(
            recipe_raw["schema_version"], "contract.recipe.schema_version"
        ),
        name=_string(recipe_raw["name"], "contract.recipe.name"),
        raw=MappingProxyType(dict(referenced_recipe)),
    )

    task_raw = _table(raw["task"], "contract.task")
    _exact_keys(
        task_raw,
        location="contract.task",
        expected={
            "config_path",
            "sha256",
            "schema_version",
            "name",
            "mode",
            "strategy_id",
            "max_protocol_corrections",
        },
    )
    task_file = _project_file(
        project_root,
        task_raw["config_path"],
        task_raw["sha256"],
        "contract.task.config",
    )
    task_config = load_task_config(task_file.path, project_root)
    task_expected = {
        "schema_version": _string(
            task_raw["schema_version"], "contract.task.schema_version"
        ),
        "name": _string(task_raw["name"], "contract.task.name"),
        "mode": _string(task_raw["mode"], "contract.task.mode"),
        "strategy_id": _string(
            task_raw["strategy_id"], "contract.task.strategy_id"
        ),
        "max_protocol_corrections": _integer(
            task_raw["max_protocol_corrections"],
            "contract.task.max_protocol_corrections",
        ),
    }
    task_actual = {
        key: getattr(task_config, key) for key in task_expected
    }
    _assert_exact(task_actual, task_expected, "referenced task identity")
    task = TaskIdentity(file=task_file, **task_expected)

    prompts_raw = _table(raw["prompts"], "contract.prompts")
    _exact_keys(
        prompts_raw,
        location="contract.prompts",
        expected={"initial", "correction"},
    )
    initial_prompt = _prompt_identity(
        prompts_raw["initial"],
        project_root=project_root,
        location="contract.prompts.initial",
    )
    correction_prompt = _prompt_identity(
        prompts_raw["correction"],
        project_root=project_root,
        location="contract.prompts.correction",
    )
    _assert_exact(
        task_config.prompt.lock.config_path,
        initial_prompt.lock.path,
        "task initial prompt path",
    )
    _assert_exact(
        task_config.correction_prompt.lock.config_path,
        correction_prompt.lock.path,
        "task correction prompt path",
    )

    protocol_raw = _table(raw["protocol"], "contract.protocol")
    _exact_keys(
        protocol_raw,
        location="contract.protocol",
        expected={
            "id",
            "schema_sha256",
            "structured_outputs_backend",
            "requires_return_token_ids",
            "sample_return_token_ids",
        },
    )
    protocol = ProtocolIdentity(
        protocol_id=_string(protocol_raw["id"], "contract.protocol.id"),
        schema_sha256=_sha256(
            protocol_raw["schema_sha256"], "contract.protocol.schema_sha256"
        ),
        structured_outputs_backend=_string(
            protocol_raw["structured_outputs_backend"],
            "contract.protocol.structured_outputs_backend",
        ),
        requires_return_token_ids=_boolean(
            protocol_raw["requires_return_token_ids"],
            "contract.protocol.requires_return_token_ids",
        ),
        sample_return_token_ids=_boolean(
            protocol_raw["sample_return_token_ids"],
            "contract.protocol.sample_return_token_ids",
        ),
    )

    generation_raw = _table(raw["generation"], "contract.generation")
    _assert_exact(
        task_config.generation.to_dict(),
        generation_raw,
        "task generation",
    )
    generation = MappingProxyType(dict(generation_raw))

    dataset_raw = _table(raw["dataset"], "contract.dataset")
    _exact_keys(
        dataset_raw,
        location="contract.dataset",
        expected={"relative_path", "fingerprint", "split", "rows", "columns"},
    )
    columns_raw = _table(dataset_raw["columns"], "contract.dataset.columns")
    _exact_keys(
        columns_raw,
        location="contract.dataset.columns",
        expected={"id", "source_id", "code", "label", "issues"},
    )
    columns = MappingProxyType(
        {
            key: _string(value, f"contract.dataset.columns.{key}")
            for key, value in columns_raw.items()
        }
    )
    dataset = DatasetIdentity(
        relative_path=_string(
            dataset_raw["relative_path"], "contract.dataset.relative_path"
        ),
        fingerprint=_string(
            dataset_raw["fingerprint"], "contract.dataset.fingerprint"
        ),
        split=_string(dataset_raw["split"], "contract.dataset.split"),
        rows=_integer(dataset_raw["rows"], "contract.dataset.rows", minimum=1),
        columns=columns,
    )

    selection_raw = _table(raw["selection"], "contract.selection")
    _exact_keys(
        selection_raw,
        location="contract.selection",
        expected={
            "mode",
            "manifest_path",
            "manifest_sha256",
            "manifest_name",
            "cohort_name",
            "count",
            "index_sequence_sha256",
            "id_sequence_sha256",
        },
    )
    manifest_file = _project_file(
        project_root,
        selection_raw["manifest_path"],
        selection_raw["manifest_sha256"],
        "contract.selection.manifest",
    )
    manifest = load_cohort_manifest(manifest_file.path, manifest_file.sha256)
    cohort_name = _string(
        selection_raw["cohort_name"], "contract.selection.cohort_name"
    )
    cohort = manifest.select(cohort_name)
    selection = SelectionIdentity(
        mode=_string(selection_raw["mode"], "contract.selection.mode"),
        manifest=manifest_file,
        manifest_name=_string(
            selection_raw["manifest_name"],
            "contract.selection.manifest_name",
        ),
        cohort_name=cohort_name,
        count=_integer(selection_raw["count"], "contract.selection.count", minimum=1),
        index_sequence_sha256=_sha256(
            selection_raw["index_sequence_sha256"],
            "contract.selection.index_sequence_sha256",
        ),
        id_sequence_sha256=_sha256(
            selection_raw["id_sequence_sha256"],
            "contract.selection.id_sequence_sha256",
        ),
    )
    manifest_expected = {
        "name": selection.manifest_name,
        "relative_path": dataset.relative_path,
        "split": dataset.split,
        "fingerprint": dataset.fingerprint,
        "rows": dataset.rows,
        "cohort_name": selection.cohort_name,
        "count": selection.count,
        "index_sequence_sha256": selection.index_sequence_sha256,
        "id_sequence_sha256": selection.id_sequence_sha256,
    }
    manifest_actual = {
        "name": manifest.name,
        "relative_path": manifest.dataset.relative_path,
        "split": manifest.dataset.split,
        "fingerprint": manifest.dataset.fingerprint,
        "rows": manifest.dataset.row_count,
        "cohort_name": cohort.name,
        "count": cohort.count,
        "index_sequence_sha256": cohort.index_sequence_sha256,
        "id_sequence_sha256": cohort.id_sequence_sha256,
    }
    _assert_exact(manifest_actual, manifest_expected, "contract cohort identity")

    recipe_links = {
        "task_config_path": task.file.configured_path,
        "dataset_relative_path": dataset.relative_path,
        "expected_dataset_fingerprint": dataset.fingerprint,
        "expected_split_rows": dataset.rows,
        "split": dataset.split,
        "cohort_manifest_path": selection.manifest.configured_path,
        "cohort_manifest_sha256": selection.manifest.sha256,
    }
    _assert_exact(
        {key: recipe.raw[key] for key in recipe_links},
        recipe_links,
        "contract recipe links",
    )

    runtime_raw = _table(raw["runtime"], "contract.runtime")
    _exact_keys(
        runtime_raw,
        location="contract.runtime",
        expected={
            "resolved_schema_version",
            "protocol_schema_version",
            "execution_schema_version",
            "model_verification",
            "thinking_enabled",
            "reasoning_effort",
            "reasoning_parser",
            "model_weights_hashed",
            "sample_io_schema_version",
            "serving",
        },
    )
    serving_raw = _table(runtime_raw["serving"], "contract.runtime.serving")
    _exact_keys(
        serving_raw,
        location="contract.runtime.serving",
        expected={
            "prefix_caching",
            "mamba_cache_mode",
            "generation_config",
            "language_model_only",
        },
    )
    runtime = RuntimeIdentity(
        resolved_schema_version=_string(
            runtime_raw["resolved_schema_version"],
            "contract.runtime.resolved_schema_version",
        ),
        protocol_schema_version=_string(
            runtime_raw["protocol_schema_version"],
            "contract.runtime.protocol_schema_version",
        ),
        execution_schema_version=_string(
            runtime_raw["execution_schema_version"],
            "contract.runtime.execution_schema_version",
        ),
        model_verification=_string(
            runtime_raw["model_verification"],
            "contract.runtime.model_verification",
        ),
        thinking_enabled=_boolean(
            runtime_raw["thinking_enabled"],
            "contract.runtime.thinking_enabled",
        ),
        reasoning_effort=_string(
            runtime_raw["reasoning_effort"],
            "contract.runtime.reasoning_effort",
            allow_empty=True,
        ),
        reasoning_parser=_string(
            runtime_raw["reasoning_parser"],
            "contract.runtime.reasoning_parser",
            allow_empty=True,
        ),
        model_weights_hashed=_boolean(
            runtime_raw["model_weights_hashed"],
            "contract.runtime.model_weights_hashed",
        ),
        sample_io_schema_version=_string(
            runtime_raw["sample_io_schema_version"],
            "contract.runtime.sample_io_schema_version",
        ),
        serving=MappingProxyType(dict(serving_raw)),
    )

    scoring_raw = _table(raw["scoring"], "contract.scoring")
    _exact_keys(
        scoring_raw,
        location="contract.scoring",
        expected={
            "profile_path",
            "profile_sha256",
            "cwe_graph_path",
            "cwe_graph_sha256",
        },
    )
    scoring = ScoringResources(
        profile=_project_file(
            project_root,
            scoring_raw["profile_path"],
            scoring_raw["profile_sha256"],
            "contract.scoring.profile",
        ),
        cwe_graph=_project_file(
            project_root,
            scoring_raw["cwe_graph_path"],
            scoring_raw["cwe_graph_sha256"],
            "contract.scoring.cwe_graph",
        ),
    )

    return StructuredEvaluationContract(
        source=FileIdentity(path, relative_contract_path, actual_sha256),
        schema_version=schema_version,
        name=name,
        result=result,
        recipe=recipe,
        task=task,
        initial_prompt=initial_prompt,
        correction_prompt=correction_prompt,
        protocol=protocol,
        generation=generation,
        dataset=dataset,
        selection=selection,
        runtime=runtime,
        scoring=scoring,
        identity_sha256=canonical_json_sha256(raw),
    )


__all__ = [
    "DatasetIdentity",
    "FileIdentity",
    "PromptIdentity",
    "ProtocolIdentity",
    "RecipeIdentity",
    "ResultIdentity",
    "RuntimeIdentity",
    "STRUCTURED_EVALUATION_CONTRACT_SCHEMA",
    "ScoringResources",
    "SelectionIdentity",
    "StructuredEvaluationContract",
    "TaskIdentity",
    "canonical_json_sha256",
    "file_sha256",
    "load_structured_evaluation_contract",
]
