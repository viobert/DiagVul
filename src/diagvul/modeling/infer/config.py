from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import tomllib

from diagvul.modeling.infer.cohorts import load_cohort_manifest
from diagvul.modeling.infer.model_class_overrides import validate_model_class_overrides
from diagvul.modeling.infer.prompts import PROMPT_LOCK_SCHEMA_V2, PromptLock, load_prompt_lock
from diagvul.modeling.infer.source_provenance import (
    assert_source_provenance_current,
    validate_source_provenance,
)
from diagvul.modeling.infer.task_requirements import (
    BINARY_TASK_SCHEMA_VERSION,
    GENERATION_FIELDS,
    STRUCTURED_VULNERABILITY_TASK_SCHEMA_VERSION,
    supported_task_schemas,
    task_requirements,
)

SUPPORTED_TASK_SCHEMAS = supported_task_schemas()
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True)
class DatasetSpec:
    id_column: str
    source_id_column: str
    code_column: str
    label_column: str
    splits: tuple[str, ...]

    @property
    def required_columns(self) -> frozenset[str]:
        return frozenset(
            (
                self.id_column,
                self.source_id_column,
                self.code_column,
                self.label_column,
            )
        )


@dataclass(frozen=True)
class StructuredDatasetSpec(DatasetSpec):
    issues_column: str

    @property
    def required_columns(self) -> frozenset[str]:
        return super().required_columns | frozenset((self.issues_column,))


@dataclass(frozen=True)
class PromptSpec:
    system_path: Path
    user_path: Path
    code_placeholder: str
    add_line_numbers: bool
    lock: PromptLock | None = None

    @property
    def lock_path(self) -> Path | None:
        return None if self.lock is None else self.lock.config_path


@dataclass(frozen=True)
class ClassSpec:
    positive: str
    negative: str
    threshold: float

    @property
    def values(self) -> tuple[str, str]:
        return self.positive, self.negative

    @property
    def mapping(self) -> dict[str, str]:
        return {"positive": self.positive, "negative": self.negative}


@dataclass(frozen=True)
class OutputLabelSpec:
    positive: str
    negative: str

    @property
    def values(self) -> tuple[str, str]:
        return self.positive, self.negative

    def by_class(self, classes: ClassSpec) -> dict[str, str]:
        return {classes.positive: self.positive, classes.negative: self.negative}


@dataclass(frozen=True)
class GenerationSpec:
    n: int
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float
    frequency_penalty: float
    repetition_penalty: float
    max_tokens: int
    min_tokens: int
    logprobs: bool
    top_logprobs: int
    structured_choice: bool

    def to_dict(self) -> dict[str, Any]:
        return {field: getattr(self, field) for field in GENERATION_FIELDS}


@dataclass(frozen=True)
class TaskConfig:
    config_path: Path
    schema_version: str
    name: str
    dataset: DatasetSpec
    prompt: PromptSpec
    classes: ClassSpec
    output_labels: OutputLabelSpec
    generation: GenerationSpec
    strategy_id: str


@dataclass(frozen=True)
class StructuredVulnerabilityTaskConfig:
    config_path: Path
    schema_version: str
    name: str
    dataset: StructuredDatasetSpec
    prompt: PromptSpec
    generation: GenerationSpec
    strategy_id: str
    mode: str
    correction_prompt: PromptSpec
    max_protocol_corrections: int


InferenceTaskConfig = TaskConfig | StructuredVulnerabilityTaskConfig


@dataclass(frozen=True)
class RuntimeConfig:
    project_root: Path
    config_path: Path
    resolved_config_path: Path | None
    resolved_config_sha256: str | None
    runtime_protocol_sha256: str | None
    runtime_execution_sha256: str | None
    task: InferenceTaskConfig
    experiment_version: str
    run_id: str
    dataset_path: Path
    expected_dataset_fingerprint: str
    expected_split_rows: int
    split: str
    offset: int
    limit: int | None
    selection_mode: str
    selection_indices: tuple[int, ...]
    positive_count: int
    negative_count: int
    selection_seed: int
    model_path: Path
    tokenizer_path: Path
    model_root: Path
    model_revision: str
    tokenizer_revision: str
    model_manifest_path: Path
    model_manifest_sha256: str
    served_model_name: str
    max_model_len: int
    data_parallel_size: int
    tensor_parallel_size: int
    api_server_count: int
    vllm_dtype: str
    data_parallel_backend: str
    max_num_seqs: int
    max_num_batched_tokens: int
    gpu_memory_utilization: float
    logprobs_mode: str
    prefix_caching: bool
    mamba_cache_mode: str
    language_model_only: bool
    vllm_generation_config: str
    hf_overrides: dict[str, Any]
    model_class_overrides: dict[str, str]
    cuda_devices: tuple[str, ...]
    nccl_net: str
    base_url: str
    tmp_root: Path
    output_path: Path
    client_log_path: Path
    concurrency: int
    queue_factor: int
    seed: int
    retries: int
    retry_base_seconds: float
    retryable_status_codes: frozenset[int]
    connect_timeout: float
    read_timeout: float
    write_timeout: float
    pool_timeout: float
    keepalive_expiry: float
    http2: bool
    flush_every: int
    progress_every: int
    local_files_only: bool
    trust_remote_code: bool
    chat_template_kwargs: dict[str, Any]
    model_verification: str
    thinking_enabled: bool
    reasoning_effort: str | None
    reasoning_parser: str | None
    selection_ids: tuple[int, ...] = ()
    cohort_manifest_path: Path | None = None
    cohort_manifest_sha256: str | None = None
    cohort_manifest_name: str | None = None
    cohort_name: str | None = None
    cohort_count: int = 0
    cohort_index_sequence_sha256: str | None = None
    cohort_id_sequence_sha256: str | None = None
    run_purpose: str | None = None
    artifact_mode: str = "formal_inference"
    source_provenance: Mapping[str, Any] | None = None
    base_served_model_name: str | None = None
    lora_adapter_path: Path | None = None
    lora_adapter_name: str | None = None
    lora_adapter_manifest_path: Path | None = None
    lora_adapter_manifest_sha256: str | None = None
    lora_max_rank: int | None = None
    lora_dtype: str | None = None

    @property
    def lora_enabled(self) -> bool:
        return self.lora_adapter_path is not None


def resolve_project_path(project_root: Path, raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def require_project_path(project_root: Path, path: Path) -> Path:
    try:
        path.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(
            f"configured output path must stay inside project root: {path}"
        ) from exc
    if path == project_root:
        raise ValueError("configured output path must not be the project root itself")
    return path


def _table(value: Any, section: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{section} must be a TOML table")
    return value


def _check_keys(
    table: Mapping[str, Any],
    *,
    section: str,
    required: set[str],
    optional: set[str] | None = None,
) -> None:
    optional = optional or set()
    missing = sorted(required - set(table))
    unknown = sorted(set(table) - required - optional)
    if missing:
        raise ValueError(f"{section} is missing keys: {missing}")
    if unknown:
        raise ValueError(f"{section} contains unknown keys: {unknown}")


def _string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{field} must be a non-empty string")
    return value.strip()


def _boolean(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{field} must be true or false")
    return value


def _integer(value: Any, field: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise TypeError(f"{field} must be an integer >= {minimum}")
    return value


def _number(
    value: Any,
    field: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    maximum_inclusive: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be numeric")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{field} must be finite")
    if minimum is not None and parsed < minimum:
        raise ValueError(f"{field} must be >= {minimum}")
    if maximum is not None:
        invalid = parsed > maximum if maximum_inclusive else parsed >= maximum
        if invalid:
            operator = "<=" if maximum_inclusive else "<"
            raise ValueError(f"{field} must be {operator} {maximum}")
    return parsed


def _load_prompt_spec(
    raw: Any,
    *,
    project_root: Path,
    section: str,
    roles: tuple[str, ...],
    input_field: str,
    transform: str,
) -> PromptSpec:
    prompt_raw = _table(raw, section)
    _check_keys(prompt_raw, section=section, required={"lock_path"})
    prompt_lock_path = resolve_project_path(
        project_root,
        _string(prompt_raw["lock_path"], f"{section}.lock_path"),
    )
    prompt_lock = load_prompt_lock(prompt_lock_path, project_root)
    if prompt_lock.schema_version != PROMPT_LOCK_SCHEMA_V2:
        raise ValueError(f"{section} requires a diagvul.prompt-lock.v2 source")
    actual_roles = tuple(message.role for message in prompt_lock.messages)
    if actual_roles != roles:
        raise ValueError(
            f"{section} roles changed: expected={roles!r}, actual={actual_roles!r}"
        )
    if prompt_lock.source_path is None:
        raise ValueError(f"{section} prompt-lock.v2 must resolve one messages source")
    binding = prompt_lock.binding
    if binding.input_field != input_field or binding.transform != transform:
        raise ValueError(
            f"{section} binding changed: expected input_field={input_field!r}, "
            f"transform={transform!r}; actual input_field={binding.input_field!r}, "
            f"transform={binding.transform!r}"
        )
    return PromptSpec(
        system_path=prompt_lock.source_path,
        user_path=prompt_lock.source_path,
        code_placeholder=binding.placeholder,
        add_line_numbers=transform in {"line_numbered", "line_numbered_unpadded"},
        lock=prompt_lock,
    )


def _load_dataset_spec(raw: Any, *, structured: bool) -> DatasetSpec:
    dataset_raw = _table(raw, "dataset")
    required = {
        "id_column",
        "source_id_column",
        "code_column",
        "label_column",
        "splits",
    }
    if structured:
        required.add("issues_column")
    _check_keys(dataset_raw, section="dataset", required=required)
    raw_splits = dataset_raw["splits"]
    if not isinstance(raw_splits, list) or not raw_splits:
        raise TypeError("dataset.splits must be a non-empty string array")
    splits = tuple(_string(item, "dataset.splits[]") for item in raw_splits)
    if len(set(splits)) != len(splits):
        raise ValueError("dataset.splits must not contain duplicates")
    common = {
        "id_column": _string(dataset_raw["id_column"], "dataset.id_column"),
        "source_id_column": _string(
            dataset_raw["source_id_column"], "dataset.source_id_column"
        ),
        "code_column": _string(dataset_raw["code_column"], "dataset.code_column"),
        "label_column": _string(dataset_raw["label_column"], "dataset.label_column"),
        "splits": splits,
    }
    if structured:
        dataset: DatasetSpec = StructuredDatasetSpec(
            **common,
            issues_column=_string(
                dataset_raw["issues_column"], "dataset.issues_column"
            ),
        )
        if dataset.issues_column != "info_vul":
            raise ValueError(
                "structured-vulnerability-task.v1 requires "
                "dataset.issues_column='info_vul'"
            )
    else:
        dataset = DatasetSpec(**common)
    if len(dataset.required_columns) != (5 if structured else 4):
        raise ValueError("dataset column names must be distinct")
    return dataset


def _load_generation_spec(raw: Any) -> GenerationSpec:
    generation_raw = _table(raw, "generation")
    _check_keys(
        generation_raw,
        section="generation",
        required=set(GENERATION_FIELDS),
    )
    generation = GenerationSpec(
        n=_integer(generation_raw["n"], "generation.n", minimum=1),
        temperature=_number(
            generation_raw["temperature"], "generation.temperature", minimum=0.0
        ),
        top_p=_number(
            generation_raw["top_p"],
            "generation.top_p",
            minimum=0.0,
            maximum=1.0,
        ),
        top_k=_integer(generation_raw["top_k"], "generation.top_k", minimum=0),
        min_p=_number(
            generation_raw["min_p"],
            "generation.min_p",
            minimum=0.0,
            maximum=1.0,
        ),
        presence_penalty=_number(
            generation_raw["presence_penalty"],
            "generation.presence_penalty",
            minimum=-2.0,
            maximum=2.0,
        ),
        frequency_penalty=_number(
            generation_raw["frequency_penalty"],
            "generation.frequency_penalty",
            minimum=-2.0,
            maximum=2.0,
        ),
        repetition_penalty=_number(
            generation_raw["repetition_penalty"],
            "generation.repetition_penalty",
            minimum=0.0,
            maximum=2.0,
        ),
        max_tokens=_integer(
            generation_raw["max_tokens"], "generation.max_tokens", minimum=1
        ),
        min_tokens=_integer(
            generation_raw["min_tokens"], "generation.min_tokens", minimum=0
        ),
        logprobs=_boolean(generation_raw["logprobs"], "generation.logprobs"),
        top_logprobs=_integer(
            generation_raw["top_logprobs"],
            "generation.top_logprobs",
            minimum=0,
        ),
        structured_choice=_boolean(
            generation_raw["structured_choice"], "generation.structured_choice"
        ),
    )
    if generation.min_tokens > generation.max_tokens:
        raise ValueError("generation.min_tokens must not exceed generation.max_tokens")
    return generation


def _load_binary_task(
    raw: dict[str, Any], path: Path, project_root: Path
) -> TaskConfig:
    schema_version = BINARY_TASK_SCHEMA_VERSION
    _check_keys(
        raw,
        section="task config",
        required={
            "schema_version", "name", "strategy_id", "dataset", "prompt",
            "classes", "output_labels", "generation",
        },
    )
    strategy_id = _string(raw["strategy_id"], "strategy_id")
    requirements = task_requirements(schema_version)
    generation_requirement = requirements.generation_for(strategy_id)
    dataset = _load_dataset_spec(raw["dataset"], structured=False)
    prompt = _load_prompt_spec(
        raw["prompt"],
        project_root=project_root,
        section="prompt",
        roles=("system", "user"),
        input_field="code",
        transform=requirements.main_prompt_transform,
    )
    classes_raw = _table(raw["classes"], "classes")
    _check_keys(
        classes_raw,
        section="classes",
        required={"positive", "negative", "threshold"},
    )
    classes = ClassSpec(
        positive=_string(classes_raw["positive"], "classes.positive"),
        negative=_string(classes_raw["negative"], "classes.negative"),
        threshold=_number(
            classes_raw["threshold"], "classes.threshold", minimum=0.0, maximum=1.0
        ),
    )
    if classes.values != ("vulnerable", "not_vulnerable"):
        raise ValueError(
            "classes must be positive='vulnerable' and negative='not_vulnerable'"
        )
    if classes.threshold != 0.5:
        raise ValueError("binary-task.v1 requires classes.threshold=0.5")
    output_labels_raw = _table(raw["output_labels"], "output_labels")
    _check_keys(
        output_labels_raw,
        section="output_labels",
        required={"positive", "negative"},
    )
    output_labels = OutputLabelSpec(
        positive=_string(output_labels_raw["positive"], "output_labels.positive"),
        negative=_string(output_labels_raw["negative"], "output_labels.negative"),
    )
    if output_labels.positive == output_labels.negative:
        raise ValueError("positive and negative output labels must be distinct")
    generation = _load_generation_spec(raw["generation"])
    generation_requirement.validate_task(generation.to_dict(), schema_version)
    return TaskConfig(
        config_path=path,
        schema_version=schema_version,
        name=_string(raw["name"], "name"),
        dataset=dataset,
        prompt=prompt,
        generation=generation,
        strategy_id=strategy_id,
        classes=classes,
        output_labels=output_labels,
    )


def _load_structured_vulnerability_task(
    raw: dict[str, Any], path: Path, project_root: Path
) -> StructuredVulnerabilityTaskConfig:
    schema_version = STRUCTURED_VULNERABILITY_TASK_SCHEMA_VERSION
    _check_keys(
        raw,
        section="task config",
        required={
            "schema_version", "name", "strategy_id", "mode",
            "max_protocol_corrections", "dataset", "prompt",
            "correction_prompt", "generation",
        },
    )
    strategy_id = _string(raw["strategy_id"], "strategy_id")
    requirements = task_requirements(schema_version)
    generation_requirement = requirements.generation_for(strategy_id)
    mode = _string(raw["mode"], "mode")
    expected_mode = requirements.mode_by_strategy[strategy_id]
    if mode != expected_mode:
        raise ValueError(
            f"structured mode/strategy mismatch: mode={mode!r}, "
            f"required={expected_mode!r}"
        )
    max_corrections = _integer(
        raw["max_protocol_corrections"], "max_protocol_corrections", minimum=0
    )
    if max_corrections != 1:
        raise ValueError(
            "structured-vulnerability-task.v1 requires max_protocol_corrections=1"
        )
    dataset = _load_dataset_spec(raw["dataset"], structured=True)
    prompt = _load_prompt_spec(
        raw["prompt"],
        project_root=project_root,
        section="prompt",
        roles=("system", "user"),
        input_field="code",
        transform=requirements.main_prompt_transform,
    )
    correction_prompt = _load_prompt_spec(
        raw["correction_prompt"],
        project_root=project_root,
        section="correction_prompt",
        roles=("user",),
        input_field="validation_errors",
        transform="raw",
    )
    generation = _load_generation_spec(raw["generation"])
    generation_requirement.validate_task(generation.to_dict(), schema_version)
    return StructuredVulnerabilityTaskConfig(
        config_path=path,
        schema_version=schema_version,
        name=_string(raw["name"], "name"),
        dataset=dataset,
        prompt=prompt,
        generation=generation,
        strategy_id=strategy_id,
        mode=mode,
        correction_prompt=correction_prompt,
        max_protocol_corrections=max_corrections,
    )


_TASK_CONFIG_LOADERS = {
    BINARY_TASK_SCHEMA_VERSION: _load_binary_task,
    STRUCTURED_VULNERABILITY_TASK_SCHEMA_VERSION: _load_structured_vulnerability_task,
}


def load_task_config(
    path: Path, project_root: Path
) -> InferenceTaskConfig:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"task config not found: {path}")
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    schema_version = _string(raw.get("schema_version"), "schema_version")
    try:
        loader = _TASK_CONFIG_LOADERS[schema_version]
    except KeyError as exc:
        raise ValueError(
            "unsupported task schema: expected one of="
            f"{sorted(SUPPORTED_TASK_SCHEMAS)!r}, actual={schema_version!r}"
        ) from exc
    return loader(raw, path, project_root)


def _required_env(environment: Mapping[str, str], name: str) -> str:
    value = environment.get(name)
    if value is None or not value.strip():
        raise ValueError(f"{name} is required in the runtime config")
    return value.strip()


def _env_bool(environment: Mapping[str, str], name: str) -> bool:
    value = _required_env(environment, name)
    if value not in {"true", "false"}:
        raise ValueError(f"{name} must be true or false")
    return value == "true"


def _env_int(environment: Mapping[str, str], name: str, *, minimum: int) -> int:
    value = _required_env(environment, name)
    if not re.fullmatch(r"-?[0-9]+", value):
        raise ValueError(f"{name} must be an integer")
    parsed = int(value)
    if parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return parsed


def _env_float(environment: Mapping[str, str], name: str, *, minimum: float) -> float:
    value = _required_env(environment, name)
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    if parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return parsed


def _env_json_object(
    environment: Mapping[str, str],
    name: str,
    *,
    default: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if name not in environment and default is not None:
        return dict(default)
    value = _required_env(environment, name)
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must be a valid JSON object") from exc
    if not isinstance(parsed, dict):
        raise TypeError(f"{name} must be a JSON object")
    return parsed


def _env_sha256(environment: Mapping[str, str], name: str) -> str:
    value = _required_env(environment, name)
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{name} must be a lowercase 64-character SHA-256")
    return value


def _env_unique_nonnegative_ints_json(
    environment: Mapping[str, str], name: str
) -> tuple[int, ...]:
    raw = environment.get(name, "[]").strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} is invalid JSON") from exc
    if (
        not isinstance(parsed, list)
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in parsed
        )
        or len(parsed) != len(set(parsed))
    ):
        raise ValueError(
            f"{name} must be a unique non-negative integer list"
        )
    return tuple(parsed)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _runtime_source_provenance(
    *,
    project_root: Path,
    environment: Mapping[str, str],
) -> tuple[str | None, dict[str, Any] | None]:
    purpose_present = "DIAGVUL_INFER_RUN_PURPOSE" in environment
    provenance_present = "DIAGVUL_INFER_SOURCE_PROVENANCE_JSON" in environment
    if purpose_present != provenance_present:
        raise ValueError(
            "runtime purpose and source provenance must be declared together"
        )
    if not purpose_present:
        return None, None
    purpose = environment["DIAGVUL_INFER_RUN_PURPOSE"].strip()
    raw_provenance = environment["DIAGVUL_INFER_SOURCE_PROVENANCE_JSON"].strip()
    if not purpose:
        raise ValueError("DIAGVUL_INFER_RUN_PURPOSE must not be empty")
    if not raw_provenance:
        raise ValueError("DIAGVUL_INFER_SOURCE_PROVENANCE_JSON must not be empty")
    try:
        parsed = json.loads(raw_provenance)
    except json.JSONDecodeError as exc:
        raise ValueError("DIAGVUL_INFER_SOURCE_PROVENANCE_JSON is invalid JSON") from exc
    frozen = validate_source_provenance(parsed)
    canonical = json.dumps(
        frozen,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    if raw_provenance != canonical:
        raise ValueError(
            "DIAGVUL_INFER_SOURCE_PROVENANCE_JSON must use canonical compact JSON"
        )
    return purpose, assert_source_provenance_current(project_root, frozen)


def _load_resolution_provenance(
    *,
    project_root: Path,
    config_path: Path,
    run_id: str,
    environment: Mapping[str, str],
) -> tuple[Path | None, str | None, str | None, str | None]:
    names = (
        "DIAGVUL_INFER_RESOLVED_CONFIG_PATH",
        "DIAGVUL_INFER_RESOLVED_CONFIG_SHA256",
        "DIAGVUL_INFER_RUNTIME_PROTOCOL_SHA256",
        "DIAGVUL_INFER_RUNTIME_EXECUTION_SHA256",
    )
    present = {name for name in names if environment.get(name, "").strip()}
    if present and present != set(names):
        raise ValueError(
            "layered runtime provenance must provide all resolution fields; "
            f"present={sorted(present)}"
        )
    if not present:
        return None, None, None, None

    resolved_path = require_project_path(
        project_root,
        resolve_project_path(
            project_root, _required_env(environment, "DIAGVUL_INFER_RESOLVED_CONFIG_PATH")
        ),
    )
    if not resolved_path.is_file():
        raise FileNotFoundError(f"resolved runtime config not found: {resolved_path}")
    expected_file_sha256 = _env_sha256(environment, "DIAGVUL_INFER_RESOLVED_CONFIG_SHA256")
    actual_file_sha256 = _file_sha256(resolved_path)
    if actual_file_sha256 != expected_file_sha256:
        raise ValueError(
            "resolved runtime config SHA-256 mismatch: "
            f"expected={expected_file_sha256}, actual={actual_file_sha256}"
        )
    try:
        raw_resolved = resolved_path.read_text(encoding="utf-8")
        if resolved_path.suffix == ".toml":
            envelope = tomllib.loads(raw_resolved)
            expected_envelope_keys = {
                "schema_version",
                "run_id",
                "protocol_sha256",
                "execution_sha256",
                "sources_json",
                "protocol_json",
                "execution_json",
                "environment_json",
            }
            if set(envelope) != expected_envelope_keys:
                raise ValueError(
                    "resolved runtime TOML envelope fields changed: "
                    f"expected={sorted(expected_envelope_keys)!r}, "
                    f"actual={sorted(envelope)!r}"
                )
            resolved = {
                "schema_version": envelope["schema_version"],
                "run_id": envelope["run_id"],
                "protocol_sha256": envelope["protocol_sha256"],
                "execution_sha256": envelope["execution_sha256"],
                "sources": json.loads(envelope["sources_json"]),
                "protocol": json.loads(envelope["protocol_json"]),
                "execution": json.loads(envelope["execution_json"]),
                "environment": json.loads(envelope["environment_json"]),
            }
        else:
            resolved = json.loads(raw_resolved)
    except (UnicodeDecodeError, json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"invalid resolved runtime config: {resolved_path}") from exc
    if not isinstance(resolved, dict):
        raise TypeError("resolved runtime config must be a JSON object")
    resolved_schema = resolved.get("schema_version")
    if resolved_schema not in {
        "diagvul.resolved-runtime.v1",
        "diagvul.resolved-runtime.v2",
    }:
        raise ValueError("unsupported resolved runtime config schema")
    if resolved.get("run_id") != run_id:
        raise ValueError("resolved runtime config run_id mismatch")

    protocol_sha256 = _env_sha256(environment, "DIAGVUL_INFER_RUNTIME_PROTOCOL_SHA256")
    execution_sha256 = _env_sha256(environment, "DIAGVUL_INFER_RUNTIME_EXECUTION_SHA256")
    if resolved.get("protocol_sha256") != protocol_sha256:
        raise ValueError("resolved runtime protocol SHA-256 mismatch")
    if resolved.get("execution_sha256") != execution_sha256:
        raise ValueError("resolved runtime execution SHA-256 mismatch")
    if _canonical_json_sha256(resolved.get("protocol")) != protocol_sha256:
        raise ValueError("resolved runtime protocol object is not self-consistent")
    if _canonical_json_sha256(resolved.get("execution")) != execution_sha256:
        raise ValueError("resolved runtime execution object is not self-consistent")

    resolved_environment = resolved.get("environment")
    if not isinstance(resolved_environment, dict) or not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in resolved_environment.items()
    ):
        raise TypeError("resolved runtime environment must map strings to strings")
    for name, expected in resolved_environment.items():
        actual = environment.get(name)
        if actual != expected:
            raise ValueError(
                f"resolved runtime environment drift for {name}: "
                f"expected={expected!r}, actual={actual!r}"
            )
    sources = resolved.get("sources")
    protocol = resolved.get("protocol")
    if not isinstance(sources, dict) or not isinstance(protocol, dict):
        raise TypeError("resolved runtime sources/protocol must be objects")
    purpose_present = "DIAGVUL_INFER_RUN_PURPOSE" in environment
    provenance_present = "DIAGVUL_INFER_SOURCE_PROVENANCE_JSON" in environment
    if purpose_present != provenance_present:
        raise ValueError(
            "resolved runtime purpose and source provenance are incomplete"
        )
    if purpose_present:
        purpose = environment["DIAGVUL_INFER_RUN_PURPOSE"].strip()
        try:
            expected_source = json.loads(
                environment["DIAGVUL_INFER_SOURCE_PROVENANCE_JSON"]
            )
        except json.JSONDecodeError as exc:
            raise ValueError("resolved source provenance JSON is invalid") from exc
        if sources.get("code") != expected_source:
            raise ValueError(
                "resolved runtime sources.code differs from its environment"
            )
        if protocol.get("purpose") != purpose:
            raise ValueError("resolved runtime protocol purpose mismatch")
        if protocol.get("source_provenance") != expected_source:
            raise ValueError(
                "resolved runtime protocol source provenance mismatch"
            )
        artifact_mode = protocol.get("artifact_mode")
        if artifact_mode not in {"formal_inference", "smoke_inference"}:
            raise ValueError("resolved runtime protocol artifact mode is invalid")
    elif any(
        field in protocol for field in ("purpose", "artifact_mode", "source_provenance")
    ) or "code" in sources:
        raise ValueError(
            "legacy runtime without purpose must not declare source provenance"
        )
    source_name = "run" if resolved_schema == "diagvul.resolved-runtime.v1" else "current_run"
    try:
        run_source = resolved["sources"]["public"][source_name]
    except (KeyError, TypeError) as exc:
        raise ValueError("resolved runtime is missing its run-spec source") from exc
    if not isinstance(run_source, dict):
        raise TypeError("resolved runtime run-spec source must be an object")
    raw_run_source_path = run_source.get("path")
    if not isinstance(raw_run_source_path, str) or not raw_run_source_path:
        raise TypeError("resolved runtime run-spec path must be a non-empty string")
    if resolve_project_path(project_root, raw_run_source_path) != config_path:
        raise ValueError("resolved runtime records a different run-spec path")
    if run_source.get("sha256") != _file_sha256(config_path):
        raise ValueError("resolved runtime is not bound to the selected run spec")
    return (
        resolved_path,
        expected_file_sha256,
        protocol_sha256,
        execution_sha256,
    )


def _effective_task_generation(
    task: InferenceTaskConfig, environment: Mapping[str, str]
) -> InferenceTaskConfig:
    raw_json = environment.get("DIAGVUL_INFER_EFFECTIVE_GENERATION_JSON", "").strip()
    if not raw_json:
        return task
    requirements = task_requirements(task.schema_version).generation_for(
        task.strategy_id
    )
    if not requirements.runtime_overridable:
        raise ValueError("generation overrides are unsupported by the selected task")
    try:
        raw = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError("DIAGVUL_INFER_EFFECTIVE_GENERATION_JSON is invalid JSON") from exc
    if not isinstance(raw, dict) or set(raw) != set(GENERATION_FIELDS):
        actual = sorted(raw) if isinstance(raw, dict) else type(raw).__name__
        raise ValueError(
            "effective generation fields changed: "
            f"expected={sorted(GENERATION_FIELDS)!r}, actual={actual!r}"
        )
    generation = _load_generation_spec(raw)
    requirements.validate_runtime(generation.to_dict(), task.generation.to_dict())
    return replace(task, generation=generation)


def load_runtime_config(
    *,
    project_root: Path,
    config_path: Path,
    run_id: str,
    environment: Mapping[str, str] | None = None,
) -> RuntimeConfig:
    environment = os.environ if environment is None else environment
    project_root = project_root.resolve()
    config_path = config_path.resolve()
    if not project_root.is_dir():
        raise NotADirectoryError(f"project root not found: {project_root}")
    if not config_path.is_file():
        raise FileNotFoundError(f"runtime config not found: {config_path}")
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(f"invalid run_id: {run_id!r}")

    (
        resolved_config_path,
        resolved_config_sha256,
        runtime_protocol_sha256,
        runtime_execution_sha256,
    ) = _load_resolution_provenance(
        project_root=project_root,
        config_path=config_path,
        run_id=run_id,
        environment=environment,
    )

    task_config_path = resolve_project_path(
        project_root, _required_env(environment, "DIAGVUL_INFER_TASK_CONFIG_PATH")
    )
    task = _effective_task_generation(
        load_task_config(task_config_path, project_root), environment
    )
    run_purpose, source_provenance = _runtime_source_provenance(
        project_root=project_root,
        environment=environment,
    )
    split = _required_env(environment, "DIAGVUL_INFER_SPLIT")
    if split not in task.dataset.splits:
        raise ValueError(
            f"DIAGVUL_INFER_SPLIT must be one of {task.dataset.splits}, got {split!r}"
        )
    expected_dataset_fingerprint = _required_env(
        environment, "DIAGVUL_INFER_EXPECTED_DATASET_FINGERPRINT"
    )
    expected_split_rows = _env_int(environment, "DIAGVUL_INFER_EXPECTED_SPLIT_ROWS", minimum=1)
    raw_limit = environment.get("DIAGVUL_INFER_LIMIT", "").strip()
    if raw_limit:
        if not raw_limit.isdigit() or int(raw_limit) < 1:
            raise ValueError("DIAGVUL_INFER_LIMIT must be empty or a positive integer")
        limit: int | None = int(raw_limit)
    else:
        limit = None

    selection_mode = _required_env(environment, "DIAGVUL_INFER_SELECTION_MODE")
    if selection_mode not in {
        "all",
        "range",
        "stratified_binary",
        "explicit_indices",
        "cohort",
    }:
        raise ValueError(
            "DIAGVUL_INFER_SELECTION_MODE must be one of: all, range, "
            "stratified_binary, explicit_indices, cohort"
        )
    selection_indices = _env_unique_nonnegative_ints_json(
        environment, "DIAGVUL_INFER_SELECTION_INDICES_JSON"
    )
    selection_ids = _env_unique_nonnegative_ints_json(
        environment, "DIAGVUL_INFER_SELECTION_IDS_JSON"
    )
    offset = _env_int(environment, "DIAGVUL_INFER_OFFSET", minimum=0)
    positive_count = _env_int(environment, "DIAGVUL_INFER_POSITIVE_COUNT", minimum=0)
    negative_count = _env_int(environment, "DIAGVUL_INFER_NEGATIVE_COUNT", minimum=0)
    cohort_manifest_path: Path | None = None
    cohort_manifest_sha256: str | None = None
    cohort_manifest_name: str | None = None
    cohort_name: str | None = None
    cohort_count = 0
    cohort_index_sequence_sha256: str | None = None
    cohort_id_sequence_sha256: str | None = None
    cohort_environment_names = (
        "DIAGVUL_INFER_COHORT_MANIFEST_PATH",
        "DIAGVUL_INFER_COHORT_MANIFEST_SHA256",
        "DIAGVUL_INFER_COHORT_MANIFEST_NAME",
        "DIAGVUL_INFER_COHORT_NAME",
        "DIAGVUL_INFER_COHORT_COUNT",
        "DIAGVUL_INFER_COHORT_INDEX_SEQUENCE_SHA256",
        "DIAGVUL_INFER_COHORT_ID_SEQUENCE_SHA256",
    )
    if selection_mode == "all":
        if offset != 0 or limit is not None:
            raise ValueError(
                "all selection requires DIAGVUL_INFER_OFFSET=0 and an empty DIAGVUL_INFER_LIMIT"
            )
        if positive_count or negative_count:
            raise ValueError("all selection requires both class counts to be 0")
        if selection_indices:
            raise ValueError("all selection requires an empty explicit index list")
    elif selection_mode == "range":
        if positive_count or negative_count:
            raise ValueError("range selection requires both class counts to be 0")
        if selection_indices:
            raise ValueError("range selection requires an empty explicit index list")
    elif selection_mode == "stratified_binary":
        if offset != 0 or limit is not None:
            raise ValueError(
                "stratified_binary selection requires DIAGVUL_INFER_OFFSET=0 and an "
                "empty DIAGVUL_INFER_LIMIT"
            )
        if positive_count < 1 or negative_count < 1:
            raise ValueError(
                "stratified_binary selection requires positive and negative counts >= 1"
            )
        if selection_indices:
            raise ValueError(
                "stratified_binary selection requires an empty explicit index list"
            )
    elif selection_mode == "explicit_indices":
        if offset != 0 or limit is not None or positive_count or negative_count:
            raise ValueError(
                "explicit_indices selection requires zero offsets/counts and no limit"
            )
        if not selection_indices:
            raise ValueError("explicit_indices selection requires at least one index")
    else:
        if offset != 0 or limit is not None or positive_count or negative_count:
            raise ValueError(
                "cohort selection requires zero offsets/counts and no limit"
            )
        if not selection_indices or len(selection_ids) != len(selection_indices):
            raise ValueError(
                "cohort selection requires equally sized non-empty index and ID arrays"
            )
        cohort_manifest_path = resolve_project_path(
            project_root,
            _required_env(environment, "DIAGVUL_INFER_COHORT_MANIFEST_PATH"),
        )
        try:
            cohort_manifest_path.relative_to(project_root)
        except ValueError as exc:
            raise ValueError("cohort manifest must stay inside the project") from exc
        cohort_manifest_sha256 = _env_sha256(
            environment, "DIAGVUL_INFER_COHORT_MANIFEST_SHA256"
        )
        cohort_manifest_name = _required_env(
            environment, "DIAGVUL_INFER_COHORT_MANIFEST_NAME"
        )
        cohort_name = _required_env(environment, "DIAGVUL_INFER_COHORT_NAME")
        cohort_count = _env_int(environment, "DIAGVUL_INFER_COHORT_COUNT", minimum=1)
        cohort_index_sequence_sha256 = _env_sha256(
            environment, "DIAGVUL_INFER_COHORT_INDEX_SEQUENCE_SHA256"
        )
        cohort_id_sequence_sha256 = _env_sha256(
            environment, "DIAGVUL_INFER_COHORT_ID_SEQUENCE_SHA256"
        )
        manifest = load_cohort_manifest(
            cohort_manifest_path, cohort_manifest_sha256
        )
        cohort = manifest.select(cohort_name)
        if manifest.name != cohort_manifest_name:
            raise ValueError("cohort manifest name does not match resolved runtime")
        local_data_root = Path(
            _required_env(environment, "DIAGVUL_INFER_LOCAL_DATA_ROOT")
        ).resolve()
        runtime_dataset_path = Path(
            _required_env(environment, "DIAGVUL_INFER_DATASET_PATH")
        ).resolve()
        try:
            dataset_relative_path = runtime_dataset_path.relative_to(
                local_data_root
            ).as_posix()
        except ValueError as exc:
            raise ValueError(
                "runtime dataset path must stay inside DIAGVUL_INFER_LOCAL_DATA_ROOT"
            ) from exc
        if (
            manifest.dataset.relative_path != dataset_relative_path
            or manifest.dataset.split != split
            or manifest.dataset.fingerprint != expected_dataset_fingerprint
            or manifest.dataset.row_count != expected_split_rows
        ):
            raise ValueError("cohort manifest dataset identity does not match runtime")
        if (
            cohort.count != cohort_count
            or cohort.ordered_dataset_indices != selection_indices
            or cohort.ordered_ids != selection_ids
            or cohort.index_sequence_sha256 != cohort_index_sequence_sha256
            or cohort.id_sequence_sha256 != cohort_id_sequence_sha256
        ):
            raise ValueError("cohort selection differs from its frozen manifest")
    if selection_mode != "cohort":
        if selection_ids:
            raise ValueError(
                "DIAGVUL_INFER_SELECTION_IDS_JSON is supported only for cohort selection"
            )
        populated_cohort_fields = [
            name
            for name in cohort_environment_names
            if environment.get(name, "").strip()
        ]
        if populated_cohort_fields:
            raise ValueError(
                "non-cohort selection must not define cohort metadata: "
                f"{populated_cohort_fields!r}"
            )

    requirements = task_requirements(task.schema_version)
    requirements.validate_selection_mode(selection_mode)
    raw_codes = _required_env(environment, "DIAGVUL_INFER_RETRYABLE_STATUS_CODES")
    code_parts = [part.strip() for part in raw_codes.split(",")]
    if not code_parts or any(not part.isdigit() for part in code_parts):
        raise ValueError(
            "DIAGVUL_INFER_RETRYABLE_STATUS_CODES must be comma-separated integers"
        )
    retryable_status_codes = frozenset(int(part) for part in code_parts)
    if any(code < 400 or code > 599 for code in retryable_status_codes):
        raise ValueError("DIAGVUL_INFER_RETRYABLE_STATUS_CODES values must be in [400, 599]")

    host = _required_env(environment, "DIAGVUL_INFER_HOST")
    port = _env_int(environment, "DIAGVUL_INFER_PORT", minimum=1)
    if port > 65535:
        raise ValueError("DIAGVUL_INFER_PORT must be <= 65535")
    result_root = require_project_path(
        project_root,
        resolve_project_path(
            project_root, _required_env(environment, "DIAGVUL_INFER_RESULT_ROOT")
        ),
    )
    log_root = require_project_path(
        project_root,
        resolve_project_path(
            project_root, _required_env(environment, "DIAGVUL_INFER_LOG_ROOT")
        ),
    )
    tmp_root = require_project_path(
        project_root,
        resolve_project_path(
            project_root, _required_env(environment, "DIAGVUL_INFER_TMP_ROOT")
        ),
    )
    purpose_rule = requirements.run_purpose_policy.validate(
        run_purpose,
        selection_mode=selection_mode,
        cohort_name=cohort_name,
        result_root=result_root.relative_to(project_root).as_posix(),
        source_dirty=(
            None
            if source_provenance is None
            else source_provenance["dirty"]
        ),
    )
    artifact_mode = (
        "formal_inference" if purpose_rule is None else purpose_rule.artifact_mode
    )
    run_result_dir = result_root / run_id
    run_log_dir = log_root / run_id
    logprobs_mode = _required_env(environment, "DIAGVUL_INFER_LOGPROBS_MODE")
    prefix_caching = _env_bool(environment, "DIAGVUL_INFER_ENABLE_PREFIX_CACHING")
    mamba_cache_mode = _required_env(environment, "DIAGVUL_INFER_MAMBA_CACHE_MODE")
    language_model_only = _env_bool(environment, "DIAGVUL_INFER_LANGUAGE_MODEL_ONLY")
    vllm_generation_config = _required_env(environment, "DIAGVUL_INFER_VLLM_GENERATION_CONFIG")
    max_model_len = _env_int(environment, "DIAGVUL_INFER_MAX_MODEL_LEN", minimum=2)
    data_parallel_size = _env_int(environment, "DIAGVUL_INFER_DP_SIZE", minimum=1)
    tensor_parallel_size = _env_int(environment, "DIAGVUL_INFER_TP_SIZE", minimum=1)
    api_server_count = _env_int(environment, "DIAGVUL_INFER_API_SERVER_COUNT", minimum=1)
    raw_cuda_devices = _required_env(environment, "DIAGVUL_INFER_CUDA_DEVICES")
    cuda_devices = tuple(raw_cuda_devices.split(","))
    if any(not item.isdigit() for item in cuda_devices):
        raise ValueError("DIAGVUL_INFER_CUDA_DEVICES must be comma-separated GPU indices")
    if len(cuda_devices) != len(set(cuda_devices)):
        raise ValueError("DIAGVUL_INFER_CUDA_DEVICES must not contain duplicates")
    if data_parallel_size * tensor_parallel_size != len(cuda_devices):
        raise ValueError(
            "DIAGVUL_INFER_DP_SIZE*DIAGVUL_INFER_TP_SIZE must equal the visible GPU count: "
            f"{data_parallel_size}*{tensor_parallel_size} != {len(cuda_devices)}"
        )
    if api_server_count > data_parallel_size:
        raise ValueError("DIAGVUL_INFER_API_SERVER_COUNT must not exceed DIAGVUL_INFER_DP_SIZE")
    vllm_dtype = _required_env(environment, "DIAGVUL_INFER_VLLM_DTYPE")
    data_parallel_backend = _required_env(environment, "DIAGVUL_INFER_DP_BACKEND")
    max_num_seqs = _env_int(environment, "DIAGVUL_INFER_MAX_NUM_SEQS", minimum=1)
    max_num_batched_tokens = _env_int(
        environment, "DIAGVUL_INFER_MAX_NUM_BATCHED_TOKENS", minimum=1
    )
    gpu_memory_utilization = _env_float(
        environment, "DIAGVUL_INFER_GPU_MEMORY_UTILIZATION", minimum=0.0
    )
    if not 0.0 < gpu_memory_utilization <= 1.0:
        raise ValueError("DIAGVUL_INFER_GPU_MEMORY_UTILIZATION must be in (0, 1]")
    nccl_net = _required_env(environment, "DIAGVUL_INFER_NCCL_NET")
    if nccl_net != "Socket":
        raise ValueError("DIAGVUL_INFER_NCCL_NET must be exactly 'Socket'")
    seed = _env_int(environment, "DIAGVUL_INFER_SEED", minimum=0)
    chat_template_kwargs = _env_json_object(
        environment, "DIAGVUL_INFER_CHAT_TEMPLATE_KWARGS_JSON"
    )
    model_verification = environment.get(
        "DIAGVUL_INFER_MODEL_VERIFICATION", "trusted_local_path"
    ).strip()
    if model_verification != "trusted_local_path":
        raise ValueError(
            "DIAGVUL_INFER_MODEL_VERIFICATION must be 'trusted_local_path'"
        )
    thinking_enabled = environment.get(
        "DIAGVUL_INFER_THINKING_ENABLED", "false"
    ).strip()
    if thinking_enabled not in {"true", "false"}:
        raise ValueError("DIAGVUL_INFER_THINKING_ENABLED must be true or false")
    thinking_enabled_bool = thinking_enabled == "true"
    reasoning_effort = environment.get("DIAGVUL_INFER_REASONING_EFFORT", "").strip() or None
    reasoning_parser = environment.get("DIAGVUL_INFER_REASONING_PARSER", "").strip() or None
    hf_overrides = _env_json_object(environment, "DIAGVUL_INFER_HF_OVERRIDES_JSON")
    model_class_overrides = validate_model_class_overrides(
        _env_json_object(
            environment,
            "DIAGVUL_INFER_MODEL_CLASS_OVERRIDES_JSON",
            default={},
        ),
        location="DIAGVUL_INFER_MODEL_CLASS_OVERRIDES_JSON",
    )
    served_model_name = _required_env(environment, "DIAGVUL_INFER_SERVED_MODEL_NAME")
    base_served_model_name = environment.get(
        "DIAGVUL_INFER_BASE_SERVED_MODEL_NAME", served_model_name
    ).strip()
    if not base_served_model_name:
        raise ValueError("DIAGVUL_INFER_BASE_SERVED_MODEL_NAME must not be empty")
    raw_lora_enabled = environment.get("DIAGVUL_INFER_LORA_ENABLED", "false").strip()
    if raw_lora_enabled not in {"true", "false"}:
        raise ValueError("DIAGVUL_INFER_LORA_ENABLED must be true or false")
    lora_enabled = raw_lora_enabled == "true"
    lora_field_names = (
        "DIAGVUL_INFER_LORA_ADAPTER_PATH",
        "DIAGVUL_INFER_LORA_ADAPTER_NAME",
        "DIAGVUL_INFER_LORA_ADAPTER_MANIFEST_PATH",
        "DIAGVUL_INFER_LORA_ADAPTER_MANIFEST_SHA256",
        "DIAGVUL_INFER_LORA_MAX_RANK",
        "DIAGVUL_INFER_LORA_DTYPE",
    )
    if lora_enabled:
        lora_adapter_path = resolve_project_path(
            project_root, _required_env(environment, "DIAGVUL_INFER_LORA_ADAPTER_PATH")
        )
        if not lora_adapter_path.is_dir():
            raise NotADirectoryError(f"LoRA adapter directory not found: {lora_adapter_path}")
        lora_adapter_name = _required_env(environment, "DIAGVUL_INFER_LORA_ADAPTER_NAME")
        if lora_adapter_name != served_model_name:
            raise ValueError("LoRA adapter name must equal DIAGVUL_INFER_SERVED_MODEL_NAME")
        if lora_adapter_name == base_served_model_name:
            raise ValueError("LoRA adapter and base served names must differ")
        lora_adapter_manifest_path = resolve_project_path(
            project_root,
            _required_env(environment, "DIAGVUL_INFER_LORA_ADAPTER_MANIFEST_PATH"),
        )
        lora_adapter_manifest_sha256 = _env_sha256(
            environment, "DIAGVUL_INFER_LORA_ADAPTER_MANIFEST_SHA256"
        )
        lora_max_rank = _env_int(environment, "DIAGVUL_INFER_LORA_MAX_RANK", minimum=1)
        if lora_max_rank not in {1, 8, 16, 32, 64, 128, 256, 320, 512}:
            raise ValueError("DIAGVUL_INFER_LORA_MAX_RANK is unsupported by vLLM")
        lora_dtype = _required_env(environment, "DIAGVUL_INFER_LORA_DTYPE")
        if lora_dtype not in {"auto", "bfloat16", "float16"}:
            raise ValueError("DIAGVUL_INFER_LORA_DTYPE is unsupported by vLLM")
    else:
        unexpected_lora_fields = [
            name for name in lora_field_names if environment.get(name, "").strip()
        ]
        if unexpected_lora_fields:
            raise ValueError(
                "LoRA fields require DIAGVUL_INFER_LORA_ENABLED=true: "
                f"{unexpected_lora_fields}"
            )
        if base_served_model_name != served_model_name:
            raise ValueError("base and request model names must match without LoRA")
        lora_adapter_path = None
        lora_adapter_name = None
        lora_adapter_manifest_path = None
        lora_adapter_manifest_sha256 = None
        lora_max_rank = None
        lora_dtype = None
    if logprobs_mode not in {
        "raw_logprobs",
        "processed_logprobs",
        "raw_logits",
        "processed_logits",
    }:
        raise ValueError(f"unsupported DIAGVUL_INFER_LOGPROBS_MODE: {logprobs_mode!r}")
    if mamba_cache_mode not in {"none", "align", "all"}:
        raise ValueError(f"unsupported DIAGVUL_INFER_MAMBA_CACHE_MODE: {mamba_cache_mode!r}")
    requirements.validate_serving(
        {
            "logprobs_mode": logprobs_mode,
            "prefix_caching": prefix_caching,
            "mamba_cache_mode": mamba_cache_mode,
            "generation_config": vllm_generation_config,
            "language_model_only": language_model_only,
        }
    )
    requirements.validate_dataset(
        {
            "split": split,
            "expected_split_rows": expected_split_rows,
            "expected_dataset_fingerprint": expected_dataset_fingerprint,
        }
    )
    thinking_mode = requirements.thinking_mode_for(task.strategy_id)
    if thinking_enabled_bool:
        if thinking_mode != "optional":
            raise ValueError("selected task forbids thinking")
        if reasoning_effort not in {"low", "medium", "high", "xhigh"}:
            raise ValueError(
                "thinking mode requires reasoning effort low/medium/high/xhigh"
            )
        if not reasoning_parser:
            raise ValueError("thinking mode requires DIAGVUL_INFER_REASONING_PARSER")
        expected_chat_kwargs = {
            "enable_thinking": True,
            "reasoning_effort": reasoning_effort,
        }
    else:
        if reasoning_effort is not None or reasoning_parser is not None:
            raise ValueError(
                "reasoning effort/parser must be omitted when thinking is disabled"
            )
        expected_chat_kwargs = {"enable_thinking": False}
    if chat_template_kwargs != expected_chat_kwargs:
        raise ValueError(
            "chat template kwargs disagree with the resolved thinking settings"
        )

    return RuntimeConfig(
        project_root=project_root,
        config_path=config_path,
        resolved_config_path=resolved_config_path,
        resolved_config_sha256=resolved_config_sha256,
        runtime_protocol_sha256=runtime_protocol_sha256,
        runtime_execution_sha256=runtime_execution_sha256,
        task=task,
        experiment_version=_required_env(environment, "DIAGVUL_INFER_EXPERIMENT_VERSION"),
        run_id=run_id,
        dataset_path=resolve_project_path(
            project_root, _required_env(environment, "DIAGVUL_INFER_DATASET_PATH")
        ),
        expected_dataset_fingerprint=expected_dataset_fingerprint,
        expected_split_rows=expected_split_rows,
        split=split,
        offset=offset,
        limit=limit,
        selection_mode=selection_mode,
        selection_indices=selection_indices,
        positive_count=positive_count,
        negative_count=negative_count,
        selection_seed=_env_int(environment, "DIAGVUL_INFER_SELECTION_SEED", minimum=0),
        selection_ids=selection_ids,
        cohort_manifest_path=cohort_manifest_path,
        cohort_manifest_sha256=cohort_manifest_sha256,
        cohort_manifest_name=cohort_manifest_name,
        cohort_name=cohort_name,
        cohort_count=cohort_count,
        cohort_index_sequence_sha256=cohort_index_sequence_sha256,
        cohort_id_sequence_sha256=cohort_id_sequence_sha256,
        model_path=resolve_project_path(
            project_root, _required_env(environment, "DIAGVUL_INFER_MODEL_PATH")
        ),
        tokenizer_path=resolve_project_path(
            project_root, _required_env(environment, "DIAGVUL_INFER_TOKENIZER_PATH")
        ),
        model_root=resolve_project_path(
            project_root,
            environment.get("DIAGVUL_INFER_LOCAL_MODEL_ROOT", "").strip()
            or _required_env(environment, "DIAGVUL_INFER_MODEL_PATH"),
        ),
        model_revision=_required_env(environment, "DIAGVUL_INFER_MODEL_REVISION"),
        tokenizer_revision=_required_env(environment, "DIAGVUL_INFER_TOKENIZER_REVISION"),
        model_manifest_path=resolve_project_path(
            project_root, _required_env(environment, "DIAGVUL_INFER_MODEL_MANIFEST_PATH")
        ),
        model_manifest_sha256=_env_sha256(environment, "DIAGVUL_INFER_MODEL_MANIFEST_SHA256"),
        served_model_name=served_model_name,
        max_model_len=max_model_len,
        data_parallel_size=data_parallel_size,
        tensor_parallel_size=tensor_parallel_size,
        api_server_count=api_server_count,
        vllm_dtype=vllm_dtype,
        data_parallel_backend=data_parallel_backend,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        gpu_memory_utilization=gpu_memory_utilization,
        logprobs_mode=logprobs_mode,
        prefix_caching=prefix_caching,
        mamba_cache_mode=mamba_cache_mode,
        language_model_only=language_model_only,
        vllm_generation_config=vllm_generation_config,
        hf_overrides=hf_overrides,
        model_class_overrides=model_class_overrides,
        cuda_devices=cuda_devices,
        nccl_net=nccl_net,
        base_url=f"http://{host}:{port}",
        tmp_root=tmp_root,
        output_path=run_result_dir / "predictions.jsonl",
        client_log_path=run_log_dir / "client.log",
        concurrency=_env_int(environment, "DIAGVUL_INFER_CLIENT_CONCURRENCY", minimum=1),
        queue_factor=_env_int(environment, "DIAGVUL_INFER_QUEUE_FACTOR", minimum=1),
        seed=seed,
        retries=_env_int(environment, "DIAGVUL_INFER_RETRIES", minimum=1),
        retry_base_seconds=_env_float(
            environment, "DIAGVUL_INFER_RETRY_BASE_SECONDS", minimum=0.0
        ),
        retryable_status_codes=retryable_status_codes,
        connect_timeout=_env_float(
            environment, "DIAGVUL_INFER_CONNECT_TIMEOUT", minimum=0.001
        ),
        read_timeout=_env_float(environment, "DIAGVUL_INFER_READ_TIMEOUT", minimum=0.001),
        write_timeout=_env_float(environment, "DIAGVUL_INFER_WRITE_TIMEOUT", minimum=0.001),
        pool_timeout=_env_float(environment, "DIAGVUL_INFER_POOL_TIMEOUT", minimum=0.001),
        keepalive_expiry=_env_float(
            environment, "DIAGVUL_INFER_KEEPALIVE_EXPIRY_SECONDS", minimum=0.0
        ),
        http2=_env_bool(environment, "DIAGVUL_INFER_HTTP2"),
        flush_every=_env_int(environment, "DIAGVUL_INFER_FLUSH_EVERY", minimum=1),
        progress_every=_env_int(environment, "DIAGVUL_INFER_PROGRESS_EVERY", minimum=1),
        local_files_only=_env_bool(environment, "DIAGVUL_INFER_LOCAL_FILES_ONLY"),
        trust_remote_code=_env_bool(environment, "DIAGVUL_INFER_TRUST_REMOTE_CODE"),
        chat_template_kwargs=chat_template_kwargs,
        model_verification=model_verification,
        thinking_enabled=thinking_enabled_bool,
        reasoning_effort=reasoning_effort,
        reasoning_parser=reasoning_parser,
        run_purpose=run_purpose,
        artifact_mode=artifact_mode,
        source_provenance=source_provenance,
        base_served_model_name=base_served_model_name,
        lora_adapter_path=lora_adapter_path,
        lora_adapter_name=lora_adapter_name,
        lora_adapter_manifest_path=lora_adapter_manifest_path,
        lora_adapter_manifest_sha256=lora_adapter_manifest_sha256,
        lora_max_rank=lora_max_rank,
        lora_dtype=lora_dtype,
    )
