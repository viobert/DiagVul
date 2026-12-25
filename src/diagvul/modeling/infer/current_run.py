from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import tomllib

from diagvul.modeling.infer.cohorts import CohortManifest, load_cohort_manifest
from diagvul.modeling.infer.config import InferenceTaskConfig, load_task_config
from diagvul.modeling.infer.model_class_overrides import validate_model_class_overrides
from diagvul.modeling.infer.source_provenance import collect_source_provenance
from diagvul.modeling.infer.task_requirements import (
    GENERATION_FIELDS,
    INFERENCE_RECIPE_SCHEMA_V1,
    INFERENCE_RECIPE_SCHEMA_V2,
    task_requirements,
)


RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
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


def _keys(
    value: Mapping[str, Any],
    *,
    location: str,
    required: set[str],
    optional: set[str] | None = None,
) -> None:
    optional = optional or set()
    missing = sorted(required - set(value))
    unknown = sorted(set(value) - required - optional)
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


def _boolean(value: Any, location: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{location} must be true or false")
    return value


def _integer(value: Any, location: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise TypeError(f"{location} must be an integer >= {minimum}")
    return value


def _number(
    value: Any,
    location: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{location} must be numeric")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{location} must be finite")
    if minimum is not None and parsed < minimum:
        raise ValueError(f"{location} must be >= {minimum}")
    if maximum is not None and parsed > maximum:
        raise ValueError(f"{location} must be <= {maximum}")
    return parsed


def _load_toml(path: Path, schema: str, location: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{location} not found: {path}")
    with path.open("rb") as handle:
        value = tomllib.load(handle)
    if value.get("schema_version") != schema:
        raise ValueError(
            f"{location}.schema_version must be {schema!r}, "
            f"got {value.get('schema_version')!r}"
        )
    return value


def _project_file(project_root: Path, raw: Any, location: str) -> Path:
    configured = Path(_string(raw, location))
    if configured.is_absolute():
        raise ValueError(f"{location} must be project-relative")
    path = (project_root / configured).resolve()
    try:
        path.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(f"{location} must stay inside the project") from exc
    if not path.is_file():
        raise FileNotFoundError(f"{location} not found: {path}")
    return path


def _absolute_directory(raw: Any, location: str) -> Path:
    path = Path(_string(raw, location))
    if not path.is_absolute():
        raise ValueError(f"{location} must be absolute")
    return path.resolve()


def _relative_directory(raw: Any, location: str) -> Path:
    path = Path(_string(raw, location))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{location} must be a safe relative path")
    return path


def _path_record(path: Path, project_root: Path) -> str:
    try:
        return path.relative_to(project_root).as_posix()
    except ValueError:
        return str(path)


def _json_object(value: Any, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{location} must be a TOML table")
    canonical_json_bytes(value)
    return value


def _selection(
    raw: dict[str, Any],
    *,
    project_root: Path,
    cohort_manifest: CohortManifest | None,
) -> tuple[dict[str, Any], dict[str, str]]:
    mode = _string(raw.get("mode"), "selection.mode")
    if mode not in {
        "all",
        "range",
        "stratified_binary",
        "explicit_indices",
        "cohort",
    }:
        raise ValueError("selection.mode is unsupported")
    normalized: dict[str, Any] = {"mode": mode}
    environment = {
        "DIAGVUL_INFER_SELECTION_MODE": mode,
        "DIAGVUL_INFER_OFFSET": "0",
        "DIAGVUL_INFER_LIMIT": "",
        "DIAGVUL_INFER_POSITIVE_COUNT": "0",
        "DIAGVUL_INFER_NEGATIVE_COUNT": "0",
        "DIAGVUL_INFER_SELECTION_SEED": "0",
        "DIAGVUL_INFER_SELECTION_INDICES_JSON": "[]",
    }
    if mode == "all":
        _keys(raw, location="selection", required={"mode"})
    elif mode == "range":
        _keys(raw, location="selection", required={"mode", "offset", "limit"})
        offset = _integer(raw["offset"], "selection.offset", minimum=0)
        limit = _integer(raw["limit"], "selection.limit", minimum=1)
        normalized.update({"offset": offset, "limit": limit})
        environment.update(
            {"DIAGVUL_INFER_OFFSET": str(offset), "DIAGVUL_INFER_LIMIT": str(limit)}
        )
    elif mode == "stratified_binary":
        _keys(
            raw,
            location="selection",
            required={"mode", "positive_count", "negative_count", "seed"},
        )
        positive = _integer(
            raw["positive_count"], "selection.positive_count", minimum=1
        )
        negative = _integer(
            raw["negative_count"], "selection.negative_count", minimum=1
        )
        seed = _integer(raw["seed"], "selection.seed", minimum=0)
        normalized.update(
            {"positive_count": positive, "negative_count": negative, "seed": seed}
        )
        environment.update(
            {
                "DIAGVUL_INFER_POSITIVE_COUNT": str(positive),
                "DIAGVUL_INFER_NEGATIVE_COUNT": str(negative),
                "DIAGVUL_INFER_SELECTION_SEED": str(seed),
            }
        )
    elif mode == "explicit_indices":
        _keys(raw, location="selection", required={"mode", "indices"})
        indices = raw["indices"]
        if (
            not isinstance(indices, list)
            or not indices
            or any(
                isinstance(index, bool) or not isinstance(index, int) or index < 0
                for index in indices
            )
            or len(indices) != len(set(indices))
        ):
            raise ValueError("selection.indices must be unique non-negative integers")
        normalized["indices"] = list(indices)
        environment["DIAGVUL_INFER_SELECTION_INDICES_JSON"] = json.dumps(
            indices, separators=(",", ":")
        )
    else:
        _keys(raw, location="selection", required={"mode", "name"})
        if cohort_manifest is None:
            raise ValueError(
                "cohort selection requires an inference-recipe.v2 manifest"
            )
        name = _string(raw["name"], "selection.name")
        cohort = cohort_manifest.select(name)
        normalized["name"] = name
        environment.update(
            {
                "DIAGVUL_INFER_SELECTION_INDICES_JSON": json.dumps(
                    cohort.ordered_dataset_indices, separators=(",", ":")
                ),
                "DIAGVUL_INFER_SELECTION_IDS_JSON": json.dumps(
                    cohort.ordered_ids, separators=(",", ":")
                ),
                "DIAGVUL_INFER_COHORT_MANIFEST_PATH": _path_record(
                    cohort_manifest.path, project_root
                ),
                "DIAGVUL_INFER_COHORT_MANIFEST_SHA256": cohort_manifest.sha256,
                "DIAGVUL_INFER_COHORT_MANIFEST_NAME": cohort_manifest.name,
                "DIAGVUL_INFER_COHORT_NAME": cohort.name,
                "DIAGVUL_INFER_COHORT_COUNT": str(cohort.count),
                "DIAGVUL_INFER_COHORT_INDEX_SEQUENCE_SHA256": (
                    cohort.index_sequence_sha256
                ),
                "DIAGVUL_INFER_COHORT_ID_SEQUENCE_SHA256": cohort.id_sequence_sha256,
            }
        )
    return normalized, environment


def resolve_current_run(
    *, project_root: Path, config_path: Path, run_id: str
) -> tuple[dict[str, str], dict[str, Any]]:
    project_root = project_root.resolve()
    config_path = config_path.resolve()
    if not project_root.is_dir():
        raise NotADirectoryError(f"project root not found: {project_root}")
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(f"invalid run_id: {run_id!r}")
    local_root = (project_root / "configs/modeling/local").resolve()
    if config_path.parent != local_root:
        raise ValueError("inference-run.v2 must be a direct configs/modeling/local file")
    run = _load_toml(config_path, "diagvul.inference-run.v2", "current run")
    _keys(
        run,
        location="current run",
        required={
            "schema_version",
            "experiment_version",
            "recipe_path",
            "model_config_path",
            "model_verification",
            "paths",
            "software",
            "selection",
            "thinking",
            "generation",
            "serving",
            "client",
            "artifacts",
        },
        optional={"purpose", "adapter"},
    )
    purpose = (
        None if "purpose" not in run else _string(run["purpose"], "purpose")
    )
    verification = _string(run["model_verification"], "model_verification")
    if verification != "trusted_local_path":
        raise ValueError("model_verification must be trusted_local_path")

    recipe_path = _project_file(project_root, run["recipe_path"], "recipe_path")
    if recipe_path.parent != (project_root / "configs/modeling/infer/recipes").resolve():
        raise ValueError("recipe_path must reference configs/modeling/infer/recipes directly")
    with recipe_path.open("rb") as handle:
        recipe = tomllib.load(handle)
    recipe_schema = _string(recipe.get("schema_version"), "recipe.schema_version")
    recipe_keys = {
        INFERENCE_RECIPE_SCHEMA_V1: {
            "schema_version",
            "name",
            "task_config_path",
            "dataset_relative_path",
            "expected_dataset_fingerprint",
            "expected_split_rows",
            "split",
        },
        INFERENCE_RECIPE_SCHEMA_V2: {
            "schema_version",
            "name",
            "task_config_path",
            "dataset_relative_path",
            "expected_dataset_fingerprint",
            "expected_split_rows",
            "split",
            "cohort_manifest_path",
            "cohort_manifest_sha256",
        },
    }
    try:
        required_recipe_keys = recipe_keys[recipe_schema]
    except KeyError as exc:
        raise ValueError(
            f"unsupported inference recipe schema: {recipe_schema!r}"
        ) from exc
    _keys(
        recipe,
        location="inference recipe",
        required=required_recipe_keys,
    )
    task_path = _project_file(
        project_root, recipe["task_config_path"], "recipe.task_config_path"
    )
    task_config: InferenceTaskConfig = load_task_config(
        task_path, project_root
    )
    task_requirements_for_run = task_requirements(task_config.schema_version)
    if recipe_schema not in task_requirements_for_run.recipe_schemas:
        raise ValueError(
            f"{task_config.schema_version} does not support recipe schema "
            f"{recipe_schema!r}"
        )
    cohort_manifest: CohortManifest | None = None
    if recipe_schema == INFERENCE_RECIPE_SCHEMA_V2:
        cohort_manifest_path = _project_file(
            project_root,
            recipe["cohort_manifest_path"],
            "recipe.cohort_manifest_path",
        )
        cohort_manifest_sha256 = _string(
            recipe["cohort_manifest_sha256"],
            "recipe.cohort_manifest_sha256",
        )
        if not SHA256_PATTERN.fullmatch(cohort_manifest_sha256):
            raise ValueError("recipe.cohort_manifest_sha256 must be lowercase SHA-256")
        cohort_manifest = load_cohort_manifest(
            cohort_manifest_path, cohort_manifest_sha256
        )
        expected_manifest_dataset = {
            "relative_path": _relative_directory(
                recipe["dataset_relative_path"], "recipe.dataset_relative_path"
            ).as_posix(),
            "split": _string(recipe["split"], "recipe.split"),
            "fingerprint": _string(
                recipe["expected_dataset_fingerprint"],
                "recipe.expected_dataset_fingerprint",
            ),
            "row_count": _integer(
                recipe["expected_split_rows"],
                "recipe.expected_split_rows",
                minimum=1,
            ),
        }
        actual_manifest_dataset = {
            "relative_path": cohort_manifest.dataset.relative_path,
            "split": cohort_manifest.dataset.split,
            "fingerprint": cohort_manifest.dataset.fingerprint,
            "row_count": cohort_manifest.dataset.row_count,
        }
        if actual_manifest_dataset != expected_manifest_dataset:
            raise ValueError("cohort manifest dataset identity differs from recipe")

    model_path_config = _project_file(
        project_root, run["model_config_path"], "model_config_path"
    )
    model = _load_toml(
        model_path_config, "diagvul.inference-model.v1", "model config"
    )
    _keys(
        model,
        location="model config",
        required={
            "schema_version",
            "name",
            "relative_directory",
            "tokenizer_relative_directory",
            "served_model_name",
            "model_revision",
            "tokenizer_revision",
            "manifest_path",
            "manifest_sha256",
            "local_files_only",
            "trust_remote_code",
        },
        optional={
            "chat_template_kwargs",
            "model_class_overrides",
            "required_hf_overrides",
        },
    )
    required_hf_overrides = _json_object(
        model.get("required_hf_overrides", {}),
        "model.required_hf_overrides",
    )
    model_class_overrides = validate_model_class_overrides(
        model.get("model_class_overrides", {}),
        location="model.model_class_overrides",
    )
    manifest_path = _project_file(
        project_root, model["manifest_path"], "model.manifest_path"
    )
    manifest_sha256 = _string(model["manifest_sha256"], "model.manifest_sha256")
    if not SHA256_PATTERN.fullmatch(manifest_sha256):
        raise ValueError("model.manifest_sha256 must be lowercase SHA-256")
    if file_sha256(manifest_path) != manifest_sha256:
        raise ValueError("model manifest SHA-256 mismatch")

    adapter: dict[str, Any] | None = None
    adapter_path: Path | None = None
    adapter_manifest_path: Path | None = None
    if "adapter" in run:
        adapter_raw = _table(run["adapter"], "adapter")
        _keys(
            adapter_raw,
            location="adapter",
            required={
                "name",
                "path",
                "manifest_path",
                "manifest_sha256",
                "max_rank",
                "dtype",
            },
        )
        adapter_name = _string(adapter_raw["name"], "adapter.name")
        base_served_model_name = _string(
            model["served_model_name"], "model.served_model_name"
        )
        if adapter_name == base_served_model_name:
            raise ValueError("adapter.name must differ from the base served model name")
        adapter_path = _absolute_directory(adapter_raw["path"], "adapter.path")
        if not adapter_path.is_dir():
            raise NotADirectoryError(f"adapter.path not found: {adapter_path}")
        adapter_manifest_path = _project_file(
            project_root, adapter_raw["manifest_path"], "adapter.manifest_path"
        )
        adapter_manifest_sha256 = _string(
            adapter_raw["manifest_sha256"], "adapter.manifest_sha256"
        )
        if not SHA256_PATTERN.fullmatch(adapter_manifest_sha256):
            raise ValueError("adapter.manifest_sha256 must be lowercase SHA-256")
        if file_sha256(adapter_manifest_path) != adapter_manifest_sha256:
            raise ValueError("adapter manifest SHA-256 mismatch")
        adapter_max_rank = _integer(
            adapter_raw["max_rank"], "adapter.max_rank", minimum=1
        )
        if adapter_max_rank not in {1, 8, 16, 32, 64, 128, 256, 320, 512}:
            raise ValueError("adapter.max_rank is unsupported by vLLM")
        adapter_dtype = _string(adapter_raw["dtype"], "adapter.dtype")
        if adapter_dtype not in {"auto", "bfloat16", "float16"}:
            raise ValueError("adapter.dtype is unsupported by vLLM")
        adapter = {
            "name": adapter_name,
            "manifest_sha256": adapter_manifest_sha256,
            "max_rank": adapter_max_rank,
            "dtype": adapter_dtype,
        }

    paths = _table(run["paths"], "paths")
    _keys(paths, location="paths", required={"conda_sh", "model_root", "data_root"})
    conda_sh = Path(_string(paths["conda_sh"], "paths.conda_sh"))
    if not conda_sh.is_absolute() or not conda_sh.is_file():
        raise FileNotFoundError("paths.conda_sh must be an existing absolute file")
    model_root = _absolute_directory(paths["model_root"], "paths.model_root")
    data_root = _absolute_directory(paths["data_root"], "paths.data_root")
    if not model_root.is_dir():
        raise NotADirectoryError(f"paths.model_root not found: {model_root}")
    if not data_root.is_dir():
        raise NotADirectoryError(f"paths.data_root not found: {data_root}")
    resolved_model_path = (model_root / _relative_directory(
        model["relative_directory"], "model.relative_directory"
    )).resolve()
    resolved_tokenizer_path = (model_root / _relative_directory(
        model["tokenizer_relative_directory"], "model.tokenizer_relative_directory"
    )).resolve()
    for resolved_path, location in (
        (resolved_model_path, "resolved model"),
        (resolved_tokenizer_path, "resolved tokenizer"),
    ):
        try:
            resolved_path.relative_to(model_root)
        except ValueError as exc:
            raise ValueError(f"{location} escapes paths.model_root") from exc
        if not resolved_path.is_dir():
            raise NotADirectoryError(f"{location} not found: {resolved_path}")

    software = _table(run["software"], "software")
    _keys(
        software,
        location="software",
        required={
            "vllm_conda_env",
            "client_conda_env",
            "expected_vllm_version",
            "expected_torch_cuda",
        },
    )
    selection, selection_env = _selection(
        _table(run["selection"], "selection"),
        project_root=project_root,
        cohort_manifest=cohort_manifest,
    )
    task_requirements_for_run.validate_selection_mode(selection["mode"])

    thinking = _table(run["thinking"], "thinking")
    _keys(
        thinking,
        location="thinking",
        required={"enabled", "reasoning_effort", "reasoning_parser"},
    )
    thinking_enabled = _boolean(thinking["enabled"], "thinking.enabled")
    effort = _string(
        thinking["reasoning_effort"], "thinking.reasoning_effort", allow_empty=True
    )
    parser = _string(
        thinking["reasoning_parser"], "thinking.reasoning_parser", allow_empty=True
    )
    thinking_mode = task_requirements_for_run.thinking_mode_for(
        task_config.strategy_id
    )
    if thinking_enabled:
        if thinking_mode != "optional":
            raise ValueError("selected task forbids thinking")
        if effort not in {"low", "medium", "high", "xhigh"} or not parser:
            raise ValueError("enabled thinking requires effort and reasoning parser")
    elif effort or parser:
        raise ValueError("disabled thinking requires empty effort and parser")

    generation = _table(run["generation"], "generation")
    generation_keys = set(GENERATION_FIELDS)
    _keys(generation, location="generation", required=generation_keys)
    generation_normalized = {
        "n": _integer(generation["n"], "generation.n", minimum=1),
        "temperature": _number(
            generation["temperature"], "generation.temperature", minimum=0.0
        ),
        "top_p": _number(
            generation["top_p"], "generation.top_p", minimum=0.0, maximum=1.0
        ),
        "top_k": _integer(generation["top_k"], "generation.top_k", minimum=0),
        "min_p": _number(
            generation["min_p"], "generation.min_p", minimum=0.0, maximum=1.0
        ),
        "presence_penalty": _number(
            generation["presence_penalty"],
            "generation.presence_penalty",
            minimum=-2.0,
            maximum=2.0,
        ),
        "frequency_penalty": _number(
            generation["frequency_penalty"],
            "generation.frequency_penalty",
            minimum=-2.0,
            maximum=2.0,
        ),
        "repetition_penalty": _number(
            generation["repetition_penalty"],
            "generation.repetition_penalty",
            minimum=0.0,
            maximum=2.0,
        ),
        "max_tokens": _integer(
            generation["max_tokens"], "generation.max_tokens", minimum=1
        ),
        "min_tokens": _integer(
            generation["min_tokens"], "generation.min_tokens", minimum=0
        ),
        "logprobs": _boolean(generation["logprobs"], "generation.logprobs"),
        "top_logprobs": _integer(
            generation["top_logprobs"], "generation.top_logprobs", minimum=0
        ),
        "structured_choice": _boolean(
            generation["structured_choice"], "generation.structured_choice"
        ),
    }
    if generation_normalized["min_tokens"] > generation_normalized["max_tokens"]:
        raise ValueError("generation.min_tokens must not exceed max_tokens")
    generation_requirements = task_requirements_for_run.generation_for(
        task_config.strategy_id
    )
    generation_requirements.validate_runtime(
        generation_normalized, task_config.generation.to_dict()
    )
    effective_generation_json = (
        canonical_json_bytes(generation_normalized).decode()
        if generation_requirements.runtime_overridable
        else ""
    )

    serving = _table(run["serving"], "serving")
    _keys(
        serving,
        location="serving",
        required={
            "cuda_devices",
            "host",
            "port",
            "data_parallel_size",
            "tensor_parallel_size",
            "api_server_count",
            "dtype",
            "data_parallel_backend",
            "max_model_len",
            "max_num_seqs",
            "max_num_batched_tokens",
            "gpu_memory_utilization",
            "logprobs_mode",
            "prefix_caching",
            "mamba_cache_mode",
            "generation_config",
            "language_model_only",
            "seed",
            "nccl_net",
            "nofile_limit",
            "busy_gpu_limit_mib",
            "ready_timeout_seconds",
            "stop_timeout_seconds",
        },
        optional={"hf_overrides"},
    )
    cuda_devices = serving["cuda_devices"]
    if (
        not isinstance(cuda_devices, list)
        or not cuda_devices
        or any(
            isinstance(item, bool) or not isinstance(item, int) or item < 0
            for item in cuda_devices
        )
        or len(cuda_devices) != len(set(cuda_devices))
    ):
        raise ValueError("serving.cuda_devices must be unique non-negative integers")
    dp = _integer(
        serving["data_parallel_size"], "serving.data_parallel_size", minimum=1
    )
    tp = _integer(
        serving["tensor_parallel_size"], "serving.tensor_parallel_size", minimum=1
    )
    api_count = _integer(
        serving["api_server_count"], "serving.api_server_count", minimum=1
    )
    if dp * tp != len(cuda_devices):
        raise ValueError("serving DP*TP must equal the CUDA device count")
    if api_count > dp:
        raise ValueError("serving.api_server_count must not exceed DP")
    host = _string(serving["host"], "serving.host")
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("serving.host must remain local-only")
    port = _integer(serving["port"], "serving.port", minimum=1)
    if port > 65535:
        raise ValueError("serving.port must be <= 65535")
    max_model_len = _integer(
        serving["max_model_len"], "serving.max_model_len", minimum=2
    )
    if generation_normalized["max_tokens"] >= max_model_len:
        raise ValueError("generation.max_tokens must be smaller than max_model_len")
    hf_overrides = _json_object(
        serving.get("hf_overrides", {}), "serving.hf_overrides"
    )
    if hf_overrides != required_hf_overrides:
        raise ValueError(
            "serving.hf_overrides must exactly match "
            "model.required_hf_overrides: "
            f"required={required_hf_overrides!r}, actual={hf_overrides!r}"
        )
    serving_logprobs_mode = _string(
        serving["logprobs_mode"], "serving.logprobs_mode"
    )
    if serving_logprobs_mode not in {
        "raw_logprobs",
        "processed_logprobs",
        "raw_logits",
        "processed_logits",
    }:
        raise ValueError(
            f"unsupported serving.logprobs_mode: {serving_logprobs_mode!r}"
        )
    serving_prefix_caching = _boolean(
        serving["prefix_caching"], "serving.prefix_caching"
    )
    serving_mamba_cache_mode = _string(
        serving["mamba_cache_mode"], "serving.mamba_cache_mode"
    )
    if serving_mamba_cache_mode not in {"none", "align", "all"}:
        raise ValueError(
            f"unsupported serving.mamba_cache_mode: {serving_mamba_cache_mode!r}"
        )
    serving_generation_config = _string(
        serving["generation_config"], "serving.generation_config"
    )
    serving_language_model_only = _boolean(
        serving["language_model_only"], "serving.language_model_only"
    )
    task_requirements_for_run.validate_serving(
        {
            "logprobs_mode": serving_logprobs_mode,
            "prefix_caching": serving_prefix_caching,
            "mamba_cache_mode": serving_mamba_cache_mode,
            "generation_config": serving_generation_config,
            "language_model_only": serving_language_model_only,
        }
    )
    if _string(serving["nccl_net"], "serving.nccl_net") != "Socket":
        raise ValueError("serving.nccl_net must be Socket")

    client = _table(run["client"], "client")
    _keys(
        client,
        location="client",
        required={
            "concurrency",
            "queue_factor",
            "retries",
            "retry_base_seconds",
            "retryable_status_codes",
            "connect_timeout",
            "read_timeout",
            "write_timeout",
            "pool_timeout",
            "keepalive_expiry_seconds",
            "http2",
            "flush_every",
            "progress_every",
        },
    )
    retryable = client["retryable_status_codes"]
    if (
        not isinstance(retryable, list)
        or not retryable
        or any(
            isinstance(code, bool)
            or not isinstance(code, int)
            or not 400 <= code <= 599
            for code in retryable
        )
        or len(retryable) != len(set(retryable))
    ):
        raise ValueError("client.retryable_status_codes are invalid")

    artifacts = _table(run["artifacts"], "artifacts")
    _keys(
        artifacts,
        location="artifacts",
        required={"result_root", "log_root", "tmp_root"},
    )
    artifact_values: dict[str, str] = {}
    for name in ("result_root", "log_root", "tmp_root"):
        raw_path = Path(_string(artifacts[name], f"artifacts.{name}"))
        if raw_path.is_absolute() or ".." in raw_path.parts:
            raise ValueError(f"artifacts.{name} must be project-relative")
        artifact_values[name] = raw_path.as_posix()

    source_provenance = (
        None if purpose is None else collect_source_provenance(project_root)
    )
    purpose_rule = task_requirements_for_run.run_purpose_policy.validate(
        purpose,
        selection_mode=selection["mode"],
        cohort_name=(
            selection.get("name") if selection["mode"] == "cohort" else None
        ),
        result_root=artifact_values["result_root"],
        source_dirty=(
            None
            if source_provenance is None
            else source_provenance["dirty"]
        ),
    )

    resolved_dataset_path = (
        data_root
        / _relative_directory(
            recipe["dataset_relative_path"], "recipe.dataset_relative_path"
        )
    ).resolve()
    try:
        resolved_dataset_path.relative_to(data_root)
    except ValueError as exc:
        raise ValueError("resolved dataset escapes paths.data_root") from exc
    if not resolved_dataset_path.is_dir():
        raise NotADirectoryError(f"resolved dataset not found: {resolved_dataset_path}")
    task_requirements_for_run.validate_dataset(
        {
            "split": _string(recipe["split"], "recipe.split"),
            "expected_split_rows": _integer(
                recipe["expected_split_rows"],
                "recipe.expected_split_rows",
                minimum=1,
            ),
            "expected_dataset_fingerprint": _string(
                recipe["expected_dataset_fingerprint"],
                "recipe.expected_dataset_fingerprint",
            ),
        }
    )

    chat_kwargs = (
        {"enable_thinking": True, "reasoning_effort": effort}
        if thinking_enabled
        else {"enable_thinking": False}
    )
    environment = {
        "DIAGVUL_INFER_EXPERIMENT_VERSION": _string(
            run["experiment_version"], "experiment_version"
        ),
        "DIAGVUL_INFER_CONDA_SH": str(conda_sh),
        "DIAGVUL_INFER_VLLM_CONDA_ENV": _string(
            software["vllm_conda_env"], "software.vllm_conda_env"
        ),
        "DIAGVUL_INFER_CLIENT_CONDA_ENV": _string(
            software["client_conda_env"], "software.client_conda_env"
        ),
        "DIAGVUL_INFER_LOCAL_MODEL_ROOT": str(model_root),
        "DIAGVUL_INFER_LOCAL_DATA_ROOT": str(data_root),
        "DIAGVUL_INFER_EXPECTED_VLLM_VERSION": _string(
            software["expected_vllm_version"], "software.expected_vllm_version"
        ),
        "DIAGVUL_INFER_EXPECTED_TORCH_CUDA": _string(
            software["expected_torch_cuda"], "software.expected_torch_cuda"
        ),
        "DIAGVUL_INFER_NCCL_NET": "Socket",
        "DIAGVUL_INFER_NOFILE_LIMIT": str(
            _integer(serving["nofile_limit"], "serving.nofile_limit", minimum=1)
        ),
        "DIAGVUL_INFER_BUSY_GPU_LIMIT_MIB": str(
            _integer(
                serving["busy_gpu_limit_mib"],
                "serving.busy_gpu_limit_mib",
                minimum=0,
            )
        ),
        "DIAGVUL_INFER_READY_TIMEOUT_SECONDS": str(
            _integer(
                serving["ready_timeout_seconds"],
                "serving.ready_timeout_seconds",
                minimum=1,
            )
        ),
        "DIAGVUL_INFER_STOP_TIMEOUT_SECONDS": str(
            _integer(
                serving["stop_timeout_seconds"],
                "serving.stop_timeout_seconds",
                minimum=1,
            )
        ),
        "DIAGVUL_INFER_TASK_CONFIG_PATH": _path_record(task_path, project_root),
        "DIAGVUL_INFER_RESULT_ROOT": artifact_values["result_root"],
        "DIAGVUL_INFER_LOG_ROOT": artifact_values["log_root"],
        "DIAGVUL_INFER_TMP_ROOT": artifact_values["tmp_root"],
        "DIAGVUL_INFER_DATASET_PATH": str(resolved_dataset_path),
        "DIAGVUL_INFER_EXPECTED_DATASET_FINGERPRINT": _string(
            recipe["expected_dataset_fingerprint"],
            "recipe.expected_dataset_fingerprint",
        ),
        "DIAGVUL_INFER_EXPECTED_SPLIT_ROWS": str(
            _integer(
                recipe["expected_split_rows"],
                "recipe.expected_split_rows",
                minimum=1,
            )
        ),
        "DIAGVUL_INFER_SPLIT": _string(recipe["split"], "recipe.split"),
        "DIAGVUL_INFER_MODEL_PATH": str(resolved_model_path),
        "DIAGVUL_INFER_TOKENIZER_PATH": str(resolved_tokenizer_path),
        "DIAGVUL_INFER_BASE_SERVED_MODEL_NAME": _string(
            model["served_model_name"], "model.served_model_name"
        ),
        "DIAGVUL_INFER_SERVED_MODEL_NAME": (
            _string(model["served_model_name"], "model.served_model_name")
            if adapter is None
            else adapter["name"]
        ),
        "DIAGVUL_INFER_LORA_ENABLED": str(adapter is not None).lower(),
        "DIAGVUL_INFER_LORA_ADAPTER_PATH": (
            "" if adapter_path is None else str(adapter_path)
        ),
        "DIAGVUL_INFER_LORA_ADAPTER_NAME": (
            "" if adapter is None else adapter["name"]
        ),
        "DIAGVUL_INFER_LORA_ADAPTER_MANIFEST_PATH": (
            ""
            if adapter_manifest_path is None
            else _path_record(adapter_manifest_path, project_root)
        ),
        "DIAGVUL_INFER_LORA_ADAPTER_MANIFEST_SHA256": (
            "" if adapter is None else adapter["manifest_sha256"]
        ),
        "DIAGVUL_INFER_LORA_MAX_RANK": (
            "" if adapter is None else str(adapter["max_rank"])
        ),
        "DIAGVUL_INFER_LORA_DTYPE": "" if adapter is None else adapter["dtype"],
        "DIAGVUL_INFER_MODEL_REVISION": _string(
            model["model_revision"], "model.model_revision"
        ),
        "DIAGVUL_INFER_TOKENIZER_REVISION": _string(
            model["tokenizer_revision"], "model.tokenizer_revision"
        ),
        "DIAGVUL_INFER_MODEL_MANIFEST_PATH": _path_record(manifest_path, project_root),
        "DIAGVUL_INFER_MODEL_MANIFEST_SHA256": manifest_sha256,
        "DIAGVUL_INFER_LOCAL_FILES_ONLY": str(
            _boolean(model["local_files_only"], "model.local_files_only")
        ).lower(),
        "DIAGVUL_INFER_TRUST_REMOTE_CODE": str(
            _boolean(model["trust_remote_code"], "model.trust_remote_code")
        ).lower(),
        "DIAGVUL_INFER_CHAT_TEMPLATE_KWARGS_JSON": canonical_json_bytes(chat_kwargs).decode(),
        "DIAGVUL_INFER_MODEL_VERIFICATION": verification,
        "DIAGVUL_INFER_THINKING_ENABLED": str(thinking_enabled).lower(),
        "DIAGVUL_INFER_REASONING_EFFORT": effort,
        "DIAGVUL_INFER_REASONING_PARSER": parser,
        "DIAGVUL_INFER_EFFECTIVE_GENERATION_JSON": effective_generation_json,
        "DIAGVUL_INFER_CUDA_DEVICES": ",".join(str(item) for item in cuda_devices),
        "DIAGVUL_INFER_HOST": host,
        "DIAGVUL_INFER_PORT": str(port),
        "DIAGVUL_INFER_DP_SIZE": str(dp),
        "DIAGVUL_INFER_TP_SIZE": str(tp),
        "DIAGVUL_INFER_API_SERVER_COUNT": str(api_count),
        "DIAGVUL_INFER_VLLM_DTYPE": _string(serving["dtype"], "serving.dtype"),
        "DIAGVUL_INFER_DP_BACKEND": _string(
            serving["data_parallel_backend"], "serving.data_parallel_backend"
        ),
        "DIAGVUL_INFER_MAX_MODEL_LEN": str(max_model_len),
        "DIAGVUL_INFER_MAX_NUM_SEQS": str(
            _integer(serving["max_num_seqs"], "serving.max_num_seqs", minimum=1)
        ),
        "DIAGVUL_INFER_MAX_NUM_BATCHED_TOKENS": str(
            _integer(
                serving["max_num_batched_tokens"],
                "serving.max_num_batched_tokens",
                minimum=1,
            )
        ),
        "DIAGVUL_INFER_GPU_MEMORY_UTILIZATION": str(
            _number(
                serving["gpu_memory_utilization"],
                "serving.gpu_memory_utilization",
                minimum=0.000001,
                maximum=1.0,
            )
        ),
        "DIAGVUL_INFER_LOGPROBS_MODE": serving_logprobs_mode,
        "DIAGVUL_INFER_ENABLE_PREFIX_CACHING": str(serving_prefix_caching).lower(),
        "DIAGVUL_INFER_MAMBA_CACHE_MODE": serving_mamba_cache_mode,
        "DIAGVUL_INFER_VLLM_GENERATION_CONFIG": serving_generation_config,
        "DIAGVUL_INFER_HF_OVERRIDES_JSON": canonical_json_bytes(hf_overrides).decode(),
        "DIAGVUL_INFER_MODEL_CLASS_OVERRIDES_JSON": canonical_json_bytes(
            model_class_overrides
        ).decode(),
        "DIAGVUL_INFER_LANGUAGE_MODEL_ONLY": str(
            serving_language_model_only
        ).lower(),
        "DIAGVUL_INFER_SEED": str(
            _integer(serving["seed"], "serving.seed", minimum=0)
        ),
        "DIAGVUL_INFER_CLIENT_CONCURRENCY": str(
            _integer(client["concurrency"], "client.concurrency", minimum=1)
        ),
        "DIAGVUL_INFER_QUEUE_FACTOR": str(
            _integer(client["queue_factor"], "client.queue_factor", minimum=1)
        ),
        "DIAGVUL_INFER_RETRIES": str(
            _integer(client["retries"], "client.retries", minimum=1)
        ),
        "DIAGVUL_INFER_RETRY_BASE_SECONDS": str(
            _number(
                client["retry_base_seconds"],
                "client.retry_base_seconds",
                minimum=0.0,
            )
        ),
        "DIAGVUL_INFER_RETRYABLE_STATUS_CODES": ",".join(str(code) for code in retryable),
        "DIAGVUL_INFER_CONNECT_TIMEOUT": str(
            _number(
                client["connect_timeout"], "client.connect_timeout", minimum=0.001
            )
        ),
        "DIAGVUL_INFER_READ_TIMEOUT": str(
            _number(client["read_timeout"], "client.read_timeout", minimum=0.001)
        ),
        "DIAGVUL_INFER_WRITE_TIMEOUT": str(
            _number(client["write_timeout"], "client.write_timeout", minimum=0.001)
        ),
        "DIAGVUL_INFER_POOL_TIMEOUT": str(
            _number(client["pool_timeout"], "client.pool_timeout", minimum=0.001)
        ),
        "DIAGVUL_INFER_KEEPALIVE_EXPIRY_SECONDS": str(
            _number(
                client["keepalive_expiry_seconds"],
                "client.keepalive_expiry_seconds",
                minimum=0.0,
            )
        ),
        "DIAGVUL_INFER_HTTP2": str(_boolean(client["http2"], "client.http2")).lower(),
        "DIAGVUL_INFER_FLUSH_EVERY": str(
            _integer(client["flush_every"], "client.flush_every", minimum=1)
        ),
        "DIAGVUL_INFER_PROGRESS_EVERY": str(
            _integer(client["progress_every"], "client.progress_every", minimum=1)
        ),
        **selection_env,
    }

    if purpose is not None:
        if source_provenance is None or purpose_rule is None:
            raise RuntimeError("run purpose was not bound to source provenance")
        environment.update(
            {
                "DIAGVUL_INFER_RUN_PURPOSE": purpose,
                "DIAGVUL_INFER_SOURCE_PROVENANCE_JSON": canonical_json_bytes(
                    source_provenance
                ).decode("utf-8"),
            }
        )

    public_sources = {
        "current_run": {
            "path": _path_record(config_path, project_root),
            "sha256": file_sha256(config_path),
        },
        "recipe": {
            "path": _path_record(recipe_path, project_root),
            "sha256": file_sha256(recipe_path),
        },
        "task": {
            "path": _path_record(task_path, project_root),
            "sha256": file_sha256(task_path),
        },
        "model": {
            "path": _path_record(model_path_config, project_root),
            "sha256": file_sha256(model_path_config),
        },
        "model_manifest": {
            "path": _path_record(manifest_path, project_root),
            "sha256": manifest_sha256,
        },
    }
    if cohort_manifest is not None:
        public_sources["cohort_manifest"] = {
            "path": _path_record(cohort_manifest.path, project_root),
            "sha256": cohort_manifest.sha256,
        }
    if adapter_manifest_path is not None and adapter is not None:
        public_sources["lora_adapter_manifest"] = {
            "path": _path_record(adapter_manifest_path, project_root),
            "sha256": adapter["manifest_sha256"],
        }
    sources: dict[str, Any] = {"public": public_sources}
    if source_provenance is not None:
        sources["code"] = source_provenance
    protocol_model = {
        "name": model["name"],
        "served_model_name": environment["DIAGVUL_INFER_SERVED_MODEL_NAME"],
        "model_revision": model["model_revision"],
        "tokenizer_revision": model["tokenizer_revision"],
        "manifest_sha256": manifest_sha256,
        "verification": verification,
    }
    if adapter is not None:
        protocol_model["base_served_model_name"] = model["served_model_name"]
    if model_class_overrides:
        protocol_model["model_class_overrides"] = model_class_overrides

    protocol = {
        "schema_version": "diagvul.inference-protocol.v2",
        "recipe": recipe,
        "task_config_sha256": public_sources["task"]["sha256"],
        "model": protocol_model,
        "selection": selection,
        "thinking": {
            "enabled": thinking_enabled,
            "reasoning_effort": effort or None,
            "reasoning_parser": parser or None,
        },
        "generation": generation_normalized,
        "serving_semantics": {
            key: serving[key]
            for key in (
                "dtype",
                "max_model_len",
                "logprobs_mode",
                "prefix_caching",
                "mamba_cache_mode",
                "generation_config",
                "language_model_only",
                "seed",
            )
        } | {"hf_overrides": hf_overrides},
    }
    if adapter is not None:
        protocol["adapter"] = adapter
    if purpose is not None:
        if source_provenance is None or purpose_rule is None:
            raise RuntimeError("run purpose protocol binding is incomplete")
        protocol.update(
            {
                "purpose": purpose,
                "artifact_mode": purpose_rule.artifact_mode,
                "source_provenance": source_provenance,
            }
        )
    protocol_sha256 = canonical_json_sha256(protocol)
    execution = {
        "schema_version": "diagvul.inference-execution.v2",
        "protocol_sha256": protocol_sha256,
        "run_id": run_id,
        "paths": {
            "model": str(resolved_model_path),
            "tokenizer": str(resolved_tokenizer_path),
            "dataset": environment["DIAGVUL_INFER_DATASET_PATH"],
        },
        "software": software,
        "resources": serving,
        "client": client,
        "artifacts": artifacts,
    }
    if adapter_path is not None:
        execution["paths"]["adapter"] = str(adapter_path)
    execution_sha256 = canonical_json_sha256(execution)
    resolved = {
        "schema_version": "diagvul.resolved-runtime.v2",
        "run_id": run_id,
        "protocol_sha256": protocol_sha256,
        "execution_sha256": execution_sha256,
        "sources": sources,
        "protocol": protocol,
        "execution": execution,
        "environment": environment,
    }
    return environment, resolved


__all__ = [
    "canonical_json_sha256",
    "file_sha256",
    "resolve_current_run",
]
