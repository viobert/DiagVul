from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import tomllib

from diagvul.modeling.infer.current_run import resolve_current_run


RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
LOCAL_KEY_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]*$")

HOST_KEYS = frozenset(
    {
        "DIAGVUL_INFER_CONDA_SH",
        "DIAGVUL_INFER_VLLM_CONDA_ENV",
        "DIAGVUL_INFER_CLIENT_CONDA_ENV",
        "DIAGVUL_INFER_LOCAL_MODEL_ROOT",
        "DIAGVUL_INFER_LOCAL_DATA_ROOT",
        "DIAGVUL_INFER_EXPECTED_VLLM_VERSION",
        "DIAGVUL_INFER_EXPECTED_TORCH_CUDA",
        "DIAGVUL_INFER_NCCL_NET",
        "DIAGVUL_INFER_NOFILE_LIMIT",
        "DIAGVUL_INFER_BUSY_GPU_LIMIT_MIB",
        "DIAGVUL_INFER_READY_TIMEOUT_SECONDS",
        "DIAGVUL_INFER_STOP_TIMEOUT_SECONDS",
    }
)
ALLOCATION_KEYS = frozenset(
    {"DIAGVUL_INFER_CUDA_DEVICES", "DIAGVUL_INFER_HOST", "DIAGVUL_INFER_PORT"}
)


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


def _check_keys(
    value: Mapping[str, Any],
    *,
    location: str,
    required: set[str],
    optional: set[str] | None = None,
) -> None:
    optional = optional or set()
    missing = sorted(required - set(value))
    unknown = sorted(set(value) - required - optional)
    if missing:
        raise ValueError(f"{location} is missing keys: {missing}")
    if unknown:
        raise ValueError(f"{location} contains unknown keys: {unknown}")


def _table(value: Any, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{location} must be a TOML table")
    return value


def _string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{location} must be a non-empty string")
    return value.strip()


def _boolean(value: Any, location: str) -> bool:
    if not isinstance(value, bool):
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
    if not isinstance(value, dict):
        raise TypeError(f"{location} must be a TOML document")
    actual_schema = value.get("schema_version")
    if actual_schema != schema:
        raise ValueError(
            f"{location}.schema_version mismatch: "
            f"expected={schema!r}, actual={actual_schema!r}"
        )
    return value


def _project_file(project_root: Path, raw: Any, location: str) -> Path:
    value = _string(raw, location)
    path = Path(value)
    if path.is_absolute():
        raise ValueError(f"{location} must be project-relative")
    resolved = (project_root / path).resolve()
    try:
        resolved.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(f"{location} must stay inside the project root") from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"{location} not found: {resolved}")
    return resolved


def _relative_directory(raw: Any, location: str) -> Path:
    value = _string(raw, location)
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{location} must be a safe relative path")
    return path


def _absolute_directory(raw: str, location: str) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{location} must be an absolute path")
    return path.resolve()


def read_local_env(
    path: Path, *, expected_keys: frozenset[str], location: str
) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(
            f"{location} not found: {path}; copy the matching .env.example first"
        )
    parsed: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if not separator or not LOCAL_KEY_PATTERN.fullmatch(key):
            raise ValueError(
                f"{location}:{line_number} must be an unquoted KEY=value assignment"
            )
        if key in parsed:
            raise ValueError(f"{location} repeats key {key}")
        if not value:
            raise ValueError(f"{location}.{key} must not be empty")
        if any(character in value for character in ("\x00", "\n", "\r")):
            raise ValueError(f"{location}.{key} contains an invalid character")
        parsed[key] = value
    missing = sorted(expected_keys - set(parsed))
    unknown = sorted(set(parsed) - expected_keys)
    if missing:
        raise ValueError(f"{location} is missing keys: {missing}")
    if unknown:
        raise ValueError(f"{location} contains unknown keys: {unknown}")
    return parsed


def _env_int(values: Mapping[str, str], key: str, *, minimum: int) -> int:
    raw = values[key]
    if not re.fullmatch(r"[0-9]+", raw):
        raise ValueError(f"{key} must be an integer >= {minimum}")
    parsed = int(raw)
    if parsed < minimum:
        raise ValueError(f"{key} must be >= {minimum}")
    return parsed


def _bool_string(value: bool) -> str:
    return "true" if value else "false"


def _stringify(value: str | int | float) -> str:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("resolved numeric values must be finite")
        return str(value)
    return str(value)


def _validated_json_object(value: Any, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{location} must be a TOML table")

    def validate(item: Any, item_location: str) -> None:
        if item is None or isinstance(item, (str, bool, int)):
            return
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError(f"{item_location} must be finite")
            return
        if isinstance(item, list):
            for index, child in enumerate(item):
                validate(child, f"{item_location}[{index}]")
            return
        if isinstance(item, dict):
            for key, child in item.items():
                if not isinstance(key, str) or not key:
                    raise TypeError(
                        f"{item_location} keys must be non-empty strings"
                    )
                validate(child, f"{item_location}.{key}")
            return
        raise TypeError(f"{item_location} is not JSON-compatible")

    validate(value, location)
    return value


def _path_for_record(path: Path, project_root: Path) -> str:
    try:
        return path.relative_to(project_root).as_posix()
    except ValueError:
        return str(path)


def resolve_runtime(
    *,
    project_root: Path,
    run_spec_path: Path,
    host_config_path: Path,
    allocation_config_path: Path,
    run_id: str,
) -> tuple[dict[str, str], dict[str, Any]]:
    project_root = project_root.resolve()
    run_spec_path = run_spec_path.resolve()
    host_config_path = host_config_path.resolve()
    allocation_config_path = allocation_config_path.resolve()
    if not project_root.is_dir():
        raise NotADirectoryError(f"project root not found: {project_root}")
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(f"invalid run_id: {run_id!r}")
    try:
        run_spec_path.relative_to(project_root)
    except ValueError as exc:
        raise ValueError("run spec must stay inside the project root") from exc
    active_run_directory = (project_root / "configs/modeling/infer/runs").resolve()
    if run_spec_path.parent != active_run_directory:
        raise ValueError(
            "run spec must be a direct active entry under configs/modeling/infer/runs; "
            "archive and compatibility snapshots are not executable"
        )

    host = read_local_env(
        host_config_path, expected_keys=HOST_KEYS, location="host config"
    )
    allocation = read_local_env(
        allocation_config_path,
        expected_keys=ALLOCATION_KEYS,
        location="allocation config",
    )
    conda_path = Path(host["DIAGVUL_INFER_CONDA_SH"]).expanduser()
    if not conda_path.is_absolute() or not conda_path.is_file():
        raise FileNotFoundError(
            f"DIAGVUL_INFER_CONDA_SH must be an existing absolute file: {conda_path}"
        )
    model_root = _absolute_directory(
        host["DIAGVUL_INFER_LOCAL_MODEL_ROOT"], "DIAGVUL_INFER_LOCAL_MODEL_ROOT"
    )
    data_root = _absolute_directory(
        host["DIAGVUL_INFER_LOCAL_DATA_ROOT"], "DIAGVUL_INFER_LOCAL_DATA_ROOT"
    )
    _env_int(host, "DIAGVUL_INFER_NOFILE_LIMIT", minimum=1)
    _env_int(host, "DIAGVUL_INFER_BUSY_GPU_LIMIT_MIB", minimum=0)
    _env_int(host, "DIAGVUL_INFER_READY_TIMEOUT_SECONDS", minimum=1)
    _env_int(host, "DIAGVUL_INFER_STOP_TIMEOUT_SECONDS", minimum=1)
    if host["DIAGVUL_INFER_NCCL_NET"] != "Socket":
        raise ValueError(
            "DIAGVUL_INFER_NCCL_NET must be exactly 'Socket' for the frozen host "
            "execution profile"
        )
    port = _env_int(allocation, "DIAGVUL_INFER_PORT", minimum=1)
    if port > 65535:
        raise ValueError("DIAGVUL_INFER_PORT must be <= 65535")
    cuda_devices = allocation["DIAGVUL_INFER_CUDA_DEVICES"].split(",")
    if not cuda_devices or any(not item.isdigit() for item in cuda_devices):
        raise ValueError("DIAGVUL_INFER_CUDA_DEVICES must be comma-separated GPU indices")
    if len(cuda_devices) != len(set(cuda_devices)):
        raise ValueError("DIAGVUL_INFER_CUDA_DEVICES must not contain duplicates")

    run = _load_toml(
        run_spec_path, "diagvul.inference-run.v1", "run spec"
    )
    _check_keys(
        run,
        location="run spec",
        required={
            "schema_version",
            "experiment_version",
            "experiment_config_path",
            "model_config_path",
            "serving_config_path",
            "artifacts",
            "client",
        },
    )
    experiment_path = _project_file(
        project_root, run["experiment_config_path"], "experiment_config_path"
    )
    model_path = _project_file(
        project_root, run["model_config_path"], "model_config_path"
    )
    serving_path = _project_file(
        project_root, run["serving_config_path"], "serving_config_path"
    )

    experiment = _load_toml(
        experiment_path,
        "diagvul.inference-experiment.v1",
        "experiment config",
    )
    _check_keys(
        experiment,
        location="experiment config",
        required={
            "schema_version",
            "name",
            "task_config_path",
            "dataset_relative_path",
            "expected_dataset_fingerprint",
            "expected_split_rows",
            "split",
            "selection",
        },
    )
    _string(experiment["name"], "experiment.name")
    selection = _table(experiment["selection"], "experiment.selection")
    _check_keys(
        selection,
        location="experiment.selection",
        required={"mode", "offset", "positive_count", "negative_count", "seed"},
        optional={"limit"},
    )
    selection_mode = _string(selection["mode"], "experiment.selection.mode")
    if selection_mode not in {"all", "range", "stratified_binary"}:
        raise ValueError("experiment.selection.mode is unsupported")
    offset = _integer(selection["offset"], "experiment.selection.offset", minimum=0)
    positive_count = _integer(
        selection["positive_count"],
        "experiment.selection.positive_count",
        minimum=0,
    )
    negative_count = _integer(
        selection["negative_count"],
        "experiment.selection.negative_count",
        minimum=0,
    )
    selection_seed = _integer(
        selection["seed"], "experiment.selection.seed", minimum=0
    )
    limit = selection.get("limit")
    if limit is not None:
        limit = _integer(limit, "experiment.selection.limit", minimum=1)
    if selection_mode == "all":
        if offset or limit is not None or positive_count or negative_count:
            raise ValueError("all selection cannot set a range or class counts")
    elif selection_mode == "range":
        if limit is None or positive_count or negative_count:
            raise ValueError("range selection requires limit and zero class counts")
    elif offset or limit is not None or positive_count < 1 or negative_count < 1:
        raise ValueError(
            "stratified_binary selection requires positive/negative counts and no range"
        )
    task_path = _project_file(
        project_root, experiment["task_config_path"], "task_config_path"
    )
    dataset_relative = _relative_directory(
        experiment["dataset_relative_path"], "dataset_relative_path"
    )
    expected_rows = _integer(
        experiment["expected_split_rows"], "expected_split_rows", minimum=1
    )

    model = _load_toml(model_path, "diagvul.inference-model.v1", "model config")
    _check_keys(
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
            "chat_template_kwargs",
        },
    )
    _string(model["name"], "model.name")
    model_relative = _relative_directory(
        model["relative_directory"], "model.relative_directory"
    )
    tokenizer_relative = _relative_directory(
        model["tokenizer_relative_directory"],
        "model.tokenizer_relative_directory",
    )
    manifest_path = _project_file(
        project_root, model["manifest_path"], "model.manifest_path"
    )
    manifest_sha256 = _string(model["manifest_sha256"], "model.manifest_sha256")
    if not SHA256_PATTERN.fullmatch(manifest_sha256):
        raise ValueError("model.manifest_sha256 must be lowercase 64-character SHA-256")
    actual_manifest_sha256 = file_sha256(manifest_path)
    if actual_manifest_sha256 != manifest_sha256:
        raise ValueError(
            "model manifest SHA-256 mismatch: "
            f"expected={manifest_sha256}, actual={actual_manifest_sha256}"
        )
    chat_kwargs = _table(model["chat_template_kwargs"], "chat_template_kwargs")
    if not all(isinstance(key, str) and key for key in chat_kwargs):
        raise TypeError("chat_template_kwargs keys must be non-empty strings")

    serving = _load_toml(
        serving_path, "diagvul.inference-serving.v1", "serving config"
    )
    _check_keys(
        serving,
        location="serving config",
        required={
            "schema_version",
            "name",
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
        },
        optional={"hf_overrides"},
    )
    _string(serving["name"], "serving.name")
    dp_size = _integer(serving["data_parallel_size"], "data_parallel_size", minimum=1)
    tp_size = _integer(serving["tensor_parallel_size"], "tensor_parallel_size", minimum=1)
    api_count = _integer(serving["api_server_count"], "api_server_count", minimum=1)
    if dp_size * tp_size != len(cuda_devices):
        raise ValueError(
            "serving DP*TP must equal the local allocation GPU count: "
            f"{dp_size}*{tp_size} != {len(cuda_devices)}"
        )
    if api_count > dp_size:
        raise ValueError("api_server_count must not exceed data_parallel_size")
    max_model_len = _integer(serving["max_model_len"], "max_model_len", minimum=2)
    max_num_seqs = _integer(serving["max_num_seqs"], "max_num_seqs", minimum=1)
    max_batched = _integer(
        serving["max_num_batched_tokens"], "max_num_batched_tokens", minimum=1
    )
    gpu_utilization = _number(
        serving["gpu_memory_utilization"],
        "gpu_memory_utilization",
        minimum=0.000001,
        maximum=1.0,
    )
    serving_seed = _integer(serving["seed"], "serving.seed", minimum=0)
    hf_overrides = _validated_json_object(
        serving.get("hf_overrides", {}), "serving.hf_overrides"
    )
    normalized_serving = dict(serving)
    normalized_serving["hf_overrides"] = hf_overrides

    artifacts = _table(run["artifacts"], "run.artifacts")
    _check_keys(
        artifacts,
        location="run.artifacts",
        required={"result_root", "log_root", "tmp_root"},
    )
    artifact_paths: dict[str, str] = {}
    for key in ("result_root", "log_root", "tmp_root"):
        raw_path = _string(artifacts[key], f"run.artifacts.{key}")
        if Path(raw_path).is_absolute():
            raise ValueError(f"run.artifacts.{key} must be project-relative")
        resolved_path = (project_root / raw_path).resolve()
        try:
            resolved_path.relative_to(project_root)
        except ValueError as exc:
            raise ValueError(f"run.artifacts.{key} must stay inside the project") from exc
        if resolved_path == project_root:
            raise ValueError(f"run.artifacts.{key} must not be the project root")
        artifact_paths[key] = raw_path

    client = _table(run["client"], "run.client")
    _check_keys(
        client,
        location="run.client",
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
    retryable_codes = client["retryable_status_codes"]
    if (
        not isinstance(retryable_codes, list)
        or not retryable_codes
        or any(
            isinstance(code, bool)
            or not isinstance(code, int)
            or code < 400
            or code > 599
            for code in retryable_codes
        )
        or len(retryable_codes) != len(set(retryable_codes))
    ):
        raise ValueError(
            "run.client.retryable_status_codes must be unique 4xx/5xx HTTP codes"
        )
    client_values = {
        "concurrency": _integer(client["concurrency"], "client.concurrency", minimum=1),
        "queue_factor": _integer(client["queue_factor"], "client.queue_factor", minimum=1),
        "retries": _integer(client["retries"], "client.retries", minimum=1),
        "retry_base_seconds": _number(
            client["retry_base_seconds"], "client.retry_base_seconds", minimum=0.0
        ),
        "connect_timeout": _number(
            client["connect_timeout"], "client.connect_timeout", minimum=0.001
        ),
        "read_timeout": _number(
            client["read_timeout"], "client.read_timeout", minimum=0.001
        ),
        "write_timeout": _number(
            client["write_timeout"], "client.write_timeout", minimum=0.001
        ),
        "pool_timeout": _number(
            client["pool_timeout"], "client.pool_timeout", minimum=0.001
        ),
        "keepalive_expiry_seconds": _number(
            client["keepalive_expiry_seconds"],
            "client.keepalive_expiry_seconds",
            minimum=0.0,
        ),
        "http2": _boolean(client["http2"], "client.http2"),
        "flush_every": _integer(client["flush_every"], "client.flush_every", minimum=1),
        "progress_every": _integer(
            client["progress_every"], "client.progress_every", minimum=1
        ),
    }

    environment = dict(host)
    environment.update(allocation)
    environment.update(
        {
            "DIAGVUL_INFER_EXPERIMENT_VERSION": _string(
                run["experiment_version"], "run.experiment_version"
            ),
            "DIAGVUL_INFER_TASK_CONFIG_PATH": _path_for_record(task_path, project_root),
            "DIAGVUL_INFER_RESULT_ROOT": artifact_paths["result_root"],
            "DIAGVUL_INFER_LOG_ROOT": artifact_paths["log_root"],
            "DIAGVUL_INFER_TMP_ROOT": artifact_paths["tmp_root"],
            "DIAGVUL_INFER_DATASET_PATH": str((data_root / dataset_relative).resolve()),
            "DIAGVUL_INFER_EXPECTED_DATASET_FINGERPRINT": _string(
                experiment["expected_dataset_fingerprint"],
                "expected_dataset_fingerprint",
            ),
            "DIAGVUL_INFER_EXPECTED_SPLIT_ROWS": str(expected_rows),
            "DIAGVUL_INFER_SPLIT": _string(experiment["split"], "experiment.split"),
            "DIAGVUL_INFER_SELECTION_MODE": selection_mode,
            "DIAGVUL_INFER_OFFSET": str(offset),
            "DIAGVUL_INFER_LIMIT": "" if limit is None else str(limit),
            "DIAGVUL_INFER_POSITIVE_COUNT": str(positive_count),
            "DIAGVUL_INFER_NEGATIVE_COUNT": str(negative_count),
            "DIAGVUL_INFER_SELECTION_SEED": str(selection_seed),
            "DIAGVUL_INFER_MODEL_PATH": str((model_root / model_relative).resolve()),
            "DIAGVUL_INFER_TOKENIZER_PATH": str((model_root / tokenizer_relative).resolve()),
            "DIAGVUL_INFER_SERVED_MODEL_NAME": _string(
                model["served_model_name"], "model.served_model_name"
            ),
            "DIAGVUL_INFER_MODEL_REVISION": _string(
                model["model_revision"], "model.model_revision"
            ),
            "DIAGVUL_INFER_TOKENIZER_REVISION": _string(
                model["tokenizer_revision"], "model.tokenizer_revision"
            ),
            "DIAGVUL_INFER_MODEL_MANIFEST_PATH": _path_for_record(
                manifest_path, project_root
            ),
            "DIAGVUL_INFER_MODEL_MANIFEST_SHA256": manifest_sha256,
            "DIAGVUL_INFER_LOCAL_FILES_ONLY": _bool_string(
                _boolean(model["local_files_only"], "model.local_files_only")
            ),
            "DIAGVUL_INFER_TRUST_REMOTE_CODE": _bool_string(
                _boolean(model["trust_remote_code"], "model.trust_remote_code")
            ),
            "DIAGVUL_INFER_CHAT_TEMPLATE_KWARGS_JSON": canonical_json_bytes(
                chat_kwargs
            ).decode("utf-8"),
            "DIAGVUL_INFER_DP_SIZE": str(dp_size),
            "DIAGVUL_INFER_TP_SIZE": str(tp_size),
            "DIAGVUL_INFER_API_SERVER_COUNT": str(api_count),
            "DIAGVUL_INFER_VLLM_DTYPE": _string(serving["dtype"], "serving.dtype"),
            "DIAGVUL_INFER_DP_BACKEND": _string(
                serving["data_parallel_backend"], "serving.data_parallel_backend"
            ),
            "DIAGVUL_INFER_MAX_MODEL_LEN": str(max_model_len),
            "DIAGVUL_INFER_MAX_NUM_SEQS": str(max_num_seqs),
            "DIAGVUL_INFER_MAX_NUM_BATCHED_TOKENS": str(max_batched),
            "DIAGVUL_INFER_GPU_MEMORY_UTILIZATION": _stringify(gpu_utilization),
            "DIAGVUL_INFER_LOGPROBS_MODE": _string(
                serving["logprobs_mode"], "serving.logprobs_mode"
            ),
            "DIAGVUL_INFER_ENABLE_PREFIX_CACHING": _bool_string(
                _boolean(serving["prefix_caching"], "serving.prefix_caching")
            ),
            "DIAGVUL_INFER_MAMBA_CACHE_MODE": _string(
                serving["mamba_cache_mode"], "serving.mamba_cache_mode"
            ),
            "DIAGVUL_INFER_VLLM_GENERATION_CONFIG": _string(
                serving["generation_config"], "serving.generation_config"
            ),
            "DIAGVUL_INFER_HF_OVERRIDES_JSON": canonical_json_bytes(
                hf_overrides
            ).decode("utf-8"),
            "DIAGVUL_INFER_LANGUAGE_MODEL_ONLY": _bool_string(
                _boolean(serving["language_model_only"], "serving.language_model_only")
            ),
            "DIAGVUL_INFER_SEED": str(serving_seed),
            "DIAGVUL_INFER_CLIENT_CONCURRENCY": str(client_values["concurrency"]),
            "DIAGVUL_INFER_QUEUE_FACTOR": str(client_values["queue_factor"]),
            "DIAGVUL_INFER_RETRIES": str(client_values["retries"]),
            "DIAGVUL_INFER_RETRY_BASE_SECONDS": _stringify(
                client_values["retry_base_seconds"]
            ),
            "DIAGVUL_INFER_RETRYABLE_STATUS_CODES": ",".join(
                str(code) for code in retryable_codes
            ),
            "DIAGVUL_INFER_CONNECT_TIMEOUT": _stringify(client_values["connect_timeout"]),
            "DIAGVUL_INFER_READ_TIMEOUT": _stringify(client_values["read_timeout"]),
            "DIAGVUL_INFER_WRITE_TIMEOUT": _stringify(client_values["write_timeout"]),
            "DIAGVUL_INFER_POOL_TIMEOUT": _stringify(client_values["pool_timeout"]),
            "DIAGVUL_INFER_KEEPALIVE_EXPIRY_SECONDS": _stringify(
                client_values["keepalive_expiry_seconds"]
            ),
            "DIAGVUL_INFER_HTTP2": _bool_string(bool(client_values["http2"])),
            "DIAGVUL_INFER_FLUSH_EVERY": str(client_values["flush_every"]),
            "DIAGVUL_INFER_PROGRESS_EVERY": str(client_values["progress_every"]),
        }
    )

    public_sources = {
        "run": {
            "path": _path_for_record(run_spec_path, project_root),
            "sha256": file_sha256(run_spec_path),
        },
        "experiment": {
            "path": _path_for_record(experiment_path, project_root),
            "sha256": file_sha256(experiment_path),
        },
        "model": {
            "path": _path_for_record(model_path, project_root),
            "sha256": file_sha256(model_path),
        },
        "serving": {
            "path": _path_for_record(serving_path, project_root),
            "sha256": file_sha256(serving_path),
        },
        "task": {
            "path": _path_for_record(task_path, project_root),
            "sha256": file_sha256(task_path),
        },
        "model_manifest": {
            "path": _path_for_record(manifest_path, project_root),
            "sha256": manifest_sha256,
        },
    }
    local_sources = {
        "host": {"path": str(host_config_path), "sha256": file_sha256(host_config_path)},
        "allocation": {
            "path": str(allocation_config_path),
            "sha256": file_sha256(allocation_config_path),
        },
    }
    protocol = {
        "schema_version": "diagvul.inference-protocol.v1",
        "experiment": experiment,
        "model": model,
        "task_config_sha256": public_sources["task"]["sha256"],
        "model_manifest_sha256": manifest_sha256,
        "serving_semantics": {
            key: normalized_serving[key]
            for key in (
                "dtype",
                "max_model_len",
                "logprobs_mode",
                "prefix_caching",
                "mamba_cache_mode",
                "generation_config",
                "language_model_only",
                "seed",
                "hf_overrides",
            )
        },
    }
    protocol_sha256 = canonical_json_sha256(protocol)
    execution = {
        "schema_version": "diagvul.inference-execution.v1",
        "protocol_sha256": protocol_sha256,
        "run_spec_sha256": public_sources["run"]["sha256"],
        "serving": normalized_serving,
        "client": client,
        "host": host,
        "allocation": allocation,
        "resolved_model_path": environment["DIAGVUL_INFER_MODEL_PATH"],
        "resolved_tokenizer_path": environment["DIAGVUL_INFER_TOKENIZER_PATH"],
        "resolved_dataset_path": environment["DIAGVUL_INFER_DATASET_PATH"],
        "local_source_sha256": {
            key: value["sha256"] for key, value in local_sources.items()
        },
    }
    execution_sha256 = canonical_json_sha256(execution)
    resolved = {
        "schema_version": "diagvul.resolved-runtime.v1",
        "run_id": run_id,
        "protocol_sha256": protocol_sha256,
        "execution_sha256": execution_sha256,
        "sources": {"public": public_sources, "local": local_sources},
        "protocol": protocol,
        "execution": execution,
        "environment": environment,
    }
    return environment, resolved


def write_resolved(path: Path, resolved: dict[str, Any]) -> str:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        resolved, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
    ) + "\n"
    if path.exists():
        if not path.is_file():
            raise FileExistsError(f"resolved runtime path is not a file: {path}")
        existing = path.read_text(encoding="utf-8")
        if existing != payload:
            raise FileExistsError(
                "resolved runtime already exists with different content; "
                f"use a new run_id instead of overwriting {path}"
            )
        return file_sha256(path)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
        temporary_path = Path(handle.name)
    os.replace(temporary_path, path)
    return file_sha256(path)


def write_resolved_toml(path: Path, resolved: dict[str, Any]) -> str:
    """Write the v2 resolved snapshot as a small TOML envelope.

    Nested protocol/execution data stays canonical JSON inside TOML strings, so
    no additional serialization dependency is needed and hash verification is
    byte-independent.
    """

    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = {
        "schema_version": resolved["schema_version"],
        "run_id": resolved["run_id"],
        "protocol_sha256": resolved["protocol_sha256"],
        "execution_sha256": resolved["execution_sha256"],
        "sources_json": canonical_json_bytes(resolved["sources"]).decode("utf-8"),
        "protocol_json": canonical_json_bytes(resolved["protocol"]).decode("utf-8"),
        "execution_json": canonical_json_bytes(resolved["execution"]).decode("utf-8"),
        "environment_json": canonical_json_bytes(resolved["environment"]).decode("utf-8"),
    }
    payload = "".join(
        f"{key} = {json.dumps(value, ensure_ascii=False)}\n"
        for key, value in fields.items()
    )
    if path.exists():
        if not path.is_file() or path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(
                "resolved runtime already exists with different content; "
                f"use a new run_id instead of overwriting {path}"
            )
        return file_sha256(path)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
        temporary_path = Path(handle.name)
    os.replace(temporary_path, path)
    return file_sha256(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resolve layered inference configuration.")
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--run-spec", required=True)
    parser.add_argument("--host-config")
    parser.add_argument("--allocation-config")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--format", choices=("env0", "json"), default="json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_spec_path = Path(args.run_spec).resolve()
    with run_spec_path.open("rb") as handle:
        schema_version = tomllib.load(handle).get("schema_version")
    if schema_version == "diagvul.inference-run.v2":
        if args.host_config or args.allocation_config:
            raise SystemExit(
                "inference-run.v2 owns machine settings; do not pass host/allocation"
            )
        environment, resolved = resolve_current_run(
            project_root=Path(args.project_root),
            config_path=run_spec_path,
            run_id=args.run_id,
        )
    elif schema_version == "diagvul.inference-run.v1":
        if not args.host_config or not args.allocation_config:
            raise SystemExit("inference-run.v1 requires host and allocation configs")
        environment, resolved = resolve_runtime(
            project_root=Path(args.project_root),
            run_spec_path=run_spec_path,
            host_config_path=Path(args.host_config),
            allocation_config_path=Path(args.allocation_config),
            run_id=args.run_id,
        )
    else:
        raise SystemExit(f"unsupported run schema: {schema_version!r}")
    output_path = Path(args.output)
    resolved_sha256 = (
        write_resolved_toml(output_path, resolved)
        if schema_version == "diagvul.inference-run.v2"
        else write_resolved(output_path, resolved)
    )
    environment.update(
        {
            "DIAGVUL_INFER_RESOLVED_CONFIG_PATH": str(output_path.resolve()),
            "DIAGVUL_INFER_RESOLVED_CONFIG_SHA256": resolved_sha256,
            "DIAGVUL_INFER_RUNTIME_PROTOCOL_SHA256": resolved["protocol_sha256"],
            "DIAGVUL_INFER_RUNTIME_EXECUTION_SHA256": resolved["execution_sha256"],
        }
    )
    if args.format == "json":
        json.dump(resolved, sys.stdout, ensure_ascii=False, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return
    for key in sorted(environment):
        sys.stdout.buffer.write(key.encode("ascii") + b"\0")
        sys.stdout.buffer.write(environment[key].encode("utf-8") + b"\0")


if __name__ == "__main__":
    main()
