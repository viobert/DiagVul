from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Literal

import yaml

from diagvul.common.resources import resource_path


DEFAULT_ANNOTATE_CONFIG_CANDIDATES = (
    resource_path("configs/annotate/pipeline.yaml"),
)
DEFAULT_CWE_INDEX_VERSION = "4.20"
CWE_RETRIEVAL_VALIDATOR_MAX_REJECTED_ALTERNATIVES = 3

REQUIRED_AGENT_ROLES = (
    "code_evidence_checker",
    "context_evidence_checker",
    "line_localizer",
    "patch_generator",
    "cwe_candidate_validator",
    "security_profiler",
    "security_verifier",
    "evidence_reviewer",
    "repair_reviewer",
)

STRUCTURED_OUTPUT_STRATEGIES = {
    "json_schema",
    "tool_strategy",
    "json_object",
    "prompt_json",
}
STRUCTURED_OUTPUT_STRATEGY_ALIASES = {
    "provider": "json_schema",
    "provider_strategy": "json_schema",
    "tool": "tool_strategy",
    "tool_call": "tool_strategy",
}
TOOL_STRATEGY_THINKING_INCOMPATIBLE_API_PROFILES = {"deepseek", "moonshot"}
DIRECT_STRUCTURED_OUTPUT_STRATEGIES = {"json_schema", "json_object", "prompt_json"}


@dataclass(frozen=True)
class CircuitBreakerConfig:
    min_processed: int
    consecutive_errors: int
    signature_errors: int
    signature_error_rate: float
    total_error_rate: float


@dataclass(frozen=True)
class RuntimeConfig:
    shard_size: int
    max_workers: int
    node_timeout_seconds: int
    circuit_breaker: CircuitBreakerConfig
    nonvul_assessment_mode: Literal["gated", "independent_full"] = "gated"


@dataclass(frozen=True)
class ObservabilityTerminalConfig:
    enabled: bool
    mode: Literal["auto", "rich", "plain"]
    refresh_per_second: int
    bar_width: int


@dataclass(frozen=True)
class ObservabilityFilesConfig:
    text_log_enabled: bool
    status_json_enabled: bool
    static_progress_bar_enabled: bool


@dataclass(frozen=True)
class ObservabilityConfig:
    enabled: bool
    log_dir: Path
    log_progress_seconds: float
    status_update_seconds: float
    rate_window_seconds: float
    eta_min_completed_samples: int
    error_message_max_chars: int
    terminal: ObservabilityTerminalConfig
    files: ObservabilityFilesConfig


@dataclass(frozen=True)
class RetrievalCweConfig:
    method: Literal["retrieval"]
    artifacts_dir: Path
    view_id: str
    version: str
    retrieval: dict[str, Any]

    @property
    def metadata_path(self) -> Path:
        return self.artifacts_dir


@dataclass(frozen=True)
class TraversalCweConfig:
    method: Literal["traversal"]
    artifacts_dir: Path
    view_id: str
    version: str
    index_path: Path
    max_tool_calls: int
    max_depth: int
    max_backtrack: int
    max_branch_distance: int
    invalid_tool_call_retries: int

    @property
    def metadata_path(self) -> Path:
        return self.index_path


CweConfig = RetrievalCweConfig | TraversalCweConfig


@dataclass(frozen=True)
class ApiProfile:
    name: str
    provider_kind: str
    base_url: str
    api_key_value: str | None
    api_key_source: str
    profile_path: Path


@dataclass(frozen=True)
class StructuredOutputConfig:
    strategy: str
    max_attempts: int


@dataclass(frozen=True)
class ModelProfile:
    name: str
    api_profile: str
    provider_kind: str
    model: str
    base_url: str
    api_key_value: str | None
    api_key_source: str
    temperature: float | None
    request_timeout_seconds: float
    transport_retries: int
    max_concurrency: int
    max_tokens: int | None
    tool_calling: bool
    structured_output: StructuredOutputConfig
    extra_body: dict[str, Any]
    profile_path: Path
    api_profile_path: Path


@dataclass(frozen=True)
class AnnotateConfig:
    config_path: Path
    input_path: Path
    output_root: Path
    model_catalog_path: Path
    agent_models: dict[str, str]
    api_profiles: dict[str, ApiProfile]
    model_profiles: dict[str, ModelProfile]
    cwe: CweConfig
    runtime: RuntimeConfig
    observability: ObservabilityConfig

    def profile_for_role(self, role: str) -> ModelProfile:
        if role not in self.agent_models:
            raise KeyError(f"Unknown agent role: {role}")
        profile_name = self.agent_models[role]
        return self.model_profiles[profile_name]

    def model_profile_max_concurrency(self) -> dict[str, int]:
        return {
            name: profile.max_concurrency
            for name, profile in sorted(self.model_profiles.items())
        }


def resolve_default_annotate_config() -> Path:
    for candidate in DEFAULT_ANNOTATE_CONFIG_CANDIDATES:
        if candidate.exists():
            return candidate
    return DEFAULT_ANNOTATE_CONFIG_CANDIDATES[0]


def expand_path(value: str, *, base_dir: Path | None = None) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    if "$" in expanded:
        raise ValueError(f"Unresolved environment variable in path: {value}")
    path = Path(expanded)
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path


def _configured_text(value: Any, *, label: str) -> str:
    text = os.path.expandvars(str(value or "")).strip()
    if "$" in text:
        raise ValueError(f"Unresolved environment variable in {label}.")
    return text


def default_cwe_index_path(version: str = DEFAULT_CWE_INDEX_VERSION) -> Path:
    version_text = str(version or "").strip()
    if not version_text:
        raise ValueError("cwe.version is required when cwe.index_path is not set.")
    return (
        Path.cwd()
        / "cwe_data"
        / f"cwe_{version_text}"
        / "traversal"
        / f"cwe_index_{version_text}.json"
    )


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping.")
    return raw


def _as_mapping(raw: dict[str, Any], key: str, *, required: bool = True) -> dict[str, Any]:
    value = raw.get(key)
    if value is None and not required:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"`{key}` must be a mapping.")
    return value


def _ensure_allowed_keys(
    raw: dict[str, Any],
    allowed_keys: set[str],
    *,
    label: str,
) -> None:
    unexpected = sorted(set(raw) - allowed_keys)
    if unexpected:
        raise ValueError(
            f"{label} may only contain {sorted(allowed_keys)}, "
            f"got extra keys: {unexpected}"
        )


def _ensure_required_keys(
    raw: dict[str, Any],
    required_keys: set[str],
    *,
    label: str,
) -> None:
    missing = sorted(required_keys - set(raw))
    if missing:
        raise ValueError(f"{label} is missing required keys: {missing}")


def _as_int(raw: dict[str, Any], key: str, default: int, *, minimum: int = 1) -> int:
    value = int(raw.get(key, default))
    if value < minimum:
        raise ValueError(f"`{key}` must be >= {minimum}, got {value}.")
    return value


def _optional_positive_int(value: Any, *, key: str) -> int | None:
    if value is None:
        return None
    parsed = int(value)
    if parsed < 1:
        raise ValueError(f"`{key}` must be >= 1 when set, got {parsed}.")
    return parsed


def _as_bool(value: Any, *, key: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"`{key}` must be a boolean.")


def _structured_output_strategy(value: Any) -> str:
    strategy = str(value or "").strip()
    strategy = STRUCTURED_OUTPUT_STRATEGY_ALIASES.get(strategy, strategy)
    if strategy not in STRUCTURED_OUTPUT_STRATEGIES:
        raise ValueError(
            "`structured_output.strategy` must be one of "
            f"{sorted(STRUCTURED_OUTPUT_STRATEGIES)}, got {strategy!r}."
        )
    return strategy


def _thinking_requested(extra_body: dict[str, Any]) -> bool:
    thinking = extra_body.get("thinking")
    if thinking is None:
        return False
    if isinstance(thinking, bool):
        return thinking
    if isinstance(thinking, dict):
        value = thinking.get("type")
    else:
        value = thinking
    normalized = str(value or "").strip().lower()
    return normalized not in {"", "disabled", "false", "none", "off"}


def _structured_output_config(
    raw: dict[str, Any],
    *,
    label: str,
) -> StructuredOutputConfig:
    value = raw.get("structured_output")

    if isinstance(value, dict):
        nested_label = f"{label}.structured_output"
        _ensure_allowed_keys(
            value,
            {"strategy", "max_attempts"},
            label=nested_label,
        )
        _ensure_required_keys(
            value,
            {"strategy", "max_attempts"},
            label=nested_label,
        )
        strategy = _structured_output_strategy(value["strategy"])
        return StructuredOutputConfig(
            strategy=strategy,
            max_attempts=_as_int(value, "max_attempts", 3),
        )

    raise ValueError(
        f"{label}.structured_output must be a strategy mapping, got {type(value)!r}."
    )


def _looks_like_placeholder(value: str) -> bool:
    return "<" in value or ">" in value


def _load_model_catalog(path: Path) -> dict[str, Any]:
    raw = _load_yaml_mapping(path)
    _ensure_allowed_keys(raw, {"providers", "models"}, label=str(path))
    _as_mapping(raw, "providers")
    _as_mapping(raw, "models")
    return raw


def _load_api_profiles(
    path: Path,
    catalog: dict[str, Any],
    *,
    require_api_key_values: bool,
) -> dict[str, ApiProfile]:
    profiles_raw = _as_mapping(catalog, "providers")
    profiles: dict[str, ApiProfile] = {}
    allowed_profile_keys = {
        "kind",
        "base_url",
        "api_key",
        "api_key_env",
    }
    required_profile_keys = {"kind", "base_url"}
    for name, profile_raw in profiles_raw.items():
        profile_name = str(name)
        label = f"providers.{profile_name}"
        if not isinstance(profile_raw, dict):
            raise ValueError(f"{label} must be a mapping.")
        _ensure_allowed_keys(profile_raw, allowed_profile_keys, label=label)
        _ensure_required_keys(profile_raw, required_profile_keys, label=label)
        provider_kind = str(profile_raw["kind"]).strip()
        if provider_kind != "openai_compatible":
            raise ValueError(
                f"Unsupported provider_kind for api profile `{profile_name}`: "
                f"{provider_kind}. Only openai_compatible is implemented."
            )
        base_url = _configured_text(profile_raw["base_url"], label=f"{label}.base_url")
        if not base_url:
            raise ValueError(f"`base_url` is required in {label}.")

        direct_key_declared = "api_key" in profile_raw
        env_key_declared = "api_key_env" in profile_raw
        if direct_key_declared and env_key_declared:
            raise ValueError(
                f"{label} cannot define both `api_key` and `api_key_env`."
            )
        direct_key = str(profile_raw.get("api_key") or "").strip()
        env_name = str(profile_raw.get("api_key_env") or "").strip()
        if direct_key_declared:
            api_key_value = direct_key
            api_key_source = "model_catalog"
        elif env_key_declared:
            api_key_value = str(os.environ.get(env_name) or "").strip()
            api_key_source = f"env:{env_name}"
        else:
            api_key_value = None
            api_key_source = "none"

        if require_api_key_values and api_key_source != "none" and not api_key_value:
            raise EnvironmentError(
                f"API key is required for api profile `{profile_name}`; "
                f"environment variable {env_name!r} is empty."
            )
        if require_api_key_values and api_key_value and _looks_like_placeholder(api_key_value):
            raise ValueError(
                f"`api_key` for api profile `{profile_name}` still looks like a "
                f"placeholder: {path}"
            )
        if require_api_key_values and _looks_like_placeholder(base_url):
            raise ValueError(
                f"`base_url` for api profile `{profile_name}` still looks like a "
                f"placeholder: {path}"
            )

        profiles[profile_name] = ApiProfile(
            name=profile_name,
            provider_kind=provider_kind,
            base_url=base_url,
            api_key_value=api_key_value,
            api_key_source=api_key_source,
            profile_path=path,
        )
    return profiles


def _load_model_profiles(
    path: Path,
    catalog: dict[str, Any],
    *,
    api_profiles: dict[str, ApiProfile],
    active_profile_names: set[str] | None = None,
) -> dict[str, ModelProfile]:
    profiles_raw = _as_mapping(catalog, "models")
    profiles: dict[str, ModelProfile] = {}
    allowed_profile_keys = {
        "kind",
        "provider",
        "model",
        "temperature",
        "request_timeout_seconds",
        "transport_retries",
        "max_concurrency",
        "max_tokens",
        "tool_calling",
        "structured_output",
        "extra_body",
    }
    required_profile_keys = {
        "kind",
        "provider",
        "model",
        "request_timeout_seconds",
        "transport_retries",
        "max_concurrency",
        "max_tokens",
        "tool_calling",
        "structured_output",
    }
    forbidden_keys = {"extends", "base_url", "api_key", "api_key_env"}
    for name, profile_raw in profiles_raw.items():
        profile_name = str(name)
        label = f"models.{profile_name}"
        if not isinstance(profile_raw, dict):
            raise ValueError(f"{label} must be a mapping.")
        if str(profile_raw.get("kind") or "").strip() != "llm":
            continue
        forbidden = sorted(set(profile_raw) & forbidden_keys)
        if forbidden:
            raise ValueError(f"{label} contains forbidden keys: {forbidden}")
        _ensure_allowed_keys(profile_raw, allowed_profile_keys, label=label)
        _ensure_required_keys(profile_raw, required_profile_keys, label=label)
        api_profile_name = str(profile_raw["provider"]).strip()
        if api_profile_name not in api_profiles:
            raise ValueError(
                f"{label}.provider references unknown provider: "
                f"{api_profile_name!r}"
            )
        api_profile = api_profiles[api_profile_name]
        model = _configured_text(profile_raw["model"], label=f"{label}.model")
        if not model:
            raise ValueError(f"`model` is required in {label}.")
        tool_calling = _as_bool(
            profile_raw["tool_calling"],
            key=f"{label}.tool_calling",
        )
        structured_output = _structured_output_config(profile_raw, label=label)
        extra_body = _as_mapping(profile_raw, "extra_body", required=False)
        if structured_output.strategy == "tool_strategy" and not tool_calling:
            raise ValueError(
                f"{label}.structured_output.strategy=tool_strategy requires model "
                "tool-calling support (`tool_calling=true`)."
            )
        if (
            (active_profile_names is None or profile_name in active_profile_names)
            and
            structured_output.strategy == "tool_strategy"
            and _thinking_requested(extra_body)
            and api_profile_name in TOOL_STRATEGY_THINKING_INCOMPATIBLE_API_PROFILES
        ):
            raise ValueError(
                f"{label} configures tool_strategy with thinking enabled for "
                f"api_profile={api_profile_name!r}, which is a known provider "
                "incompatibility. Use json_schema/json_object or disable thinking."
            )
        profiles[profile_name] = ModelProfile(
            name=profile_name,
            api_profile=api_profile_name,
            provider_kind=api_profile.provider_kind,
            model=model,
            base_url=api_profile.base_url,
            api_key_value=api_profile.api_key_value,
            api_key_source=api_profile.api_key_source,
            temperature=(
                None
                if profile_raw.get("temperature") is None
                else float(profile_raw["temperature"])
            ),
            request_timeout_seconds=_positive_float(
                profile_raw,
                "request_timeout_seconds",
            ),
            transport_retries=_as_int(
                profile_raw,
                "transport_retries",
                0,
                minimum=0,
            ),
            max_concurrency=_as_int(
                profile_raw,
                "max_concurrency",
                1,
            ),
            max_tokens=_optional_positive_int(
                profile_raw["max_tokens"],
                key=f"{label}.max_tokens",
            ),
            tool_calling=tool_calling,
            structured_output=structured_output,
            extra_body=extra_body,
            profile_path=path,
            api_profile_path=api_profile.profile_path,
        )
    return profiles


def _load_runtime(raw: dict[str, Any]) -> RuntimeConfig:
    _ensure_allowed_keys(
        raw,
        {
            "shard_size",
            "max_workers",
            "node_timeout_seconds",
            "circuit_breaker",
            "nonvul_assessment_mode",
        },
        label="runtime",
    )
    _ensure_required_keys(
        raw,
        {
            "shard_size",
            "max_workers",
            "node_timeout_seconds",
            "circuit_breaker",
        },
        label="runtime",
    )
    nonvul_mode = raw.get("nonvul_assessment_mode", "gated")
    if nonvul_mode not in ("gated", "independent_full"):
        raise ValueError(
            "`runtime.nonvul_assessment_mode` must be gated or independent_full."
        )
    circuit_breaker_raw = _as_mapping(raw, "circuit_breaker")
    circuit_breaker_keys = {
        "min_processed",
        "consecutive_errors",
        "signature_errors",
        "signature_error_rate",
        "total_error_rate",
    }
    _ensure_allowed_keys(
        circuit_breaker_raw,
        circuit_breaker_keys,
        label="runtime.circuit_breaker",
    )
    _ensure_required_keys(
        circuit_breaker_raw,
        circuit_breaker_keys,
        label="runtime.circuit_breaker",
    )

    def error_rate(key: str) -> float:
        try:
            value = float(circuit_breaker_raw[key])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"`runtime.circuit_breaker.{key}` must be a number in (0, 1]."
            ) from exc
        if not 0 < value <= 1:
            raise ValueError(
                f"`runtime.circuit_breaker.{key}` must be in (0, 1], got {value}."
            )
        return value

    min_processed = _as_int(circuit_breaker_raw, "min_processed", 0)
    signature_errors = _as_int(circuit_breaker_raw, "signature_errors", 0)
    if signature_errors > min_processed:
        raise ValueError(
            "`runtime.circuit_breaker.signature_errors` must be <= "
            "`runtime.circuit_breaker.min_processed`."
        )
    return RuntimeConfig(
        shard_size=_as_int(raw, "shard_size", 0),
        max_workers=_as_int(raw, "max_workers", 0),
        node_timeout_seconds=_as_int(raw, "node_timeout_seconds", 0),
        nonvul_assessment_mode=nonvul_mode,
        circuit_breaker=CircuitBreakerConfig(
            min_processed=min_processed,
            consecutive_errors=_as_int(
                circuit_breaker_raw,
                "consecutive_errors",
                0,
            ),
            signature_errors=signature_errors,
            signature_error_rate=error_rate("signature_error_rate"),
            total_error_rate=error_rate("total_error_rate"),
        ),
    )


def _validate_active_model_time_budgets(
    *,
    agent_models: dict[str, str],
    model_profiles: dict[str, ModelProfile],
    node_timeout_seconds: int,
) -> None:
    """Ensure transport retries can finish before the enclosing node deadline."""
    for profile_name in sorted(set(agent_models.values())):
        profile = model_profiles.get(profile_name)
        if profile is None:
            continue
        transport_budget = profile.request_timeout_seconds * (
            profile.transport_retries + 1
        )
        if transport_budget >= node_timeout_seconds:
            raise ValueError(
                f"Active model profile `{profile_name}` has an HTTP transport budget "
                f"of {transport_budget:g}s "
                "(`request_timeout_seconds * (transport_retries + 1)`), which must "
                f"be below runtime.node_timeout_seconds={node_timeout_seconds}s so "
                "the configured retry can complete before the node is cancelled."
            )


def _positive_float(raw: dict[str, Any], key: str) -> float:
    try:
        value = float(raw[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"`{key}` must be a positive number.") from exc
    if value <= 0:
        raise ValueError(f"`{key}` must be > 0, got {value}.")
    return value


def _load_observability(raw: dict[str, Any]) -> ObservabilityConfig:
    allowed_keys = {
        "enabled",
        "log_dir",
        "log_progress_seconds",
        "status_update_seconds",
        "rate_window_seconds",
        "eta_min_completed_samples",
        "error_message_max_chars",
        "terminal",
        "files",
    }
    _ensure_allowed_keys(raw, allowed_keys, label="observability")
    _ensure_required_keys(raw, allowed_keys, label="observability")

    terminal_raw = _as_mapping(raw, "terminal")
    terminal_keys = {
        "enabled",
        "mode",
        "refresh_per_second",
        "bar_width",
    }
    _ensure_allowed_keys(terminal_raw, terminal_keys, label="observability.terminal")
    _ensure_required_keys(terminal_raw, terminal_keys, label="observability.terminal")
    terminal_mode = str(terminal_raw["mode"] or "").strip().lower()
    if terminal_mode not in {"auto", "rich", "plain"}:
        raise ValueError(
            "`observability.terminal.mode` must be one of "
            "['auto', 'plain', 'rich']."
        )
    refresh_per_second = _as_int(
        terminal_raw,
        "refresh_per_second",
        4,
        minimum=1,
    )
    if refresh_per_second > 20:
        raise ValueError(
            "`observability.terminal.refresh_per_second` must be <= 20."
        )
    bar_width = _as_int(terminal_raw, "bar_width", 24, minimum=10)
    if bar_width > 80:
        raise ValueError("`observability.terminal.bar_width` must be <= 80.")

    files_raw = _as_mapping(raw, "files")
    files_keys = {
        "text_log_enabled",
        "status_json_enabled",
        "static_progress_bar_enabled",
    }
    _ensure_allowed_keys(files_raw, files_keys, label="observability.files")
    _ensure_required_keys(files_raw, files_keys, label="observability.files")

    log_progress_seconds = _positive_float(raw, "log_progress_seconds")
    status_update_seconds = _positive_float(raw, "status_update_seconds")
    rate_window_seconds = _positive_float(raw, "rate_window_seconds")
    if rate_window_seconds < log_progress_seconds:
        raise ValueError(
            "`observability.rate_window_seconds` must be >= "
            "`observability.log_progress_seconds`."
        )
    error_message_max_chars = _as_int(
        raw,
        "error_message_max_chars",
        300,
        minimum=50,
    )
    if error_message_max_chars > 4000:
        raise ValueError(
            "`observability.error_message_max_chars` must be <= 4000."
        )

    log_dir_value = str(raw["log_dir"] or "").strip()
    if not log_dir_value:
        raise ValueError("`observability.log_dir` must not be empty.")
    log_dir = expand_path(log_dir_value, base_dir=Path.cwd()).resolve()

    return ObservabilityConfig(
        enabled=_as_bool(raw["enabled"], key="observability.enabled"),
        log_dir=log_dir,
        log_progress_seconds=log_progress_seconds,
        status_update_seconds=status_update_seconds,
        rate_window_seconds=rate_window_seconds,
        eta_min_completed_samples=_as_int(
            raw,
            "eta_min_completed_samples",
            20,
        ),
        error_message_max_chars=error_message_max_chars,
        terminal=ObservabilityTerminalConfig(
            enabled=_as_bool(
                terminal_raw["enabled"],
                key="observability.terminal.enabled",
            ),
            mode=terminal_mode,
            refresh_per_second=refresh_per_second,
            bar_width=bar_width,
        ),
        files=ObservabilityFilesConfig(
            text_log_enabled=_as_bool(
                files_raw["text_log_enabled"],
                key="observability.files.text_log_enabled",
            ),
            status_json_enabled=_as_bool(
                files_raw["status_json_enabled"],
                key="observability.files.status_json_enabled",
            ),
            static_progress_bar_enabled=_as_bool(
                files_raw["static_progress_bar_enabled"],
                key="observability.files.static_progress_bar_enabled",
            ),
        ),
    )
def _resolve_cwe_model(
    section: dict[str, Any],
    *,
    models: dict[str, Any],
    expected_kind: str,
    algorithm_keys: set[str],
) -> dict[str, Any]:
    label = f"cwe retrieval config.{expected_kind}"
    _ensure_allowed_keys(section, {"profile", *algorithm_keys}, label=label)
    _ensure_required_keys(section, {"profile", *algorithm_keys}, label=label)
    profile_name = str(section["profile"] or "").strip()
    profile = models.get(profile_name)
    if not isinstance(profile, dict):
        raise ValueError(f"{label}.profile references unknown model: {profile_name!r}")
    if str(profile.get("kind") or "").strip() != expected_kind:
        raise ValueError(
            f"models.{profile_name}.kind must be {expected_kind!r} for {label}."
        )
    allowed_model_keys = {
        "kind",
        "provider",
        "model",
        "base_url",
        "model_path",
        "batch_size",
        "max_in_flight",
        "timeout",
        "max_retries",
        "retry_backoff_seconds",
        "dimensions",
        "normalize",
        "hf_overrides",
        "service",
    }
    _ensure_allowed_keys(profile, allowed_model_keys, label=f"models.{profile_name}")
    required = {
        "kind",
        "provider",
        "model",
        "base_url",
        "model_path",
        "batch_size",
        "max_in_flight",
        "timeout",
        "max_retries",
        "service",
    }
    if expected_kind == "embedding":
        required |= {"dimensions", "normalize"}
    elif expected_kind == "reranker":
        required |= {"hf_overrides"}
    _ensure_required_keys(profile, required, label=f"models.{profile_name}")
    resolved = {key: value for key, value in profile.items() if key != "kind"}
    resolved.update({key: value for key, value in section.items() if key != "profile"})
    resolved["profile"] = profile_name
    return resolved


def _validate_cwe_retrieval_config(
    raw: dict[str, Any],
    *,
    model_catalog: dict[str, Any],
) -> dict[str, Any]:
    raw = dict(raw)
    models = _as_mapping(model_catalog, "models")
    raw["embedding"] = _resolve_cwe_model(
        _as_mapping(raw, "embedding"),
        models=models,
        expected_kind="embedding",
        algorithm_keys={"query_instruction", "top_k"},
    )
    raw["reranker"] = _resolve_cwe_model(
        _as_mapping(raw, "reranker"),
        models=models,
        expected_kind="reranker",
        algorithm_keys={"instruction", "pool_k", "top_k"},
    )
    allowed_top_keys = {
        "method",
        "version",
        "view_id",
        "artifacts_dir",
        "xml_path",
        "query",
        "lexical",
        "embedding",
        "rrf",
        "graph",
        "reranker",
        "validator",
        "runtime",
    }
    _ensure_allowed_keys(raw, allowed_top_keys, label="cwe retrieval config")
    _ensure_required_keys(
        raw,
        {
            "method",
            "version",
            "view_id",
            "artifacts_dir",
            "xml_path",
            "query",
            "lexical",
            "embedding",
            "rrf",
            "graph",
            "reranker",
            "validator",
            "runtime",
        },
        label="cwe retrieval config",
    )
    if str(raw["method"]).strip() != "retrieval":
        raise ValueError("cwe retrieval config method must be 'retrieval'.")
    query = _as_mapping(raw, "query")
    _ensure_allowed_keys(
        query,
        {"max_issues_per_sample", "include_code_snippet", "root_role_fallback"},
        label="cwe retrieval config.query",
    )
    _ensure_required_keys(
        query,
        {"max_issues_per_sample", "include_code_snippet", "root_role_fallback"},
        label="cwe retrieval config.query",
    )
    _as_bool(query["include_code_snippet"], key="query.include_code_snippet")
    if str(query["root_role_fallback"]) not in {"sink", "error"}:
        raise ValueError(
            "cwe retrieval config query.root_role_fallback must be 'sink' or 'error'."
        )
    lexical = _as_mapping(raw, "lexical")
    _ensure_allowed_keys(
        lexical,
        {"top_k", "tokenizer"},
        label="cwe retrieval config.lexical",
    )
    _ensure_required_keys(lexical, {"top_k", "tokenizer"}, label="cwe retrieval config.lexical")
    embedding = _as_mapping(raw, "embedding")
    _ensure_allowed_keys(
        embedding,
        {
            "provider",
            "profile",
            "base_url",
            "model",
            "model_path",
            "dimensions",
            "normalize",
            "query_instruction",
            "top_k",
            "batch_size",
            "max_in_flight",
            "timeout",
            "max_retries",
            "retry_backoff_seconds",
            "service",
        },
        label="cwe retrieval config.embedding",
    )
    _ensure_required_keys(
        embedding,
        {
            "provider",
            "profile",
            "base_url",
            "model",
            "dimensions",
            "normalize",
            "query_instruction",
            "top_k",
            "batch_size",
            "max_in_flight",
            "timeout",
            "max_retries",
        },
        label="cwe retrieval config.embedding",
    )
    rrf = _as_mapping(raw, "rrf")
    _ensure_allowed_keys(rrf, {"k", "candidate_limit"}, label="cwe retrieval config.rrf")
    _ensure_required_keys(rrf, {"k", "candidate_limit"}, label="cwe retrieval config.rrf")
    graph = _as_mapping(raw, "graph")
    _ensure_allowed_keys(
        graph,
        {"source_top_k", "directions", "hops", "decay", "candidate_limit"},
        label="cwe retrieval config.graph",
    )
    _ensure_required_keys(
        graph,
        {"source_top_k", "directions", "hops", "decay", "candidate_limit"},
        label="cwe retrieval config.graph",
    )
    directions = graph["directions"]
    if (
        not isinstance(directions, list)
        or not directions
        or any(item not in {"parents", "children"} for item in directions)
        or len(directions) != len(set(directions))
    ):
        raise ValueError(
            "cwe retrieval config graph.directions must be a non-empty unique list "
            "containing only 'parents' and/or 'children'."
        )
    decay = float(graph["decay"])
    if not 0.0 < decay <= 1.0:
        raise ValueError("cwe retrieval config graph.decay must be in (0, 1].")
    reranker = _as_mapping(raw, "reranker")
    _ensure_allowed_keys(
        reranker,
        {
            "provider",
            "profile",
            "base_url",
            "model",
            "model_path",
            "hf_overrides",
            "instruction",
            "pool_k",
            "top_k",
            "batch_size",
            "max_in_flight",
            "timeout",
            "max_retries",
            "retry_backoff_seconds",
            "service",
        },
        label="cwe retrieval config.reranker",
    )
    _ensure_required_keys(
        reranker,
        {
            "provider",
            "profile",
            "base_url",
            "model",
            "hf_overrides",
            "instruction",
            "pool_k",
            "top_k",
            "batch_size",
            "max_in_flight",
            "timeout",
            "max_retries",
        },
        label="cwe retrieval config.reranker",
    )
    validator = _as_mapping(raw, "validator")
    _ensure_allowed_keys(
        validator,
        {"prompt_path", "top_k", "max_rejected_alternatives"},
        label="cwe retrieval config.validator",
    )
    _ensure_required_keys(
        validator,
        {"prompt_path", "top_k", "max_rejected_alternatives"},
        label="cwe retrieval config.validator",
    )
    runtime = _as_mapping(raw, "runtime")
    _ensure_allowed_keys(
        runtime,
        {"queue_timeout"},
        label="cwe retrieval config.runtime",
    )
    _ensure_required_keys(
        runtime,
        {"queue_timeout"},
        label="cwe retrieval config.runtime",
    )
    if float(runtime["queue_timeout"]) <= 0:
        raise ValueError("cwe retrieval config runtime.queue_timeout must be > 0.")
    for label, section, keys in [
        ("query", query, ["max_issues_per_sample"]),
        ("lexical", lexical, ["top_k"]),
        ("rrf", rrf, ["k", "candidate_limit"]),
        ("graph", graph, ["source_top_k", "hops", "candidate_limit"]),
        ("reranker", reranker, ["pool_k", "top_k", "batch_size", "max_in_flight"]),
        ("validator", validator, ["top_k", "max_rejected_alternatives"]),
        ("embedding", embedding, ["top_k", "batch_size", "max_in_flight"]),
    ]:
        for key in keys:
            _as_int(section, key, int(section[key]), minimum=1)
    if int(reranker["top_k"]) > int(reranker["pool_k"]):
        raise ValueError("cwe retrieval config reranker.top_k must be <= reranker.pool_k.")
    if int(validator["top_k"]) > int(reranker["top_k"]):
        raise ValueError("cwe retrieval config validator.top_k must be <= reranker.top_k.")
    if (
        int(validator["max_rejected_alternatives"])
        != CWE_RETRIEVAL_VALIDATOR_MAX_REJECTED_ALTERNATIVES
    ):
        raise ValueError(
            "cwe retrieval config validator.max_rejected_alternatives must equal "
            f"{CWE_RETRIEVAL_VALIDATOR_MAX_REJECTED_ALTERNATIVES} because the "
            "validator output schema and prompt use that exact bound."
        )
    if str(embedding["provider"]) != "vllm":
        raise ValueError("cwe retrieval config embedding.provider must be 'vllm'.")
    if str(reranker["provider"]) != "vllm":
        raise ValueError("cwe retrieval config reranker.provider must be 'vllm'.")
    for label, section, key in (
        ("embedding", embedding, "query_instruction"),
        ("reranker", reranker, "instruction"),
    ):
        instruction = str(section[key] or "").strip()
        if not instruction:
            raise ValueError(f"cwe retrieval config {label}.{key} must not be empty.")
        if "\n" in instruction or "\r" in instruction:
            raise ValueError(f"cwe retrieval config {label}.{key} must be one line.")
        section[key] = instruction
    if "hf_overrides" in reranker and not isinstance(reranker["hf_overrides"], dict):
        raise ValueError("cwe retrieval config reranker.hf_overrides must be a mapping.")
    hf_overrides = reranker.get("hf_overrides") or {}
    classifier_tokens = hf_overrides.get("classifier_from_token")
    if classifier_tokens is not None:
        if (
            not isinstance(classifier_tokens, list)
            or not classifier_tokens
            or any(not isinstance(token, str) or not token.strip() for token in classifier_tokens)
        ):
            raise ValueError(
                "cwe retrieval config reranker.hf_overrides.classifier_from_token "
                "must be a non-empty list of strings."
            )
    service_ports: dict[str, int] = {}
    for label, section in (("embedding", embedding), ("reranker", reranker)):
        model_path_raw = str(section.get("model_path") or "").strip()
        if model_path_raw:
            section["model_path"] = str(expand_path(model_path_raw))
        base_url = str(section.get("base_url") or "").strip().rstrip("/")
        if not base_url:
            raise ValueError(f"cwe retrieval config {label}.base_url is required.")
        section["base_url"] = base_url
        service = _as_mapping(section, "service")
        _ensure_allowed_keys(
            service,
            {"gpu", "port", "max_model_len", "gpu_memory_utilization", "chat_template"},
            label=f"cwe retrieval config.{label}.service",
        )
        required_service_keys = {
            "gpu",
            "port",
            "max_model_len",
            "gpu_memory_utilization",
        }
        if label == "reranker":
            required_service_keys.add("chat_template")
        _ensure_required_keys(
            service,
            required_service_keys,
            label=f"cwe retrieval config.{label}.service",
        )
        port = _as_int(service, "port", int(service["port"]), minimum=1)
        if port > 65535:
            raise ValueError(
                f"cwe retrieval config.{label}.service.port must be <= 65535."
            )
        service_ports[label] = port
        _as_int(
            service,
            "max_model_len",
            int(service["max_model_len"]),
            minimum=1,
        )
        utilization = float(service["gpu_memory_utilization"])
        if not 0.0 < utilization <= 1.0:
            raise ValueError(
                f"cwe retrieval config.{label}.service.gpu_memory_utilization "
                "must be in (0, 1]."
            )
        if label == "reranker":
            template_value = str(service["chat_template"])
            chat_template = (resource_path(template_value)
                             if Path(template_value).parts[:1] == ("prompts",)
                             else expand_path(template_value))
            if not chat_template.is_file():
                raise FileNotFoundError(
                    f"CWE reranker chat template not found: {chat_template}"
                )
            service["chat_template"] = str(chat_template)
    if service_ports["embedding"] == service_ports["reranker"]:
        raise ValueError("CWE embedding and reranker services must use different ports.")
    raw["xml_path"] = str(expand_path(str(raw["xml_path"])))
    raw["artifacts_dir"] = str(expand_path(str(raw["artifacts_dir"])))
    prompt_path = str(validator["prompt_path"])
    raw["validator"]["prompt_path"] = str(
        resource_path(prompt_path)
        if Path(prompt_path).parts[:1] == ("prompts",)
        else expand_path(prompt_path)
    )
    return raw


def _expand_config_reference(value: str, *, base_dir: Path) -> Path:
    direct = expand_path(value)
    if direct.parts[:1] == ("configs",):
        return resource_path(direct.as_posix())
    if direct.is_absolute() or direct.exists():
        return direct
    return expand_path(value, base_dir=base_dir)


def _load_cwe(
    raw: dict[str, Any],
    *,
    base_dir: Path,
    model_catalog: dict[str, Any],
) -> CweConfig:
    if "config_path" in raw:
        _ensure_allowed_keys(raw, {"config_path"}, label="cwe")
        config_path = _expand_config_reference(str(raw["config_path"]), base_dir=base_dir)
        return _load_cwe(
            _load_yaml_mapping(config_path),
            base_dir=config_path.parent,
            model_catalog=model_catalog,
        )

    _ensure_required_keys(raw, {"method"}, label="cwe")
    method = str(raw["method"]).strip()
    if method not in {"retrieval", "traversal"}:
        raise ValueError("cwe.method must be one of ['retrieval', 'traversal'].")
    if method == "retrieval":
        retrieval = _validate_cwe_retrieval_config(raw, model_catalog=model_catalog)
        version = str(retrieval.get("version") or "").strip()
        artifacts_dir_raw = retrieval.get("artifacts_dir")
        if not version:
            raise ValueError("cwe.version is required and cannot be blank.")
        if not artifacts_dir_raw:
            raise ValueError("cwe.artifacts_dir is required.")
        return RetrievalCweConfig(
            method="retrieval",
            artifacts_dir=expand_path(str(artifacts_dir_raw)),
            view_id=str(retrieval.get("view_id") or "1000"),
            version=version,
            retrieval=retrieval,
        )

    _ensure_allowed_keys(
        raw,
        {
            "method",
            "artifacts_dir",
            "view_id",
            "version",
            "index_path",
            "max_tool_calls",
            "max_depth",
            "max_backtrack",
            "max_branch_distance",
            "invalid_tool_call_retries",
        },
        label="cwe traversal config",
    )
    _ensure_required_keys(raw, {"artifacts_dir", "version"}, label="cwe")
    version = str(raw["version"]).strip()
    if not version:
        raise ValueError("cwe.version is required and cannot be blank.")
    index_path = (
        expand_path(str(raw["index_path"]), base_dir=base_dir)
        if raw.get("index_path")
        else default_cwe_index_path(version)
    )
    return TraversalCweConfig(
        method="traversal",
        artifacts_dir=expand_path(str(raw["artifacts_dir"])),
        view_id=str(raw.get("view_id") or "1000"),
        version=version,
        index_path=index_path,
        max_tool_calls=_as_int(raw, "max_tool_calls", 20),
        max_depth=_as_int(raw, "max_depth", 8),
        max_backtrack=_as_int(raw, "max_backtrack", 1, minimum=0),
        max_branch_distance=_as_int(raw, "max_branch_distance", 1, minimum=0),
        invalid_tool_call_retries=_as_int(
            raw,
            "invalid_tool_call_retries",
            1,
            minimum=0,
        ),
    )


def load_annotate_config(
    path: Path,
    *,
    dataset_path: Path | None = None,
    output_root: Path | None = None,
    require_profile_files: bool = True,
    require_api_key_values: bool = False,
) -> AnnotateConfig:
    raw = _load_yaml_mapping(path)
    _ensure_allowed_keys(
        raw,
        {
            "dataset",
            "model_catalog_path",
            "agent_models",
            "cwe",
            "runtime",
            "observability",
        },
        label=str(path),
    )
    dataset_raw = _as_mapping(raw, "dataset")
    _ensure_allowed_keys(dataset_raw, {"input_path", "output_root"}, label="dataset")
    _ensure_required_keys(dataset_raw, {"input_path", "output_root"}, label="dataset")

    input_path = Path(dataset_path) if dataset_path else expand_path(str(dataset_raw["input_path"]))
    root_path = Path(output_root) if output_root else expand_path(str(dataset_raw["output_root"]))

    model_catalog_path = _expand_config_reference(
        str(raw.get("model_catalog_path") or "configs/annotate/models.yaml"),
        base_dir=path.parent,
    )
    agent_models_raw = _as_mapping(raw, "agent_models")
    agent_models = {str(role): str(model) for role, model in agent_models_raw.items()}
    missing_roles = sorted(set(REQUIRED_AGENT_ROLES) - set(agent_models))
    if missing_roles:
        raise ValueError(f"Missing agent model bindings: {missing_roles}")
    unknown_roles = sorted(set(agent_models) - set(REQUIRED_AGENT_ROLES))
    if unknown_roles:
        raise ValueError(f"Unknown agent model bindings: {unknown_roles}")

    api_profiles: dict[str, ApiProfile] = {}
    model_profiles: dict[str, ModelProfile] = {}
    model_catalog: dict[str, Any] = {}
    if model_catalog_path.exists():
        model_catalog = _load_model_catalog(model_catalog_path)
    elif require_profile_files:
        raise FileNotFoundError(f"Config file not found: {model_catalog_path}")
    if require_profile_files:
        api_profiles = _load_api_profiles(
            model_catalog_path,
            model_catalog,
            require_api_key_values=require_api_key_values,
        )
        model_profiles = _load_model_profiles(
            model_catalog_path,
            model_catalog,
            api_profiles=api_profiles,
            active_profile_names=set(agent_models.values()),
        )
        unknown_profile_names = sorted(set(agent_models.values()) - set(model_profiles))
        if unknown_profile_names:
            raise ValueError(f"Unknown model profiles in agent_models: {unknown_profile_names}")

    cwe = _load_cwe(
        _as_mapping(raw, "cwe"),
        base_dir=path.parent,
        model_catalog=model_catalog,
    )
    runtime = _load_runtime(_as_mapping(raw, "runtime"))
    _validate_active_model_time_budgets(
        agent_models=agent_models,
        model_profiles=model_profiles,
        node_timeout_seconds=runtime.node_timeout_seconds,
    )
    observability = _load_observability(_as_mapping(raw, "observability"))
    return AnnotateConfig(
        config_path=path,
        input_path=input_path,
        output_root=root_path,
        model_catalog_path=model_catalog_path,
        agent_models=agent_models,
        api_profiles=api_profiles,
        model_profiles=model_profiles,
        cwe=cwe,
        runtime=runtime,
        observability=observability,
    )
