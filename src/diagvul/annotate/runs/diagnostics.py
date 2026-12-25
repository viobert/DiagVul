from __future__ import annotations

from pathlib import Path
from typing import Any

from diagvul.annotate.config import (
    AnnotateConfig,
    TraversalCweConfig,
    load_annotate_config,
    resolve_default_annotate_config,
)
from diagvul.annotate.cwe.catalog import check_cwe_index
from diagvul.annotate.llm.prompts import load_retrieval_candidate_validator_prompt
from diagvul.annotate.llm.providers import ProviderRegistry


def _looks_like_placeholder(value: str) -> bool:
    return "<" in value or ">" in value


def _path_status(path: Path) -> dict[str, Any]:
    return {"path": str(path), "exists": path.exists()}


def check_annotate_config(
    *,
    annotate_config_path: Path | None = None,
    dataset_path: Path | None = None,
    output_root: Path | None = None,
    require_api_keys: bool = False,
) -> dict[str, Any]:
    config_path = annotate_config_path or resolve_default_annotate_config()
    config = load_annotate_config(
        config_path,
        dataset_path=dataset_path,
        output_root=output_root,
        require_profile_files=True,
        require_api_key_values=False,
    )
    return build_config_report(config=config, require_api_keys=require_api_keys)


def build_config_report(
    *,
    config: AnnotateConfig,
    require_api_keys: bool,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    providers = ProviderRegistry(config)

    if not config.input_path.exists():
        errors.append(f"dataset_not_found:{config.input_path}")
    if not config.cwe.artifacts_dir.exists():
        errors.append(f"cwe_artifacts_dir_not_found:{config.cwe.artifacts_dir}")
    cwe_report: dict[str, Any] = {
        "method": config.cwe.method,
        "artifacts_dir": _path_status(config.cwe.artifacts_dir),
        "view_id": config.cwe.view_id,
        "version": config.cwe.version,
    }
    if config.cwe.method == "retrieval":
        try:
            cwe_report["retrieval_index"] = check_cwe_index(config.cwe.artifacts_dir)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"cwe_retrieval_artifacts_invalid:{exc}")
            cwe_report["retrieval_index"] = {"ok": False, "error": str(exc)}
        validator_config = config.cwe.retrieval.get("validator")
        if not isinstance(validator_config, dict) or not validator_config.get(
            "prompt_path"
        ):
            message = "cwe retrieval validator.prompt_path is missing"
            errors.append(f"cwe_retrieval_validator_prompt_invalid:{message}")
            cwe_report["validator_prompt"] = {
                "ok": False,
                "path": "",
                "error": message,
            }
        else:
            prompt_path = Path(str(validator_config["prompt_path"]))
            try:
                prompt = load_retrieval_candidate_validator_prompt(prompt_path)
                cwe_report["validator_prompt"] = {
                    "ok": True,
                    "path": str(prompt_path),
                    "characters": len(prompt),
                }
            except (OSError, ValueError) as exc:
                errors.append(f"cwe_retrieval_validator_prompt_invalid:{exc}")
                cwe_report["validator_prompt"] = {
                    "ok": False,
                    "path": str(prompt_path),
                    "error": str(exc),
                }
    else:
        if not isinstance(config.cwe, TraversalCweConfig):
            raise TypeError("Traversal diagnostics require TraversalCweConfig.")
        cwe_report["max_tool_calls"] = config.cwe.max_tool_calls
        cwe_report["max_depth"] = config.cwe.max_depth
        cards_path = config.cwe.artifacts_dir / f"cwe_model_cards_view_{config.cwe.view_id}.json"
        if not cards_path.exists():
            errors.append(f"cwe_model_cards_not_found:{cards_path}")
        if not config.cwe.index_path.exists():
            errors.append(f"cwe_index_not_found:{config.cwe.index_path}")
        cwe_report["model_cards"] = _path_status(cards_path)
        cwe_report["index"] = _path_status(config.cwe.index_path)

    api_profile_reports: dict[str, dict[str, Any]] = {}
    for api_profile_name, api_profile in sorted(config.api_profiles.items()):
        authentication = "none" if api_profile.api_key_source == "none" else "bearer"
        api_key_present = bool(api_profile.api_key_value)
        base_url_placeholder = _looks_like_placeholder(api_profile.base_url)
        api_key_placeholder = bool(api_profile.api_key_value) and _looks_like_placeholder(
            api_profile.api_key_value
        )
        if base_url_placeholder:
            message = f"base_url_placeholder:{api_profile_name}:{api_profile.profile_path}"
            if require_api_keys:
                errors.append(message)
            else:
                warnings.append(message)
        if authentication == "bearer" and not api_key_present:
            message = f"api_key_missing:{api_profile_name}:{api_profile.api_key_source}"
            if require_api_keys:
                errors.append(message)
            else:
                warnings.append(message)
        if api_key_placeholder:
            message = f"api_key_placeholder:{api_profile_name}:{api_profile.profile_path}"
            if require_api_keys:
                errors.append(message)
            else:
                warnings.append(message)
        api_profile_reports[api_profile_name] = {
            "provider_kind": api_profile.provider_kind,
            "authentication": authentication,
            "profile_path": str(api_profile.profile_path),
            "base_url_present": bool(api_profile.base_url),
            "base_url_placeholder": base_url_placeholder,
            "api_key_source": api_profile.api_key_source,
            "api_key_present": api_key_present,
            "api_key_placeholder": api_key_placeholder,
        }

    model_profile_reports: dict[str, dict[str, Any]] = {}
    for profile_name, profile in sorted(config.model_profiles.items()):
        model_profile_reports[profile_name] = {
            "api_profile": profile.api_profile,
            "model": profile.model,
            "profile_path": str(profile.profile_path),
            "api_key_source": profile.api_key_source,
            "temperature": profile.temperature,
            "request_timeout_seconds": profile.request_timeout_seconds,
            "transport_retries": profile.transport_retries,
            "max_concurrency": profile.max_concurrency,
            "max_tokens": profile.max_tokens,
            "tool_calling": profile.tool_calling,
            "structured_output": {
                "strategy": profile.structured_output.strategy,
                "max_attempts": profile.structured_output.max_attempts,
            },
            "extra_body_present": bool(profile.extra_body),
        }

    return {
        "schema_version": "flow4.annotate_config_check.v1",
        "ok": not errors,
        "require_api_keys": require_api_keys,
        "config_path": str(config.config_path),
        "dataset": _path_status(config.input_path),
        "output_root": str(config.output_root),
        "cwe": cwe_report,
        "runtime": {
            "shard_size": config.runtime.shard_size,
            "max_workers": config.runtime.max_workers,
            "node_timeout_seconds": config.runtime.node_timeout_seconds,
            "nonvul_assessment_mode": config.runtime.nonvul_assessment_mode,
            "circuit_breaker": {
                "min_processed": config.runtime.circuit_breaker.min_processed,
                "consecutive_errors": config.runtime.circuit_breaker.consecutive_errors,
                "signature_errors": config.runtime.circuit_breaker.signature_errors,
                "signature_error_rate": (
                    config.runtime.circuit_breaker.signature_error_rate
                ),
                "total_error_rate": config.runtime.circuit_breaker.total_error_rate,
            },
        },
        "observability": {
            "enabled": config.observability.enabled,
            "log_dir": str(config.observability.log_dir),
            "log_progress_seconds": config.observability.log_progress_seconds,
            "status_update_seconds": config.observability.status_update_seconds,
            "rate_window_seconds": config.observability.rate_window_seconds,
            "terminal_enabled": config.observability.terminal.enabled,
            "terminal_mode": config.observability.terminal.mode,
            "text_log_enabled": config.observability.files.text_log_enabled,
            "status_json_enabled": config.observability.files.status_json_enabled,
        },
        "model_catalog_path": str(config.model_catalog_path),
        "agent_models": dict(sorted(config.agent_models.items())),
        "provider_profiles": providers.describe(),
        "api_profiles": api_profile_reports,
        "model_profiles": model_profile_reports,
        "warnings": warnings,
        "errors": errors,
    }
