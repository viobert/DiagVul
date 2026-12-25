from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from diagvul.modeling.infer.config import load_task_config
from diagvul.modeling.infer.protocols import JSONObject, ServerRequirements
from diagvul.modeling.infer.strategies import get_scoring_strategy


SUPPORTED_STRUCTURED_OUTPUT_BACKENDS = frozenset({"xgrammar"})


def requirements_for_task(task: Any) -> ServerRequirements:
    """Resolve serving capabilities from the task's registered strategy."""

    try:
        strategy_id = task.strategy_id
    except AttributeError as exc:
        raise TypeError("task must expose a strategy_id") from exc
    if not isinstance(strategy_id, str) or not strategy_id:
        raise ValueError("task.strategy_id must be a non-empty string")
    return get_scoring_strategy(strategy_id).server_requirements


def structured_outputs_config(
    requirements: ServerRequirements,
) -> JSONObject | None:
    """Translate a strategy declaration into the supported vLLM CLI setting."""

    if not isinstance(requirements, ServerRequirements):
        raise TypeError("requirements must be ServerRequirements")
    if requirements.structured_output_kind == "none":
        return None
    backend = requirements.structured_outputs_backend
    if backend not in SUPPORTED_STRUCTURED_OUTPUT_BACKENDS:
        raise ValueError(
            "unsupported structured-output backend required by strategy: "
            f"{backend!r}; supported={sorted(SUPPORTED_STRUCTURED_OUTPUT_BACKENDS)!r}"
        )
    result: JSONObject = {"backend": backend}
    if requirements.structured_outputs_enable_in_reasoning is not None:
        result["enable_in_reasoning"] = (
            requirements.structured_outputs_enable_in_reasoning
        )
    return result


def structured_outputs_config_json(requirements: ServerRequirements) -> str:
    config = structured_outputs_config(requirements)
    if config is None:
        return ""
    return json.dumps(
        config,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def validate_server_settings(
    requirements: ServerRequirements,
    *,
    logprobs_mode: str,
    thinking_enabled: bool = False,
    reasoning_parser: str | None = None,
) -> None:
    """Fail before serving when configured vLLM semantics cannot satisfy a strategy."""

    if not isinstance(requirements, ServerRequirements):
        raise TypeError("requirements must be ServerRequirements")
    structured_outputs_config(requirements)
    if requirements.requires_logprobs and logprobs_mode != "raw_logprobs":
        raise ValueError(
            "strategy requires raw token log-probabilities, but "
            f"DIAGVUL_INFER_LOGPROBS_MODE={logprobs_mode!r}"
        )
    if type(thinking_enabled) is not bool:
        raise TypeError("thinking_enabled must be a boolean")
    normalized_parser = None if reasoning_parser is None else reasoning_parser.strip()
    if thinking_enabled:
        if requirements.reasoning_mode != "optional":
            raise ValueError("selected strategy forbids reasoning output")
        if not normalized_parser:
            raise ValueError("thinking mode requires an explicit reasoning parser")
    elif normalized_parser:
        raise ValueError("reasoning parser must be omitted when thinking is disabled")


def _write_env0(values: dict[str, str]) -> None:
    output = sys.stdout.buffer
    for name, value in values.items():
        output.write(name.encode("ascii"))
        output.write(b"\0")
        output.write(value.encode("utf-8"))
        output.write(b"\0")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resolve vLLM serving requirements from a registered strategy"
    )
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--task-config", required=True, type=Path)
    parser.add_argument("--logprobs-mode", required=True)
    parser.add_argument("--thinking-enabled", choices=("true", "false"), default="false")
    parser.add_argument("--reasoning-parser", default="")
    parser.add_argument("--format", choices=("json", "env0"), default="json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    project_root = args.project_root.resolve()
    task_path = args.task_config
    if not task_path.is_absolute():
        task_path = project_root / task_path
    task = load_task_config(task_path, project_root)
    requirements = requirements_for_task(task)
    thinking_enabled = args.thinking_enabled == "true"
    reasoning_parser = args.reasoning_parser or None
    validate_server_settings(
        requirements,
        logprobs_mode=args.logprobs_mode,
        thinking_enabled=thinking_enabled,
        reasoning_parser=reasoning_parser,
    )
    structured_json = structured_outputs_config_json(requirements)
    values = {
        "DIAGVUL_INFER_SERVER_STRATEGY_ID": task.strategy_id,
        "DIAGVUL_INFER_SERVER_STRUCTURED_OUTPUTS_CONFIG_JSON": structured_json,
        "DIAGVUL_INFER_SERVER_REQUIRES_LOGPROBS": str(requirements.requires_logprobs).lower(),
        "DIAGVUL_INFER_SERVER_REQUIRES_RETURN_TOKEN_IDS": str(
            requirements.requires_return_token_ids
        ).lower(),
        "DIAGVUL_INFER_SERVER_REQUIRES_TOKENIZER_EOS_IDENTITY": str(
            requirements.requires_tokenizer_eos_identity
        ).lower(),
        "DIAGVUL_INFER_SERVER_REASONING_MODE": requirements.reasoning_mode,
        "DIAGVUL_INFER_SERVER_REASONING_PARSER": reasoning_parser or "",
    }
    if args.format == "env0":
        _write_env0(values)
    else:
        print(
            json.dumps(
                {
                    "strategy_id": task.strategy_id,
                    "server_requirements": requirements.to_dict(),
                    "structured_outputs_config": (
                        structured_outputs_config(requirements)
                    ),
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
