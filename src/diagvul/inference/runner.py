from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from .artifacts import ArtifactStore, SAMPLE_SCHEMA
from .config import FIXED_REFERENCE_PROFILE, ISSUE_MATCHING_PROFILES, RunConfig, implementation_sources, load_config, sha256_file, sha256_json
from .data import (
    Sample,
    load_dataset,
    load_prompt,
    prompt_sha256,
    render_messages,
    select_samples,
    transform_code,
)
from .metrics import compute_and_write_metrics, structured_evaluation_setup
from .protocols import (
    ANTHROPIC_STRUCTURED_SCHEMA,
    OPENAI_STRUCTURED_SCHEMA,
    STRUCTURED_SCHEMA,
    assistant_content_strategy,
    extract_assistant_content,
    parse_anthropic_binary,
    parse_binary,
    validate_structured,
)
from .transport import (
    ANTHROPIC_MESSAGES,
    OPENAI_CHAT_COMPLETIONS,
    AnthropicMessagesTransport,
    ExhaustedTransportError,
    FatalTransportError,
    JsonApiTransport,
    OpenAICompatTransport,
    utc_now,
)


def _project_root() -> Path:
    return Path.cwd().resolve()


def _assert_output_mutable(output_root: Path, *, project_root: Path) -> None:
    """Refuse to write below a payload root that has already been sealed."""
    resolved = output_root.resolve()
    candidates = [resolved, *resolved.parents]
    for candidate in candidates:
        manifest_path = candidate / "manifest.json"
        checksum_path = candidate / "SHA256SUMS"
        if manifest_path.is_file() and checksum_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"sealed payload marker is unreadable: {manifest_path}"
                ) from exc
            if manifest.get("immutable_after_seal") is True:
                raise RuntimeError(
                    f"output path is inside sealed payload {candidate}; "
                    "select a new --output-root"
                )
        if candidate == project_root.resolve():
            break


def _openai_request_body(
    config: RunConfig,
    *,
    messages: list[dict[str, str]],
) -> dict[str, Any]:
    generation = config.protocol["generation"]
    body: dict[str, Any] = {
        "model": config.provider["model"],
        "messages": messages,
        "n": 1,
    }
    for field in (
        "temperature",
        "top_p",
        "presence_penalty",
        "frequency_penalty",
    ):
        if field in generation:
            body[field] = float(generation[field])
    max_tokens_parameter = str(
        generation.get("max_tokens_parameter", "max_completion_tokens")
    )
    if max_tokens_parameter not in {"max_tokens", "max_completion_tokens"}:
        raise ValueError(
            "protocol.generation.max_tokens_parameter must be max_tokens or "
            "max_completion_tokens"
        )
    body[max_tokens_parameter] = int(generation["max_completion_tokens"])
    if "reasoning_effort" in generation:
        body["reasoning_effort"] = str(generation["reasoning_effort"])
    if config.task == "binary_semantic":
        if bool(generation.get("logprobs", False)):
            body["logprobs"] = True
            body["top_logprobs"] = int(generation["top_logprobs"])
    else:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "diagvul_structured_vulnerability_single_issue_v1",
                "strict": True,
                "schema": OPENAI_STRUCTURED_SCHEMA,
            },
        }
    return body


def _anthropic_request_body(
    config: RunConfig,
    *,
    messages: list[dict[str, str]],
) -> dict[str, Any]:
    system_messages = [message for message in messages if message.get("role") == "system"]
    conversation = [message for message in messages if message.get("role") != "system"]
    if len(system_messages) != 1 or messages[0].get("role") != "system":
        raise ValueError(
            "Anthropic Messages requires exactly one leading system message"
        )
    if any(message.get("role") not in {"user", "assistant"} for message in conversation):
        raise ValueError("Anthropic Messages supports only user/assistant conversation roles")
    generation = config.protocol["generation"]
    body: dict[str, Any] = {
        "model": config.provider["model"],
        "max_tokens": int(generation["max_completion_tokens"]),
        "system": system_messages[0]["content"],
        "messages": conversation,
    }
    thinking = generation.get("thinking")
    if thinking is not None:
        if not isinstance(thinking, dict):
            raise ValueError("protocol.generation.thinking must be a mapping")
        body["thinking"] = dict(thinking)
    stop_sequences = generation.get("stop_sequences")
    if stop_sequences is not None:
        if (
            not isinstance(stop_sequences, list)
            or not stop_sequences
            or any(not isinstance(item, str) or not item for item in stop_sequences)
        ):
            raise ValueError(
                "protocol.generation.stop_sequences must be a non-empty list "
                "of non-empty strings"
            )
        body["stop_sequences"] = list(stop_sequences)
    if config.task == "structured_vulnerability":
        body["output_config"] = {
            "format": {
                "type": "json_schema",
                "schema": ANTHROPIC_STRUCTURED_SCHEMA,
            }
        }
    return body


def _request_body(
    config: RunConfig,
    *,
    messages: list[dict[str, str]],
) -> dict[str, Any]:
    wire_protocol = str(config.provider["wire_protocol"])
    if wire_protocol == OPENAI_CHAT_COMPLETIONS:
        return _openai_request_body(config, messages=messages)
    if wire_protocol == ANTHROPIC_MESSAGES:
        return _anthropic_request_body(config, messages=messages)
    raise ValueError(f"unsupported provider wire_protocol {wire_protocol!r}")


def _extract_openai_choice(
    response: dict[str, Any],
    *,
    expected_model: str,
) -> dict[str, Any]:
    response_model = response.get("model")
    if response_model != expected_model:
        raise RuntimeError(
            f"response model {response_model!r} does not equal requested model {expected_model!r}"
        )
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise RuntimeError("response must contain exactly one choice object")
    return choices[0]


def _extract_anthropic_choice(
    response: dict[str, Any],
    *,
    expected_model: str,
) -> dict[str, Any]:
    if response.get("type") != "message" or response.get("role") != "assistant":
        raise RuntimeError("Anthropic response must be an assistant message")
    response_id = response.get("id")
    if not isinstance(response_id, str) or not response_id.startswith("msg_"):
        raise RuntimeError("Anthropic response id must start with 'msg_'")
    response_model = response.get("model")
    if response_model != expected_model:
        raise RuntimeError(
            f"response model {response_model!r} does not equal requested model {expected_model!r}"
        )
    content = response.get("content")
    if not isinstance(content, list):
        raise RuntimeError("Anthropic response content must be a list")
    stop_reason = response.get("stop_reason")
    if not isinstance(stop_reason, str):
        raise RuntimeError("Anthropic response stop_reason must be a string")
    text_blocks = [
        block
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    if not text_blocks and stop_reason == "refusal":
        text = ""
    elif len(text_blocks) == 1 and isinstance(text_blocks[0].get("text"), str):
        text = text_blocks[0]["text"]
    else:
        raise RuntimeError("Anthropic response must contain exactly one text block")
    return {
        "index": 0,
        "message": {
            "role": "assistant",
            "content": text,
        },
        "finish_reason": stop_reason,
        "native_content": content,
    }


def _extract_choice(
    response: dict[str, Any],
    *,
    expected_model: str,
    wire_protocol: str,
) -> dict[str, Any]:
    if wire_protocol == OPENAI_CHAT_COMPLETIONS:
        return _extract_openai_choice(response, expected_model=expected_model)
    if wire_protocol == ANTHROPIC_MESSAGES:
        return _extract_anthropic_choice(response, expected_model=expected_model)
    raise ValueError(f"unsupported provider wire_protocol {wire_protocol!r}")


def _usage(response: dict[str, Any]) -> dict[str, Any] | None:
    usage = response.get("usage")
    return usage if isinstance(usage, dict) else None


def _base_prediction(config: RunConfig, sample: Sample) -> dict[str, Any]:
    return {
        "run_id": config.raw["run_id"],
        "id": sample.id,
        "source_id": sample.row["source_id"],
        "split": config.dataset["split"],
        "dataset_index": sample.dataset_index,
        "selection_position": sample.selection_position,
        "dataset_label": sample.row["label"],
        "model_id": config.provider["model"],
        "provider": config.provider["name"],
        "base_url": config.provider["base_url"],
    }


def _response_summary(
    response: dict[str, Any],
    choice: dict[str, Any],
    *,
    wire_protocol: str,
) -> dict[str, Any]:
    usage = _usage(response)
    service_tier = response.get("service_tier")
    if service_tier is None and isinstance(usage, dict):
        service_tier = usage.get("service_tier")
    return {
        "response_id": response.get("id"),
        "response_model": response.get("model"),
        "system_fingerprint": response.get("system_fingerprint"),
        "service_tier": service_tier,
        "created": response.get("created"),
        "finish_reason": choice.get("finish_reason"),
        "stop_reason": response.get("stop_reason") if wire_protocol == ANTHROPIC_MESSAGES else None,
        "stop_sequence": response.get("stop_sequence") if wire_protocol == ANTHROPIC_MESSAGES else None,
        "usage": usage,
    }


async def _protocol_call(
    transport: JsonApiTransport,
    config: RunConfig,
    *,
    messages: list[dict[str, str]],
    request_id: str,
    round_name: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    wire_protocol = str(config.provider["wire_protocol"])
    if transport.wire_protocol != wire_protocol:
        raise RuntimeError(
            f"transport protocol {transport.wire_protocol!r} does not match config {wire_protocol!r}"
        )
    body = _request_body(config, messages=messages)
    response = await transport.post(body, request_id=request_id)
    try:
        choice = _extract_choice(
            response.payload,
            expected_model=str(config.provider["model"]),
            wire_protocol=wire_protocol,
        )
    except Exception as exc:
        raise FatalTransportError(
            f"invalid {wire_protocol} success response: {exc}",
            attempts=response.attempts,
        ) from exc
    record = {
        "round": round_name,
        "wire_protocol": wire_protocol,
        "request_id": request_id,
        "prompt_sha256": prompt_sha256(messages),
        "request": {
            "method": "POST",
            "url": transport.url,
            "headers": transport.request_headers(request_id),
            "body": body,
            "body_sha256": sha256_json(body),
        },
        "transport_attempts": response.attempts,
        "response": response.payload,
        "response_summary": _response_summary(
            response.payload,
            choice,
            wire_protocol=wire_protocol,
        ),
        "assistant_output": extract_assistant_content(
            choice,
            model_id=str(config.provider["model"]),
            wire_protocol=wire_protocol,
        ),
    }
    return record, response.payload, choice


async def _infer_binary(
    transport: JsonApiTransport,
    config: RunConfig,
    sample: Sample,
    initial_template: list[dict[str, str]],
) -> dict[str, Any]:
    transformed = transform_code(sample.code, str(config.prompt["transform"]))
    messages = render_messages(
        initial_template,
        placeholder=str(config.prompt.get("placeholder", "{{code}}")),
        value=transformed,
    )
    request_id = (
        f"{config.raw['run_id']}-{config.dataset['split']}-{sample.dataset_index}-initial"
    )
    attempt, response, choice = await _protocol_call(
        transport,
        config,
        messages=messages,
        request_id=request_id,
        round_name="initial",
    )
    wire_protocol = str(config.provider["wire_protocol"])
    assistant_output = attempt["assistant_output"]
    parser_choice = choice
    if assistant_output["normalization_applied"]:
        message = choice.get("message")
        parser_choice = {
            **choice,
            "message": {
                **(message if isinstance(message, dict) else {}),
                "content": assistant_output["answer_content"],
            },
        }
    try:
        outcome = (
            parse_anthropic_binary(parser_choice)
            if wire_protocol == ANTHROPIC_MESSAGES
            else parse_binary(parser_choice)
        )
    except Exception as exc:
        raise FatalTransportError(
            f"failed to validate {wire_protocol} binary response: {exc}",
            attempts=attempt["transport_attempts"],
        ) from exc
    attempt["outcome"] = outcome
    summary = attempt["response_summary"]
    base = _base_prediction(config, sample)
    prediction = {
        "schema_version": "diagvul.gptge-binary-prediction.v1",
        "experiment_version": "binary_vulnerability_semantic_label_gptge_v1",
        **base,
        "status": "ok" if outcome["valid"] else "invalid_prediction",
        "prediction": outcome.get("prediction"),
        "raw_prediction": assistant_output["raw_content"],
        "validated_prediction_text": outcome.get("raw_text"),
        "assistant_output": assistant_output,
        "probability_vulnerable": outcome.get("probability"),
        "p_vul": outcome.get("probability"),
        "threshold": float(config.protocol["threshold"]),
        "probability_observability": outcome.get("probability_observability"),
        "class_logprobs": outcome.get("class_logprobs"),
        "first_token_candidates": outcome.get("first_token_candidates"),
        "prompt_sha256": attempt["prompt_sha256"],
        "request_id": request_id,
        **summary,
        "transport_attempts": len(attempt["transport_attempts"]),
        "retry_count": len(attempt["transport_attempts"]) - 1,
        "validation_errors": outcome["validation_errors"],
        "protocol_delta": {
            "reference_strategy": "diagvul.binary_terminal_branch_class_mass.v1",
            "reference_constraint_mode": "vllm.structured_outputs.choice",
            "effective_constraint_mode": (
                "prompt_exact_label_with_native_newline_stop"
                if wire_protocol == ANTHROPIC_MESSAGES
                and config.protocol["generation"].get("stop_sequences")
                else "prompt_exact_label"
            ),
            "reference_logprob_extension": "vllm.logprob_token_ids",
            "effective_logprob_source": (
                "unavailable"
                if wire_protocol == ANTHROPIC_MESSAGES
                else "openai_chat_completions.top_logprobs"
            ),
            "effective_wire_protocol": wire_protocol,
            "response_content_strategy": assistant_output["strategy"],
            "continuous_score_comparable": outcome.get("probability") is not None,
        },
        "error": None,
    }
    return {
        "outcome_status": prediction["status"],
        "prediction_record": prediction,
        "protocol_attempts": [attempt],
        "rendered_prompt": {"messages": messages, "sha256": attempt["prompt_sha256"]},
    }


async def _infer_structured(
    transport: JsonApiTransport,
    config: RunConfig,
    sample: Sample,
    initial_template: list[dict[str, str]],
    correction_template: list[dict[str, str]],
) -> dict[str, Any]:
    transformed = transform_code(sample.code, str(config.prompt["transform"]))
    initial_messages = render_messages(
        initial_template,
        placeholder=str(config.prompt.get("placeholder", "{{code}}")),
        value=transformed,
    )
    initial_request_id = (
        f"{config.raw['run_id']}-{config.dataset['split']}-{sample.dataset_index}-protocol-initial"
    )
    initial_attempt, response, choice = await _protocol_call(
        transport,
        config,
        messages=initial_messages,
        request_id=initial_request_id,
        round_name="initial",
    )
    assistant_output = initial_attempt["assistant_output"]
    raw_text = assistant_output["answer_content"]
    if not isinstance(raw_text, str):
        raw_text = ""
    try:
        initial_outcome = validate_structured(raw_text, line_count=sample.line_count)
    except Exception as exc:
        raise FatalTransportError(
            f"failed to validate {config.provider['wire_protocol']} structured response: {exc}",
            attempts=initial_attempt["transport_attempts"],
        ) from exc
    initial_attempt["outcome"] = initial_outcome
    protocol_attempts = [initial_attempt]
    final_outcome = initial_outcome

    if not initial_outcome["valid"] and response.get("stop_reason") != "refusal":
        rendered_errors = json.dumps(
            initial_outcome["validation_errors"],
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        correction_messages = render_messages(
            correction_template,
            placeholder=str(config.raw["correction_prompt"].get("placeholder", "{{validation_errors}}")),
            value=rendered_errors,
        )
        corrected_messages = [
            *initial_messages,
            {"role": "assistant", "content": raw_text},
            *correction_messages,
        ]
        correction_request_id = (
            f"{config.raw['run_id']}-{config.dataset['split']}-{sample.dataset_index}-protocol-corrective_retry"
        )
        try:
            correction_attempt, response, choice = await _protocol_call(
                transport,
                config,
                messages=corrected_messages,
                request_id=correction_request_id,
                round_name="corrective_retry",
            )
        except (FatalTransportError, ExhaustedTransportError) as exc:
            raise type(exc)(
                f"structured corrective retry failed after a completed initial "
                f"response: {exc}",
                attempts=[*initial_attempt["transport_attempts"], *exc.attempts],
            ) from exc
        corrected_output = correction_attempt["assistant_output"]
        corrected_raw = corrected_output["answer_content"]
        if not isinstance(corrected_raw, str):
            corrected_raw = ""
        try:
            final_outcome = validate_structured(
                corrected_raw,
                line_count=sample.line_count,
            )
        except Exception as exc:
            raise FatalTransportError(
                f"failed to validate {config.provider['wire_protocol']} corrected "
                f"structured response: {exc}",
                attempts=correction_attempt["transport_attempts"],
            ) from exc
        correction_attempt["outcome"] = final_outcome
        protocol_attempts.append(correction_attempt)

    final_attempt = protocol_attempts[-1]
    final_summary = final_attempt["response_summary"]
    first_valid = bool(initial_outcome["valid"])
    final_valid = bool(final_outcome["valid"])
    correction_attempted = len(protocol_attempts) > 1
    base = _base_prediction(config, sample)
    wire_schema = (
        ANTHROPIC_STRUCTURED_SCHEMA
        if config.provider["wire_protocol"] == ANTHROPIC_MESSAGES
        else OPENAI_STRUCTURED_SCHEMA
    )
    prediction = {
        "schema_version": "diagvul.structured-vulnerability-prediction.v1",
        "experiment_version": "structured_vulnerability_single_issue_gptge_v1",
        **base,
        "status": "ok" if final_valid else "invalid_prediction",
        "initial_prompt_sha256": initial_attempt["prompt_sha256"],
        "first_pass_valid": first_valid,
        "final_valid": final_valid,
        "correction_attempted": correction_attempted,
        "correction_succeeded": correction_attempted and final_valid,
        "prediction": final_outcome["canonical_output"],
        "protocol_attempts": [
            {
                "round": item["round"],
                "prompt_sha256": item["prompt_sha256"],
                "raw_output": item["assistant_output"]["raw_content"],
                "validated_output": item["outcome"]["raw_text"],
                "assistant_output": item["assistant_output"],
                "parsed_output": item["outcome"]["parsed_output"],
                "canonical_output": item["outcome"]["canonical_output"],
                "validation_errors": item["outcome"]["validation_errors"],
                "valid": item["outcome"]["valid"],
                **item["response_summary"],
                "transport": {
                    "attempts": len(item["transport_attempts"]),
                    "retry_count": len(item["transport_attempts"]) - 1,
                    "request_id": item["request_id"],
                    "http_status": item["transport_attempts"][-1].get("http_status"),
                    "response_header_request_id": item["transport_attempts"][-1].get("response_headers", {}).get("x-request-id"),
                },
            }
            for item in protocol_attempts
        ],
        "protocol_round_count": len(protocol_attempts),
        "transport_attempts": sum(len(item["transport_attempts"]) for item in protocol_attempts),
        **final_summary,
        "validation_errors": final_outcome["validation_errors"],
        "reference_output_schema_sha256": sha256_json(STRUCTURED_SCHEMA),
        "wire_output_schema_sha256": sha256_json(wire_schema),
        "protocol_delta": {
            "reference_backend": "vllm_xgrammar_json_schema",
            "effective_backend": (
                "anthropic_messages_output_config_json_schema"
                if config.provider["wire_protocol"] == ANTHROPIC_MESSAGES
                else "openai_chat_completions_json_schema"
            ),
            "effective_wire_protocol": config.provider["wire_protocol"],
            "response_content_strategy": assistant_content_strategy(
                model_id=str(config.provider["model"]),
                wire_protocol=str(config.provider["wire_protocol"]),
            ),
            "reference_logical_contract_enforced": True,
            "wire_schema_identical": False,
            "wire_schema_projection": config.protocol["wire_schema_projection"],
            "cross_field_branch_enforcement": "local_validation_then_one_corrective_retry",
        },
        "error": None,
    }
    return {
        "outcome_status": prediction["status"],
        "prediction_record": prediction,
        "protocol_attempts": protocol_attempts,
        "rendered_prompt": {
            "messages": initial_messages,
            "sha256": initial_attempt["prompt_sha256"],
        },
    }


def _infrastructure_sample(
    config: RunConfig,
    sample: Sample,
    *,
    contract_sha256: str,
    error: BaseException,
    attempts: list[dict[str, Any]],
    previous: dict[str, Any] | None,
) -> dict[str, Any]:
    history = []
    if previous is not None:
        previous_history = previous.get("infrastructure_history")
        if isinstance(previous_history, list):
            history.extend(previous_history)
        elif previous.get("status") == "infrastructure_error":
            history.append(
                {
                    "recorded_at": previous.get("finished_at"),
                    "error": previous.get("error"),
                    "transport_attempts": previous.get("transport_attempts", []),
                }
            )
    history.append(
        {
            "recorded_at": utc_now(),
            "error": {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": "".join(traceback.format_exception(error)),
            },
            "transport_attempts": attempts,
        }
    )
    return {
        "schema_version": SAMPLE_SCHEMA,
        "effective_contract_sha256": contract_sha256,
        "run_id": config.raw["run_id"],
        "id": sample.id,
        "source_id": sample.row["source_id"],
        "dataset_index": sample.dataset_index,
        "selection_position": sample.selection_position,
        "status": "infrastructure_error",
        "finished_at": utc_now(),
        "input": {
            "dataset_label": sample.row["label"],
            "code_sha256": sha256_json(sample.code),
            "line_count": sample.line_count,
        },
        "transport_attempts": attempts,
        "infrastructure_history": history,
        "error": history[-1]["error"],
        "prediction_record": None,
    }


async def _run_sample(
    *,
    transport: JsonApiTransport,
    config: RunConfig,
    store: ArtifactStore,
    sample: Sample,
    initial_template: list[dict[str, str]],
    correction_template: list[dict[str, str]] | None,
) -> None:
    started_at = utc_now()
    started = time.perf_counter()
    previous = store.previous_sample(sample.selection_position, sample.id)
    try:
        if config.task == "binary_semantic":
            result = await _infer_binary(transport, config, sample, initial_template)
        else:
            if correction_template is None:
                raise RuntimeError("structured task requires correction prompt")
            result = await _infer_structured(
                transport,
                config,
                sample,
                initial_template,
                correction_template,
            )
    except (FatalTransportError, ExhaustedTransportError) as exc:
        failure = _infrastructure_sample(
            config,
            sample,
            contract_sha256=store.contract_sha256,
            error=exc,
            attempts=exc.attempts,
            previous=previous,
        )
        await asyncio.shield(store.write_sample(failure))
        raise
    except Exception as exc:
        failure = _infrastructure_sample(
            config,
            sample,
            contract_sha256=store.contract_sha256,
            error=exc,
            attempts=[],
            previous=previous,
        )
        await asyncio.shield(store.write_sample(failure))
        raise

    sample_artifact = {
        "schema_version": SAMPLE_SCHEMA,
        "effective_contract_sha256": store.contract_sha256,
        "run_id": config.raw["run_id"],
        "id": sample.id,
        "source_id": sample.row["source_id"],
        "dataset_index": sample.dataset_index,
        "selection_position": sample.selection_position,
        "status": result["outcome_status"],
        "started_at": started_at,
        "finished_at": utc_now(),
        "latency_seconds": time.perf_counter() - started,
        "input": {
            "dataset_label": sample.row["label"],
            "code_sha256": sha256_json(sample.code),
            "line_count": sample.line_count,
            **({"ground_truth_issues": sample.row["info_vul"]}
               if config.task == "structured_vulnerability" else {}),
            **({"code": sample.code}
               if config.raw.get("evaluation", {}).get("profile") in ISSUE_MATCHING_PROFILES else {}),
        },
        "rendered_prompt": result["rendered_prompt"],
        "protocol_attempts": result["protocol_attempts"],
        "prediction_record": result["prediction_record"],
        "prior_infrastructure_history": (
            previous.get("infrastructure_history", []) if previous else []
        ),
    }
    await asyncio.shield(store.write_sample(sample_artifact))
    if result["outcome_status"] == "invalid_prediction" and config.protocol.get("stop_on_invalid_prediction") is True:
        raise RuntimeError(
            f"dataset index {sample.dataset_index}: invalid prediction persisted; "
            "stopping as required by protocol.stop_on_invalid_prediction"
        )


def _snapshot_paths(config: RunConfig) -> list[Path]:
    root = config.project_root
    paths = [
        config.source_path,
        config.path(str(config.prompt["path"])),
        *implementation_sources().values(),
    ]
    if config.task == "structured_vulnerability":
        paths.extend(
            [
                config.path(str(config.raw["correction_prompt"]["path"])),
                config.path(str(config.raw["cohort_manifest"]["path"])),
                config.path(str(config.raw["evaluation"]["cwe_graph_path"])),
            ]
        )
    if config.raw.get("evaluation", {}).get("profile") == FIXED_REFERENCE_PROFILE:
        binding = config.raw["evaluation"]["fixed_references"]
        paths.extend(config.path(binding[key]) for key in ("ledger_path", "ground_truth_path"))
    references = config.raw.get("reference_assets", [])
    if not isinstance(references, list):
        raise ValueError("reference_assets must be a list")
    for index, reference in enumerate(references):
        if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
            raise ValueError(f"reference_assets[{index}] must contain exactly path/sha256")
        path = config.path(str(reference["path"]))
        actual_sha = sha256_file(path)
        if actual_sha != reference["sha256"]:
            raise ValueError(
                f"{path}: sha256={actual_sha}, expected={reference['sha256']}"
            )
        paths.append(path)
    return paths


def _create_transport(
    config: RunConfig,
    *,
    api_key: str,
    concurrency: int,
) -> JsonApiTransport:
    common = {
        "base_url": str(config.provider["base_url"]),
        "api_key": api_key,
        "timeout_seconds": float(config.provider["timeout_seconds"]),
        "max_connections": max(1, concurrency),
        "max_attempts": int(config.provider["max_attempts"]),
        "retry_base_seconds": float(config.provider["retry_base_seconds"]),
        "retry_max_seconds": float(config.provider["retry_max_seconds"]),
    }
    wire_protocol = str(config.provider["wire_protocol"])
    if wire_protocol == OPENAI_CHAT_COMPLETIONS:
        return OpenAICompatTransport(**common)
    if wire_protocol == ANTHROPIC_MESSAGES:
        return AnthropicMessagesTransport(
            **common,
            anthropic_version=str(config.provider["anthropic_version"]),
        )
    raise ValueError(f"unsupported provider wire_protocol {wire_protocol!r}")


async def run(config: RunConfig, *, smoke_count: int | None, concurrency_override: int | None) -> Path:
    if config.task == "structured_vulnerability":
        expected_schema_sha = str(config.protocol["reference_schema_sha256"])
        actual_schema_sha = sha256_json(STRUCTURED_SCHEMA)
        if actual_schema_sha != expected_schema_sha:
            raise ValueError(
                f"structured schema sha256={actual_schema_sha}, expected={expected_schema_sha}"
            )
    _assert_output_mutable(config.output_root, project_root=config.project_root)
    dataset = load_dataset(config)
    samples, selection = select_samples(
        config,
        dataset,
        smoke_count=smoke_count,
    )
    if config.task == "structured_vulnerability":
        structured_evaluation_setup(config)
    initial_template = load_prompt(config, config.prompt)
    correction_template = (
        load_prompt(config, config.raw["correction_prompt"])
        if config.task == "structured_vulnerability"
        else None
    )
    api_key_name = str(config.provider["api_key_env"])
    api_key = os.environ.get(api_key_name)
    if not api_key:
        raise RuntimeError(f"required API key environment variable {api_key_name} is missing")

    run_id = str(config.raw["run_id"])
    concurrency = int(
        concurrency_override
        if concurrency_override is not None
        else config.provider["max_concurrency"]
    )
    effective = config.effective_contract(
        run_id=run_id,
        smoke_count=smoke_count,
        concurrency=concurrency,
    )
    effective["provider"]["response_content_strategy"] = assistant_content_strategy(
        model_id=str(config.provider["model"]),
        wire_protocol=str(config.provider["wire_protocol"]),
    )
    config.raw["provider"]["max_concurrency"] = concurrency
    run_dir = config.output_root / run_id
    store = ArtifactStore(
        run_dir=run_dir,
        run_id=run_id,
        effective_contract=effective,
        selection=selection,
        project_root=config.project_root,
        snapshot_paths=_snapshot_paths(config),
    )
    store.prepare()
    completed = store.completed_positions()
    pending = [sample for sample in samples if sample.selection_position not in completed]
    store.update_manifest(
        status="running",
        selected_count=len(samples),
        completed_before_resume=len(completed),
        pending_count=len(pending),
        effective_concurrency=concurrency,
        durable_completed_count=len(completed),
        started_or_resumed_at=utc_now(),
    )
    print(
        f"run={run_id} task={config.task} selected={len(samples)} "
        f"completed={len(completed)} pending={len(pending)} concurrency={concurrency}",
        flush=True,
    )

    queue: asyncio.Queue[Sample] = asyncio.Queue()
    for sample in pending:
        queue.put_nowait(sample)
    progress_lock = asyncio.Lock()
    newly_completed = 0

    async def worker(worker_id: int, transport: JsonApiTransport) -> None:
        nonlocal newly_completed
        while True:
            try:
                sample = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            await _run_sample(
                transport=transport,
                config=config,
                store=store,
                sample=sample,
                initial_template=initial_template,
                correction_template=correction_template,
            )
            async with progress_lock:
                newly_completed += 1
                total_done = len(completed) + newly_completed
                if newly_completed <= 4 or newly_completed % max(1, min(100, len(pending) // 20 or 1)) == 0:
                    print(
                        f"progress={total_done}/{len(samples)} worker={worker_id} "
                        f"dataset_index={sample.dataset_index}",
                        flush=True,
                    )

    worker_count = min(concurrency, len(pending)) if pending else 0
    try:
        transport = _create_transport(
            config,
            api_key=api_key,
            concurrency=concurrency,
        )
        for response_id, original_request_id in store.response_id_registry().items():
            transport.seed_response_id(response_id, request_id=original_request_id)
        async with transport:
            tasks = [
                asyncio.create_task(worker(index, transport), name=f"infer-worker-{index}")
                for index in range(worker_count)
            ]
            try:
                await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
    except BaseException as exc:
        store.update_manifest(
            status="incomplete",
            stopped_at=utc_now(),
            stop_error={"type": type(exc).__name__, "message": str(exc)},
            durable_completed_count=len(store.completed_positions()),
        )
        raise

    try:
        durable_samples = store.finalize_predictions(len(samples))
        metrics_path = compute_and_write_metrics(
            config=config,
            samples=durable_samples,
            run_dir=run_dir,
            smoke=smoke_count is not None,
        )
    except BaseException as exc:
        store.update_manifest(
            status="incomplete", stopped_at=utc_now(), stop_stage="local_scoring",
            stop_error={"type": type(exc).__name__, "message": str(exc)},
            durable_completed_count=len(store.completed_positions()),
        )
        raise
    store.update_manifest(
        status="complete",
        completed_at=utc_now(),
        completed_count=len(durable_samples),
        durable_completed_count=len(durable_samples),
        predictions_sha256=sha256_json(
            [sample["prediction_record"] for sample in durable_samples]
        ),
        metrics_path=metrics_path.relative_to(run_dir).as_posix(),
        metrics_sha256=sha256_json(json.loads(metrics_path.read_text(encoding="utf-8"))),
    )
    print(f"complete run_dir={run_dir}", flush=True)
    return run_dir


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run auditable OpenAI-compatible or Anthropic DiagVul inference"
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd(), help="Workspace for relative input and output paths (default: current directory)")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke", type=int)
    parser.add_argument("--run-id")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--concurrency", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    project_root = args.project_root.resolve()
    config_path = args.config
    if not config_path.is_absolute():
        config_path = project_root / config_path
    config = load_config(config_path, project_root=project_root)
    if args.run_id:
        config.raw["run_id"] = args.run_id
    if args.output_root is not None:
        config.raw["output_root"] = str(args.output_root)
    if args.concurrency is not None and not 1 <= args.concurrency <= 512:
        raise ValueError("--concurrency must be within 1..512")
    asyncio.run(
        run(
            config,
            smoke_count=args.smoke,
            concurrency_override=args.concurrency,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
