from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass
from typing import Any


BINARY_PROTOCOL_ID = "diagvul.binary_terminal_branch_class_mass.openai_compat.v1"
BINARY_ANTHROPIC_PROTOCOL_ID = "diagvul.binary_exact_label.anthropic_messages.v1"
STRUCTURED_PROTOCOL_ID = "diagvul.structured_vulnerability_single_json_generation.v1"
RAW_ASSISTANT_CONTENT_STRATEGY = "raw_assistant_content.v1"
GPT_REASONING_CONTENT_STRATEGY = "gpt_reasoning_aware_content.v1"


_GPT_MODEL_PATTERN = re.compile(r"^gpt(?:$|[-_.0-9])", re.IGNORECASE)
_INLINE_THINK_PREFIX_PATTERN = re.compile(
    r"\A<think>(?P<reasoning>.*?)</think>(?P<separator>[ \t\r\n]*)(?P<answer>.*)\Z",
    re.DOTALL,
)


STRUCTURED_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "DiagVul structured vulnerability understanding v1",
    "type": "object",
    "additionalProperties": False,
    "required": ["vulnerability", "issues"],
    "properties": {
        "vulnerability": {"type": "string", "enum": ["VUL", "NOVUL"]},
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["lines", "cwe"],
                "properties": {
                    "lines": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 10,
                        "items": {"type": "integer", "minimum": 1},
                    },
                    "cwe": {
                        "type": "array",
                        "minItems": 3,
                        "maxItems": 3,
                        "items": {
                            "type": "string",
                            "pattern": "^CWE-[1-9][0-9]*$",
                        },
                    },
                },
            },
        },
    },
    "oneOf": [
        {
            "properties": {
                "vulnerability": {"const": "NOVUL"},
                "issues": {"maxItems": 0},
            },
            "required": ["vulnerability", "issues"],
        },
        {
            "properties": {
                "vulnerability": {"const": "VUL"},
                "issues": {"minItems": 1, "maxItems": 1},
            },
            "required": ["vulnerability", "issues"],
        },
    ],
}

# OpenAI Structured Outputs accepts only a JSON-Schema subset and rejects a
# root-level oneOf.  This wire projection removes only that cross-field branch;
# the exact reference contract is still enforced by validate_structured and the
# corrective retry.
OPENAI_STRUCTURED_SCHEMA: dict[str, Any] = {
    key: value for key, value in STRUCTURED_SCHEMA.items() if key != "oneOf"
}

# Anthropic Structured Outputs accepts minItems only for 0 or 1 and rejects
# maxItems and numeric bounds. The prompt and validate_structured retain the
# complete reference contract; this is only the constrained-decoding wire view.
ANTHROPIC_STRUCTURED_SCHEMA: dict[str, Any] = deepcopy(OPENAI_STRUCTURED_SCHEMA)
_anthropic_issue = ANTHROPIC_STRUCTURED_SCHEMA["properties"]["issues"]["items"]
_anthropic_lines = _anthropic_issue["properties"]["lines"]
_anthropic_lines.pop("maxItems")
_anthropic_lines["items"].pop("minimum")
_anthropic_cwe = _anthropic_issue["properties"]["cwe"]
_anthropic_cwe.pop("minItems")
_anthropic_cwe.pop("maxItems")


@dataclass(frozen=True, slots=True)
class ValidationError:
    code: str
    path: tuple[str | int, ...]
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "path": list(self.path), "message": self.message}


def _error(code: str, path: tuple[str | int, ...], message: str) -> ValidationError:
    return ValidationError(code=code, path=path, message=message)


class _DuplicateKey(ValueError):
    pass


def assistant_content_strategy(*, model_id: str, wire_protocol: str) -> str:
    """Select the deterministic assistant-content view used for validation."""
    if (
        wire_protocol == "openai_chat_completions"
        and _GPT_MODEL_PATTERN.match(model_id) is not None
    ):
        return GPT_REASONING_CONTENT_STRATEGY
    return RAW_ASSISTANT_CONTENT_STRATEGY


def extract_assistant_content(
    choice: dict[str, Any],
    *,
    model_id: str,
    wire_protocol: str,
) -> dict[str, Any]:
    """Separate GPT reasoning wrappers without weakening answer validation.

    The complete provider response remains stored by the runner. This function
    derives the exact text passed to the task parser and records every extracted
    reasoning channel. Only one complete, leading ``<think>...</think>`` block
    is recognized; arbitrary prose or JSON fragments are never searched for.
    """
    message = choice.get("message")
    raw_content = message.get("content") if isinstance(message, dict) else None
    message_reasoning = (
        message.get("reasoning_content") if isinstance(message, dict) else None
    )
    strategy = assistant_content_strategy(
        model_id=model_id,
        wire_protocol=wire_protocol,
    )
    answer_content = raw_content
    inline_reasoning: str | None = None
    normalization_status = "not_needed"

    if (
        strategy == GPT_REASONING_CONTENT_STRATEGY
        and isinstance(raw_content, str)
        and raw_content.startswith("<think>")
    ):
        match = _INLINE_THINK_PREFIX_PATTERN.fullmatch(raw_content)
        if match is None:
            normalization_status = "unmatched_inline_think_prefix"
        else:
            inline_reasoning = match.group("reasoning")
            answer_content = match.group("answer")
            normalization_status = "split_inline_think_prefix"

    reasoning_sources: list[str] = []
    if isinstance(message_reasoning, str):
        reasoning_sources.append("message.reasoning_content")
    if inline_reasoning is not None:
        reasoning_sources.append("inline_think_prefix")

    return {
        "strategy": strategy,
        "normalization_status": normalization_status,
        "normalization_applied": normalization_status == "split_inline_think_prefix",
        "raw_content": raw_content,
        "answer_content": answer_content,
        "reasoning_sources": reasoning_sources,
        "message_reasoning_content": (
            message_reasoning if isinstance(message_reasoning, str) else None
        ),
        "inline_reasoning_content": inline_reasoning,
    }


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKey(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON numeric constant {value!r}")


def validate_structured(raw_text: str, *, line_count: int) -> dict[str, Any]:
    errors: list[ValidationError] = []
    try:
        parsed = json.loads(
            raw_text,
            object_pairs_hook=_object_pairs,
            parse_constant=_reject_constant,
        )
    except _DuplicateKey as exc:
        errors.append(_error("duplicate_json_key", (), str(exc)))
        parsed = None
    except (json.JSONDecodeError, ValueError) as exc:
        errors.append(_error("invalid_json", (), str(exc)))
        parsed = None
    if errors:
        return _structured_outcome(raw_text, parsed, None, errors)
    if not isinstance(parsed, dict):
        errors.append(
            _error("top_level_not_object", (), "model output must be exactly one JSON object")
        )
        return _structured_outcome(raw_text, None, None, errors)

    root_keys = {"vulnerability", "issues"}
    missing = sorted(root_keys - set(parsed))
    unexpected = sorted(set(parsed) - root_keys)
    if missing:
        errors.append(_error("missing_fields", (), f"object is missing required fields: {missing}"))
    if unexpected:
        errors.append(_error("unexpected_fields", (), f"object contains unexpected fields: {unexpected}"))
    decision = parsed.get("vulnerability")
    issues = parsed.get("issues")
    if not isinstance(decision, str) or decision not in {"VUL", "NOVUL"}:
        errors.append(_error("invalid_enum", ("vulnerability",), "vulnerability must be VUL or NOVUL"))
    if not isinstance(issues, list):
        errors.append(_error("invalid_type", ("issues",), "issues must be an array"))
        issues = []

    if decision == "NOVUL" and issues:
        errors.append(_error("invalid_combination", ("issues",), "NOVUL requires an empty issues array"))
    if decision == "VUL" and len(issues) != 1:
        errors.append(_error("invalid_array_length", ("issues",), "VUL requires exactly one issue"))

    if decision == "VUL" and len(issues) == 1:
        issue = issues[0]
        if not isinstance(issue, dict):
            errors.append(_error("invalid_type", ("issues", 0), "issue must be an object"))
        else:
            issue_keys = {"lines", "cwe"}
            issue_missing = sorted(issue_keys - set(issue))
            issue_unexpected = sorted(set(issue) - issue_keys)
            if issue_missing:
                errors.append(_error("missing_fields", ("issues", 0), f"object is missing required fields: {issue_missing}"))
            if issue_unexpected:
                errors.append(_error("unexpected_fields", ("issues", 0), f"object contains unexpected fields: {issue_unexpected}"))
            lines = issue.get("lines")
            if not isinstance(lines, list):
                errors.append(_error("invalid_type", ("issues", 0, "lines"), "lines must be an array"))
            else:
                if not 1 <= len(lines) <= 10:
                    errors.append(_error("invalid_array_length", ("issues", 0, "lines"), "lines must contain between 1 and 10 items"))
                if any(isinstance(line, bool) or not isinstance(line, int) for line in lines):
                    errors.append(_error("invalid_type", ("issues", 0, "lines"), "every line must be an integer"))
                else:
                    if len(set(lines)) != len(lines):
                        errors.append(_error("duplicate_items", ("issues", 0, "lines"), "lines must be unique"))
                    invalid = [line for line in lines if line < 1 or line > line_count]
                    if invalid:
                        errors.append(_error("line_out_of_range", ("issues", 0, "lines"), f"lines must be within 1..{line_count}; invalid={invalid}"))
            cwe = issue.get("cwe")
            if not isinstance(cwe, list):
                errors.append(_error("invalid_type", ("issues", 0, "cwe"), "cwe must be an array"))
            else:
                if len(cwe) != 3:
                    errors.append(_error("invalid_array_length", ("issues", 0, "cwe"), "cwe must contain exactly 3 items"))
                if any(not isinstance(item, str) or re.fullmatch(r"CWE-[1-9][0-9]*", item) is None for item in cwe):
                    errors.append(_error("invalid_pattern", ("issues", 0, "cwe"), "each CWE must match CWE-<positive integer>"))
                elif len(set(cwe)) != len(cwe):
                    errors.append(_error("duplicate_items", ("issues", 0, "cwe"), "CWE identifiers must be distinct"))

    canonical = None if errors else parsed
    return _structured_outcome(raw_text, parsed, canonical, errors)


def _structured_outcome(
    raw_text: str,
    parsed: Any,
    canonical: dict[str, Any] | None,
    errors: list[ValidationError],
) -> dict[str, Any]:
    valid = not errors
    return {
        "protocol_id": STRUCTURED_PROTOCOL_ID,
        "status": "valid" if valid else "invalid_prediction",
        "valid": valid,
        "raw_text": raw_text,
        "parsed_output": parsed if isinstance(parsed, dict) else None,
        "canonical_output": canonical,
        "validation_errors": [error.to_dict() for error in errors],
    }


def _token_logprobs(choice: dict[str, Any]) -> list[dict[str, Any]]:
    logprobs = choice.get("logprobs")
    if not isinstance(logprobs, dict):
        return []
    content = logprobs.get("content")
    return content if isinstance(content, list) else []


def _label_prefix(token: str) -> str:
    return token.lstrip(" \t\r\n")


def parse_binary(choice: dict[str, Any]) -> dict[str, Any]:
    message = choice.get("message")
    raw_text = message.get("content") if isinstance(message, dict) else None
    if not isinstance(raw_text, str):
        return {
            "protocol_id": BINARY_PROTOCOL_ID,
            "status": "invalid_prediction",
            "valid": False,
            "raw_text": raw_text,
            "validation_errors": [{"code": "missing_text", "path": ["message", "content"], "message": "assistant content must be a string"}],
            "prediction": None,
            "probability": None,
            "probability_observability": "unavailable",
        }
    label = raw_text.strip()
    if label not in {"VUL", "NOVUL"}:
        return {
            "protocol_id": BINARY_PROTOCOL_ID,
            "status": "invalid_prediction",
            "valid": False,
            "raw_text": raw_text,
            "validation_errors": [{"code": "invalid_label", "path": [], "message": "output must be exactly VUL or NOVUL"}],
            "prediction": None,
            "probability": None,
            "probability_observability": "unavailable",
        }

    token_rows = _token_logprobs(choice)
    positive_logprob: float | None = None
    negative_logprob: float | None = None
    candidates: list[dict[str, Any]] = []
    if token_rows:
        first = token_rows[0]
        top = first.get("top_logprobs") if isinstance(first, dict) else None
        if isinstance(top, list):
            for item in top:
                if not isinstance(item, dict):
                    continue
                token = item.get("token")
                logprob = item.get("logprob")
                if not isinstance(token, str) or isinstance(logprob, bool) or not isinstance(logprob, (int, float)) or not math.isfinite(float(logprob)):
                    continue
                clean = _label_prefix(token)
                row = {"token": token, "normalized_prefix": clean, "logprob": float(logprob), "bytes": item.get("bytes")}
                candidates.append(row)
                if clean and "VUL".startswith(clean):
                    positive_logprob = float(logprob) if positive_logprob is None else max(positive_logprob, float(logprob))
                if clean and "NOVUL".startswith(clean):
                    negative_logprob = float(logprob) if negative_logprob is None else max(negative_logprob, float(logprob))
    probability: float | None = None
    observability = "unavailable"
    if positive_logprob is not None and negative_logprob is not None:
        high = max(positive_logprob, negative_logprob)
        pos_mass = math.exp(positive_logprob - high)
        neg_mass = math.exp(negative_logprob - high)
        probability = pos_mass / (pos_mass + neg_mass)
        observability = "top_logprobs_first_token_branch_mass"
    return {
        "protocol_id": BINARY_PROTOCOL_ID,
        "status": "valid",
        "valid": True,
        "raw_text": raw_text,
        "validation_errors": [],
        "prediction": label,
        "positive": label == "VUL",
        "probability": probability,
        "probability_observability": observability,
        "class_logprobs": {"VUL": positive_logprob, "NOVUL": negative_logprob},
        "first_token_candidates": candidates,
    }


def parse_anthropic_binary(choice: dict[str, Any]) -> dict[str, Any]:
    outcome = parse_binary(choice)
    return {**outcome, "protocol_id": BINARY_ANTHROPIC_PROTOCOL_ID}


__all__ = [
    "ANTHROPIC_STRUCTURED_SCHEMA",
    "BINARY_ANTHROPIC_PROTOCOL_ID",
    "BINARY_PROTOCOL_ID",
    "GPT_REASONING_CONTENT_STRATEGY",
    "RAW_ASSISTANT_CONTENT_STRATEGY",
    "STRUCTURED_PROTOCOL_ID",
    "STRUCTURED_SCHEMA",
    "OPENAI_STRUCTURED_SCHEMA",
    "assistant_content_strategy",
    "extract_assistant_content",
    "parse_binary",
    "parse_anthropic_binary",
    "validate_structured",
]
