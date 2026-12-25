from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

from .base import (
    JSONObject,
    JSONValue,
    OutputProtocol,
    PredictionValidationError,
    ProtocolCapabilities,
    ServerRequirements,
    StrategyOutcome,
    ValidationPathItem,
)


LOCALIZATION_JSON_PROTOCOL_ID = "diagvul.localization_json.v1"

VULNERABLE = "VULNERABLE"
NON_VULNERABLE = "NON_VULNERABLE"
LOCALIZED = "LOCALIZED"
UNABLE_TO_LOCALIZE = "UNABLE_TO_LOCALIZE"
NOT_APPLICABLE = "NOT_APPLICABLE"

LINE_ROLES = frozenset({"root_cause", "sink", "context"})
ROOT_KEYS = frozenset({"decision", "localization_status", "issues"})
ISSUE_KEYS = frozenset({"line_roles"})
LINE_ROLE_KEYS = frozenset({"line", "role"})

# These validation codes correspond exactly to constraints encoded in
# ``_localization_json_schema`` and therefore promised by xgrammar.  Dynamic
# source-dependent and cross-item semantic rules intentionally stay out of
# this set; they are legitimate (but invalid) model predictions.
SERVER_ENFORCED_VALIDATION_CODES = frozenset(
    {
        "duplicate_json_key",
        "invalid_json",
        "top_level_not_object",
        "missing_fields",
        "unexpected_fields",
        "invalid_type",
        "invalid_enum",
        "invalid_combination",
        "empty_line_roles",
        "line_below_minimum",
    }
)


def _localization_json_schema() -> JSONObject:
    """Return the static, strict schema submitted to vLLM/xgrammar.

    The runtime parser additionally enforces rules that depend on source-code
    length and rules (such as at least one root cause per issue) that are clearer
    and more portable outside a provider-specific JSON-Schema subset.
    """

    line_role_schema: JSONObject = {
        "type": "object",
        "additionalProperties": False,
        "required": ["line", "role"],
        "properties": {
            "line": {"type": "integer", "minimum": 1},
            "role": {
                "type": "string",
                "enum": ["root_cause", "sink", "context"],
            },
        },
    }
    issue_schema: JSONObject = {
        "type": "object",
        "additionalProperties": False,
        "required": ["line_roles"],
        "properties": {
            "line_roles": {
                "type": "array",
                "minItems": 1,
                "items": line_role_schema,
            }
        },
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "DiagVul vulnerability detection and causal-line localization v1",
        "type": "object",
        "additionalProperties": False,
        "required": ["decision", "localization_status", "issues"],
        "properties": {
            "decision": {
                "type": "string",
                "enum": [VULNERABLE, NON_VULNERABLE],
            },
            "localization_status": {
                "type": "string",
                "enum": [LOCALIZED, UNABLE_TO_LOCALIZE, NOT_APPLICABLE],
            },
            "issues": {
                "type": "array",
                "items": issue_schema,
            },
        },
        "oneOf": [
            {
                "properties": {
                    "decision": {"const": NON_VULNERABLE},
                    "localization_status": {"const": NOT_APPLICABLE},
                    "issues": {"maxItems": 0},
                },
                "required": ["decision", "localization_status", "issues"],
            },
            {
                "properties": {
                    "decision": {"const": VULNERABLE},
                    "localization_status": {"const": UNABLE_TO_LOCALIZE},
                    "issues": {"maxItems": 0},
                },
                "required": ["decision", "localization_status", "issues"],
            },
            {
                "properties": {
                    "decision": {"const": VULNERABLE},
                    "localization_status": {"const": LOCALIZED},
                    "issues": {"minItems": 1},
                },
                "required": ["decision", "localization_status", "issues"],
            },
        ],
    }


class _DuplicateJsonKey(ValueError):
    pass


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise _DuplicateJsonKey(f"duplicate JSON object key {key!r}")
        value[key] = item
    return value


def _reject_non_finite_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON numeric constant {value!r}")


def _error(
    code: str,
    path: tuple[ValidationPathItem, ...],
    message: str,
) -> PredictionValidationError:
    return PredictionValidationError(code=code, path=path, message=message)


def _validate_exact_keys(
    value: dict[str, Any],
    expected: frozenset[str],
    path: tuple[ValidationPathItem, ...],
    errors: list[PredictionValidationError],
) -> bool:
    missing = sorted(expected - set(value))
    unexpected = sorted(set(value) - expected)
    if missing:
        errors.append(
            _error(
                "missing_fields",
                path,
                f"object is missing required fields: {missing}",
            )
        )
    if unexpected:
        errors.append(
            _error(
                "unexpected_fields",
                path,
                f"object contains unexpected fields: {unexpected}",
            )
        )
    return not missing and not unexpected


def _invalid_outcome(
    raw_text: str,
    *,
    parsed_output: JSONObject | None,
    errors: list[PredictionValidationError],
) -> StrategyOutcome:
    if not errors:
        raise ValueError("invalid outcome construction requires validation errors")
    return StrategyOutcome(
        protocol_id=LOCALIZATION_JSON_PROTOCOL_ID,
        status="invalid_prediction",
        raw_text=raw_text,
        parsed_output=parsed_output,
        canonical_output=None,
        validation_errors=tuple(errors),
    )


class LocalizationJsonProtocol(OutputProtocol):
    """Strict JSON protocol for joint hard detection and causal localization."""

    protocol_id = LOCALIZATION_JSON_PROTOCOL_ID
    capabilities = ProtocolCapabilities(
        hard_classification=True,
        probability_scoring=False,
        localization=True,
    )
    server_requirements = ServerRequirements(
        structured_output_kind="json_schema",
        structured_outputs_backend="xgrammar",
        requires_logprobs=False,
        requires_return_token_ids=False,
        requires_tokenizer_eos_identity=False,
    )

    def json_schema(self) -> JSONObject:
        return deepcopy(_localization_json_schema())

    def request_fields(self) -> JSONObject:
        return {"structured_outputs": {"json": self.json_schema()}}

    def is_server_constraint_error(
        self,
        error: PredictionValidationError,
    ) -> bool:
        if not isinstance(error, PredictionValidationError):
            raise TypeError("error must be a PredictionValidationError")
        return error.code in SERVER_ENFORCED_VALIDATION_CODES

    def parse(self, raw_text: str, *, line_count: int) -> StrategyOutcome:
        if not isinstance(raw_text, str):
            raise TypeError("raw_text must be a string")
        if isinstance(line_count, bool) or not isinstance(line_count, int):
            raise TypeError("line_count must be an integer")
        if line_count < 1:
            raise ValueError("line_count must be at least 1")

        try:
            decoded = json.loads(
                raw_text,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_non_finite_constant,
            )
        except _DuplicateJsonKey as exc:
            return _invalid_outcome(
                raw_text,
                parsed_output=None,
                errors=[_error("duplicate_json_key", (), str(exc))],
            )
        except (json.JSONDecodeError, ValueError) as exc:
            return _invalid_outcome(
                raw_text,
                parsed_output=None,
                errors=[_error("invalid_json", (), str(exc))],
            )

        if not isinstance(decoded, dict):
            return _invalid_outcome(
                raw_text,
                parsed_output=None,
                errors=[
                    _error(
                        "top_level_not_object",
                        (),
                        "model output must be exactly one JSON object",
                    )
                ],
            )

        parsed_output: JSONObject = decoded
        errors: list[PredictionValidationError] = []
        if not _validate_exact_keys(decoded, ROOT_KEYS, (), errors):
            return _invalid_outcome(
                raw_text,
                parsed_output=parsed_output,
                errors=errors,
            )

        decision = decoded["decision"]
        localization_status = decoded["localization_status"]
        issues = decoded["issues"]

        if not isinstance(decision, str):
            errors.append(
                _error("invalid_type", ("decision",), "decision must be a string")
            )
        elif decision not in {VULNERABLE, NON_VULNERABLE}:
            errors.append(
                _error(
                    "invalid_enum",
                    ("decision",),
                    "decision must be VULNERABLE or NON_VULNERABLE",
                )
            )

        if not isinstance(localization_status, str):
            errors.append(
                _error(
                    "invalid_type",
                    ("localization_status",),
                    "localization_status must be a string",
                )
            )
        elif localization_status not in {
            LOCALIZED,
            UNABLE_TO_LOCALIZE,
            NOT_APPLICABLE,
        }:
            errors.append(
                _error(
                    "invalid_enum",
                    ("localization_status",),
                    "unsupported localization_status",
                )
            )

        if not isinstance(issues, list):
            errors.append(
                _error("invalid_type", ("issues",), "issues must be an array")
            )
            return _invalid_outcome(
                raw_text,
                parsed_output=parsed_output,
                errors=errors,
            )

        valid_combination = (
            (
                decision == NON_VULNERABLE
                and localization_status == NOT_APPLICABLE
                and not issues
            )
            or (
                decision == VULNERABLE
                and localization_status == UNABLE_TO_LOCALIZE
                and not issues
            )
            or (
                decision == VULNERABLE
                and localization_status == LOCALIZED
                and bool(issues)
            )
        )
        if (
            isinstance(decision, str)
            and isinstance(localization_status, str)
            and not valid_combination
        ):
            errors.append(
                _error(
                    "invalid_combination",
                    (),
                    "decision, localization_status, and issues do not form one "
                    "of the three legal protocol states",
                )
            )

        issue_signatures: set[tuple[tuple[int, str], ...]] = set()
        canonical_issue_signatures: list[tuple[tuple[int, str], ...]] = []
        for issue_index, issue in enumerate(issues):
            issue_path: tuple[ValidationPathItem, ...] = ("issues", issue_index)
            if not isinstance(issue, dict):
                errors.append(
                    _error("invalid_type", issue_path, "issue must be an object")
                )
                continue
            if not _validate_exact_keys(issue, ISSUE_KEYS, issue_path, errors):
                continue
            line_roles = issue["line_roles"]
            if not isinstance(line_roles, list):
                errors.append(
                    _error(
                        "invalid_type",
                        (*issue_path, "line_roles"),
                        "line_roles must be an array",
                    )
                )
                continue
            if not line_roles:
                errors.append(
                    _error(
                        "empty_line_roles",
                        (*issue_path, "line_roles"),
                        "a localized issue must contain at least one line role",
                    )
                )
                continue

            seen_lines: set[int] = set()
            valid_pairs: list[tuple[int, str]] = []
            has_valid_root_cause = False
            for role_index, line_role in enumerate(line_roles):
                role_path = (*issue_path, "line_roles", role_index)
                if not isinstance(line_role, dict):
                    errors.append(
                        _error(
                            "invalid_type",
                            role_path,
                            "line role must be an object",
                        )
                    )
                    continue
                if not _validate_exact_keys(
                    line_role, LINE_ROLE_KEYS, role_path, errors
                ):
                    continue
                line = line_role["line"]
                role = line_role["role"]
                line_is_valid = True
                if isinstance(line, bool) or not isinstance(line, int):
                    errors.append(
                        _error(
                            "invalid_type",
                            (*role_path, "line"),
                            "line must be an integer",
                        )
                    )
                    line_is_valid = False
                elif line < 1:
                    errors.append(
                        _error(
                            "line_below_minimum",
                            (*role_path, "line"),
                            "line must be at least 1",
                        )
                    )
                    line_is_valid = False
                elif line > line_count:
                    errors.append(
                        _error(
                            "line_out_of_range",
                            (*role_path, "line"),
                            f"line must be between 1 and {line_count}",
                        )
                    )
                    line_is_valid = False
                elif line in seen_lines:
                    errors.append(
                        _error(
                            "duplicate_line_in_issue",
                            (*role_path, "line"),
                            f"line {line} is repeated within one issue",
                        )
                    )
                    line_is_valid = False
                else:
                    seen_lines.add(line)

                role_is_valid = isinstance(role, str) and role in LINE_ROLES
                if not isinstance(role, str):
                    errors.append(
                        _error(
                            "invalid_type",
                            (*role_path, "role"),
                            "role must be a string",
                        )
                    )
                elif role not in LINE_ROLES:
                    errors.append(
                        _error(
                            "invalid_enum",
                            (*role_path, "role"),
                            "role must be root_cause, sink, or context",
                        )
                    )

                if line_is_valid and role_is_valid:
                    valid_pairs.append((line, role))
                    has_valid_root_cause = has_valid_root_cause or role == "root_cause"

            if not has_valid_root_cause:
                errors.append(
                    _error(
                        "missing_root_cause",
                        (*issue_path, "line_roles"),
                        "each localized issue must contain a valid root_cause line",
                    )
                )
            if len(valid_pairs) == len(line_roles):
                signature = tuple(sorted(valid_pairs))
                if signature in issue_signatures:
                    errors.append(
                        _error(
                            "duplicate_issue",
                            issue_path,
                            "issues must not repeat an identical set of line roles",
                        )
                    )
                else:
                    issue_signatures.add(signature)
                    canonical_issue_signatures.append(signature)

        if errors:
            return _invalid_outcome(
                raw_text,
                parsed_output=parsed_output,
                errors=errors,
            )

        canonical_issue_signatures.sort()
        canonical_issues: list[JSONValue] = []
        for signature in canonical_issue_signatures:
            canonical_line_roles: list[JSONValue] = [
                {"line": line, "role": role} for line, role in signature
            ]
            canonical_issues.append({"line_roles": canonical_line_roles})
        canonical_output: JSONObject = {
            "decision": decision,
            "localization_status": localization_status,
            "issues": canonical_issues,
        }
        return StrategyOutcome(
            protocol_id=self.protocol_id,
            status="valid",
            raw_text=raw_text,
            parsed_output=parsed_output,
            canonical_output=canonical_output,
            validation_errors=(),
        )
