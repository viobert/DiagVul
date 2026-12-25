from __future__ import annotations

import hashlib
import json
import math
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal, TypeAlias


JSONScalar: TypeAlias = None | bool | int | float | str
JSONValue: TypeAlias = JSONScalar | list["JSONValue"] | dict[str, "JSONValue"]
JSONObject: TypeAlias = dict[str, JSONValue]

OutcomeStatus: TypeAlias = Literal["valid", "invalid_prediction"]
StructuredOutputKind: TypeAlias = Literal["none", "choice", "json_schema"]
ReasoningMode: TypeAlias = Literal["forbidden", "optional"]
ValidationPathItem: TypeAlias = str | int


def _require_json_value(value: object, location: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{location} must not contain non-finite numbers")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _require_json_value(item, f"{location}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{location} JSON object keys must be strings")
            _require_json_value(item, f"{location}.{key}")
        return
    raise TypeError(f"{location} contains a non-JSON value: {type(value).__name__}")


def canonical_json_sha256(value: JSONValue) -> str:
    """Hash a JSON value using the repository's deterministic JSON encoding."""

    _require_json_value(value, "value")
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class ProtocolCapabilities:
    """Semantic outputs that an evaluation profile may require.

    A hard decision is deliberately distinct from a probability.  In
    particular, a JSON label must not be presented to AP or calibration metrics
    as though it were a model probability.
    """

    hard_classification: bool
    probability_scoring: bool
    localization: bool

    def __post_init__(self) -> None:
        for field_name in (
            "hard_classification",
            "probability_scoring",
            "localization",
        ):
            if type(getattr(self, field_name)) is not bool:
                raise TypeError(f"{field_name} must be a boolean")

    def to_dict(self) -> JSONObject:
        return {
            "hard_classification": self.hard_classification,
            "probability_scoring": self.probability_scoring,
            "localization": self.localization,
        }


@dataclass(frozen=True, slots=True)
class ServerRequirements:
    """Server features required by one output protocol."""

    structured_output_kind: StructuredOutputKind
    structured_outputs_backend: str | None
    requires_logprobs: bool
    requires_return_token_ids: bool
    requires_tokenizer_eos_identity: bool
    reasoning_mode: ReasoningMode = "forbidden"
    structured_outputs_enable_in_reasoning: bool | None = None

    def __post_init__(self) -> None:
        if self.structured_output_kind not in {"none", "choice", "json_schema"}:
            raise ValueError(
                "structured_output_kind must be none, choice, or json_schema"
            )
        if self.structured_outputs_backend is not None and (
            not isinstance(self.structured_outputs_backend, str)
            or not self.structured_outputs_backend.strip()
            or self.structured_outputs_backend
            != self.structured_outputs_backend.strip()
        ):
            raise ValueError(
                "structured_outputs_backend must be None or a non-empty stripped string"
            )
        if (
            self.structured_output_kind == "none"
            and self.structured_outputs_backend is not None
        ):
            raise ValueError(
                "structured_outputs_backend must be None when structured output "
                "is disabled"
            )
        if (
            self.structured_output_kind != "none"
            and self.structured_outputs_backend is None
        ):
            raise ValueError(
                "structured_outputs_backend is required when structured output "
                "is enabled"
            )
        for field_name in (
            "requires_logprobs",
            "requires_return_token_ids",
            "requires_tokenizer_eos_identity",
        ):
            if type(getattr(self, field_name)) is not bool:
                raise TypeError(f"{field_name} must be a boolean")
        if self.requires_tokenizer_eos_identity and not self.requires_return_token_ids:
            raise ValueError("tokenizer EOS identity requires returned token IDs")
        if self.reasoning_mode not in {"forbidden", "optional"}:
            raise ValueError("reasoning_mode must be forbidden or optional")
        if self.structured_outputs_enable_in_reasoning is not None:
            if type(self.structured_outputs_enable_in_reasoning) is not bool:
                raise TypeError(
                    "structured_outputs_enable_in_reasoning must be boolean or None"
                )
            if self.structured_output_kind == "none":
                raise ValueError(
                    "structured_outputs_enable_in_reasoning requires structured output"
                )

    def to_dict(self) -> JSONObject:
        result: JSONObject = {
            "structured_output_kind": self.structured_output_kind,
            "structured_outputs_backend": self.structured_outputs_backend,
            "requires_logprobs": self.requires_logprobs,
            "requires_return_token_ids": self.requires_return_token_ids,
            "requires_tokenizer_eos_identity": (self.requires_tokenizer_eos_identity),
        }
        if self.reasoning_mode != "forbidden":
            result["reasoning_mode"] = self.reasoning_mode
        if self.structured_outputs_enable_in_reasoning is not None:
            result["structured_outputs_enable_in_reasoning"] = (
                self.structured_outputs_enable_in_reasoning
            )
        return result


@dataclass(frozen=True, slots=True)
class PredictionValidationError:
    """One decoded-output contract violation.

    ``OutputProtocol.parse`` always reports violations as structured data.  A
    serving strategy may subsequently promote errors for constraints that the
    server promised to enforce (for example, an xgrammar JSON Schema) to an
    infrastructure failure.  Paths follow JSON-array/object traversal from the
    model-output root.
    """

    code: str
    path: tuple[ValidationPathItem, ...]
    message: str

    def __post_init__(self) -> None:
        if not isinstance(self.code, str) or not self.code.strip():
            raise ValueError("validation error code must be a non-empty string")
        if not isinstance(self.message, str) or not self.message.strip():
            raise ValueError("validation error message must be a non-empty string")
        if not isinstance(self.path, tuple):
            raise TypeError("validation error path must be a tuple")
        if any(
            isinstance(item, bool) or not isinstance(item, (str, int))
            for item in self.path
        ):
            raise TypeError("validation error path items must be strings or integers")

    def to_dict(self) -> JSONObject:
        return {
            "code": self.code,
            "path": list(self.path),
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class StrategyOutcome:
    """Stable result boundary between inference strategies and artifact writers.

    ``parsed_output`` preserves the decoded JSON object. ``canonical_output`` is
    a semantic, deterministic representation suitable for scoring.  Invalid
    model output is data: it carries validation errors and no canonical output.
    Configuration mistakes and programmer errors are raised before constructing
    an outcome.
    """

    protocol_id: str
    status: OutcomeStatus
    raw_text: str
    parsed_output: JSONObject | None
    canonical_output: JSONObject | None
    validation_errors: tuple[PredictionValidationError, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.protocol_id, str) or not self.protocol_id.strip():
            raise ValueError("protocol_id must be a non-empty string")
        if self.protocol_id != self.protocol_id.strip():
            raise ValueError("protocol_id must not contain surrounding whitespace")
        if self.status not in {"valid", "invalid_prediction"}:
            raise ValueError("unsupported strategy outcome status")
        if not isinstance(self.raw_text, str):
            raise TypeError("raw_text must be a string")
        if not isinstance(self.validation_errors, tuple) or any(
            not isinstance(error, PredictionValidationError)
            for error in self.validation_errors
        ):
            raise TypeError(
                "validation_errors must be a tuple of PredictionValidationError"
            )
        for field_name in ("parsed_output", "canonical_output"):
            value = getattr(self, field_name)
            if value is not None:
                if not isinstance(value, dict):
                    raise TypeError(f"{field_name} must be a JSON object or None")
                _require_json_value(value, field_name)
        if self.status == "valid":
            if self.parsed_output is None or self.canonical_output is None:
                raise ValueError("valid outcomes require parsed and canonical output")
            if self.validation_errors:
                raise ValueError("valid outcomes cannot contain validation errors")
        else:
            if self.canonical_output is not None:
                raise ValueError("invalid predictions cannot have canonical output")
            if not self.validation_errors:
                raise ValueError("invalid predictions require validation errors")

    @property
    def valid(self) -> bool:
        return self.status == "valid"

    def to_dict(self) -> JSONObject:
        """Return a detached object accepted by ``json.dumps(..., allow_nan=False)``."""

        return {
            "protocol_id": self.protocol_id,
            "status": self.status,
            "valid": self.valid,
            "raw_text": self.raw_text,
            "parsed_output": deepcopy(self.parsed_output),
            "canonical_output": deepcopy(self.canonical_output),
            "validation_errors": [error.to_dict() for error in self.validation_errors],
        }


class OutputProtocol(ABC):
    """Closed-registry output contract implemented by concrete protocols."""

    protocol_id: str
    capabilities: ProtocolCapabilities
    server_requirements: ServerRequirements

    @abstractmethod
    def request_fields(self) -> JSONObject:
        """Return the protocol-specific fragment for a chat-completion request."""

    @abstractmethod
    def parse(self, raw_text: str, *, line_count: int) -> StrategyOutcome:
        """Validate model output for a sample with ``line_count`` code lines."""

    def json_schema(self) -> JSONObject | None:
        return None

    def is_server_constraint_error(
        self,
        error: PredictionValidationError,
    ) -> bool:
        """Whether ``error`` violates a constraint enforced by the server.

        The default is deliberately conservative for unconstrained protocols:
        their validation errors remain model predictions.  Structured-output
        protocols override this method next to their schema and validator so
        the transport/strategy layer does not duplicate protocol-specific
        error-code knowledge.
        """

        if not isinstance(error, PredictionValidationError):
            raise TypeError("error must be a PredictionValidationError")
        return False

    def server_constraint_errors(
        self,
        outcome: StrategyOutcome,
    ) -> tuple[PredictionValidationError, ...]:
        """Return violations impossible under this protocol's server contract."""

        if not isinstance(outcome, StrategyOutcome):
            raise TypeError("outcome must be a StrategyOutcome")
        if outcome.protocol_id != self.protocol_id:
            raise ValueError(
                "outcome protocol_id does not match the receiving output protocol"
            )
        return tuple(
            error
            for error in outcome.validation_errors
            if self.is_server_constraint_error(error)
        )

    @property
    def schema_sha256(self) -> str | None:
        schema = self.json_schema()
        return None if schema is None else canonical_json_sha256(schema)
