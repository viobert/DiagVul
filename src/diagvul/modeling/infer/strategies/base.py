from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Any

from diagvul.modeling.infer.protocols import (
    JSONObject,
    JSONValue,
    OutputProtocol,
    PredictionValidationError,
    ProtocolCapabilities,
    ServerRequirements,
    StrategyOutcome,
)


class StrategyConfigurationError(ValueError):
    """A task, tokenizer, or request is incompatible with a strategy."""


class InfrastructureResponseError(RuntimeError):
    """The serving transport violated the response contract.

    This is deliberately separate from ``StrategyOutcome(status=
    "invalid_prediction")``.  An invalid prediction is well-formed transport
    data that fails the model-output protocol; a missing/malformed API field is
    an infrastructure failure and must not be counted as a model prediction.
    """


def _copy_json_object(value: Mapping[str, JSONValue], location: str) -> JSONObject:
    if not isinstance(value, Mapping):
        raise TypeError(f"{location} must be a mapping")
    copied = deepcopy(dict(value))

    def require_json(item: object, item_location: str) -> None:
        if item is None or isinstance(item, (bool, int, str)):
            return
        if isinstance(item, float):
            if not math.isfinite(item):
                raise TypeError(f"{item_location} must be finite")
            return
        if isinstance(item, list):
            for index, child in enumerate(item):
                require_json(child, f"{item_location}[{index}]")
            return
        if isinstance(item, dict):
            for key, child in item.items():
                if not isinstance(key, str):
                    raise TypeError(f"{item_location} keys must be strings")
                require_json(child, f"{item_location}.{key}")
            return
        raise TypeError(
            f"{item_location} contains a non-JSON value: {type(item).__name__}"
        )

    require_json(copied, location)
    return copied


def _require_identifier(value: str, location: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{location} must be a non-empty stripped string")
    return value


@dataclass(frozen=True, slots=True)
class ChatPreparationContext:
    """Chat-rendering facts frozen before a strategy is prepared.

    ``candidate_messages`` is one real, already-rendered sample.  Token-based
    strategies use it to resolve the exact assistant continuation produced by
    the tokenizer's official chat template.  The value is a canary only: no
    sample data is retained in result artifacts by this object.
    """

    candidate_messages: tuple[JSONObject, ...]
    chat_template_kwargs: JSONObject
    effective_protocol_kind: str

    def __post_init__(self) -> None:
        _require_identifier(self.effective_protocol_kind, "effective_protocol_kind")
        if (
            not isinstance(self.candidate_messages, tuple)
            or not self.candidate_messages
        ):
            raise ValueError("candidate_messages must be a non-empty tuple")
        normalized_messages: list[JSONObject] = []
        for index, message in enumerate(self.candidate_messages):
            copied = _copy_json_object(message, f"candidate_messages[{index}]")
            if set(copied) != {"role", "content"}:
                raise ValueError(
                    f"candidate_messages[{index}] must contain exactly role and content"
                )
            if any(
                not isinstance(copied[field], str) or not copied[field]
                for field in ("role", "content")
            ):
                raise ValueError(
                    f"candidate_messages[{index}] role/content must be non-empty strings"
                )
            normalized_messages.append(copied)
        object.__setattr__(self, "candidate_messages", tuple(normalized_messages))
        object.__setattr__(
            self,
            "chat_template_kwargs",
            _copy_json_object(self.chat_template_kwargs, "chat_template_kwargs"),
        )


@dataclass(frozen=True, slots=True)
class StrategyRequest:
    """One independently schedulable request in a sample-level plan."""

    request_key: str
    body: JSONObject

    def __post_init__(self) -> None:
        _require_identifier(self.request_key, "request_key")
        object.__setattr__(self, "body", _copy_json_object(self.body, "request body"))


@dataclass(frozen=True, slots=True)
class RequestPlan:
    """All requests needed to score one sample.

    The current transport executes members sequentially, so a future two-branch
    teacher-forcing strategy remains within the configured worker concurrency.
    If a runner later parallelizes members, it must acquire its global request
    semaphore for each member rather than once for the complete plan.
    """

    strategy_id: str
    requests: tuple[StrategyRequest, ...]
    parse_context: JSONObject

    def __post_init__(self) -> None:
        _require_identifier(self.strategy_id, "strategy_id")
        if not isinstance(self.requests, tuple) or not self.requests:
            raise ValueError("a request plan must contain at least one request")
        if any(not isinstance(request, StrategyRequest) for request in self.requests):
            raise TypeError("requests must contain only StrategyRequest values")
        # Reconstruct the requests so a caller retaining a StrategyRequest cannot
        # mutate its JSON body after this plan has frozen the sample protocol.
        normalized_requests = tuple(
            StrategyRequest(request.request_key, request.body)
            for request in self.requests
        )
        object.__setattr__(self, "requests", normalized_requests)
        keys = [request.request_key for request in normalized_requests]
        if len(set(keys)) != len(keys):
            raise ValueError("request keys must be unique within a sample plan")
        object.__setattr__(
            self,
            "parse_context",
            _copy_json_object(self.parse_context, "parse_context"),
        )


@dataclass(frozen=True, slots=True)
class StrategyResponse:
    """Transport payload correlated to one request in a plan."""

    request_key: str
    payload: JSONObject

    def __post_init__(self) -> None:
        _require_identifier(self.request_key, "request_key")
        object.__setattr__(self, "payload", _copy_json_object(self.payload, "payload"))


def correlate_responses(
    plan: RequestPlan,
    responses: Sequence[StrategyResponse],
) -> dict[str, JSONObject]:
    """Fail fast unless every planned request has exactly one response."""

    if isinstance(responses, (str, bytes)) or not isinstance(responses, Sequence):
        raise TypeError("responses must be a sequence")
    by_key: dict[str, JSONObject] = {}
    for response in responses:
        if not isinstance(response, StrategyResponse):
            raise TypeError("responses must contain only StrategyResponse values")
        if response.request_key in by_key:
            raise InfrastructureResponseError(
                f"duplicate response for request key {response.request_key!r}"
            )
        by_key[response.request_key] = deepcopy(response.payload)
    expected = {request.request_key for request in plan.requests}
    actual = set(by_key)
    if actual != expected:
        raise InfrastructureResponseError(
            "response/request correlation mismatch: "
            f"missing={sorted(expected - actual)!r}, "
            f"unexpected={sorted(actual - expected)!r}"
        )
    return by_key


@dataclass(frozen=True, slots=True)
class StrategyResult:
    """Canonical sample-level result independent of JSONL artifact versions."""

    strategy_id: str
    outcome: StrategyOutcome
    scores: JSONObject
    audit: JSONObject

    def __post_init__(self) -> None:
        _require_identifier(self.strategy_id, "strategy_id")
        if not isinstance(self.outcome, StrategyOutcome):
            raise TypeError("outcome must be a StrategyOutcome")
        object.__setattr__(self, "scores", _copy_json_object(self.scores, "scores"))
        object.__setattr__(self, "audit", _copy_json_object(self.audit, "audit"))

    def to_dict(self) -> JSONObject:
        return {
            "strategy_id": self.strategy_id,
            "outcome": self.outcome.to_dict(),
            "scores": deepcopy(self.scores),
            "audit": deepcopy(self.audit),
        }


class PreparedStrategy(ABC):
    """Tokenizer-bound sample scorer detached from caller-owned inputs."""

    strategy_id: str
    output_protocol: OutputProtocol

    @property
    @abstractmethod
    def capabilities(self) -> ProtocolCapabilities:
        """Semantic outputs made available by this prepared strategy."""

    @property
    @abstractmethod
    def server_requirements(self) -> ServerRequirements:
        """Serving features required to execute this prepared strategy."""

    @abstractmethod
    def build_request(
        self,
        base_request: Mapping[str, JSONValue],
        messages: Sequence[Mapping[str, JSONValue]],
        *,
        sample_context: Mapping[str, JSONValue],
    ) -> RequestPlan:
        """Build one sample-level request plan without mutating caller data."""

    @abstractmethod
    def parse_response(
        self,
        plan: RequestPlan,
        responses: Sequence[StrategyResponse],
    ) -> StrategyResult:
        """Combine all responses into exactly one semantic sample result."""


class ScoringStrategy(ABC):
    """Closed-registry strategy definition, prepared once per model/task."""

    strategy_id: str

    @property
    @abstractmethod
    def capabilities(self) -> ProtocolCapabilities:
        """Semantic outputs made available by this strategy."""

    @property
    @abstractmethod
    def server_requirements(self) -> ServerRequirements:
        """Serving features required by this strategy."""

    @abstractmethod
    def prepare(
        self,
        *,
        tokenizer: Any,
        task: Any,
        chat_context: ChatPreparationContext,
    ) -> PreparedStrategy:
        """Validate configuration and freeze tokenizer-dependent state."""


@dataclass(frozen=True, slots=True)
class ProtocolGenerationSettings:
    """Validated generation settings owned by a protocol-generation strategy."""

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

    def __post_init__(self) -> None:
        integer_minima = {
            "n": 1,
            "top_k": 0,
            "max_tokens": 1,
            "min_tokens": 0,
            "top_logprobs": 0,
        }
        for name, integer_minimum in integer_minima.items():
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < integer_minimum
            ):
                raise StrategyConfigurationError(
                    f"task.generation.{name} must be an integer >= {integer_minimum}"
                )
        numeric_ranges = {
            "temperature": (0.0, None, True),
            "top_p": (0.0, 1.0, False),
            "min_p": (0.0, 1.0, True),
            "presence_penalty": (-2.0, 2.0, True),
            "frequency_penalty": (-2.0, 2.0, True),
            "repetition_penalty": (0.0, 2.0, False),
        }
        for name, (
            numeric_minimum,
            numeric_maximum,
            minimum_inclusive,
        ) in numeric_ranges.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise StrategyConfigurationError(
                    f"task.generation.{name} must be numeric"
                )
            numeric = float(value)
            if not math.isfinite(numeric):
                raise StrategyConfigurationError(
                    f"task.generation.{name} must be finite"
                )
            below_minimum = (
                numeric < numeric_minimum
                if minimum_inclusive
                else numeric <= numeric_minimum
            )
            if below_minimum or (
                numeric_maximum is not None and numeric > numeric_maximum
            ):
                lower = "[" if minimum_inclusive else "("
                upper = "+inf)" if numeric_maximum is None else f"{numeric_maximum}]"
                raise StrategyConfigurationError(
                    f"task.generation.{name} must be in "
                    f"{lower}{numeric_minimum}, {upper}"
                )
            object.__setattr__(self, name, numeric)
        if type(self.logprobs) is not bool:
            raise StrategyConfigurationError(
                "task.generation.logprobs must be a boolean"
            )
        if self.n != 1:
            raise StrategyConfigurationError(
                "protocol generation requires task.generation.n=1"
            )
        if self.min_tokens > self.max_tokens:
            raise StrategyConfigurationError(
                "task.generation.min_tokens must not exceed max_tokens"
            )
        if self.logprobs and self.top_logprobs < 1:
            raise StrategyConfigurationError(
                "task.generation.top_logprobs must be >= 1 when logprobs is true"
            )
        if not self.logprobs and self.top_logprobs != 0:
            raise StrategyConfigurationError(
                "task.generation.top_logprobs must be 0 when logprobs is false"
            )

    def request_fields(self) -> JSONObject:
        return {
            "n": self.n,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "repetition_penalty": self.repetition_penalty,
            "max_tokens": self.max_tokens,
            "min_tokens": self.min_tokens,
            "logprobs": self.logprobs,
            "top_logprobs": self.top_logprobs,
        }


def _read_protocol_generation(task: Any) -> ProtocolGenerationSettings:
    try:
        source = task.generation
    except AttributeError as exc:
        raise StrategyConfigurationError("task is missing 'generation'") from exc

    values: dict[str, Any] = {}
    for name in (
        "n",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "max_tokens",
        "min_tokens",
        "logprobs",
        "top_logprobs",
    ):
        try:
            values[name] = getattr(source, name)
        except AttributeError as exc:
            raise StrategyConfigurationError(
                f"task.generation is missing {name!r}"
            ) from exc
    return ProtocolGenerationSettings(**values)


@dataclass(frozen=True, slots=True)
class _PreparedProtocolGenerationStrategy(PreparedStrategy):
    """One-request generation adapter for a registered output protocol."""

    strategy_id: str
    output_protocol: OutputProtocol
    chat_context: ChatPreparationContext
    generation: ProtocolGenerationSettings
    generation_length_is_invalid_prediction: bool

    @property
    def capabilities(self) -> ProtocolCapabilities:
        return self.output_protocol.capabilities

    @property
    def server_requirements(self) -> ServerRequirements:
        return self.output_protocol.server_requirements

    def build_request(
        self,
        base_request: Mapping[str, JSONValue],
        messages: Sequence[Mapping[str, JSONValue]],
        *,
        sample_context: Mapping[str, JSONValue],
    ) -> RequestPlan:
        body = _copy_json_object(base_request, "base_request")
        reserved = {
            "messages",
            "chat_template_kwargs",
            *self.generation.request_fields(),
            "return_token_ids",
            *self.output_protocol.request_fields(),
        }
        collisions = sorted(reserved & set(body))
        if collisions:
            raise StrategyConfigurationError(
                f"base_request contains strategy-owned fields: {collisions!r}"
            )
        model = body.get("model")
        if not isinstance(model, str) or not model:
            raise StrategyConfigurationError(
                "base_request.model must be a non-empty string"
            )
        normalized_messages = tuple(
            _copy_json_object(message, f"messages[{index}]")
            for index, message in enumerate(messages)
        )
        if not normalized_messages:
            raise StrategyConfigurationError("messages must not be empty")
        body["messages"] = list(normalized_messages)
        body.update(self.generation.request_fields())
        body.update(self.output_protocol.request_fields())
        body["return_token_ids"] = self.server_requirements.requires_return_token_ids
        if self.chat_context.effective_protocol_kind == "official_chat_template":
            if "chat_template_kwargs" in body:
                raise StrategyConfigurationError(
                    "base_request must not set chat_template_kwargs"
                )
            # Preserve the frozen transport contract exactly: official-template
            # requests carry this field even when the configured object is empty.
            body["chat_template_kwargs"] = deepcopy(
                self.chat_context.chat_template_kwargs
            )
        elif (
            self.chat_context.effective_protocol_kind != "backend_native_chat_protocol"
        ):
            raise StrategyConfigurationError(
                "unsupported effective chat protocol kind: "
                f"{self.chat_context.effective_protocol_kind!r}"
            )
        context = _copy_json_object(sample_context, "sample_context")
        line_count = context.get("line_count")
        if isinstance(line_count, bool) or not isinstance(line_count, int):
            raise StrategyConfigurationError(
                "sample_context.line_count must be an integer"
            )
        if line_count < 1:
            raise StrategyConfigurationError(
                "sample_context.line_count must be at least 1"
            )
        expected_prompt_tokens = context.get("expected_prompt_tokens")
        if (
            isinstance(expected_prompt_tokens, bool)
            or not isinstance(expected_prompt_tokens, int)
            or expected_prompt_tokens < 0
        ):
            raise StrategyConfigurationError(
                "sample_context.expected_prompt_tokens must be a non-negative integer"
            )
        return RequestPlan(
            strategy_id=self.strategy_id,
            requests=(StrategyRequest(request_key="generate", body=body),),
            parse_context={
                "line_count": line_count,
                "expected_prompt_tokens": expected_prompt_tokens,
            },
        )

    def parse_response(
        self,
        plan: RequestPlan,
        responses: Sequence[StrategyResponse],
    ) -> StrategyResult:
        if plan.strategy_id != self.strategy_id:
            raise StrategyConfigurationError(
                "request plan was built by a different strategy"
            )
        payload = correlate_responses(plan, responses)["generate"]
        choices = payload.get("choices")
        if (
            not isinstance(choices, list)
            or len(choices) != 1
            or not isinstance(choices[0], dict)
        ):
            raise InfrastructureResponseError(
                "response.choices must contain exactly one object"
            )
        message = choices[0].get("message")
        raw_text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(raw_text, str):
            raise InfrastructureResponseError(
                "response choice message.content must be a string"
            )
        line_count = plan.parse_context.get("line_count")
        if isinstance(line_count, bool) or not isinstance(line_count, int):
            raise StrategyConfigurationError(
                "request plan is missing its validated line_count"
            )
        raw_finish_reason = choices[0].get("finish_reason")
        length_limited = (
            self.generation_length_is_invalid_prediction
            and raw_finish_reason == "length"
        )
        if length_limited:
            outcome = StrategyOutcome(
                protocol_id=self.output_protocol.protocol_id,
                status="invalid_prediction",
                raw_text=raw_text,
                parsed_output=None,
                canonical_output=None,
                validation_errors=(
                    PredictionValidationError(
                        code="generation_length_limit",
                        path=(),
                        message=(
                            "generation reached max_tokens before producing a "
                            "complete contract-valid JSON object"
                        ),
                    ),
                ),
            )
        else:
            outcome = self.output_protocol.parse(raw_text, line_count=line_count)
            constraint_errors = self.output_protocol.server_constraint_errors(outcome)
            if constraint_errors:
                codes = sorted({error.code for error in constraint_errors})
                raise InfrastructureResponseError(
                    "structured response violated server-enforced output constraints: "
                    f"validation_codes={codes!r}"
                )
        finish_reason = raw_finish_reason
        if not isinstance(finish_reason, str) or not finish_reason:
            raise InfrastructureResponseError(
                "response choice.finish_reason must be a non-empty string"
            )
        if finish_reason != "stop" and not length_limited:
            raise InfrastructureResponseError(
                "structured generation must finish with reason='stop', "
                f"got {finish_reason!r}"
            )
        response_identity: dict[str, str] = {}
        for field in ("id", "model", "system_fingerprint"):
            value = payload.get(field)
            if not isinstance(value, str) or not value:
                raise InfrastructureResponseError(
                    f"response.{field} must be a non-empty string"
                )
            response_identity[field] = value
        raw_usage = payload.get("usage")
        if not isinstance(raw_usage, dict):
            raise InfrastructureResponseError("response.usage must be an object")
        usage_values: dict[str, int] = {}
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = raw_usage.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise InfrastructureResponseError(
                    f"response.usage.{field} must be a non-negative integer"
                )
            usage_values[field] = value
        prompt_tokens = usage_values["prompt_tokens"]
        completion_tokens = usage_values["completion_tokens"]
        total_tokens = usage_values["total_tokens"]
        if total_tokens != prompt_tokens + completion_tokens:
            raise InfrastructureResponseError(
                "response token usage totals are inconsistent"
            )
        expected_prompt_tokens = plan.parse_context.get("expected_prompt_tokens")
        if (
            isinstance(expected_prompt_tokens, bool)
            or not isinstance(expected_prompt_tokens, int)
            or expected_prompt_tokens < 0
        ):
            raise StrategyConfigurationError(
                "request plan contains an invalid expected_prompt_tokens"
            )
        if prompt_tokens != expected_prompt_tokens:
            raise InfrastructureResponseError(
                "prompt token count differs between local chat rendering and server: "
                f"local={expected_prompt_tokens}, server={prompt_tokens}"
            )
        usage: JSONObject = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }
        audit: JSONObject = {
            "request_count": len(plan.requests),
            "finish_reason": finish_reason,
            "response_id": response_identity["id"],
            "response_model": response_identity["model"],
            "system_fingerprint": response_identity["system_fingerprint"],
            "usage": usage,
        }
        return StrategyResult(
            strategy_id=self.strategy_id,
            outcome=outcome,
            scores={},
            audit=audit,
        )


@dataclass(frozen=True, slots=True)
class ProtocolGenerationStrategy(ScoringStrategy):
    """Compose an output protocol with ordinary one-request generation."""

    strategy_id: str
    output_protocol: OutputProtocol
    generation_length_is_invalid_prediction: bool = False

    def __post_init__(self) -> None:
        _require_identifier(self.strategy_id, "strategy_id")
        if not isinstance(self.output_protocol, OutputProtocol):
            raise TypeError("output_protocol must be an OutputProtocol")
        if type(self.generation_length_is_invalid_prediction) is not bool:
            raise TypeError(
                "generation_length_is_invalid_prediction must be a boolean"
            )

    @property
    def capabilities(self) -> ProtocolCapabilities:
        return self.output_protocol.capabilities

    @property
    def server_requirements(self) -> ServerRequirements:
        return self.output_protocol.server_requirements

    def prepare(
        self,
        *,
        tokenizer: Any,
        task: Any,
        chat_context: ChatPreparationContext,
    ) -> PreparedStrategy:
        # The generic protocol does not inspect tokenizer-specific continuation
        # boundaries, but it does freeze every generation field at preparation.
        del tokenizer
        if not isinstance(chat_context, ChatPreparationContext):
            raise TypeError("chat_context must be a ChatPreparationContext")
        generation = _read_protocol_generation(task)
        requirements = self.output_protocol.server_requirements
        if generation.logprobs != requirements.requires_logprobs:
            raise StrategyConfigurationError(
                "task.generation.logprobs must match "
                "output_protocol.server_requirements.requires_logprobs"
            )
        if requirements.requires_tokenizer_eos_identity:
            raise StrategyConfigurationError(
                "generic protocol generation cannot validate tokenizer EOS identity"
            )
        return _PreparedProtocolGenerationStrategy(
            strategy_id=self.strategy_id,
            output_protocol=self.output_protocol,
            chat_context=chat_context,
            generation=generation,
            generation_length_is_invalid_prediction=(
                self.generation_length_is_invalid_prediction
            ),
        )
