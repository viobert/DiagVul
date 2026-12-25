from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

from diagvul.modeling.infer.prompts import PromptLock
from diagvul.modeling.infer.protocols import JSONObject, JSONValue, PredictionValidationError
from diagvul.modeling.infer.strategies import RequestPlan, StrategyResult
from diagvul.modeling.infer.transport import PlanExecution


ProtocolRoundName = Literal["initial", "corrective_retry"]


def _copy_messages(
    messages: Sequence[Mapping[str, JSONValue]],
) -> tuple[JSONObject, ...]:
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        raise TypeError("messages must be a sequence")
    if not messages:
        raise ValueError("messages must not be empty")
    copied: list[JSONObject] = []
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise TypeError(f"messages[{index}] must be a mapping")
        value = deepcopy(dict(message))
        if set(value) != {"role", "content"}:
            raise ValueError(
                f"messages[{index}] must contain exactly role and content"
            )
        role = value["role"]
        content = value["content"]
        if not isinstance(role, str) or not role:
            raise ValueError(
                f"messages[{index}].role must be a non-empty string"
            )
        if not isinstance(content, str):
            raise TypeError(f"messages[{index}].content must be a string")
        if not content and role != "assistant":
            raise ValueError(
                f"messages[{index}].content must not be empty for role={role!r}"
            )
        copied.append(value)
    return tuple(copied)


def _template_token_ids(value: Any) -> tuple[int, ...]:
    if isinstance(value, Mapping):
        if "input_ids" not in value:
            raise ValueError("chat template result is missing input_ids")
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, list) or any(
        isinstance(item, bool) or not isinstance(item, int) for item in value
    ):
        raise TypeError("chat template tokenization must return one flat integer list")
    return tuple(value)


def _apply_chat_template_ids(
    tokenizer: Any,
    messages: Sequence[Mapping[str, JSONValue]],
    *,
    chat_template_kwargs: Mapping[str, JSONValue],
) -> tuple[int, ...]:
    normalized = [dict(message) for message in _copy_messages(messages)]
    result = tokenizer.apply_chat_template(
        normalized,
        tokenize=True,
        add_generation_prompt=True,
        continue_final_message=False,
        **deepcopy(dict(chat_template_kwargs)),
    )
    return _template_token_ids(result)


def validation_errors_json(
    errors: Sequence[PredictionValidationError],
) -> str:
    if isinstance(errors, (str, bytes)) or not isinstance(errors, Sequence):
        raise TypeError("validation errors must be a sequence")
    if not errors:
        raise ValueError("validation errors must not be empty")
    if any(not isinstance(error, PredictionValidationError) for error in errors):
        raise TypeError(
            "validation errors must contain PredictionValidationError values"
        )
    return json.dumps(
        [error.to_dict() for error in errors],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


@dataclass(frozen=True, slots=True)
class ProtocolAttemptTrace:
    round_name: ProtocolRoundName
    messages: tuple[JSONObject, ...]
    expected_prompt_tokens: int
    plan: RequestPlan
    execution: PlanExecution
    result: StrategyResult

    def __post_init__(self) -> None:
        if self.round_name not in {"initial", "corrective_retry"}:
            raise ValueError(f"unsupported protocol round: {self.round_name!r}")
        object.__setattr__(self, "messages", _copy_messages(self.messages))
        if (
            isinstance(self.expected_prompt_tokens, bool)
            or not isinstance(self.expected_prompt_tokens, int)
            or self.expected_prompt_tokens < 1
        ):
            raise ValueError("expected_prompt_tokens must be a positive integer")
        if not isinstance(self.plan, RequestPlan):
            raise TypeError("plan must be a RequestPlan")
        if not isinstance(self.execution, PlanExecution):
            raise TypeError("execution must be a PlanExecution")
        if not isinstance(self.result, StrategyResult):
            raise TypeError("result must be a StrategyResult")
        if self.plan.strategy_id != self.result.strategy_id:
            raise ValueError("plan and result strategy IDs differ")

    @property
    def valid(self) -> bool:
        return self.result.outcome.valid


@dataclass(frozen=True, slots=True)
class ExecutionTrace:
    attempts: tuple[ProtocolAttemptTrace, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.attempts, tuple) or not self.attempts:
            raise ValueError("execution trace must contain at least one attempt")
        if any(
            not isinstance(attempt, ProtocolAttemptTrace)
            for attempt in self.attempts
        ):
            raise TypeError(
                "execution trace attempts must be ProtocolAttemptTrace values"
            )
        names = tuple(attempt.round_name for attempt in self.attempts)
        if names not in {("initial",), ("initial", "corrective_retry")}:
            raise ValueError(f"invalid protocol round sequence: {names!r}")

    @property
    def first(self) -> ProtocolAttemptTrace:
        return self.attempts[0]

    @property
    def final(self) -> ProtocolAttemptTrace:
        return self.attempts[-1]

    @property
    def correction_attempted(self) -> bool:
        return len(self.attempts) == 2

    @property
    def correction_succeeded(self) -> bool:
        return self.correction_attempted and self.final.valid

    @property
    def transport_attempts(self) -> int:
        return sum(attempt.execution.attempts for attempt in self.attempts)


class RecoveryPolicy(ABC):
    """Response-dependent model-turn policy, separate from HTTP retry."""

    @property
    @abstractmethod
    def max_corrections(self) -> int:
        ...

    @property
    @abstractmethod
    def cache_identity(self) -> JSONObject:
        """Return every policy input that can change preflight context sizing."""
        ...

    @abstractmethod
    def should_correct(self, trace: ExecutionTrace) -> bool:
        ...

    @abstractmethod
    def build_correction_messages(
        self,
        *,
        initial_messages: Sequence[Mapping[str, JSONValue]],
        trace: ExecutionTrace,
        line_count: int,
    ) -> tuple[tuple[JSONObject, ...], int]:
        ...

    @abstractmethod
    def preflight_required_context_tokens(
        self,
        *,
        initial_messages: Sequence[Mapping[str, JSONValue]],
        initial_prompt_tokens: int,
        line_count: int,
    ) -> int:
        ...


@dataclass(frozen=True, slots=True)
class NoRecoveryPolicy(RecoveryPolicy):
    generation_max_tokens: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.generation_max_tokens, bool)
            or not isinstance(self.generation_max_tokens, int)
            or self.generation_max_tokens < 1
        ):
            raise ValueError("generation_max_tokens must be a positive integer")

    @property
    def max_corrections(self) -> int:
        return 0

    @property
    def cache_identity(self) -> JSONObject:
        return {
            "schema_version": "diagvul.no-recovery-preflight.v1",
        }

    def should_correct(self, trace: ExecutionTrace) -> bool:
        if not isinstance(trace, ExecutionTrace):
            raise TypeError("trace must be an ExecutionTrace")
        return False

    def build_correction_messages(
        self,
        *,
        initial_messages: Sequence[Mapping[str, JSONValue]],
        trace: ExecutionTrace,
        line_count: int,
    ) -> tuple[tuple[JSONObject, ...], int]:
        del initial_messages, trace, line_count
        raise RuntimeError("recovery is disabled")

    def preflight_required_context_tokens(
        self,
        *,
        initial_messages: Sequence[Mapping[str, JSONValue]],
        initial_prompt_tokens: int,
        line_count: int,
    ) -> int:
        del initial_messages, line_count
        if (
            isinstance(initial_prompt_tokens, bool)
            or not isinstance(initial_prompt_tokens, int)
            or initial_prompt_tokens < 1
        ):
            raise ValueError("initial_prompt_tokens must be a positive integer")
        return initial_prompt_tokens + self.generation_max_tokens


@dataclass(frozen=True, slots=True)
class SingleCorrectionPolicy(RecoveryPolicy):
    correction_prompt: PromptLock
    tokenizer: Any
    chat_template_kwargs: JSONObject
    generation_max_tokens: int
    max_model_len: int
    max_issues: int
    max_lines_per_issue: int
    cwe_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.correction_prompt, PromptLock):
            raise TypeError("correction_prompt must be a PromptLock")
        if tuple(message.role for message in self.correction_prompt.messages) != (
            "user",
        ):
            raise ValueError("correction prompt must contain exactly one user message")
        if self.correction_prompt.binding.input_field != "validation_errors":
            raise ValueError(
                "correction prompt binding input_field must be validation_errors"
            )
        if self.correction_prompt.binding.transform != "raw":
            raise ValueError("correction prompt must use the raw transform")
        for name, minimum in (
            ("generation_max_tokens", 1),
            ("max_model_len", 2),
            ("max_issues", 1),
            ("max_lines_per_issue", 1),
            ("cwe_count", 1),
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.generation_max_tokens >= self.max_model_len:
            raise ValueError(
                "generation_max_tokens must be smaller than max_model_len"
            )
        object.__setattr__(
            self,
            "chat_template_kwargs",
            deepcopy(dict(self.chat_template_kwargs)),
        )

    @property
    def max_corrections(self) -> int:
        return 1

    @property
    def cache_identity(self) -> JSONObject:
        prompt = self.correction_prompt
        return {
            "schema_version": "diagvul.single-correction-preflight.v1",
            "correction_prompt": {
                "schema_version": prompt.schema_version,
                "name": prompt.name,
                "config_sha256": prompt.config_sha256,
                "identity_sha256": prompt.identity_sha256,
                "source_sha256": prompt.source_sha256,
                "binding": {
                    "placeholder": prompt.binding.placeholder,
                    "input_field": prompt.binding.input_field,
                    "transform": prompt.binding.transform,
                },
            },
            "chat_template_kwargs": deepcopy(self.chat_template_kwargs),
            "generation_max_tokens": self.generation_max_tokens,
            "max_model_len": self.max_model_len,
            "max_issues": self.max_issues,
            "max_lines_per_issue": self.max_lines_per_issue,
            "cwe_count": self.cwe_count,
            "max_protocol_corrections": self.max_corrections,
        }

    def should_correct(self, trace: ExecutionTrace) -> bool:
        if not isinstance(trace, ExecutionTrace):
            raise TypeError("trace must be an ExecutionTrace")
        return (
            len(trace.attempts) == 1
            and not trace.final.result.outcome.valid
        )

    def _correction_user_message(
        self,
        errors: Sequence[PredictionValidationError],
    ) -> JSONObject:
        rendered = self.correction_prompt.render(
            {"validation_errors": validation_errors_json(errors)}
        )
        if len(rendered.messages) != 1:
            raise RuntimeError("correction prompt rendered an unexpected message count")
        return dict(rendered.messages[0])

    def build_correction_messages(
        self,
        *,
        initial_messages: Sequence[Mapping[str, JSONValue]],
        trace: ExecutionTrace,
        line_count: int,
    ) -> tuple[tuple[JSONObject, ...], int]:
        del line_count
        if not self.should_correct(trace):
            raise ValueError("trace is not eligible for corrective retry")
        original = list(_copy_messages(initial_messages))
        original.append(
            {
                "role": "assistant",
                "content": trace.final.result.outcome.raw_text,
            }
        )
        original.append(
            self._correction_user_message(
                trace.final.result.outcome.validation_errors
            )
        )
        corrected = _copy_messages(original)
        prompt_tokens = len(
            _apply_chat_template_ids(
                self.tokenizer,
                corrected,
                chat_template_kwargs=self.chat_template_kwargs,
            )
        )
        if prompt_tokens + self.generation_max_tokens > self.max_model_len:
            raise RuntimeError(
                "corrective retry exceeds max_model_len despite preflight: "
                f"prompt_tokens={prompt_tokens}, "
                f"reserved_output_tokens={self.generation_max_tokens}, "
                f"max_model_len={self.max_model_len}"
            )
        return corrected, prompt_tokens

    def _maximum_feedback_errors(
        self,
        line_count: int,
    ) -> tuple[PredictionValidationError, ...]:
        if isinstance(line_count, bool) or not isinstance(line_count, int):
            raise TypeError("line_count must be an integer")
        if line_count < 1:
            raise ValueError("line_count must be at least 1")
        errors: list[PredictionValidationError] = []
        invalid_line = line_count + 1
        for issue_index in range(self.max_issues):
            for line_index in range(self.max_lines_per_issue):
                errors.append(
                    PredictionValidationError(
                        code="line_out_of_range",
                        path=("issues", issue_index, "lines", line_index),
                        message=(
                            f"line must be between 1 and {line_count}; "
                            f"got {invalid_line}"
                        ),
                    )
                )
            for cwe_index in range(self.cwe_count):
                errors.append(
                    PredictionValidationError(
                        code="duplicate_cwe",
                        path=("issues", issue_index, "cwe", cwe_index),
                        message="CWE identifiers must be distinct within an issue",
                    )
                )
        return tuple(errors)

    def preflight_required_context_tokens(
        self,
        *,
        initial_messages: Sequence[Mapping[str, JSONValue]],
        initial_prompt_tokens: int,
        line_count: int,
    ) -> int:
        if (
            isinstance(initial_prompt_tokens, bool)
            or not isinstance(initial_prompt_tokens, int)
            or initial_prompt_tokens < 1
        ):
            raise ValueError("initial_prompt_tokens must be a positive integer")
        synthetic = list(_copy_messages(initial_messages))
        synthetic.append({"role": "assistant", "content": "{}"})
        synthetic.append(
            self._correction_user_message(
                self._maximum_feedback_errors(line_count)
            )
        )
        synthetic_second_prompt = len(
            _apply_chat_template_ids(
                self.tokenizer,
                synthetic,
                chat_template_kwargs=self.chat_template_kwargs,
            )
        )
        # The synthetic prompt contains a minimal assistant response. Reserving a
        # full first completion on top is deliberately conservative and avoids
        # assuming decoded completion text re-tokenizes to the same length.
        return (
            synthetic_second_prompt
            + self.generation_max_tokens
            + self.generation_max_tokens
        )


__all__ = [
    "ExecutionTrace",
    "NoRecoveryPolicy",
    "ProtocolAttemptTrace",
    "RecoveryPolicy",
    "SingleCorrectionPolicy",
    "validation_errors_json",
]
