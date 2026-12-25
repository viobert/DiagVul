from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias

from diagvul.modeling.infer.protocols import JSONObject, JSONValue

if TYPE_CHECKING:
    from diagvul.modeling.infer.recovery import ExecutionTrace
    from diagvul.modeling.infer.strategies import StrategyResult


WorkerOutcomeStatus: TypeAlias = Literal[
    "valid_prediction",
    "invalid_prediction",
    "infrastructure_error",
]


@dataclass(frozen=True, slots=True)
class RequestMemberAudit:
    """Transport provenance for one successfully completed plan member."""

    request_key: str
    attempts: int
    request_id: str
    response_header_request_id: str | None
    http_status: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.request_key, str)
            or not self.request_key
            or self.request_key != self.request_key.strip()
        ):
            raise ValueError("request_key must be a non-empty stripped string")
        if (
            isinstance(self.attempts, bool)
            or not isinstance(self.attempts, int)
            or self.attempts < 1
        ):
            raise ValueError("request member attempts must be a positive integer")
        if (
            not isinstance(self.request_id, str)
            or not self.request_id
            or self.request_id != self.request_id.strip()
        ):
            raise ValueError("request member request_id must be a stripped string")
        if self.response_header_request_id is not None and not isinstance(
            self.response_header_request_id, str
        ):
            raise TypeError("response_header_request_id must be a string or None")
        if (
            isinstance(self.http_status, bool)
            or not isinstance(self.http_status, int)
            or not 200 <= self.http_status < 300
        ):
            raise ValueError("a completed request member must have a 2xx status")


@dataclass(frozen=True, slots=True)
class RequestAudit:
    """Plan-level transport facts exposed without HTTP client state.

    The scalar fields preserve the historical one-request artifact contract.
    ``members`` retains every branch of a successful plan. If a later branch
    fails, ``completed_members`` retains the successful prefix while the scalar
    fields describe the failed request. New artifact adapters can persist both
    without changing the runner.
    """

    attempts: int
    request_id: str
    response_header_request_id: str | None
    data_parallel_rank: int
    http_status: int | None
    members: tuple[RequestMemberAudit, ...] = ()
    completed_members: tuple[RequestMemberAudit, ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.attempts, bool)
            or not isinstance(self.attempts, int)
            or self.attempts < 1
        ):
            raise ValueError("request audit attempts must be a positive integer")
        if (
            not isinstance(self.request_id, str)
            or not self.request_id
            or self.request_id != self.request_id.strip()
        ):
            raise ValueError("request audit request_id must be a stripped string")
        if self.response_header_request_id is not None and not isinstance(
            self.response_header_request_id, str
        ):
            raise TypeError("response_header_request_id must be a string or None")
        if (
            isinstance(self.data_parallel_rank, bool)
            or not isinstance(self.data_parallel_rank, int)
            or self.data_parallel_rank < 0
        ):
            raise ValueError("data_parallel_rank must be a non-negative integer")
        if self.http_status is not None and (
            isinstance(self.http_status, bool)
            or not isinstance(self.http_status, int)
            or not 100 <= self.http_status <= 599
        ):
            raise ValueError("http_status must be an HTTP status code or None")
        for field_name in ("members", "completed_members"):
            value = getattr(self, field_name)
            if not isinstance(value, tuple) or any(
                not isinstance(member, RequestMemberAudit) for member in value
            ):
                raise TypeError(
                    f"request audit {field_name} must be RequestMemberAudit values"
                )
            keys = tuple(member.request_key for member in value)
            if len(set(keys)) != len(keys):
                raise ValueError(f"request audit {field_name} keys must be unique")
        if self.members and self.completed_members:
            raise ValueError(
                "request audit cannot contain successful and failed-plan members"
            )
        if self.members:
            if sum(member.attempts for member in self.members) != self.attempts:
                raise ValueError(
                    "request audit attempts must equal the sum of member attempts"
                )
            last = self.members[-1]
            if (
                last.request_id != self.request_id
                or last.response_header_request_id != self.response_header_request_id
                or last.http_status != self.http_status
            ):
                raise ValueError(
                    "request audit scalar fields must describe the final member"
                )
        if (
            self.completed_members
            and sum(member.attempts for member in self.completed_members)
            >= self.attempts
        ):
            raise ValueError(
                "completed member attempts must precede the failed request"
            )


@dataclass(frozen=True, slots=True)
class InfrastructureFailure:
    """Normalized transport/response failure presented to an artifact adapter."""

    kind: str
    message: str
    body: str | None = None

    def __post_init__(self) -> None:
        for field_name, value in (("kind", self.kind), ("message", self.message)):
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(f"{field_name} must be a non-empty stripped string")
        if self.body is not None and not isinstance(self.body, str):
            raise TypeError("failure body must be a string or None")


class ArtifactAdapter(Protocol):
    """Versioned bridge from semantic strategy results to concrete JSONL rows.

    The asynchronous producer/transport/writer pipeline depends only on this
    narrow contract. Binary and localization JSON artifacts can
    therefore use different row schemas and invalid-output policies without
    changing request orchestration.
    """

    def metric_record_from_artifact(
        self,
        artifact_row: Mapping[str, JSONValue],
    ) -> Mapping[str, JSONValue] | None:
        """Project one validated persisted row onto live-metric inputs."""
        ...

    def from_strategy_result(
        self,
        *,
        sample: Mapping[str, JSONValue],
        messages: Sequence[Mapping[str, JSONValue]],
        result: "StrategyResult",
        request_audit: RequestAudit,
        started: float,
        trace: "ExecutionTrace | None" = None,
    ) -> "WorkerOutput":
        ...

    def from_infrastructure_failure(
        self,
        *,
        sample: Mapping[str, JSONValue],
        messages: Sequence[Mapping[str, JSONValue]],
        failure: InfrastructureFailure,
        request_audit: RequestAudit,
        started: float,
        trace: "ExecutionTrace | None" = None,
    ) -> "WorkerOutput":
        ...


def _copy_json_object(value: Mapping[str, JSONValue], location: str) -> JSONObject:
    if not isinstance(value, Mapping):
        raise TypeError(f"{location} must be a mapping")
    copied = deepcopy(dict(value))
    _require_json_value(copied, location)
    return copied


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


def _copy_messages(
    messages: Sequence[Mapping[str, JSONValue]],
) -> tuple[JSONObject, ...]:
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        raise TypeError("messages must be a sequence")
    if not messages:
        raise ValueError("messages must not be empty")

    copied: list[JSONObject] = []
    for index, message in enumerate(messages):
        normalized = _copy_json_object(message, f"messages[{index}]")
        if not normalized:
            raise ValueError(f"messages[{index}] must not be empty")
        role = normalized.get("role")
        if not isinstance(role, str) or not role or role != role.strip():
            raise ValueError(
                f"messages[{index}].role must be a non-empty stripped string"
            )
        if "content" not in normalized:
            raise ValueError(f"messages[{index}] must contain content")
        copied.append(normalized)
    return tuple(copied)


@dataclass(frozen=True, slots=True, init=False)
class SampleWorkItem:
    """One rendered sample crossing the producer/worker boundary.

    JSON containers are held privately and every property returns a detached
    copy.  Consequently both caller-owned inputs and values obtained from this
    object can be mutated without changing the queued work item.
    """

    _raw_sample: JSONObject = field(repr=False)
    _messages: tuple[JSONObject, ...] = field(repr=False)
    _sample_context: JSONObject = field(repr=False)

    def __init__(
        self,
        raw_sample: Mapping[str, JSONValue],
        messages: Sequence[Mapping[str, JSONValue]],
        sample_context: Mapping[str, JSONValue],
    ) -> None:
        normalized_sample = _copy_json_object(raw_sample, "raw_sample")
        if not normalized_sample:
            raise ValueError("raw_sample must not be empty")
        object.__setattr__(self, "_raw_sample", normalized_sample)
        object.__setattr__(self, "_messages", _copy_messages(messages))
        object.__setattr__(
            self,
            "_sample_context",
            _copy_json_object(sample_context, "sample_context"),
        )

    @property
    def raw_sample(self) -> JSONObject:
        return deepcopy(self._raw_sample)

    @property
    def messages(self) -> tuple[JSONObject, ...]:
        return deepcopy(self._messages)

    @property
    def sample_context(self) -> JSONObject:
        return deepcopy(self._sample_context)


@dataclass(frozen=True, slots=True, init=False)
class WorkerOutput:
    """Artifact-neutral result crossing the worker/writer boundary.

    Invalid predictions are writable experimental observations.  Transport or
    server failures are not predictions and therefore must never be written as
    completed samples.  A metric record is permitted only for a valid
    prediction. Invalid predictions may carry protocol-validity metrics but no
    fabricated task score; infrastructure failures never carry metrics.
    """

    _artifact_row: JSONObject = field(repr=False)
    outcome_status: WorkerOutcomeStatus
    writable: bool
    _metric_record: JSONObject | None = field(repr=False)
    system_fingerprint: str | None
    _model_io_sample: JSONObject | None = field(repr=False)

    def __init__(
        self,
        artifact_row: Mapping[str, JSONValue],
        outcome_status: WorkerOutcomeStatus,
        writable: bool,
        metric_record: Mapping[str, JSONValue] | None,
        system_fingerprint: str | None,
        model_io_sample: Mapping[str, JSONValue] | None = None,
    ) -> None:
        if outcome_status not in {
            "valid_prediction",
            "invalid_prediction",
            "infrastructure_error",
        }:
            raise ValueError(f"unsupported worker outcome status: {outcome_status!r}")
        if type(writable) is not bool:
            raise TypeError("writable must be a boolean")
        expected_writable = outcome_status != "infrastructure_error"
        if writable is not expected_writable:
            raise ValueError(f"{outcome_status} requires writable={expected_writable}")
        if metric_record is not None and outcome_status == "infrastructure_error":
            raise ValueError("infrastructure failures may not carry a metric_record")
        if model_io_sample is not None and not writable:
            raise ValueError(
                "non-writable worker outputs may not carry a model_io_sample"
            )
        if system_fingerprint is not None and (
            not isinstance(system_fingerprint, str)
            or not system_fingerprint
            or system_fingerprint != system_fingerprint.strip()
        ):
            raise ValueError(
                "system_fingerprint must be None or a non-empty stripped string"
            )

        normalized_row = _copy_json_object(artifact_row, "artifact_row")
        if not normalized_row:
            raise ValueError("artifact_row must not be empty")
        normalized_metric = (
            None
            if metric_record is None
            else _copy_json_object(metric_record, "metric_record")
        )
        normalized_model_io = (
            None
            if model_io_sample is None
            else _copy_json_object(model_io_sample, "model_io_sample")
        )
        if normalized_model_io == {}:
            raise ValueError("model_io_sample must not be empty")
        object.__setattr__(self, "_artifact_row", normalized_row)
        object.__setattr__(self, "outcome_status", outcome_status)
        object.__setattr__(self, "writable", writable)
        object.__setattr__(self, "_metric_record", normalized_metric)
        object.__setattr__(self, "system_fingerprint", system_fingerprint)
        object.__setattr__(self, "_model_io_sample", normalized_model_io)

    @property
    def artifact_row(self) -> JSONObject:
        return deepcopy(self._artifact_row)

    @property
    def metric_record(self) -> JSONObject | None:
        return deepcopy(self._metric_record)

    @property
    def model_io_sample(self) -> JSONObject | None:
        return deepcopy(self._model_io_sample)

    def with_model_io_sample(
        self,
        payload: Mapping[str, JSONValue],
    ) -> "WorkerOutput":
        """Return a detached output carrying one writer-committed sidecar."""

        if self._model_io_sample is not None:
            raise ValueError("worker output already carries a model_io_sample")
        return WorkerOutput(
            artifact_row=self._artifact_row,
            outcome_status=self.outcome_status,
            writable=self.writable,
            metric_record=self._metric_record,
            system_fingerprint=self.system_fingerprint,
            model_io_sample=payload,
        )


def adapt_binary_result(
    result: Mapping[str, JSONValue],
) -> WorkerOutput:
    """Adapt one binary result row without reclassifying model output."""

    row = _copy_json_object(result, "binary result")
    status = row.get("status")
    if not isinstance(status, str) or not status:
        raise ValueError("binary result.status must be a non-empty string")
    fingerprint = row.get("system_fingerprint")
    if fingerprint is not None and not isinstance(fingerprint, str):
        raise TypeError(
            "binary result.system_fingerprint must be a string or None"
        )
    if status == "invalid_prediction":
        raise ValueError(
            "invalid_prediction is not a binary infrastructure status; "
            "construct WorkerOutput explicitly"
        )
    if status == "ok":
        return WorkerOutput(
            artifact_row=row,
            outcome_status="valid_prediction",
            writable=True,
            metric_record=row,
            system_fingerprint=fingerprint,
        )
    return WorkerOutput(
        artifact_row=row,
        outcome_status="infrastructure_error",
        writable=False,
        metric_record=None,
        system_fingerprint=fingerprint,
    )
