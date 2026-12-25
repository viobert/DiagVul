from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Collection, Mapping
from dataclasses import dataclass
import math
import random
from typing import Any, Literal

import httpx

from diagvul.modeling.infer.strategies.base import RequestPlan, StrategyResponse


TransportErrorKind = Literal["http_error", "invalid_json", "retry_exhausted"]
Sleep = Callable[[float], Awaitable[object]]
Jitter = Callable[[float, float], float]


def _require_non_empty_string(value: str, location: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{location} must be a non-empty stripped string")
    return value


def _require_optional_string(value: object, location: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{location} must be a string or null")
    return value


@dataclass(frozen=True, slots=True)
class RequestExecutionAudit:
    """Complete transport provenance for one successful plan member."""

    request_key: str
    attempts: int
    request_id: str
    response_header_request_id: str | None
    http_status: int

    def __post_init__(self) -> None:
        _require_non_empty_string(self.request_key, "request_key")
        if (
            isinstance(self.attempts, bool)
            or not isinstance(self.attempts, int)
            or self.attempts < 1
        ):
            raise ValueError("request attempts must be a positive integer")
        _require_non_empty_string(self.request_id, "request_id")
        _require_optional_string(
            self.response_header_request_id,
            "response_header_request_id",
        )
        if (
            isinstance(self.http_status, bool)
            or not isinstance(self.http_status, int)
            or not 200 <= self.http_status < 300
        ):
            raise ValueError("a successful request must have a 2xx http_status")


@dataclass(frozen=True, slots=True)
class PlanExecution:
    """Successful execution metadata for one sample-level request plan.

    The scalar properties expose the last plan member, while
    ``request_audits`` preserves every branch for future multi-request
    artifact schemas such as teacher-forced sequence scoring.
    """

    responses: tuple[StrategyResponse, ...]
    request_audits: tuple[RequestExecutionAudit, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.responses, tuple) or not self.responses:
            raise ValueError("responses must be a non-empty tuple")
        if any(not isinstance(item, StrategyResponse) for item in self.responses):
            raise TypeError("responses must contain only StrategyResponse values")
        if (
            not isinstance(self.request_audits, tuple)
            or len(self.request_audits) != len(self.responses)
            or any(
                not isinstance(item, RequestExecutionAudit)
                for item in self.request_audits
            )
        ):
            raise ValueError("request_audits must correspond one-to-one with responses")
        response_keys = tuple(response.request_key for response in self.responses)
        audit_keys = tuple(audit.request_key for audit in self.request_audits)
        if response_keys != audit_keys:
            raise ValueError("request audit keys must match response order")

    @property
    def attempts(self) -> int:
        return sum(audit.attempts for audit in self.request_audits)

    @property
    def request_id(self) -> str:
        return self.request_audits[-1].request_id

    @property
    def response_header_request_id(self) -> str | None:
        return self.request_audits[-1].response_header_request_id

    @property
    def http_status(self) -> int:
        return self.request_audits[-1].http_status


class TransportExecutionError(RuntimeError):
    """Structured failure raised before a strategy sees response payloads.

    ``body`` is intentionally preserved without interpreting it.  This lets an
    artifact adapter distinguish server messages such as an overlong input
    while keeping transport policy independent from any experiment schema.
    """

    __slots__ = (
        "kind",
        "body",
        "http_status",
        "request_id",
        "response_header_request_id",
        "attempts",
        "request_key",
        "completed_request_audits",
    )

    def __init__(
        self,
        kind: TransportErrorKind,
        message: str,
        *,
        body: str | None,
        http_status: int | None,
        request_id: str,
        response_header_request_id: str | None,
        attempts: int,
        request_key: str,
        completed_request_audits: tuple[RequestExecutionAudit, ...] = (),
    ) -> None:
        if kind not in {"http_error", "invalid_json", "retry_exhausted"}:
            raise ValueError(f"unsupported transport error kind: {kind!r}")
        _require_non_empty_string(message, "message")
        if body is not None and not isinstance(body, str):
            raise TypeError("body must be a string or null")
        if http_status is not None and (
            isinstance(http_status, bool)
            or not isinstance(http_status, int)
            or not 100 <= http_status <= 599
        ):
            raise ValueError("http_status must be an HTTP status code or null")
        _require_non_empty_string(request_id, "request_id")
        _require_optional_string(
            response_header_request_id,
            "response_header_request_id",
        )
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
            raise ValueError("attempts must be a positive integer")
        _require_non_empty_string(request_key, "request_key")
        if not isinstance(completed_request_audits, tuple) or any(
            not isinstance(item, RequestExecutionAudit)
            for item in completed_request_audits
        ):
            raise TypeError(
                "completed_request_audits must contain RequestExecutionAudit values"
            )
        completed_keys = tuple(item.request_key for item in completed_request_audits)
        if len(set(completed_keys)) != len(completed_keys):
            raise ValueError("completed request audit keys must be unique")
        if request_key in completed_keys:
            raise ValueError(
                "the failed request key cannot also be a completed request"
            )
        if sum(item.attempts for item in completed_request_audits) >= attempts:
            raise ValueError(
                "completed request attempts must precede the failed attempt"
            )

        super().__init__(message)
        self.kind = kind
        self.body = body
        self.http_status = http_status
        self.request_id = request_id
        self.response_header_request_id = response_header_request_id
        self.attempts = attempts
        self.request_key = request_key
        self.completed_request_audits = completed_request_audits


def _validated_retryable_status_codes(
    values: Collection[int],
) -> frozenset[int]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Collection):
        raise TypeError("retryable_status_codes must be a collection of integers")
    result: set[int] = set()
    for value in values:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 400 <= value <= 599
        ):
            raise ValueError(
                "retryable_status_codes must contain only 4xx or 5xx integers"
            )
        result.add(value)
    return frozenset(result)


def _request_id(
    *,
    prefix: str,
    request_key: str,
    attempt: int,
    single_request: bool,
) -> str:
    if single_request:
        return f"{prefix}-attempt-{attempt}"
    return f"{prefix}-request-{request_key}-attempt-{attempt}"


def _response_facts(response: Any) -> tuple[int, str, str | None]:
    status = response.status_code
    if (
        isinstance(status, bool)
        or not isinstance(status, int)
        or not 100 <= status <= 599
    ):
        raise TypeError("response.status_code must be an HTTP status integer")
    body = response.text
    if not isinstance(body, str):
        raise TypeError("response.text must be a string")
    headers = response.headers
    if not isinstance(headers, Mapping):
        raise TypeError("response.headers must be a mapping")
    header_request_id = _require_optional_string(
        headers.get("x-request-id"),
        "response x-request-id header",
    )
    return status, body, header_request_id


async def _sleep_before_retry(
    *,
    request_attempt: int,
    retry_base_seconds: float,
    sleep: Sleep,
    jitter: Jitter,
) -> None:
    jitter_seconds = jitter(0.0, retry_base_seconds)
    if (
        isinstance(jitter_seconds, bool)
        or not isinstance(jitter_seconds, (int, float))
        or not math.isfinite(float(jitter_seconds))
        or not 0.0 <= float(jitter_seconds) <= retry_base_seconds
    ):
        raise ValueError(
            "jitter must return a finite number within its requested interval"
        )
    backoff = retry_base_seconds * (2 ** (request_attempt - 1))
    await sleep(backoff + float(jitter_seconds))


async def execute_request_plan(
    client: Any,
    *,
    endpoint: str,
    plan: RequestPlan,
    request_id_prefix: str,
    data_parallel_rank: int,
    retries: int,
    retryable_status_codes: Collection[int],
    retry_base_seconds: float,
    sleep: Sleep = asyncio.sleep,
    jitter: Jitter = random.uniform,
) -> PlanExecution:
    """Execute every request in ``plan`` sequentially with independent retries.

    The attempt counter in the result/error is cumulative across the complete
    plan.  Per-request attempt numbers restart at one, which makes each branch
    independently retryable and keeps the legacy one-request ID format intact.
    """

    _require_non_empty_string(endpoint, "endpoint")
    if not isinstance(plan, RequestPlan):
        raise TypeError("plan must be a RequestPlan")
    _require_non_empty_string(request_id_prefix, "request_id_prefix")
    if (
        isinstance(data_parallel_rank, bool)
        or not isinstance(data_parallel_rank, int)
        or data_parallel_rank < 0
    ):
        raise ValueError("data_parallel_rank must be a non-negative integer")
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 1:
        raise ValueError("retries must be a positive integer")
    if (
        isinstance(retry_base_seconds, bool)
        or not isinstance(retry_base_seconds, (int, float))
        or not math.isfinite(float(retry_base_seconds))
        or retry_base_seconds < 0
    ):
        raise ValueError("retry_base_seconds must be a finite non-negative number")
    retryable = _validated_retryable_status_codes(retryable_status_codes)
    if not callable(sleep):
        raise TypeError("sleep must be callable")
    if not callable(jitter):
        raise TypeError("jitter must be callable")

    total_attempts = 0
    responses: list[StrategyResponse] = []
    request_audits: list[RequestExecutionAudit] = []
    single_request = len(plan.requests) == 1

    for planned_request in plan.requests:
        member_attempts = 0
        for request_attempt in range(1, retries + 1):
            total_attempts += 1
            member_attempts += 1
            current_request_id = _request_id(
                prefix=request_id_prefix,
                request_key=planned_request.request_key,
                attempt=request_attempt,
                single_request=single_request,
            )
            try:
                response = await client.post(
                    endpoint,
                    json=planned_request.body,
                    headers={
                        "X-Request-Id": current_request_id,
                        "X-data-parallel-rank": str(data_parallel_rank),
                    },
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if request_attempt < retries:
                    await _sleep_before_retry(
                        request_attempt=request_attempt,
                        retry_base_seconds=float(retry_base_seconds),
                        sleep=sleep,
                        jitter=jitter,
                    )
                    continue
                raise TransportExecutionError(
                    "retry_exhausted",
                    f"{type(exc).__name__}: {exc}",
                    body=None,
                    http_status=None,
                    request_id=current_request_id,
                    response_header_request_id=None,
                    attempts=total_attempts,
                    request_key=planned_request.request_key,
                    completed_request_audits=tuple(request_audits),
                ) from exc

            status, body, header_request_id = _response_facts(response)
            if status in retryable:
                if request_attempt < retries:
                    await _sleep_before_retry(
                        request_attempt=request_attempt,
                        retry_base_seconds=float(retry_base_seconds),
                        sleep=sleep,
                        jitter=jitter,
                    )
                    continue
                raise TransportExecutionError(
                    "retry_exhausted",
                    f"HTTP {status}: retry limit exhausted",
                    body=body,
                    http_status=status,
                    request_id=current_request_id,
                    response_header_request_id=header_request_id,
                    attempts=total_attempts,
                    request_key=planned_request.request_key,
                    completed_request_audits=tuple(request_audits),
                )
            if not 200 <= status < 300:
                raise TransportExecutionError(
                    "http_error",
                    f"HTTP {status}: non-retryable response",
                    body=body,
                    http_status=status,
                    request_id=current_request_id,
                    response_header_request_id=header_request_id,
                    attempts=total_attempts,
                    request_key=planned_request.request_key,
                    completed_request_audits=tuple(request_audits),
                )

            try:
                payload = response.json()
                if not isinstance(payload, Mapping):
                    raise TypeError("the top-level JSON value must be an object")
                strategy_response = StrategyResponse(
                    request_key=planned_request.request_key,
                    payload=dict(payload),
                )
            except (TypeError, ValueError) as exc:
                raise TransportExecutionError(
                    "invalid_json",
                    f"{type(exc).__name__}: {exc}",
                    body=body,
                    http_status=status,
                    request_id=current_request_id,
                    response_header_request_id=header_request_id,
                    attempts=total_attempts,
                    request_key=planned_request.request_key,
                    completed_request_audits=tuple(request_audits),
                ) from exc
            responses.append(strategy_response)
            request_audits.append(
                RequestExecutionAudit(
                    request_key=planned_request.request_key,
                    attempts=member_attempts,
                    request_id=current_request_id,
                    response_header_request_id=header_request_id,
                    http_status=status,
                )
            )
            break

    if not request_audits:
        # RequestPlan rejects an empty request tuple, so reaching this branch
        # indicates an internal invariant violation rather than a server error.
        raise RuntimeError("request plan completed without executing a request")
    return PlanExecution(
        responses=tuple(responses),
        request_audits=tuple(request_audits),
    )
