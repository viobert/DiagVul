from __future__ import annotations

import asyncio
import email.utils
import json
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import httpx


OPENAI_CHAT_COMPLETIONS = "openai_chat_completions"
ANTHROPIC_MESSAGES = "anthropic_messages"

RETRYABLE_STATUS = {408, 409, 429}
RESPONSE_HEADER_ALLOWLIST = {
    "content-type",
    "date",
    "retry-after",
    "x-request-id",
    "x-client-request-id",
    "openai-processing-ms",
    "cf-ray",
    "x-ratelimit-limit-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-requests",
    "x-ratelimit-reset-tokens",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class FatalTransportError(RuntimeError):
    def __init__(self, message: str, *, attempts: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.attempts = attempts


class ExhaustedTransportError(RuntimeError):
    def __init__(self, message: str, *, attempts: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.attempts = attempts


@dataclass(frozen=True, slots=True)
class TransportResponse:
    payload: dict[str, Any]
    attempts: list[dict[str, Any]]


def _response_headers(headers: httpx.Headers) -> dict[str, str]:
    return {
        key.lower(): value
        for key, value in headers.items()
        if key.lower() in RESPONSE_HEADER_ALLOWLIST
    }


def _decode_json(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _retry_after_seconds(headers: httpx.Headers) -> float | None:
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(value)
        return max(0.0, seconds)
    except ValueError:
        try:
            parsed = email.utils.parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return max(0.0, (parsed - datetime.now(timezone.utc)).total_seconds())


class JsonApiTransport:
    def __init__(
        self,
        *,
        url: str,
        api_key: str,
        wire_protocol: str,
        client_headers: dict[str, str],
        redacted_headers: dict[str, str],
        timeout_seconds: float,
        max_connections: int,
        max_attempts: int,
        retry_base_seconds: float,
        retry_max_seconds: float,
    ) -> None:
        if not api_key:
            raise ValueError("API key must be non-empty")
        self.url = url
        self.wire_protocol = wire_protocol
        self._redacted_headers = redacted_headers
        self._max_attempts = max_attempts
        self._retry_base = retry_base_seconds
        self._retry_max = retry_max_seconds
        self._response_ids: dict[str, str] = {}
        self._response_id_lock = asyncio.Lock()
        timeout = httpx.Timeout(
            timeout_seconds,
            connect=min(timeout_seconds, 30.0),
            pool=min(timeout_seconds, 30.0),
        )
        limits = httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_connections,
            keepalive_expiry=30.0,
        )
        self._client = httpx.AsyncClient(
            timeout=timeout,
            limits=limits,
            headers=client_headers,
            http2=False,
        )

    async def __aenter__(self) -> "JsonApiTransport":
        return self

    async def __aexit__(self, *_: object) -> None:
        await self._client.aclose()

    def request_headers(self, request_id: str) -> dict[str, str]:
        return {
            **self._redacted_headers,
            "X-Client-Request-Id": request_id,
        }

    def seed_response_id(self, response_id: str, *, request_id: str) -> None:
        previous = self._response_ids.get(response_id)
        if previous is not None and previous != request_id:
            raise ValueError(
                f"response id {response_id!r} was already recorded for "
                f"request {previous!r}, not {request_id!r}"
            )
        self._response_ids[response_id] = request_id

    async def _claim_response_id(
        self,
        payload: dict[str, Any],
        *,
        request_id: str,
    ) -> str | None:
        response_id = payload.get("id")
        if not isinstance(response_id, str) or not response_id:
            return None
        async with self._response_id_lock:
            previous = self._response_ids.get(response_id)
            if previous is None or previous == request_id:
                self._response_ids[response_id] = request_id
                return None
            return previous

    def _backoff(self, attempt: int, retry_after: float | None) -> float:
        exponential = min(self._retry_max, self._retry_base * (2 ** (attempt - 1)))
        jittered = random.uniform(exponential * 0.75, exponential * 1.25)
        if retry_after is not None:
            jittered = max(jittered, retry_after)
        return min(self._retry_max, jittered)

    async def post(
        self,
        payload: dict[str, Any],
        *,
        request_id: str,
    ) -> TransportResponse:
        attempts: list[dict[str, Any]] = []
        for attempt in range(1, self._max_attempts + 1):
            started_at = utc_now()
            started = time.perf_counter()
            try:
                response = await self._client.post(
                    self.url,
                    json=payload,
                    headers={"X-Client-Request-Id": request_id},
                )
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
                elapsed = time.perf_counter() - started
                row: dict[str, Any] = {
                    "attempt": attempt,
                    "started_at": started_at,
                    "finished_at": utc_now(),
                    "latency_seconds": elapsed,
                    "outcome": "transport_exception",
                    "exception_type": type(exc).__name__,
                    "error": str(exc),
                    "request_id": request_id,
                }
                attempts.append(row)
                if attempt == self._max_attempts:
                    raise ExhaustedTransportError(
                        f"transport failed after {attempt} attempts: {type(exc).__name__}: {exc}",
                        attempts=attempts,
                    ) from exc
                delay = self._backoff(attempt, None)
                row["retry_delay_seconds"] = delay
                await asyncio.sleep(delay)
                continue

            elapsed = time.perf_counter() - started
            raw_text = response.text
            parsed = _decode_json(raw_text)
            row = {
                "attempt": attempt,
                "started_at": started_at,
                "finished_at": utc_now(),
                "latency_seconds": elapsed,
                "outcome": "http_response",
                "request_id": request_id,
                "http_status": response.status_code,
                "response_headers": _response_headers(response.headers),
                "response_raw_text": raw_text,
                "response_json": parsed,
            }
            attempts.append(row)

            if 200 <= response.status_code < 300:
                if isinstance(parsed, dict):
                    duplicate_of = await self._claim_response_id(
                        parsed,
                        request_id=request_id,
                    )
                    if duplicate_of is not None:
                        row["outcome"] = "duplicate_success_response_id"
                        row["duplicate_of_request_id"] = duplicate_of
                        raise FatalTransportError(
                            f"response id {parsed.get('id')!r} was reused for "
                            f"requests {duplicate_of!r} and {request_id!r}",
                            attempts=attempts,
                        )
                    return TransportResponse(payload=parsed, attempts=attempts)
                if attempt == self._max_attempts:
                    raise ExhaustedTransportError(
                        "successful HTTP response was not a JSON object",
                        attempts=attempts,
                    )
                delay = self._backoff(attempt, None)
                row["retry_delay_seconds"] = delay
                row["retry_reason"] = "malformed_success_body"
                await asyncio.sleep(delay)
                continue

            retryable = (
                response.status_code in RETRYABLE_STATUS
                or 500 <= response.status_code <= 599
            )
            if not retryable:
                raise FatalTransportError(
                    f"non-retryable HTTP {response.status_code}: {raw_text[:1000]}",
                    attempts=attempts,
                )
            if attempt == self._max_attempts:
                raise ExhaustedTransportError(
                    f"retryable HTTP {response.status_code} exhausted after {attempt} attempts",
                    attempts=attempts,
                )
            delay = self._backoff(attempt, _retry_after_seconds(response.headers))
            row["retry_delay_seconds"] = delay
            row["retry_reason"] = f"http_{response.status_code}"
            await asyncio.sleep(delay)

        raise AssertionError("unreachable transport loop")


class OpenAICompatTransport(JsonApiTransport):
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout_seconds: float,
        max_connections: int,
        max_attempts: int,
        retry_base_seconds: float,
        retry_max_seconds: float,
    ) -> None:
        super().__init__(
            url=base_url.rstrip("/") + "/chat/completions",
            api_key=api_key,
            wire_protocol=OPENAI_CHAT_COMPLETIONS,
            client_headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "DiagVul-infer/1.0",
            },
            redacted_headers={
                "Authorization": "REDACTED",
                "Content-Type": "application/json",
            },
            timeout_seconds=timeout_seconds,
            max_connections=max_connections,
            max_attempts=max_attempts,
            retry_base_seconds=retry_base_seconds,
            retry_max_seconds=retry_max_seconds,
        )


class AnthropicMessagesTransport(JsonApiTransport):
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        anthropic_version: str,
        timeout_seconds: float,
        max_connections: int,
        max_attempts: int,
        retry_base_seconds: float,
        retry_max_seconds: float,
    ) -> None:
        if not anthropic_version:
            raise ValueError("anthropic_version must be non-empty")
        super().__init__(
            url=base_url.rstrip("/") + "/messages",
            api_key=api_key,
            wire_protocol=ANTHROPIC_MESSAGES,
            client_headers={
                "x-api-key": api_key,
                "anthropic-version": anthropic_version,
                "Content-Type": "application/json",
                "User-Agent": "DiagVul-infer/1.0",
            },
            redacted_headers={
                "x-api-key": "REDACTED",
                "anthropic-version": anthropic_version,
                "Content-Type": "application/json",
            },
            timeout_seconds=timeout_seconds,
            max_connections=max_connections,
            max_attempts=max_attempts,
            retry_base_seconds=retry_base_seconds,
            retry_max_seconds=retry_max_seconds,
        )


__all__ = [
    "ANTHROPIC_MESSAGES",
    "AnthropicMessagesTransport",
    "ExhaustedTransportError",
    "FatalTransportError",
    "JsonApiTransport",
    "OPENAI_CHAT_COMPLETIONS",
    "OpenAICompatTransport",
    "TransportResponse",
    "utc_now",
]
