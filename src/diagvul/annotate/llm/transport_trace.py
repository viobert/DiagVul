from __future__ import annotations

import hashlib
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Iterator

import httpx
from openai import DefaultAsyncHttpxClient, DefaultHttpxClient


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _request_fingerprint(request: httpx.Request) -> str:
    """Identify retries without retaining prompts, headers, or query values."""
    digest = hashlib.sha256()
    digest.update(request.method.encode("utf-8"))
    digest.update(b"\0")
    digest.update(request.url.path.encode("utf-8"))
    digest.update(b"\0")
    try:
        digest.update(request.content)
    except (httpx.RequestNotRead, RuntimeError):
        # OpenAI requests normally carry a buffered JSON body. The path-only
        # fallback is still useful for errors raised before the body is read.
        pass
    return digest.hexdigest()


def _short_error(error: BaseException, *, max_chars: int = 500) -> str:
    message = " ".join(str(error).split())
    if len(message) <= max_chars:
        return message
    return message[: max_chars - 3] + "..."


class TransportAttemptRecorder:
    """Invocation-local record of physical OpenAI-compatible HTTP attempts."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._attempts: list[dict[str, Any]] = []
        self._last_fingerprint: str | None = None
        self._logical_request = 0
        self._transport_attempt = 0

    def start(self, request: httpx.Request) -> dict[str, Any]:
        now = time.perf_counter()
        fingerprint = _request_fingerprint(request)
        retry_header = request.headers.get("x-stainless-retry-count")
        try:
            provider_retry_count = (
                int(retry_header) if retry_header is not None else None
            )
        except ValueError:
            provider_retry_count = None
        with self._lock:
            same_logical_request = (
                fingerprint == self._last_fingerprint
                and provider_retry_count is not None
                and provider_retry_count > 0
            )
            if provider_retry_count in (None, 0):
                self._logical_request += 1
                self._transport_attempt = 1
            elif provider_retry_count is not None and same_logical_request:
                self._transport_attempt = provider_retry_count + 1
            elif same_logical_request:
                self._transport_attempt += 1
            else:
                self._logical_request += 1
                self._transport_attempt = (provider_retry_count or 0) + 1
            prior = self._attempts[-1] if self._attempts else None
            retry_wait_ms: float | None = None
            if (
                same_logical_request
                and self._transport_attempt > 1
                and prior is not None
            ):
                prior_finished = prior.get("_finished_monotonic")
                if prior_finished is not None:
                    retry_wait_ms = max(0.0, (now - float(prior_finished)) * 1000)
            item: dict[str, Any] = {
                "physical_attempt": len(self._attempts) + 1,
                "logical_request": self._logical_request,
                "transport_attempt": self._transport_attempt,
                "method": request.method,
                "endpoint": request.url.path,
                "request_fingerprint": fingerprint[:16],
                "provider_retry_count": provider_retry_count,
                "started_at": _utc_now_iso(),
                "retry_wait_ms": (
                    round(retry_wait_ms, 3) if retry_wait_ms is not None else None
                ),
                "_started_monotonic": now,
            }
            self._attempts.append(item)
            self._last_fingerprint = fingerprint
            return item

    def finish_response(
        self,
        item: dict[str, Any],
        response: httpx.Response,
    ) -> None:
        status_code = int(response.status_code)
        self._finish(
            item,
            status="ok" if status_code < 400 else "http_error",
            http_status=status_code,
        )

    def finish_error(self, item: dict[str, Any], error: BaseException) -> None:
        self._finish(
            item,
            status="transport_error",
            error_type=type(error).__name__,
            message=_short_error(error),
        )

    def _finish(self, item: dict[str, Any], *, status: str, **extra: Any) -> None:
        now = time.perf_counter()
        with self._lock:
            item["finished_at"] = _utc_now_iso()
            item["duration_ms"] = round(
                (now - float(item["_started_monotonic"])) * 1000,
                3,
            )
            item["status"] = status
            item.update(extra)
            item["_finished_monotonic"] = now

    @property
    def attempts(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    key: value
                    for key, value in item.items()
                    if not key.startswith("_")
                }
                for item in self._attempts
            ]

    def summary(self) -> dict[str, Any]:
        attempts = self.attempts
        return {
            "logical_requests": max(
                (int(item["logical_request"]) for item in attempts),
                default=0,
            ),
            "physical_attempts": len(attempts),
            "transport_retries": sum(
                int(item["transport_attempt"]) > 1 for item in attempts
            ),
            "failed_attempts": sum(item.get("status") != "ok" for item in attempts),
            "retry_wait_ms": round(
                sum(float(item.get("retry_wait_ms") or 0.0) for item in attempts),
                3,
            ),
        }


_ACTIVE_RECORDER: ContextVar[TransportAttemptRecorder | None] = ContextVar(
    "diagvul_transport_attempt_recorder",
    default=None,
)


@contextmanager
def capture_transport_attempts(
    recorder: TransportAttemptRecorder,
) -> Iterator[TransportAttemptRecorder]:
    token = _ACTIVE_RECORDER.set(recorder)
    try:
        yield recorder
    finally:
        _ACTIVE_RECORDER.reset(token)


def instrument_httpx_client(client: httpx.Client) -> httpx.Client:
    """Add attempt tracing to an injected sync client without replacing its transport."""

    marker = "_diagvul_transport_trace_instrumented"
    if isinstance(client, TracedHttpxClient) or bool(getattr(client, marker, False)):
        return client
    original_send = client.send

    def traced_send(request: httpx.Request, *args: Any, **kwargs: Any) -> httpx.Response:
        recorder = _ACTIVE_RECORDER.get()
        if recorder is None:
            return original_send(request, *args, **kwargs)
        item = recorder.start(request)
        try:
            response = original_send(request, *args, **kwargs)
        except BaseException as exc:
            recorder.finish_error(item, exc)
            raise
        recorder.finish_response(item, response)
        return response

    client.send = traced_send  # type: ignore[method-assign]
    setattr(client, marker, True)
    return client


def instrument_async_httpx_client(client: httpx.AsyncClient) -> httpx.AsyncClient:
    """Add attempt tracing to an injected async client without replacing its transport."""

    marker = "_diagvul_transport_trace_instrumented"
    if isinstance(client, TracedAsyncHttpxClient) or bool(
        getattr(client, marker, False)
    ):
        return client
    original_send = client.send

    async def traced_send(
        request: httpx.Request, *args: Any, **kwargs: Any
    ) -> httpx.Response:
        recorder = _ACTIVE_RECORDER.get()
        if recorder is None:
            return await original_send(request, *args, **kwargs)
        item = recorder.start(request)
        try:
            response = await original_send(request, *args, **kwargs)
        except BaseException as exc:
            recorder.finish_error(item, exc)
            raise
        recorder.finish_response(item, response)
        return response

    client.send = traced_send  # type: ignore[method-assign]
    setattr(client, marker, True)
    return client


class TracedHttpxClient(DefaultHttpxClient):
    def send(
        self,
        request: httpx.Request,
        *,
        stream: bool = False,
        auth: Any = httpx.USE_CLIENT_DEFAULT,
        follow_redirects: Any = httpx.USE_CLIENT_DEFAULT,
    ) -> httpx.Response:
        recorder = _ACTIVE_RECORDER.get()
        if recorder is None:
            return super().send(
                request,
                stream=stream,
                auth=auth,
                follow_redirects=follow_redirects,
            )
        item = recorder.start(request)
        try:
            response = super().send(
                request,
                stream=stream,
                auth=auth,
                follow_redirects=follow_redirects,
            )
        except BaseException as exc:
            recorder.finish_error(item, exc)
            raise
        recorder.finish_response(item, response)
        return response


class TracedAsyncHttpxClient(DefaultAsyncHttpxClient):
    async def send(
        self,
        request: httpx.Request,
        *,
        stream: bool = False,
        auth: Any = httpx.USE_CLIENT_DEFAULT,
        follow_redirects: Any = httpx.USE_CLIENT_DEFAULT,
    ) -> httpx.Response:
        recorder = _ACTIVE_RECORDER.get()
        if recorder is None:
            return await super().send(
                request,
                stream=stream,
                auth=auth,
                follow_redirects=follow_redirects,
            )
        item = recorder.start(request)
        try:
            response = await super().send(
                request,
                stream=stream,
                auth=auth,
                follow_redirects=follow_redirects,
            )
        except BaseException as exc:
            recorder.finish_error(item, exc)
            raise
        recorder.finish_response(item, response)
        return response
