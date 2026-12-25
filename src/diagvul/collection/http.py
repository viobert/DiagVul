"""Small, dependency-free HTTP helpers for reproducible data collection."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Iterator, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class HttpRequestError(RuntimeError):
    """Raised when a remote JSON request cannot be completed safely."""


class CacheFormatError(RuntimeError):
    """Raised when a cached response is not valid JSON."""


class SerialRequestGate:
    """Serialize requests and keep a minimum delay after each completed request.

    Holding the lock for the complete request ensures that concurrent workers do
    not merely space their starts, but actually receive responses sequentially.
    An optional shared gate lets several client-local gates retain their own
    intervals while still observing one process-wide service floor.
    """

    def __init__(
        self,
        min_interval_seconds: float,
        *,
        shared_gate: SerialRequestGate | None = None,
    ) -> None:
        if (
            isinstance(min_interval_seconds, bool)
            or not isinstance(min_interval_seconds, (int, float))
            or not math.isfinite(min_interval_seconds)
            or min_interval_seconds < 0
        ):
            raise ValueError("min_interval_seconds must be a finite non-negative number")
        if shared_gate is not None and not isinstance(shared_gate, SerialRequestGate):
            raise TypeError("shared_gate must be a SerialRequestGate or None")
        self.min_interval_seconds = float(min_interval_seconds)
        self.shared_gate = shared_gate
        self._lock = threading.Lock()
        self._last_completed_at: float | None = None

    @property
    def effective_min_interval_seconds(self) -> float:
        """Return the strictest local or shared minimum interval."""

        if self.shared_gate is None:
            return self.min_interval_seconds
        return max(
            self.min_interval_seconds,
            self.shared_gate.effective_min_interval_seconds,
        )

    @contextmanager
    def slot(self) -> Iterator[None]:
        """Wait for and exclusively hold one request slot."""

        with self._lock:
            if self._last_completed_at is not None:
                remaining = (
                    self.min_interval_seconds
                    - (time.monotonic() - self._last_completed_at)
                )
                if remaining > 0:
                    time.sleep(remaining)
            try:
                if self.shared_gate is None:
                    yield
                else:
                    with self.shared_gate.slot():
                        yield
            finally:
                self._last_completed_at = time.monotonic()


@dataclass(frozen=True)
class RetryPolicy:
    """Finite retry policy for transient transport and service failures."""

    max_retries: int = 3
    initial_backoff_seconds: float = 2.0
    max_backoff_seconds: float = 60.0
    rate_limit_floor_seconds: float = 30.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_retries, bool)
            or not isinstance(self.max_retries, int)
            or self.max_retries < 0
        ):
            raise ValueError("max_retries must be a non-negative integer")
        for name, value in (
            ("initial_backoff_seconds", self.initial_backoff_seconds),
            ("max_backoff_seconds", self.max_backoff_seconds),
            ("rate_limit_floor_seconds", self.rate_limit_floor_seconds),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number")
        if self.initial_backoff_seconds <= 0:
            raise ValueError("initial_backoff_seconds must be positive")
        if self.max_backoff_seconds < self.initial_backoff_seconds:
            raise ValueError(
                "max_backoff_seconds must be >= initial_backoff_seconds"
            )
        if self.rate_limit_floor_seconds < 0:
            raise ValueError("rate_limit_floor_seconds must be non-negative")

    @classmethod
    def from_max_attempts(
        cls,
        max_attempts: int,
        *,
        initial_backoff_seconds: float = 2.0,
        max_backoff_seconds: float = 60.0,
        rate_limit_floor_seconds: float = 30.0,
    ) -> RetryPolicy:
        """Build a policy from a total-attempt count without off-by-one ambiguity."""

        if (
            isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or max_attempts <= 0
        ):
            raise ValueError("max_attempts must be a positive integer")
        return cls(
            max_retries=max_attempts - 1,
            initial_backoff_seconds=initial_backoff_seconds,
            max_backoff_seconds=max_backoff_seconds,
            rate_limit_floor_seconds=rate_limit_floor_seconds,
        )

    @property
    def max_attempts(self) -> int:
        """Total attempts, including the initial request."""

        return self.max_retries + 1


class JsonHttpClient:
    """Fetch JSON with deterministic disk caching and bounded retries.

    Cache entries contain the unmodified decoded response body. A malformed
    cache entry is treated as an error instead of being silently overwritten.
    """

    _TRANSIENT_STATUS = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        *,
        cache_dir: str | Path,
        user_agent: str,
        timeout_seconds: float = 60.0,
        retry_policy: RetryPolicy | None = None,
        request_gate: SerialRequestGate | None = None,
    ) -> None:
        if not user_agent.strip():
            raise ValueError("user_agent must not be empty")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if retry_policy is not None and not isinstance(retry_policy, RetryPolicy):
            raise TypeError("retry_policy must be a RetryPolicy or None")
        if request_gate is not None and not isinstance(request_gate, SerialRequestGate):
            raise TypeError("request_gate must be a SerialRequestGate or None")
        self.cache_dir = Path(cache_dir)
        self.user_agent = user_agent.strip()
        self.timeout_seconds = float(timeout_seconds)
        self.retry_policy = retry_policy or RetryPolicy()
        self.request_gate = request_gate
        self.last_request_info: dict[str, Any] | None = None

    def get_json(
        self,
        url: str,
        *,
        params: Mapping[str, object] | None = None,
        cache_key: str,
        headers: Mapping[str, str] | None = None,
        refresh: bool = False,
    ) -> Any:
        """Return decoded JSON, preferring an existing immutable cache entry."""

        if not url.startswith("https://"):
            raise ValueError(f"Only HTTPS requests are allowed: {url!r}")
        if not cache_key.strip():
            raise ValueError("cache_key must not be empty")

        cache_path = self._cache_path(cache_key)
        if cache_path.is_file() and not refresh:
            payload = self._read_cache(cache_path)
            cached_at = datetime.fromtimestamp(
                cache_path.stat().st_mtime, tz=timezone.utc
            ).isoformat().replace("+00:00", "Z")
            self.last_request_info = {
                "cache_hit": True,
                "network_attempts": 0,
                "recorded_at": cached_at,
                "cache_path": str(cache_path),
            }
            return payload

        request_url = self._build_url(url, params)
        request_headers = {
            "Accept": "application/json",
            "User-Agent": self.user_agent,
        }
        if headers:
            request_headers.update(headers)

        attempts = self.retry_policy.max_attempts
        for attempt in range(attempts):
            try:
                payload = self._request_once(request_url, request_headers)
            except HTTPError as error:
                if error.code not in self._TRANSIENT_STATUS:
                    message = error.headers.get("message", "")
                    suffix = f"; server message: {message}" if message else ""
                    raise HttpRequestError(
                        f"HTTP {error.code} for {request_url}{suffix}"
                    ) from error
                if attempt + 1 >= attempts:
                    raise HttpRequestError(
                        f"HTTP {error.code} for {request_url} after {attempts} attempts"
                    ) from error
                self._sleep_before_retry(error, attempt)
            except (URLError, TimeoutError, OSError) as error:
                if attempt + 1 >= attempts:
                    raise HttpRequestError(
                        f"Request failed for {request_url} after {attempts} attempts: "
                        f"{error}"
                    ) from error
                self._sleep_before_retry(None, attempt)
            else:
                self._write_cache(cache_path, payload)
                self.last_request_info = {
                    "cache_hit": False,
                    "network_attempts": attempt + 1,
                    "recorded_at": datetime.now(timezone.utc)
                    .isoformat()
                    .replace("+00:00", "Z"),
                    "cache_path": str(cache_path),
                }
                return payload

        raise AssertionError("unreachable retry loop")

    def _request_once(self, url: str, headers: Mapping[str, str]) -> Any:
        request = Request(url, headers=dict(headers), method="GET")
        gate = self.request_gate
        if gate is None:
            return self._open_and_decode(request)
        with gate.slot():
            return self._open_and_decode(request)

    def _open_and_decode(self, request: Request) -> Any:
        with urlopen(request, timeout=self.timeout_seconds) as response:
            body = response.read()
        try:
            return json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise HttpRequestError(
                f"Response from {request.full_url} is not valid UTF-8 JSON"
            ) from error

    def _sleep_before_retry(
        self,
        error: HTTPError | None,
        attempt: int,
    ) -> None:
        exponential = min(
            self.retry_policy.initial_backoff_seconds * (2**attempt),
            self.retry_policy.max_backoff_seconds,
        )
        if error is None or error.code != 429:
            time.sleep(exponential)
            return
        retry_after = _parse_retry_after(error.headers.get("Retry-After"))
        time.sleep(
            max(
                exponential,
                retry_after or 0.0,
                self.retry_policy.rate_limit_floor_seconds,
            )
        )

    def _cache_path(self, cache_key: str) -> Path:
        normalized = cache_key.strip()
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
        prefix = "".join(
            character if character.isalnum() or character in "-_." else "_"
            for character in normalized
        ).strip("._")
        prefix = prefix[:80] or "response"
        return self.cache_dir / f"{prefix}-{digest}.json"

    @staticmethod
    def _build_url(url: str, params: Mapping[str, object] | None) -> str:
        if not params:
            return url
        query = urlencode(params, doseq=True, safe=",")
        separator = "&" if "?" in url else "?"
        return f"{url}{separator}{query}"

    @staticmethod
    def _read_cache(path: Path) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise CacheFormatError(f"Invalid JSON cache entry: {path}") from error

    def _write_cache(self, path: Path, payload: Any) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.cache_dir,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
                temporary_path = Path(handle.name)
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()


def _parse_retry_after(value: str | None) -> float | None:
    """Parse an HTTP Retry-After value as a non-negative delay."""

    if not value:
        return None
    stripped = value.strip()
    try:
        return max(0.0, float(stripped))
    except ValueError:
        pass
    try:
        parsed = parsedate_to_datetime(stripped)
    except (TypeError, ValueError, OverflowError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return max(0.0, (parsed - datetime.now(timezone.utc)).total_seconds())
