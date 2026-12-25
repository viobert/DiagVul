"""Resolve abbreviated Git commit ids through GitHub's official REST API.

The collector normally prefers Git's native transport.  Git cannot resolve an
abbreviated object id that is not advertised by a remote, however, so this
small client is limited to that one gap: mapping a 7--39 character GitHub
commit prefix to the corresponding full 40 character SHA.

Only GitHub's official API host is contacted.  Successful response bytes and
rate-limit headers are retained verbatim so callers can store the resolution
as acquisition evidence instead of trusting an unrecorded API lookup.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from types import MappingProxyType
from typing import Mapping
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from diagvul.collection.http import RetryPolicy, SerialRequestGate


GITHUB_API_ROOT = "https://api.github.com"
GITHUB_API_VERSION = "2022-11-28"
GITHUB_SHA_MEDIA_TYPE = "application/vnd.github.sha"
GITHUB_PUBLIC_MIN_INTERVAL_SECONDS = 1.5

_OWNER = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?"
_REPOSITORY = r"[A-Za-z0-9._-]{1,100}"
_CANONICAL_REPOSITORY_URL = re.compile(
    rf"^https://github\.com/(?P<owner>{_OWNER})/(?P<repository>{_REPOSITORY})\.git$"
)
_ABBREVIATED_SHA = re.compile(r"^[0-9a-fA-F]{7,39}$")
_FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
_TRANSIENT_STATUS = frozenset({500, 502, 503, 504})
_RATE_LIMIT_HEADER_NAMES = frozenset(
    {
        "retry-after",
        "x-ratelimit-limit",
        "x-ratelimit-remaining",
        "x-ratelimit-reset",
        "x-ratelimit-resource",
        "x-ratelimit-used",
    }
)
_MAX_RESPONSE_BYTES = 4_096


class _RejectRedirectHandler(HTTPRedirectHandler):
    """Fail closed on redirects so credentials never cross request origins."""

    def redirect_request(
        self,
        req: Request,
        fp: object,
        code: int,
        msg: str,
        headers: object,
        newurl: str,
    ) -> None:
        return None


_NO_REDIRECT_OPENER = build_opener(_RejectRedirectHandler())

# A process-wide floor prevents separately constructed clients from multiplying
# the public request rate.  Authenticated requests retain the same conservative
# floor; a token raises GitHub's quota but is not treated as permission to burst.
_GITHUB_REQUEST_GATE = SerialRequestGate(GITHUB_PUBLIC_MIN_INTERVAL_SECONDS)


class GithubResolutionError(RuntimeError):
    """Typed GitHub resolution failure suitable for acquisition state files."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
        context: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds
        # Never place request headers in this mapping: they may contain a token.
        self.context = dict(context or {})


@dataclass(frozen=True)
class GitHubApiResponse:
    """One received HTTP response, including bytes needed for provenance."""

    request_url: str
    status_code: int
    raw_bytes: bytes
    rate_limit_headers: Mapping[str, str]
    network_attempt: int
    recorded_at: str


@dataclass(frozen=True)
class GitHubCommitResolution:
    """Verified mapping from one abbreviated id to a full Git commit SHA."""

    repository_url: str
    requested_sha: str
    resolved_sha: str
    raw_response: bytes
    request_url: str
    request_info: dict[str, object]



class GitHubCommitClient:
    """Conservative client for GitHub's official "Get a commit" endpoint."""

    def __init__(
        self,
        *,
        token: str | None = None,
        user_agent: str = "DiagVul-cvedata_collect/0.1 (academic research)",
        timeout_seconds: float = 30.0,
        request_interval_seconds: float = GITHUB_PUBLIC_MIN_INTERVAL_SECONDS,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        if token is not None:
            if not isinstance(token, str) or not token.strip():
                raise ValueError("token must be a non-empty string when provided")
            if token != token.strip() or "\r" in token or "\n" in token:
                raise ValueError("token must not contain surrounding whitespace or newlines")
        if not isinstance(user_agent, str) or not user_agent.strip():
            raise ValueError("user_agent must not be empty")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or not 0 < float(timeout_seconds) <= 300
        ):
            raise ValueError("timeout_seconds must be finite and between 0 and 300")
        if (
            isinstance(request_interval_seconds, bool)
            or not isinstance(request_interval_seconds, (int, float))
            or not math.isfinite(request_interval_seconds)
            or float(request_interval_seconds) < GITHUB_PUBLIC_MIN_INTERVAL_SECONDS
        ):
            raise ValueError(
                "request_interval_seconds must be finite and at least "
                f"{GITHUB_PUBLIC_MIN_INTERVAL_SECONDS}"
            )
        if retry_policy is not None and not isinstance(retry_policy, RetryPolicy):
            raise TypeError("retry_policy must be a RetryPolicy or None")

        self._token = token
        self.user_agent = user_agent.strip()
        self.timeout_seconds = float(timeout_seconds)
        self.retry_policy = retry_policy or RetryPolicy()
        self._request_gate = SerialRequestGate(
            float(request_interval_seconds), shared_gate=_GITHUB_REQUEST_GATE
        )
        self.last_response: GitHubApiResponse | None = None

    def resolve(
        self,
        repository_url: str,
        abbreviated_sha: str,
    ) -> GitHubCommitResolution:
        """Resolve one 7--39 digit hexadecimal prefix and verify the result.

        ``repository_url`` must already be the canonical Git transport URL
        ``https://github.com/{owner}/{repo}.git``.  This intentionally rejects
        web commit URLs, alternate hosts, credentials, query strings, and
        redirects supplied by callers.
        """

        owner, repository = _validate_repository_url(repository_url)
        requested_commit = _validate_abbreviated_sha(abbreviated_sha)
        request_url = (
            f"{GITHUB_API_ROOT}/repos/{owner}/{repository}/commits/"
            f"{requested_commit}"
        )
        headers = {
            "Accept": GITHUB_SHA_MEDIA_TYPE,
            "User-Agent": self.user_agent,
            "X-GitHub-Api-Version": GITHUB_API_VERSION,
        }
        if self._token is not None:
            headers["Authorization"] = f"Bearer {self._token}"

        self.last_response = None
        max_attempts = self.retry_policy.max_attempts
        for attempt_index in range(max_attempts):
            attempt = attempt_index + 1
            request = Request(request_url, headers=headers, method="GET")
            try:
                with self._request_gate.slot():
                    status_code, raw_bytes, response_headers = self._request_once(
                        request
                    )
            except HTTPError as error:
                raw_bytes = _read_bounded_error_body(error)
                rate_headers = _rate_limit_headers(error.headers)
                self.last_response = _response_record(
                    request_url=request_url,
                    status_code=error.code,
                    raw_bytes=raw_bytes,
                    rate_limit_headers=rate_headers,
                    attempt=attempt,
                )
                if _is_rate_limit_response(error.code, rate_headers):
                    suggested_delay = _rate_limit_delay(
                        rate_headers, now_epoch=time.time()
                    )
                    if suggested_delay is None:
                        suggested_delay = (
                            self.retry_policy.rate_limit_floor_seconds
                        )
                    raise GithubResolutionError(
                        "rate_limited",
                        f"GitHub API returned HTTP {error.code}",
                        retryable=True,
                        status_code=error.code,
                        retry_after_seconds=suggested_delay,
                        context={
                            "repository_url": repository_url,
                            "abbreviated_sha": requested_commit,
                            "rate_limit_headers": dict(rate_headers),
                            "network_attempts": attempt,
                        },
                    ) from error
                if error.code == 401:
                    raise GithubResolutionError(
                        "authentication_failed",
                        "GitHub API authentication failed with HTTP 401",
                        retryable=True,
                        status_code=error.code,
                        context={
                            "repository_url": repository_url,
                            "abbreviated_sha": requested_commit,
                            "network_attempts": attempt,
                        },
                    ) from error
                if error.code in _TRANSIENT_STATUS:
                    if attempt >= max_attempts:
                        raise GithubResolutionError(
                            "service_unavailable",
                            f"GitHub API returned HTTP {error.code} after "
                            f"{attempt} attempt(s)",
                            retryable=True,
                            status_code=error.code,
                            context={
                                "repository_url": repository_url,
                                "abbreviated_sha": requested_commit,
                                "network_attempts": attempt,
                            },
                        ) from error
                    self._sleep_before_retry(attempt_index)
                    continue
                if 300 <= error.code < 400:
                    code = "redirect_rejected"
                elif error.code == 404:
                    code = "commit_not_found"
                else:
                    code = "http_rejected"
                raise GithubResolutionError(
                    code,
                    f"GitHub API returned HTTP {error.code}",
                    retryable=False,
                    status_code=error.code,
                    context={
                        "repository_url": repository_url,
                        "abbreviated_sha": requested_commit,
                        "network_attempts": attempt,
                    },
                ) from error
            except (URLError, TimeoutError, OSError) as error:
                if attempt >= max_attempts:
                    raise GithubResolutionError(
                        "transport_failed",
                        f"GitHub API request failed after {attempt} attempt(s): "
                        f"{error}",
                        retryable=True,
                        context={
                            "repository_url": repository_url,
                            "abbreviated_sha": requested_commit,
                            "network_attempts": attempt,
                        },
                    ) from error
                self._sleep_before_retry(attempt_index)
                continue

            rate_headers = _rate_limit_headers(response_headers)
            self.last_response = _response_record(
                request_url=request_url,
                status_code=status_code,
                raw_bytes=raw_bytes,
                rate_limit_headers=rate_headers,
                attempt=attempt,
            )
            if status_code != 200:
                raise GithubResolutionError(
                    "unexpected_status",
                    f"GitHub API returned unexpected HTTP {status_code}",
                    retryable=False,
                    status_code=status_code,
                    context={
                        "repository_url": repository_url,
                        "abbreviated_sha": requested_commit,
                    },
                )
            resolved_commit = _validate_response_sha(raw_bytes, requested_commit)
            return GitHubCommitResolution(
                repository_url=repository_url,
                requested_sha=requested_commit,
                resolved_sha=resolved_commit,
                raw_response=self.last_response.raw_bytes,
                request_url=request_url,
                request_info=_request_info(
                    self.last_response,
                    authenticated=self._token is not None,
                ),
            )

        raise AssertionError("unreachable retry loop")

    @property
    def effective_request_interval_seconds(self) -> float:
        """Return the effective local/process-wide request interval."""

        return self._request_gate.effective_min_interval_seconds

    @property
    def authenticated(self) -> bool:
        """Report authentication mode without exposing the configured token."""

        return self._token is not None

    @property
    def last_rate_limit_headers(self) -> dict[str, str] | None:
        """Return a defensive copy of the last response's quota headers."""

        if self.last_response is None:
            return None
        return dict(self.last_response.rate_limit_headers)

    @property
    def last_raw_bytes(self) -> bytes | None:
        """Return the exact last response bytes for evidence persistence."""

        if self.last_response is None:
            return None
        return self.last_response.raw_bytes

    def _request_once(self, request: Request) -> tuple[int, bytes, Mapping[str, str]]:
        with _NO_REDIRECT_OPENER.open(
            request, timeout=self.timeout_seconds
        ) as response:
            raw_bytes = response.read(_MAX_RESPONSE_BYTES + 1)
            if len(raw_bytes) > _MAX_RESPONSE_BYTES:
                raise GithubResolutionError(
                    "response_too_large",
                    "GitHub SHA response exceeded the bounded response size",
                    retryable=False,
                    status_code=getattr(response, "status", None),
                    context={"limit_bytes": _MAX_RESPONSE_BYTES},
                )
            status = getattr(response, "status", None)
            if status is None:
                status = response.getcode()
            return int(status), raw_bytes, response.headers

    def _sleep_before_retry(self, attempt_index: int) -> None:
        exponential = min(
            self.retry_policy.initial_backoff_seconds * (2**attempt_index),
            self.retry_policy.max_backoff_seconds,
        )
        time.sleep(exponential)


def _validate_repository_url(repository_url: str) -> tuple[str, str]:
    if not isinstance(repository_url, str):
        raise TypeError("repository_url must be a string")
    match = _CANONICAL_REPOSITORY_URL.fullmatch(repository_url)
    if match is None:
        raise ValueError(
            "repository_url must be canonical "
            "https://github.com/{owner}/{repo}.git"
        )
    owner = match.group("owner")
    repository = match.group("repository")
    if repository in {".", ".."}:
        raise ValueError("repository_url contains an invalid repository name")
    return owner, repository


def _validate_abbreviated_sha(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("abbreviated_sha must be a string")
    if _ABBREVIATED_SHA.fullmatch(value) is None:
        raise ValueError("abbreviated_sha must be a 7-39 character hexadecimal SHA")
    return value.lower()


def _validate_response_sha(raw_bytes: bytes, requested_commit: str) -> str:
    try:
        value = raw_bytes.decode("ascii").strip()
    except UnicodeDecodeError as error:
        raise GithubResolutionError(
            "invalid_response",
            "GitHub SHA response is not ASCII",
            retryable=False,
        ) from error
    if _FULL_SHA.fullmatch(value) is None:
        raise GithubResolutionError(
            "invalid_response",
            "GitHub SHA response is not a full lowercase 40 character SHA",
            retryable=False,
            context={"response_length": len(raw_bytes)},
        )
    if not value.startswith(requested_commit):
        raise GithubResolutionError(
            "sha_prefix_mismatch",
            "GitHub returned a commit that does not start with the requested prefix",
            retryable=False,
            context={
                "abbreviated_sha": requested_commit,
                "resolved_sha": value,
            },
        )
    return value


def _response_record(
    *,
    request_url: str,
    status_code: int,
    raw_bytes: bytes,
    rate_limit_headers: Mapping[str, str],
    attempt: int,
) -> GitHubApiResponse:
    return GitHubApiResponse(
        request_url=request_url,
        status_code=status_code,
        raw_bytes=bytes(raw_bytes),
        rate_limit_headers=MappingProxyType(dict(rate_limit_headers)),
        network_attempt=attempt,
        recorded_at=datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
    )


def _request_info(
    response: GitHubApiResponse,
    *,
    authenticated: bool,
) -> dict[str, object]:
    # Keep this JSON-serializable so acquisition state can persist it directly.
    return {
        "cache_hit": False,
        "network_attempts": response.network_attempt,
        "recorded_at": response.recorded_at,
        "status_code": response.status_code,
        "rate_limit_headers": dict(response.rate_limit_headers),
        "authenticated": authenticated,
    }


def _rate_limit_headers(headers: object) -> dict[str, str]:
    if headers is None or not hasattr(headers, "items"):
        return {}
    result: dict[str, str] = {}
    for raw_name, raw_value in headers.items():
        name = str(raw_name).lower()
        if name in _RATE_LIMIT_HEADER_NAMES:
            result[name] = str(raw_value)
    return dict(sorted(result.items()))


def _is_rate_limit_response(
    status_code: int,
    headers: Mapping[str, str],
) -> bool:
    if status_code == 429:
        return True
    if status_code != 403:
        return False
    return (
        "retry-after" in headers
        or headers.get("x-ratelimit-remaining", "").strip() == "0"
    )


def _rate_limit_delay(
    headers: Mapping[str, str],
    *,
    now_epoch: float,
) -> float | None:
    delays: list[float] = []
    retry_after = _parse_retry_after(headers.get("retry-after"), now_epoch=now_epoch)
    if retry_after is not None:
        delays.append(retry_after)
    reset = headers.get("x-ratelimit-reset")
    if reset:
        try:
            reset_epoch = float(reset.strip())
        except ValueError:
            pass
        else:
            if math.isfinite(reset_epoch):
                delays.append(max(0.0, reset_epoch - now_epoch))
    return max(delays) if delays else None


def _parse_retry_after(value: str | None, *, now_epoch: float) -> float | None:
    if not value:
        return None
    stripped = value.strip()
    try:
        delay = float(stripped)
    except ValueError:
        try:
            parsed = parsedate_to_datetime(stripped)
        except (TypeError, ValueError, OverflowError):
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        delay = parsed.timestamp() - now_epoch
    if not math.isfinite(delay):
        return None
    return max(0.0, delay)


def _read_bounded_error_body(error: HTTPError) -> bytes:
    try:
        body = error.read(_MAX_RESPONSE_BYTES + 1)
    except (AttributeError, OSError, ValueError):
        return b""
    if len(body) > _MAX_RESPONSE_BYTES:
        return body[:_MAX_RESPONSE_BYTES]
    return body


__all__ = [
    "GITHUB_API_ROOT",
    "GITHUB_API_VERSION",
    "GITHUB_PUBLIC_MIN_INTERVAL_SECONDS",
    "GITHUB_SHA_MEDIA_TYPE",
    "GithubResolutionError",
    "GitHubApiResponse",
    "GitHubCommitClient",
    "GitHubCommitResolution",
]
