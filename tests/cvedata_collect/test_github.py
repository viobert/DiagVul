from __future__ import annotations

from email.message import Message
from io import BytesIO
from urllib.error import HTTPError
from urllib.request import Request

import pytest

import diagvul.collection.sources.github as github_module
from diagvul.collection.http import RetryPolicy, SerialRequestGate
from diagvul.collection.sources.github import (
    GITHUB_PUBLIC_MIN_INTERVAL_SECONDS,
    GithubResolutionError,
    GitHubCommitClient,
)


class _Response:
    def __init__(
        self,
        body: bytes,
        *,
        status: int = 200,
        headers: Message | None = None,
    ) -> None:
        self._body = body
        self.status = status
        self.headers = headers or Message()

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        return self._body if size < 0 else self._body[:size]

    def getcode(self) -> int:
        return self.status


class _FailingOpener:
    def open(self, *_args: object, **_kwargs: object) -> object:
        pytest.fail("unexpected network request")


class _StaticOpener:
    def __init__(self, response: _Response) -> None:
        self.response = response

    def open(self, *_args: object, **_kwargs: object) -> _Response:
        return self.response


@pytest.fixture(autouse=True)
def _fresh_process_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        github_module,
        "_GITHUB_REQUEST_GATE",
        SerialRequestGate(GITHUB_PUBLIC_MIN_INTERVAL_SECONDS),
    )


def test_resolve_uses_official_sha_media_type_and_exposes_raw_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested = "ABCDEF1"
    resolved = "abcdef1234567890abcdef1234567890abcdef12"
    raw_response = f"{resolved}\n".encode("ascii")
    response_headers = Message()
    response_headers["X-RateLimit-Limit"] = "5000"
    response_headers["X-RateLimit-Remaining"] = "4999"
    calls: list[tuple[object, float]] = []

    def fake_urlopen(request, timeout):
        calls.append((request, timeout))
        return _Response(raw_response, headers=response_headers)

    monkeypatch.setattr(github_module._NO_REDIRECT_OPENER, "open", fake_urlopen)
    client = GitHubCommitClient(
        token="github_pat_test-only",
        user_agent="offline-test/1.0",
        timeout_seconds=17,
    )

    result = client.resolve("https://github.com/Example/Project.git", requested)

    assert result.repository_url == "https://github.com/Example/Project.git"
    assert result.requested_sha == "abcdef1"
    assert result.resolved_sha == resolved
    assert result.raw_response == raw_response
    assert result.request_url == (
        "https://api.github.com/repos/Example/Project/commits/abcdef1"
    )
    assert result.request_info["cache_hit"] is False
    assert result.request_info["network_attempts"] == 1
    assert result.request_info["status_code"] == 200
    assert result.request_info["authenticated"] is True
    assert dict(result.request_info["rate_limit_headers"]) == {
        "x-ratelimit-limit": "5000",
        "x-ratelimit-remaining": "4999",
    }
    assert client.last_raw_bytes == raw_response
    assert client.last_rate_limit_headers == {
        "x-ratelimit-limit": "5000",
        "x-ratelimit-remaining": "4999",
    }
    assert client.authenticated is True

    assert len(calls) == 1
    request, timeout = calls[0]
    assert request.full_url == result.request_url
    assert request.get_header("Accept") == "application/vnd.github.sha"
    assert request.get_header("Authorization") == "Bearer github_pat_test-only"
    assert request.get_header("User-agent") == "offline-test/1.0"
    assert request.get_header("X-github-api-version") == "2022-11-28"
    assert timeout == 17


@pytest.mark.parametrize("status_code", [301, 302, 303, 307, 308])
def test_github_opener_rejects_every_http_redirect_before_token_forwarding(
    status_code: int,
) -> None:
    redirect_handlers = [
        item
        for item in github_module._NO_REDIRECT_OPENER.handlers
        if isinstance(item, github_module.HTTPRedirectHandler)
    ]
    assert len(redirect_handlers) == 1
    handler = redirect_handlers[0]
    assert isinstance(handler, github_module._RejectRedirectHandler)
    original = Request(
        "https://api.github.com/repos/owner/repo/commits/abcdef1",
        headers={"Authorization": "Bearer test-only-token"},
    )

    redirected = handler.redirect_request(
        original,
        BytesIO(b""),
        status_code,
        "redirect",
        Message(),
        "https://attacker.invalid/steal",
    )

    assert redirected is None


@pytest.mark.parametrize(
    "repository_url",
    [
        "http://github.com/owner/repo.git",
        "https://api.github.com/owner/repo.git",
        "https://github.com/owner/repo",
        "https://github.com/owner/repo.git/",
        "https://github.com/owner/repo.git?ref=main",
        "https://github.com/owner/nested/repo.git",
        "https://user@github.com/owner/repo.git",
        "https://github.com/owner/re%70o.git",
    ],
)
def test_resolve_rejects_noncanonical_repository_urls_before_network(
    repository_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        github_module,
        "_NO_REDIRECT_OPENER",
        _FailingOpener(),
    )
    client = GitHubCommitClient()

    with pytest.raises(ValueError, match="repository_url must be canonical"):
        client.resolve(repository_url, "abcdef1")


@pytest.mark.parametrize(
    "abbreviated_sha",
    ["abcdef", "a" * 40, "abcdeg1", " abcdef1", "abcdef1\n"],
)
def test_resolve_rejects_non_abbreviated_hex_before_network(
    abbreviated_sha: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        github_module,
        "_NO_REDIRECT_OPENER",
        _FailingOpener(),
    )
    client = GitHubCommitClient()

    with pytest.raises(ValueError, match="7-39"):
        client.resolve("https://github.com/owner/repo.git", abbreviated_sha)


@pytest.mark.parametrize(
    ("raw_response", "error_code"),
    [
        (b"not-a-sha", "invalid_response"),
        (b'"abcdef1234567890abcdef1234567890abcdef12"', "invalid_response"),
        (b"ABCDEF1234567890ABCDEF1234567890ABCDEF12", "invalid_response"),
        (b"1234567890abcdef1234567890abcdef12345678", "sha_prefix_mismatch"),
    ],
)
def test_resolve_strictly_validates_full_sha_and_prefix(
    raw_response: bytes,
    error_code: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        github_module,
        "_NO_REDIRECT_OPENER",
        _StaticOpener(_Response(raw_response)),
    )
    client = GitHubCommitClient()

    with pytest.raises(GithubResolutionError) as raised:
        client.resolve("https://github.com/owner/repo.git", "abcdef1")

    assert raised.value.code == error_code
    assert raised.value.retryable is False
    assert client.last_raw_bytes == raw_response


@pytest.mark.parametrize("status_code", [403, 429])
def test_rate_limit_returns_recorded_response_without_internal_retry(
    status_code: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    headers = Message()
    headers["Retry-After"] = "120"
    headers["X-RateLimit-Remaining"] = "0"
    headers["X-RateLimit-Reset"] = "1200"
    body = b'{"message":"API rate limit exceeded"}'

    attempts = 0
    sleeps: list[float] = []

    def fake_urlopen(request, timeout):
        nonlocal attempts
        attempts += 1
        raise HTTPError(
            request.full_url,
            status_code,
            "rate limited",
            headers,
            BytesIO(body),
        )

    monkeypatch.setattr(github_module._NO_REDIRECT_OPENER, "open", fake_urlopen)
    monkeypatch.setattr(github_module.time, "time", lambda: 1000.0)
    monkeypatch.setattr(github_module.time, "sleep", sleeps.append)
    client = GitHubCommitClient(retry_policy=RetryPolicy(max_retries=1))
    # Exercise retry eligibility while isolating the separately tested pacing gate.
    client._request_gate = SerialRequestGate(0)

    with pytest.raises(GithubResolutionError) as raised:
        client.resolve("https://github.com/owner/repo.git", "abcdef1")

    assert attempts == 1
    assert sleeps == []
    error = raised.value
    assert error.code == "rate_limited"
    assert error.retryable is True
    assert error.status_code == status_code
    assert error.retry_after_seconds == 200.0
    assert error.context["network_attempts"] == 1
    assert "github_pat" not in repr(error.context)
    assert client.last_raw_bytes == body
    assert client.last_rate_limit_headers == {
        "retry-after": "120",
        "x-ratelimit-remaining": "0",
        "x-ratelimit-reset": "1200",
    }


def test_429_is_always_rate_limited_even_without_rate_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_urlopen(request, timeout):
        raise HTTPError(request.full_url, 429, "limited", Message(), BytesIO(b""))

    monkeypatch.setattr(github_module._NO_REDIRECT_OPENER, "open", fake_urlopen)
    client = GitHubCommitClient(retry_policy=RetryPolicy(max_retries=3))
    client._request_gate = SerialRequestGate(0)

    with pytest.raises(GithubResolutionError) as raised:
        client.resolve("https://github.com/owner/repo.git", "abcdef1")

    assert raised.value.code == "rate_limited"
    assert raised.value.retryable is True
    assert raised.value.retry_after_seconds == 30.0
    assert raised.value.context["network_attempts"] == 1


def test_403_without_rate_limit_signal_is_not_misclassified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    headers = Message()
    headers["X-RateLimit-Remaining"] = "42"

    def fake_urlopen(request, timeout):
        raise HTTPError(request.full_url, 403, "forbidden", headers, BytesIO(b""))

    monkeypatch.setattr(github_module._NO_REDIRECT_OPENER, "open", fake_urlopen)
    client = GitHubCommitClient(retry_policy=RetryPolicy(max_retries=3))

    with pytest.raises(GithubResolutionError) as raised:
        client.resolve("https://github.com/owner/repo.git", "abcdef1")

    assert raised.value.code == "http_rejected"
    assert raised.value.retryable is False
    assert raised.value.context["network_attempts"] == 1


@pytest.mark.parametrize(
    ("header_name", "header_value"),
    [("Retry-After", "60"), ("X-RateLimit-Remaining", "0")],
)
def test_403_rate_limit_signals_are_independently_sufficient(
    header_name: str,
    header_value: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    headers = Message()
    headers[header_name] = header_value

    def fake_urlopen(request, timeout):
        raise HTTPError(request.full_url, 403, "limited", headers, BytesIO(b""))

    monkeypatch.setattr(github_module._NO_REDIRECT_OPENER, "open", fake_urlopen)
    client = GitHubCommitClient(retry_policy=RetryPolicy(max_retries=3))

    with pytest.raises(GithubResolutionError) as raised:
        client.resolve("https://github.com/owner/repo.git", "abcdef1")

    assert raised.value.code == "rate_limited"
    assert raised.value.retryable is True
    assert raised.value.context["network_attempts"] == 1
    if header_name == "Retry-After":
        assert raised.value.retry_after_seconds == 60


def test_401_is_retryable_authentication_failure_for_outer_circuit_breaker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    def fake_urlopen(request, timeout):
        nonlocal attempts
        attempts += 1
        raise HTTPError(request.full_url, 401, "unauthorized", Message(), BytesIO(b""))

    monkeypatch.setattr(github_module._NO_REDIRECT_OPENER, "open", fake_urlopen)
    client = GitHubCommitClient(retry_policy=RetryPolicy(max_retries=3))

    with pytest.raises(GithubResolutionError) as raised:
        client.resolve("https://github.com/owner/repo.git", "abcdef1")

    assert attempts == 1
    assert raised.value.code == "authentication_failed"
    assert raised.value.retryable is True
    assert raised.value.status_code == 401
    assert raised.value.context["network_attempts"] == 1


def test_not_found_is_permanent_and_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    def fake_urlopen(request, timeout):
        nonlocal attempts
        attempts += 1
        raise HTTPError(request.full_url, 404, "missing", Message(), BytesIO(b""))

    monkeypatch.setattr(github_module._NO_REDIRECT_OPENER, "open", fake_urlopen)
    client = GitHubCommitClient()

    with pytest.raises(GithubResolutionError) as raised:
        client.resolve("https://github.com/owner/repo.git", "abcdef1")

    assert attempts == 1
    assert raised.value.code == "commit_not_found"
    assert raised.value.retryable is False


def test_public_gate_and_input_bounds_are_conservative() -> None:
    client = GitHubCommitClient()

    assert client.effective_request_interval_seconds >= 1.5
    with pytest.raises(ValueError, match="at least 1.5"):
        GitHubCommitClient(request_interval_seconds=1.49)
    with pytest.raises(ValueError, match="between 0 and 300"):
        GitHubCommitClient(timeout_seconds=float("inf"))
    with pytest.raises(ValueError, match="whitespace"):
        GitHubCommitClient(token=" secret ")
