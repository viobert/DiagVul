from __future__ import annotations

import json
from email.message import Message
from urllib.error import HTTPError

import pytest

from diagvul.collection.http import (
    CacheFormatError,
    HttpRequestError,
    JsonHttpClient,
    RetryPolicy,
)


class _Response:
    def __init__(self, payload: object) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


def test_json_client_caches_response_and_sends_required_headers(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def fake_urlopen(request, timeout):
        calls.append((request, timeout))
        return _Response({"ok": True})

    monkeypatch.setattr("diagvul.collection.http.urlopen", fake_urlopen)
    client = JsonHttpClient(
        cache_dir=tmp_path,
        user_agent="offline-test/1.0",
        timeout_seconds=12,
    )

    first = client.get_json(
        "https://example.test/data",
        params={"ids": "a,b"},
        cache_key="fixture",
        headers={"X-Test": "yes"},
    )
    second = client.get_json(
        "https://example.test/data",
        params={"ids": "different"},
        cache_key="fixture",
    )

    assert first == {"ok": True}
    assert second == first
    assert len(calls) == 1
    request, timeout = calls[0]
    assert request.full_url == "https://example.test/data?ids=a,b"
    assert request.get_header("User-agent") == "offline-test/1.0"
    assert request.get_header("Accept") == "application/json"
    assert request.get_header("X-test") == "yes"
    assert timeout == 12
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_json_client_retries_429_using_retry_after(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = 0
    sleeps: list[float] = []

    def fake_urlopen(request, timeout):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            headers = Message()
            headers["Retry-After"] = "40"
            raise HTTPError(request.full_url, 429, "limited", headers, None)
        return _Response({"ok": True})

    monkeypatch.setattr("diagvul.collection.http.urlopen", fake_urlopen)
    monkeypatch.setattr("diagvul.collection.http.time.sleep", sleeps.append)
    client = JsonHttpClient(
        cache_dir=tmp_path,
        user_agent="offline-test/1.0",
        retry_policy=RetryPolicy(max_retries=1),
    )

    assert client.get_json(
        "https://example.test/data", cache_key="rate-limit"
    ) == {"ok": True}
    assert attempts == 2
    assert sleeps == [40.0]


def test_json_client_uses_configured_attempt_and_backoff_values(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = 0
    sleeps: list[float] = []

    def fake_urlopen(request, timeout):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise HTTPError(request.full_url, 503, "unavailable", Message(), None)
        return _Response({"ok": True})

    monkeypatch.setattr("diagvul.collection.http.urlopen", fake_urlopen)
    monkeypatch.setattr("diagvul.collection.http.time.sleep", sleeps.append)
    policy = RetryPolicy.from_max_attempts(
        3,
        initial_backoff_seconds=7,
        max_backoff_seconds=10,
        rate_limit_floor_seconds=45,
    )
    client = JsonHttpClient(
        cache_dir=tmp_path,
        user_agent="offline-test/1.0",
        retry_policy=policy,
    )

    assert client.get_json(
        "https://example.test/data", cache_key="custom-backoff"
    ) == {"ok": True}
    assert attempts == policy.max_attempts == 3
    assert sleeps == [7, 10]


def test_json_client_does_not_retry_other_4xx(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = 0

    def fake_urlopen(request, timeout):
        nonlocal attempts
        attempts += 1
        headers = Message()
        headers["message"] = "invalid parameter"
        raise HTTPError(request.full_url, 400, "bad request", headers, None)

    monkeypatch.setattr("diagvul.collection.http.urlopen", fake_urlopen)
    client = JsonHttpClient(cache_dir=tmp_path, user_agent="offline-test/1.0")

    with pytest.raises(HttpRequestError, match="invalid parameter"):
        client.get_json("https://example.test/data", cache_key="bad-request")
    assert attempts == 1


def test_json_client_rejects_corrupt_cache(tmp_path) -> None:
    client = JsonHttpClient(cache_dir=tmp_path, user_agent="offline-test/1.0")
    cache_path = client._cache_path("corrupt")
    cache_path.write_text("not-json", encoding="utf-8")

    with pytest.raises(CacheFormatError):
        client.get_json("https://example.test/data", cache_key="corrupt")


def test_json_client_rejects_plain_http(tmp_path) -> None:
    client = JsonHttpClient(cache_dir=tmp_path, user_agent="offline-test/1.0")

    with pytest.raises(ValueError, match="Only HTTPS"):
        client.get_json("http://example.test/data", cache_key="unsafe")
