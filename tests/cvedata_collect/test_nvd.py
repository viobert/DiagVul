from __future__ import annotations

import pytest

import diagvul.collection.http as http_module
import diagvul.collection.sources.nvd as nvd_module
from diagvul.collection.http import RetryPolicy
from diagvul.collection.sources.nvd import NVDClient, NVDResponseError


def test_fetch_by_ids_batches_once_and_preserves_missing_ids(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = NVDClient(tmp_path, api_key="secret", user_agent="offline-test/1.0")
    calls: list[dict] = []

    def fake_get_json(url, **kwargs):
        calls.append({"url": url, **kwargs})
        return {
            "resultsPerPage": 1,
            "startIndex": 0,
            "totalResults": 1,
            "vulnerabilities": [
                {"cve": {"id": "CVE-2025-1234", "weaknesses": []}}
            ],
        }

    monkeypatch.setattr(client._http, "get_json", fake_get_json)
    result = client.fetch_by_ids(
        ["CVE-2025-9999", "CVE-2025-1234", "CVE-2025-1234"]
    )

    assert list(result) == ["CVE-2025-9999", "CVE-2025-1234"]
    assert result["CVE-2025-9999"] is None
    assert result["CVE-2025-1234"]["weaknesses"] == []
    assert len(calls) == 1
    assert calls[0]["url"] == nvd_module.NVD_CVE_API_URL
    assert calls[0]["params"] == {
        "cveIds": "CVE-2025-1234,CVE-2025-9999"
    }
    assert calls[0]["headers"] == {"apiKey": "secret"}


def test_empty_id_list_performs_no_request(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = NVDClient(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("offline test attempted a request")

    monkeypatch.setattr(client._http, "get_json", forbidden)
    assert client.fetch_by_ids([]) == {}


def test_fetch_rejects_more_than_one_hundred_ids_before_request(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = NVDClient(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("offline test attempted a request")

    monkeypatch.setattr(client._http, "get_json", forbidden)
    ids = [f"CVE-2025-{1000 + index}" for index in range(101)]

    with pytest.raises(ValueError, match="at most 100"):
        client.fetch_by_ids(ids)


@pytest.mark.parametrize("value", ["CVE-25-1234", "cve-2025-1234", "CVE-2025-X"])
def test_fetch_rejects_noncanonical_ids(tmp_path, value: str) -> None:
    client = NVDClient(tmp_path)

    with pytest.raises(ValueError, match="Invalid canonical CVE ID"):
        client.fetch_by_ids([value])


def test_fetch_rejects_unrequested_response_id(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = NVDClient(tmp_path)
    monkeypatch.setattr(
        client._http,
        "get_json",
        lambda *args, **kwargs: {
            "vulnerabilities": [{"cve": {"id": "CVE-2025-9999"}}]
        },
    )

    with pytest.raises(NVDResponseError, match="unrequested"):
        client.fetch_by_ids(["CVE-2025-1234"])


@pytest.fixture
def simulated_clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    now = 0.0
    sleeps: list[float] = []

    def sleep(delay: float) -> None:
        nonlocal now
        sleeps.append(delay)
        now += delay

    # Keep the actual global pacing policy; only reset elapsed-time state.
    monkeypatch.setattr(nvd_module._NVD_REQUEST_GATE, "_last_completed_at", None)
    monkeypatch.setattr(http_module.time, "monotonic", lambda: now)
    monkeypatch.setattr(http_module.time, "sleep", sleep)
    return sleeps


def test_client_uses_configured_interval_above_global_floor(
    tmp_path, monkeypatch: pytest.MonkeyPatch, simulated_clock: list[float]
) -> None:
    client = NVDClient(tmp_path, request_interval_seconds=9)
    monkeypatch.setattr(
        client._http,
        "_open_and_decode",
        lambda _request: {"vulnerabilities": []},
    )

    client.fetch_by_ids(["CVE-2025-1234"], refresh=True)
    client.fetch_by_ids(["CVE-2025-1234"], refresh=True)

    assert client.effective_request_interval_seconds == 9
    assert simulated_clock == [9]


def test_separate_clients_cannot_bypass_process_wide_floor(
    tmp_path, monkeypatch: pytest.MonkeyPatch, simulated_clock: list[float]
) -> None:
    first = NVDClient(
        tmp_path / "first",
        api_key="test-only",
        request_interval_seconds=0.6,
    )
    second = NVDClient(
        tmp_path / "second",
        api_key="test-only",
        request_interval_seconds=0.6,
    )
    for client in (first, second):
        monkeypatch.setattr(
            client._http,
            "_open_and_decode",
            lambda _request: {"vulnerabilities": []},
        )

    first.fetch_by_ids(["CVE-2025-1234"], refresh=True)
    second.fetch_by_ids(["CVE-2025-5678"], refresh=True)

    assert first.effective_request_interval_seconds == 6.5
    assert second.effective_request_interval_seconds == 6.5
    assert simulated_clock == [6.5]


def test_nvd_client_keeps_complete_retry_policy(tmp_path) -> None:
    policy = RetryPolicy.from_max_attempts(
        2,
        initial_backoff_seconds=8,
        max_backoff_seconds=13,
        rate_limit_floor_seconds=47,
    )

    client = NVDClient(tmp_path, retry_policy=policy)

    assert client._http.retry_policy is policy
