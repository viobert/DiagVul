from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from diagvul.collection.sources.cvelist import CVEListFormatError, CVEListSource


SNAPSHOT_SHA = "a" * 40


def _write_record(path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _published_record(cve_id: str, date_published: str) -> dict:
    return {
        "dataType": "CVE_RECORD",
        "dataVersion": "5.2",
        "cveMetadata": {
            "cveId": cve_id,
            "state": "PUBLISHED",
            "datePublished": date_published,
        },
        "containers": {
            "cna": {
                "descriptions": [
                    {"lang": "fr", "value": "français"},
                    {"lang": "en", "value": "English description"},
                ],
                "references": [
                    {
                        "url": "HTTPS://Example.COM/project/commit/abc#details",
                        "tags": ["Patch"],
                    }
                ],
            },
            "adp": [
                {
                    "title": "CVE Program Container",
                    "providerMetadata": {"shortName": "CVE"},
                    "references": [
                        {
                            "url": "https://example.com/project/commit/abc",
                            "tags": ["vendor-advisory"],
                        }
                    ],
                },
                {
                    "providerMetadata": {"shortName": "CISA-ADP"},
                    "references": [
                        {
                            "url": "https://other.test/advisory",
                            "tags": [],
                        }
                    ],
                },
            ],
        },
    }


def _prepared_source(repo_path, monkeypatch: pytest.MonkeyPatch) -> CVEListSource:
    source = CVEListSource(repo_path)
    source._snapshot_sha = SNAPSHOT_SHA

    def fake_git(*arguments, cwd=None):
        if arguments[:2] == ("rev-parse", "HEAD"):
            return SNAPSHOT_SHA
        if arguments[:2] == ("status", "--porcelain"):
            return ""
        raise AssertionError(f"Unexpected Git call: {arguments}")

    monkeypatch.setattr(source, "_run_git", fake_git)
    return source


def test_prepare_new_checkout_uses_one_shallow_clone(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_path = tmp_path / "cvelist"
    source = CVEListSource(repo_path)
    calls: list[tuple[str, ...]] = []

    def fake_git(*arguments, cwd=None):
        calls.append(arguments)
        if arguments[0] == "clone":
            (repo_path / ".git").mkdir(parents=True)
            (repo_path / "cves").mkdir()
            return ""
        if arguments[:2] == ("rev-parse", "HEAD"):
            return SNAPSHOT_SHA
        return ""

    monkeypatch.setattr(source, "_run_git", fake_git)

    assert source.prepare() == SNAPSHOT_SHA
    clone_calls = [call for call in calls if call[0] == "clone"]
    assert len(clone_calls) == 1
    clone = clone_calls[0]
    assert ("--depth", "1") == clone[1:3]
    assert "--single-branch" in clone
    assert "--no-tags" in clone
    assert source.repo_url in clone
    assert ("checkout", "--detach", "HEAD") in calls


def test_prepare_fetches_once_and_returns_fixed_snapshot(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_path = tmp_path / "cvelist"
    (repo_path / ".git").mkdir(parents=True)
    (repo_path / "cves").mkdir()
    source = CVEListSource(repo_path)
    calls: list[tuple[str, ...]] = []

    def fake_git(*arguments, cwd=None):
        calls.append(arguments)
        if arguments[:2] == ("status", "--porcelain"):
            return ""
        if arguments[:3] == ("remote", "get-url", "origin"):
            return source.repo_url
        if arguments[:2] == ("rev-parse", "HEAD"):
            return SNAPSHOT_SHA
        return ""

    monkeypatch.setattr(source, "_run_git", fake_git)

    assert source.prepare(refresh=True) == SNAPSHOT_SHA
    first_fetch_count = sum(call[0] == "fetch" for call in calls)
    assert first_fetch_count == 1
    assert ("checkout", "--detach", "FETCH_HEAD") in calls

    assert source.prepare(refresh=True) == SNAPSHOT_SHA
    assert sum(call[0] == "fetch" for call in calls) == first_fetch_count


def test_iter_published_filters_locally_and_merges_reference_provenance(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_path = tmp_path / "cvelist"
    _write_record(
        repo_path / "cves/2025/12xxx/CVE-2025-12345.json",
        _published_record("CVE-2025-12345", "2025-05-01T12:00:00Z"),
    )
    _write_record(
        repo_path / "cves/2024/99xxx/CVE-2024-99999.json",
        _published_record("CVE-2024-99999", "2025-04-01T00:00:00+00:00"),
    )
    _write_record(
        repo_path / "cves/2026/10xxx/CVE-2026-10000.json",
        _published_record("CVE-2026-10000", "2026-06-01T00:00:00Z"),
    )
    _write_record(
        repo_path / "cves/2025/00xxx/CVE-2025-0001.json",
        {
            "dataType": "CVE_RECORD",
            "dataVersion": "5.2",
            "cveMetadata": {"cveId": "CVE-2025-0001", "state": "REJECTED"},
        },
    )
    source = _prepared_source(repo_path, monkeypatch)

    records = list(
        source.iter_published(
            datetime(2025, 1, 1, tzinfo=timezone.utc),
            datetime(2026, 6, 1, tzinfo=timezone.utc),
        )
    )

    assert [record["cve_id"] for record in records] == [
        "CVE-2024-99999",
        "CVE-2025-12345",
    ]
    sample = records[1]
    assert sample["description"] == "English description"
    assert sample["snapshot_sha"] == SNAPSHOT_SHA
    assert sample["date_published"] == "2025-05-01T12:00:00Z"
    assert len(sample["references"]) == 2
    merged = sample["references"][0]
    assert merged["container"] == "cna"
    assert merged["containers"] == ["cna", "cve_program"]
    assert merged["tags"] == ["Patch", "vendor-advisory"]


def test_iter_published_rejects_unknown_data_version(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_path = tmp_path / "cvelist"
    record = _published_record("CVE-2025-12345", "2025-05-01T12:00:00Z")
    record["dataVersion"] = "6.0"
    _write_record(repo_path / "cves/CVE-2025-12345.json", record)
    source = _prepared_source(repo_path, monkeypatch)

    with pytest.raises(CVEListFormatError, match="unsupported dataVersion"):
        list(
            source.iter_published(
                datetime(2025, 1, 1, tzinfo=timezone.utc),
                datetime(2026, 6, 1, tzinfo=timezone.utc),
            )
        )


def test_iter_published_requires_timezone(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _prepared_source(tmp_path / "cvelist", monkeypatch)

    with pytest.raises(ValueError, match="timezone"):
        list(
            source.iter_published(
                datetime(2025, 1, 1),
                datetime(2026, 6, 1, tzinfo=timezone.utc),
            )
        )
