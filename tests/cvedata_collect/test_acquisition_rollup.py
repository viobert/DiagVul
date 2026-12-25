from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from diagvul.collection import acquisition_rollup as rollup
from diagvul.collection.evidence import (
    EvidenceManifest,
    EvidenceStore,
    FileStatus,
    SourceBlobEvidence,
)
from diagvul.collection.sources.github import GITHUB_SHA_MEDIA_TYPE
from diagvul.collection.acquisition_rollup import (
    RollupError,
    SourceRun,
    _load_expectation_manifest,
    _merge_tasks,
    _parse_utc,
    _validate_artifact_ref,
    _validate_github_rows,
    _validate_permanent_git_gaps,
    _validate_sources,
    build_rollup,
)


OFFICIAL_CVELIST = "https://github.com/CVEProject/cvelistV5.git"
START = datetime(2025, 1, 1, tzinfo=timezone.utc)
BOUNDARY = datetime(2025, 2, 1, tzinfo=timezone.utc)
END = datetime(2025, 3, 1, tzinfo=timezone.utc)
REPOSITORY_URL = "https://github.com/example/project.git"
REQUESTED_COMMIT = "a" * 40
PARENT_COMMIT = "b" * 40
OLD_SNAPSHOT = "1" * 40
NEW_SNAPSHOT = "2" * 40


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )


def _sha256_file(path: Path) -> str:
    return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"


def _task_id(repository_url: str, commit: str) -> str:
    return hashlib.sha256(f"{repository_url}\0{commit}".encode()).hexdigest()


def _evidence_id(
    run_id: str,
    snapshot: str,
    resolved_commit: str,
    association: dict,
) -> str:
    digest = hashlib.sha256(
        _json_bytes(
            {
                "run_id": run_id,
                "cvelist_snapshot_sha": snapshot,
                "cve_id": association["cve_id"],
                "reference_url": association["original_url"],
                "repo_url": association["repo_url"],
                "requested_commit": association["commit"],
                "resolved_commit": resolved_commit,
                "cve_record_sha256": association["cve_record_artifact"]["sha256"],
            }
        )
    ).hexdigest()
    return f"{run_id}:{association['cve_id']}:{digest}"


def _contract(start: str, end: str) -> dict:
    return {
        "schema_version": "cvedata_collect.acquire.config.v1",
        "date_range": {"start": start, "end": end},
        "allowed_suffixes": [".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"],
        "cvelist": {"repo_url": OFFICIAL_CVELIST, "ref": "main"},
        "nvd": {
            "enabled": True,
            "endpoint": "https://services.nvd.nist.gov/rest/json/cves/2.0",
        },
        "git": {
            "max_blob_bytes": 33554432,
            "max_patch_bytes": 134217728,
            "max_cpp_files_per_commit": 512,
        },
        "providers": ["github", "gitlab", "kernel"],
    }


def _contract_fingerprint(contract: dict) -> str:
    payload = json.dumps(
        contract, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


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
                "descriptions": [{"lang": "en", "value": f"Description for {cve_id}"}],
                "references": [{"url": "https://example.test/advisory"}],
            }
        },
    }


def _rejected_record(cve_id: str) -> dict:
    return {
        "dataType": "CVE_RECORD",
        "dataVersion": "5.2",
        "cveMetadata": {"cveId": cve_id, "state": "REJECTED"},
        "containers": {"cna": {"rejectedReasons": [{"lang": "en", "value": "Rejected"}]}},
    }


def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _make_reconciliation_repo(tmp_path: Path, *, fresh: bool = False) -> tuple[Path, str]:
    repo = tmp_path / "cvelist"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "author@example.org")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "remote", "add", "origin", OFFICIAL_CVELIST)
    records = {
        "CVE-2025-1001": _published_record("CVE-2025-1001", "2025-01-10T00:00:00Z"),
        "CVE-2025-1002": _rejected_record("CVE-2025-1002"),
        "CVE-2025-1003": _published_record("CVE-2025-1003", "2025-02-10T00:00:00Z"),
    }
    if fresh:
        records["CVE-2025-1004"] = _published_record(
            "CVE-2025-1004", "2025-02-20T00:00:00Z"
        )
    for cve_id, record in records.items():
        path = repo / "cves" / "2025" / "1xxx" / f"{cve_id}.json"
        _write_json(path, record)
    _git(repo, "add", "cves")
    _git(repo, "commit", "-qm", "snapshot")
    return repo, _git(repo, "rev-parse", "HEAD")


def _supported_reference(cve_id: str, requested_commit: str) -> dict:
    return {
        "url": f"https://github.com/example/project/commit/{requested_commit}",
        "containers": ["cna"],
        "tags": ["Patch"],
        "parse_status": "supported",
        "error_code": None,
        "error_context": {},
        "provider": "github",
        "repo_url": REPOSITORY_URL,
        "commit": requested_commit,
    }


def _artifact(store: EvidenceStore, value: dict):
    return store.put_bytes(
        _json_bytes(value), media_type="application/json", encoding="utf-8"
    )


def _make_source_run(
    data_root: Path,
    *,
    run_id: str,
    start: str,
    end: str,
    snapshot: str,
    candidate_cve: str,
    candidate_date: str,
    include_rejected_history: bool,
    include_unsupported_reference: bool = False,
    requested_commit: str = REQUESTED_COMMIT,
    resolved_commit: str = REQUESTED_COMMIT,
    patch_text: str = "diff --git a/vuln.c b/vuln.c\n",
) -> None:
    raw_root = data_root / "raw" / "acquisitions" / run_id
    run_root = data_root / "runs" / run_id
    raw_root.mkdir(parents=True)
    run_root.mkdir(parents=True)
    store = EvidenceStore(data_root / "raw" / "evidence")

    candidate_record = _published_record(candidate_cve, candidate_date)
    candidate_ref = _artifact(store, candidate_record)
    candidates = [
        {
            "cve_id": candidate_cve,
            "date_published": candidate_date,
            "record_path": f"cves/2025/1xxx/{candidate_cve}.json",
            "artifact": candidate_ref,
        }
    ]
    if include_rejected_history:
        rejected_cve = "CVE-2025-1002"
        rejected_date = "2025-01-20T00:00:00Z"
        rejected_record = _published_record(rejected_cve, rejected_date)
        rejected_ref = _artifact(store, rejected_record)
        candidates.append(
            {
                "cve_id": rejected_cve,
                "date_published": rejected_date,
                "record_path": f"cves/2025/1xxx/{rejected_cve}.json",
                "artifact": rejected_ref,
            }
        )
    discovery_rows = [
        {
            "schema_version": "cvedata_collect.discovery_record.v1",
            "cve_id": item["cve_id"],
            "date_published": item["date_published"],
            "record_path": item["record_path"],
            "cve_record_artifact": item["artifact"].to_dict(),
            "reference_results": [
                _supported_reference(item["cve_id"], requested_commit)
            ],
        }
        for item in candidates
    ]
    if include_unsupported_reference:
        for row in discovery_rows:
            row["reference_results"].append(
                {
                    "url": f"https://example.test/{row['cve_id']}/advisory",
                    "containers": ["cna"],
                    "tags": ["Vendor Advisory"],
                    "parse_status": "unsupported",
                    "error_code": "unsupported_provider",
                    "error_context": {"host": "example.test"},
                    "provider": None,
                    "repo_url": None,
                    "commit": None,
                }
            )
    discovery_rows.sort(key=lambda row: row["record_path"])
    _write_jsonl(raw_root / "cvelist_discovery.jsonl", discovery_rows)

    task_id = _task_id(REPOSITORY_URL, requested_commit)
    associations = [
        {
            "cve_id": item["cve_id"],
            "date_published": item["date_published"],
            "record_path": item["record_path"],
            "cve_record_artifact": item["artifact"].to_dict(),
            "original_url": _supported_reference(
                item["cve_id"], requested_commit
            )["url"],
            "provider": "github",
            "repo_url": REPOSITORY_URL,
            "commit": requested_commit,
            "containers": ["cna"],
            "tags": ["Patch"],
        }
        for item in candidates
    ]
    associations.sort(
        key=lambda item: (item["cve_id"], item["original_url"], item["date_published"])
    )
    task_rows = [
        {
            "schema_version": "cvedata_collect.git_task.v1",
            "task_id": task_id,
            "provider": "github",
            "repo_url": REPOSITORY_URL,
            "requested_commit": requested_commit,
            "associations": associations,
        }
    ]
    _write_jsonl(raw_root / "git_tasks.jsonl", task_rows)

    response_ref = _artifact(store, {"vulnerabilities": []})
    nvd_rows = []
    for item in candidates:
        nvd_record_ref = _artifact(store, {"id": item["cve_id"]})
        nvd_rows.append(
            {
                "cve_id": item["cve_id"],
                "batch_index": 0,
                "record_artifact": nvd_record_ref.to_dict(),
                "response_artifact": response_ref.to_dict(),
            }
        )
    nvd_rows.sort(key=lambda row: row["cve_id"])
    _write_jsonl(raw_root / "nvd_index.jsonl", nvd_rows)
    _write_json(
        run_root / "acquire_state" / "nvd" / "000000.json",
        {
            "schema_version": "cvedata_collect.nvd_batch.v1",
            "batch_index": 0,
            "status": "complete",
            "attempt": 1,
            "cve_ids": [row["cve_id"] for row in nvd_rows],
            "response_artifact": response_ref.to_dict(),
            "records": [
                {
                    "cve_id": row["cve_id"],
                    "artifact": row["record_artifact"],
                }
                for row in nvd_rows
            ],
            "request_info": {
                "cache_hit": False,
                "network_attempts": 1,
                "recorded_at": "2025-03-01T00:00:00Z",
                "status_code": 200,
            },
            "completed_at": "2025-03-01T00:00:00Z",
            "error": None,
        },
    )

    message_ref = store.put_text("security fix\n", media_type="text/plain")
    patch_ref = store.put_text(patch_text, media_type="text/x-diff")
    old_ref = store.put_text("int f(void) { return 0; }\n", media_type="text/x-c")
    new_ref = store.put_text("int f(void) { return 1; }\n", media_type="text/x-c")
    source_file = SourceBlobEvidence(
        parent=PARENT_COMMIT,
        status="M",
        old_path="src/vuln.c",
        new_path="src/vuln.c",
        language="c",
        old_blob=old_ref,
        new_blob=new_ref,
    )
    evidence_rows = []
    candidates_by_id = {item["cve_id"]: item for item in candidates}
    for association in associations:
        cve_id = association["cve_id"]
        evidence_id = _evidence_id(run_id, snapshot, resolved_commit, association)
        evidence_manifest = EvidenceManifest(
            evidence_id=evidence_id,
            acquisition_run_id=run_id,
            cve_id=cve_id,
            cvelist_snapshot_sha=snapshot,
            cve_record_artifact=candidates_by_id[cve_id]["artifact"],
            reference_url=association["original_url"],
            reference_provider="github",
            reference_containers=("cna",),
            reference_tags=("Patch",),
            repository_url=REPOSITORY_URL,
            requested_commit=requested_commit,
            resolved_commit=resolved_commit,
            parents=(PARENT_COMMIT,),
            message_artifact=message_ref,
            patch_artifact=patch_ref,
            patch_scope="c_cpp_changed_paths",
            file_statuses=(
                FileStatus(
                    parent=PARENT_COMMIT,
                    status="M",
                    old_path="src/vuln.c",
                    new_path="src/vuln.c",
                ),
            ),
            source_files=(source_file,),
            acquisition_status="complete",
            error=None,
            acquired_at="2025-03-01T00:00:00Z",
        )
        store.write_manifest(evidence_manifest)
        evidence_rows.append(
            {
                "schema_version": "cvedata_collect.git_evidence_index.v1",
                "task_id": task_id,
                "evidence_id": evidence_id,
                "cve_id": cve_id,
                "reference_url": association["original_url"],
                "provider": "github",
                "repository_url": REPOSITORY_URL,
                "requested_commit": requested_commit,
                "resolved_commit": resolved_commit,
                "has_cpp_change": True,
                "source_file_evidence_count": 1,
            }
        )
    _write_jsonl(raw_root / "git_evidence_index.jsonl", evidence_rows)
    github_rows = []
    if len(requested_commit) < 40:
        response_ref = store.put_text(
            resolved_commit + "\n",
            media_type=GITHUB_SHA_MEDIA_TYPE,
        )
        github_state = {
            "schema_version": "cvedata_collect.github_resolution_state.v2",
            "task_id": task_id,
            "repository_url": REPOSITORY_URL,
            "requested_commit": requested_commit,
            "status": "complete",
            "attempt": 1,
            "resolved_commit": resolved_commit,
            "response_artifact": response_ref.to_dict(),
            "request_url": (
                "https://api.github.com/repos/example/project/commits/"
                f"{requested_commit}"
            ),
            "request_info": {
                "cache_hit": False,
                "network_attempts": 1,
                "recorded_at": "2025-03-01T00:00:00Z",
                "status_code": 200,
                "authenticated": False,
                "rate_limit_headers": {},
            },
            "retry_not_before": None,
            "completed_at": "2025-03-01T00:00:00Z",
            "error": None,
        }
        _write_json(
            run_root
            / "acquire_state"
            / "github_short_sha"
            / task_id[:2]
            / f"{task_id}.json",
            github_state,
        )
        github_rows.append(
            {
                "schema_version": "cvedata_collect.github_resolution_index.v1",
                "task_id": task_id,
                "repository_url": REPOSITORY_URL,
                "requested_commit": requested_commit,
                "status": "complete",
                "resolved_commit": resolved_commit,
                "response_artifact": response_ref.to_dict(),
                "retry_not_before": None,
                "error_code": None,
            }
        )
    _write_jsonl(raw_root / "github_short_sha_index.jsonl", github_rows)
    _write_json(
        run_root
        / "acquire_state"
        / "git"
        / task_id[:2]
        / f"{task_id}.json",
        {
            "schema_version": "cvedata_collect.git_task_state.v1",
            "task_id": task_id,
            "status": "complete",
            "attempt": 1,
            "acquired_at": "2025-03-01T00:00:00Z",
            "completed_at": "2025-03-01T00:00:01Z",
            "requested_commit": requested_commit,
            "resolved_commit": resolved_commit,
            "parents": [PARENT_COMMIT],
            "message_artifact": message_ref.to_dict(),
            "patch_artifact": patch_ref.to_dict(),
            "patch_scope": "c_cpp_changed_paths",
            "file_status_count": 1,
            "has_cpp_change": True,
            "source_file_evidence_count": 1,
            "evidence_ids": [row["evidence_id"] for row in evidence_rows],
            "error": None,
        },
    )

    candidate_ids = sorted(item["cve_id"] for item in candidates)
    discovery_summary = {
        "schema_version": "cvedata_collect.discovery_summary.v1",
        "cvelist_snapshot_sha": snapshot,
        "date_range": {"start": start, "end": end},
        "published_records": len(discovery_rows),
        "records_with_supported_commit": len(candidates),
        "all_reference_count": sum(
            len(row["reference_results"]) for row in discovery_rows
        ),
        "supported_commit_reference_count": len(candidates),
        "provider_reference_counts": {"github": len(candidates)},
        "unsupported_reference_counts": (
            {"unsupported_provider": len(discovery_rows)}
            if include_unsupported_reference
            else {}
        ),
        "unique_git_tasks": 1,
        "unique_repositories": 1,
        "candidate_cve_ids": candidate_ids,
        "discovery_jsonl_sha256": _sha256_file(raw_root / "cvelist_discovery.jsonl"),
        "git_tasks_jsonl_sha256": _sha256_file(raw_root / "git_tasks.jsonl"),
    }
    _write_json(raw_root / "cvelist_discovery_summary.json", discovery_summary)

    nvd_descriptor = {
        "path": "nvd_index.jsonl",
        "rows": len(nvd_rows),
        "sha256": _sha256_file(raw_root / "nvd_index.jsonl"),
    }
    evidence_descriptor = {
        "path": "git_evidence_index.jsonl",
        "rows": len(evidence_rows),
        "sha256": _sha256_file(raw_root / "git_evidence_index.jsonl"),
    }
    github_descriptor = {
        "path": "github_short_sha_index.jsonl",
        "rows": len(github_rows),
        "sha256": _sha256_file(raw_root / "github_short_sha_index.jsonl"),
    }
    contract = _contract(start, end)
    fingerprint = _contract_fingerprint(contract)
    manifest = {
        "schema_version": "cvedata_collect.acquire_run.v3",
        "pipeline_schema_version": "cvedata_collect.acquire_pipeline.v5",
        "implementation_fingerprint": f"sha256:{'f' * 64}",
        "run_id": run_id,
        "created_at": "2025-03-01T00:00:00Z",
        "contract_fingerprint": fingerprint,
        "contract": contract,
        "initial_execution_policy": {},
        "cvelist_snapshot_sha": snapshot,
        "discovery": discovery_summary,
        "latest_indexes": {
            "updated_at": "2025-03-01T00:00:00Z",
            "nvd": nvd_descriptor,
            "git": evidence_descriptor,
            "github_short_sha": github_descriptor,
        },
        "implementation_history": [
            {
                "pipeline_schema_version": "cvedata_collect.acquire_pipeline.v5",
                "implementation_fingerprint": f"sha256:{'f' * 64}",
                "activated_at": "2025-03-01T00:00:00Z",
                "deactivated_at": None,
                "reason": "run_created",
                "source_snapshot": None,
            }
        ],
        "migration_history": [],
        "access_policy": {},
    }
    _write_json(run_root / "acquire_manifest.json", manifest)
    summary = {
        "schema_version": "cvedata_collect.acquire_summary.v1",
        "status": "completed",
        "run_id": run_id,
        "created_at": "2025-03-01T00:00:00Z",
        "contract_fingerprint": fingerprint,
        "cvelist_snapshot_sha": snapshot,
        "date_range": {"start": start, "end": end},
        "discovery": {
            key: value
            for key, value in discovery_summary.items()
            if key != "candidate_cve_ids"
        },
        "nvd": {
            "enabled": True,
            "total_batches": 1,
            "complete_batches": 1,
            "retryable_batches": 0,
            "unprocessed_batches": 0,
            "records_found": len(nvd_rows),
            "records_missing": 0,
            "limited": False,
            "record_index": nvd_descriptor,
        },
        "git": {
            "total_tasks": 1,
            "complete_tasks": 1,
            "retryable_tasks": 0,
            "permanent_failure_tasks": 0,
            "unprocessed_tasks": 0,
            "cpp_tasks": 1,
            "source_file_evidence_count": 1,
            "evidence_manifest_count": len(evidence_rows),
            "failure_code_counts": {},
            "evidence_index": evidence_descriptor,
            "limited": False,
            "github_short_sha": {
                "total_tasks": len(github_rows),
                "complete_tasks": len(github_rows),
                "retryable_tasks": 0,
                "permanent_failure_tasks": 0,
                "unprocessed_tasks": 0,
                "failure_code_counts": {},
                "resolution_index": github_descriptor,
            },
        },
        "notes": [],
    }
    _write_json(raw_root / "summary.json", summary)


def _fixture(
    tmp_path: Path,
    *,
    fresh: bool = False,
    second_resolved: str = REQUESTED_COMMIT,
    requested_commit: str = REQUESTED_COMMIT,
    include_unsupported_reference: bool = False,
    patch_text: str = "diff --git a/vuln.c b/vuln.c\n",
):
    data_root = (tmp_path / "data").resolve()
    _make_source_run(
        data_root,
        run_id="source_one",
        start="2025-01-01T00:00:00Z",
        end="2025-02-01T00:00:00Z",
        snapshot=OLD_SNAPSHOT,
        candidate_cve="CVE-2025-1001",
        candidate_date="2025-01-10T00:00:00Z",
        include_rejected_history=True,
        include_unsupported_reference=include_unsupported_reference,
        requested_commit=requested_commit,
        resolved_commit=(
            requested_commit.ljust(40, "a")
            if len(requested_commit) < 40
            else REQUESTED_COMMIT
        ),
        patch_text=patch_text,
    )
    _make_source_run(
        data_root,
        run_id="source_two",
        start="2025-02-01T00:00:00Z",
        end="2025-03-01T00:00:00Z",
        snapshot=NEW_SNAPSHOT,
        candidate_cve="CVE-2025-1003",
        candidate_date="2025-02-10T00:00:00Z",
        include_rejected_history=False,
        include_unsupported_reference=include_unsupported_reference,
        requested_commit=requested_commit,
        resolved_commit=second_resolved,
        patch_text=patch_text,
    )
    repo, snapshot = _make_reconciliation_repo(tmp_path, fresh=fresh)
    return data_root, repo, snapshot


def _expectation(
    data_root: Path,
    snapshot: str,
    *,
    superseded: list[str] | None = None,
) -> Path:
    path = (data_root.parent / "rollup.expected.json").resolve()
    _write_json(
        path,
        {
            "schema_version": "cvedata_collect.acquisition_rollup_expectation.v1",
            "collection_id": "logical_collection",
            "date_range": {
                "start": "2025-01-01T00:00:00Z",
                "end": "2025-03-01T00:00:00Z",
            },
            "reconciliation_snapshot_sha": snapshot,
            "source_run_ids": ["source_one", "source_two"],
            "expected_superseded_cve_ids": superseded or ["CVE-2025-1002"],
        },
    )
    return path


def _build(data_root: Path, repo: Path, snapshot: str) -> Path:
    return build_rollup(
        data_root=data_root,
        collection_id="logical_collection",
        start=START,
        end=END,
        reconciliation_snapshot=snapshot,
        reconciliation_path=repo,
        source_run_ids=["source_one", "source_two"],
        expectation_manifest=_expectation(data_root, snapshot),
    )


def test_builds_atomic_logical_view_and_verifies_identical_rerun(tmp_path: Path) -> None:
    data_root, repo, snapshot = _fixture(tmp_path)

    target = _build(data_root, repo, snapshot)

    summary = json.loads((target / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["counts"] == {
        "historical_cves": 3,
        "current_published_cves": 2,
        "superseded_rejected_cves": 1,
        "all_references": 3,
        "supported_references": 3,
        "unsupported_references": 0,
        "eligible_references": 2,
        "unique_git_tasks": 1,
        "overlapping_git_tasks": 1,
        "consistent_overlapping_git_tasks": 1,
        "complete_git_tasks": 1,
        "permanent_failure_git_tasks": 0,
        "cpp_git_tasks": 1,
        "annotation_eligible_git_tasks": 1,
        "annotation_canonical_git_candidates": 1,
        "git_task_aliases_for_annotation": 0,
        "supported_associations": 3,
        "eligible_supported_associations": 2,
        "superseded_rejected_supported_associations": 1,
        "evidence_associations": 3,
        "eligible_evidence_associations": 2,
        "superseded_rejected_evidence_associations": 1,
        "source_files": 1,
        "nvd_records": 3,
    }
    cves = [json.loads(line) for line in (target / "cve_index.jsonl").read_text().splitlines()]
    rejected = next(row for row in cves if row["cve_id"] == "CVE-2025-1002")
    assert rejected["state_at_acquisition"] == "PUBLISHED"
    assert rejected["state_at_reconciliation"] == "REJECTED"
    assert rejected["disposition"] == "superseded_rejected"
    assert rejected["annotation_eligible"] is False
    rejected_index = [
        json.loads(line)
        for line in (target / "superseded_rejected_index.jsonl").read_text().splitlines()
    ]
    assert [row["cve_id"] for row in rejected_index] == ["CVE-2025-1002"]
    assert rejected_index[0]["reconciliation_record_sha256"].startswith("sha256:")
    assert rejected_index[0]["rejected_reasons"]
    references = [
        json.loads(line)
        for line in (target / "reference_index.jsonl").read_text().splitlines()
    ]
    assert len(references) == 3
    assert all(row["parse_status"] == "supported" for row in references)
    evidence = [
        json.loads(line)
        for line in (target / "evidence_association_index.jsonl").read_text().splitlines()
    ]
    assert {source["source_run_id"] for row in evidence for source in row["sources"]} == {
        "source_one",
        "source_two",
    }
    assert all(source["evidence_id"] for row in evidence for source in row["sources"])
    rejected_evidence = next(row for row in evidence if row["cve_id"] == "CVE-2025-1002")
    assert rejected_evidence["cve_disposition"] == "superseded_rejected"
    assert rejected_evidence["annotation_eligible"] is False
    source_files = [
        json.loads(line)
        for line in (target / "source_file_index.jsonl").read_text().splitlines()
    ]
    rejected_source = next(
        source
        for row in source_files
        for source in row["sources"]
        if source["cve_id"] == "CVE-2025-1002"
    )
    assert rejected_source["cve_disposition"] == "superseded_rejected"
    assert rejected_source["annotation_eligible"] is False
    before = (target / "manifest.json").read_bytes()

    assert _build(data_root, repo, snapshot) == target
    assert (target / "manifest.json").read_bytes() == before
    assert not list((data_root / "processed").glob(".*.staging"))


def test_rejects_conflicting_overlapping_task_evidence(tmp_path: Path) -> None:
    data_root, repo, snapshot = _fixture(tmp_path, second_resolved="c" * 40)

    with pytest.raises(RollupError, match="conflicting immutable evidence"):
        _build(data_root, repo, snapshot)


def test_rejects_fresh_only_current_published_cve(tmp_path: Path) -> None:
    data_root, repo, snapshot = _fixture(tmp_path, fresh=True)

    with pytest.raises(RollupError, match="fresh-only PUBLISHED CVEs"):
        _build(data_root, repo, snapshot)


def test_rejects_nonterminal_source_before_publication(tmp_path: Path) -> None:
    data_root, repo, snapshot = _fixture(tmp_path)
    summary_path = data_root / "raw" / "acquisitions" / "source_two" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["status"] = "incomplete_retryable"
    summary["git"]["retryable_tasks"] = 1
    _write_json(summary_path, summary)

    with pytest.raises(RollupError, match="not terminal"):
        _build(data_root, repo, snapshot)
    assert not (data_root / "processed" / "logical_collection").exists()


def test_rejects_frozen_index_hash_mismatch(tmp_path: Path) -> None:
    data_root, repo, snapshot = _fixture(tmp_path)
    task_path = data_root / "raw" / "acquisitions" / "source_two" / "git_tasks.jsonl"
    task_path.write_bytes(task_path.read_bytes() + b"\n")

    with pytest.raises(RollupError, match="hash mismatch"):
        _build(data_root, repo, snapshot)


def test_rejects_relative_data_root(tmp_path: Path) -> None:
    data_root, repo, snapshot = _fixture(tmp_path)

    with pytest.raises(RollupError, match="--data-root must be absolute"):
        build_rollup(
            data_root=Path("relative-data-root"),
            collection_id="logical_collection",
            start=START,
            end=END,
            reconciliation_snapshot=snapshot,
            reconciliation_path=repo,
            source_run_ids=["source_one", "source_two"],
            expectation_manifest=_expectation(data_root, snapshot),
        )


def test_dynamic_source_timestamps_do_not_change_logical_identity(tmp_path: Path) -> None:
    data_root, repo, snapshot = _fixture(tmp_path)
    target = _build(data_root, repo, snapshot)
    manifest_before = (target / "manifest.json").read_bytes()

    source_manifest_path = data_root / "runs" / "source_two" / "acquire_manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    source_manifest["latest_indexes"]["updated_at"] = "2025-03-02T00:00:00Z"
    _write_json(source_manifest_path, source_manifest)
    source_summary_path = (
        data_root / "raw" / "acquisitions" / "source_two" / "summary.json"
    )
    source_summary = json.loads(source_summary_path.read_text(encoding="utf-8"))
    source_summary["created_at"] = "2025-03-02T00:00:00Z"
    _write_json(source_summary_path, source_summary)

    assert _build(data_root, repo, snapshot) == target
    assert (target / "manifest.json").read_bytes() == manifest_before


def test_permanent_task_gap_is_typed_and_preserved(tmp_path: Path) -> None:
    task_id = _task_id(REPOSITORY_URL, REQUESTED_COMMIT)
    run_root = tmp_path / "runs" / "gap_source"
    state_path = (
        run_root / "acquire_state" / "git" / task_id[:2] / f"{task_id}.json"
    )
    _write_json(
        state_path,
        {
            "schema_version": "cvedata_collect.git_task_state.v1",
            "task_id": task_id,
            "status": "permanent_failure",
            "attempt": 1,
            "acquired_at": "2025-03-01T00:00:00Z",
            "completed_at": None,
            "requested_commit": REQUESTED_COMMIT,
            "resolved_commit": None,
            "parents": [],
            "message_artifact": None,
            "patch_artifact": None,
            "patch_scope": "none",
            "file_status_count": 0,
            "has_cpp_change": False,
            "source_file_evidence_count": 0,
            "evidence_ids": [],
            "error": {
                "stage": "repository",
                "code": "commit_unavailable",
                "message": "The official repository does not advertise this object.",
                "retryable": False,
                "context": {"repository_url": REPOSITORY_URL},
            },
        },
    )

    gaps = _validate_permanent_git_gaps(
        {
            task_id: {
                "requested_commit": REQUESTED_COMMIT,
            }
        },
        {},
        {"failure_code_counts": {"commit_unavailable": 1}},
        run_id="gap_source",
        run_root=run_root,
    )

    assert gaps[task_id]["code"] == "commit_unavailable"
    assert gaps[task_id]["retryable"] is False


def test_expected_superseded_set_is_an_exact_gate(tmp_path: Path) -> None:
    data_root, repo, snapshot = _fixture(tmp_path)

    with pytest.raises(RollupError, match="explicit production gate"):
        build_rollup(
            data_root=data_root,
            collection_id="logical_collection",
            start=START,
            end=END,
            reconciliation_snapshot=snapshot,
            reconciliation_path=repo,
            source_run_ids=["source_one", "source_two"],
            expectation_manifest=_expectation(
                data_root, snapshot, superseded=["CVE-2025-9999"]
            ),
        )


def test_rejects_changed_immutable_evidence_acquired_at(tmp_path: Path) -> None:
    data_root, repo, snapshot = _fixture(tmp_path)
    _build(data_root, repo, snapshot)
    store = EvidenceStore(data_root / "raw" / "evidence")
    evidence_index = (
        data_root
        / "raw"
        / "acquisitions"
        / "source_two"
        / "git_evidence_index.jsonl"
    )
    evidence_id = next(
        json.loads(line)["evidence_id"]
        for line in evidence_index.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["cve_id"] == "CVE-2025-1003"
    )
    evidence_path = store.manifest_path(evidence_id)
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    evidence["acquired_at"] = "2025-03-02T00:00:00Z"
    _write_json(evidence_path, evidence)

    with pytest.raises(RollupError, match="Complete Git state/evidence chain is invalid"):
        _build(data_root, repo, snapshot)


def test_existing_self_consistent_rewrite_cannot_impersonate_identity(tmp_path: Path) -> None:
    data_root, repo, snapshot = _fixture(tmp_path)
    target = _build(data_root, repo, snapshot)
    index_path = target / "cve_index.jsonl"
    rows = [json.loads(line) for line in index_path.read_text().splitlines()]
    rows[0]["annotation_eligible"] = not rows[0]["annotation_eligible"]
    _write_jsonl(index_path, rows)
    manifest_path = target / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"][index_path.name]["sha256"] = _sha256_file(index_path)
    manifest["artifacts"][index_path.name]["bytes"] = index_path.stat().st_size
    _write_json(manifest_path, manifest)

    with pytest.raises(RollupError, match="canonical content"):
        _build(data_root, repo, snapshot)


def test_source_hash_guard_detects_change_after_initial_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, repo, snapshot = _fixture(tmp_path)
    original = rollup._reconcile_cves

    def mutate_after_reconciliation(*args, **kwargs):
        result = original(*args, **kwargs)
        task_path = (
            data_root
            / "raw"
            / "acquisitions"
            / "source_two"
            / "git_tasks.jsonl"
        )
        task_path.write_bytes(task_path.read_bytes() + b"\n")
        return result

    monkeypatch.setattr(rollup, "_reconcile_cves", mutate_after_reconciliation)

    with pytest.raises(RollupError, match="changed during rollup validation"):
        _build(data_root, repo, snapshot)


def test_complete_github_short_sha_is_bound_to_response_and_main_state(
    tmp_path: Path,
) -> None:
    requested = "a" * 7
    data_root, repo, snapshot = _fixture(tmp_path, requested_commit=requested)

    target = _build(data_root, repo, snapshot)
    task = json.loads(
        (target / "git_task_index.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert task["requested_commit"] == requested
    assert task["resolved_commit"] == "a" * 40
    assert task["annotation_canonical_task_key"]

    task_id = _task_id(REPOSITORY_URL, requested)
    state_path = (
        data_root
        / "runs"
        / "source_two"
        / "acquire_state"
        / "github_short_sha"
        / task_id[:2]
        / f"{task_id}.json"
    )
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["resolved_commit"] = "c" * 40
    _write_json(state_path, state)

    with pytest.raises(RollupError, match="Complete Git state/evidence chain is invalid"):
        _build(data_root, repo, snapshot)


@pytest.mark.parametrize("completed_at", ["2025-03-01", "not-a-timestamp"])
def test_complete_github_resolution_requires_strict_utc_completed_at(
    tmp_path: Path, completed_at: str
) -> None:
    requested = "a" * 7
    data_root, repo, snapshot = _fixture(tmp_path, requested_commit=requested)
    task_id = _task_id(REPOSITORY_URL, requested)
    state_path = (
        data_root
        / "runs"
        / "source_two"
        / "acquire_state"
        / "github_short_sha"
        / task_id[:2]
        / f"{task_id}.json"
    )
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["completed_at"] = completed_at
    _write_json(state_path, state)

    with pytest.raises(RollupError, match="timestamp|timezone"):
        _build(data_root, repo, snapshot)


def test_same_cas_bytes_may_have_different_reference_role_metadata(
    tmp_path: Path,
) -> None:
    data_root = (tmp_path / "data").resolve()
    store = EvidenceStore(data_root / "raw" / "evidence")
    first = store.put_bytes(
        b"same immutable bytes", media_type="text/plain", encoding="utf-8"
    ).to_dict()
    second = {
        **first,
        "media_type": "application/octet-stream",
        "encoding": None,
    }
    registry = {}

    _validate_artifact_ref(
        first,
        "first role",
        data_root=data_root,
        artifact_registry=registry,
    )
    _validate_artifact_ref(
        second,
        "second role",
        data_root=data_root,
        artifact_registry=registry,
    )

    assert len(registry) == 1


def test_rejects_non_utc_timestamp_and_relative_reconciliation_path(
    tmp_path: Path,
) -> None:
    with pytest.raises(RollupError, match="expressed in UTC"):
        _parse_utc("2025-01-01T08:00:00+08:00", "timestamp")
    with pytest.raises(RollupError, match="timezone"):
        _parse_utc("2025-01-01", "timestamp")

    data_root, _repo, snapshot = _fixture(tmp_path)
    with pytest.raises(RollupError, match="--reconciliation-path must be absolute"):
        build_rollup(
            data_root=data_root,
            collection_id="logical_collection",
            start=START,
            end=END,
            reconciliation_snapshot=snapshot,
            reconciliation_path=Path("relative-cvelist"),
            source_run_ids=["source_one", "source_two"],
            expectation_manifest=_expectation(data_root, snapshot),
        )


def test_rejects_intermediate_symlink_in_data_root(tmp_path: Path) -> None:
    data_root, repo, snapshot = _fixture(tmp_path)
    linked_root = (tmp_path / "linked-data").absolute()
    linked_root.symlink_to(data_root, target_is_directory=True)

    with pytest.raises(RollupError, match="symlink component"):
        build_rollup(
            data_root=linked_root,
            collection_id="logical_collection",
            start=START,
            end=END,
            reconciliation_snapshot=snapshot,
            reconciliation_path=repo,
            source_run_ids=["source_one", "source_two"],
            expectation_manifest=_expectation(data_root, snapshot),
        )


def test_existing_target_return_revalidates_source_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, repo, snapshot = _fixture(tmp_path)
    _build(data_root, repo, snapshot)
    original = rollup._verify_existing

    def mutate_after_existing_verification(*args, **kwargs):
        result = original(*args, **kwargs)
        task_id = _task_id(REPOSITORY_URL, REQUESTED_COMMIT)
        state_path = (
            data_root
            / "runs"
            / "source_two"
            / "acquire_state"
            / "git"
            / task_id[:2]
            / f"{task_id}.json"
        )
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["completed_at"] = "2025-03-01T00:00:02Z"
        _write_json(state_path, state)
        return result

    monkeypatch.setattr(
        rollup, "_verify_existing", mutate_after_existing_verification
    )

    with pytest.raises(RollupError, match="changed during rollup validation"):
        _build(data_root, repo, snapshot)


def test_all_reference_union_preserves_unsupported_provenance(tmp_path: Path) -> None:
    data_root, repo, snapshot = _fixture(
        tmp_path, include_unsupported_reference=True
    )

    target = _build(data_root, repo, snapshot)
    rows = [
        json.loads(line)
        for line in (target / "reference_index.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    unsupported = [row for row in rows if row["parse_status"] == "unsupported"]
    summary = json.loads((target / "summary.json").read_text(encoding="utf-8"))

    assert len(rows) == 6
    assert len(unsupported) == 3
    assert {row["error_code"] for row in unsupported} == {"unsupported_provider"}
    assert summary["counts"]["all_references"] == 6
    assert summary["counts"]["unsupported_references"] == 3


@pytest.mark.parametrize("mutation", ["missing", "extra"])
def test_rejects_missing_or_extra_nvd_batch_state(
    tmp_path: Path, mutation: str
) -> None:
    data_root, repo, snapshot = _fixture(tmp_path)
    state_root = data_root / "runs" / "source_two" / "acquire_state" / "nvd"
    if mutation == "missing":
        (state_root / "000000.json").unlink()
    else:
        _write_json(state_root / "999999.json", {})

    with pytest.raises(RollupError, match="NVD state inventory"):
        _build(data_root, repo, snapshot)


def test_rejects_nvd_state_that_differs_from_frozen_index(tmp_path: Path) -> None:
    data_root, repo, snapshot = _fixture(tmp_path)
    state_path = (
        data_root
        / "runs"
        / "source_two"
        / "acquire_state"
        / "nvd"
        / "000000.json"
    )
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["records"][0]["artifact"] = None
    _write_json(state_path, state)

    with pytest.raises(RollupError, match="differs from the frozen NVD index"):
        _build(data_root, repo, snapshot)


def test_nvd_state_guard_detects_change_after_initial_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, repo, snapshot = _fixture(tmp_path)
    original = rollup._reconcile_cves

    def mutate_nvd_state_after_reconciliation(*args, **kwargs):
        result = original(*args, **kwargs)
        state_path = (
            data_root
            / "runs"
            / "source_two"
            / "acquire_state"
            / "nvd"
            / "000000.json"
        )
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["completed_at"] = "2025-03-01T00:00:01Z"
        _write_json(state_path, state)
        return result

    monkeypatch.setattr(
        rollup,
        "_reconcile_cves",
        mutate_nvd_state_after_reconciliation,
    )

    with pytest.raises(RollupError, match="changed during rollup validation"):
        _build(data_root, repo, snapshot)


def test_rejects_orphan_git_state_file(tmp_path: Path) -> None:
    data_root, repo, snapshot = _fixture(tmp_path)
    _write_json(
        data_root
        / "runs"
        / "source_two"
        / "acquire_state"
        / "git"
        / "ff"
        / "orphan.json",
        {},
    )

    with pytest.raises(RollupError, match="Git state directory inventory differs"):
        _build(data_root, repo, snapshot)


def test_rejects_orphan_github_resolution_state_file(tmp_path: Path) -> None:
    data_root, repo, snapshot = _fixture(tmp_path, requested_commit="a" * 7)
    _write_json(
        data_root
        / "runs"
        / "source_two"
        / "acquire_state"
        / "github_short_sha"
        / "ff"
        / "orphan.json",
        {},
    )

    with pytest.raises(
        RollupError, match="GitHub resolution state directory inventory differs"
    ):
        _build(data_root, repo, snapshot)


@pytest.mark.parametrize("mutation", ["extra_key", "date_only"])
def test_latest_indexes_shape_and_timestamp_are_strict(
    tmp_path: Path, mutation: str
) -> None:
    data_root, repo, snapshot = _fixture(tmp_path)
    manifest_path = data_root / "runs" / "source_two" / "acquire_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if mutation == "extra_key":
        manifest["latest_indexes"]["unexpected"] = True
        expected = "latest_indexes keys differ"
    else:
        manifest["latest_indexes"]["updated_at"] = "2025-03-01"
        expected = "timezone"
    _write_json(manifest_path, manifest)

    with pytest.raises(RollupError, match=expected):
        _build(data_root, repo, snapshot)


def test_observed_json_read_cannot_be_rebound_before_identity_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, repo, snapshot = _fixture(tmp_path)
    original = rollup._read_json_observed
    mutated = False

    def mutate_after_observed_read(path: Path, field: str):
        nonlocal mutated
        value, observation = original(path, field)
        if not mutated and "source_two.nvd_state[0]" in field:
            replacement = dict(value)
            replacement["completed_at"] = "2025-03-01T00:00:02Z"
            _write_json(path, replacement)
            mutated = True
        return value, observation

    monkeypatch.setattr(
        rollup, "_read_json_observed", mutate_after_observed_read
    )

    with pytest.raises(RollupError, match="changed during rollup validation"):
        _build(data_root, repo, snapshot)


def _minimal_source(
    *,
    run_id: str,
    start: str,
    end: str,
    cve_id: str,
    task_rows: tuple[dict, ...] = (),
    task_outcomes: dict | None = None,
) -> SourceRun:
    return SourceRun(
        run_id=run_id,
        run_root=Path("/tmp") / run_id,
        raw_root=Path("/tmp") / run_id / "raw",
        manifest={
            "schema_version": "source-schema",
            "pipeline_schema_version": "pipeline-schema",
            "cvelist_snapshot_sha": "1" * 40,
            "contract": {"date_range": {"start": start, "end": end}},
        },
        summary={},
        discovery_rows=({"cve_id": cve_id},),
        reference_rows=(),
        task_rows=task_rows,
        evidence_rows=(),
        nvd_rows=(),
        task_outcomes=task_outcomes or {},
        permanent_gaps={},
        identity={},
        validation_guard={},
    )


def test_adjacent_source_partitions_reject_duplicate_cve_membership() -> None:
    first = _minimal_source(
        run_id="first",
        start="2025-01-01T00:00:00Z",
        end="2025-02-01T00:00:00Z",
        cve_id="CVE-2025-1001",
    )
    second = _minimal_source(
        run_id="second",
        start="2025-02-01T00:00:00Z",
        end="2025-03-01T00:00:00Z",
        cve_id="CVE-2025-1001",
    )

    with pytest.raises(RollupError, match="both adjacent source intervals"):
        _validate_sources((first, second), START, END)


@pytest.mark.parametrize(
    ("disposition", "has_cpp_change"),
    [("superseded_rejected", True), ("eligible", False)],
)
def test_annotation_candidate_counts_require_eligible_cpp_evidence(
    disposition: str, has_cpp_change: bool
) -> None:
    task_id = "a" * 64
    task = {
        "task_id": task_id,
        "provider": "github",
        "repo_url": REPOSITORY_URL,
        "requested_commit": REQUESTED_COMMIT,
        "associations": [{"cve_id": "CVE-2025-1001"}],
    }
    source = _minimal_source(
        run_id="source",
        start="2025-01-01T00:00:00Z",
        end="2025-02-01T00:00:00Z",
        cve_id="CVE-2025-1001",
        task_rows=(task,),
        task_outcomes={
            task_id: {
                "resolved_commit": REQUESTED_COMMIT,
                "has_cpp_change": has_cpp_change,
                "source_file_evidence_count": int(has_cpp_change),
            }
        },
    )

    rows, audit = _merge_tasks(
        (source,), {"CVE-2025-1001": disposition}
    )

    assert rows[0]["annotation_eligible"] is False
    assert rows[0]["annotation_canonical_task_key"] is None
    assert audit["annotation_eligible_git_tasks"] == 0
    assert audit["annotation_canonical_git_candidates"] == 0
    assert audit["git_task_aliases_for_annotation"] == 0


def test_permanent_github_short_sha_binds_typed_main_failure(tmp_path: Path) -> None:
    data_root = (tmp_path / "data").resolve()
    store = EvidenceStore(data_root / "raw" / "evidence")
    requested = "a" * 7
    task_id = _task_id(REPOSITORY_URL, requested)
    record_ref = _artifact(
        store, _published_record("CVE-2025-1001", "2025-01-10T00:00:00Z")
    )
    task = {
        "schema_version": "cvedata_collect.git_task.v1",
        "task_id": task_id,
        "provider": "github",
        "repo_url": REPOSITORY_URL,
        "requested_commit": requested,
        "associations": [
            {
                "cve_id": "CVE-2025-1001",
                "date_published": "2025-01-10T00:00:00Z",
                "record_path": "cves/2025/1xxx/CVE-2025-1001.json",
                "cve_record_artifact": record_ref.to_dict(),
                "original_url": (
                    "https://github.com/example/project/commit/" + requested
                ),
                "provider": "github",
                "repo_url": REPOSITORY_URL,
                "commit": requested,
                "containers": ["cna"],
                "tags": ["Patch"],
            }
        ],
    }
    failure = {
        "stage": "github_short_sha",
        "code": "github_not_found",
        "message": "GitHub did not resolve the short SHA.",
        "retryable": False,
        "context": {"repository_url": REPOSITORY_URL},
    }
    state_path = (
        data_root
        / "runs"
        / "source"
        / "acquire_state"
        / "github_short_sha"
        / task_id[:2]
        / f"{task_id}.json"
    )
    _write_json(
        state_path,
        {
            "schema_version": "cvedata_collect.github_resolution_state.v2",
            "task_id": task_id,
            "repository_url": REPOSITORY_URL,
            "requested_commit": requested,
            "status": "permanent_failure",
            "attempt": 1,
            "resolved_commit": None,
            "response_artifact": None,
            "request_url": None,
            "request_info": {"authenticated": False},
            "retry_not_before": None,
            "completed_at": None,
            "error": failure,
        },
    )
    row = {
        "schema_version": "cvedata_collect.github_resolution_index.v1",
        "task_id": task_id,
        "repository_url": REPOSITORY_URL,
        "requested_commit": requested,
        "status": "permanent_failure",
        "resolved_commit": None,
        "response_artifact": None,
        "retry_not_before": None,
        "error_code": "github_not_found",
    }
    summary = {
        "total_tasks": 1,
        "complete_tasks": 0,
        "retryable_tasks": 0,
        "permanent_failure_tasks": 1,
        "unprocessed_tasks": 0,
        "failure_code_counts": {"github_not_found": 1},
    }

    hashes = _validate_github_rows(
        [row],
        {task_id: task},
        summary,
        run_id="source",
        data_root=data_root,
        artifact_registry={},
        complete_states={},
        permanent_gaps={task_id: failure},
        file_observations={},
    )
    assert hashes[task_id].startswith("sha256:")

    with pytest.raises(RollupError, match="differs from permanent Git state"):
        _validate_github_rows(
            [row],
            {task_id: task},
            summary,
            run_id="source",
            data_root=data_root,
            artifact_registry={},
            complete_states={},
            permanent_gaps={task_id: {**failure, "message": "different"}},
            file_observations={},
        )


@pytest.mark.integration
def test_default_expectation_manifest_binds_exact_production_superseded_set() -> None:
    import os
    expectation_path = Path(os.environ["DIAGVUL_ROLLUP_EXPECTATION_MANIFEST"])
    expectation, observation = _load_expectation_manifest(expectation_path)

    assert expectation["collection_id"] == (
        "cve_20250101_20260801_20260826_logical"
    )
    assert expectation["reconciliation_snapshot_sha"] == (
        "f57c98fb304043cc1804a77b0bfb526e68bd0775"
    )
    assert expectation["source_run_ids"] == [
        "acquire_20250101_20260601_20260808_full",
        "acquire_20260601_20260801_20260826_incremental",
    ]
    assert expectation["expected_superseded_cve_ids"] == [
        "CVE-2024-12534",
        "CVE-2024-12537",
        "CVE-2024-7036",
        "CVE-2024-7045",
        "CVE-2024-7046",
        "CVE-2024-7053",
        "CVE-2024-7990",
        "CVE-2024-8060",
        "CVE-2025-63994",
        "CVE-2026-31404",
        "CVE-2026-46194",
    ]
    assert observation.sha256.startswith("sha256:")


def test_packaged_collection_chain_builds_resumes_and_audits_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the real source/rollup/CLI boundary without model downloads."""
    from diagvul.clean.tokenization import WhitespaceTokenizer
    from diagvul.collection import cli
    from diagvul.collection.candidate_build import audit, pipeline

    patch = (
        "diff --git a/src/vuln.c b/src/vuln.c\n"
        "--- a/src/vuln.c\n+++ b/src/vuln.c\n"
        "@@ -1 +1 @@\n"
        "-int f(void) { return 0; }\n"
        "+int f(void) { return 1; }\n"
    )
    data_root, repo, snapshot = _fixture(tmp_path, patch_text=patch)
    reconciliation_repo = data_root / "cache" / "cvelistV5"
    reconciliation_repo.parent.mkdir(parents=True)
    repo.rename(reconciliation_repo)
    repo = reconciliation_repo
    expectation = _expectation(data_root, snapshot)
    assert cli.main([
        "rollup", "--data-root", str(data_root),
        "--expectation-manifest", str(expectation),
        "--collection-id", "logical_collection",
        "--start", "2025-01-01", "--end", "2025-03-01",
        "--reconciliation-snapshot", snapshot,
        "--reconciliation-path", str(repo),
        "--source-run", "source_one", "--source-run", "source_two",
    ]) == 0

    # Tokenization is the only substituted external dependency. Evidence loading,
    # AST extraction, policy, fingerprints, export and audit execute unchanged.
    monkeypatch.setattr(pipeline, "build_tokenizer", lambda _: WhitespaceTokenizer())
    monkeypatch.setattr(audit, "build_tokenizer", lambda _: WhitespaceTokenizer())
    config = tmp_path / "candidate-build.json"
    _write_json(config, {
        "data_root": str(data_root),
        "rollup_collection_id": "logical_collection",
        "date_start": "2025-01-01T00:00:00Z",
        "date_end": "2025-03-01T00:00:00Z",
        "max_workers": 1,
    })
    command = ["build-candidates", "--config", str(config), "--run-id", "candidates"]
    assert cli.main(command) == 0
    output = data_root / "processed" / "candidates"
    records = (output / "records.jsonl").read_bytes()
    from datasets import load_from_disk

    rows = [json.loads(line) for line in records.splitlines()]
    assert load_from_disk(str(output / "hf_dataset")).to_list() == rows
    assert rows[0]["code"] == "int f(void) { return 0; }"
    assert rows[0]["fixed_code"] == "int f(void) { return 1; }"
    summary = json.loads((output / "summary.json").read_text())
    assert summary["dataset"]["label"]["vul_candidate"] == 1
    assert summary["identity"]["implementation_sha256"] == pipeline.candidate_build_implementation_sha256()
    assert cli.main([*command, "--resume"]) == 0
    assert (output / "records.jsonl").read_bytes() == records
    assert cli.main([
        "audit-candidates", "--data-root", str(data_root),
        "--run-id", "candidates", "--output-dir", str(tmp_path / "audit"),
    ]) == 0

    # Integrity checks belong at the reuse boundary: corrupted old output must
    # still be refused, without changing or silently rebuilding that output.
    (output / "records.jsonl").write_bytes(records + b"\n")
    assert cli.main([*command, "--resume"]) == 2
    assert (output / "records.jsonl").read_bytes() == records + b"\n"

    # A failed fresh write propagates and never publishes a completed directory.
    write_jsonl = pipeline.atomic_write_jsonl
    def fail_records_write(path, rows):
        if path.name == "records.jsonl":
            raise OSError("synthetic write failure")
        return write_jsonl(path, rows)
    monkeypatch.setattr(pipeline, "atomic_write_jsonl", fail_records_write)
    with pytest.raises(OSError, match="synthetic write failure"):
        cli.main(["build-candidates", "--config", str(config), "--run-id", "failed-write"])
    assert not (data_root / "processed" / "failed-write").exists()


def test_rollup_write_failure_does_not_publish_partial_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, repo, snapshot = _fixture(tmp_path)
    write_bytes = rollup._write_bytes

    def fail_summary_write(path, payload):
        if path.name == "summary.json":
            raise OSError("synthetic write failure")
        return write_bytes(path, payload)

    monkeypatch.setattr(rollup, "_write_bytes", fail_summary_write)
    with pytest.raises(OSError, match="synthetic write failure"):
        _build(data_root, repo, snapshot)
    assert list((data_root / "processed").iterdir()) == []
