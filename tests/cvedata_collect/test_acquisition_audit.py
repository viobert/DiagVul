from __future__ import annotations

import json
from pathlib import Path

import pytest

import diagvul.collection.acquire as acquire_module
from diagvul.collection import acquisition_audit as audit
from diagvul.collection.evidence import (
    ArtifactRef,
    EvidenceManifest,
    EvidenceStore,
    FileStatus,
    SourceBlobEvidence,
)
from diagvul.collection.storage import atomic_write_json, atomic_write_jsonl, read_json_object


def _source_ref(store: EvidenceStore, text: str) -> ArtifactRef:
    return store.put_text(text, media_type="text/x-c++src")


def _ordered_sources(
    values: list[SourceBlobEvidence],
) -> tuple[SourceBlobEvidence, ...]:
    return tuple(
        sorted(
            values,
            key=lambda item: (
                item.old_path or "",
                item.new_path or "",
                item.status,
            ),
        )
    )


def _task_rows(
    store: EvidenceStore,
    *,
    run_id: str,
    snapshot: str,
    provider: str,
    repository_url: str,
    requested_commit: str,
    resolved_commit: str,
    parent: str,
    cve_ids: tuple[str, ...],
    sources: tuple[SourceBlobEvidence, ...],
    patch_text: str,
) -> list[dict[str, object]]:
    task_id = acquire_module._git_task_id(repository_url, requested_commit)
    message = store.put_text("Fix bounds handling\n", media_type="text/plain")
    patch = store.put_text(patch_text, media_type="application/vnd.git.patch")
    file_statuses = tuple(
        FileStatus(
            parent=item.parent,
            status=item.status,
            old_path=item.old_path,
            new_path=item.new_path,
        )
        for item in sources
    )
    rows: list[dict[str, object]] = []
    for cve_id in cve_ids:
        cve_record = store.put_text(
            json.dumps({"cveMetadata": {"cveId": cve_id}}, sort_keys=True),
            media_type="application/json",
        )
        if provider == "github":
            reference_url = (
                f"https://github.com/acme/widget/commit/{requested_commit}"
            )
        elif provider == "gitlab":
            reference_url = (
                f"https://gitlab.com/acme/widget/-/commit/{requested_commit}"
            )
        else:
            reference_url = f"https://git.kernel.org/stable/c/{requested_commit}"
        association = acquire_module.ReferenceAssociation(
            cve_id=cve_id,
            date_published="2026-07-01T00:00:00Z",
            record_path=f"cves/2026/0xxx/{cve_id}.json",
            cve_record_artifact=cve_record,
            original_url=reference_url,
            provider=provider,
            repo_url=repository_url,
            commit=requested_commit,
            containers=("cna",),
            tags=("patch",),
        )
        evidence_id = acquire_module._evidence_id(
            run_id,
            snapshot,
            resolved_commit,
            association,
            requested_commit,
        )
        manifest = EvidenceManifest(
            evidence_id=evidence_id,
            acquisition_run_id=run_id,
            cve_id=cve_id,
            cvelist_snapshot_sha=snapshot,
            cve_record_artifact=cve_record,
            reference_url=reference_url,
            reference_provider=provider,
            reference_containers=("cna",),
            reference_tags=("patch",),
            repository_url=repository_url,
            requested_commit=requested_commit,
            resolved_commit=resolved_commit,
            parents=(parent,),
            message_artifact=message,
            patch_artifact=patch,
            patch_scope="c_cpp_changed_paths",
            file_statuses=file_statuses,
            source_files=sources,
            acquisition_status="complete",
            error=None,
            acquired_at="2026-08-26T00:00:00Z",
        )
        store.write_manifest(manifest)
        rows.append(
            {
                "schema_version": acquire_module.GIT_EVIDENCE_INDEX_SCHEMA_VERSION,
                "task_id": task_id,
                "evidence_id": evidence_id,
                "cve_id": cve_id,
                "reference_url": reference_url,
                "provider": provider,
                "repository_url": repository_url,
                "requested_commit": requested_commit,
                "resolved_commit": resolved_commit,
                "has_cpp_change": True,
                "source_file_evidence_count": len(sources),
            }
        )
    return rows


def _terminal_fixture(tmp_path: Path) -> dict[str, object]:
    data_root = (tmp_path / "data").resolve()
    run_id = "terminal-quality-fixture"
    snapshot = "9" * 40
    raw_run_root = data_root / "raw" / "acquisitions" / run_id
    run_root = data_root / "runs" / run_id
    raw_run_root.mkdir(parents=True)
    run_root.mkdir(parents=True)
    store = EvidenceStore(data_root / "raw" / "evidence")

    shared_old = _source_ref(store, "int f(void) { return 1; }\n")
    shared_new = _source_ref(store, "int f(void) { return 0; }\n")
    added_test = _source_ref(store, "int test_fix(void) { return 0; }\n")
    removed_doc = _source_ref(store, "int docs_example(void) { return 1; }\n")
    github_parent = "b" * 40
    github_sources = _ordered_sources(
        [
            SourceBlobEvidence(
                parent=github_parent,
                status="M",
                old_path="src/a.c",
                new_path="src/a.c",
                language="c",
                old_blob=shared_old,
                new_blob=shared_new,
            ),
            SourceBlobEvidence(
                parent=github_parent,
                status="A",
                old_path=None,
                new_path="tests/test_case.cpp",
                language="cpp",
                old_blob=None,
                new_blob=added_test,
            ),
            SourceBlobEvidence(
                parent=github_parent,
                status="D",
                old_path="docs/removed.h",
                new_path=None,
                language="cpp",
                old_blob=removed_doc,
                new_blob=None,
            ),
        ]
    )
    rows = _task_rows(
        store,
        run_id=run_id,
        snapshot=snapshot,
        provider="github",
        repository_url="https://github.com/acme/widget.git",
        requested_commit="a" * 40,
        resolved_commit="a" * 40,
        parent=github_parent,
        cve_ids=("CVE-2026-0001", "CVE-2026-0002"),
        sources=github_sources,
        patch_text=(
            "diff --git a/src/a.c b/src/a.c\n"
            "--- a/src/a.c\n+++ b/src/a.c\n"
            "-int f(void) { return 1; }\n"
            "+int f(void) { return 0; }\n"
        ),
    )

    kernel_old = _source_ref(store, "int kernel_old;\n")
    kernel_new = _source_ref(store, "int kernel_new;\n")
    kernel_sources = _ordered_sources(
        [
            SourceBlobEvidence(
                parent="d" * 40,
                status="M",
                old_path="drivers/k.c",
                new_path="drivers/k.c",
                language="c",
                old_blob=kernel_old,
                new_blob=kernel_new,
            )
        ]
    )
    rows.extend(
        _task_rows(
            store,
            run_id=run_id,
            snapshot=snapshot,
            provider="kernel",
            repository_url=(
                "https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git"
            ),
            requested_commit="c" * 40,
            resolved_commit="c" * 40,
            parent="d" * 40,
            cve_ids=("CVE-2026-0001",),
            sources=kernel_sources,
            patch_text=(
                "diff --git a/drivers/k.c b/drivers/k.c\n"
                "--- a/drivers/k.c\n+++ b/drivers/k.c\n"
                "-int kernel_old;\n+int kernel_new;\n"
            ),
        )
    )

    generated_old = _source_ref(store, "int generated_old;\n")
    generated_new = _source_ref(store, "int generated_new;\n")
    gitlab_sources = _ordered_sources(
        [
            SourceBlobEvidence(
                parent="f" * 40,
                status="M",
                old_path="ext/foo.zep.c",
                new_path="ext/foo.zep.c",
                language="c",
                old_blob=generated_old,
                new_blob=generated_new,
            )
        ]
    )
    rows.extend(
        _task_rows(
            store,
            run_id=run_id,
            snapshot=snapshot,
            provider="gitlab",
            repository_url="https://gitlab.com/acme/widget.git",
            requested_commit="e" * 40,
            resolved_commit="e" * 40,
            parent="f" * 40,
            cve_ids=("CVE-2026-0003",),
            sources=gitlab_sources,
            patch_text=(
                "diff --git a/ext/foo.zep.c b/ext/foo.zep.c\n"
                "--- a/ext/foo.zep.c\n+++ b/ext/foo.zep.c\n"
                "-int generated_old;\n+int generated_new;\n"
            ),
        )
    )

    index_path = raw_run_root / "git_evidence_index.jsonl"
    assert atomic_write_jsonl(index_path, rows) == 4
    index_descriptor = {
        "path": index_path.name,
        "rows": 4,
        "sha256": acquire_module._sha256_file(index_path),
    }
    assert str(index_descriptor["sha256"]).startswith("sha256:")
    date_range = {
        "start": "2026-06-01T00:00:00Z",
        "end": "2026-08-01T00:00:00Z",
    }
    contract_fingerprint = f"sha256:{'1' * 64}"
    summary = {
        "schema_version": "cvedata_collect.acquire_summary.v1",
        "status": "completed",
        "run_id": run_id,
        "created_at": "2026-08-26T01:00:00Z",
        "contract_fingerprint": contract_fingerprint,
        "cvelist_snapshot_sha": snapshot,
        "date_range": date_range,
        "discovery": {},
        "nvd": {
            "enabled": False,
            "total_batches": 0,
            "complete_batches": 0,
            "retryable_batches": 0,
            "records_found": 0,
            "records_missing": 0,
            "limited": False,
            "attribution": "fixture",
        },
        "git": {
            "total_tasks": 3,
            "complete_tasks": 3,
            "retryable_tasks": 0,
            "permanent_failure_tasks": 0,
            "unprocessed_tasks": 0,
            "cpp_tasks": 3,
            "source_file_evidence_count": 5,
            "evidence_manifest_count": 4,
            "failure_code_counts": {},
            "evidence_index": index_descriptor,
            "github_short_sha": {
                "total_tasks": 0,
                "complete_tasks": 0,
                "retryable_tasks": 0,
                "permanent_failure_tasks": 0,
                "unprocessed_tasks": 0,
            },
        },
        "notes": [],
    }
    run_manifest = {
        "schema_version": acquire_module.ACQUIRE_RUN_SCHEMA_VERSION,
        "pipeline_schema_version": acquire_module.ACQUIRE_PIPELINE_SCHEMA_VERSION,
        "run_id": run_id,
        "contract_fingerprint": contract_fingerprint,
        "contract": {"date_range": date_range},
        "cvelist_snapshot_sha": snapshot,
        "latest_indexes": {"git": index_descriptor},
    }
    atomic_write_json(raw_run_root / "summary.json", summary)
    atomic_write_json(run_root / "acquire_manifest.json", run_manifest)
    return {
        "data_root": data_root,
        "run_id": run_id,
        "index_path": index_path,
        "summary_path": raw_run_root / "summary.json",
        "corrupt_ref": shared_old,
        "store": store,
    }


def test_terminal_fixture_produces_reproducible_quality_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture = _terminal_fixture(tmp_path)
    data_root = fixture["data_root"]
    run_id = fixture["run_id"]
    assert isinstance(data_root, Path) and isinstance(run_id, str)

    first = audit.audit_acquisition(data_root, run_id)
    assert first["acquisition"]["index"]["sha256_before"].startswith("sha256:")
    assert first["acquisition"]["index"]["sha256_before"] == first[
        "acquisition"
    ]["index"]["sha256_after"]

    output = tmp_path / "quality-audit.json"
    assert (
        audit.main(
            [
                "--data-root",
                str(data_root),
                "--acquisition-run-id",
                run_id,
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert '"status": "completed"' in capsys.readouterr().out
    report = read_json_object(output)
    assert report == first
    assert report["scope"] == {
        "all_evidence_rows": 4,
        "c_cpp_evidence_rows": 4,
        "tasks": 3,
        "cves": 3,
        "repositories": 3,
        "resolved_commits": 3,
        "source_file_associations": 8,
        "unique_task_source_records": 5,
    }
    assert report["provider"]["github"]["source_file_associations"] == 6
    assert report["kernel_share"]["evidence_rows"] == {
        "numerator": 1,
        "denominator": 4,
        "percent": 25.0,
    }
    assert report["source_files"]["suffix_counts"] == {
        ".c": 4,
        ".cpp": 2,
        ".h": 2,
    }
    assert report["source_files"]["status"]["base_counts"] == {
        "A": 2,
        "M": 4,
        "D": 2,
        "R": 0,
        "C": 0,
    }
    assert report["source_files"]["missing_before"][
        "source_file_associations"
    ] == 2
    assert report["source_files"]["missing_after"][
        "source_file_associations"
    ] == 2
    assert report["path_heuristics"]["version"] == (
        "diagvul.cve_acquisition_path_heuristic.v1"
    )
    assert report["path_heuristics"]["categories"]["docs"][
        "source_file_associations"
    ] == 2
    assert report["path_heuristics"]["categories"]["test"][
        "source_file_associations"
    ] == 2
    assert report["path_heuristics"]["categories"][
        "generated_high_precision"
    ]["source_file_associations"] == 1
    assert report["relationships"]["cve_to_tasks"]["multiple_groups"] == 1
    assert report["relationships"]["task_to_cves"]["multiple_groups"] == 1
    assert report["relationships"]["task_source_associations"][
        "duplicate_excess"
    ] == 3
    assert report["duplicates"]["exact_before_after_pair"][
        "duplicate_excess"
    ] == 1


def test_nonterminal_acquisition_is_rejected_without_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture = _terminal_fixture(tmp_path)
    summary_path = fixture["summary_path"]
    assert isinstance(summary_path, Path)
    summary = read_json_object(summary_path)
    summary["status"] = "incomplete_retryable"
    atomic_write_json(summary_path, summary)
    output = tmp_path / "must-not-exist.json"

    result = audit.main(
        [
            "--data-root",
            str(fixture["data_root"]),
            "--acquisition-run-id",
            str(fixture["run_id"]),
            "--output",
            str(output),
        ]
    )

    assert result == 2
    assert "Acquisition is not terminal" in capsys.readouterr().err
    assert not output.exists()


def test_index_descriptor_drift_is_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture = _terminal_fixture(tmp_path)
    index_path = fixture["index_path"]
    assert isinstance(index_path, Path)
    index_path.write_bytes(index_path.read_bytes() + b"\n")
    output = tmp_path / "must-not-exist.json"

    result = audit.main(
        [
            "--data-root",
            str(fixture["data_root"]),
            "--acquisition-run-id",
            str(fixture["run_id"]),
            "--output",
            str(output),
        ]
    )

    assert result == 2
    assert "differs from the terminal summary hash" in capsys.readouterr().err
    assert not output.exists()


def test_corrupt_cas_object_is_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture = _terminal_fixture(tmp_path)
    store = fixture["store"]
    reference = fixture["corrupt_ref"]
    assert isinstance(store, EvidenceStore) and isinstance(reference, ArtifactRef)
    store.object_path(reference.sha256).write_bytes(b"X" * reference.size)
    output = tmp_path / "must-not-exist.json"

    result = audit.main(
        [
            "--data-root",
            str(fixture["data_root"]),
            "--acquisition-run-id",
            str(fixture["run_id"]),
            "--output",
            str(output),
        ]
    )

    assert result == 2
    assert "hash mismatch" in capsys.readouterr().err
    assert not output.exists()
