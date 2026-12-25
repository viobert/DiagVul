from __future__ import annotations

from copy import deepcopy
import hashlib
import io
from pathlib import Path
import tarfile
from typing import Any

import pytest

import diagvul.collection.acquire as acquire_module
import diagvul.collection.acquisition_migration as migration_module
from diagvul.collection.acquire import (
    ACQUIRE_PIPELINE_SCHEMA_VERSION,
    ACQUIRE_RUN_SCHEMA_VERSION,
    AcquisitionPaths,
    GitAcquisitionTask,
    ReferenceAssociation,
)
from diagvul.collection.acquire_config import AcquireConfig
from diagvul.collection.evidence import AcquisitionFailure, ArtifactRef
from diagvul.collection.storage import (
    atomic_write_json,
    atomic_write_jsonl,
    read_json_object,
    read_jsonl,
)


def _task_id(repository_url: str, requested_commit: str) -> str:
    return hashlib.sha256(
        f"{repository_url}\0{requested_commit}".encode("utf-8")
    ).hexdigest()


def _write_legacy_source_archive(path: Path) -> str:
    payload = b'"""Frozen v4 test source."""\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    member = tarfile.TarInfo("src/cvedata_collect/legacy.py")
    member.size = len(payload)
    member.mtime = 0
    member.mode = 0o644
    with tarfile.open(path, mode="w:") as archive:
        archive.addfile(member, io.BytesIO(payload))
    return migration_module._source_fingerprint_from_tar(path)


def _legacy_repository_unavailable_state(
    *, task_id: str, requested_commit: str
) -> dict[str, Any]:
    return {
        "schema_version": "cvedata_collect.git_task_state.v1",
        "task_id": task_id,
        "status": "retryable_incomplete",
        "attempt": 1,
        "acquired_at": "2026-08-08T01:00:00Z",
        "completed_at": None,
        "requested_commit": requested_commit,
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
            "stage": "git_fetch",
            "code": "repository_unavailable",
            "message": "Repository is unavailable.",
            "retryable": True,
            "context": {
                "original_error_code": "repo_fetch_failed",
                "stderr": (
                    "fatal: could not read Username for 'https://github.com': "
                    "terminal prompts disabled"
                ),
            },
        },
    }


def _make_legacy_run(tmp_path: Path) -> tuple[AcquireConfig, AcquisitionPaths, str]:
    config = AcquireConfig(data_root=(tmp_path / "data").resolve())
    paths = AcquisitionPaths(config.data_root, "legacy-run")
    repository_url = "https://github.com/example/private-project"
    requested_commit = "a" * 40
    task_id = _task_id(repository_url, requested_commit)
    association = ReferenceAssociation(
        cve_id="CVE-2025-0001",
        date_published="2025-01-01T00:00:00Z",
        record_path="cves/2025/0xxx/CVE-2025-0001.json",
        cve_record_artifact=ArtifactRef(
            sha256="0" * 64,
            size=2,
            media_type="application/json",
            encoding="utf-8",
        ),
        original_url=(
            "https://github.com/example/private-project/commit/"
            f"{requested_commit}"
        ),
        provider="github",
        repo_url=repository_url,
        commit=requested_commit,
        containers=("cna",),
        tags=("Patch",),
    )
    task = GitAcquisitionTask(
        task_id=task_id,
        provider="github",
        repo_url=repository_url,
        requested_commit=requested_commit,
        associations=(association,),
    )

    paths.run_root.mkdir(parents=True, exist_ok=True)
    paths.raw_run_root.mkdir(parents=True, exist_ok=True)
    atomic_write_jsonl(paths.git_tasks_jsonl, [task.to_dict()])
    atomic_write_json(
        paths.git_state(task_id),
        _legacy_repository_unavailable_state(
            task_id=task_id, requested_commit=requested_commit
        ),
    )

    migration_root = (
        paths.raw_run_root
        / "migrations"
        / migration_module.MIGRATION_ID
    )
    source_fingerprint = _write_legacy_source_archive(
        migration_root / "source_v4.tar"
    )
    snapshot_sha = "b" * 40
    atomic_write_json(
        paths.run_manifest,
        {
            "schema_version": migration_module.LEGACY_RUN_SCHEMA_VERSION,
            "pipeline_schema_version": (
                migration_module.LEGACY_PIPELINE_SCHEMA_VERSION
            ),
            "implementation_fingerprint": source_fingerprint,
            "run_id": paths.run_id,
            "created_at": "2026-08-08T00:00:00Z",
            "contract_fingerprint": config.contract_fingerprint(),
            "contract": config.contract_dict(),
            "cvelist_snapshot_sha": snapshot_sha,
        },
    )
    atomic_write_json(
        paths.summary,
        {
            "schema_version": "cvedata_collect.acquire_summary.v1",
            "status": "incomplete_retryable",
            "run_id": paths.run_id,
            "created_at": "2026-08-08T01:00:00Z",
            "contract_fingerprint": config.contract_fingerprint(),
            "cvelist_snapshot_sha": snapshot_sha,
            "date_range": config.date_range.to_dict(),
            "discovery": {},
            "nvd": {"retryable_batches": 0, "unprocessed_batches": 0},
            "git": {
                "complete_tasks": 0,
                "retryable_tasks": 1,
                "permanent_failure_tasks": 0,
                "unprocessed_tasks": 0,
                "failure_code_counts": {"repository_unavailable": 1},
            },
            "notes": [],
        },
    )
    return config, paths, task_id


def test_v4_to_v5_migration_succeeds_and_is_idempotent(tmp_path: Path) -> None:
    config, paths, task_id = _make_legacy_run(tmp_path)

    first = migration_module.migrate_acquisition_v4_to_v5(
        config,
        run_id=paths.run_id,
        expected_state_count=1,
    )

    assert first["status"] == "complete"
    assert first["state_change_count"] == 1
    assert first["counts_before"] == {
        "complete": 0,
        "retryable_incomplete": 1,
        "permanent_failure": 0,
        "unprocessed": 0,
    }
    assert first["counts_after"] == {
        "complete": 0,
        "retryable_incomplete": 0,
        "permanent_failure": 1,
        "unprocessed": 0,
    }
    state = read_json_object(paths.git_state(task_id))
    assert state["status"] == "permanent_failure"
    assert state["error"]["code"] == "repository_unavailable"
    assert state["error"]["retryable"] is False

    manifest = read_json_object(paths.run_manifest)
    assert manifest["schema_version"] == ACQUIRE_RUN_SCHEMA_VERSION
    assert manifest["pipeline_schema_version"] == ACQUIRE_PIPELINE_SCHEMA_VERSION
    assert manifest["implementation_fingerprint"] == (
        migration_module._implementation_fingerprint()
    )
    assert [entry["migration_id"] for entry in manifest["migration_history"]] == [
        migration_module.MIGRATION_ID
    ]
    summary = read_json_object(paths.summary)
    assert summary["status"] == "completed_with_gaps"
    assert summary["git"]["retryable_tasks"] == 0
    assert summary["git"]["permanent_failure_tasks"] == 1

    stable_paths = [
        paths.run_manifest,
        paths.summary,
        paths.git_state(task_id),
        Path(first["migration_manifest"]),
        Path(first["migration_manifest"]).with_name("acquire_manifest_v5.json"),
        Path(first["migration_manifest"]).with_name("completion.json"),
    ]
    before_rerun = {path: path.read_bytes() for path in stable_paths}
    second = migration_module.migrate_acquisition_v4_to_v5(
        config,
        run_id=paths.run_id,
        expected_state_count=1,
    )

    assert second == first
    assert {path: path.read_bytes() for path in stable_paths} == before_rerun


def test_v4_to_v5_migration_rejects_unknown_third_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, paths, task_id = _make_legacy_run(tmp_path)
    real_write_fence = migration_module._write_fence

    def write_fence_then_tamper(*args: Any, **kwargs: Any) -> None:
        real_write_fence(*args, **kwargs)
        state = read_json_object(paths.git_state(task_id))
        state["attempt"] = 2
        atomic_write_json(paths.git_state(task_id), state)

    monkeypatch.setattr(
        migration_module, "_write_fence", write_fence_then_tamper
    )

    with pytest.raises(ValueError, match="unknown third image"):
        migration_module.migrate_acquisition_v4_to_v5(
            config,
            run_id=paths.run_id,
            expected_state_count=1,
        )

    manifest = read_json_object(paths.run_manifest)
    assert manifest["schema_version"] == migration_module.FENCE_RUN_SCHEMA_VERSION
    assert read_json_object(paths.git_state(task_id))["attempt"] == 2
    migration_manifest = (
        paths.raw_run_root
        / "migrations"
        / migration_module.MIGRATION_ID
        / "migration_manifest.json"
    )
    assert not migration_manifest.exists()


def test_v4_to_v5_migration_recovers_if_plan_publish_was_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, paths, _task_id_value = _make_legacy_run(tmp_path)
    real_atomic_write_json = migration_module.atomic_write_json
    interrupted = False

    def interrupt_plan(path: Path, value: Any) -> None:
        nonlocal interrupted
        if Path(path).name == "migration_plan.json" and not interrupted:
            interrupted = True
            raise RuntimeError("simulated crash before plan publication")
        real_atomic_write_json(path, value)

    monkeypatch.setattr(
        migration_module, "atomic_write_json", interrupt_plan
    )
    with pytest.raises(RuntimeError, match="simulated crash"):
        migration_module.migrate_acquisition_v4_to_v5(
            config,
            run_id=paths.run_id,
            expected_state_count=1,
        )

    migration_root = (
        paths.raw_run_root / "migrations" / migration_module.MIGRATION_ID
    )
    assert not (migration_root / "migration_plan.json").exists()
    assert read_json_object(paths.run_manifest)["schema_version"] == (
        migration_module.LEGACY_RUN_SCHEMA_VERSION
    )

    monkeypatch.setattr(
        migration_module, "atomic_write_json", real_atomic_write_json
    )
    result = migration_module.migrate_acquisition_v4_to_v5(
        config,
        run_id=paths.run_id,
        expected_state_count=1,
    )
    assert result["status"] == "complete"


def test_completed_migration_remains_verifiable_after_acquisition_progress(
    tmp_path: Path,
) -> None:
    config, paths, _migrated_task_id = _make_legacy_run(tmp_path)
    rows = read_jsonl(paths.git_tasks_jsonl)
    pending = deepcopy(rows[0])
    pending_commit = "c" * 40
    pending["requested_commit"] = pending_commit
    pending["task_id"] = _task_id(pending["repo_url"], pending_commit)
    for association in pending["associations"]:
        association["commit"] = pending_commit
        association["original_url"] = (
            "https://github.com/example/private-project/commit/"
            f"{pending_commit}"
        )
    atomic_write_jsonl(paths.git_tasks_jsonl, [rows[0], pending])
    summary = read_json_object(paths.summary)
    summary["git"]["unprocessed_tasks"] = 1
    atomic_write_json(paths.summary, summary)

    first = migration_module.migrate_acquisition_v4_to_v5(
        config,
        run_id=paths.run_id,
        expected_state_count=1,
    )
    assert first["counts_after"]["unprocessed"] == 1

    pending_task = acquire_module.GitAcquisitionTask.from_mapping(pending)
    pending_failure = AcquisitionFailure(
        stage="git_fetch",
        code="commit_unavailable",
        message="The referenced commit is unavailable.",
        retryable=False,
        context={},
    )
    atomic_write_json(
        paths.git_state(pending_task.task_id),
        acquire_module._git_failure_state(
            pending_task,
            pending_failure,
            attempt=1,
            acquired_at="2026-08-08T02:00:00Z",
        ),
    )
    manifest = read_json_object(paths.run_manifest)
    manifest["latest_indexes"] = {"updated_at": "2026-08-08T02:00:00Z"}
    atomic_write_json(paths.run_manifest, manifest)

    repeated = migration_module.migrate_acquisition_v4_to_v5(
        config,
        run_id=paths.run_id,
        expected_state_count=1,
    )
    assert repeated["counts_after"] == first["counts_after"]
    assert repeated["current_counts"] == {
        "complete": 0,
        "retryable_incomplete": 0,
        "permanent_failure": 2,
        "unprocessed": 0,
    }
