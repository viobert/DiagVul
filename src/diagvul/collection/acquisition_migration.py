"""Explicit, auditable migrations for resumable raw-acquisition runs."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
from typing import Any, Callable, Mapping

from .acquire import (
    ACQUIRE_PIPELINE_SCHEMA_VERSION,
    ACQUIRE_RUN_SCHEMA_VERSION,
    AcquisitionPaths,
    _global_acquisition_lock,
    _implementation_fingerprint,
    _load_and_validate_run_manifest,
    _load_git_tasks,
    _verify_git_failure_state,
)
from .acquire_config import AcquireConfig
from .evidence import AcquisitionFailure
from .schema import utc_now_iso
from .storage import (
    RunLayout,
    RunStorage,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_jsonl,
    read_json_object,
)


LEGACY_RUN_SCHEMA_VERSION = "cvedata_collect.acquire_run.v2"
LEGACY_PIPELINE_SCHEMA_VERSION = "cvedata_collect.acquire_pipeline.v4"
MIGRATION_ID = "repository_unavailable_v4_to_v5"
MIGRATION_SCHEMA_VERSION = "cvedata_collect.acquire_migration.v1"
MIGRATION_PLAN_SCHEMA_VERSION = "cvedata_collect.acquire_migration_plan.v1"
FENCE_RUN_SCHEMA_VERSION = "cvedata_collect.acquire_run.migrating_v4_to_v5.v1"
FENCE_PIPELINE_SCHEMA_VERSION = (
    "cvedata_collect.acquire_pipeline.migrating_v4_to_v5.v1"
)

ProgressCallback = Callable[[str], None]


def migrate_acquisition_v4_to_v5(
    config: AcquireConfig,
    *,
    run_id: str,
    expected_state_count: int,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Reclassify the v4 repository-local terminal states and publish v5.

    This command is deliberately explicit.  Normal acquisition never changes
    an existing run's implementation identity, and this migration refuses any
    state that is not byte-for-byte one of its recorded pre/post images.
    """

    config.validate()
    if type(expected_state_count) is not int or expected_state_count < 1:
        raise ValueError("`expected_state_count` must be a positive integer.")
    reporter = progress or (lambda _message: None)
    paths = AcquisitionPaths(config.data_root, run_id)
    storage = RunStorage(RunLayout(config.data_root, run_id))
    migration_root = paths.raw_run_root / "migrations" / MIGRATION_ID
    plan_path = migration_root / "migration_plan.json"

    with _global_acquisition_lock(config.data_root), storage.acquire_lock():
        if not paths.run_manifest.is_file():
            raise FileNotFoundError(
                f"Cannot migrate acquisition without manifest: {paths.run_manifest}"
            )
        manifest = read_json_object(paths.run_manifest)
        if _is_target_manifest(manifest):
            result = _verify_completed_migration(
                config,
                paths=paths,
                migration_root=migration_root,
                expected_state_count=expected_state_count,
            )
            _write_completion(paths, migration_root)
            return result

        target_fingerprint = _implementation_fingerprint()
        if manifest.get("schema_version") == LEGACY_RUN_SCHEMA_VERSION:
            _verify_legacy_manifest(config, paths, manifest)
            if plan_path.is_file():
                plan = read_json_object(plan_path)
                _verify_plan(
                    plan,
                    paths=paths,
                    migration_root=migration_root,
                    manifest=manifest,
                    target_fingerprint=target_fingerprint,
                    expected_state_count=expected_state_count,
                )
            else:
                reporter("准备 v4→v5 迁移清单、状态快照与 postimage")
                plan = _prepare_plan(
                    config,
                    paths=paths,
                    migration_root=migration_root,
                    manifest=manifest,
                    target_fingerprint=target_fingerprint,
                    expected_state_count=expected_state_count,
                )
            _write_fence(paths, manifest, plan_path, plan)
            manifest = read_json_object(paths.run_manifest)
        elif manifest.get("schema_version") == FENCE_RUN_SCHEMA_VERSION:
            if not plan_path.is_file():
                raise ValueError("Migration fence exists without its immutable plan.")
            plan = read_json_object(plan_path)
            if plan.get("contract_fingerprint") != config.contract_fingerprint():
                raise ValueError(
                    "Migration fence contract differs from the supplied config."
                )
            _verify_plan(
                plan,
                paths=paths,
                migration_root=migration_root,
                manifest=None,
                target_fingerprint=target_fingerprint,
                expected_state_count=expected_state_count,
            )
            _verify_fence(manifest, plan_path, plan)
        else:
            raise ValueError(
                "Run is neither a supported v4 source, a v4→v5 fence, nor v5."
            )

        reporter(
            f"迁移 {len(plan['changes']):,} 个严格匹配的 Git failure states"
        )
        _apply_state_postimages(paths, migration_root, plan)
        _apply_summary_postimage(paths, migration_root, plan)
        counts_after = _inventory_counts(paths)
        if counts_after != plan["counts_after"]:
            raise ValueError(
                "Post-migration Git state counts differ from the immutable plan."
            )

        record = _write_or_verify_migration_record(
            paths,
            migration_root=migration_root,
            plan=plan,
            counts_after=counts_after,
        )
        _publish_target_manifest(
            paths,
            migration_root=migration_root,
            plan=plan,
            record=record,
        )
        result = _verify_completed_migration(
            config,
            paths=paths,
            migration_root=migration_root,
            expected_state_count=expected_state_count,
        )
        _write_completion(paths, migration_root)
        reporter("v4→v5 迁移发布并验证完成")
        return result


def _prepare_plan(
    config: AcquireConfig,
    *,
    paths: AcquisitionPaths,
    migration_root: Path,
    manifest: Mapping[str, Any],
    target_fingerprint: str,
    expected_state_count: int,
) -> dict[str, Any]:
    migration_root.mkdir(parents=True, exist_ok=True)
    source_archive = migration_root / "source_v4.tar"
    if not source_archive.is_file():
        raise FileNotFoundError(
            "Legacy source snapshot must be frozen before editing collector code: "
            f"{source_archive}"
        )
    source_fingerprint = _source_fingerprint_from_tar(source_archive)
    if source_fingerprint != manifest.get("implementation_fingerprint"):
        raise ValueError(
            "Legacy source archive differs from the v4 manifest fingerprint."
        )

    manifest_bytes = paths.run_manifest.read_bytes()
    summary_bytes = paths.summary.read_bytes()
    _write_exact_backup(
        migration_root / "acquire_manifest_v4.json", manifest_bytes
    )
    _write_exact_backup(migration_root / "summary_v4.json", summary_bytes)
    summary = _json_object_bytes(summary_bytes, "legacy acquisition summary")
    tasks = _load_git_tasks(paths.git_tasks_jsonl)
    task_by_id = {task.task_id: task for task in tasks}
    if len(task_by_id) != len(tasks):
        raise ValueError("Git task index contains duplicate task ids.")

    inventory: list[dict[str, Any]] = []
    changes: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    failure_codes: Counter[str] = Counter()
    expected_state_paths: set[Path] = set()
    started_at = utc_now_iso()
    for task in sorted(tasks, key=lambda item: item.task_id):
        state_path = paths.git_state(task.task_id)
        expected_state_paths.add(state_path)
        relative_state = state_path.relative_to(paths.run_root).as_posix()
        if not state_path.is_file():
            counts["unprocessed"] += 1
            inventory.append(
                {
                    "task_id": task.task_id,
                    "path": relative_state,
                    "status": "unprocessed",
                    "sha256": None,
                    "error_code": None,
                }
            )
            continue
        before = state_path.read_bytes()
        state = _json_object_bytes(before, f"Git state {task.task_id}")
        if (
            state.get("task_id") != task.task_id
            or state.get("requested_commit") != task.requested_commit
        ):
            raise ValueError("Git state differs from its deterministic task index.")
        status = state.get("status")
        if status not in {"complete", "retryable_incomplete", "permanent_failure"}:
            raise ValueError(f"Invalid Git state status for {task.task_id}.")
        counts[str(status)] += 1
        error_code = None
        if status != "complete":
            error_value = state.get("error")
            if not isinstance(error_value, Mapping):
                raise ValueError("Git failure state has no typed error.")
            failure = AcquisitionFailure.from_mapping(error_value)
            error_code = failure.code
            failure_codes[failure.code] += 1
            if failure.code == "repository_unavailable" and failure.retryable:
                _verify_legacy_repository_unavailable_candidate(state)
                after = dict(state)
                after["status"] = "permanent_failure"
                after_error = dict(error_value)
                after_error["retryable"] = False
                after["error"] = after_error
                _verify_git_failure_state(task, after)
                after_bytes = _json_bytes(after)
                before_path = (
                    migration_root
                    / "preimages"
                    / task.task_id[:2]
                    / f"{task.task_id}.json"
                )
                after_path = (
                    migration_root
                    / "postimages"
                    / task.task_id[:2]
                    / f"{task.task_id}.json"
                )
                _write_exact_backup(before_path, before)
                _write_exact_backup(after_path, after_bytes)
                changes.append(
                    {
                        "task_id": task.task_id,
                        "repository_url": task.repo_url,
                        "requested_commit": task.requested_commit,
                        "attempt": state.get("attempt"),
                        "state_path": relative_state,
                        "preimage_path": before_path.relative_to(
                            migration_root
                        ).as_posix(),
                        "postimage_path": after_path.relative_to(
                            migration_root
                        ).as_posix(),
                        "before_sha256": _sha256_bytes(before),
                        "after_sha256": _sha256_bytes(after_bytes),
                        "error_code": failure.code,
                        "original_error_code": failure.context.get(
                            "original_error_code"
                        ),
                    }
                )
            else:
                _verify_git_failure_state(task, state)
        inventory.append(
            {
                "task_id": task.task_id,
                "path": relative_state,
                "status": status,
                "sha256": _sha256_bytes(before),
                "error_code": error_code,
            }
        )

    actual_state_paths = set(paths.git_state_root.glob("*/*.json"))
    extras = sorted(str(path) for path in actual_state_paths - expected_state_paths)
    if extras:
        raise ValueError(
            "Git state tree contains files absent from its index: "
            f"{extras[:3]}"
        )
    if len(changes) != expected_state_count:
        raise ValueError(
            f"Expected {expected_state_count} migration states, found {len(changes)}."
        )

    counts_before = _closed_counts(counts, total_tasks=len(tasks))
    _verify_summary_counts(summary, counts_before, failure_codes)
    counts_after = dict(counts_before)
    counts_after["retryable_incomplete"] -= len(changes)
    counts_after["permanent_failure"] += len(changes)
    target_summary = _target_summary(
        summary,
        counts_after=counts_after,
        migrated_count=len(changes),
    )
    target_summary_bytes = _json_bytes(target_summary)
    _write_exact_backup(migration_root / "summary_v5.json", target_summary_bytes)

    inventory_path = migration_root / "pre_migration_state_inventory.jsonl"
    changes_path = migration_root / "state_changes.jsonl"
    atomic_write_jsonl(inventory_path, inventory)
    atomic_write_jsonl(changes_path, changes)
    plan = {
        "schema_version": MIGRATION_PLAN_SCHEMA_VERSION,
        "migration_id": MIGRATION_ID,
        "run_id": paths.run_id,
        "started_at": started_at,
        "contract_fingerprint": config.contract_fingerprint(),
        "cvelist_snapshot_sha": manifest["cvelist_snapshot_sha"],
        "source": {
            "run_schema_version": LEGACY_RUN_SCHEMA_VERSION,
            "pipeline_schema_version": LEGACY_PIPELINE_SCHEMA_VERSION,
            "implementation_fingerprint": source_fingerprint,
            "manifest_sha256": _sha256_bytes(manifest_bytes),
            "summary_sha256": _sha256_bytes(summary_bytes),
            "source_archive_path": source_archive.relative_to(
                paths.raw_run_root
            ).as_posix(),
            "source_archive_sha256": _sha256_file(source_archive),
        },
        "target": {
            "run_schema_version": ACQUIRE_RUN_SCHEMA_VERSION,
            "pipeline_schema_version": ACQUIRE_PIPELINE_SCHEMA_VERSION,
            "implementation_fingerprint": target_fingerprint,
            "summary_sha256": _sha256_bytes(target_summary_bytes),
        },
        "predicate": {
            "state_schema_version": "cvedata_collect.git_task_state.v1",
            "status": "retryable_incomplete",
            "error_code": "repository_unavailable",
            "error_retryable": True,
            "original_error_code": "repo_fetch_failed",
            "stderr_markers": ["repository not found", "could not read username"],
            "partial_evidence": False,
        },
        "expected_state_count": expected_state_count,
        "repository_count": len({row["repository_url"] for row in changes}),
        "counts_before": counts_before,
        "counts_after": counts_after,
        "inventory": {
            "path": inventory_path.relative_to(migration_root).as_posix(),
            "rows": len(inventory),
            "sha256": _sha256_file(inventory_path),
        },
        "state_changes": {
            "path": changes_path.relative_to(migration_root).as_posix(),
            "rows": len(changes),
            "sha256": _sha256_file(changes_path),
        },
        "changes": changes,
    }
    atomic_write_json(migration_root / "migration_plan.json", plan)
    return plan


def _verify_legacy_repository_unavailable_candidate(
    state: Mapping[str, Any],
) -> None:
    empty_fields = {
        "completed_at": None,
        "resolved_commit": None,
        "parents": [],
        "message_artifact": None,
        "patch_artifact": None,
        "patch_scope": "none",
        "file_status_count": 0,
        "has_cpp_change": False,
        "source_file_evidence_count": 0,
        "evidence_ids": [],
    }
    for field, expected in empty_fields.items():
        if state.get(field) != expected or type(state.get(field)) is not type(expected):
            raise ValueError(
                "Legacy repository-unavailable state has partial evidence in "
                f"`{field}`."
            )
    error = AcquisitionFailure.from_mapping(state["error"])
    context = error.context
    stderr = context.get("stderr")
    if (
        state.get("schema_version") != "cvedata_collect.git_task_state.v1"
        or state.get("status") != "retryable_incomplete"
        or error.stage != "git_fetch"
        or error.code != "repository_unavailable"
        or error.retryable is not True
        or context.get("original_error_code") != "repo_fetch_failed"
        or not isinstance(stderr, str)
        or not any(
            marker in stderr.lower()
            for marker in ("repository not found", "could not read username")
        )
    ):
        raise ValueError(
            "Legacy repository-unavailable state misses migration predicate."
        )


def _write_fence(
    paths: AcquisitionPaths,
    manifest: Mapping[str, Any],
    plan_path: Path,
    plan: Mapping[str, Any],
) -> None:
    fence = dict(manifest)
    fence["schema_version"] = FENCE_RUN_SCHEMA_VERSION
    fence["pipeline_schema_version"] = FENCE_PIPELINE_SCHEMA_VERSION
    fence["migration_fence"] = {
        "migration_id": MIGRATION_ID,
        "plan_path": plan_path.relative_to(paths.raw_run_root).as_posix(),
        "plan_sha256": _sha256_file(plan_path),
    }
    atomic_write_json(paths.run_manifest, fence)


def _verify_fence(
    manifest: Mapping[str, Any], plan_path: Path, plan: Mapping[str, Any]
) -> None:
    fence = manifest.get("migration_fence")
    if (
        manifest.get("pipeline_schema_version") != FENCE_PIPELINE_SCHEMA_VERSION
        or not isinstance(fence, Mapping)
        or fence.get("migration_id") != MIGRATION_ID
        or fence.get("plan_sha256") != _sha256_file(plan_path)
        or manifest.get("implementation_fingerprint")
        != plan["source"]["implementation_fingerprint"]
        or manifest.get("run_id") != plan.get("run_id")
        or manifest.get("contract_fingerprint")
        != plan.get("contract_fingerprint")
        or manifest.get("cvelist_snapshot_sha")
        != plan.get("cvelist_snapshot_sha")
    ):
        raise ValueError("Acquisition migration fence differs from its plan.")


def _verify_plan(
    plan: Mapping[str, Any],
    *,
    paths: AcquisitionPaths,
    migration_root: Path,
    manifest: Mapping[str, Any] | None,
    target_fingerprint: str,
    expected_state_count: int,
) -> None:
    if (
        plan.get("schema_version") != MIGRATION_PLAN_SCHEMA_VERSION
        or plan.get("migration_id") != MIGRATION_ID
        or plan.get("run_id") != paths.run_id
        or plan.get("expected_state_count") != expected_state_count
        or not isinstance(plan.get("changes"), list)
        or len(plan["changes"]) != expected_state_count
        or not isinstance(plan.get("source"), Mapping)
        or not isinstance(plan.get("target"), Mapping)
        or plan["target"].get("implementation_fingerprint")
        != target_fingerprint
    ):
        raise ValueError("Existing migration plan differs from this migration request.")
    source_archive = paths.raw_run_root / plan["source"]["source_archive_path"]
    if (
        _sha256_file(source_archive) != plan["source"]["source_archive_sha256"]
        or _source_fingerprint_from_tar(source_archive)
        != plan["source"]["implementation_fingerprint"]
    ):
        raise ValueError("Legacy source archive differs from the migration plan.")
    for key in ("inventory", "state_changes"):
        reference = plan[key]
        path = migration_root / reference["path"]
        if _sha256_file(path) != reference["sha256"]:
            raise ValueError(f"Migration `{key}` artifact differs from its plan.")
    if manifest is not None and _sha256_bytes(_json_bytes(manifest)) != plan[
        "source"
    ]["manifest_sha256"]:
        raise ValueError("Legacy manifest differs from the prepared migration plan.")


def _apply_state_postimages(
    paths: AcquisitionPaths, migration_root: Path, plan: Mapping[str, Any]
) -> None:
    for change in plan["changes"]:
        state_path = _safe_child(paths.run_root, change["state_path"])
        preimage_path = _safe_child(migration_root, change["preimage_path"])
        postimage_path = _safe_child(migration_root, change["postimage_path"])
        if (
            _sha256_file(preimage_path) != change["before_sha256"]
            or _sha256_file(postimage_path) != change["after_sha256"]
        ):
            raise ValueError("Migration state image differs from its recorded hash.")
        current_hash = _sha256_file(state_path)
        if current_hash == change["after_sha256"]:
            continue
        if current_hash != change["before_sha256"]:
            raise ValueError(
                f"Git state has an unknown third image: {change['task_id']}"
            )
        atomic_write_bytes(state_path, postimage_path.read_bytes())


def _apply_summary_postimage(
    paths: AcquisitionPaths, migration_root: Path, plan: Mapping[str, Any]
) -> None:
    before = plan["source"]["summary_sha256"]
    after = plan["target"]["summary_sha256"]
    target = migration_root / "summary_v5.json"
    if _sha256_file(target) != after:
        raise ValueError("Migration summary postimage differs from its plan.")
    current = _sha256_file(paths.summary)
    if current == after:
        return
    if current != before:
        raise ValueError("Acquisition summary has an unknown third image.")
    atomic_write_bytes(paths.summary, target.read_bytes())


def _write_or_verify_migration_record(
    paths: AcquisitionPaths,
    *,
    migration_root: Path,
    plan: Mapping[str, Any],
    counts_after: Mapping[str, Any],
) -> dict[str, Any]:
    record_path = migration_root / "migration_manifest.json"
    if record_path.is_file():
        record = read_json_object(record_path)
    else:
        record = {
            "schema_version": MIGRATION_SCHEMA_VERSION,
            "migration_id": MIGRATION_ID,
            "run_id": paths.run_id,
            "status": "complete",
            "started_at": plan["started_at"],
            "completed_at": utc_now_iso(),
            "contract_fingerprint": plan["contract_fingerprint"],
            "cvelist_snapshot_sha": plan["cvelist_snapshot_sha"],
            "source": plan["source"],
            "target": plan["target"],
            "predicate": plan["predicate"],
            "state_change_count": plan["expected_state_count"],
            "repository_count": plan["repository_count"],
            "counts_before": plan["counts_before"],
            "counts_after": dict(counts_after),
            "inventory": plan["inventory"],
            "state_changes": plan["state_changes"],
            "preimage_root": "preimages",
            "postimage_root": "postimages",
        }
        atomic_write_json(record_path, record)
    if (
        record.get("schema_version") != MIGRATION_SCHEMA_VERSION
        or record.get("migration_id") != MIGRATION_ID
        or record.get("run_id") != paths.run_id
        or record.get("state_change_count") != plan["expected_state_count"]
        or record.get("counts_after") != dict(counts_after)
        or record.get("source") != plan["source"]
        or record.get("target") != plan["target"]
        or record.get("predicate") != plan["predicate"]
        or record.get("counts_before") != plan["counts_before"]
        or record.get("inventory") != plan["inventory"]
        or record.get("state_changes") != plan["state_changes"]
    ):
        raise ValueError("Migration manifest differs from the completed plan.")
    return record


def _publish_target_manifest(
    paths: AcquisitionPaths,
    *,
    migration_root: Path,
    plan: Mapping[str, Any],
    record: Mapping[str, Any],
) -> None:
    legacy = read_json_object(migration_root / "acquire_manifest_v4.json")
    record_path = migration_root / "migration_manifest.json"
    completed_at = record["completed_at"]
    source_snapshot = {
        "path": plan["source"]["source_archive_path"],
        "sha256": plan["source"]["source_archive_sha256"],
    }
    target = dict(legacy)
    target["schema_version"] = ACQUIRE_RUN_SCHEMA_VERSION
    target["pipeline_schema_version"] = ACQUIRE_PIPELINE_SCHEMA_VERSION
    target["implementation_fingerprint"] = plan["target"][
        "implementation_fingerprint"
    ]
    target.pop("migration_fence", None)
    target["implementation_history"] = [
        {
            "pipeline_schema_version": LEGACY_PIPELINE_SCHEMA_VERSION,
            "implementation_fingerprint": plan["source"][
                "implementation_fingerprint"
            ],
            "activated_at": legacy["created_at"],
            "deactivated_at": completed_at,
            "reason": "run_created",
            "source_snapshot": source_snapshot,
        },
        {
            "pipeline_schema_version": ACQUIRE_PIPELINE_SCHEMA_VERSION,
            "implementation_fingerprint": plan["target"][
                "implementation_fingerprint"
            ],
            "activated_at": completed_at,
            "deactivated_at": None,
            "reason": MIGRATION_ID,
            "source_snapshot": None,
        },
    ]
    target["migration_history"] = [
        {
            "migration_id": MIGRATION_ID,
            "schema_version": MIGRATION_SCHEMA_VERSION,
            "path": record_path.relative_to(paths.raw_run_root).as_posix(),
            "sha256": _sha256_file(record_path),
            "completed_at": completed_at,
        }
    ]
    target_bytes = _json_bytes(target)
    _write_exact_backup(
        migration_root / "acquire_manifest_v5.json", target_bytes
    )
    atomic_write_bytes(paths.run_manifest, target_bytes)


def _verify_completed_migration(
    config: AcquireConfig,
    *,
    paths: AcquisitionPaths,
    migration_root: Path,
    expected_state_count: int,
) -> dict[str, Any]:
    manifest = _load_and_validate_run_manifest(paths, config)
    if not _is_target_manifest(manifest):
        raise ValueError("Migration did not publish the target manifest identity.")
    if (
        manifest.get("run_id") != paths.run_id
        or manifest.get("contract_fingerprint") != config.contract_fingerprint()
    ):
        raise ValueError("Completed migration manifest differs from this collector.")
    history = manifest.get("migration_history")
    if not isinstance(history, list) or len(history) != 1:
        raise ValueError("Completed migration has invalid migration history.")
    entry = history[0]
    if not isinstance(entry, Mapping) or entry.get("migration_id") != MIGRATION_ID:
        raise ValueError("Completed migration history has an invalid identity.")
    record_path = _safe_child(paths.raw_run_root, entry.get("path"))
    if _sha256_file(record_path) != entry.get("sha256"):
        raise ValueError("Completed migration record differs from run manifest.")
    record = read_json_object(record_path)
    if record.get("state_change_count") != expected_state_count:
        raise ValueError("Completed migration state count differs from expectation.")
    current_counts = _inventory_counts(paths)
    plan_path = migration_root / "migration_plan.json"
    plan = read_json_object(plan_path)
    _verify_plan(
        plan,
        paths=paths,
        migration_root=migration_root,
        manifest=None,
        target_fingerprint=_implementation_fingerprint(),
        expected_state_count=expected_state_count,
    )
    for change in plan["changes"]:
        state_path = _safe_child(paths.run_root, change["state_path"])
        if _sha256_file(state_path) != change["after_sha256"]:
            raise ValueError("Completed migration state differs from its postimage.")
    return {
        "status": "complete",
        "migration_id": MIGRATION_ID,
        "run_id": paths.run_id,
        "state_change_count": expected_state_count,
        "repository_count": record["repository_count"],
        "counts_before": record["counts_before"],
        "counts_after": record["counts_after"],
        "current_counts": current_counts,
        "migration_manifest": str(record_path),
        "migration_manifest_sha256": entry["sha256"],
    }


def _verify_legacy_manifest(
    config: AcquireConfig, paths: AcquisitionPaths, manifest: Mapping[str, Any]
) -> None:
    if (
        manifest.get("schema_version") != LEGACY_RUN_SCHEMA_VERSION
        or manifest.get("pipeline_schema_version") != LEGACY_PIPELINE_SCHEMA_VERSION
        or manifest.get("run_id") != paths.run_id
        or manifest.get("contract_fingerprint") != config.contract_fingerprint()
        or manifest.get("contract") != config.contract_dict()
    ):
        raise ValueError("Legacy acquisition manifest differs from migration contract.")
    fingerprint = manifest.get("implementation_fingerprint")
    if (
        not isinstance(fingerprint, str)
        or not fingerprint.startswith("sha256:")
        or len(fingerprint) != 71
        or any(character not in "0123456789abcdef" for character in fingerprint[7:])
    ):
        raise ValueError("Legacy acquisition manifest has an invalid fingerprint.")


def _is_target_manifest(manifest: Mapping[str, Any]) -> bool:
    return (
        manifest.get("schema_version") == ACQUIRE_RUN_SCHEMA_VERSION
        and manifest.get("pipeline_schema_version")
        == ACQUIRE_PIPELINE_SCHEMA_VERSION
    )


def _inventory_counts(paths: AcquisitionPaths) -> dict[str, int]:
    tasks = _load_git_tasks(paths.git_tasks_jsonl)
    counts: Counter[str] = Counter()
    expected_paths: set[Path] = set()
    for task in tasks:
        path = paths.git_state(task.task_id)
        expected_paths.add(path)
        if not path.is_file():
            counts["unprocessed"] += 1
            continue
        state = read_json_object(path)
        status = state.get("status")
        if status not in {"complete", "retryable_incomplete", "permanent_failure"}:
            raise ValueError("Git state inventory contains an invalid status.")
        if state.get("task_id") != task.task_id:
            raise ValueError("Git state inventory differs from its task id.")
        counts[str(status)] += 1
    extras = set(paths.git_state_root.glob("*/*.json")) - expected_paths
    if extras:
        raise ValueError("Git state inventory contains unexpected state files.")
    return _closed_counts(counts, total_tasks=len(tasks))


def _closed_counts(counts: Mapping[str, int], *, total_tasks: int) -> dict[str, int]:
    result = {
        "complete": int(counts.get("complete", 0)),
        "retryable_incomplete": int(counts.get("retryable_incomplete", 0)),
        "permanent_failure": int(counts.get("permanent_failure", 0)),
        "unprocessed": int(counts.get("unprocessed", 0)),
    }
    if sum(result.values()) != total_tasks:
        raise ValueError("Git state counts do not close against the task index.")
    return result


def _verify_summary_counts(
    summary: Mapping[str, Any],
    counts: Mapping[str, int],
    failure_codes: Mapping[str, int],
) -> None:
    git = summary.get("git")
    if not isinstance(git, Mapping):
        raise ValueError("Legacy summary has no Git section.")
    expected = {
        "complete_tasks": counts["complete"],
        "retryable_tasks": counts["retryable_incomplete"],
        "permanent_failure_tasks": counts["permanent_failure"],
        "unprocessed_tasks": counts["unprocessed"],
    }
    if any(git.get(key) != value for key, value in expected.items()):
        raise ValueError("Legacy summary counts differ from on-disk Git states.")
    if git.get("failure_code_counts") != dict(sorted(failure_codes.items())):
        raise ValueError("Legacy summary failure codes differ from Git states.")


def _target_summary(
    summary: Mapping[str, Any],
    *,
    counts_after: Mapping[str, int],
    migrated_count: int,
) -> dict[str, Any]:
    result = dict(summary)
    git = dict(result["git"])
    git.update(
        {
            "complete_tasks": counts_after["complete"],
            "retryable_tasks": counts_after["retryable_incomplete"],
            "permanent_failure_tasks": counts_after["permanent_failure"],
            "unprocessed_tasks": counts_after["unprocessed"],
        }
    )
    result["git"] = git
    nvd = result.get("nvd", {})
    retryable = int(nvd.get("retryable_batches", 0)) + int(
        git["retryable_tasks"]
    )
    unprocessed = int(nvd.get("unprocessed_batches", 0)) + int(
        git["unprocessed_tasks"]
    )
    result["status"] = (
        "limited"
        if summary.get("status") == "limited" and unprocessed
        else
        "incomplete_retryable"
        if retryable or unprocessed
        else "completed_with_gaps"
        if git["permanent_failure_tasks"]
        else "completed"
    )
    notes = list(result.get("notes") or [])
    notes.append(
        f"Explicit v4→v5 migration reclassified {migrated_count} "
        "repository-unavailable states; see "
        "migrations/repository_unavailable_v4_to_v5/."
    )
    result["notes"] = notes
    return result


def _source_fingerprint_from_tar(path: Path) -> str:
    files: dict[str, bytes] = {}
    with tarfile.open(path, mode="r:") as archive:
        for member in archive.getmembers():
            if not member.isfile():
                raise ValueError(
                    "Legacy source archive may contain only regular files."
                )
            member_path = PurePosixPath(member.name)
            try:
                relative = member_path.relative_to("src/cvedata_collect")
            except ValueError as exc:
                raise ValueError(
                    "Legacy source archive contains an unexpected path."
                ) from exc
            relative_text = relative.as_posix()
            if (
                not relative_text.endswith(".py")
                or relative.is_absolute()
                or ".." in relative.parts
                or relative_text in files
            ):
                raise ValueError(
                    "Legacy source archive contains an invalid source path."
                )
            handle = archive.extractfile(member)
            if handle is None:
                raise ValueError("Legacy source archive member has no payload.")
            files[relative_text] = handle.read()
    if not files:
        raise ValueError("Legacy source archive contains no Python sources.")
    digest = hashlib.sha256()
    for relative, payload in sorted(files.items()):
        relative_bytes = relative.encode("utf-8")
        digest.update(len(relative_bytes).to_bytes(4, "big"))
        digest.update(relative_bytes)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return f"sha256:{digest.hexdigest()}"


def _write_completion(paths: AcquisitionPaths, migration_root: Path) -> None:
    record = read_json_object(migration_root / "migration_manifest.json")
    target_manifest = migration_root / "acquire_manifest_v5.json"
    payload = {
        "schema_version": "cvedata_collect.acquire_migration_completion.v1",
        "migration_id": MIGRATION_ID,
        "run_id": paths.run_id,
        "published_manifest_snapshot": {
            "path": target_manifest.relative_to(migration_root).as_posix(),
            "sha256": _sha256_file(target_manifest),
        },
        "migration_manifest_sha256": _sha256_file(
            migration_root / "migration_manifest.json"
        ),
        "verified_at": record["completed_at"],
    }
    completion_path = migration_root / "completion.json"
    if completion_path.is_file():
        if read_json_object(completion_path) != payload:
            raise ValueError("Migration completion record differs from its artifacts.")
        return
    atomic_write_json(completion_path, payload)


def _write_exact_backup(path: Path, payload: bytes) -> None:
    if path.is_file():
        if path.read_bytes() != payload:
            raise ValueError(f"Existing migration artifact differs: {path}")
        return
    atomic_write_bytes(path, payload)


def _safe_child(root: Path, relative: Any) -> Path:
    if not isinstance(relative, str):
        raise ValueError("Migration path must be a string.")
    parsed = PurePosixPath(relative)
    if parsed.is_absolute() or not parsed.parts or ".." in parsed.parts:
        raise ValueError("Migration path must be safe and relative.")
    result = root.joinpath(*parsed.parts)
    if not result.is_relative_to(root):
        raise ValueError("Migration path escapes its root.")
    return result


def _json_object_bytes(payload: bytes, field: str) -> dict[str, Any]:
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON in {field}.") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {field}.")
    return value


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            dict(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
        )
        + "\n"
    ).encode("utf-8")


def _sha256_bytes(payload: bytes) -> str:
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"
