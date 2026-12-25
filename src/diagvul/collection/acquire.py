"""Network-only acquisition of immutable CVE and Git evidence.

This module intentionally does not extract functions, select samples, infer a
CWE, or call an LLM.  Its only output is a frozen, checksummed evidence corpus
that later processing versions can consume without network access.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import socket
import time
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence
import uuid

from .acquire_config import AcquireConfig
from .evidence import (
    AcquisitionFailure,
    ArtifactRef,
    EvidenceManifest,
    EvidenceObjectError,
    EvidenceStore,
    FileStatus,
    SourceBlobEvidence,
)
from .http import HttpRequestError
from .kernel_bundle import (
    KERNEL_REFRESH_SCHEMA_VERSION,
    KERNEL_STABLE_REPO_URL,
    KernelBundlePolicy,
    ensure_kernel_stable_repository,
    refresh_kernel_stable_repository,
)
from .repository import (
    CommitInspection,
    GitRepository,
    RawFileStatus,
    RepositoryError,
    configure_git_fetch_interval,
    parse_commit_url,
)
from .schema import utc_now_iso
from .sources import CVEListSource, NVD_ATTRIBUTION_NOTICE, NVDClient
from .sources.github import (
    GITHUB_SHA_MEDIA_TYPE,
    GithubResolutionError,
    GitHubCommitClient,
)
from .storage import (
    RUN_ID_PATTERN,
    RunLayout,
    RunStorage,
    atomic_write_json,
    atomic_write_jsonl,
    read_json_object,
    read_jsonl,
)


ACQUIRE_PIPELINE_SCHEMA_VERSION = "cvedata_collect.acquire_pipeline.v5"
ACQUIRE_RUN_SCHEMA_VERSION = "cvedata_collect.acquire_run.v3"
DISCOVERY_SCHEMA_VERSION = "cvedata_collect.discovery_record.v1"
GIT_TASK_SCHEMA_VERSION = "cvedata_collect.git_task.v1"
NVD_BATCH_SCHEMA_VERSION = "cvedata_collect.nvd_batch.v1"
GIT_TASK_STATE_SCHEMA_VERSION = "cvedata_collect.git_task_state.v1"
GIT_EVIDENCE_INDEX_SCHEMA_VERSION = "cvedata_collect.git_evidence_index.v1"
GITHUB_RESOLUTION_STATE_SCHEMA_VERSION = (
    "cvedata_collect.github_resolution_state.v2"
)
GITHUB_RESOLUTION_INDEX_SCHEMA_VERSION = (
    "cvedata_collect.github_resolution_index.v1"
)

_RETRYABLE_GIT_CODES = frozenset(
    {
        "git_timeout",
        "repo_fetch_failed",
        "git_command_failed",
        "parent_commit_missing",
        "blob_fetch_failed",
        "blob_missing_after_fetch",
    }
)
_TERMINAL_GIT_CODES = frozenset(
    {
        "blob_too_large",
        "patch_too_large",
        "commit_unavailable",
        "commit_missing",
        "commit_message_decode_error",
        "invalid_blob_size",
        "invalid_blob_path",
        "invalid_commit_metadata",
        "invalid_diff_metadata",
        "repository_unavailable",
    }
)
_PROVIDER_ORDER = {"github": 0, "gitlab": 1, "kernel": 2}
ProgressCallback = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class ReferenceAssociation:
    cve_id: str
    date_published: str
    record_path: str
    cve_record_artifact: ArtifactRef
    original_url: str
    provider: str
    repo_url: str
    commit: str
    containers: tuple[str, ...]
    tags: tuple[str, ...]

    def validate(self) -> None:
        _nonempty(self.cve_id, "association.cve_id")
        _nonempty(self.date_published, "association.date_published")
        _safe_relative_path(self.record_path, "association.record_path")
        self.cve_record_artifact.validate()
        _nonempty(self.original_url, "association.original_url")
        if self.provider not in _PROVIDER_ORDER:
            raise ValueError(f"Unsupported association provider: {self.provider!r}")
        _nonempty(self.repo_url, "association.repo_url")
        if not _is_requested_git_hash(self.commit):
            raise ValueError("Association commit must be a lowercase Git hash.")
        for field, values in (
            ("association.containers", self.containers),
            ("association.tags", self.tags),
        ):
            if not isinstance(values, tuple):
                raise ValueError(f"`{field}` must be a tuple.")
            for item in values:
                _nonempty(item, f"{field}[]")
            if values != tuple(sorted(values)) or len(set(values)) != len(values):
                raise ValueError(f"`{field}` must be sorted and unique.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "cve_id": self.cve_id,
            "date_published": self.date_published,
            "record_path": self.record_path,
            "cve_record_artifact": self.cve_record_artifact.to_dict(),
            "original_url": self.original_url,
            "provider": self.provider,
            "repo_url": self.repo_url,
            "commit": self.commit,
            "containers": list(self.containers),
            "tags": list(self.tags),
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> ReferenceAssociation:
        expected = {
            "cve_id",
            "date_published",
            "record_path",
            "cve_record_artifact",
            "original_url",
            "provider",
            "repo_url",
            "commit",
            "containers",
            "tags",
        }
        _require_exact_keys(value, expected, "reference_association")
        if not isinstance(value["containers"], list) or not isinstance(
            value["tags"], list
        ):
            raise ValueError("Reference containers and tags must be JSON arrays.")
        result = cls(
            cve_id=_nonempty(value["cve_id"], "association.cve_id"),
            date_published=_nonempty(
                value["date_published"], "association.date_published"
            ),
            record_path=_safe_relative_path(
                value["record_path"], "association.record_path"
            ),
            cve_record_artifact=ArtifactRef.from_mapping(
                value["cve_record_artifact"]
            ),
            original_url=_nonempty(
                value["original_url"], "association.original_url"
            ),
            provider=_nonempty(value["provider"], "association.provider"),
            repo_url=_nonempty(value["repo_url"], "association.repo_url"),
            commit=_nonempty(value["commit"], "association.commit"),
            containers=tuple(value["containers"]),
            tags=tuple(value["tags"]),
        )
        result.validate()
        return result


@dataclass(frozen=True, slots=True)
class GitAcquisitionTask:
    task_id: str
    provider: str
    repo_url: str
    requested_commit: str
    associations: tuple[ReferenceAssociation, ...]
    schema_version: str = GIT_TASK_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        if self.schema_version != GIT_TASK_SCHEMA_VERSION:
            raise ValueError("Unsupported Git acquisition task schema.")
        if not _is_requested_git_hash(self.requested_commit):
            raise ValueError("Requested commit must be a lowercase Git hash.")
        expected_id = _git_task_id(self.repo_url, self.requested_commit)
        if self.task_id != expected_id:
            raise ValueError("Git task id does not match repository and commit.")
        if self.provider not in _PROVIDER_ORDER:
            raise ValueError(f"Unsupported Git provider: {self.provider!r}")
        if not self.associations:
            raise ValueError("Git acquisition task has no CVE associations.")
        for association in self.associations:
            association.validate()
            if (
                association.provider != self.provider
                or association.repo_url != self.repo_url
                or association.commit != self.requested_commit
            ):
                raise ValueError(
                    "Git task association differs from its provider, repository, "
                    "or requested commit."
                )
        return {
            "schema_version": self.schema_version,
            "task_id": self.task_id,
            "provider": self.provider,
            "repo_url": self.repo_url,
            "requested_commit": self.requested_commit,
            "associations": [item.to_dict() for item in self.associations],
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> GitAcquisitionTask:
        _require_exact_keys(
            value,
            {
                "schema_version",
                "task_id",
                "provider",
                "repo_url",
                "requested_commit",
                "associations",
            },
            "git_task",
        )
        if value["schema_version"] != GIT_TASK_SCHEMA_VERSION:
            raise ValueError("Unsupported Git task schema.")
        if not isinstance(value["associations"], list):
            raise ValueError("Git task associations must be a JSON array.")
        result = cls(
            task_id=value["task_id"],
            provider=value["provider"],
            repo_url=value["repo_url"],
            requested_commit=value["requested_commit"],
            associations=tuple(
                ReferenceAssociation.from_mapping(item)
                for item in value["associations"]
            ),
        )
        result.to_dict()
        return result


@dataclass(frozen=True, slots=True)
class PreparedGitTask:
    inspection: CommitInspection
    file_statuses: tuple[RawFileStatus, ...]
    cpp_statuses: tuple[RawFileStatus, ...]


@dataclass(frozen=True, slots=True)
class AcquisitionPaths:
    data_root: Path
    run_id: str

    def __post_init__(self) -> None:
        if not self.data_root.is_absolute():
            raise ValueError("Acquisition data root must be absolute.")
        if not RUN_ID_PATTERN.fullmatch(self.run_id):
            raise ValueError(f"Invalid acquisition run id: {self.run_id!r}")

    @property
    def run_root(self) -> Path:
        return self.data_root / "runs" / self.run_id

    @property
    def run_manifest(self) -> Path:
        return self.run_root / "acquire_manifest.json"

    @property
    def raw_run_root(self) -> Path:
        return self.data_root / "raw" / "acquisitions" / self.run_id

    @property
    def discovery_jsonl(self) -> Path:
        return self.raw_run_root / "cvelist_discovery.jsonl"

    @property
    def discovery_summary(self) -> Path:
        return self.raw_run_root / "cvelist_discovery_summary.json"

    @property
    def git_tasks_jsonl(self) -> Path:
        return self.raw_run_root / "git_tasks.jsonl"

    @property
    def nvd_index_jsonl(self) -> Path:
        return self.raw_run_root / "nvd_index.jsonl"

    @property
    def git_evidence_index_jsonl(self) -> Path:
        return self.raw_run_root / "git_evidence_index.jsonl"

    @property
    def github_resolution_index_jsonl(self) -> Path:
        return self.raw_run_root / "github_short_sha_index.jsonl"

    @property
    def kernel_bundle_provenance(self) -> Path:
        return self.raw_run_root / "kernel_bundle_provenance.json"

    @property
    def nvd_state_root(self) -> Path:
        return self.run_root / "acquire_state" / "nvd"

    @property
    def git_state_root(self) -> Path:
        return self.run_root / "acquire_state" / "git"

    @property
    def github_resolution_state_root(self) -> Path:
        return self.run_root / "acquire_state" / "github_short_sha"

    @property
    def summary(self) -> Path:
        return self.raw_run_root / "summary.json"

    @property
    def evidence_store_root(self) -> Path:
        return self.data_root / "raw" / "evidence"

    def git_state(self, task_id: str) -> Path:
        return self.git_state_root / task_id[:2] / f"{task_id}.json"

    def nvd_state(self, batch_index: int) -> Path:
        return self.nvd_state_root / f"{batch_index:06d}.json"

    def github_resolution_state(self, task_id: str) -> Path:
        return self.github_resolution_state_root / task_id[:2] / f"{task_id}.json"


@contextmanager
def _global_acquisition_lock(data_root: Path) -> Iterator[None]:
    """Prevent different run ids from bypassing shared source rate limits."""

    lock_path = data_root / "locks" / "diagvul.collection.acquire.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    payload = {
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "created_at": utc_now_iso(),
        "token": token,
    }
    try:
        descriptor = os.open(
            lock_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
    except FileExistsError as exc:
        raise FileExistsError(
            f"Another acquisition owns the data-root lock: {lock_path}. "
            "Inspect it before removing a stale lock."
        ) from exc
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        yield
    finally:
        current = read_json_object(lock_path)
        if current.get("token") != token:
            raise RuntimeError("Data-root acquisition lock ownership changed.")
        lock_path.unlink()


def run_acquisition(
    config: AcquireConfig,
    *,
    run_id: str,
    resume: bool = False,
    refresh_cvelist: bool = False,
    max_git_tasks: int | None = None,
    max_nvd_batches: int | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Acquire the complete configured evidence universe without interpretation."""

    config.validate()
    if resume and refresh_cvelist:
        raise ValueError("A resumed acquisition cannot refresh its fixed CVE snapshot.")
    for field, value in (
        ("max_git_tasks", max_git_tasks),
        ("max_nvd_batches", max_nvd_batches),
    ):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"`{field}` must be a positive integer when provided.")

    reporter = progress or (lambda _message: None)
    paths = AcquisitionPaths(config.data_root, run_id)
    evidence_store = EvidenceStore(paths.evidence_store_root)
    run_storage = RunStorage(RunLayout(config.data_root, run_id))
    paths.run_root.mkdir(parents=True, exist_ok=True)
    paths.raw_run_root.mkdir(parents=True, exist_ok=True)
    configure_git_fetch_interval(config.git.request_interval_seconds)

    with _global_acquisition_lock(config.data_root), run_storage.acquire_lock():
        source: CVEListSource | None = None
        if paths.run_manifest.exists():
            if not resume:
                raise FileExistsError(
                    f"Acquisition run already exists; use --resume: {run_id}"
                )
            manifest = _load_and_validate_run_manifest(paths, config)
            snapshot_sha = manifest["cvelist_snapshot_sha"]
        else:
            if resume:
                raise FileNotFoundError(
                    f"Cannot resume acquisition without manifest: {paths.run_manifest}"
                )
            source = _prepare_cvelist(config, refresh=refresh_cvelist)
            snapshot_sha = source.snapshot_sha
            manifest = _new_run_manifest(config, run_id, snapshot_sha)
            atomic_write_json(paths.run_manifest, manifest)

        if manifest.get("discovery") is not None:
            reporter("复用并验证已冻结的 CVE List 发现索引")
            discovery = _load_discovery(paths, manifest)
        elif (
            paths.discovery_jsonl.is_file()
            and paths.git_tasks_jsonl.is_file()
            and paths.discovery_summary.is_file()
        ):
            reporter("恢复并提交已完整落盘的 CVE List 发现索引")
            discovery = _load_discovery(paths, manifest, allow_uncommitted=True)
            _update_run_discovery(paths, discovery)
        else:
            if source is None:
                source = _prepare_cvelist(config, refresh=False)
                if source.snapshot_sha != snapshot_sha:
                    raise ValueError(
                        "CVE List cache no longer matches the unfinished run snapshot."
                    )
            reporter("扫描固定 CVE List 快照并保存全部区间记录")
            discovery = _discover_and_persist(
                source,
                config=config,
                paths=paths,
                evidence_store=evidence_store,
                progress=reporter,
            )
            _update_run_discovery(paths, discovery)

        tasks = _load_git_tasks(paths.git_tasks_jsonl)
        candidate_cve_ids = tuple(discovery["candidate_cve_ids"])
        reporter(
            f"发现 {discovery['published_records']:,} 个 PUBLISHED CVE，"
            f"{len(candidate_cve_ids):,} 个含受支持 commit，"
            f"{len(tasks):,} 个唯一 Git 任务"
        )

        nvd_summary = _acquire_nvd(
            candidate_cve_ids,
            config=config,
            paths=paths,
            evidence_store=evidence_store,
            max_batches=max_nvd_batches,
            progress=reporter,
        )
        git_summary = _acquire_git(
            tasks,
            config=config,
            paths=paths,
            evidence_store=evidence_store,
            max_tasks=max_git_tasks,
            progress=reporter,
        )
        _update_run_indexes(paths, nvd=nvd_summary, git=git_summary)
        summary = _build_summary(
            config=config,
            run_id=run_id,
            snapshot_sha=snapshot_sha,
            discovery=discovery,
            nvd=nvd_summary,
            git=git_summary,
            limited=max_git_tasks is not None or max_nvd_batches is not None,
        )
        atomic_write_json(paths.summary, summary)
        reporter(
            f"采集阶段结束：status={summary['status']}，"
            f"Git complete={git_summary['complete_tasks']:,}/"
            f"{git_summary['total_tasks']:,}"
        )
        return summary


def _prepare_cvelist(config: AcquireConfig, *, refresh: bool) -> CVEListSource:
    source = CVEListSource(
        config.data_root / "cache" / "cvelistV5",
        repo_url=config.cvelist.repo_url,
        git_timeout_seconds=max(config.http.timeout_seconds, 1_200.0),
    )
    source.prepare(refresh=refresh)
    return source


def _new_run_manifest(
    config: AcquireConfig, run_id: str, snapshot_sha: str
) -> dict[str, Any]:
    created_at = utc_now_iso()
    implementation_fingerprint = _implementation_fingerprint()
    return {
        "schema_version": ACQUIRE_RUN_SCHEMA_VERSION,
        "pipeline_schema_version": ACQUIRE_PIPELINE_SCHEMA_VERSION,
        "implementation_fingerprint": implementation_fingerprint,
        "run_id": run_id,
        "created_at": created_at,
        "contract_fingerprint": config.contract_fingerprint(),
        "contract": config.contract_dict(),
        "initial_execution_policy": config.execution_dict(),
        "cvelist_snapshot_sha": snapshot_sha,
        "discovery": None,
        "latest_indexes": None,
        "implementation_history": [
            {
                "pipeline_schema_version": ACQUIRE_PIPELINE_SCHEMA_VERSION,
                "implementation_fingerprint": implementation_fingerprint,
                "activated_at": created_at,
                "deactivated_at": None,
                "reason": "run_created",
                "source_snapshot": None,
            }
        ],
        "migration_history": [],
        "access_policy": {
            "processes": 1,
            "cvelist_refreshes": 1,
            "nvd_request_interval_seconds": config.nvd.request_interval_seconds,
            "git_request_interval_seconds": config.git.request_interval_seconds,
            "git_batch_size": config.git.batch_size,
            "github_api_request_interval_seconds": (
                config.git.github_api_request_interval_seconds
            ),
            "github_api_token_present": config.github_api_token() is not None,
            "providers": ["github", "gitlab", "kernel"],
            "nvd_attribution": NVD_ATTRIBUTION_NOTICE,
        },
    }


def _load_and_validate_run_manifest(
    paths: AcquisitionPaths, config: AcquireConfig
) -> dict[str, Any]:
    manifest = read_json_object(paths.run_manifest)
    if manifest.get("schema_version") != ACQUIRE_RUN_SCHEMA_VERSION:
        raise ValueError("Unsupported acquisition run manifest schema.")
    if manifest.get("pipeline_schema_version") != ACQUIRE_PIPELINE_SCHEMA_VERSION:
        raise ValueError(
            "Acquisition pipeline schema changed; start a new run instead of "
            "mixing evidence produced by different implementations."
        )
    if manifest.get("implementation_fingerprint") != _implementation_fingerprint():
        raise ValueError(
            "Collector source changed after this run started; start a new run "
            "or restore the exact implementation before resuming."
        )
    _verify_implementation_history(manifest, paths=paths)
    if manifest.get("run_id") != paths.run_id:
        raise ValueError("Acquisition manifest run id mismatch.")
    if manifest.get("contract_fingerprint") != config.contract_fingerprint():
        raise ValueError(
            "Cannot resume with a different acquisition data contract; network "
            "timeouts and intervals may change, source/date/blob limits may not."
        )
    if manifest.get("contract") != config.contract_dict():
        raise ValueError(
            "Acquisition manifest contract payload differs from its fingerprint."
        )
    snapshot = manifest.get("cvelist_snapshot_sha")
    if (
        not isinstance(snapshot, str)
        or len(snapshot) not in {40, 64}
        or any(character not in "0123456789abcdef" for character in snapshot)
    ):
        raise ValueError("Acquisition run has an invalid CVE List snapshot SHA.")
    return manifest


def _verify_implementation_history(
    manifest: Mapping[str, Any], *, paths: AcquisitionPaths
) -> None:
    history = manifest.get("implementation_history")
    migrations = manifest.get("migration_history")
    if not isinstance(history, list) or not history:
        raise ValueError("Acquisition run has no implementation history.")
    if not isinstance(migrations, list):
        raise ValueError("Acquisition run has invalid migration history.")
    active = history[-1]
    if not isinstance(active, Mapping):
        raise ValueError("Acquisition run has an invalid active implementation.")
    if (
        active.get("pipeline_schema_version")
        != manifest.get("pipeline_schema_version")
        or active.get("implementation_fingerprint")
        != manifest.get("implementation_fingerprint")
        or active.get("deactivated_at") is not None
    ):
        raise ValueError(
            "Acquisition run active implementation differs from its history."
        )
    for index, item in enumerate(history):
        if not isinstance(item, Mapping):
            raise ValueError("Acquisition implementation history entry is invalid.")
        if not isinstance(item.get("activated_at"), str):
            raise ValueError("Implementation history has no activation timestamp.")
        if index < len(history) - 1 and not isinstance(
            item.get("deactivated_at"), str
        ):
            raise ValueError("Inactive implementation has no deactivation timestamp.")
        fingerprint = item.get("implementation_fingerprint")
        if (
            not isinstance(fingerprint, str)
            or len(fingerprint) != 71
            or not fingerprint.startswith("sha256:")
            or any(character not in "0123456789abcdef" for character in fingerprint[7:])
        ):
            raise ValueError("Implementation history has an invalid fingerprint.")
        snapshot = item.get("source_snapshot")
        if index < len(history) - 1:
            if not isinstance(snapshot, Mapping):
                raise ValueError("Inactive implementation has no source snapshot.")
            snapshot_path = paths.raw_run_root / _safe_relative_path(
                snapshot.get("path"), "implementation source snapshot path"
            )
            if _sha256_file(snapshot_path) != snapshot.get("sha256"):
                raise ValueError("Implementation source snapshot hash mismatch.")
        elif snapshot is not None:
            raise ValueError("Active implementation source snapshot must be null.")
    for migration in migrations:
        if not isinstance(migration, Mapping):
            raise ValueError("Acquisition migration history entry is invalid.")
        migration_path = paths.raw_run_root / _safe_relative_path(
            migration.get("path"), "migration history path"
        )
        if _sha256_file(migration_path) != migration.get("sha256"):
            raise ValueError("Acquisition migration history hash mismatch.")


def _update_run_discovery(paths: AcquisitionPaths, discovery: Mapping[str, Any]) -> None:
    manifest = read_json_object(paths.run_manifest)
    if manifest.get("discovery") not in (None, dict(discovery)):
        raise ValueError("Immutable discovery metadata conflicts with run manifest.")
    manifest["discovery"] = dict(discovery)
    atomic_write_json(paths.run_manifest, manifest)


def _update_run_indexes(
    paths: AcquisitionPaths,
    *,
    nvd: Mapping[str, Any],
    git: Mapping[str, Any],
) -> None:
    manifest = read_json_object(paths.run_manifest)
    manifest["latest_indexes"] = {
        "updated_at": utc_now_iso(),
        "nvd": nvd.get("record_index"),
        "git": git.get("evidence_index"),
        "github_short_sha": (
            git.get("github_short_sha", {}).get("resolution_index")
            if isinstance(git.get("github_short_sha"), Mapping)
            else None
        ),
    }
    atomic_write_json(paths.run_manifest, manifest)


def _discover_and_persist(
    source: CVEListSource,
    *,
    config: AcquireConfig,
    paths: AcquisitionPaths,
    evidence_store: EvidenceStore,
    progress: ProgressCallback,
) -> dict[str, Any]:
    counters: Counter[str] = Counter()
    provider_counts: Counter[str] = Counter()
    candidate_cve_ids: set[str] = set()
    tasks: dict[tuple[str, str], list[ReferenceAssociation]] = defaultdict(list)

    def rows() -> Iterator[Mapping[str, Any]]:
        for record in source.iter_published(
            config.date_range.start, config.date_range.end
        ):
            counters["published_records"] += 1
            raw_bytes = _read_exact_cvelist_record(source, record)
            record_artifact = evidence_store.put_bytes(
                raw_bytes, media_type="application/json", encoding="utf-8"
            )
            reference_results: list[dict[str, Any]] = []
            supported_for_cve = False
            for reference in record["references"]:
                counters["all_reference_count"] += 1
                base = {
                    "url": reference["url"],
                    "containers": sorted(
                        set(reference.get("containers") or (reference["container"],))
                    ),
                    "tags": sorted(set(reference.get("tags") or ())),
                }
                try:
                    parsed = parse_commit_url(reference["url"])
                except RepositoryError as exc:
                    counters[f"unsupported:{exc.code}"] += 1
                    reference_results.append(
                        {
                            **base,
                            "parse_status": "unsupported",
                            "error_code": exc.code,
                            "error_context": _json_safe(exc.context),
                            "provider": None,
                            "repo_url": None,
                            "commit": None,
                        }
                    )
                    continue
                supported_for_cve = True
                counters["supported_commit_reference_count"] += 1
                provider_counts[parsed.provider] += 1
                association = ReferenceAssociation(
                    cve_id=record["cve_id"],
                    date_published=record["date_published"],
                    record_path=record["record_path"],
                    cve_record_artifact=record_artifact,
                    original_url=parsed.original_url,
                    provider=parsed.provider,
                    repo_url=parsed.repo_url,
                    commit=parsed.commit,
                    containers=tuple(base["containers"]),
                    tags=tuple(base["tags"]),
                )
                tasks[(parsed.repo_url, parsed.commit)].append(association)
                reference_results.append(
                    {
                        **base,
                        "parse_status": "supported",
                        "error_code": None,
                        "error_context": {},
                        "provider": parsed.provider,
                        "repo_url": parsed.repo_url,
                        "commit": parsed.commit,
                    }
                )
            if supported_for_cve:
                candidate_cve_ids.add(record["cve_id"])
            if counters["published_records"] % 5_000 == 0:
                progress(
                    f"  CVE List 本地扫描 {counters['published_records']:,} 条"
                )
            yield {
                "schema_version": DISCOVERY_SCHEMA_VERSION,
                "cve_id": record["cve_id"],
                "date_published": record["date_published"],
                "record_path": record["record_path"],
                "cve_record_artifact": record_artifact.to_dict(),
                "reference_results": reference_results,
            }

    written = atomic_write_jsonl(paths.discovery_jsonl, rows())
    if written != counters["published_records"]:
        raise ValueError("Discovery JSONL count differs from scanned CVE count.")

    task_rows: list[Mapping[str, Any]] = []
    for (repo_url, requested_commit), associations in sorted(tasks.items()):
        ordered = tuple(
            sorted(
                associations,
                key=lambda item: (
                    item.cve_id,
                    item.original_url,
                    item.date_published,
                ),
            )
        )
        providers = {item.provider for item in ordered}
        if len(providers) != 1:
            raise ValueError("One repository/commit task has conflicting providers.")
        task_rows.append(
            GitAcquisitionTask(
                task_id=_git_task_id(repo_url, requested_commit),
                provider=next(iter(providers)),
                repo_url=repo_url,
                requested_commit=requested_commit,
                associations=ordered,
            ).to_dict()
        )
    atomic_write_jsonl(paths.git_tasks_jsonl, task_rows)

    summary = {
        "schema_version": "cvedata_collect.discovery_summary.v1",
        "cvelist_snapshot_sha": source.snapshot_sha,
        "date_range": config.date_range.to_dict(),
        "published_records": counters["published_records"],
        "records_with_supported_commit": len(candidate_cve_ids),
        "all_reference_count": counters["all_reference_count"],
        "supported_commit_reference_count": counters[
            "supported_commit_reference_count"
        ],
        "provider_reference_counts": dict(sorted(provider_counts.items())),
        "unsupported_reference_counts": {
            key.removeprefix("unsupported:"): value
            for key, value in sorted(counters.items())
            if key.startswith("unsupported:")
        },
        "unique_git_tasks": len(task_rows),
        "unique_repositories": len({row["repo_url"] for row in task_rows}),
        "candidate_cve_ids": sorted(candidate_cve_ids),
        "discovery_jsonl_sha256": _sha256_file(paths.discovery_jsonl),
        "git_tasks_jsonl_sha256": _sha256_file(paths.git_tasks_jsonl),
    }
    atomic_write_json(paths.discovery_summary, summary)
    return summary


def _read_exact_cvelist_record(
    source: CVEListSource, record: Mapping[str, Any]
) -> bytes:
    relative = PurePosixPath(record["record_path"])
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"Unsafe CVE List record path: {relative}")
    path = source.repo_path.joinpath(*relative.parts)
    payload = path.read_bytes()
    try:
        parsed = json.loads(payload.decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid exact CVE record bytes: {relative}") from exc
    if parsed != record["raw_record"]:
        raise ValueError(
            f"CVE List worktree bytes changed during fixed-snapshot scan: {relative}"
        )
    return payload


def _load_discovery(
    paths: AcquisitionPaths,
    manifest: Mapping[str, Any],
    *,
    allow_uncommitted: bool = False,
) -> dict[str, Any]:
    discovery = read_json_object(paths.discovery_summary)
    expected = manifest.get("discovery")
    if expected is None and allow_uncommitted:
        pass
    elif not isinstance(expected, Mapping) or dict(expected) != discovery:
        raise ValueError("Discovery summary differs from acquisition run manifest.")
    if discovery.get("cvelist_snapshot_sha") != manifest.get("cvelist_snapshot_sha"):
        raise ValueError("Discovery summary uses a different CVE List snapshot.")
    contract = manifest.get("contract")
    expected_dates = contract.get("date_range") if isinstance(contract, Mapping) else None
    if discovery.get("date_range") != expected_dates:
        raise ValueError("Discovery summary uses a different date range.")
    for path, field in (
        (paths.discovery_jsonl, "discovery_jsonl_sha256"),
        (paths.git_tasks_jsonl, "git_tasks_jsonl_sha256"),
    ):
        if _sha256_file(path) != discovery.get(field):
            raise ValueError(f"Frozen discovery artifact hash mismatch: {path}")
    return discovery


def _load_git_tasks(path: Path) -> tuple[GitAcquisitionTask, ...]:
    tasks = tuple(GitAcquisitionTask.from_mapping(row) for row in read_jsonl(path))
    ids = [item.task_id for item in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("Git task index contains duplicate task ids.")
    if list(tasks) != sorted(
        tasks, key=lambda item: (item.repo_url, item.requested_commit)
    ):
        raise ValueError("Git task index is not in deterministic order.")
    return tasks


def _acquire_nvd(
    cve_ids: Sequence[str],
    *,
    config: AcquireConfig,
    paths: AcquisitionPaths,
    evidence_store: EvidenceStore,
    max_batches: int | None,
    progress: ProgressCallback,
) -> dict[str, Any]:
    if not config.nvd.enabled:
        return {
            "enabled": False,
            "total_batches": 0,
            "complete_batches": 0,
            "retryable_batches": 0,
            "records_found": 0,
            "records_missing": 0,
            "limited": False,
            "attribution": NVD_ATTRIBUTION_NOTICE,
        }
    batches = [tuple(cve_ids[index : index + 100]) for index in range(0, len(cve_ids), 100)]
    # Bind HTTP cache entries to the fixed CVE List snapshot.  A new
    # acquisition snapshot must not silently combine current discovery bytes
    # with NVD responses cached by an older run, while retries and resumes of
    # the same snapshot should remain deterministic and network-efficient.
    snapshot_sha = _snapshot_from_artifact_context(paths)
    nvd_cache_root = (
        config.data_root / "cache" / "nvd_api" / "snapshots" / snapshot_sha
    )
    client = NVDClient(
        nvd_cache_root,
        api_key=config.nvd_api_key(),
        user_agent=config.http.user_agent,
        timeout_seconds=config.http.timeout_seconds,
        request_interval_seconds=config.nvd.request_interval_seconds,
        retry_policy=config.http.retry_policy(),
    )
    processed_new = 0
    for index, batch in enumerate(batches):
        state_path = paths.nvd_state(index)
        if state_path.is_file():
            prior = read_json_object(state_path)
            if prior.get("status") == "complete":
                _verify_nvd_state(prior, batch, evidence_store)
                continue
        if max_batches is not None and processed_new >= max_batches:
            continue
        processed_new += 1
        progress(f"NVD batch {index + 1:,}/{len(batches):,} ({len(batch)} CVE IDs)")
        attempt = 1
        if state_path.is_file():
            attempt = int(read_json_object(state_path).get("attempt", 0)) + 1
        try:
            records = client.fetch_by_ids(batch)
            response = client.last_response
            if not isinstance(response, Mapping):
                raise ValueError("NVD client did not expose its raw batch response.")
            response_ref = evidence_store.put_bytes(
                _canonical_json_bytes(response),
                media_type="application/json",
                encoding="utf-8",
            )
            record_rows = []
            for cve_id in batch:
                record = records[cve_id]
                artifact = (
                    None
                    if record is None
                    else evidence_store.put_bytes(
                        _canonical_json_bytes(record),
                        media_type="application/json",
                        encoding="utf-8",
                    )
                )
                record_rows.append(
                    {
                        "cve_id": cve_id,
                        "artifact": None if artifact is None else artifact.to_dict(),
                    }
                )
            state = {
                "schema_version": NVD_BATCH_SCHEMA_VERSION,
                "batch_index": index,
                "status": "complete",
                "attempt": attempt,
                "cve_ids": list(batch),
                "response_artifact": response_ref.to_dict(),
                "records": record_rows,
                "request_info": client.last_request_info or {},
                "completed_at": utc_now_iso(),
                "error": None,
            }
        except HttpRequestError as exc:
            state = {
                "schema_version": NVD_BATCH_SCHEMA_VERSION,
                "batch_index": index,
                "status": "retryable_incomplete",
                "attempt": attempt,
                "cve_ids": list(batch),
                "response_artifact": None,
                "records": [],
                "request_info": client.last_request_info or {},
                "completed_at": None,
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "occurred_at": utc_now_iso(),
                },
            }
            progress(f"  NVD batch {index + 1} 暂态失败：{exc}")
        atomic_write_json(state_path, state)

    complete = 0
    retryable = 0
    records_found = 0
    records_missing = 0
    index_rows: list[dict[str, Any]] = []
    for index, batch in enumerate(batches):
        state_path = paths.nvd_state(index)
        if not state_path.is_file():
            continue
        state = read_json_object(state_path)
        if state.get("status") == "complete":
            _verify_nvd_state(state, batch, evidence_store)
            complete += 1
            for item in state["records"]:
                index_rows.append(
                    {
                        "cve_id": item["cve_id"],
                        "batch_index": index,
                        "record_artifact": item["artifact"],
                        "response_artifact": state["response_artifact"],
                    }
                )
                if item["artifact"] is None:
                    records_missing += 1
                else:
                    records_found += 1
        elif state.get("status") == "retryable_incomplete":
            retryable += 1
        else:
            raise ValueError(f"Invalid NVD batch state: {state_path}")
    index_rows.sort(key=lambda item: item["cve_id"])
    atomic_write_jsonl(paths.nvd_index_jsonl, index_rows)
    record_index = {
        "path": paths.nvd_index_jsonl.name,
        "rows": len(index_rows),
        "sha256": _sha256_file(paths.nvd_index_jsonl),
    }
    return {
        "enabled": True,
        "total_batches": len(batches),
        "complete_batches": complete,
        "retryable_batches": retryable,
        "unprocessed_batches": len(batches) - complete - retryable,
        "records_found": records_found,
        "records_missing": records_missing,
        "limited": max_batches is not None and complete + retryable < len(batches),
        "configured_request_interval_seconds": config.nvd.request_interval_seconds,
        "effective_request_interval_seconds": client.effective_request_interval_seconds,
        "cache_namespace": {
            "kind": "cvelist_snapshot",
            "value": snapshot_sha,
            "path": str(nvd_cache_root),
        },
        "attribution": NVD_ATTRIBUTION_NOTICE,
        "record_index": record_index,
    }


def _verify_nvd_state(
    state: Mapping[str, Any], batch: Sequence[str], store: EvidenceStore
) -> None:
    if state.get("schema_version") != NVD_BATCH_SCHEMA_VERSION:
        raise ValueError("Unsupported NVD batch state schema.")
    if state.get("status") != "complete" or state.get("cve_ids") != list(batch):
        raise ValueError("NVD batch state does not match deterministic batch index.")
    response = ArtifactRef.from_mapping(state["response_artifact"])
    store.read_bytes(response)
    rows = state.get("records")
    if not isinstance(rows, list) or [item.get("cve_id") for item in rows] != list(batch):
        raise ValueError("NVD batch record mapping is incomplete or misordered.")
    for item in rows:
        if item.get("artifact") is not None:
            store.read_bytes(ArtifactRef.from_mapping(item["artifact"]))


def _resolve_github_short_task(
    task: GitAcquisitionTask,
    *,
    client: GitHubCommitClient,
    paths: AcquisitionPaths,
    evidence_store: EvidenceStore,
) -> tuple[str | None, AcquisitionFailure | None]:
    """Resolve one GitHub abbreviation with persisted, resumable provenance."""

    if task.provider != "github" or not 7 <= len(task.requested_commit) <= 39:
        raise ValueError("GitHub short-SHA resolver received an ineligible task.")
    state_path = paths.github_resolution_state(task.task_id)
    prior: Mapping[str, Any] | None = None
    if state_path.is_file():
        prior = read_json_object(state_path)
        resolved, failure = _verify_github_resolution_state(
            task,
            prior,
            evidence_store,
        )
        if resolved is not None or (failure is not None and not failure.retryable):
            return resolved, failure

    attempt = int((prior or {}).get("attempt", 0)) + 1
    response_ref: ArtifactRef | None = None
    try:
        resolution = client.resolve(task.repo_url, task.requested_commit)
        response_ref = evidence_store.put_bytes(
            resolution.raw_response,
            media_type=GITHUB_SHA_MEDIA_TYPE,
            encoding="utf-8",
        )
        state: dict[str, Any] = {
            "schema_version": GITHUB_RESOLUTION_STATE_SCHEMA_VERSION,
            "task_id": task.task_id,
            "repository_url": task.repo_url,
            "requested_commit": task.requested_commit,
            "status": "complete",
            "attempt": attempt,
            "resolved_commit": resolution.resolved_sha,
            "response_artifact": response_ref.to_dict(),
            "request_url": resolution.request_url,
            "request_info": _json_safe(dict(resolution.request_info)),
            "retry_not_before": None,
            "completed_at": utc_now_iso(),
            "error": None,
        }
    except GithubResolutionError as exc:
        last_response = client.last_response
        if last_response is not None and last_response.raw_bytes:
            raw = last_response.raw_bytes
            try:
                raw.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                response_encoding = None
            else:
                response_encoding = "utf-8"
            response_ref = evidence_store.put_bytes(
                raw,
                media_type="application/octet-stream",
                encoding=response_encoding,
            )
        failure_context = {
            **_json_safe(exc.context),
            "status_code": exc.status_code,
            "retry_after_seconds": exc.retry_after_seconds,
        }
        failure = AcquisitionFailure(
            stage="github_short_sha",
            code=f"github_{exc.code}",
            message=str(exc),
            retryable=exc.retryable,
            context=failure_context,
        )
        failure.validate()
        state = {
            "schema_version": GITHUB_RESOLUTION_STATE_SCHEMA_VERSION,
            "task_id": task.task_id,
            "repository_url": task.repo_url,
            "requested_commit": task.requested_commit,
            "status": (
                "retryable_incomplete" if exc.retryable else "permanent_failure"
            ),
            "attempt": attempt,
            "resolved_commit": None,
            "response_artifact": (
                None if response_ref is None else response_ref.to_dict()
            ),
            "request_url": (
                None if last_response is None else last_response.request_url
            ),
            "request_info": (
                {
                    "authenticated": bool(
                        getattr(client, "authenticated", False)
                    )
                }
                if last_response is None
                else {
                    "cache_hit": False,
                    "network_attempts": last_response.network_attempt,
                    "recorded_at": last_response.recorded_at,
                    "status_code": last_response.status_code,
                    "authenticated": bool(
                        getattr(client, "authenticated", False)
                    ),
                    "rate_limit_headers": dict(
                        last_response.rate_limit_headers
                    ),
                }
            ),
            "retry_not_before": _retry_not_before_iso(
                exc.retry_after_seconds
            ),
            "completed_at": None,
            "error": failure.to_dict(),
        }
    atomic_write_json(state_path, state)
    return _verify_github_resolution_state(task, state, evidence_store)


def _verify_github_resolution_state(
    task: GitAcquisitionTask,
    state: Mapping[str, Any],
    store: EvidenceStore,
) -> tuple[str | None, AcquisitionFailure | None]:
    _require_exact_keys(
        state,
        {
            "schema_version",
            "task_id",
            "repository_url",
            "requested_commit",
            "status",
            "attempt",
            "resolved_commit",
            "response_artifact",
            "request_url",
            "request_info",
            "retry_not_before",
            "completed_at",
            "error",
        },
        "github_resolution_state",
    )
    if state.get("schema_version") != GITHUB_RESOLUTION_STATE_SCHEMA_VERSION:
        raise ValueError("Unsupported GitHub short-SHA resolution state schema.")
    if (
        state.get("task_id") != task.task_id
        or state.get("repository_url") != task.repo_url
        or state.get("requested_commit") != task.requested_commit
    ):
        raise ValueError("GitHub resolution state differs from its task.")
    if type(state.get("attempt")) is not int or int(state["attempt"]) < 1:
        raise ValueError("GitHub resolution state has an invalid attempt count.")
    if not isinstance(state.get("request_info"), Mapping):
        raise ValueError("GitHub resolution request info must be an object.")
    request_info = state["request_info"]
    if type(request_info.get("authenticated")) is not bool:
        raise ValueError(
            "GitHub resolution request info must record authentication mode."
        )
    retry_not_before = state.get("retry_not_before")
    if retry_not_before is not None:
        _parse_retry_not_before(retry_not_before)
    request_url = state.get("request_url")
    if request_url is not None and (
        not isinstance(request_url, str)
        or not request_url.startswith("https://api.github.com/repos/")
    ):
        raise ValueError("GitHub resolution state has an invalid request URL.")
    artifact_value = state.get("response_artifact")
    response_ref = (
        None
        if artifact_value is None
        else ArtifactRef.from_mapping(artifact_value)
    )
    response_bytes = None if response_ref is None else store.read_bytes(response_ref)
    status = state.get("status")
    if status == "complete":
        resolved = state.get("resolved_commit")
        if (
            not isinstance(resolved, str)
            or len(resolved) != 40
            or any(character not in "0123456789abcdef" for character in resolved)
            or not resolved.startswith(task.requested_commit)
        ):
            raise ValueError("Complete GitHub resolution has an invalid full SHA.")
        if (
            response_ref is None
            or response_ref.media_type != GITHUB_SHA_MEDIA_TYPE
            or response_ref.encoding != "utf-8"
            or response_bytes is None
            or response_bytes.decode("ascii", errors="strict").strip() != resolved
        ):
            raise ValueError("Complete GitHub resolution response evidence differs.")
        if (
            state.get("error") is not None
            or retry_not_before is not None
            or not isinstance(state.get("completed_at"), str)
            or request_url is None
        ):
            raise ValueError("Complete GitHub resolution has inconsistent fields.")
        return resolved, None
    if status not in {"retryable_incomplete", "permanent_failure"}:
        raise ValueError("GitHub resolution state has an invalid status.")
    if state.get("resolved_commit") is not None or state.get("completed_at") is not None:
        raise ValueError("Failed GitHub resolution contains completion metadata.")
    error_value = state.get("error")
    if not isinstance(error_value, Mapping):
        raise ValueError("Failed GitHub resolution has no typed error.")
    failure = AcquisitionFailure.from_mapping(error_value)
    if failure.retryable is not (status == "retryable_incomplete"):
        raise ValueError("GitHub resolution state and retryability differ.")
    if not failure.retryable and retry_not_before is not None:
        raise ValueError("Permanent GitHub resolution failure cannot be deferred.")
    return None, failure


def _retry_not_before_iso(delay_seconds: float | None) -> str | None:
    if delay_seconds is None:
        return None
    if (
        isinstance(delay_seconds, bool)
        or not isinstance(delay_seconds, (int, float))
        or not math.isfinite(delay_seconds)
        or delay_seconds < 0
    ):
        raise ValueError("GitHub retry delay must be a finite non-negative number.")
    return (
        datetime.now(timezone.utc) + timedelta(seconds=float(delay_seconds))
    ).isoformat().replace("+00:00", "Z")


def _parse_retry_not_before(value: object) -> datetime:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError("GitHub retry_not_before must be a UTC ISO-8601 string.")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as exc:
        raise ValueError("GitHub retry_not_before is not valid ISO-8601.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError("GitHub retry_not_before must use UTC.")
    return parsed


def _active_github_resolution_circuit(
    tasks: Sequence[GitAcquisitionTask],
    *,
    paths: AcquisitionPaths,
    evidence_store: EvidenceStore,
) -> AcquisitionFailure | None:
    """Return an unexpired persisted GitHub rate-limit failure, if any."""

    now = datetime.now(timezone.utc)
    for task in tasks:
        if task.provider != "github" or not 7 <= len(task.requested_commit) <= 39:
            continue
        state_path = paths.github_resolution_state(task.task_id)
        if not state_path.is_file():
            continue
        state = read_json_object(state_path)
        _resolved, failure = _verify_github_resolution_state(
            task,
            state,
            evidence_store,
        )
        retry_not_before = state.get("retry_not_before")
        if (
            failure is not None
            and failure.code == "github_rate_limited"
            and retry_not_before is not None
            and now < _parse_retry_not_before(retry_not_before)
        ):
            return failure
    return None


def _verify_completed_github_short_sha_chain(
    task: GitAcquisitionTask,
    git_state: Mapping[str, Any],
    *,
    paths: AcquisitionPaths,
    evidence_store: EvidenceStore,
) -> None:
    """Bind a completed short-SHA Git state to its stored REST evidence."""

    if (
        task.provider != "github"
        or not 7 <= len(task.requested_commit) <= 39
        or git_state.get("status") != "complete"
    ):
        return
    state_path = paths.github_resolution_state(task.task_id)
    if not state_path.is_file():
        raise ValueError(
            "Completed GitHub short-SHA task has no resolution state."
        )
    resolution_state = read_json_object(state_path)
    resolved, failure = _verify_github_resolution_state(
        task,
        resolution_state,
        evidence_store,
    )
    if failure is not None or resolved != git_state.get("resolved_commit"):
        raise ValueError(
            "Completed GitHub short-SHA Git state differs from REST resolution."
        )


def _summarize_github_resolutions(
    tasks: Sequence[GitAcquisitionTask],
    *,
    config: AcquireConfig,
    paths: AcquisitionPaths,
    evidence_store: EvidenceStore,
    effective_interval_seconds: float,
) -> dict[str, Any]:
    short_tasks = [
        task
        for task in tasks
        if task.provider == "github" and len(task.requested_commit) < 40
    ]
    states: Counter[str] = Counter()
    error_codes: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    for task in short_tasks:
        state_path = paths.github_resolution_state(task.task_id)
        if not state_path.is_file():
            states["unprocessed"] += 1
            continue
        state = read_json_object(state_path)
        resolved, failure = _verify_github_resolution_state(
            task,
            state,
            evidence_store,
        )
        status = str(state["status"])
        states[status] += 1
        if failure is not None:
            error_codes[failure.code] += 1
        rows.append(
            {
                "schema_version": GITHUB_RESOLUTION_INDEX_SCHEMA_VERSION,
                "task_id": task.task_id,
                "repository_url": task.repo_url,
                "requested_commit": task.requested_commit,
                "status": status,
                "resolved_commit": resolved,
                "response_artifact": state["response_artifact"],
                "retry_not_before": state["retry_not_before"],
                "error_code": None if failure is None else failure.code,
            }
        )
    count = atomic_write_jsonl(paths.github_resolution_index_jsonl, rows)
    return {
        "total_tasks": len(short_tasks),
        "complete_tasks": states["complete"],
        "retryable_tasks": states["retryable_incomplete"],
        "permanent_failure_tasks": states["permanent_failure"],
        "unprocessed_tasks": states["unprocessed"],
        "failure_code_counts": dict(sorted(error_codes.items())),
        "api_token_present": config.github_api_token() is not None,
        "configured_request_interval_seconds": (
            config.git.github_api_request_interval_seconds
        ),
        "effective_request_interval_seconds": effective_interval_seconds,
        "resolution_index": {
            "path": paths.github_resolution_index_jsonl.name,
            "rows": count,
            "sha256": _sha256_file(paths.github_resolution_index_jsonl),
        },
    }


def _missing_local_kernel_commits(
    repository: GitRepository,
    tasks: Sequence[GitAcquisitionTask],
) -> tuple[str, ...]:
    requested = tuple(dict.fromkeys(task.requested_commit for task in tasks))
    if not requested:
        return ()
    try:
        repository.prefetch_commits(requested)
    except RepositoryError as exc:
        if exc.code != "commit_missing_local":
            raise
        revisions = exc.context.get("revisions")
        if not isinstance(revisions, list) or any(
            not isinstance(item, str) or item not in requested
            for item in revisions
        ):
            raise ValueError(
                "Kernel local commit check returned an invalid missing set."
            ) from exc
        if len(set(revisions)) != len(revisions):
            raise ValueError(
                "Kernel local commit check returned duplicate missing commits."
            ) from exc
        return tuple(sorted(revisions))
    return ()


def _verify_kernel_bundle_provenance(value: Mapping[str, Any]) -> None:
    _require_exact_keys(
        value,
        {
            "schema_version",
            "source_repository_url",
            "bundle_path",
            "bundle_metadata_path",
            "repository_path",
            "sha256",
            "content_length_bytes",
            "reused_bundle",
            "reused_repository",
            "pending_kernel_commit_count_checked",
            "missing_commits_before_refresh",
            "missing_commit_count_before_refresh",
            "missing_commit_count_after_refresh",
            "incremental_refresh",
            "verified_at",
        },
        "kernel_bundle_provenance",
    )
    if (
        value.get("schema_version")
        != "cvedata_collect.kernel_bundle_provenance.v1"
        or value.get("source_repository_url") != KERNEL_STABLE_REPO_URL
    ):
        raise ValueError("Kernel bundle provenance has an invalid identity.")
    for field in ("bundle_path", "bundle_metadata_path", "repository_path"):
        path = value.get(field)
        if not isinstance(path, str) or not Path(path).is_absolute():
            raise ValueError(f"Kernel bundle provenance has invalid `{field}`.")
    digest = value.get("sha256")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise ValueError("Kernel bundle provenance has an invalid SHA-256.")
    for field in (
        "content_length_bytes",
        "pending_kernel_commit_count_checked",
        "missing_commit_count_before_refresh",
        "missing_commit_count_after_refresh",
    ):
        if type(value.get(field)) is not int or int(value[field]) < 0:
            raise ValueError(f"Kernel bundle provenance has invalid `{field}`.")
    for field in ("reused_bundle", "reused_repository"):
        if type(value.get(field)) is not bool:
            raise ValueError(f"Kernel bundle provenance has invalid `{field}`.")
    missing = value.get("missing_commits_before_refresh")
    if (
        not isinstance(missing, list)
        or len(missing) != value["missing_commit_count_before_refresh"]
        or any(
            not isinstance(item, str)
            or len(item) not in {40, 64}
            or any(character not in "0123456789abcdef" for character in item)
            for item in missing
        )
        or missing != sorted(set(missing))
    ):
        raise ValueError("Kernel bundle provenance has an invalid missing-commit set.")
    if value["missing_commit_count_after_refresh"] != 0:
        raise ValueError("Kernel bundle provenance retained missing commits after refresh.")
    refresh = value.get("incremental_refresh")
    if missing and not isinstance(refresh, Mapping):
        raise ValueError("Kernel bundle provenance omitted its required refresh record.")
    if refresh is not None and (
        not isinstance(refresh, Mapping)
        or refresh.get("schema_version") != KERNEL_REFRESH_SCHEMA_VERSION
        or refresh.get("source_url") != KERNEL_STABLE_REPO_URL
    ):
        raise ValueError("Kernel incremental refresh provenance is invalid.")
    if not isinstance(value.get("verified_at"), str) or not value["verified_at"]:
        raise ValueError("Kernel bundle provenance has no verification timestamp.")


def _acquire_git(
    tasks: Sequence[GitAcquisitionTask],
    *,
    config: AcquireConfig,
    paths: AcquisitionPaths,
    evidence_store: EvidenceStore,
    max_tasks: int | None,
    progress: ProgressCallback,
) -> dict[str, Any]:
    snapshot_sha = _snapshot_from_artifact_context(paths)
    ordered = sorted(
        tasks,
        key=lambda item: (
            _PROVIDER_ORDER[item.provider],
            item.repo_url,
            item.requested_commit,
        ),
    )
    pending: list[GitAcquisitionTask] = []
    for task in ordered:
        state_path = paths.git_state(task.task_id)
        if state_path.is_file():
            state = read_json_object(state_path)
            status = state.get("status")
            if status == "complete":
                _verify_git_complete_state(
                    task,
                    state,
                    evidence_store,
                    run_id=paths.run_id,
                    snapshot_sha=snapshot_sha,
                )
                _verify_completed_github_short_sha_chain(
                    task,
                    state,
                    paths=paths,
                    evidence_store=evidence_store,
                )
                continue
            if status in {"retryable_incomplete", "permanent_failure"}:
                _verify_git_failure_state(task, state)
                if status == "permanent_failure":
                    continue
            else:
                raise ValueError(f"Invalid existing Git task state: {state_path}")
        pending.append(task)
    if max_tasks is not None:
        pending = pending[:max_tasks]

    github_client = GitHubCommitClient(
        token=config.github_api_token(),
        user_agent=config.http.user_agent,
        timeout_seconds=min(300.0, config.http.timeout_seconds),
        request_interval_seconds=(
            config.git.github_api_request_interval_seconds
        ),
        retry_policy=config.http.retry_policy(),
    )
    revision_overrides: dict[str, str] = {}
    github_circuit_failure = _active_github_resolution_circuit(
        pending,
        paths=paths,
        evidence_store=evidence_store,
    )
    if github_circuit_failure is not None:
        progress(
            "GitHub 短 SHA API 熔断仍在等待窗口内；"
            "本轮跳过短 SHA，但继续完整 SHA 与其他官方来源"
        )

    kernel_bundle: dict[str, Any] | None = None
    if any(task.provider == "kernel" for task in pending):
        progress(
            "准备并严格校验 kernel.org 官方 stable clone.bundle；"
            "下载支持断点续传"
        )
        kernel_policy = KernelBundlePolicy(
            user_agent=config.http.user_agent,
            connect_timeout_seconds=min(
                600, max(1, int(config.http.timeout_seconds))
            ),
            transfer_timeout_seconds=21_600,
            max_attempts=config.http.max_attempts,
            retry_delay_seconds=max(
                1, min(300, int(config.http.backoff_initial_seconds))
            ),
            git_timeout_seconds=21_600,
        )
        bundle_result = ensure_kernel_stable_repository(
            config.data_root / "cache",
            policy=kernel_policy,
        )
        kernel_tasks = [task for task in pending if task.provider == "kernel"]
        kernel_repository = GitRepository(
            KERNEL_STABLE_REPO_URL,
            config.data_root / "cache",
            timeout_seconds=int(config.http.timeout_seconds),
            max_blob_bytes=config.git.max_blob_bytes,
            max_patch_bytes=config.git.max_patch_bytes,
            allow_network=False,
        )
        missing_before = _missing_local_kernel_commits(
            kernel_repository,
            kernel_tasks,
        )
        incremental_refresh: Mapping[str, Any] | None = None
        if missing_before:
            progress(
                "kernel bundle 缺少 "
                f"{len(missing_before):,} 个当前快照 commit；"
                "对官方 stable heads 执行一次原子增量 fetch"
            )
            incremental_refresh = refresh_kernel_stable_repository(
                bundle_result.repository_path,
                policy=kernel_policy,
            )
            missing_before_set = set(missing_before)
            missing_after = _missing_local_kernel_commits(
                kernel_repository,
                [
                    task
                    for task in kernel_tasks
                    if task.requested_commit in missing_before_set
                ],
            )
            if missing_after:
                raise RuntimeError(
                    "Official kernel heads refresh did not provide every missing "
                    f"snapshot commit: {len(missing_after)} remain."
                )
        prior_kernel_bundle = (
            read_json_object(paths.kernel_bundle_provenance)
            if paths.kernel_bundle_provenance.is_file()
            else None
        )
        prior_refresh = (
            None
            if prior_kernel_bundle is None
            else prior_kernel_bundle.get("incremental_refresh")
        )
        retained_refresh = incremental_refresh or prior_refresh
        retained_missing = (
            list(missing_before)
            if incremental_refresh is not None
            else list(
                (prior_kernel_bundle or {}).get(
                    "missing_commits_before_refresh",
                    [],
                )
            )
        )
        kernel_bundle = {
            "schema_version": "cvedata_collect.kernel_bundle_provenance.v1",
            "source_repository_url": KERNEL_STABLE_REPO_URL,
            "bundle_path": str(bundle_result.bundle_path),
            "bundle_metadata_path": str(bundle_result.bundle_metadata_path),
            "repository_path": str(bundle_result.repository_path),
            "sha256": bundle_result.sha256,
            "content_length_bytes": bundle_result.content_length_bytes,
            "reused_bundle": bundle_result.reused_bundle,
            "reused_repository": bundle_result.reused_repository,
            "pending_kernel_commit_count_checked": len(kernel_tasks),
            "missing_commits_before_refresh": retained_missing,
            "missing_commit_count_before_refresh": len(retained_missing),
            "missing_commit_count_after_refresh": 0,
            "incremental_refresh": retained_refresh,
            "verified_at": utc_now_iso(),
        }
        _verify_kernel_bundle_provenance(kernel_bundle)
        atomic_write_json(paths.kernel_bundle_provenance, kernel_bundle)
        progress(
            "kernel.org bundle 校验完成："
            f"{bundle_result.content_length_bytes:,} bytes, "
            f"sha256={bundle_result.sha256}"
        )
    elif paths.kernel_bundle_provenance.is_file():
        kernel_bundle = read_json_object(paths.kernel_bundle_provenance)
        _verify_kernel_bundle_provenance(kernel_bundle)

    grouped: dict[str, list[GitAcquisitionTask]] = defaultdict(list)
    for task in pending:
        grouped[task.repo_url].append(task)
    total_new = len(pending)
    completed_new = 0
    consecutive_transport_failed_repositories = 0
    for repo_number, repo_url in enumerate(sorted(grouped), start=1):
        repo_tasks = grouped[repo_url]
        # The official stable bundle contains stable branches and their
        # upstream Linux history.  Use that single verified object store for
        # every kernel.org commit association, including the very small number
        # of torvalds/linux references.  Git object IDs make the retrieved
        # commit/blob bytes independent of which official repo advertised the
        # same object.  Network fallback is disabled below so a missing bundle
        # object becomes an explicit coverage gap rather than a full-tree
        # kernel.org fetch.
        transport_repo_url = (
            KERNEL_STABLE_REPO_URL
            if repo_tasks[0].provider == "kernel"
            else repo_url
        )
        repository = GitRepository(
            transport_repo_url,
            config.data_root / "cache",
            timeout_seconds=int(config.http.timeout_seconds),
            max_blob_bytes=config.git.max_blob_bytes,
            max_patch_bytes=config.git.max_patch_bytes,
            allow_network=repo_tasks[0].provider != "kernel",
        )
        progress(
            f"Git repo {repo_number:,}/{len(grouped):,}: {repo_url} "
            f"({len(repo_tasks):,} tasks)"
        )
        repository_had_success = False
        repository_transport_failed = False
        repo_batch_size = (
            max(config.git.batch_size, 64)
            if repo_tasks[0].provider == "kernel"
            else config.git.batch_size
        )
        for start in range(0, len(repo_tasks), repo_batch_size):
            batch = repo_tasks[start : start + repo_batch_size]
            active_batch: list[GitAcquisitionTask] = []
            for task in batch:
                if task.provider != "github" or len(task.requested_commit) in {40, 64}:
                    active_batch.append(task)
                    continue
                if github_circuit_failure is not None:
                    continue
                progress(
                    "  GitHub API 解析历史短 SHA："
                    f"{task.repo_url}@{task.requested_commit}"
                )
                resolved, resolution_failure = _resolve_github_short_task(
                    task,
                    client=github_client,
                    paths=paths,
                    evidence_store=evidence_store,
                )
                if resolution_failure is not None:
                    _write_git_failure_state(paths, task, resolution_failure)
                    completed_new += 1
                    if resolution_failure.code in {
                        "github_rate_limited",
                        "github_authentication_failed",
                    }:
                        github_circuit_failure = resolution_failure
                        progress(
                            "  GitHub 短 SHA API 已熔断；本轮不再发送解析请求"
                        )
                    continue
                if resolved is None:
                    raise AssertionError(
                        "GitHub resolution returned neither a SHA nor a failure."
                    )
                revision_overrides[task.task_id] = resolved
                active_batch.append(task)
            if not active_batch:
                continue
            prefetched, failures = _prefetch_git_batch(
                repository,
                active_batch,
                config=config,
                progress=progress,
                revision_overrides=revision_overrides,
            )
            prepared, blob_failures = _prepare_git_batch(
                repository,
                [task for task in active_batch if task.task_id in prefetched],
                config=config,
                progress=progress,
                revision_overrides=revision_overrides,
            )
            overlap = set(failures) & set(blob_failures)
            if overlap:
                raise ValueError(f"Git task failed in two preparation stages: {overlap}")
            failures.update(blob_failures)
            for task in active_batch:
                failure = failures.get(task.task_id)
                if failure is not None:
                    _write_git_failure_state(paths, task, failure)
                else:
                    task_preparation = prepared.get(task.task_id)
                    if task_preparation is None:
                        raise ValueError(
                            "Git preparation returned neither success nor failure."
                        )
                    _acquire_one_git_task(
                        repository,
                        task,
                        task_preparation,
                        config=config,
                        paths=paths,
                        evidence_store=evidence_store,
                        snapshot_sha=snapshot_sha,
                    )
                    repository_had_success = True
                completed_new += 1
                if completed_new % 50 == 0 or completed_new == total_new:
                    progress(f"  Git tasks 本轮处理 {completed_new:,}/{total_new:,}")

            if not prefetched and failures:
                representative = next(iter(failures.values()))
                if all(failure.retryable for failure in failures.values()):
                    repository_transport_failed = True
                if repository_transport_failed or all(
                    failure.code == "repository_unavailable"
                    for failure in failures.values()
                ):
                    # Repeating the same repository-wide failure for every
                    # batch only increases remote load.  Record the remaining
                    # tasks with the same typed gap without more requests.
                    for task in repo_tasks[start + len(batch) :]:
                        _write_git_failure_state(paths, task, representative)
                        completed_new += 1
                    progress(
                        f"  repository circuit open; skipped remaining "
                        f"{len(repo_tasks) - start - len(batch):,} tasks"
                    )
                    break

        if repository_transport_failed and not repository_had_success:
            consecutive_transport_failed_repositories += 1
        else:
            consecutive_transport_failed_repositories = 0
        if consecutive_transport_failed_repositories >= 3:
            raise RuntimeError(
                "Git provider circuit breaker opened after three consecutive "
                "repositories failed all transport attempts. Resume later; no "
                "additional repositories were contacted."
            )

    states: Counter[str] = Counter()
    failure_codes: Counter[str] = Counter()
    cpp_tasks = 0
    source_files = 0
    evidence_manifests = 0
    evidence_index_rows: list[dict[str, Any]] = []
    for task in ordered:
        state_path = paths.git_state(task.task_id)
        if not state_path.is_file():
            states["unprocessed"] += 1
            continue
        state = read_json_object(state_path)
        status = state.get("status")
        if status not in {"complete", "retryable_incomplete", "permanent_failure"}:
            raise ValueError(f"Invalid Git task state: {state_path}")
        states[str(status)] += 1
        if status == "complete":
            _verify_git_complete_state(
                task,
                state,
                evidence_store,
                run_id=paths.run_id,
                snapshot_sha=snapshot_sha,
            )
            _verify_completed_github_short_sha_chain(
                task,
                state,
                paths=paths,
                evidence_store=evidence_store,
            )
            cpp_tasks += int(bool(state.get("has_cpp_change")))
            source_files += int(state.get("source_file_evidence_count", 0))
            evidence_ids = state.get("evidence_ids") or []
            evidence_manifests += len(evidence_ids)
            for evidence_id, association in zip(
                evidence_ids,
                task.associations,
                strict=True,
            ):
                evidence_index_rows.append(
                    {
                        "schema_version": GIT_EVIDENCE_INDEX_SCHEMA_VERSION,
                        "task_id": task.task_id,
                        "evidence_id": evidence_id,
                        "cve_id": association.cve_id,
                        "reference_url": association.original_url,
                        "provider": task.provider,
                        "repository_url": task.repo_url,
                        "requested_commit": task.requested_commit,
                        "resolved_commit": state["resolved_commit"],
                        "has_cpp_change": bool(state.get("has_cpp_change")),
                        "source_file_evidence_count": int(
                            state.get("source_file_evidence_count", 0)
                        ),
                    }
                )
        else:
            _verify_git_failure_state(task, state)
            error = state.get("error")
            if not isinstance(error, Mapping) or not isinstance(error.get("code"), str):
                raise ValueError(f"Failed Git state has no typed error: {state_path}")
            failure_codes[error["code"]] += 1
    index_count = atomic_write_jsonl(
        paths.git_evidence_index_jsonl,
        evidence_index_rows,
    )
    if index_count != evidence_manifests:
        raise ValueError("Git evidence index row count differs from complete manifests.")
    github_short_sha = _summarize_github_resolutions(
        ordered,
        config=config,
        paths=paths,
        evidence_store=evidence_store,
        effective_interval_seconds=(
            github_client.effective_request_interval_seconds
        ),
    )
    return {
        "total_tasks": len(ordered),
        "complete_tasks": states["complete"],
        "retryable_tasks": states["retryable_incomplete"],
        "permanent_failure_tasks": states["permanent_failure"],
        "unprocessed_tasks": states["unprocessed"],
        "cpp_tasks": cpp_tasks,
        "source_file_evidence_count": source_files,
        "evidence_manifest_count": evidence_manifests,
        "failure_code_counts": dict(sorted(failure_codes.items())),
        "evidence_index": {
            "path": paths.git_evidence_index_jsonl.name,
            "rows": index_count,
            "sha256": _sha256_file(paths.git_evidence_index_jsonl),
        },
        "limited": max_tasks is not None and states["unprocessed"] > 0,
        "configured_request_interval_seconds": config.git.request_interval_seconds,
        "batch_size": config.git.batch_size,
        "kernel_bundle": kernel_bundle,
        "github_short_sha": github_short_sha,
    }


def _prefetch_git_batch(
    repository: GitRepository,
    tasks: Sequence[GitAcquisitionTask],
    *,
    config: AcquireConfig,
    progress: ProgressCallback,
    revision_overrides: Mapping[str, str] | None = None,
) -> tuple[set[str], dict[str, AcquisitionFailure]]:
    successes: set[str] = set()
    failures: dict[str, AcquisitionFailure] = {}

    def visit(items: Sequence[GitAcquisitionTask]) -> None:
        if not items:
            return
        error: RepositoryError | None = None
        for attempt in range(1, config.git.max_attempts + 1):
            try:
                repository.prefetch_commits(
                    (revision_overrides or {}).get(
                        item.task_id,
                        item.requested_commit,
                    )
                    for item in items
                )
            except RepositoryError as exc:
                error = exc
                repository_unavailable_reason = _repository_unavailable_reason(exc)
                retryable = exc.code in _RETRYABLE_GIT_CODES
                if (
                    repository_unavailable_reason is not None
                    or not retryable
                    or attempt == config.git.max_attempts
                ):
                    break
                delay = min(
                    config.git.backoff_initial_seconds * (2 ** (attempt - 1)),
                    config.git.backoff_max_seconds,
                )
                progress(
                    f"  Git 批次暂态失败，{delay:g}s 后重试 "
                    f"{attempt + 1}/{config.git.max_attempts} "
                    f"({len(items)} tasks)"
                )
                time.sleep(delay)
            else:
                successes.update(item.task_id for item in items)
                return

        if error is None:
            raise AssertionError("Git prefetch retry loop produced no result.")
        repository_unavailable_reason = _repository_unavailable_reason(error)
        repository_unavailable = repository_unavailable_reason is not None
        normalized_code = (
            "repository_unavailable" if repository_unavailable else error.code
        )
        retryable = normalized_code in _RETRYABLE_GIT_CODES
        if not retryable and not repository_unavailable and len(items) > 1:
            # A batch-level terminal response commonly means one stale SHA.
            # Bisect only terminal failures; recursively splitting a network
            # outage would multiply retries and could hammer every repository.
            midpoint = len(items) // 2
            visit(items[:midpoint])
            visit(items[midpoint:])
            return
        for task in items:
            failures[task.task_id] = AcquisitionFailure(
                stage="git_fetch",
                code=normalized_code,
                message=str(error),
                retryable=retryable,
                context={
                    **_json_safe(error.context),
                    "original_error_code": error.code,
                    **(
                        {
                            "repository_unavailable_reason": (
                                repository_unavailable_reason
                            )
                        }
                        if repository_unavailable_reason is not None
                        else {}
                    ),
                },
            )

    visit(tasks)
    return successes, failures


def _prepare_git_batch(
    repository: GitRepository,
    tasks: Sequence[GitAcquisitionTask],
    *,
    config: AcquireConfig,
    progress: ProgressCallback,
    revision_overrides: Mapping[str, str] | None = None,
) -> tuple[dict[str, PreparedGitTask], dict[str, AcquisitionFailure]]:
    """Inspect commits locally and fetch every needed C/C++ blob in batches."""

    prepared: dict[str, PreparedGitTask] = {}
    failures: dict[str, AcquisitionFailure] = {}
    for task in tasks:
        try:
            inspection = repository.inspect_commit(
                (revision_overrides or {}).get(
                    task.task_id,
                    task.requested_commit,
                )
            )
            parent_order = {
                parent: index for index, parent in enumerate(inspection.parents)
            }
            statuses = tuple(
                sorted(
                    inspection.file_statuses,
                    key=lambda item: (
                        -1 if item.parent is None else parent_order[item.parent],
                        item.old_path or "",
                        item.new_path or "",
                        item.status,
                    ),
                )
            )
            cpp_statuses = tuple(
                item for item in statuses if _is_cpp_status(item, config)
            )
            if len(cpp_statuses) > config.git.max_cpp_files_per_commit:
                raise RepositoryError(
                    "too_many_cpp_files",
                    "Commit exceeds the configured C/C++ file evidence bound.",
                    count=len(cpp_statuses),
                    limit=config.git.max_cpp_files_per_commit,
                )
            prepared[task.task_id] = PreparedGitTask(
                inspection=inspection,
                file_statuses=statuses,
                cpp_statuses=cpp_statuses,
            )
        except RepositoryError as exc:
            failures[task.task_id] = AcquisitionFailure(
                stage="git_inspect",
                code=exc.code,
                message=str(exc),
                retryable=exc.code in _RETRYABLE_GIT_CODES,
                context=_json_safe(exc.context),
            )

    if not repository.allow_network:
        # A verified full bundle already contains every reachable blob.
        # Running the promisor-oriented prefetch path here would redundantly
        # resolve and type-check every object before the bounded readers check
        # it again. Missing objects still fail closed during patch/blob reads;
        # network fallback remains disabled by GitRepository.
        return prepared, failures

    def specs_for(items: Sequence[GitAcquisitionTask]) -> list[str]:
        specs: list[str] = []
        for task in items:
            item = prepared[task.task_id]
            for status in item.cpp_statuses:
                if status.old_path is not None:
                    if status.parent is None:
                        raise ValueError("Old source path has no parent commit.")
                    specs.append(f"{status.parent}:{status.old_path}")
                if status.new_path is not None:
                    specs.append(
                        f"{item.inspection.commit}:{status.new_path}"
                    )
        return specs

    def visit(items: Sequence[GitAcquisitionTask]) -> None:
        items = [task for task in items if task.task_id in prepared]
        if not items:
            return
        specs = specs_for(items)
        if not specs:
            return
        error: RepositoryError | None = None
        for attempt in range(1, config.git.max_attempts + 1):
            try:
                repository.prefetch_blobs(specs)
            except RepositoryError as exc:
                error = exc
                if exc.code == "blob_filter_unsupported":
                    raise RuntimeError(
                        "A non-bundle repository does not support the required "
                        "filtered blob fetch. Acquisition stopped before falling "
                        "back to an unbounded full-tree download."
                    ) from exc
                retryable = exc.code in _RETRYABLE_GIT_CODES
                if not retryable or attempt == config.git.max_attempts:
                    break
                delay = min(
                    config.git.backoff_initial_seconds * (2 ** (attempt - 1)),
                    config.git.backoff_max_seconds,
                )
                progress(
                    f"  C/C++ blob 批次暂态失败，{delay:g}s 后重试 "
                    f"{attempt + 1}/{config.git.max_attempts} "
                    f"({len(items)} tasks)"
                )
                time.sleep(delay)
            else:
                return
        if error is None:
            raise AssertionError("Git blob prefetch retry loop produced no result.")
        retryable = error.code in _RETRYABLE_GIT_CODES
        if not retryable and len(items) > 1:
            midpoint = len(items) // 2
            visit(items[:midpoint])
            visit(items[midpoint:])
            return
        for task in items:
            failures[task.task_id] = AcquisitionFailure(
                stage="git_blob_fetch",
                code=error.code,
                message=str(error),
                retryable=retryable,
                context=_json_safe(error.context),
            )
            prepared.pop(task.task_id, None)

    visit([task for task in tasks if task.task_id in prepared])
    return prepared, failures


def _repository_unavailable_reason(error: RepositoryError) -> str | None:
    stderr = str(error.context.get("stderr", "")).lower()
    for marker, reason in (
        ("repository not found", "repository_not_found"),
        ("could not read username", "credentials_required"),
    ):
        if marker in stderr:
            return reason
    return None


def _acquire_one_git_task(
    repository: GitRepository,
    task: GitAcquisitionTask,
    prepared: PreparedGitTask,
    *,
    config: AcquireConfig,
    paths: AcquisitionPaths,
    evidence_store: EvidenceStore,
    snapshot_sha: str,
) -> None:
    state_path = paths.git_state(task.task_id)
    prior = read_json_object(state_path) if state_path.is_file() else None
    attempt = int((prior or {}).get("attempt", 0)) + 1
    inspection = prepared.inspection
    evidence_ids = [
        _evidence_id(
            paths.run_id,
            snapshot_sha,
            inspection.commit,
            association,
            task.requested_commit,
        )
        for association in task.associations
    ]
    existing_acquired_at: set[str] = set()
    for evidence_id, association in zip(
        evidence_ids,
        task.associations,
        strict=True,
    ):
        manifest_path = evidence_store.manifest_path(evidence_id)
        if not (manifest_path.exists() or manifest_path.is_symlink()):
            continue
        existing = evidence_store.read_manifest(evidence_id)
        if (
            existing.evidence_id != evidence_id
            or existing.acquisition_run_id != paths.run_id
            or existing.cve_id != association.cve_id
            or existing.cvelist_snapshot_sha != snapshot_sha
            or existing.cve_record_artifact != association.cve_record_artifact
            or existing.reference_url != association.original_url
            or existing.reference_provider != association.provider
            or existing.reference_containers != association.containers
            or existing.reference_tags != association.tags
            or existing.repository_url != task.repo_url
            or existing.requested_commit != task.requested_commit
            or existing.resolved_commit != inspection.commit
            or existing.parents != inspection.parents
            or existing.acquisition_status != "complete"
            or existing.error is not None
        ):
            raise ValueError(
                "Existing partial task manifest has conflicting provenance."
            )
        existing_acquired_at.add(existing.acquired_at)
    if len(existing_acquired_at) > 1:
        raise ValueError(
            "Existing partial task manifests have conflicting acquisition timestamps."
        )
    prior_acquired_at = (prior or {}).get("acquired_at")
    if prior_acquired_at is not None and (
        not isinstance(prior_acquired_at, str) or not prior_acquired_at
    ):
        raise ValueError("Prior Git task state has an invalid acquisition timestamp.")
    if existing_acquired_at and prior_acquired_at is not None:
        if next(iter(existing_acquired_at)) != prior_acquired_at:
            raise ValueError(
                "Partial task manifest and prior state acquisition timestamps differ."
            )
    acquired_at = (
        next(iter(existing_acquired_at))
        if existing_acquired_at
        else prior_acquired_at or utc_now_iso()
    )
    # CAS objects are immutable and the final task state is published
    # atomically.  A crash can leave objects or a prefix of association
    # manifests; their immutable acquired_at is recovered above so retrying
    # remains idempotent without an intermediate per-task state fsync.
    try:
        raw_statuses = prepared.file_statuses
        cpp_statuses = prepared.cpp_statuses
        parent_order = {
            parent: index for index, parent in enumerate(inspection.parents)
        }
        message_ref = (
            evidence_store.put_text(inspection.message, media_type="text/plain")
            if isinstance(inspection.message, str)
            else evidence_store.put_bytes(
                inspection.message,
                media_type="text/plain",
                encoding=None,
            )
        )
        patch_paths = tuple(
            sorted(
                {
                    path
                    for status in cpp_statuses
                    for path in (status.old_path, status.new_path)
                    if path is not None
                }
            )
        )
        patch_ref = evidence_store.put_bytes(
            repository.read_commit_patch_bytes(
                inspection.commit,
                paths=patch_paths,
            ),
            media_type="application/vnd.git.patch",
            encoding=None,
        )
        source_files = tuple(
            sorted(
                (
                    _collect_source_file(
                        repository,
                        inspection,
                        item,
                        evidence_store=evidence_store,
                    )
                    for item in cpp_statuses
                ),
                key=lambda item: (
                    -1 if item.parent is None else parent_order[item.parent],
                    item.old_path or "",
                    item.new_path or "",
                    item.status,
                ),
            )
        )
        file_statuses = tuple(
            FileStatus(
                parent=item.parent,
                status=item.status,
                old_path=item.old_path,
                new_path=item.new_path,
            )
            for item in raw_statuses
        )
        for evidence_id, association in zip(
            evidence_ids,
            task.associations,
            strict=True,
        ):
            manifest = EvidenceManifest(
                evidence_id=evidence_id,
                acquisition_run_id=paths.run_id,
                cve_id=association.cve_id,
                cvelist_snapshot_sha=snapshot_sha,
                cve_record_artifact=association.cve_record_artifact,
                reference_url=association.original_url,
                reference_provider=association.provider,
                reference_containers=association.containers,
                reference_tags=association.tags,
                repository_url=association.repo_url,
                requested_commit=task.requested_commit,
                resolved_commit=inspection.commit,
                parents=inspection.parents,
                message_artifact=message_ref,
                patch_artifact=patch_ref,
                patch_scope="c_cpp_changed_paths",
                file_statuses=file_statuses,
                source_files=source_files,
                acquisition_status="complete",
                error=None,
                acquired_at=acquired_at,
            )
            evidence_store.write_manifest(manifest)
        state = {
            "schema_version": GIT_TASK_STATE_SCHEMA_VERSION,
            "task_id": task.task_id,
            "status": "complete",
            "attempt": attempt,
            "acquired_at": acquired_at,
            "completed_at": utc_now_iso(),
            "requested_commit": task.requested_commit,
            "resolved_commit": inspection.commit,
            "parents": list(inspection.parents),
            "message_artifact": message_ref.to_dict(),
            "patch_artifact": patch_ref.to_dict(),
            "patch_scope": "c_cpp_changed_paths",
            "file_status_count": len(file_statuses),
            "has_cpp_change": bool(source_files),
            "source_file_evidence_count": len(source_files),
            "evidence_ids": evidence_ids,
            "error": None,
        }
    except RepositoryError as exc:
        code = exc.code
        retryable = code in _RETRYABLE_GIT_CODES
        failure = AcquisitionFailure(
            stage="git_evidence",
            code=code,
            message=str(exc),
            retryable=retryable,
            context=_json_safe(exc.context),
        )
        state = _git_failure_state(
            task,
            failure,
            attempt=attempt,
            acquired_at=acquired_at,
        )
    atomic_write_json(state_path, state)


def _collect_source_file(
    repository: GitRepository,
    inspection: CommitInspection,
    status: RawFileStatus,
    *,
    evidence_store: EvidenceStore,
) -> SourceBlobEvidence:
    old_ref: ArtifactRef | None = None
    new_ref: ArtifactRef | None = None
    if status.old_path is not None:
        if status.parent is None:
            raise RepositoryError(
                "invalid_diff_metadata",
                "An old path cannot exist without a parent commit.",
                status=asdict(status),
            )
        old_ref = _put_source_blob(
            evidence_store,
            repository.read_blob_bytes(status.parent, status.old_path),
        )
    if status.new_path is not None:
        new_ref = _put_source_blob(
            evidence_store,
            repository.read_blob_bytes(inspection.commit, status.new_path),
        )
    return SourceBlobEvidence(
        parent=status.parent,
        status=status.status,
        old_path=status.old_path,
        new_path=status.new_path,
        language=_language_for_status(status),
        old_blob=old_ref,
        new_blob=new_ref,
    )


def _put_source_blob(store: EvidenceStore, payload: bytes) -> ArtifactRef:
    try:
        payload.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        encoding = None
    else:
        encoding = "utf-8"
    return store.put_bytes(payload, media_type="text/x-c++src", encoding=encoding)


def _is_cpp_status(status: RawFileStatus, config: AcquireConfig) -> bool:
    paths = [path for path in (status.old_path, status.new_path) if path is not None]
    allowed = set(config.allowed_suffixes)
    return bool(paths) and any(Path(path).suffix.lower() in allowed for path in paths)


def _language_for_status(status: RawFileStatus) -> str:
    suffixes = [
        Path(path).suffix
        for path in (status.old_path, status.new_path)
        if path is not None
    ]
    if suffixes and all(suffix == ".c" for suffix in suffixes):
        return "c"
    return "cpp"


def _write_git_failure_state(
    paths: AcquisitionPaths,
    task: GitAcquisitionTask,
    failure: AcquisitionFailure,
) -> None:
    path = paths.git_state(task.task_id)
    prior = read_json_object(path) if path.is_file() else {}
    state = _git_failure_state(
        task,
        failure,
        attempt=int(prior.get("attempt", 0)) + 1,
        acquired_at=str(prior.get("acquired_at") or utc_now_iso()),
    )
    atomic_write_json(path, state)


def _git_failure_state(
    task: GitAcquisitionTask,
    failure: AcquisitionFailure,
    *,
    attempt: int,
    acquired_at: str,
) -> dict[str, Any]:
    failure.validate()
    return {
        "schema_version": GIT_TASK_STATE_SCHEMA_VERSION,
        "task_id": task.task_id,
        "status": (
            "retryable_incomplete" if failure.retryable else "permanent_failure"
        ),
        "attempt": attempt,
        "acquired_at": acquired_at,
        "completed_at": None,
        "requested_commit": task.requested_commit,
        "resolved_commit": None,
        "parents": [],
        "message_artifact": None,
        "patch_artifact": None,
        "patch_scope": "none",
        "file_status_count": 0,
        "has_cpp_change": False,
        "source_file_evidence_count": 0,
        "evidence_ids": [],
        "error": failure.to_dict(),
    }


def _verify_git_failure_state(
    task: GitAcquisitionTask,
    state: Mapping[str, Any],
) -> None:
    _require_exact_keys(
        state,
        {
            "schema_version",
            "task_id",
            "status",
            "attempt",
            "acquired_at",
            "completed_at",
            "requested_commit",
            "resolved_commit",
            "parents",
            "message_artifact",
            "patch_artifact",
            "patch_scope",
            "file_status_count",
            "has_cpp_change",
            "source_file_evidence_count",
            "evidence_ids",
            "error",
        },
        "git_failure_state",
    )
    if state.get("schema_version") != GIT_TASK_STATE_SCHEMA_VERSION:
        raise ValueError("Unsupported Git task failure-state schema.")
    status = state.get("status")
    if status not in {"retryable_incomplete", "permanent_failure"}:
        raise ValueError("Git failure state has an invalid status.")
    if (
        state.get("task_id") != task.task_id
        or state.get("requested_commit") != task.requested_commit
    ):
        raise ValueError("Git failure state does not match its deterministic task.")
    if type(state.get("attempt")) is not int or int(state["attempt"]) < 1:
        raise ValueError("Git failure state has an invalid attempt count.")
    if not isinstance(state.get("acquired_at"), str) or not state["acquired_at"]:
        raise ValueError("Git failure state has no acquisition timestamp.")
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
                f"Git failure state has unexpected partial evidence in `{field}`."
            )
    error_value = state.get("error")
    if not isinstance(error_value, Mapping):
        raise ValueError("Git failure state has no typed error.")
    error = AcquisitionFailure.from_mapping(error_value)
    if error.retryable is not (status == "retryable_incomplete"):
        raise ValueError("Git failure state status and error retryability differ.")
    if error.code == "repository_unavailable" and (
        error.retryable or status != "permanent_failure"
    ):
        raise ValueError("Repository-unavailable Git state must be permanent.")


def _verify_git_complete_state(
    task: GitAcquisitionTask,
    state: Mapping[str, Any],
    store: EvidenceStore,
    *,
    run_id: str,
    snapshot_sha: str,
) -> None:
    _require_exact_keys(
        state,
        {
            "schema_version",
            "task_id",
            "status",
            "attempt",
            "acquired_at",
            "completed_at",
            "requested_commit",
            "resolved_commit",
            "parents",
            "message_artifact",
            "patch_artifact",
            "patch_scope",
            "file_status_count",
            "has_cpp_change",
            "source_file_evidence_count",
            "evidence_ids",
            "error",
        },
        "git_complete_state",
    )
    if state.get("schema_version") != GIT_TASK_STATE_SCHEMA_VERSION:
        raise ValueError("Unsupported Git task state schema.")
    if state.get("task_id") != task.task_id or state.get("status") != "complete":
        raise ValueError("Git state does not match its deterministic task.")
    if type(state.get("attempt")) is not int or int(state["attempt"]) < 1:
        raise ValueError("Complete Git state has an invalid attempt count.")
    if not isinstance(state.get("acquired_at"), str) or not state["acquired_at"]:
        raise ValueError("Complete Git state has no acquisition timestamp.")
    if not isinstance(state.get("completed_at"), str) or not state["completed_at"]:
        raise ValueError("Complete Git state has no completion timestamp.")
    if state.get("error") is not None:
        raise ValueError("Complete Git state cannot contain an error.")
    if not isinstance(state.get("parents"), list):
        raise ValueError("Complete Git state parents must be a JSON array.")
    if state.get("patch_scope") != "c_cpp_changed_paths":
        raise ValueError("Complete Git state has an invalid patch scope.")
    message_ref = ArtifactRef.from_mapping(state["message_artifact"])
    patch_ref = ArtifactRef.from_mapping(state["patch_artifact"])
    for field in ("file_status_count", "source_file_evidence_count"):
        if type(state.get(field)) is not int or int(state[field]) < 0:
            raise ValueError(f"Complete Git state has invalid `{field}`.")
    if type(state.get("has_cpp_change")) is not bool:
        raise ValueError("Complete Git state has invalid `has_cpp_change`.")
    evidence_ids = state.get("evidence_ids")
    if not isinstance(evidence_ids, list) or len(evidence_ids) != len(task.associations):
        raise ValueError("Complete Git state has incomplete evidence associations.")
    requested_commit = state.get("requested_commit")
    resolved_commit = state.get("resolved_commit")
    if requested_commit != task.requested_commit:
        raise ValueError("Complete Git state requested commit differs from its task.")
    if not isinstance(resolved_commit, str):
        raise ValueError("Complete Git state has no resolved commit.")
    expected_ids = [
        _evidence_id(
            run_id,
            snapshot_sha,
            resolved_commit,
            association,
            requested_commit,
        )
        for association in task.associations
    ]
    if evidence_ids != expected_ids:
        raise ValueError("Complete Git state evidence ids differ from its task.")
    for evidence_id, association in zip(evidence_ids, task.associations, strict=True):
        manifest = store.read_manifest(evidence_id)
        if (
            manifest.evidence_id != evidence_id
            or manifest.acquisition_run_id != run_id
            or manifest.cve_id != association.cve_id
            or manifest.cvelist_snapshot_sha != snapshot_sha
            or manifest.cve_record_artifact != association.cve_record_artifact
            or manifest.reference_url != association.original_url
            or manifest.reference_provider != association.provider
            or manifest.reference_containers != association.containers
            or manifest.reference_tags != association.tags
            or manifest.repository_url != task.repo_url
            or manifest.requested_commit != task.requested_commit
            or manifest.resolved_commit != resolved_commit
            or manifest.parents != tuple(state["parents"])
            or manifest.message_artifact != message_ref
            or manifest.patch_artifact != patch_ref
            or manifest.patch_scope != state["patch_scope"]
            or len(manifest.file_statuses) != state["file_status_count"]
            or len(manifest.source_files)
            != state["source_file_evidence_count"]
            or bool(manifest.source_files) != state["has_cpp_change"]
            or manifest.acquisition_status != "complete"
            or manifest.error is not None
            or manifest.acquired_at != state["acquired_at"]
        ):
            raise ValueError(
                "Evidence manifest or complete state differs from its Git task."
            )


def _snapshot_from_artifact_context(paths: AcquisitionPaths) -> str:
    manifest = read_json_object(paths.run_manifest)
    snapshot = manifest.get("cvelist_snapshot_sha")
    if not isinstance(snapshot, str):
        raise ValueError("Run manifest has no CVE List snapshot.")
    return snapshot


def _build_summary(
    *,
    config: AcquireConfig,
    run_id: str,
    snapshot_sha: str,
    discovery: Mapping[str, Any],
    nvd: Mapping[str, Any],
    git: Mapping[str, Any],
    limited: bool,
) -> dict[str, Any]:
    retryable = int(nvd.get("retryable_batches", 0)) + int(
        git.get("retryable_tasks", 0)
    )
    unprocessed = int(nvd.get("unprocessed_batches", 0)) + int(
        git.get("unprocessed_tasks", 0)
    )
    permanent_gaps = int(git.get("permanent_failure_tasks", 0))
    status = (
        "limited"
        if limited and unprocessed
        else "incomplete_retryable"
        if retryable or unprocessed
        else "completed_with_gaps"
        if permanent_gaps
        else "completed"
    )
    return {
        "schema_version": "cvedata_collect.acquire_summary.v1",
        "status": status,
        "run_id": run_id,
        "created_at": utc_now_iso(),
        "contract_fingerprint": config.contract_fingerprint(),
        "cvelist_snapshot_sha": snapshot_sha,
        "date_range": config.date_range.to_dict(),
        "discovery": {
            key: value
            for key, value in discovery.items()
            if key != "candidate_cve_ids"
        },
        "nvd": dict(nvd),
        "git": dict(git),
        "notes": [
            "Raw acquisition only; no function extraction, semantic screening, or annotation.",
            "Permanent failures are reported coverage gaps, not negative samples.",
            NVD_ATTRIBUTION_NOTICE,
        ],
    }


def _evidence_id(
    run_id: str,
    snapshot_sha: str,
    resolved_commit: str,
    association: ReferenceAssociation,
    requested_commit: str,
) -> str:
    digest = hashlib.sha256(
        _canonical_json_bytes(
            {
                "run_id": run_id,
                "cvelist_snapshot_sha": snapshot_sha,
                "cve_id": association.cve_id,
                "reference_url": association.original_url,
                "repo_url": association.repo_url,
                "requested_commit": requested_commit,
                "resolved_commit": resolved_commit,
                "cve_record_sha256": association.cve_record_artifact.sha256,
            }
        )
    ).hexdigest()
    return f"{run_id}:{association.cve_id}:{digest}"


def _git_task_id(repo_url: str, requested_commit: str) -> str:
    return hashlib.sha256(
        f"{repo_url}\0{requested_commit}".encode("utf-8")
    ).hexdigest()


def _canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            dict(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _implementation_fingerprint() -> str:
    """Hash collector Python sources so resume cannot mix code revisions."""

    package_root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    paths = sorted(package_root.rglob("*.py"))
    if not paths:
        raise RuntimeError(f"No collector sources found below {package_root}.")
    for path in paths:
        relative = path.relative_to(package_root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        payload = path.read_bytes()
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return f"sha256:{digest.hexdigest()}"


def _is_requested_git_hash(value: Any) -> bool:
    return (
        isinstance(value, str)
        and (7 <= len(value) <= 40 or len(value) == 64)
        and all(character in "0123456789abcdef" for character in value)
    )


def _safe_relative_path(value: Any, field: str) -> str:
    text = _nonempty(value, field)
    path = PurePosixPath(text)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"`{field}` must be a safe relative path.")
    return text


def _nonempty(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"`{field}` must be a non-empty string.")
    return value.strip()


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], field: str
) -> None:
    if not isinstance(value, Mapping):
        raise ValueError(f"`{field}` must be a JSON object.")
    missing = sorted(expected - set(value))
    extra = sorted(set(value) - expected)
    if missing or extra:
        raise ValueError(
            f"`{field}` has invalid keys; missing={missing}, extra={extra}."
        )


def _json_safe(value: Mapping[str, Any]) -> dict[str, Any]:
    def convert(item: Any) -> Any:
        if item is None or isinstance(item, (str, bool, int)):
            return item
        if isinstance(item, float):
            return item if math.isfinite(item) else repr(item)
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, Mapping):
            return {str(key): convert(inner) for key, inner in item.items()}
        if isinstance(item, (list, tuple, set, frozenset)):
            return [convert(inner) for inner in item]
        return repr(item)

    return {str(key): convert(item) for key, item in value.items()}
