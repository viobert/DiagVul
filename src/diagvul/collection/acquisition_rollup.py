"""Build one immutable logical view over adjacent CVE acquisition runs.

The source acquisitions remain untouched.  This command validates their
terminal raw/run provenance, reconciles CVE state against one fixed official
CVE List V5 snapshot, and atomically publishes deterministic derived indexes
below ``processed/<collection-id>``.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
from typing import Any, Callable, Iterable, Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit
import uuid


from diagvul.collection.acquire import (
    AcquisitionPaths,
    GitAcquisitionTask,
    _verify_completed_github_short_sha_chain,
    _verify_git_complete_state,
    _verify_github_resolution_state,
    _verify_nvd_state,
)
from diagvul.collection.evidence import (
    AcquisitionFailure,
    ArtifactRef,
    EvidenceError,
    EvidenceManifest,
    EvidenceStore,
)
from diagvul.collection.sources.cvelist import CVEListSource


ROLLUP_SCHEMA_VERSION = "cvedata_collect.acquisition_rollup.v1"
EXPECTATION_SCHEMA_VERSION = "cvedata_collect.acquisition_rollup_expectation.v1"
MANIFEST_SCHEMA_VERSION = "cvedata_collect.acquisition_rollup_manifest.v1"
SUMMARY_SCHEMA_VERSION = "cvedata_collect.acquisition_rollup_summary.v1"
AUDIT_SCHEMA_VERSION = "cvedata_collect.acquisition_rollup_audit.v1"
CVE_INDEX_SCHEMA_VERSION = "cvedata_collect.acquisition_rollup_cve.v1"
REFERENCE_INDEX_SCHEMA_VERSION = "cvedata_collect.acquisition_rollup_reference.v1"
SUPERSEDED_INDEX_SCHEMA_VERSION = (
    "cvedata_collect.acquisition_rollup_superseded_rejected.v1"
)
GIT_TASK_INDEX_SCHEMA_VERSION = "cvedata_collect.acquisition_rollup_git_task.v1"
SUPPORTED_INDEX_SCHEMA_VERSION = (
    "cvedata_collect.acquisition_rollup_supported_association.v1"
)
EVIDENCE_INDEX_SCHEMA_VERSION = (
    "cvedata_collect.acquisition_rollup_evidence_association.v1"
)
SOURCE_FILE_INDEX_SCHEMA_VERSION = (
    "cvedata_collect.acquisition_rollup_source_file.v1"
)
NVD_INDEX_SCHEMA_VERSION = "cvedata_collect.acquisition_rollup_nvd.v1"
SOURCE_MANIFEST_SCHEMA_VERSION = "cvedata_collect.acquire_run.v3"
SOURCE_SUMMARY_SCHEMA_VERSION = "cvedata_collect.acquire_summary.v1"
SOURCE_PIPELINE_SCHEMA_VERSION = "cvedata_collect.acquire_pipeline.v5"
DISCOVERY_SCHEMA_VERSION = "cvedata_collect.discovery_record.v1"
DISCOVERY_SUMMARY_SCHEMA_VERSION = "cvedata_collect.discovery_summary.v1"
GIT_TASK_SCHEMA_VERSION = "cvedata_collect.git_task.v1"
GIT_EVIDENCE_INDEX_SCHEMA_VERSION = "cvedata_collect.git_evidence_index.v1"
GITHUB_INDEX_SCHEMA_VERSION = "cvedata_collect.github_resolution_index.v1"
TERMINAL_STATUSES = frozenset({"completed", "completed_with_gaps"})
PROVIDER_ORDER = {"github": 0, "gitlab": 1, "kernel": 2}
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
CVE_ID_PATTERN = re.compile(r"^CVE-\d{4}-\d{4,}$")
REQUESTED_COMMIT_PATTERN = re.compile(r"^(?:[0-9a-f]{7,40}|[0-9a-f]{64})$")
FULL_COMMIT_PATTERN = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
SHA256_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")

INDEX_FILENAMES = (
    "cve_index.jsonl",
    "reference_index.jsonl",
    "superseded_rejected_index.jsonl",
    "git_task_index.jsonl",
    "supported_association_index.jsonl",
    "evidence_association_index.jsonl",
    "source_file_index.jsonl",
    "nvd_index.jsonl",
)

class RollupError(RuntimeError):
    """Raised when a source or derived-view invariant is violated."""


@dataclass(frozen=True, slots=True)
class ArtifactObservation:
    """Filesystem identity captured when one reachable CAS object is verified."""

    path: Path
    size: int
    device: int
    inode: int


@dataclass(frozen=True, slots=True)
class FileObservation:
    """One stable raw-byte read bound to a path and filesystem identity."""

    path: Path
    sha256: str
    size: int
    device: int
    inode: int
    mtime_ns: int
    ctime_ns: int


@dataclass(frozen=True, slots=True)
class SourceRun:
    run_id: str
    run_root: Path
    raw_root: Path
    manifest: dict[str, Any]
    summary: dict[str, Any]
    discovery_rows: tuple[dict[str, Any], ...]
    reference_rows: tuple[dict[str, Any], ...]
    task_rows: tuple[dict[str, Any], ...]
    evidence_rows: tuple[dict[str, Any], ...]
    nvd_rows: tuple[dict[str, Any], ...]
    task_outcomes: Mapping[str, Mapping[str, Any]]
    permanent_gaps: Mapping[str, Mapping[str, Any]]
    identity: Mapping[str, Any]
    validation_guard: Mapping[str, FileObservation]

    @property
    def start(self) -> str:
        return self.manifest["contract"]["date_range"]["start"]

    @property
    def end(self) -> str:
        return self.manifest["contract"]["date_range"]["end"]

    @property
    def snapshot(self) -> str:
        return self.manifest["cvelist_snapshot_sha"]


def _canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _fingerprint(value: Any) -> str:
    return f"sha256:{hashlib.sha256(_canonical_json_bytes(value)).hexdigest()}"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _require_no_symlink_components(
    path: Path,
    field: str,
    *,
    allow_missing_leaf: bool = False,
) -> None:
    """Reject symlinks in every existing component of an absolute path."""

    if not path.is_absolute():
        raise RollupError(f"{field} must be absolute: {path}")
    current = Path(path.anchor)
    parts = path.parts[1:]
    for index, part in enumerate(parts):
        current /= part
        try:
            metadata = current.lstat()
        except FileNotFoundError:
            if allow_missing_leaf and index == len(parts) - 1:
                return
            raise RollupError(f"Missing {field} path component: {current}") from None
        if stat.S_ISLNK(metadata.st_mode):
            raise RollupError(f"{field} contains a symlink component: {current}")


def _require_real_directory(path: Path, field: str) -> None:
    _require_no_symlink_components(path, field)
    try:
        metadata = path.lstat()
    except FileNotFoundError as exc:
        raise RollupError(f"Missing {field}: {path}") from exc
    if not stat.S_ISDIR(metadata.st_mode):
        raise RollupError(f"{field} must be a real directory: {path}")


def _require_regular_file(path: Path, field: str) -> None:
    _require_no_symlink_components(path, field)
    try:
        metadata = path.lstat()
    except FileNotFoundError as exc:
        raise RollupError(f"Missing {field}: {path}") from exc
    if not stat.S_ISREG(metadata.st_mode):
        raise RollupError(f"{field} must be a regular file: {path}")


def _read_bytes_observed(path: Path, field: str) -> tuple[bytes, FileObservation]:
    """Read once and prove the pathname and opened inode stayed unchanged."""

    _require_no_symlink_components(path, field)
    try:
        before_path = path.lstat()
        if not stat.S_ISREG(before_path.st_mode):
            raise RollupError(f"{field} must be a regular file: {path}")
        with path.open("rb") as handle:
            before_fd = os.fstat(handle.fileno())
            payload = handle.read()
            after_fd = os.fstat(handle.fileno())
        after_path = path.lstat()
    except FileNotFoundError as exc:
        raise RollupError(f"Missing {field}: {path}") from exc
    except OSError as exc:
        raise RollupError(f"Unable to read {field}: {path}") from exc
    signatures = {
        (
            item.st_dev,
            item.st_ino,
            item.st_size,
            item.st_mtime_ns,
            item.st_ctime_ns,
        )
        for item in (before_path, before_fd, after_fd, after_path)
    }
    if len(signatures) != 1 or len(payload) != after_path.st_size:
        raise RollupError(f"{field} changed while its bytes were captured: {path}")
    return payload, FileObservation(
        path=path,
        sha256=f"sha256:{hashlib.sha256(payload).hexdigest()}",
        size=after_path.st_size,
        device=after_path.st_dev,
        inode=after_path.st_ino,
        mtime_ns=after_path.st_mtime_ns,
        ctime_ns=after_path.st_ctime_ns,
    )


def _read_json_observed(
    path: Path, field: str
) -> tuple[dict[str, Any], FileObservation]:
    payload, observation = _read_bytes_observed(path, field)
    try:
        value = json.loads(payload.decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RollupError(f"Invalid JSON in {field}: {path}") from exc
    if not isinstance(value, dict):
        raise RollupError(f"{field} must contain a JSON object: {path}")
    return value, observation


def _read_json(path: Path, field: str) -> dict[str, Any]:
    value, _observation = _read_json_observed(path, field)
    return value


def _read_jsonl_observed(
    path: Path, field: str
) -> tuple[tuple[dict[str, Any], ...], FileObservation]:
    payload, observation = _read_bytes_observed(path, field)
    try:
        text = payload.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise RollupError(f"Invalid UTF-8 in {field}: {path}") from exc
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            raise RollupError(f"Blank row in {field} at {path}:{line_number}")
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RollupError(
                f"Invalid JSONL in {field} at {path}:{line_number}"
            ) from exc
        if not isinstance(value, dict):
            raise RollupError(
                f"Non-object JSONL row in {field} at {path}:{line_number}"
            )
        rows.append(value)
    return tuple(rows), observation


def _read_jsonl(path: Path, field: str) -> tuple[dict[str, Any], ...]:
    rows, _observation = _read_jsonl_observed(path, field)
    return rows


def _revalidate_file_observation(
    expected: FileObservation, field: str
) -> None:
    _payload, current = _read_bytes_observed(expected.path, field)
    if current != expected:
        raise RollupError(f"{field} changed after its validated byte capture")


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], field: str
) -> None:
    actual = set(value)
    if actual != expected:
        raise RollupError(
            f"{field} keys differ: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )


def _require_nonempty(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RollupError(f"{field} must be a non-empty string")
    return value.strip()


def _require_nonnegative_int(value: Any, field: str) -> int:
    if type(value) is not int or value < 0:
        raise RollupError(f"{field} must be a non-negative integer")
    return value


def _safe_relative_path(value: Any, field: str) -> str:
    text = _require_nonempty(value, field)
    path = PurePosixPath(text)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise RollupError(f"{field} must be a safe relative path: {text!r}")
    return text


def _parse_utc(value: str, field: str, *, date_only_ok: bool = False) -> datetime:
    text = _require_nonempty(value, field)
    if date_only_ok and re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        text = f"{text}T00:00:00+00:00"
    elif text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise RollupError(f"{field} is not an ISO-8601 timestamp: {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise RollupError(f"{field} must include a timezone")
    if parsed.utcoffset() != timedelta(0):
        raise RollupError(f"{field} must be expressed in UTC")
    return parsed.astimezone(timezone.utc)


def _utc_text(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _validate_artifact_ref(
    value: Any,
    field: str,
    *,
    data_root: Path,
    artifact_registry: dict[str, ArtifactObservation],
) -> ArtifactRef:
    if not isinstance(value, Mapping):
        raise RollupError(f"{field} must be an artifact object")
    try:
        reference = ArtifactRef.from_mapping(value)
    except (TypeError, ValueError) as exc:
        raise RollupError(f"Invalid {field}") from exc
    existing = artifact_registry.get(reference.sha256)
    if existing is not None and existing.size != reference.size:
        raise RollupError(
            f"CAS id {reference.sha256} is declared with conflicting sizes"
        )
    if existing is not None:
        return reference
    object_path = (
        data_root
        / "raw"
        / "evidence"
        / "objects"
        / "sha256"
        / reference.sha256[:2]
        / reference.sha256
    )
    _require_regular_file(object_path, f"CAS object for {field}")
    metadata = object_path.stat()
    if metadata.st_size != reference.size:
        raise RollupError(
            f"CAS object size mismatch for {field}: {reference.sha256}"
        )
    digest = hashlib.sha256()
    with object_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != reference.sha256:
        raise RollupError(f"CAS object content hash mismatch for {field}: {reference.sha256}")
    artifact_registry[reference.sha256] = ArtifactObservation(
        path=object_path,
        size=reference.size,
        device=metadata.st_dev,
        inode=metadata.st_ino,
    )
    return reference


def _revalidate_artifact_guard(
    artifact_registry: Mapping[str, ArtifactObservation],
) -> None:
    """Rehash all reachable CAS bytes and bind them to their original inode."""

    for sha256, observation in sorted(artifact_registry.items()):
        _require_regular_file(observation.path, f"CAS guard object {sha256}")
        metadata = observation.path.stat()
        if (
            metadata.st_size != observation.size
            or metadata.st_dev != observation.device
            or metadata.st_ino != observation.inode
            or _sha256_file(observation.path) != f"sha256:{sha256}"
        ):
            raise RollupError(
                f"Reachable CAS object changed during rollup validation: {sha256}"
            )


def _normalize_reference_url(value: Any) -> str:
    text = _require_nonempty(value, "reference URL")
    parsed = urlsplit(text)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise RollupError(f"Supported reference is not absolute HTTPS: {text!r}")
    if parsed.username or parsed.password or parsed.fragment:
        raise RollupError(f"Supported reference contains credentials or fragment: {text!r}")
    try:
        port = parsed.port
    except ValueError as exc:
        raise RollupError(f"Supported reference has an invalid port: {text!r}") from exc
    if port not in (None, 443):
        raise RollupError(f"Supported reference uses a non-default port: {text!r}")
    host = parsed.hostname.lower()
    path = parsed.path.rstrip("/") or "/"
    return urlunsplit(("https", host, path, parsed.query, ""))


def _normalize_all_reference_url(value: Any) -> str:
    """Match CVE List V5 discovery's URL key for supported and unsupported refs."""

    text = _require_nonempty(value, "reference URL")
    try:
        parsed = urlsplit(text)
        port = parsed.port
    except ValueError:
        return text
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.netloc:
        return text
    host = (parsed.hostname or "").lower()
    if port is not None and not (
        (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    ):
        host = f"{host}:{port}"
    return urlunsplit((scheme, host, parsed.path or "/", parsed.query, ""))


def _git_task_id(repository_url: str, requested_commit: str) -> str:
    return hashlib.sha256(
        f"{repository_url}\0{requested_commit}".encode("utf-8")
    ).hexdigest()


def _annotation_candidate_key(repository_url: str, resolved_commit: str) -> str:
    return hashlib.sha256(
        f"{repository_url}\0{resolved_commit}".encode("utf-8")
    ).hexdigest()


def _verify_descriptor(
    descriptor: Any,
    *,
    raw_root: Path,
    expected_name: str,
    field: str,
) -> tuple[Path, int, str]:
    if not isinstance(descriptor, Mapping):
        raise RollupError(f"{field} must be an index descriptor")
    _require_exact_keys(descriptor, {"path", "rows", "sha256"}, field)
    path_text = _safe_relative_path(descriptor["path"], f"{field}.path")
    if path_text != expected_name:
        raise RollupError(
            f"{field}.path must be {expected_name!r}, got {path_text!r}"
        )
    rows = _require_nonnegative_int(descriptor["rows"], f"{field}.rows")
    digest = descriptor["sha256"]
    if not isinstance(digest, str) or not SHA256_PATTERN.fullmatch(digest):
        raise RollupError(f"{field}.sha256 is invalid")
    path = raw_root / path_text
    _require_regular_file(path, field)
    if _sha256_file(path) != digest:
        raise RollupError(f"{field} hash mismatch: {path}")
    return path, rows, digest


def _contract_fingerprint(contract: Mapping[str, Any]) -> str:
    payload = json.dumps(
        contract,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def _source_manifest_semantic_payload(manifest: Mapping[str, Any]) -> dict[str, Any]:
    payload = deepcopy(dict(manifest))
    payload.pop("created_at", None)
    latest = payload.get("latest_indexes")
    if isinstance(latest, dict):
        latest.pop("updated_at", None)
    return payload


def _source_summary_semantic_payload(summary: Mapping[str, Any]) -> dict[str, Any]:
    payload = deepcopy(dict(summary))
    payload.pop("created_at", None)
    return payload


def _load_expectation_manifest(
    path: Path,
) -> tuple[dict[str, Any], FileObservation]:
    """Load the versioned production gate; callers cannot supply the CVE set."""

    expectation, observation = _read_json_observed(
        path, "rollup expectation manifest"
    )
    _require_exact_keys(
        expectation,
        {
            "schema_version",
            "collection_id",
            "date_range",
            "reconciliation_snapshot_sha",
            "source_run_ids",
            "expected_superseded_cve_ids",
        },
        "rollup expectation manifest",
    )
    if expectation["schema_version"] != EXPECTATION_SCHEMA_VERSION:
        raise RollupError("Unsupported rollup expectation manifest schema")
    collection_id = expectation["collection_id"]
    if not isinstance(collection_id, str) or not RUN_ID_PATTERN.fullmatch(collection_id):
        raise RollupError("Expectation manifest has an invalid collection_id")
    date_range = expectation["date_range"]
    if not isinstance(date_range, Mapping) or set(date_range) != {"start", "end"}:
        raise RollupError("Expectation manifest has an invalid date_range")
    expected_start = _parse_utc(
        date_range["start"], "expectation.date_range.start", date_only_ok=True
    )
    expected_end = _parse_utc(
        date_range["end"], "expectation.date_range.end", date_only_ok=True
    )
    if expected_start >= expected_end:
        raise RollupError("Expectation manifest has an empty/reversed date_range")
    snapshot = expectation["reconciliation_snapshot_sha"]
    if not isinstance(snapshot, str) or not re.fullmatch(r"[0-9a-f]{40}", snapshot):
        raise RollupError("Expectation manifest has an invalid reconciliation snapshot")
    source_run_ids = expectation["source_run_ids"]
    if (
        not isinstance(source_run_ids, list)
        or len(source_run_ids) != 2
        or len(set(source_run_ids)) != 2
        or any(
            not isinstance(run_id, str) or not RUN_ID_PATTERN.fullmatch(run_id)
            for run_id in source_run_ids
        )
    ):
        raise RollupError("Expectation manifest must bind exactly two source run ids")
    superseded = expectation["expected_superseded_cve_ids"]
    if (
        not isinstance(superseded, list)
        or not superseded
        or superseded != sorted(set(superseded))
        or any(
            not isinstance(cve_id, str) or not CVE_ID_PATTERN.fullmatch(cve_id)
            for cve_id in superseded
        )
    ):
        raise RollupError(
            "Expectation manifest superseded CVEs must be a sorted non-empty unique set"
        )
    return expectation, observation


def _validate_source_manifest_provenance(
    manifest: Mapping[str, Any],
    *,
    run_id: str,
    raw_root: Path,
    file_observations: dict[str, FileObservation],
) -> None:
    _require_exact_keys(
        manifest,
        {
            "schema_version",
            "pipeline_schema_version",
            "implementation_fingerprint",
            "run_id",
            "created_at",
            "contract_fingerprint",
            "contract",
            "initial_execution_policy",
            "cvelist_snapshot_sha",
            "discovery",
            "latest_indexes",
            "implementation_history",
            "migration_history",
            "access_policy",
        },
        f"{run_id}.acquire_manifest",
    )
    _parse_utc(manifest["created_at"], f"{run_id}.manifest.created_at")
    fingerprint = manifest["implementation_fingerprint"]
    if not isinstance(fingerprint, str) or not SHA256_PATTERN.fullmatch(fingerprint):
        raise RollupError(f"{run_id} has an invalid implementation fingerprint")
    for field in ("initial_execution_policy", "access_policy"):
        if not isinstance(manifest[field], Mapping):
            raise RollupError(f"{run_id} manifest {field} must be an object")
    history = manifest["implementation_history"]
    migrations = manifest["migration_history"]
    if not isinstance(history, list) or not history:
        raise RollupError(f"{run_id} has no implementation history")
    if not isinstance(migrations, list):
        raise RollupError(f"{run_id} has invalid migration history")
    for index, item in enumerate(history):
        field = f"{run_id}.implementation_history[{index}]"
        if not isinstance(item, Mapping):
            raise RollupError(f"{field} must be an object")
        _require_exact_keys(
            item,
            {
                "pipeline_schema_version",
                "implementation_fingerprint",
                "activated_at",
                "deactivated_at",
                "reason",
                "source_snapshot",
            },
            field,
        )
        _parse_utc(item["activated_at"], f"{field}.activated_at")
        if not isinstance(item["implementation_fingerprint"], str) or not SHA256_PATTERN.fullmatch(
            item["implementation_fingerprint"]
        ):
            raise RollupError(f"{field} has an invalid implementation fingerprint")
        _require_nonempty(item["pipeline_schema_version"], f"{field}.pipeline_schema_version")
        _require_nonempty(item["reason"], f"{field}.reason")
        active = index == len(history) - 1
        if active:
            if (
                item["deactivated_at"] is not None
                or item["source_snapshot"] is not None
                or item["pipeline_schema_version"] != manifest["pipeline_schema_version"]
                or item["implementation_fingerprint"] != fingerprint
            ):
                raise RollupError(f"{run_id} active implementation history is inconsistent")
        else:
            _parse_utc(item["deactivated_at"], f"{field}.deactivated_at")
            snapshot = item["source_snapshot"]
            if not isinstance(snapshot, Mapping):
                raise RollupError(f"{field} has no frozen source snapshot")
            _require_exact_keys(snapshot, {"path", "sha256"}, f"{field}.source_snapshot")
            snapshot_path = raw_root / _safe_relative_path(
                snapshot["path"], f"{field}.source_snapshot.path"
            )
            _payload, observation = _read_bytes_observed(
                snapshot_path, f"{field}.source_snapshot"
            )
            file_observations[
                f"implementation_source_snapshot:{index}"
            ] = observation
            expected_hash = snapshot["sha256"]
            if (
                not isinstance(expected_hash, str)
                or not SHA256_PATTERN.fullmatch(expected_hash)
                or observation.sha256 != expected_hash
            ):
                raise RollupError(f"{field} source snapshot hash mismatch")
    for index, migration in enumerate(migrations):
        field = f"{run_id}.migration_history[{index}]"
        if not isinstance(migration, Mapping):
            raise RollupError(f"{field} must be an object")
        path = raw_root / _safe_relative_path(migration.get("path"), f"{field}.path")
        _payload, observation = _read_bytes_observed(path, f"{field}.manifest")
        file_observations[f"migration_manifest:{index}"] = observation
        expected_hash = migration.get("sha256")
        if (
            not isinstance(expected_hash, str)
            or not SHA256_PATTERN.fullmatch(expected_hash)
            or observation.sha256 != expected_hash
        ):
            raise RollupError(f"{field} manifest hash mismatch")


def _validate_discovery(
    rows: Sequence[dict[str, Any]],
    discovery: Mapping[str, Any],
    *,
    run_id: str,
    start: datetime,
    end: datetime,
    data_root: Path,
    artifact_registry: dict[str, ArtifactObservation],
) -> tuple[
    dict[str, dict[str, Any]],
    dict[tuple[str, str, str, str, str], dict[str, Any]],
    tuple[dict[str, Any], ...],
]:
    records: dict[str, dict[str, Any]] = {}
    supported: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    all_references: dict[tuple[str, str], dict[str, Any]] = {}
    paths: list[str] = []
    all_reference_count = 0
    provider_counts: Counter[str] = Counter()
    unsupported_counts: Counter[str] = Counter()
    candidate_ids: set[str] = set()

    for row_number, row in enumerate(rows, start=1):
        field = f"{run_id}.discovery[{row_number}]"
        _require_exact_keys(
            row,
            {
                "schema_version",
                "cve_id",
                "date_published",
                "record_path",
                "cve_record_artifact",
                "reference_results",
            },
            field,
        )
        if row["schema_version"] != DISCOVERY_SCHEMA_VERSION:
            raise RollupError(f"Unsupported discovery schema in {field}")
        cve_id = row["cve_id"]
        if not isinstance(cve_id, str) or not CVE_ID_PATTERN.fullmatch(cve_id):
            raise RollupError(f"Invalid CVE id in {field}: {cve_id!r}")
        if cve_id in records:
            raise RollupError(f"Duplicate CVE id in {run_id}: {cve_id}")
        date = _parse_utc(row["date_published"], f"{field}.date_published")
        if not start <= date < end:
            raise RollupError(f"Discovery CVE lies outside source interval: {cve_id}")
        record_path = _safe_relative_path(row["record_path"], f"{field}.record_path")
        paths.append(record_path)
        _validate_artifact_ref(
            row["cve_record_artifact"],
            f"{field}.cve_record_artifact",
            data_root=data_root,
            artifact_registry=artifact_registry,
        )
        references = row["reference_results"]
        if not isinstance(references, list):
            raise RollupError(f"{field}.reference_results must be an array")
        has_supported = False
        for ref_number, reference in enumerate(references, start=1):
            ref_field = f"{field}.reference_results[{ref_number}]"
            if not isinstance(reference, Mapping):
                raise RollupError(f"{ref_field} must be an object")
            _require_exact_keys(
                reference,
                {
                    "url",
                    "containers",
                    "tags",
                    "parse_status",
                    "error_code",
                    "error_context",
                    "provider",
                    "repo_url",
                    "commit",
                },
                ref_field,
            )
            all_reference_count += 1
            url = _require_nonempty(reference["url"], f"{ref_field}.url")
            normalized_all_url = _normalize_all_reference_url(url)
            all_key = (cve_id, normalized_all_url)
            if all_key in all_references:
                raise RollupError(
                    f"Duplicate normalized CVE reference in {run_id}: {all_key}"
                )
            containers = reference["containers"]
            tags = reference["tags"]
            if (
                not isinstance(containers, list)
                or containers != sorted(set(containers))
                or not isinstance(tags, list)
                or tags != sorted(set(tags))
            ):
                raise RollupError(f"{ref_field} provenance arrays are not sorted/unique")
            status = reference["parse_status"]
            if status == "supported":
                if reference["error_code"] is not None or reference["error_context"] != {}:
                    raise RollupError(f"Supported {ref_field} contains an error")
                provider = reference["provider"]
                repository_url = reference["repo_url"]
                commit = reference["commit"]
                if provider not in PROVIDER_ORDER:
                    raise RollupError(f"Unsupported provider in {ref_field}: {provider!r}")
                _require_nonempty(repository_url, f"{ref_field}.repo_url")
                if not isinstance(commit, str) or not REQUESTED_COMMIT_PATTERN.fullmatch(commit):
                    raise RollupError(f"Invalid requested commit in {ref_field}")
                key = (cve_id, url, provider, repository_url, commit)
                if key in supported:
                    raise RollupError(f"Duplicate supported reference in {run_id}: {key}")
                supported[key] = dict(reference)
                provider_counts[provider] += 1
                candidate_ids.add(cve_id)
                has_supported = True
            elif status == "unsupported":
                code = reference["error_code"]
                if (
                    not isinstance(code, str)
                    or not code
                    or not isinstance(reference["error_context"], Mapping)
                    or any(reference[item] is not None for item in ("provider", "repo_url", "commit"))
                ):
                    raise RollupError(f"Malformed unsupported reference in {ref_field}")
                unsupported_counts[code] += 1
            else:
                raise RollupError(f"Unknown parse status in {ref_field}: {status!r}")
            all_references[all_key] = {
                "cve_id": cve_id,
                "normalized_reference_url": normalized_all_url,
                "original_reference_url": url,
                "containers": list(containers),
                "tags": list(tags),
                "parse_status": status,
                "error_code": reference["error_code"],
                "error_context": dict(reference["error_context"]),
                "provider": reference["provider"],
                "repository_url": reference["repo_url"],
                "requested_commit": reference["commit"],
                "source_run_id": run_id,
            }
        records[cve_id] = {
            **row,
            "source_run_id": run_id,
            "has_supported_reference": has_supported,
        }

    if paths != sorted(paths) or len(set(paths)) != len(paths):
        raise RollupError(f"Discovery rows for {run_id} are not path-sorted and unique")
    checks = {
        "published_records": len(rows),
        "records_with_supported_commit": len(candidate_ids),
        "all_reference_count": all_reference_count,
        "supported_commit_reference_count": len(supported),
        "provider_reference_counts": dict(sorted(provider_counts.items())),
        "unsupported_reference_counts": dict(sorted(unsupported_counts.items())),
        "candidate_cve_ids": sorted(candidate_ids),
    }
    for key, actual in checks.items():
        if discovery.get(key) != actual:
            raise RollupError(
                f"{run_id} discovery count mismatch for {key}: "
                f"expected {discovery.get(key)!r}, got {actual!r}"
            )
    if len(all_references) != all_reference_count:
        raise RollupError(f"{run_id} all-reference index does not close discovery")
    return records, supported, tuple(
        all_references[key] for key in sorted(all_references)
    )


def _validate_tasks(
    rows: Sequence[dict[str, Any]],
    discovery_records: Mapping[str, Mapping[str, Any]],
    discovery_supported: Mapping[tuple[str, str, str, str, str], Mapping[str, Any]],
    discovery_summary: Mapping[str, Any],
    *,
    run_id: str,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[tuple[str, str, str], dict[str, Any]],
]:
    tasks: dict[str, dict[str, Any]] = {}
    associations: dict[tuple[str, str, str], dict[str, Any]] = {}
    task_order: list[tuple[str, str]] = []
    discovery_keys_seen: set[tuple[str, str, str, str, str]] = set()

    for row_number, row in enumerate(rows, start=1):
        field = f"{run_id}.git_tasks[{row_number}]"
        _require_exact_keys(
            row,
            {
                "schema_version",
                "task_id",
                "provider",
                "repo_url",
                "requested_commit",
                "associations",
            },
            field,
        )
        if row["schema_version"] != GIT_TASK_SCHEMA_VERSION:
            raise RollupError(f"Unsupported Git task schema in {field}")
        provider = row["provider"]
        repository_url = row["repo_url"]
        commit = row["requested_commit"]
        if provider not in PROVIDER_ORDER:
            raise RollupError(f"Invalid provider in {field}")
        _require_nonempty(repository_url, f"{field}.repo_url")
        if not isinstance(commit, str) or not REQUESTED_COMMIT_PATTERN.fullmatch(commit):
            raise RollupError(f"Invalid requested commit in {field}")
        task_id = row["task_id"]
        if task_id != _git_task_id(repository_url, commit):
            raise RollupError(f"Task id does not match repository/commit in {field}")
        if task_id in tasks:
            raise RollupError(f"Duplicate task id in {run_id}: {task_id}")
        raw_associations = row["associations"]
        if not isinstance(raw_associations, list) or not raw_associations:
            raise RollupError(f"{field}.associations must be a non-empty array")
        association_order: list[tuple[str, str, str]] = []
        for index, association in enumerate(raw_associations, start=1):
            assoc_field = f"{field}.associations[{index}]"
            if not isinstance(association, Mapping):
                raise RollupError(f"{assoc_field} must be an object")
            _require_exact_keys(
                association,
                {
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
                },
                assoc_field,
            )
            cve_id = association["cve_id"]
            url = _require_nonempty(association["original_url"], f"{assoc_field}.original_url")
            if (
                cve_id not in discovery_records
                or association["provider"] != provider
                or association["repo_url"] != repository_url
                or association["commit"] != commit
            ):
                raise RollupError(f"{assoc_field} differs from its task/discovery")
            record = discovery_records[cve_id]
            if (
                association["date_published"] != record["date_published"]
                or association["record_path"] != record["record_path"]
                or association["cve_record_artifact"] != record["cve_record_artifact"]
            ):
                raise RollupError(f"{assoc_field} differs from its discovery record")
            discovery_key = (cve_id, url, provider, repository_url, commit)
            reference = discovery_supported.get(discovery_key)
            if reference is None:
                raise RollupError(f"{assoc_field} has no supported discovery reference")
            if (
                association["containers"] != reference["containers"]
                or association["tags"] != reference["tags"]
            ):
                raise RollupError(f"{assoc_field} loses reference provenance")
            normalized_url = _normalize_reference_url(url)
            stable_key = (task_id, cve_id, normalized_url)
            if stable_key in associations:
                raise RollupError(f"Duplicate supported association in {run_id}: {stable_key}")
            associations[stable_key] = {
                **association,
                "task_id": task_id,
                "normalized_reference_url": normalized_url,
                "source_run_id": run_id,
            }
            association_order.append((cve_id, url, association["date_published"]))
            discovery_keys_seen.add(discovery_key)
        if association_order != sorted(association_order):
            raise RollupError(f"Associations are not deterministic in {field}")
        tasks[task_id] = dict(row)
        task_order.append((repository_url, commit))

    if task_order != sorted(task_order) or len(set(task_order)) != len(task_order):
        raise RollupError(f"Git tasks for {run_id} are not sorted and unique")
    if discovery_keys_seen != set(discovery_supported):
        raise RollupError(f"{run_id} task associations do not close discovery references")
    if discovery_summary.get("unique_git_tasks") != len(tasks):
        raise RollupError(f"{run_id} unique_git_tasks mismatch")
    repositories = {row["repo_url"] for row in rows}
    if discovery_summary.get("unique_repositories") != len(repositories):
        raise RollupError(f"{run_id} unique_repositories mismatch")
    return tasks, associations


def _validate_nvd_rows(
    rows: Sequence[dict[str, Any]],
    candidate_ids: set[str],
    summary: Mapping[str, Any],
    *,
    run_id: str,
    data_root: Path,
    artifact_registry: dict[str, ArtifactObservation],
) -> None:
    ids: list[str] = []
    found = 0
    missing = 0
    for index, row in enumerate(rows, start=1):
        field = f"{run_id}.nvd_index[{index}]"
        _require_exact_keys(
            row,
            {"cve_id", "batch_index", "record_artifact", "response_artifact"},
            field,
        )
        cve_id = row["cve_id"]
        if cve_id not in candidate_ids:
            raise RollupError(f"Unexpected CVE in {field}: {cve_id!r}")
        _require_nonnegative_int(row["batch_index"], f"{field}.batch_index")
        _validate_artifact_ref(
            row["response_artifact"],
            f"{field}.response_artifact",
            data_root=data_root,
            artifact_registry=artifact_registry,
        )
        if row["record_artifact"] is None:
            missing += 1
        else:
            _validate_artifact_ref(
                row["record_artifact"],
                f"{field}.record_artifact",
                data_root=data_root,
                artifact_registry=artifact_registry,
            )
            found += 1
        ids.append(cve_id)
    if ids != sorted(set(ids)) or set(ids) != candidate_ids:
        raise RollupError(f"{run_id} NVD index is not a sorted complete candidate index")
    if summary.get("records_found") != found or summary.get("records_missing") != missing:
        raise RollupError(f"{run_id} NVD found/missing counts do not match its index")


def _nvd_state_inventory(
    paths: AcquisitionPaths,
    *,
    total_batches: int,
) -> dict[int, Path]:
    expected = {
        index: paths.nvd_state(index) for index in range(total_batches)
    }
    root = paths.nvd_state_root
    if not root.exists() and not root.is_symlink():
        if expected:
            raise RollupError(f"Missing NVD state directory: {root}")
        return {}
    _require_real_directory(root, "NVD state directory")
    actual_names = {item.name for item in root.iterdir()}
    expected_names = {path.name for path in expected.values()}
    if actual_names != expected_names:
        raise RollupError(
            f"NVD state inventory differs: missing={sorted(expected_names - actual_names)}, "
            f"extra={sorted(actual_names - expected_names)}"
        )
    for index, path in expected.items():
        _require_regular_file(path, f"NVD batch state {index}")
    return expected


def _sharded_state_inventory(
    root: Path,
    expected_paths: Mapping[str, Path],
    field: str,
) -> None:
    """Require an exact two-level state tree with no orphan files/directories."""

    if not root.exists() and not root.is_symlink():
        if expected_paths:
            raise RollupError(f"Missing {field}: {root}")
        return
    _require_real_directory(root, field)
    actual_files: set[Path] = set()
    actual_directories: set[Path] = set()
    pending = [root]
    while pending:
        directory = pending.pop()
        for item in directory.iterdir():
            _require_no_symlink_components(item, field)
            metadata = item.lstat()
            if stat.S_ISDIR(metadata.st_mode):
                actual_directories.add(item)
                pending.append(item)
            elif stat.S_ISREG(metadata.st_mode):
                actual_files.add(item)
            else:
                raise RollupError(f"{field} contains a non-file entry: {item}")
    expected_files = set(expected_paths.values())
    expected_directories = {path.parent for path in expected_files}
    if actual_files != expected_files or actual_directories != expected_directories:
        raise RollupError(
            f"{field} inventory differs: "
            f"missing_files={sorted(str(path) for path in expected_files - actual_files)}, "
            f"extra_files={sorted(str(path) for path in actual_files - expected_files)}, "
            f"extra_directories={sorted(str(path) for path in actual_directories - expected_directories)}"
        )


def _validate_nvd_states(
    rows: Sequence[dict[str, Any]],
    candidate_ids: Sequence[str],
    summary: Mapping[str, Any],
    *,
    run_id: str,
    data_root: Path,
    artifact_registry: dict[str, ArtifactObservation],
    file_observations: dict[str, FileObservation],
) -> dict[str, str]:
    """Close deterministic NVD batches against producer state and frozen index."""

    if list(candidate_ids) != sorted(set(candidate_ids)):
        raise RollupError(f"{run_id} NVD candidates are not sorted and unique")
    batches = [
        tuple(candidate_ids[index : index + 100])
        for index in range(0, len(candidate_ids), 100)
    ]
    if summary.get("total_batches") != len(batches):
        raise RollupError(f"{run_id} NVD deterministic batch count differs from summary")
    paths = AcquisitionPaths(data_root=data_root, run_id=run_id)
    state_paths = _nvd_state_inventory(paths, total_batches=len(batches))
    store = EvidenceStore(paths.evidence_store_root)
    index_by_cve = {row["cve_id"]: row for row in rows}
    hashes: dict[str, str] = {}
    for batch_index, batch in enumerate(batches):
        field = f"{run_id}.nvd_state[{batch_index}]"
        state_path = state_paths[batch_index]
        state, observation = _read_json_observed(state_path, field)
        file_observations[f"nvd_batch_state:{batch_index:06d}"] = observation
        _require_exact_keys(
            state,
            {
                "schema_version",
                "batch_index",
                "status",
                "attempt",
                "cve_ids",
                "response_artifact",
                "records",
                "request_info",
                "completed_at",
                "error",
            },
            field,
        )
        if state["batch_index"] != batch_index or type(state["batch_index"]) is not int:
            raise RollupError(f"{field} has an invalid deterministic batch index")
        if type(state["attempt"]) is not int or state["attempt"] < 1:
            raise RollupError(f"{field} has an invalid attempt count")
        if not isinstance(state["request_info"], Mapping):
            raise RollupError(f"{field}.request_info must be an object")
        if state["status"] != "complete" or state["error"] is not None:
            raise RollupError(f"{field} is not a terminal complete NVD state")
        _parse_utc(state["completed_at"], f"{field}.completed_at")
        if not isinstance(state["records"], list) or any(
            not isinstance(item, Mapping) for item in state["records"]
        ):
            raise RollupError(f"{field}.records must be an array of objects")
        try:
            _verify_nvd_state(state, batch, store)
        except (OSError, UnicodeError, TypeError, ValueError, EvidenceError) as exc:
            raise RollupError(f"{field} fails the producer NVD verifier") from exc
        response = _validate_artifact_ref(
            state["response_artifact"],
            f"{field}.response_artifact",
            data_root=data_root,
            artifact_registry=artifact_registry,
        )
        records = state["records"]
        for offset, (cve_id, item) in enumerate(zip(batch, records, strict=True)):
            item_field = f"{field}.records[{offset}]"
            if not isinstance(item, Mapping):
                raise RollupError(f"{item_field} must be an object")
            _require_exact_keys(item, {"cve_id", "artifact"}, item_field)
            if item["cve_id"] != cve_id:
                raise RollupError(f"{item_field} differs from its deterministic batch")
            artifact = item["artifact"]
            if artifact is not None:
                _validate_artifact_ref(
                    artifact,
                    f"{item_field}.artifact",
                    data_root=data_root,
                    artifact_registry=artifact_registry,
                )
            index_row = index_by_cve.get(cve_id)
            if (
                index_row is None
                or index_row["batch_index"] != batch_index
                or index_row["response_artifact"] != response.to_dict()
                or index_row["record_artifact"] != artifact
            ):
                raise RollupError(f"{item_field} differs from the frozen NVD index")
        hashes[f"{batch_index:06d}"] = observation.sha256
    if set(index_by_cve) != set(candidate_ids):
        raise RollupError(f"{run_id} NVD state/index candidate inventory differs")
    return hashes


def _manifest_task_signature(manifest: EvidenceManifest) -> dict[str, Any]:
    return {
        "resolved_commit": manifest.resolved_commit,
        "parents": list(manifest.parents),
        "message_artifact": (
            None if manifest.message_artifact is None else manifest.message_artifact.to_dict()
        ),
        "patch_artifact": (
            None if manifest.patch_artifact is None else manifest.patch_artifact.to_dict()
        ),
        "patch_scope": manifest.patch_scope,
        "file_statuses": [item.to_dict() for item in manifest.file_statuses],
        "source_files": [item.to_dict() for item in manifest.source_files],
    }


def _validate_evidence_rows(
    rows: Sequence[dict[str, Any]],
    tasks: Mapping[str, Mapping[str, Any]],
    supported: Mapping[tuple[str, str, str], Mapping[str, Any]],
    summary: Mapping[str, Any],
    *,
    run_id: str,
    snapshot: str,
    data_root: Path,
    artifact_registry: dict[str, ArtifactObservation],
    file_observations: dict[str, FileObservation],
) -> tuple[
    dict[str, dict[str, Any]],
    str,
    str,
    dict[str, str],
]:
    evidence_store = EvidenceStore(data_root / "raw" / "evidence")
    stable_keys: set[tuple[str, str, str]] = set()
    evidence_ids: set[str] = set()
    task_keys: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    outcomes: dict[str, dict[str, Any]] = {}
    manifest_set_digest = hashlib.sha256()
    raw_manifest_set_digest = hashlib.sha256()
    manifest_file_hashes: dict[str, str] = {}
    ordering: list[tuple[int, str, str, str, str]] = []

    for index, row in enumerate(rows, start=1):
        field = f"{run_id}.git_evidence_index[{index}]"
        _require_exact_keys(
            row,
            {
                "schema_version",
                "task_id",
                "evidence_id",
                "cve_id",
                "reference_url",
                "provider",
                "repository_url",
                "requested_commit",
                "resolved_commit",
                "has_cpp_change",
                "source_file_evidence_count",
            },
            field,
        )
        if row["schema_version"] != GIT_EVIDENCE_INDEX_SCHEMA_VERSION:
            raise RollupError(f"Unsupported evidence index schema in {field}")
        task_id = row["task_id"]
        task = tasks.get(task_id)
        if task is None:
            raise RollupError(f"Evidence row names unknown task in {field}")
        normalized_url = _normalize_reference_url(row["reference_url"])
        stable_key = (task_id, row["cve_id"], normalized_url)
        association = supported.get(stable_key)
        if association is None:
            raise RollupError(f"Evidence row has no task association in {field}")
        if (
            row["provider"] != task["provider"]
            or row["repository_url"] != task["repo_url"]
            or row["requested_commit"] != task["requested_commit"]
            or row["reference_url"] != association["original_url"]
        ):
            raise RollupError(f"Evidence row differs from its task in {field}")
        resolved = row["resolved_commit"]
        if not isinstance(resolved, str) or not FULL_COMMIT_PATTERN.fullmatch(resolved):
            raise RollupError(f"Evidence row has invalid resolved commit in {field}")
        if type(row["has_cpp_change"]) is not bool:
            raise RollupError(f"Evidence row has invalid has_cpp_change in {field}")
        source_count = _require_nonnegative_int(
            row["source_file_evidence_count"],
            f"{field}.source_file_evidence_count",
        )
        if row["has_cpp_change"] != bool(source_count):
            raise RollupError(f"Evidence row C/C++ flag/count differ in {field}")
        if stable_key in stable_keys:
            raise RollupError(f"Duplicate evidence association in {run_id}: {stable_key}")
        evidence_id = _require_nonempty(row["evidence_id"], f"{field}.evidence_id")
        if evidence_id in evidence_ids:
            raise RollupError(f"Duplicate evidence id in {run_id}: {evidence_id}")
        try:
            raw_manifest, observation = _read_json_observed(
                evidence_store.manifest_path(evidence_id),
                f"evidence manifest {evidence_id}",
            )
            manifest = EvidenceManifest.from_mapping(raw_manifest)
        except (OSError, TypeError, ValueError, EvidenceError) as exc:
            raise RollupError(f"Unable to validate evidence manifest {evidence_id}") from exc
        file_observations[f"evidence_manifest:{evidence_id}"] = observation
        manifest_file_hashes[evidence_id] = observation.sha256
        if (
            manifest.evidence_id != evidence_id
            or manifest.acquisition_run_id != run_id
            or manifest.cve_id != row["cve_id"]
            or manifest.cvelist_snapshot_sha != snapshot
            or manifest.cve_record_artifact.to_dict() != association["cve_record_artifact"]
            or manifest.reference_url != row["reference_url"]
            or manifest.reference_provider != row["provider"]
            or manifest.reference_containers != tuple(association["containers"])
            or manifest.reference_tags != tuple(association["tags"])
            or manifest.repository_url != row["repository_url"]
            or manifest.requested_commit != row["requested_commit"]
            or manifest.resolved_commit != resolved
            or manifest.acquisition_status != "complete"
            or manifest.error is not None
            or len(manifest.source_files) != source_count
        ):
            raise RollupError(f"Evidence manifest differs from index/task: {evidence_id}")
        for artifact_number, reference in enumerate(manifest.artifact_refs(), start=1):
            _validate_artifact_ref(
                reference.to_dict(),
                f"{field}.manifest_artifacts[{artifact_number}]",
                data_root=data_root,
                artifact_registry=artifact_registry,
            )
        signature = {
            **_manifest_task_signature(manifest),
            "has_cpp_change": row["has_cpp_change"],
            "source_file_evidence_count": source_count,
        }
        previous = outcomes.setdefault(task_id, signature)
        if previous != signature:
            raise RollupError(f"Task evidence is internally inconsistent in {run_id}: {task_id}")
        raw_manifest = manifest.to_dict()
        manifest_set_digest.update(_canonical_json_bytes(raw_manifest))
        raw_manifest_set_digest.update(_canonical_json_bytes(raw_manifest))
        stable_keys.add(stable_key)
        evidence_ids.add(evidence_id)
        task_keys[task_id].add(stable_key)
        ordering.append(
            (
                PROVIDER_ORDER[row["provider"]],
                row["repository_url"],
                row["requested_commit"],
                row["cve_id"],
                row["reference_url"],
            )
        )

    if ordering != sorted(ordering):
        raise RollupError(f"Evidence index for {run_id} is not deterministic")
    complete_tasks = set(task_keys)
    for task_id in complete_tasks:
        expected = {key for key in supported if key[0] == task_id}
        if task_keys[task_id] != expected:
            raise RollupError(f"Complete task lacks evidence associations: {run_id}:{task_id}")
    if len(complete_tasks) != summary.get("complete_tasks"):
        raise RollupError(f"{run_id} complete task count differs from evidence index")
    if len(tasks) - len(complete_tasks) != summary.get("permanent_failure_tasks"):
        raise RollupError(f"{run_id} terminal task gaps differ from evidence index")
    if len(rows) != summary.get("evidence_manifest_count"):
        raise RollupError(f"{run_id} evidence manifest count mismatch")
    cpp_tasks = sum(bool(item["has_cpp_change"]) for item in outcomes.values())
    source_count = sum(int(item["source_file_evidence_count"]) for item in outcomes.values())
    if cpp_tasks != summary.get("cpp_tasks") or source_count != summary.get(
        "source_file_evidence_count"
    ):
        raise RollupError(f"{run_id} C/C++ evidence counts differ from manifests")
    return (
        outcomes,
        f"sha256:{manifest_set_digest.hexdigest()}",
        f"sha256:{raw_manifest_set_digest.hexdigest()}",
        manifest_file_hashes,
    )


def _validate_complete_git_states(
    tasks: Mapping[str, Mapping[str, Any]],
    outcomes: Mapping[str, Mapping[str, Any]],
    *,
    run_id: str,
    snapshot: str,
    data_root: Path,
    file_observations: dict[str, FileObservation],
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Use the producer verifier to bind complete state, IDs, and manifests."""

    paths = AcquisitionPaths(data_root=data_root, run_id=run_id)
    store = EvidenceStore(paths.evidence_store_root)
    states: dict[str, dict[str, Any]] = {}
    hashes: dict[str, str] = {}
    for task_id in sorted(outcomes):
        try:
            task = GitAcquisitionTask.from_mapping(tasks[task_id])
        except (TypeError, ValueError) as exc:
            raise RollupError(
                f"Invalid producer Git task schema: {run_id}:{task_id}"
            ) from exc
        state, observation = _read_json_observed(
            paths.git_state(task_id), f"{run_id} complete Git task state"
        )
        file_observations[f"git_task_state:{task_id}"] = observation
        hashes[task_id] = observation.sha256
        try:
            _verify_git_complete_state(
                task,
                state,
                store,
                run_id=run_id,
                snapshot_sha=snapshot,
            )
            _verify_completed_github_short_sha_chain(
                task,
                state,
                paths=paths,
                evidence_store=store,
            )
        except (OSError, UnicodeError, TypeError, ValueError, EvidenceError) as exc:
            raise RollupError(
                f"Complete Git state/evidence chain is invalid: {run_id}:{task_id}"
            ) from exc
        _parse_utc(state["acquired_at"], f"{run_id}.{task_id}.acquired_at")
        _parse_utc(state["completed_at"], f"{run_id}.{task_id}.completed_at")
        states[task_id] = state
    return states, hashes


def _validate_github_rows(
    rows: Sequence[dict[str, Any]],
    tasks: Mapping[str, Mapping[str, Any]],
    summary: Mapping[str, Any],
    *,
    run_id: str,
    data_root: Path,
    artifact_registry: dict[str, ArtifactObservation],
    complete_states: Mapping[str, Mapping[str, Any]],
    permanent_gaps: Mapping[str, Mapping[str, Any]],
    file_observations: dict[str, FileObservation],
) -> dict[str, str]:
    paths = AcquisitionPaths(data_root=data_root, run_id=run_id)
    store = EvidenceStore(paths.evidence_store_root)
    short_tasks = {
        task_id: task
        for task_id, task in tasks.items()
        if task["provider"] == "github" and len(task["requested_commit"]) < 40
    }
    ids: set[str] = set()
    statuses: Counter[str] = Counter()
    error_codes: Counter[str] = Counter()
    ordering: list[tuple[str, str]] = []
    state_hashes: dict[str, str] = {}
    for index, row in enumerate(rows, start=1):
        field = f"{run_id}.github_short_sha_index[{index}]"
        _require_exact_keys(
            row,
            {
                "schema_version",
                "task_id",
                "repository_url",
                "requested_commit",
                "status",
                "resolved_commit",
                "response_artifact",
                "retry_not_before",
                "error_code",
            },
            field,
        )
        if row["schema_version"] != GITHUB_INDEX_SCHEMA_VERSION:
            raise RollupError(f"Unsupported GitHub index schema in {field}")
        task_id = row["task_id"]
        task = short_tasks.get(task_id)
        if (
            task is None
            or task_id in ids
            or row["repository_url"] != task["repo_url"]
            or row["requested_commit"] != task["requested_commit"]
        ):
            raise RollupError(f"GitHub resolution row differs from its task in {field}")
        status_value = row["status"]
        if status_value not in {"complete", "permanent_failure"}:
            raise RollupError(f"Non-terminal GitHub resolution in {field}")
        try:
            producer_task = GitAcquisitionTask.from_mapping(task)
            resolution_state, observation = _read_json_observed(
                paths.github_resolution_state(task_id),
                f"{run_id} GitHub short-SHA resolution state",
            )
            file_observations[f"github_resolution_state:{task_id}"] = observation
            state_hashes[task_id] = observation.sha256
            resolved, failure = _verify_github_resolution_state(
                producer_task, resolution_state, store
            )
        except (OSError, UnicodeError, TypeError, ValueError, EvidenceError) as exc:
            raise RollupError(f"Invalid GitHub resolution chain in {field}") from exc
        expected_error_code = None if failure is None else failure.code
        if resolution_state["status"] == "complete":
            _parse_utc(
                resolution_state["completed_at"],
                f"{field}.resolution_state.completed_at",
            )
        elif resolution_state["completed_at"] is not None:
            raise RollupError(
                f"Failed GitHub resolution contains a completion timestamp in {field}"
            )
        if (
            row["status"] != resolution_state["status"]
            or row["resolved_commit"] != resolved
            or row["response_artifact"] != resolution_state["response_artifact"]
            or row["retry_not_before"] != resolution_state["retry_not_before"]
            or row["error_code"] != expected_error_code
        ):
            raise RollupError(f"GitHub index differs from its resolution state in {field}")
        if task_id in complete_states:
            if (
                status_value != "complete"
                or failure is not None
                or resolved != complete_states[task_id]["resolved_commit"]
            ):
                raise RollupError(f"GitHub resolution differs from complete Git state in {field}")
        elif task_id in permanent_gaps:
            if (
                status_value != "permanent_failure"
                or failure is None
                or failure.to_dict() != permanent_gaps[task_id]
            ):
                raise RollupError(
                    f"GitHub resolution differs from permanent Git state in {field}"
                )
        else:
            raise RollupError(f"GitHub resolution has no terminal main Git state in {field}")
        if failure is not None:
            error_codes[failure.code] += 1
        if row["response_artifact"] is not None:
            _validate_artifact_ref(
                row["response_artifact"],
                f"{field}.response_artifact",
                data_root=data_root,
                artifact_registry=artifact_registry,
            )
        statuses[status_value] += 1
        ids.add(task_id)
        ordering.append((row["repository_url"], row["requested_commit"]))
    if ids != set(short_tasks) or ordering != sorted(ordering):
        raise RollupError(f"{run_id} GitHub short-SHA index is not complete/deterministic")
    checks = {
        "total_tasks": len(short_tasks),
        "complete_tasks": statuses["complete"],
        "retryable_tasks": 0,
        "permanent_failure_tasks": statuses["permanent_failure"],
        "unprocessed_tasks": 0,
        "failure_code_counts": dict(sorted(error_codes.items())),
    }
    for key, actual in checks.items():
        if summary.get(key) != actual:
            raise RollupError(f"{run_id} GitHub summary mismatch for {key}")
    return state_hashes


def _validate_permanent_git_gaps(
    tasks: Mapping[str, Mapping[str, Any]],
    outcomes: Mapping[str, Mapping[str, Any]],
    summary: Mapping[str, Any],
    *,
    run_id: str,
    run_root: Path,
    file_observations: dict[str, FileObservation] | None = None,
    state_hashes: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    gaps: dict[str, dict[str, Any]] = {}
    failure_codes: Counter[str] = Counter()
    for task_id, task in tasks.items():
        if task_id in outcomes:
            continue
        state_path = (
            run_root
            / "acquire_state"
            / "git"
            / task_id[:2]
            / f"{task_id}.json"
        )
        state, observation = _read_json_observed(
            state_path, f"{run_id} permanent Git task state"
        )
        if file_observations is not None:
            file_observations[f"git_task_state:{task_id}"] = observation
        if state_hashes is not None:
            state_hashes[task_id] = observation.sha256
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
            f"{run_id}.permanent_git_state[{task_id}]",
        )
        if (
            state["schema_version"] != "cvedata_collect.git_task_state.v1"
            or state["task_id"] != task_id
            or state["requested_commit"] != task["requested_commit"]
            or state["status"] != "permanent_failure"
        ):
            raise RollupError(f"Permanent Git state identity mismatch: {run_id}:{task_id}")
        if type(state["attempt"]) is not int or state["attempt"] < 1:
            raise RollupError(f"Permanent Git state has invalid attempt: {run_id}:{task_id}")
        _parse_utc(state["acquired_at"], f"{run_id}.{task_id}.acquired_at")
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
            if state[field] != expected or type(state[field]) is not type(expected):
                raise RollupError(
                    f"Permanent Git state contains partial evidence in {field}: "
                    f"{run_id}:{task_id}"
                )
        if not isinstance(state["error"], Mapping):
            raise RollupError(f"Permanent Git state has no typed error: {run_id}:{task_id}")
        try:
            error = AcquisitionFailure.from_mapping(state["error"])
        except (TypeError, ValueError) as exc:
            raise RollupError(
                f"Permanent Git state error is invalid: {run_id}:{task_id}"
            ) from exc
        if error.retryable:
            raise RollupError(f"Permanent Git state has retryable error: {run_id}:{task_id}")
        semantic_error = error.to_dict()
        gaps[task_id] = semantic_error
        failure_codes[error.code] += 1
    if dict(sorted(failure_codes.items())) != summary.get("failure_code_counts"):
        raise RollupError(f"{run_id} permanent failure codes differ from task states")
    return gaps


def _load_source_run(
    data_root: Path,
    run_id: str,
    *,
    artifact_registry: dict[str, ArtifactObservation],
) -> SourceRun:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise RollupError(f"Invalid source run id: {run_id!r}")
    run_root = data_root / "runs" / run_id
    raw_root = data_root / "raw" / "acquisitions" / run_id
    if (run_root / "run.lock").exists() or (run_root / "run.lock").is_symlink():
        raise RollupError(f"Source run is locked and may still be changing: {run_id}")
    manifest_path = run_root / "acquire_manifest.json"
    summary_path = raw_root / "summary.json"
    discovery_summary_path = raw_root / "cvelist_discovery_summary.json"
    file_observations: dict[str, FileObservation] = {}
    manifest, file_observations["acquire_manifest"] = _read_json_observed(
        manifest_path, f"{run_id} acquisition manifest"
    )
    summary, file_observations["summary"] = _read_json_observed(
        summary_path, f"{run_id} acquisition summary"
    )
    discovery_summary, file_observations["discovery_summary"] = _read_json_observed(
        discovery_summary_path, f"{run_id} discovery summary"
    )

    if manifest.get("schema_version") != SOURCE_MANIFEST_SCHEMA_VERSION:
        raise RollupError(f"Unsupported acquisition manifest schema for {run_id}")
    if manifest.get("pipeline_schema_version") != SOURCE_PIPELINE_SCHEMA_VERSION:
        raise RollupError(f"Unsupported acquisition pipeline schema for {run_id}")
    if summary.get("schema_version") != SOURCE_SUMMARY_SCHEMA_VERSION:
        raise RollupError(f"Unsupported acquisition summary schema for {run_id}")
    if discovery_summary.get("schema_version") != DISCOVERY_SUMMARY_SCHEMA_VERSION:
        raise RollupError(f"Unsupported discovery summary schema for {run_id}")
    _validate_source_manifest_provenance(
        manifest,
        run_id=run_id,
        raw_root=raw_root,
        file_observations=file_observations,
    )
    _require_exact_keys(
        summary,
        {
            "schema_version",
            "status",
            "run_id",
            "created_at",
            "contract_fingerprint",
            "cvelist_snapshot_sha",
            "date_range",
            "discovery",
            "nvd",
            "git",
            "notes",
        },
        f"{run_id}.acquire_summary",
    )
    _parse_utc(summary["created_at"], f"{run_id}.summary.created_at")
    if not isinstance(summary["notes"], list) or any(
        not isinstance(note, str) for note in summary["notes"]
    ):
        raise RollupError(f"{run_id} summary notes must be a string array")
    _require_exact_keys(
        discovery_summary,
        {
            "schema_version",
            "cvelist_snapshot_sha",
            "date_range",
            "published_records",
            "records_with_supported_commit",
            "all_reference_count",
            "supported_commit_reference_count",
            "provider_reference_counts",
            "unsupported_reference_counts",
            "unique_git_tasks",
            "unique_repositories",
            "candidate_cve_ids",
            "discovery_jsonl_sha256",
            "git_tasks_jsonl_sha256",
        },
        f"{run_id}.discovery_summary",
    )
    contract = manifest.get("contract")
    if not isinstance(contract, Mapping):
        raise RollupError(f"{run_id} manifest has no contract")
    contract_fingerprint = _contract_fingerprint(contract)
    if (
        manifest.get("run_id") != run_id
        or summary.get("run_id") != run_id
        or manifest.get("contract_fingerprint") != contract_fingerprint
        or summary.get("contract_fingerprint") != contract_fingerprint
    ):
        raise RollupError(f"{run_id} manifest/summary identity mismatch")
    snapshot = manifest.get("cvelist_snapshot_sha")
    if not isinstance(snapshot, str) or not FULL_COMMIT_PATTERN.fullmatch(snapshot):
        raise RollupError(f"{run_id} has an invalid CVE List snapshot")
    date_range = contract.get("date_range")
    if not isinstance(date_range, Mapping) or set(date_range) != {"start", "end"}:
        raise RollupError(f"{run_id} contract has an invalid date range")
    start = _parse_utc(
        date_range["start"], f"{run_id}.date_range.start", date_only_ok=True
    )
    end = _parse_utc(
        date_range["end"], f"{run_id}.date_range.end", date_only_ok=True
    )
    if start >= end:
        raise RollupError(f"{run_id} has an empty/reversed date range")
    if (
        summary.get("cvelist_snapshot_sha") != snapshot
        or summary.get("date_range") != dict(date_range)
        or discovery_summary.get("cvelist_snapshot_sha") != snapshot
        or discovery_summary.get("date_range") != dict(date_range)
        or manifest.get("discovery") != discovery_summary
    ):
        raise RollupError(f"{run_id} snapshot/date/discovery provenance mismatch")
    summary_discovery = summary.get("discovery")
    if not isinstance(summary_discovery, Mapping):
        raise RollupError(f"{run_id} summary has no discovery payload")
    expected_summary_discovery = {
        key: value for key, value in discovery_summary.items() if key != "candidate_cve_ids"
    }
    if dict(summary_discovery) != expected_summary_discovery:
        raise RollupError(f"{run_id} summary discovery differs from frozen discovery")
    status_value = summary.get("status")
    if status_value not in TERMINAL_STATUSES:
        raise RollupError(f"Source run is not terminal: {run_id} status={status_value!r}")

    nvd_summary = summary.get("nvd")
    git_summary = summary.get("git")
    if not isinstance(nvd_summary, Mapping) or not isinstance(git_summary, Mapping):
        raise RollupError(f"{run_id} summary lacks NVD/Git sections")
    for field in ("retryable_batches", "unprocessed_batches"):
        if nvd_summary.get(field, 0) != 0:
            raise RollupError(f"{run_id} NVD is not terminal: {field}")
    for field in ("retryable_tasks", "unprocessed_tasks"):
        if git_summary.get(field, 0) != 0:
            raise RollupError(f"{run_id} Git is not terminal: {field}")
    if nvd_summary.get("limited") is not False or git_summary.get("limited") is not False:
        raise RollupError(f"{run_id} is a limited acquisition, not a full source")
    total_tasks = _require_nonnegative_int(git_summary.get("total_tasks"), "git.total_tasks")
    complete_tasks = _require_nonnegative_int(
        git_summary.get("complete_tasks"), "git.complete_tasks"
    )
    permanent_tasks = _require_nonnegative_int(
        git_summary.get("permanent_failure_tasks"), "git.permanent_failure_tasks"
    )
    if total_tasks != complete_tasks + permanent_tasks:
        raise RollupError(f"{run_id} terminal Git task accounting does not close")
    expected_status = "completed_with_gaps" if permanent_tasks else "completed"
    if status_value != expected_status:
        raise RollupError(f"{run_id} summary status does not match its permanent gaps")

    discovery_path, discovery_rows_count, discovery_hash = _verify_descriptor(
        {
            "path": "cvelist_discovery.jsonl",
            "rows": discovery_summary.get("published_records"),
            "sha256": discovery_summary.get("discovery_jsonl_sha256"),
        },
        raw_root=raw_root,
        expected_name="cvelist_discovery.jsonl",
        field=f"{run_id}.discovery_index",
    )
    tasks_path, task_rows_count, tasks_hash = _verify_descriptor(
        {
            "path": "git_tasks.jsonl",
            "rows": discovery_summary.get("unique_git_tasks"),
            "sha256": discovery_summary.get("git_tasks_jsonl_sha256"),
        },
        raw_root=raw_root,
        expected_name="git_tasks.jsonl",
        field=f"{run_id}.git_task_index",
    )
    nvd_descriptor = nvd_summary.get("record_index")
    evidence_descriptor = git_summary.get("evidence_index")
    github_summary = git_summary.get("github_short_sha")
    if not isinstance(github_summary, Mapping):
        raise RollupError(f"{run_id} Git summary lacks github_short_sha")
    github_descriptor = github_summary.get("resolution_index")
    nvd_path, nvd_rows_count, nvd_hash = _verify_descriptor(
        nvd_descriptor,
        raw_root=raw_root,
        expected_name="nvd_index.jsonl",
        field=f"{run_id}.nvd_index",
    )
    evidence_path, evidence_rows_count, evidence_hash = _verify_descriptor(
        evidence_descriptor,
        raw_root=raw_root,
        expected_name="git_evidence_index.jsonl",
        field=f"{run_id}.git_evidence_index",
    )
    github_path, github_rows_count, github_hash = _verify_descriptor(
        github_descriptor,
        raw_root=raw_root,
        expected_name="github_short_sha_index.jsonl",
        field=f"{run_id}.github_short_sha_index",
    )
    latest = manifest.get("latest_indexes")
    if not isinstance(latest, Mapping):
        raise RollupError(f"{run_id} manifest lacks latest_indexes")
    _require_exact_keys(
        latest,
        {"updated_at", "nvd", "git", "github_short_sha"},
        f"{run_id}.manifest.latest_indexes",
    )
    _parse_utc(latest["updated_at"], f"{run_id}.manifest.latest_indexes.updated_at")
    if (
        latest.get("nvd") != nvd_descriptor
        or latest.get("git") != evidence_descriptor
        or latest.get("github_short_sha") != github_descriptor
    ):
        raise RollupError(f"{run_id} latest indexes differ from its summary")

    observed_indexes = (
        ("discovery", discovery_path, discovery_rows_count, discovery_hash),
        ("Git task", tasks_path, task_rows_count, tasks_hash),
        ("NVD", nvd_path, nvd_rows_count, nvd_hash),
        ("evidence", evidence_path, evidence_rows_count, evidence_hash),
        ("GitHub", github_path, github_rows_count, github_hash),
    )
    index_rows: dict[str, tuple[dict[str, Any], ...]] = {}
    for field, path, expected, expected_hash in observed_indexes:
        rows, observation = _read_jsonl_observed(path, f"{run_id} {field} index")
        if len(rows) != expected:
            raise RollupError(f"{run_id} {field} index row count mismatch")
        if observation.sha256 != expected_hash:
            raise RollupError(f"{run_id} {field} index differs from its frozen hash")
        index_rows[field] = rows
        file_observations[f"index:{path.name}"] = observation
    discovery_rows = index_rows["discovery"]
    task_rows = index_rows["Git task"]
    nvd_rows = index_rows["NVD"]
    evidence_rows = index_rows["evidence"]
    github_rows = index_rows["GitHub"]

    discovery_records, discovery_supported, reference_rows = _validate_discovery(
        discovery_rows,
        discovery_summary,
        run_id=run_id,
        start=start,
        end=end,
        data_root=data_root,
        artifact_registry=artifact_registry,
    )
    tasks, associations = _validate_tasks(
        task_rows,
        discovery_records,
        discovery_supported,
        discovery_summary,
        run_id=run_id,
    )
    source_paths = AcquisitionPaths(data_root=data_root, run_id=run_id)
    expected_git_states = {
        task_id: source_paths.git_state(task_id) for task_id in sorted(tasks)
    }
    expected_github_states = {
        task_id: source_paths.github_resolution_state(task_id)
        for task_id, task in sorted(tasks.items())
        if task["provider"] == "github" and len(task["requested_commit"]) < 40
    }
    _sharded_state_inventory(
        source_paths.git_state_root,
        expected_git_states,
        f"{run_id} Git state directory",
    )
    _sharded_state_inventory(
        source_paths.github_resolution_state_root,
        expected_github_states,
        f"{run_id} GitHub resolution state directory",
    )
    candidate_id_order = list(discovery_summary["candidate_cve_ids"])
    candidate_ids = set(candidate_id_order)
    if nvd_summary.get("enabled") is not True:
        raise RollupError(f"{run_id} does not contain required NVD evidence")
    total_batches = _require_nonnegative_int(
        nvd_summary.get("total_batches"), f"{run_id}.nvd.total_batches"
    )
    if (
        nvd_summary.get("complete_batches") != total_batches
        or nvd_summary.get("retryable_batches") != 0
        or nvd_summary.get("unprocessed_batches") != 0
    ):
        raise RollupError(f"{run_id} NVD batch accounting does not close")
    _validate_nvd_rows(
        nvd_rows,
        candidate_ids,
        nvd_summary,
        run_id=run_id,
        data_root=data_root,
        artifact_registry=artifact_registry,
    )
    nvd_state_hashes = _validate_nvd_states(
        nvd_rows,
        candidate_id_order,
        nvd_summary,
        run_id=run_id,
        data_root=data_root,
        artifact_registry=artifact_registry,
        file_observations=file_observations,
    )
    (
        outcomes,
        evidence_manifest_digest,
        raw_evidence_manifest_digest,
        evidence_manifest_file_hashes,
    ) = _validate_evidence_rows(
        evidence_rows,
        tasks,
        associations,
        git_summary,
        run_id=run_id,
        snapshot=snapshot,
        data_root=data_root,
        artifact_registry=artifact_registry,
        file_observations=file_observations,
    )
    git_task_state_hashes: dict[str, str] = {}
    permanent_gaps = _validate_permanent_git_gaps(
        tasks,
        outcomes,
        git_summary,
        run_id=run_id,
        run_root=run_root,
        file_observations=file_observations,
        state_hashes=git_task_state_hashes,
    )
    complete_states, complete_state_hashes = _validate_complete_git_states(
        tasks,
        outcomes,
        run_id=run_id,
        snapshot=snapshot,
        data_root=data_root,
        file_observations=file_observations,
    )
    git_task_state_hashes.update(complete_state_hashes)
    github_resolution_state_hashes = _validate_github_rows(
        github_rows,
        tasks,
        github_summary,
        run_id=run_id,
        data_root=data_root,
        artifact_registry=artifact_registry,
        complete_states=complete_states,
        permanent_gaps=permanent_gaps,
        file_observations=file_observations,
    )
    if set(git_task_state_hashes) != set(tasks):
        raise RollupError(f"{run_id} Git state hash inventory is incomplete")

    semantic_identity = {
        "run_id": run_id,
        "status": status_value,
        "date_range": dict(date_range),
        "cvelist_snapshot_sha": snapshot,
        "pipeline_schema_version": manifest["pipeline_schema_version"],
        "implementation_fingerprint": manifest["implementation_fingerprint"],
        "contract_fingerprint": contract_fingerprint,
        "terminal_accounting": {
            "published_records": discovery_summary["published_records"],
            "records_with_supported_commit": discovery_summary[
                "records_with_supported_commit"
            ],
            "total_git_tasks": git_summary["total_tasks"],
            "complete_git_tasks": git_summary["complete_tasks"],
            "permanent_failure_git_tasks": git_summary["permanent_failure_tasks"],
            "cpp_git_tasks": git_summary["cpp_tasks"],
            "source_file_evidence_count": git_summary[
                "source_file_evidence_count"
            ],
            "evidence_manifest_count": git_summary["evidence_manifest_count"],
            "nvd_records_found": nvd_summary["records_found"],
            "nvd_records_missing": nvd_summary["records_missing"],
        },
        "indexes": {
            "discovery": {"rows": discovery_rows_count, "sha256": discovery_hash},
            "git_tasks": {"rows": task_rows_count, "sha256": tasks_hash},
            "nvd": {"rows": nvd_rows_count, "sha256": nvd_hash},
            "evidence": {"rows": evidence_rows_count, "sha256": evidence_hash},
            "github_short_sha": {"rows": github_rows_count, "sha256": github_hash},
        },
        "evidence_manifests_sha256": evidence_manifest_digest,
        "evidence_manifest_file_hashes": evidence_manifest_file_hashes,
        "terminal_state_hashes": {
            "nvd": nvd_state_hashes,
            "git": git_task_state_hashes,
            "github_short_sha": github_resolution_state_hashes,
        },
        "permanent_git_gaps": [
            {"task_id": task_id, "error": permanent_gaps[task_id]}
            for task_id in sorted(permanent_gaps)
        ],
    }
    identity = {
        "semantic_identity": semantic_identity,
        "semantic_identity_sha256": _fingerprint(semantic_identity),
        "validated_semantic_hashes": {
            "acquire_manifest_semantic_sha256": _fingerprint(
                _source_manifest_semantic_payload(manifest)
            ),
            "summary_semantic_sha256": _fingerprint(
                _source_summary_semantic_payload(summary)
            ),
            "discovery_summary_sha256": file_observations[
                "discovery_summary"
            ].sha256,
            "evidence_manifests_sha256": evidence_manifest_digest,
            "evidence_manifest_files_sha256": _fingerprint(
                evidence_manifest_file_hashes
            ),
        },
    }
    if raw_evidence_manifest_digest != evidence_manifest_digest:
        raise RollupError(f"{run_id} evidence manifest digests diverged")
    validation_guard = dict(file_observations)
    return SourceRun(
        run_id=run_id,
        run_root=run_root,
        raw_root=raw_root,
        manifest=manifest,
        summary=summary,
        discovery_rows=tuple(
            {
                key: row[key]
                for key in (
                    "cve_id",
                    "date_published",
                    "record_path",
                    "cve_record_artifact",
                )
            }
            for row in discovery_rows
        ),
        reference_rows=reference_rows,
        task_rows=task_rows,
        evidence_rows=evidence_rows,
        nvd_rows=nvd_rows,
        task_outcomes=outcomes,
        permanent_gaps=permanent_gaps,
        identity=identity,
        validation_guard=validation_guard,
    )


def _contracts_without_dates(source: SourceRun) -> dict[str, Any]:
    contract = deepcopy(source.manifest["contract"])
    contract.pop("date_range", None)
    return contract


def _validate_sources(
    sources: Sequence[SourceRun], start: datetime, end: datetime
) -> tuple[SourceRun, SourceRun]:
    if len(sources) != 2:
        raise RollupError("Exactly two --source-run values are required")
    if sources[0].run_id == sources[1].run_id:
        raise RollupError("Source run ids must be distinct")
    ordered = tuple(
        sorted(
            sources,
            key=lambda item: _parse_utc(
                item.start, item.start, date_only_ok=True
            ),
        )
    )
    first, second = ordered
    if _parse_utc(
        first.start, f"{first.run_id}.start", date_only_ok=True
    ) != start:
        raise RollupError("First source interval does not begin at --start")
    if _parse_utc(
        first.end, f"{first.run_id}.end", date_only_ok=True
    ) != _parse_utc(
        second.start, f"{second.run_id}.start", date_only_ok=True
    ):
        raise RollupError("Source intervals are not adjacent half-open intervals")
    if _parse_utc(
        second.end, f"{second.run_id}.end", date_only_ok=True
    ) != end:
        raise RollupError("Second source interval does not end at --end")
    if _contracts_without_dates(first) != _contracts_without_dates(second):
        raise RollupError("Source acquisition contracts differ outside date_range")
    if first.manifest["schema_version"] != second.manifest["schema_version"]:
        raise RollupError("Source acquisition manifest schemas differ")
    if first.manifest["pipeline_schema_version"] != second.manifest[
        "pipeline_schema_version"
    ]:
        raise RollupError("Source acquisition pipeline schemas differ")
    first_cves = {row["cve_id"] for row in first.discovery_rows}
    second_cves = {row["cve_id"] for row in second.discovery_rows}
    overlapping_cves = sorted(first_cves & second_cves)
    if overlapping_cves:
        raise RollupError(
            "A CVE appears in both adjacent source intervals: "
            + ", ".join(overlapping_cves[:10])
        )
    return first, second


def _revalidate_source_guard(source: SourceRun, *, data_root: Path) -> None:
    global_lock = data_root / "locks" / "diagvul.collection.acquire.lock"
    run_lock = source.run_root / "run.lock"
    if (
        global_lock.exists()
        or global_lock.is_symlink()
        or run_lock.exists()
        or run_lock.is_symlink()
    ):
        raise RollupError(f"Source lock appeared during rollup: {source.run_id}")
    tasks = {row["task_id"]: row for row in source.task_rows}
    source_paths = AcquisitionPaths(data_root=data_root, run_id=source.run_id)
    _nvd_state_inventory(
        source_paths,
        total_batches=source.summary["nvd"]["total_batches"],
    )
    _sharded_state_inventory(
        source_paths.git_state_root,
        {task_id: source_paths.git_state(task_id) for task_id in sorted(tasks)},
        f"{source.run_id} Git state directory",
    )
    _sharded_state_inventory(
        source_paths.github_resolution_state_root,
        {
            task_id: source_paths.github_resolution_state(task_id)
            for task_id, task in sorted(tasks.items())
            if task["provider"] == "github" and len(task["requested_commit"]) < 40
        },
        f"{source.run_id} GitHub resolution state directory",
    )
    for field, expected in sorted(source.validation_guard.items()):
        try:
            _revalidate_file_observation(
                expected, f"{source.run_id} source guard {field}"
            )
        except RollupError as exc:
            raise RollupError(
                f"Source provenance changed during rollup validation: "
                f"{source.run_id}:{field}"
            ) from exc


def _prepare_reconciliation_source(path: Path, snapshot: str) -> CVEListSource:
    if not path.is_absolute():
        raise RollupError("--reconciliation-path must be absolute")
    _require_real_directory(path, "--reconciliation-path")
    if not FULL_COMMIT_PATTERN.fullmatch(snapshot):
        raise RollupError("--reconciliation-snapshot must be a full lowercase Git SHA")
    source = CVEListSource(path)
    try:
        actual = source.prepare(refresh=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise RollupError(f"Unable to prepare reconciliation CVE List worktree: {path}") from exc
    if actual != snapshot:
        raise RollupError(
            f"Reconciliation worktree HEAD differs from requested snapshot: "
            f"{actual} != {snapshot}"
        )
    return source


def _reconcile_cves(
    sources: Sequence[SourceRun],
    *,
    source: CVEListSource,
    snapshot: str,
    start: datetime,
    end: datetime,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    historical: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for component in sources:
        for row in component.discovery_rows:
            historical[row["cve_id"]].append(
                {
                    "source_run_id": component.run_id,
                    "cvelist_snapshot_sha": component.snapshot,
                    "date_published": row["date_published"],
                    "record_path": row["record_path"],
                    "cve_record_artifact": row["cve_record_artifact"],
                }
            )
    for records in historical.values():
        records.sort(key=lambda item: item["source_run_id"])

    current: dict[str, dict[str, Any]] = {}
    try:
        for record in source.iter_published(start, end):
            cve_id = record["cve_id"]
            if cve_id in current:
                raise RollupError(f"Duplicate current PUBLISHED CVE: {cve_id}")
            current[cve_id] = {
                "state": "PUBLISHED",
                "date_published": record["date_published"],
                "record_path": record["record_path"],
            }
    except RollupError:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise RollupError("Unable to scan reconciliation PUBLISHED CVEs") from exc

    historical_ids = set(historical)
    current_ids = set(current)
    fresh_only = sorted(current_ids - historical_ids)
    if fresh_only:
        preview = ", ".join(fresh_only[:10])
        raise RollupError(
            f"Reconciliation found {len(fresh_only)} fresh-only PUBLISHED CVEs; "
            f"source partition is incomplete ({preview})"
        )
    superseded_ids = sorted(historical_ids - current_ids)
    rejected: dict[str, dict[str, Any]] = {}
    for cve_id in superseded_ids:
        record_paths = {item["record_path"] for item in historical[cve_id]}
        if len(record_paths) != 1:
            raise RollupError(
                f"Historical CVE has conflicting record paths during reconciliation: {cve_id}"
            )
        record_path = next(iter(record_paths))
        try:
            payload = source.read_snapshot_file(record_path)
            value = json.loads(payload.decode("utf-8", errors="strict"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, RuntimeError) as exc:
            raise RollupError(
                f"Unable to read historical CVE from reconciliation snapshot: {cve_id}"
            ) from exc
        if not isinstance(value, Mapping) or not isinstance(
            value.get("cveMetadata"), Mapping
        ):
            raise RollupError(f"Malformed reconciled CVE record: {cve_id}")
        metadata = value["cveMetadata"]
        if metadata.get("cveId") != cve_id:
            raise RollupError(f"Reconciled record id mismatch: {cve_id}")
        state_value = metadata.get("state")
        if not isinstance(state_value, str) or state_value.upper() != "REJECTED":
            raise RollupError(
                f"Historical CVE missing from current PUBLISHED set is not REJECTED: "
                f"{cve_id} state={state_value!r}"
            )
        containers = value.get("containers")
        cna = containers.get("cna") if isinstance(containers, Mapping) else None
        raw_reasons = cna.get("rejectedReasons") if isinstance(cna, Mapping) else None
        if not isinstance(raw_reasons, list) or not raw_reasons:
            raise RollupError(f"Reconciled REJECTED CVE has no rejectedReasons: {cve_id}")
        reasons: list[dict[str, str]] = []
        for index, reason in enumerate(raw_reasons, start=1):
            if not isinstance(reason, Mapping):
                raise RollupError(
                    f"Malformed rejectedReasons[{index}] for reconciled CVE: {cve_id}"
                )
            language = reason.get("lang")
            text = reason.get("value")
            if (
                not isinstance(language, str)
                or not language.strip()
                or not isinstance(text, str)
                or not text.strip()
            ):
                raise RollupError(
                    f"Malformed rejectedReasons[{index}] for reconciled CVE: {cve_id}"
                )
            reasons.append({"lang": language.strip(), "value": text.strip()})
        rejected[cve_id] = {
            "state": "REJECTED",
            "record_path": record_path,
            "record_sha256": f"sha256:{hashlib.sha256(payload).hexdigest()}",
            "rejected_reasons": reasons,
        }

    rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    for cve_id in sorted(historical):
        reconciliation = current.get(cve_id) or rejected[cve_id]
        disposition = (
            "eligible"
            if reconciliation["state"] == "PUBLISHED"
            else "superseded_rejected"
        )
        rows.append(
            {
                "schema_version": CVE_INDEX_SCHEMA_VERSION,
                "cve_id": cve_id,
                "state_at_acquisition": "PUBLISHED",
                "state_at_reconciliation": reconciliation["state"],
                "disposition": disposition,
                "annotation_eligible": disposition == "eligible",
                "reconciliation_snapshot_sha": snapshot,
                "reconciliation_record_path": reconciliation["record_path"],
                "current_date_published": reconciliation.get("date_published"),
                "sources": historical[cve_id],
            }
        )
        if disposition == "superseded_rejected":
            rejected_rows.append(
                {
                    "schema_version": SUPERSEDED_INDEX_SCHEMA_VERSION,
                    "cve_id": cve_id,
                    "state_at_acquisition": "PUBLISHED",
                    "state_at_reconciliation": "REJECTED",
                    "disposition": disposition,
                    "annotation_eligible": False,
                    "reconciliation_snapshot_sha": snapshot,
                    "reconciliation_record_path": reconciliation["record_path"],
                    "reconciliation_record_sha256": reconciliation["record_sha256"],
                    "rejected_reasons": reconciliation["rejected_reasons"],
                    "sources": historical[cve_id],
                }
            )
    audit = {
        "historical_union_count": len(historical_ids),
        "historical_overlap_count": sum(
            1 for records in historical.values() if len(records) > 1
        ),
        "current_published_count": len(current_ids),
        "fresh_only_count": 0,
        "fresh_only_cve_ids": [],
        "superseded_rejected_count": len(rejected),
        "superseded_rejected_cve_ids": sorted(rejected),
        "published_set_sha256": _fingerprint(sorted(current_ids)),
        "historical_set_sha256": _fingerprint(sorted(historical_ids)),
    }
    return rows, rejected_rows, audit


def _merge_references(
    sources: Sequence[SourceRun], dispositions: Mapping[str, str]
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for source in sources:
        for reference in source.reference_rows:
            key = (reference["cve_id"], reference["normalized_reference_url"])
            grouped[key].append(
                {
                    **reference,
                    "cvelist_snapshot_sha": source.snapshot,
                }
            )
    rows: list[dict[str, Any]] = []
    for cve_id, normalized_url in sorted(grouped):
        occurrences = sorted(
            grouped[(cve_id, normalized_url)],
            key=lambda item: item["source_run_id"],
        )
        core_fields = (
            "original_reference_url",
            "containers",
            "tags",
            "parse_status",
            "error_code",
            "error_context",
            "provider",
            "repository_url",
            "requested_commit",
        )
        core = {field: occurrences[0][field] for field in core_fields}
        if any(
            any(item[field] != core[field] for field in core_fields)
            for item in occurrences[1:]
        ):
            raise RollupError(
                f"All-reference provenance conflicts across sources: "
                f"{(cve_id, normalized_url)}"
            )
        rows.append(
            {
                "schema_version": REFERENCE_INDEX_SCHEMA_VERSION,
                "cve_id": cve_id,
                "normalized_reference_url": normalized_url,
                "cve_disposition": dispositions[cve_id],
                "annotation_eligible": dispositions[cve_id] == "eligible",
                **core,
                "sources": [
                    {
                        "source_run_id": item["source_run_id"],
                        "cvelist_snapshot_sha": item["cvelist_snapshot_sha"],
                    }
                    for item in occurrences
                ],
            }
        )
    expected_count = sum(len(source.reference_rows) for source in sources)
    if len(rows) != expected_count:
        raise RollupError(
            "All-reference union count differs from disjoint source discovery counts"
        )
    return rows


def _merge_tasks(
    sources: Sequence[SourceRun],
    dispositions: Mapping[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[str, list[tuple[SourceRun, Mapping[str, Any]]]] = defaultdict(list)
    for source in sources:
        for task in source.task_rows:
            grouped[task["task_id"]].append((source, task))
    rows: list[dict[str, Any]] = []
    overlap = 0
    complete = 0
    permanent = 0
    cpp = 0
    for task_id in sorted(grouped):
        occurrences = grouped[task_id]
        first_source, first_task = occurrences[0]
        core = {
            "provider": first_task["provider"],
            "repository_url": first_task["repo_url"],
            "requested_commit": first_task["requested_commit"],
        }
        statuses: list[str] = []
        outcome: Mapping[str, Any] | None = None
        gap: Mapping[str, Any] | None = None
        source_rows: list[dict[str, Any]] = []
        for source, task in occurrences:
            candidate_core = {
                "provider": task["provider"],
                "repository_url": task["repo_url"],
                "requested_commit": task["requested_commit"],
            }
            if candidate_core != core:
                raise RollupError(f"Overlapping task has conflicting core payload: {task_id}")
            candidate_outcome = source.task_outcomes.get(task_id)
            status_value = "complete" if candidate_outcome is not None else "permanent_failure"
            statuses.append(status_value)
            if candidate_outcome is not None:
                if outcome is None:
                    outcome = candidate_outcome
                elif dict(candidate_outcome) != dict(outcome):
                    raise RollupError(
                        f"Overlapping task has conflicting immutable evidence: {task_id}"
                    )
                candidate_gap = None
            else:
                candidate_gap = source.permanent_gaps.get(task_id)
                if candidate_gap is None:
                    raise RollupError(
                        f"Permanent task has no coverage-gap provenance: {source.run_id}:{task_id}"
                    )
                if gap is None:
                    gap = candidate_gap
                elif dict(candidate_gap) != dict(gap):
                    raise RollupError(
                        f"Overlapping task has conflicting coverage gaps: {task_id}"
                    )
            source_rows.append(
                {
                    "source_run_id": source.run_id,
                    "cvelist_snapshot_sha": source.snapshot,
                    "status": status_value,
                    "coverage_gap": candidate_gap,
                    "associations": [
                        {
                            **association,
                            "cve_disposition": dispositions[association["cve_id"]],
                            "annotation_eligible": (
                                dispositions[association["cve_id"]] == "eligible"
                            ),
                        }
                        for association in task["associations"]
                    ],
                }
            )
        if len(occurrences) > 1:
            overlap += 1
            if len(set(statuses)) != 1:
                raise RollupError(f"Overlapping task terminal statuses conflict: {task_id}")
        status_value = statuses[0]
        if status_value == "complete":
            complete += 1
            cpp += int(bool(outcome and outcome["has_cpp_change"]))
        else:
            permanent += 1
        source_rows.sort(key=lambda item: item["source_run_id"])
        annotation_eligible = bool(
            status_value == "complete"
            and outcome is not None
            and outcome["has_cpp_change"]
            and any(
                association["annotation_eligible"]
                for source_row in source_rows
                for association in source_row["associations"]
            )
        )
        rows.append(
            {
                "schema_version": GIT_TASK_INDEX_SCHEMA_VERSION,
                "task_id": task_id,
                **core,
                "status": status_value,
                "resolved_commit": None if outcome is None else outcome["resolved_commit"],
                "annotation_eligible": annotation_eligible,
                "annotation_canonical_task_key": (
                    None
                    if not annotation_eligible or outcome is None
                    else _annotation_candidate_key(
                        core["repository_url"], outcome["resolved_commit"]
                    )
                ),
                "has_cpp_change": False if outcome is None else outcome["has_cpp_change"],
                "source_file_evidence_count": (
                    0 if outcome is None else outcome["source_file_evidence_count"]
                ),
                "coverage_gap": gap,
                "sources": source_rows,
            }
        )
    canonical_candidates = {
        row["annotation_canonical_task_key"]
        for row in rows
        if row["annotation_canonical_task_key"] is not None
    }
    annotation_eligible_tasks = sum(row["annotation_eligible"] for row in rows)
    return rows, {
        "unique_git_tasks": len(rows),
        "overlapping_git_tasks": overlap,
        "consistent_overlapping_git_tasks": overlap,
        "complete_git_tasks": complete,
        "permanent_failure_git_tasks": permanent,
        "cpp_git_tasks": cpp,
        "annotation_eligible_git_tasks": annotation_eligible_tasks,
        "annotation_canonical_git_candidates": len(canonical_candidates),
        "git_task_aliases_for_annotation": annotation_eligible_tasks
        - len(canonical_candidates),
    }


def _merge_supported_associations(
    sources: Sequence[SourceRun], dispositions: Mapping[str, str]
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for source in sources:
        for task in source.task_rows:
            for association in task["associations"]:
                normalized_url = _normalize_reference_url(association["original_url"])
                key = (task["task_id"], association["cve_id"], normalized_url)
                grouped[key].append(
                    {
                        "source_run_id": source.run_id,
                        "cvelist_snapshot_sha": source.snapshot,
                        "reference_url": association["original_url"],
                        "date_published": association["date_published"],
                        "record_path": association["record_path"],
                        "cve_record_artifact": association["cve_record_artifact"],
                        "provider": association["provider"],
                        "repository_url": association["repo_url"],
                        "requested_commit": association["commit"],
                        "containers": association["containers"],
                        "tags": association["tags"],
                    }
                )
    rows: list[dict[str, Any]] = []
    for task_id, cve_id, normalized_url in sorted(grouped):
        source_rows = sorted(grouped[(task_id, cve_id, normalized_url)], key=lambda row: row["source_run_id"])
        core = {
            key: source_rows[0][key]
            for key in ("provider", "repository_url", "requested_commit")
        }
        for item in source_rows[1:]:
            if any(item[key] != value for key, value in core.items()):
                raise RollupError(
                    f"Supported association conflicts across sources: {(task_id, cve_id, normalized_url)}"
                )
        rows.append(
            {
                "schema_version": SUPPORTED_INDEX_SCHEMA_VERSION,
                "task_id": task_id,
                "cve_id": cve_id,
                "normalized_reference_url": normalized_url,
                "cve_disposition": dispositions[cve_id],
                "annotation_eligible": dispositions[cve_id] == "eligible",
                **core,
                "sources": source_rows,
            }
        )
    return rows


def _merge_evidence_associations(
    sources: Sequence[SourceRun], dispositions: Mapping[str, str]
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for source in sources:
        for row in source.evidence_rows:
            normalized_url = _normalize_reference_url(row["reference_url"])
            key = (row["task_id"], row["cve_id"], normalized_url)
            grouped[key].append(
                {
                    "source_run_id": source.run_id,
                    "cvelist_snapshot_sha": source.snapshot,
                    "evidence_id": row["evidence_id"],
                    "reference_url": row["reference_url"],
                    "provider": row["provider"],
                    "repository_url": row["repository_url"],
                    "requested_commit": row["requested_commit"],
                    "resolved_commit": row["resolved_commit"],
                    "has_cpp_change": row["has_cpp_change"],
                    "source_file_evidence_count": row["source_file_evidence_count"],
                }
            )
    rows: list[dict[str, Any]] = []
    for task_id, cve_id, normalized_url in sorted(grouped):
        source_rows = sorted(grouped[(task_id, cve_id, normalized_url)], key=lambda row: row["source_run_id"])
        core = {
            key: source_rows[0][key]
            for key in (
                "provider",
                "repository_url",
                "requested_commit",
                "resolved_commit",
                "has_cpp_change",
                "source_file_evidence_count",
            )
        }
        for item in source_rows[1:]:
            if any(item[key] != value for key, value in core.items()):
                raise RollupError(
                    f"Evidence association conflicts across sources: {(task_id, cve_id, normalized_url)}"
                )
        rows.append(
            {
                "schema_version": EVIDENCE_INDEX_SCHEMA_VERSION,
                "task_id": task_id,
                "cve_id": cve_id,
                "normalized_reference_url": normalized_url,
                "cve_disposition": dispositions[cve_id],
                "annotation_eligible": dispositions[cve_id] == "eligible",
                **core,
                "sources": source_rows,
            }
        )
    return rows


def _source_file_sort_key(key: tuple[str, str | None, str, str | None, str | None]) -> tuple[str, str, str, str, str]:
    return tuple("" if item is None else item for item in key)  # type: ignore[return-value]


def _merge_source_files(
    sources: Sequence[SourceRun], dispositions: Mapping[str, str]
) -> list[dict[str, Any]]:
    grouped: dict[
        tuple[str, str | None, str, str | None, str | None],
        dict[str, Any],
    ] = {}
    for source in sources:
        for evidence_row in source.evidence_rows:
            evidence_id = evidence_row["evidence_id"]
            outcome = source.task_outcomes[evidence_row["task_id"]]
            for source_file in outcome["source_files"]:
                key = (
                    evidence_row["task_id"],
                    source_file["parent"],
                    source_file["status"],
                    source_file["old_path"],
                    source_file["new_path"],
                )
                holder = grouped.setdefault(
                    key,
                    {
                        "source_file": source_file,
                        "sources": {},
                    },
                )
                if holder["source_file"] != source_file:
                    raise RollupError(f"Source-file evidence conflicts for stable key: {key}")
                source_key = (source.run_id, evidence_id, evidence_row["cve_id"])
                holder["sources"][source_key] = {
                    "source_run_id": source.run_id,
                    "evidence_id": evidence_id,
                    "cve_id": evidence_row["cve_id"],
                    "cve_disposition": dispositions[evidence_row["cve_id"]],
                    "annotation_eligible": (
                        dispositions[evidence_row["cve_id"]] == "eligible"
                    ),
                }
    rows: list[dict[str, Any]] = []
    for key in sorted(grouped, key=_source_file_sort_key):
        task_id, parent, status_value, old_path, new_path = key
        holder = grouped[key]
        rows.append(
            {
                "schema_version": SOURCE_FILE_INDEX_SCHEMA_VERSION,
                "task_id": task_id,
                "parent": parent,
                "status": status_value,
                "old_path": old_path,
                "new_path": new_path,
                "language": holder["source_file"]["language"],
                "old_blob": holder["source_file"]["old_blob"],
                "new_blob": holder["source_file"]["new_blob"],
                "sources": [
                    holder["sources"][source_key]
                    for source_key in sorted(holder["sources"])
                ],
            }
        )
    return rows


def _merge_nvd(sources: Sequence[SourceRun]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for source in sources:
        for row in source.nvd_rows:
            grouped[row["cve_id"]].append(
                {
                    "source_run_id": source.run_id,
                    "cvelist_snapshot_sha": source.snapshot,
                    "batch_index": row["batch_index"],
                    "record_artifact": row["record_artifact"],
                    "response_artifact": row["response_artifact"],
                }
            )
    return [
        {
            "schema_version": NVD_INDEX_SCHEMA_VERSION,
            "cve_id": cve_id,
            "sources": sorted(grouped[cve_id], key=lambda row: row["source_run_id"]),
        }
        for cve_id in sorted(grouped)
    ]


def _write_bytes(path: Path, payload: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _pretty_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8") + b"\n"


def _write_json(path: Path, value: Any) -> None:
    _write_bytes(path, _pretty_json_bytes(value))


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    count = 0
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    dict(row),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
            )
            handle.write("\n")
            count += 1
        handle.flush()
        os.fsync(handle.fileno())
    return count


def _fsync_directory(path: Path) -> None:
    if os.name != "posix":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _expected_json_descriptor(name: str, value: Any) -> dict[str, Any]:
    payload = _pretty_json_bytes(value)
    return {
        "path": name,
        "sha256": f"sha256:{hashlib.sha256(payload).hexdigest()}",
        "bytes": len(payload),
    }


def _expected_jsonl_descriptor(
    name: str, rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    for row in rows:
        payload = _canonical_json_bytes(dict(row))
        digest.update(payload)
        size += len(payload)
    return {
        "path": name,
        "sha256": f"sha256:{digest.hexdigest()}",
        "bytes": size,
        "rows": len(rows),
    }


def _verify_existing(
    target: Path,
    identity_sha256: str,
    identity_inputs: Mapping[str, Any],
    expected_artifacts: Mapping[str, Mapping[str, Any]],
) -> None:
    try:
        metadata = target.lstat()
    except FileNotFoundError as exc:
        raise RollupError(f"Existing rollup target disappeared: {target}") from exc
    if not stat.S_ISDIR(metadata.st_mode):
        raise RollupError(f"Existing rollup target must be a real directory: {target}")
    manifest = _read_json(target / "manifest.json", "existing rollup manifest")
    _require_exact_keys(
        manifest,
        {
            "schema_version",
            "collection_id",
            "identity_sha256",
            "identity_inputs",
            "kind",
            "raw_acquisition_fabricated",
            "artifacts",
        },
        "existing rollup manifest",
    )
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise RollupError(f"Existing rollup has an unsupported manifest: {target}")
    if (
        manifest.get("identity_sha256") != identity_sha256
        or manifest.get("identity_inputs") != dict(identity_inputs)
        or _fingerprint(manifest["identity_inputs"]) != identity_sha256
    ):
        raise FileExistsError(
            f"Rollup target already exists with a different identity: {target}"
        )
    if (
        manifest["kind"] != "derived_acquisition_view"
        or manifest["raw_acquisition_fabricated"] is not False
        or manifest["collection_id"] != identity_inputs["collection_id"]
    ):
        raise RollupError(f"Existing rollup has invalid derived-view semantics: {target}")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise RollupError(f"Existing rollup manifest lacks artifacts: {target}")
    required_artifacts = {*INDEX_FILENAMES, "summary.json", "audit.json"}
    if set(artifacts) != required_artifacts:
        raise RollupError(
            f"Existing rollup artifact manifest differs: "
            f"missing={sorted(required_artifacts - set(artifacts))}, "
            f"extra={sorted(set(artifacts) - required_artifacts)}"
        )
    if dict(artifacts) != {
        name: dict(expected_artifacts[name]) for name in sorted(expected_artifacts)
    }:
        raise RollupError(
            "Existing rollup artifacts differ from the newly derived canonical content"
        )
    expected_names = {"manifest.json", *artifacts.keys()}
    actual_names = {path.name for path in target.iterdir()}
    if actual_names != expected_names:
        raise RollupError(
            f"Existing rollup file set differs: missing={sorted(expected_names - actual_names)}, "
            f"extra={sorted(actual_names - expected_names)}"
        )
    rows_by_name: dict[str, tuple[dict[str, Any], ...]] = {}
    for name, descriptor in artifacts.items():
        if not isinstance(descriptor, Mapping) or descriptor.get("path") != name:
            raise RollupError(f"Invalid existing artifact descriptor: {name}")
        expected_descriptor_keys = (
            {"path", "sha256", "bytes", "rows"}
            if name.endswith(".jsonl")
            else {"path", "sha256", "bytes"}
        )
        _require_exact_keys(descriptor, expected_descriptor_keys, f"artifact {name}")
        path = target / name
        _require_regular_file(path, f"existing artifact {name}")
        if _sha256_file(path) != descriptor.get("sha256"):
            raise RollupError(f"Existing rollup artifact hash mismatch: {path}")
        if path.stat().st_size != descriptor.get("bytes"):
            raise RollupError(f"Existing rollup artifact size mismatch: {path}")
        if name.endswith(".jsonl"):
            rows = _read_jsonl(path, f"existing artifact {name}")
            if len(rows) != descriptor.get("rows"):
                raise RollupError(f"Existing rollup row count mismatch: {path}")
            rows_by_name[name] = rows

    schema_by_name = {
        "cve_index.jsonl": CVE_INDEX_SCHEMA_VERSION,
        "reference_index.jsonl": REFERENCE_INDEX_SCHEMA_VERSION,
        "superseded_rejected_index.jsonl": SUPERSEDED_INDEX_SCHEMA_VERSION,
        "git_task_index.jsonl": GIT_TASK_INDEX_SCHEMA_VERSION,
        "supported_association_index.jsonl": SUPPORTED_INDEX_SCHEMA_VERSION,
        "evidence_association_index.jsonl": EVIDENCE_INDEX_SCHEMA_VERSION,
        "source_file_index.jsonl": SOURCE_FILE_INDEX_SCHEMA_VERSION,
        "nvd_index.jsonl": NVD_INDEX_SCHEMA_VERSION,
    }
    key_by_name: dict[str, Callable[[Mapping[str, Any]], Any]] = {
        "cve_index.jsonl": lambda row: row.get("cve_id"),
        "reference_index.jsonl": lambda row: (
            row.get("cve_id"),
            row.get("normalized_reference_url"),
        ),
        "superseded_rejected_index.jsonl": lambda row: row.get("cve_id"),
        "git_task_index.jsonl": lambda row: row.get("task_id"),
        "supported_association_index.jsonl": lambda row: (
            row.get("task_id"),
            row.get("cve_id"),
            row.get("normalized_reference_url"),
        ),
        "evidence_association_index.jsonl": lambda row: (
            row.get("task_id"),
            row.get("cve_id"),
            row.get("normalized_reference_url"),
        ),
        "source_file_index.jsonl": lambda row: _source_file_sort_key(
            (
                row.get("task_id"),
                row.get("parent"),
                row.get("status"),
                row.get("old_path"),
                row.get("new_path"),
            )
        ),
        "nvd_index.jsonl": lambda row: row.get("cve_id"),
    }
    for name, schema in schema_by_name.items():
        rows = rows_by_name.get(name)
        if rows is None:
            raise RollupError(f"Existing rollup is missing required index: {name}")
        if any(row.get("schema_version") != schema for row in rows):
            raise RollupError(f"Existing rollup index has an invalid schema: {name}")
        keys = [key_by_name[name](row) for row in rows]
        if keys != sorted(keys) or len(keys) != len(set(keys)):
            raise RollupError(f"Existing rollup index is not sorted/unique: {name}")
    summary = _read_json(target / "summary.json", "existing rollup summary")
    audit = _read_json(target / "audit.json", "existing rollup audit")
    if (
        summary.get("schema_version") != SUMMARY_SCHEMA_VERSION
        or audit.get("schema_version") != AUDIT_SCHEMA_VERSION
        or summary.get("collection_id") != manifest["collection_id"]
        or audit.get("collection_id") != manifest["collection_id"]
        or summary.get("identity_sha256") != identity_sha256
        or audit.get("identity_sha256") != identity_sha256
    ):
        raise RollupError("Existing rollup summary/audit identity mismatch")


def build_rollup(
    *,
    data_root: Path,
    collection_id: str,
    start: datetime,
    end: datetime,
    reconciliation_snapshot: str,
    reconciliation_path: Path,
    source_run_ids: Sequence[str],
    expectation_manifest: Path,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Validate two acquisitions and publish one immutable logical view."""

    reporter = progress or (lambda _message: None)
    if not data_root.is_absolute():
        raise RollupError("--data-root must be absolute")
    _require_no_symlink_components(data_root, "--data-root")
    data_root = data_root.resolve()
    if not RUN_ID_PATTERN.fullmatch(collection_id):
        raise RollupError(f"Invalid collection id: {collection_id!r}")
    if (
        start.tzinfo is None
        or end.tzinfo is None
        or start.utcoffset() != timedelta(0)
        or end.utcoffset() != timedelta(0)
    ):
        raise RollupError("Rollup start/end must be expressed in UTC")
    start = start.astimezone(timezone.utc)
    end = end.astimezone(timezone.utc)
    if start >= end:
        raise RollupError("--start must precede --end")
    if not expectation_manifest.is_absolute():
        raise RollupError("Rollup expectation manifest path must be absolute")
    expectation, expectation_observation = _load_expectation_manifest(
        expectation_manifest
    )
    expectation_sha256 = expectation_observation.sha256
    expected_superseded = tuple(expectation["expected_superseded_cve_ids"])
    expected_range = expectation["date_range"]
    if (
        collection_id != expectation["collection_id"]
        or {"start": _utc_text(start), "end": _utc_text(end)} != expected_range
        or reconciliation_snapshot
        != expectation["reconciliation_snapshot_sha"]
        or list(source_run_ids) != expectation["source_run_ids"]
    ):
        raise RollupError(
            "CLI/build inputs differ from the version-controlled rollup expectation manifest"
        )
    global_lock = data_root / "locks" / "diagvul.collection.acquire.lock"
    if global_lock.exists() or global_lock.is_symlink():
        raise RollupError(
            "Global acquisition lock exists; wait until all source acquisitions are quiescent"
        )

    artifact_registry: dict[str, ArtifactObservation] = {}
    reporter("validating terminal source acquisitions")
    loaded = [
        _load_source_run(
            data_root,
            run_id,
            artifact_registry=artifact_registry,
        )
        for run_id in source_run_ids
    ]
    sources = _validate_sources(loaded, start, end)
    if collection_id in {source.run_id for source in sources}:
        raise RollupError("Collection id must not reuse a raw source run id")

    reporter("scanning fixed reconciliation CVE List snapshot")
    if not reconciliation_path.is_absolute():
        raise RollupError("--reconciliation-path must be absolute")
    _require_real_directory(reconciliation_path, "--reconciliation-path")
    reconciliation_source = _prepare_reconciliation_source(
        reconciliation_path.resolve(), reconciliation_snapshot
    )
    cve_rows, rejected_rows, reconciliation_audit = _reconcile_cves(
        sources,
        source=reconciliation_source,
        snapshot=reconciliation_snapshot,
        start=start,
        end=end,
    )
    actual_superseded = tuple(
        reconciliation_audit["superseded_rejected_cve_ids"]
    )
    if actual_superseded != expected_superseded:
        raise RollupError(
            "Reconciled superseded CVE set differs from the explicit production gate: "
            f"expected={list(expected_superseded)!r}, actual={list(actual_superseded)!r}"
        )
    reporter("merging stable logical keys")
    dispositions = {row["cve_id"]: row["disposition"] for row in cve_rows}
    reference_rows = _merge_references(sources, dispositions)
    task_rows, task_audit = _merge_tasks(sources, dispositions)
    supported_rows = _merge_supported_associations(sources, dispositions)
    evidence_rows = _merge_evidence_associations(sources, dispositions)
    source_file_rows = _merge_source_files(sources, dispositions)
    nvd_rows = _merge_nvd(sources)

    source_file_count_from_tasks = sum(
        row["source_file_evidence_count"]
        for row in task_rows
        if row["status"] == "complete"
    )
    if source_file_count_from_tasks != len(source_file_rows):
        raise RollupError(
            "Stable source-file index count differs from deduplicated task evidence"
        )
    if len(evidence_rows) > len(supported_rows):
        raise RollupError("Evidence associations exceed supported associations")
    for source in sources:
        _revalidate_source_guard(source, data_root=data_root)
    _revalidate_artifact_guard(artifact_registry)
    _revalidate_file_observation(
        expectation_observation, "rollup expectation manifest"
    )

    identity_inputs = {
        "schema_version": ROLLUP_SCHEMA_VERSION,
        "expectation_manifest": {
            "sha256": expectation_sha256,
            "content": expectation,
        },
        "collection_id": collection_id,
        "date_range": {"start": _utc_text(start), "end": _utc_text(end)},
        "reconciliation": {
            "cvelist_snapshot_sha": reconciliation_snapshot,
            "historical_set_sha256": reconciliation_audit["historical_set_sha256"],
            "published_set_sha256": reconciliation_audit["published_set_sha256"],
            "superseded_rejected_cve_ids": reconciliation_audit[
                "superseded_rejected_cve_ids"
            ],
            "expected_superseded_cve_ids": list(expected_superseded),
        },
        "sources": [source.identity for source in sources],
    }
    identity_sha256 = _fingerprint(identity_inputs)
    index_values = {
        "cve_index.jsonl": cve_rows,
        "reference_index.jsonl": reference_rows,
        "superseded_rejected_index.jsonl": rejected_rows,
        "git_task_index.jsonl": task_rows,
        "supported_association_index.jsonl": supported_rows,
        "evidence_association_index.jsonl": evidence_rows,
        "source_file_index.jsonl": source_file_rows,
        "nvd_index.jsonl": nvd_rows,
    }
    overall_status = (
        "completed_with_gaps"
        if any(source.summary["status"] == "completed_with_gaps" for source in sources)
        else "completed"
    )
    summary = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "status": overall_status,
        "collection_id": collection_id,
        "identity_sha256": identity_sha256,
        "date_range": {"start": _utc_text(start), "end": _utc_text(end)},
        "source_run_ids": [source.run_id for source in sources],
        "reconciliation_snapshot_sha": reconciliation_snapshot,
        "counts": {
            "historical_cves": len(cve_rows),
            "current_published_cves": reconciliation_audit[
                "current_published_count"
            ],
            "superseded_rejected_cves": reconciliation_audit[
                "superseded_rejected_count"
            ],
            "all_references": len(reference_rows),
            "supported_references": sum(
                row["parse_status"] == "supported" for row in reference_rows
            ),
            "unsupported_references": sum(
                row["parse_status"] == "unsupported" for row in reference_rows
            ),
            "eligible_references": sum(
                row["annotation_eligible"] for row in reference_rows
            ),
            **task_audit,
            "supported_associations": len(supported_rows),
            "eligible_supported_associations": sum(
                row["annotation_eligible"] for row in supported_rows
            ),
            "superseded_rejected_supported_associations": sum(
                not row["annotation_eligible"] for row in supported_rows
            ),
            "evidence_associations": len(evidence_rows),
            "eligible_evidence_associations": sum(
                row["annotation_eligible"] for row in evidence_rows
            ),
            "superseded_rejected_evidence_associations": sum(
                not row["annotation_eligible"] for row in evidence_rows
            ),
            "source_files": len(source_file_rows),
            "nvd_records": len(nvd_rows),
        },
        "notes": [
            "Derived logical view only; source raw acquisitions remain immutable.",
            "Original evidence_id and source_run_id provenance is retained in indexes.",
            "REJECTED reconciliations remain historical provenance and are excluded from annotation eligibility.",
            "Permanent failures remain coverage gaps, not negative samples.",
            "Acquisition task counts retain requested-SHA provenance; annotation_canonical_task_key groups short/full aliases by repository and resolved commit.",
        ],
    }
    audit = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "collection_id": collection_id,
        "identity_sha256": identity_sha256,
        "assertions": {
            "source_runs_terminal": True,
            "source_and_global_locks_absent": True,
            "source_intervals_adjacent": True,
            "contracts_equal_except_date_range": True,
            "source_manifests_summaries_indexes_verified": True,
            "stable_keys_unique_and_sorted": True,
            "overlapping_tasks_consistent": True,
            "reconciliation_fresh_only_empty": True,
            "historical_minus_current_published_all_rejected": True,
            "explicit_superseded_cve_set_matched": True,
            "raw_sources_unmodified": True,
        },
        "reconciliation": reconciliation_audit,
        "tasks": task_audit,
        "cas": {
            "reachable_unique_artifact_ids_rehashed": len(artifact_registry),
            "all_reachable_artifacts_verified_for_schema_existence_size_and_sha256": True,
        },
        "source_identities": [source.identity for source in sources],
    }
    expected_artifacts: dict[str, dict[str, Any]] = {
        name: _expected_jsonl_descriptor(name, index_values[name])
        for name in INDEX_FILENAMES
    }
    expected_artifacts["summary.json"] = _expected_json_descriptor(
        "summary.json", summary
    )
    expected_artifacts["audit.json"] = _expected_json_descriptor("audit.json", audit)
    expected_artifacts = dict(sorted(expected_artifacts.items()))
    processed_root = data_root / "processed"
    processed_root.mkdir(parents=True, exist_ok=True)
    _require_real_directory(processed_root, "processed rollup root")
    target = processed_root / collection_id
    if target.exists() or target.is_symlink():
        _verify_existing(
            target,
            identity_sha256,
            identity_inputs,
            expected_artifacts,
        )
        for source in sources:
            _revalidate_source_guard(source, data_root=data_root)
        _revalidate_artifact_guard(artifact_registry)
        _revalidate_file_observation(
            expectation_observation, "rollup expectation manifest"
        )
        reporter(f"verified existing identical rollup: {target}")
        return target

    staging = processed_root / f".{collection_id}.{uuid.uuid4().hex}.staging"
    staging.mkdir(mode=0o755)
    try:
        for name in INDEX_FILENAMES:
            rows = index_values[name]
            path = staging / name
            written = _write_jsonl(path, rows)
            if written != len(rows):
                raise RollupError(f"Short write for derived index: {name}")
        summary_path = staging / "summary.json"
        _write_json(summary_path, summary)
        audit_path = staging / "audit.json"
        _write_json(audit_path, audit)

        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "collection_id": collection_id,
            "identity_sha256": identity_sha256,
            "identity_inputs": identity_inputs,
            "kind": "derived_acquisition_view",
            "raw_acquisition_fabricated": False,
            "artifacts": expected_artifacts,
        }
        _write_json(staging / "manifest.json", manifest)
        _fsync_directory(staging)
        for source in sources:
            _revalidate_source_guard(source, data_root=data_root)
        _revalidate_artifact_guard(artifact_registry)
        _revalidate_file_observation(
            expectation_observation, "rollup expectation manifest"
        )
        try:
            os.rename(staging, target)
        except OSError:
            if not target.exists():
                raise
            _verify_existing(
                target,
                identity_sha256,
                identity_inputs,
                expected_artifacts,
            )
        _fsync_directory(processed_root)
    finally:
        if staging.exists():
            shutil.rmtree(staging)

    # Newly written artifacts already use the canonical serializers above.
    # Full byte verification is reserved for reusing an existing target.
    reporter(f"published rollup: {target}")
    return target


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diagvul collect rollup",
        description=(
            "Build an immutable logical CVE acquisition view from exactly two "
            "adjacent terminal source runs."
        )
    )
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--expectation-manifest", required=True, type=Path,
                        help="Reviewed expected counts and source-run contract JSON")
    parser.add_argument("--collection-id", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--reconciliation-snapshot", required=True)
    parser.add_argument("--reconciliation-path", required=True, type=Path)
    parser.add_argument(
        "--source-run",
        required=True,
        action="append",
        dest="source_runs",
        help="Immutable terminal source run id; pass exactly twice.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        target = build_rollup(
            data_root=args.data_root,
            collection_id=args.collection_id,
            start=_parse_utc(args.start, "--start", date_only_ok=True),
            end=_parse_utc(args.end, "--end", date_only_ok=True),
            reconciliation_snapshot=args.reconciliation_snapshot,
            reconciliation_path=args.reconciliation_path,
            source_run_ids=args.source_runs,
            expectation_manifest=args.expectation_manifest,
            progress=lambda message: print(message, file=sys.stderr, flush=True),
        )
    except (FileExistsError, RollupError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
