"""Fail-closed, offline quality audit for one terminal CVE acquisition.

The audit reads the immutable Git evidence index, manifests, and CAS objects.
It does not read per-task state and refuses to run while the acquisition lock
exists or while the acquisition summary is non-terminal.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tempfile
from typing import Any, Hashable, Iterable, Mapping, Sequence


from diagvul.collection.acquire import (
    ACQUIRE_PIPELINE_SCHEMA_VERSION,
    ACQUIRE_RUN_SCHEMA_VERSION,
    AcquisitionPaths,
    GIT_EVIDENCE_INDEX_SCHEMA_VERSION,
)
from diagvul.collection.evidence import (
    EvidenceError,
    EvidenceManifest,
    EvidenceStore,
)


AUDIT_SCHEMA_VERSION = "diagvul.cve_acquisition_quality_audit.v1"
SUMMARY_SCHEMA_VERSION = "cvedata_collect.acquire_summary.v1"
PATH_HEURISTIC_VERSION = "diagvul.cve_acquisition_path_heuristic.v1"
TERMINAL_STATUSES = frozenset({"completed", "completed_with_gaps"})
PROVIDERS = frozenset({"github", "gitlab", "kernel"})
BASE_FILE_STATUSES = ("A", "M", "D", "R", "C")
INDEX_KEYS = frozenset(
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
    }
)

SOURCE_SIZE_THRESHOLDS = (100_000, 500_000, 1_000_000, 2_000_000, 5_000_000)
SOURCE_COUNT_THRESHOLDS = (1, 5, 10, 20, 50, 100)
PATCH_SIZE_THRESHOLDS = (100_000, 500_000, 1_000_000, 5_000_000)
CHANGED_LINE_THRESHOLDS = (100, 500, 1_000, 5_000, 10_000)

_BARE_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SHA256_DESCRIPTOR = re.compile(r"^sha256:[0-9a-f]{64}$")
_REQUESTED_COMMIT = re.compile(r"^(?:[0-9a-f]{7,40}|[0-9a-f]{64})$")
_RESOLVED_COMMIT = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
_CVE_ID = re.compile(r"^CVE-\d{4}-\d{4,}$")

_DOC_COMPONENTS = frozenset({"doc", "docs", "documentation", "ghidradocs"})
_TEST_COMPONENTS = frozenset(
    {
        "test",
        "tests",
        "testing",
        "testdata",
        "test-data",
        "unittest",
        "unittests",
        "unit-test",
        "unit-tests",
    }
)
_DEMO_COMPONENTS = frozenset(
    {
        "demo",
        "demos",
        "example",
        "examples",
        "sample",
        "samples",
        "tutorial",
        "tutorials",
        "bench",
        "benchmark",
        "benchmarks",
        "fuzz",
        "fuzzer",
        "fuzzers",
        "fuzzing",
    }
)
_VENDOR_COMPONENTS = frozenset(
    {
        "vendor",
        "vendors",
        "third_party",
        "third-party",
        "3rdparty",
        "3rd-party",
        "external",
        "extern",
        "deps",
        "dependencies",
        "submodule",
        "submodules",
        "contrib",
        "bundled",
    }
)
_TEST_FILENAME = re.compile(
    r"(^|[_-])(test|tests|unittest)([_-]|\.)|(_test|_tests)\.[^.]+$"
)
_DEMO_FILENAME = re.compile(
    r"(^|[_-])(demo|example|sample|benchmark|fuzz)([_-]|\.)"
)
_GENERATED_PATH = re.compile(
    r"(\.zep\.[ch]$|\.pb\.(?:cc|h)$|\.tab\.[ch]$|lex\.yy\.[ch]$|"
    r"(?:^|/)(?:generated|autogen)(?:/|$)|generated[_.-])"
)


class AuditError(ValueError):
    """Raised when the acquisition cannot be audited without ambiguity."""


def _regular_bytes(path: Path, label: str) -> bytes:
    try:
        metadata = path.lstat()
    except FileNotFoundError as exc:
        raise AuditError(f"Missing {label}: {path}") from exc
    if not stat.S_ISREG(metadata.st_mode):
        raise AuditError(f"{label} is not a regular file: {path}")
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise AuditError(f"Unable to read {label}: {path}") from exc
    after = path.lstat()
    if (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ) != (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    ):
        raise AuditError(f"{label} changed while it was read: {path}")
    return payload


def _json_object(payload: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(payload.decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditError(f"Invalid JSON in {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise AuditError(f"Expected a JSON object in {label}.")
    return value


def _sha256_bytes(payload: bytes) -> str:
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def _sha256_file(path: Path, label: str) -> str:
    return _sha256_bytes(_regular_bytes(path, label))


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise AuditError(f"`{field}` must be a JSON object.")
    return value


def _count(value: Mapping[str, Any], field: str) -> int:
    item = value.get(field)
    if type(item) is not int or item < 0:
        raise AuditError(f"`{field}` must be a non-negative integer.")
    return item


def _assert_unlocked(paths: AcquisitionPaths) -> None:
    lock = paths.run_root / "run.lock"
    if lock.exists() or lock.is_symlink():
        raise AuditError(
            f"Acquisition run is locked and may still be changing: {paths.run_id}"
        )


def _validate_stage_counts(
    value: Mapping[str, Any],
    *,
    label: str,
    total_field: str,
    complete_field: str,
    retryable_field: str,
    unprocessed_field: str,
    permanent_field: str | None = None,
) -> None:
    total = _count(value, total_field)
    complete = _count(value, complete_field)
    retryable = _count(value, retryable_field)
    unprocessed = _count(value, unprocessed_field)
    permanent = 0 if permanent_field is None else _count(value, permanent_field)
    if total != complete + retryable + unprocessed + permanent:
        raise AuditError(f"{label} terminal counts do not close.")
    if retryable or unprocessed:
        raise AuditError(
            f"{label} is not terminal: retryable={retryable}, "
            f"unprocessed={unprocessed}."
        )


def _load_terminal_metadata(
    paths: AcquisitionPaths,
) -> tuple[dict[str, Any], dict[str, Any], bytes, bytes]:
    _assert_unlocked(paths)
    summary_bytes = _regular_bytes(paths.summary, "acquisition summary")
    run_manifest_bytes = _regular_bytes(paths.run_manifest, "acquisition run manifest")
    summary = _json_object(summary_bytes, str(paths.summary))
    run_manifest = _json_object(run_manifest_bytes, str(paths.run_manifest))

    if summary.get("schema_version") != SUMMARY_SCHEMA_VERSION:
        raise AuditError("Unsupported acquisition summary schema.")
    if summary.get("run_id") != paths.run_id:
        raise AuditError("Acquisition summary run id mismatch.")
    status = summary.get("status")
    if status not in TERMINAL_STATUSES:
        raise AuditError(
            f"Acquisition is not terminal: status={status!r}; "
            f"expected one of {sorted(TERMINAL_STATUSES)}."
        )
    if run_manifest.get("schema_version") != ACQUIRE_RUN_SCHEMA_VERSION:
        raise AuditError("Unsupported acquisition run manifest schema.")
    if (
        run_manifest.get("pipeline_schema_version")
        != ACQUIRE_PIPELINE_SCHEMA_VERSION
    ):
        raise AuditError("Unsupported acquisition pipeline schema.")
    if run_manifest.get("run_id") != paths.run_id:
        raise AuditError("Acquisition run manifest id mismatch.")
    snapshot = summary.get("cvelist_snapshot_sha")
    if (
        not isinstance(snapshot, str)
        or not _RESOLVED_COMMIT.fullmatch(snapshot)
        or run_manifest.get("cvelist_snapshot_sha") != snapshot
    ):
        raise AuditError("Acquisition snapshot identity does not close.")
    if summary.get("contract_fingerprint") != run_manifest.get(
        "contract_fingerprint"
    ):
        raise AuditError("Acquisition contract fingerprint does not close.")
    contract = _mapping(run_manifest.get("contract"), "run_manifest.contract")
    if summary.get("date_range") != contract.get("date_range"):
        raise AuditError("Acquisition date range does not close with its contract.")

    nvd = _mapping(summary.get("nvd"), "summary.nvd")
    if nvd.get("enabled") is False:
        if _count(nvd, "total_batches") != 0 or _count(nvd, "retryable_batches"):
            raise AuditError("Disabled NVD stage has non-zero work counts.")
    else:
        _validate_stage_counts(
            nvd,
            label="NVD stage",
            total_field="total_batches",
            complete_field="complete_batches",
            retryable_field="retryable_batches",
            unprocessed_field="unprocessed_batches",
        )

    git = _mapping(summary.get("git"), "summary.git")
    _validate_stage_counts(
        git,
        label="Git stage",
        total_field="total_tasks",
        complete_field="complete_tasks",
        retryable_field="retryable_tasks",
        unprocessed_field="unprocessed_tasks",
        permanent_field="permanent_failure_tasks",
    )
    failure_codes = _mapping(
        git.get("failure_code_counts"), "summary.git.failure_code_counts"
    )
    if any(type(value) is not int or value < 0 for value in failure_codes.values()):
        raise AuditError("Git failure-code counts must be non-negative integers.")
    if sum(failure_codes.values()) != (
        _count(git, "retryable_tasks") + _count(git, "permanent_failure_tasks")
    ):
        raise AuditError("Git failure-code counts do not close with task states.")
    github_short = _mapping(
        git.get("github_short_sha"), "summary.git.github_short_sha"
    )
    _validate_stage_counts(
        github_short,
        label="GitHub short-SHA stage",
        total_field="total_tasks",
        complete_field="complete_tasks",
        retryable_field="retryable_tasks",
        unprocessed_field="unprocessed_tasks",
        permanent_field="permanent_failure_tasks",
    )
    permanent = _count(git, "permanent_failure_tasks")
    if status == "completed" and permanent:
        raise AuditError("Completed acquisition declares permanent Git gaps.")
    if status == "completed_with_gaps" and not permanent:
        raise AuditError("completed_with_gaps acquisition declares no permanent gaps.")

    evidence_index = _mapping(git.get("evidence_index"), "summary.git.evidence_index")
    latest_indexes = _mapping(
        run_manifest.get("latest_indexes"), "run_manifest.latest_indexes"
    )
    if latest_indexes.get("git") != dict(evidence_index):
        raise AuditError("Run manifest and summary disagree on the Git evidence index.")
    return summary, run_manifest, summary_bytes, run_manifest_bytes


def _parse_index(payload: bytes, path: Path) -> list[dict[str, Any]]:
    try:
        text = payload.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise AuditError(f"Git evidence index is not UTF-8: {path}") from exc
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            raise AuditError(f"Blank JSONL row at {path}:{line_number}.")
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AuditError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise AuditError(f"JSONL row is not an object at {path}:{line_number}.")
        if set(row) != INDEX_KEYS:
            raise AuditError(
                f"Git evidence index row {line_number} has an invalid schema shape."
            )
        if row.get("schema_version") != GIT_EVIDENCE_INDEX_SCHEMA_VERSION:
            raise AuditError(f"Unsupported Git evidence index schema at row {line_number}.")
        task_id = row.get("task_id")
        evidence_id = row.get("evidence_id")
        cve_id = row.get("cve_id")
        provider = row.get("provider")
        requested = row.get("requested_commit")
        resolved = row.get("resolved_commit")
        count = row.get("source_file_evidence_count")
        has_cpp = row.get("has_cpp_change")
        if not isinstance(task_id, str) or not _BARE_SHA256.fullmatch(task_id):
            raise AuditError(f"Invalid task id at index row {line_number}.")
        if not isinstance(evidence_id, str) or not evidence_id:
            raise AuditError(f"Invalid evidence id at index row {line_number}.")
        if not isinstance(cve_id, str) or not _CVE_ID.fullmatch(cve_id):
            raise AuditError(f"Invalid CVE id at index row {line_number}.")
        if provider not in PROVIDERS:
            raise AuditError(f"Invalid provider at index row {line_number}.")
        if not isinstance(requested, str) or not _REQUESTED_COMMIT.fullmatch(requested):
            raise AuditError(f"Invalid requested commit at index row {line_number}.")
        if not isinstance(resolved, str) or not _RESOLVED_COMMIT.fullmatch(resolved):
            raise AuditError(f"Invalid resolved commit at index row {line_number}.")
        if type(has_cpp) is not bool or type(count) is not int or count < 0:
            raise AuditError(f"Invalid C/C++ evidence fields at index row {line_number}.")
        if has_cpp is not (count > 0):
            raise AuditError(f"C/C++ flag/count mismatch at index row {line_number}.")
        repository = row.get("repository_url")
        reference = row.get("reference_url")
        if not isinstance(repository, str) or not repository:
            raise AuditError(f"Invalid repository URL at index row {line_number}.")
        if not isinstance(reference, str) or not reference:
            raise AuditError(f"Invalid reference URL at index row {line_number}.")
        expected_task = hashlib.sha256(
            f"{repository}\0{requested}".encode("utf-8")
        ).hexdigest()
        if task_id != expected_task:
            raise AuditError(f"Task id mismatch at index row {line_number}.")
        rows.append(row)
    evidence_ids = [row["evidence_id"] for row in rows]
    if len(evidence_ids) != len(set(evidence_ids)):
        raise AuditError("Git evidence index contains duplicate evidence ids.")
    return rows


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


def _expected_evidence_id(
    row: Mapping[str, Any], manifest: EvidenceManifest, run_id: str, snapshot: str
) -> str:
    digest = hashlib.sha256(
        _canonical_json_bytes(
            {
                "run_id": run_id,
                "cvelist_snapshot_sha": snapshot,
                "cve_id": row["cve_id"],
                "reference_url": row["reference_url"],
                "repo_url": row["repository_url"],
                "requested_commit": row["requested_commit"],
                "resolved_commit": row["resolved_commit"],
                "cve_record_sha256": manifest.cve_record_artifact.sha256,
            }
        )
    ).hexdigest()
    return f"{run_id}:{row['cve_id']}:{digest}"


def _manifest_source_signature(manifest: EvidenceManifest) -> bytes:
    return _canonical_json_bytes(
        {"source_files": [item.to_dict() for item in manifest.source_files]}
    )


def _validate_manifest_row(
    row: Mapping[str, Any],
    manifest: EvidenceManifest,
    *,
    run_id: str,
    snapshot: str,
) -> None:
    expected_id = _expected_evidence_id(row, manifest, run_id, snapshot)
    if row["evidence_id"] != expected_id:
        raise AuditError(f"Evidence id does not match immutable inputs: {row['evidence_id']}")
    if (
        manifest.evidence_id != row["evidence_id"]
        or manifest.acquisition_run_id != run_id
        or manifest.cve_id != row["cve_id"]
        or manifest.cvelist_snapshot_sha != snapshot
        or manifest.reference_url != row["reference_url"]
        or manifest.reference_provider != row["provider"]
        or manifest.repository_url != row["repository_url"]
        or manifest.requested_commit != row["requested_commit"]
        or manifest.resolved_commit != row["resolved_commit"]
        or manifest.acquisition_status != "complete"
        or manifest.error is not None
        or len(manifest.source_files) != row["source_file_evidence_count"]
        or bool(manifest.source_files) != row["has_cpp_change"]
    ):
        raise AuditError(
            f"Evidence index row and manifest do not close: {row['evidence_id']}"
        )


def _percentile(values: Sequence[int], numerator: int, denominator: int = 100) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = ((len(ordered) - 1) * numerator + denominator // 2) // denominator
    return ordered[index]


def _distribution(values: Iterable[int]) -> dict[str, int | None]:
    items = list(values)
    return {
        "count": len(items),
        "min": min(items) if items else None,
        "p50": _percentile(items, 50),
        "p90": _percentile(items, 90),
        "p95": _percentile(items, 95),
        "p99": _percentile(items, 99),
        "max": max(items) if items else None,
        "sum": sum(items),
    }


def _threshold_counts(
    records: Sequence[Mapping[str, Any]],
    *,
    value_field: str,
    thresholds: Sequence[int],
    association_field: str,
) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for threshold in thresholds:
        matched = [item for item in records if int(item[value_field]) > threshold]
        result[str(threshold)] = {
            association_field: len(matched),
            "evidence_rows": len({str(item["evidence_id"]) for item in matched}),
            "tasks": len({str(item["task_id"]) for item in matched}),
            "cves": len({str(item["cve_id"]) for item in matched}),
        }
    return result


def _path_categories(old_path: str | None, new_path: str | None) -> set[str]:
    categories: set[str] = set()
    for path in (old_path, new_path):
        if path is None:
            continue
        lowered = path.replace("\\", "/").lower()
        components = [item for item in lowered.split("/") if item]
        basename = components[-1] if components else ""
        directories = components[:-1]
        if any(item in _DOC_COMPONENTS for item in directories):
            categories.add("docs")
        if any(item in _TEST_COMPONENTS for item in directories) or _TEST_FILENAME.search(
            basename
        ):
            categories.add("test")
        if any(item in _DEMO_COMPONENTS for item in directories) or _DEMO_FILENAME.search(
            basename
        ):
            categories.add("demo")
        if any(item in _VENDOR_COMPONENTS for item in directories):
            categories.add("vendor")
        if _GENERATED_PATH.search(lowered):
            categories.add("generated_high_precision")
    return categories


def _path_heuristic_description() -> dict[str, Any]:
    return {
        "version": PATH_HEURISTIC_VERSION,
        "semantics": (
            "Review-routing heuristic only; category hits are not automatic rejection. "
            "A source association is counted once per category when either old_path or "
            "new_path matches. Categories may overlap."
        ),
        "docs_components": sorted(_DOC_COMPONENTS),
        "test_components": sorted(_TEST_COMPONENTS),
        "demo_components": sorted(_DEMO_COMPONENTS),
        "vendor_components": sorted(_VENDOR_COMPONENTS),
        "test_filename_regex": _TEST_FILENAME.pattern,
        "demo_filename_regex": _DEMO_FILENAME.pattern,
        "generated_high_precision_regex": _GENERATED_PATH.pattern,
    }


def _changed_lines(store: EvidenceStore, manifest: EvidenceManifest) -> int:
    patch = manifest.patch_artifact
    if patch is None:
        raise AuditError(f"Complete manifest has no patch: {manifest.evidence_id}")
    count = 0
    for line in store.read_bytes(patch).splitlines():
        if line.startswith((b"+++ ", b"--- ")):
            continue
        if line.startswith((b"+", b"-")):
            count += 1
    return count


def _repeat_stats(
    groups: Mapping[Hashable, Sequence[tuple[str, str, str, str]]]
) -> dict[str, int]:
    repeated = [items for items in groups.values() if len(items) > 1]
    cross_cve = [items for items in repeated if len({item[0] for item in items}) > 1]
    return {
        "slots": sum(len(items) for items in groups.values()),
        "unique_keys": len(groups),
        "repeated_groups": len(repeated),
        "occurrences_in_repeated_groups": sum(len(items) for items in repeated),
        "duplicate_excess": sum(len(items) - 1 for items in repeated),
        "max_multiplicity": max((len(items) for items in groups.values()), default=0),
        "cross_cve_repeated_groups": len(cross_cve),
        "cross_cve_occurrences": sum(len(items) for items in cross_cve),
    }


def _group_relation_stats(groups: Mapping[str, set[str]]) -> dict[str, Any]:
    multiple = {key: values for key, values in groups.items() if len(values) > 1}
    histogram = Counter(len(values) for values in multiple.values())
    return {
        "total_groups": len(groups),
        "multiple_groups": len(multiple),
        "multiple_group_size_histogram": {
            str(size): count for size, count in sorted(histogram.items())
        },
        "max_group_size": max((len(values) for values in groups.values()), default=0),
    }


def _share(numerator: int, denominator: int) -> dict[str, int | float]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "percent": 0.0 if denominator == 0 else round(100 * numerator / denominator, 6),
    }


def _audit_metrics(
    rows: Sequence[Mapping[str, Any]],
    manifests: Mapping[str, EvidenceManifest],
    store: EvidenceStore,
) -> dict[str, Any]:
    cpp_rows = [row for row in rows if row["has_cpp_change"]]
    provider_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in cpp_rows:
        provider_rows[str(row["provider"])].append(row)

    suffix_counts: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()
    raw_status_counts: Counter[str] = Counter()
    base_status_counts: Counter[str] = Counter()
    missing_before_records: list[dict[str, Any]] = []
    missing_after_records: list[dict[str, Any]] = []
    source_records: list[dict[str, Any]] = []
    evidence_records: list[dict[str, Any]] = []
    heuristic_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    heuristic_union: set[tuple[str, tuple[Any, ...]]] = set()
    old_blobs: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    new_blobs: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    all_blobs: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    exact_pairs: dict[
        tuple[str, str], list[tuple[str, str, str, str]]
    ] = defaultdict(list)
    exact_pairs_with_path: dict[
        tuple[str, str, str | None, str | None],
        list[tuple[str, str, str, str]],
    ] = defaultdict(list)
    unique_task_sources: set[tuple[Any, ...]] = set()
    patch_change_cache: dict[str, int] = {}

    for row in cpp_rows:
        manifest = manifests[str(row["evidence_id"])]
        patch = manifest.patch_artifact
        if patch is None:
            raise AuditError(f"C/C++ manifest has no patch: {manifest.evidence_id}")
        if patch.sha256 not in patch_change_cache:
            patch_change_cache[patch.sha256] = _changed_lines(store, manifest)
        evidence_records.append(
            {
                "evidence_id": row["evidence_id"],
                "task_id": row["task_id"],
                "cve_id": row["cve_id"],
                "source_count": len(manifest.source_files),
                "patch_bytes": patch.size,
                "changed_lines": patch_change_cache[patch.sha256],
            }
        )
        for source in manifest.source_files:
            selected_path = source.new_path or source.old_path
            if selected_path is None:
                raise AuditError(f"Source evidence has no path: {manifest.evidence_id}")
            suffix_counts[PurePosixPath(selected_path).suffix or "<none>"] += 1
            language_counts[source.language] += 1
            raw_status_counts[source.status] += 1
            base_status_counts[source.status[0]] += 1
            old_sha = None if source.old_blob is None else source.old_blob.sha256
            new_sha = None if source.new_blob is None else source.new_blob.sha256
            sizes = [
                item.size
                for item in (source.old_blob, source.new_blob)
                if item is not None
            ]
            source_key = (
                source.parent,
                source.status,
                source.old_path,
                source.new_path,
                old_sha,
                new_sha,
            )
            record = {
                "evidence_id": row["evidence_id"],
                "task_id": row["task_id"],
                "cve_id": row["cve_id"],
                "provider": row["provider"],
                "path": selected_path,
                "status": source.status,
                "max_side_bytes": max(sizes),
                "source_key": source_key,
            }
            source_records.append(record)
            unique_task_sources.add((row["task_id"], *source_key))
            if source.old_blob is None:
                missing_before_records.append(record)
            if source.new_blob is None:
                missing_after_records.append(record)
            occurrence = (
                str(row["cve_id"]),
                str(row["evidence_id"]),
                str(row["task_id"]),
                selected_path,
            )
            if old_sha is not None:
                old_blobs[old_sha].append(occurrence)
                all_blobs[old_sha].append(occurrence)
            if new_sha is not None:
                new_blobs[new_sha].append(occurrence)
                all_blobs[new_sha].append(occurrence)
            if old_sha is not None and new_sha is not None:
                exact_pairs[(old_sha, new_sha)].append(occurrence)
                exact_pairs_with_path[
                    (old_sha, new_sha, source.old_path, source.new_path)
                ].append(occurrence)
            for category in _path_categories(source.old_path, source.new_path):
                heuristic_records[category].append(record)
                heuristic_union.add((str(row["evidence_id"]), source_key))

    provider: dict[str, Any] = {}
    for name, selected in sorted(provider_rows.items()):
        provider[name] = {
            "evidence_rows": len(selected),
            "tasks": len({str(row["task_id"]) for row in selected}),
            "cves": len({str(row["cve_id"]) for row in selected}),
            "repositories": len({str(row["repository_url"]) for row in selected}),
            "resolved_commits": len(
                {
                    (str(row["repository_url"]), str(row["resolved_commit"]))
                    for row in selected
                }
            ),
            "source_file_associations": sum(
                int(row["source_file_evidence_count"]) for row in selected
            ),
        }

    all_tasks = {str(row["task_id"]) for row in cpp_rows}
    all_cves = {str(row["cve_id"]) for row in cpp_rows}
    all_repos = {str(row["repository_url"]) for row in cpp_rows}
    all_commits = {
        (str(row["repository_url"]), str(row["resolved_commit"])) for row in cpp_rows
    }
    kernel = provider.get(
        "kernel",
        {
            "evidence_rows": 0,
            "tasks": 0,
            "cves": 0,
            "repositories": 0,
            "source_file_associations": 0,
        },
    )

    cve_to_tasks: dict[str, set[str]] = defaultdict(set)
    task_to_cves: dict[str, set[str]] = defaultdict(set)
    for row in cpp_rows:
        cve_to_tasks[str(row["cve_id"])].add(str(row["task_id"]))
        task_to_cves[str(row["task_id"])].add(str(row["cve_id"]))

    def missing_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        return {
            "source_file_associations": len(records),
            "evidence_rows": len({str(item["evidence_id"]) for item in records}),
            "tasks": len({str(item["task_id"]) for item in records}),
            "cves": len({str(item["cve_id"]) for item in records}),
        }

    category_counts: dict[str, Any] = {}
    for category in ("docs", "test", "demo", "vendor", "generated_high_precision"):
        selected = heuristic_records.get(category, [])
        category_counts[category] = {
            "source_file_associations": len(selected),
            "evidence_rows": len({str(item["evidence_id"]) for item in selected}),
            "tasks": len({str(item["task_id"]) for item in selected}),
            "cves": len({str(item["cve_id"]) for item in selected}),
            "base_status_counts": {
                status: sum(str(item["status"])[0] == status for item in selected)
                for status in BASE_FILE_STATUSES
            },
        }
    union_evidence = {evidence_id for evidence_id, _key in heuristic_union}

    return {
        "scope": {
            "all_evidence_rows": len(rows),
            "c_cpp_evidence_rows": len(cpp_rows),
            "tasks": len(all_tasks),
            "cves": len(all_cves),
            "repositories": len(all_repos),
            "resolved_commits": len(all_commits),
            "source_file_associations": len(source_records),
            "unique_task_source_records": len(unique_task_sources),
        },
        "provider": provider,
        "kernel_share": {
            "evidence_rows": _share(int(kernel["evidence_rows"]), len(cpp_rows)),
            "tasks": _share(int(kernel["tasks"]), len(all_tasks)),
            "cves": _share(int(kernel["cves"]), len(all_cves)),
            "source_file_associations": _share(
                int(kernel["source_file_associations"]), len(source_records)
            ),
        },
        "source_files": {
            "suffix_counts": dict(sorted(suffix_counts.items())),
            "language_counts": dict(sorted(language_counts.items())),
            "status": {
                "base_counts": {
                    status: base_status_counts[status]
                    for status in BASE_FILE_STATUSES
                },
                "other_base_counts": {
                    status: count
                    for status, count in sorted(base_status_counts.items())
                    if status not in BASE_FILE_STATUSES
                },
                "raw_counts": dict(sorted(raw_status_counts.items())),
            },
            "missing_before": missing_summary(missing_before_records),
            "missing_after": missing_summary(missing_after_records),
            "max_side_bytes": {
                "distribution": _distribution(
                    int(item["max_side_bytes"]) for item in source_records
                ),
                "greater_than": _threshold_counts(
                    source_records,
                    value_field="max_side_bytes",
                    thresholds=SOURCE_SIZE_THRESHOLDS,
                    association_field="source_file_associations",
                ),
            },
        },
        "commit_scale": {
            "source_file_count": {
                "distribution": _distribution(
                    int(item["source_count"]) for item in evidence_records
                ),
                "greater_than": _threshold_counts(
                    evidence_records,
                    value_field="source_count",
                    thresholds=SOURCE_COUNT_THRESHOLDS,
                    association_field="evidence_rows",
                ),
            },
            "patch_bytes": {
                "distribution": _distribution(
                    int(item["patch_bytes"]) for item in evidence_records
                ),
                "greater_than": _threshold_counts(
                    evidence_records,
                    value_field="patch_bytes",
                    thresholds=PATCH_SIZE_THRESHOLDS,
                    association_field="evidence_rows",
                ),
            },
            "changed_lines": {
                "semantics": (
                    "Heuristic count of patch lines beginning with + or -, excluding "
                    "standard +++/--- file headers; not a semantic edit count."
                ),
                "distribution": _distribution(
                    int(item["changed_lines"]) for item in evidence_records
                ),
                "greater_than": _threshold_counts(
                    evidence_records,
                    value_field="changed_lines",
                    thresholds=CHANGED_LINE_THRESHOLDS,
                    association_field="evidence_rows",
                ),
            },
        },
        "path_heuristics": {
            **_path_heuristic_description(),
            "categories": category_counts,
            "union": {
                "source_file_associations": len(heuristic_union),
                "evidence_rows": len(union_evidence),
            },
        },
        "relationships": {
            "cve_to_tasks": _group_relation_stats(cve_to_tasks),
            "task_to_cves": _group_relation_stats(task_to_cves),
            "task_source_associations": {
                "source_file_associations": len(source_records),
                "unique_task_source_records": len(unique_task_sources),
                "duplicate_excess": len(source_records) - len(unique_task_sources),
            },
        },
        "duplicates": {
            "old_blob": _repeat_stats(old_blobs),
            "new_blob": _repeat_stats(new_blobs),
            "old_or_new_blob": _repeat_stats(all_blobs),
            "exact_before_after_pair": _repeat_stats(exact_pairs),
            "exact_before_after_pair_with_path": _repeat_stats(
                exact_pairs_with_path
            ),
            "semantics": (
                "Exact blob and before/after-pair repetition is a lossless clustering "
                "signal, not permission to discard CVE associations. No normalized "
                "edit signature is computed by this audit version."
            ),
        },
    }


def audit_acquisition(data_root: Path, acquisition_run_id: str) -> dict[str, Any]:
    root = Path(data_root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise AuditError(f"Data root is not a directory: {root}")
    paths = AcquisitionPaths(root, acquisition_run_id)
    summary, run_manifest, summary_bytes, run_manifest_bytes = _load_terminal_metadata(
        paths
    )
    git = _mapping(summary["git"], "summary.git")
    declared_index = _mapping(git["evidence_index"], "summary.git.evidence_index")
    if declared_index.get("path") != paths.git_evidence_index_jsonl.name:
        raise AuditError("Summary points to an unexpected Git evidence index path.")
    declared_rows = _count(declared_index, "rows")
    declared_sha = declared_index.get("sha256")
    if (
        not isinstance(declared_sha, str)
        or not _SHA256_DESCRIPTOR.fullmatch(declared_sha)
    ):
        raise AuditError("Summary has an invalid Git evidence index SHA-256.")

    index_bytes = _regular_bytes(paths.git_evidence_index_jsonl, "Git evidence index")
    index_sha_before = _sha256_bytes(index_bytes)
    if index_sha_before != declared_sha:
        raise AuditError("Git evidence index differs from the terminal summary hash.")
    rows = _parse_index(index_bytes, paths.git_evidence_index_jsonl)
    if len(rows) != declared_rows or len(rows) != _count(git, "evidence_manifest_count"):
        raise AuditError("Git evidence index row/manifests counts do not close.")

    store = EvidenceStore(paths.evidence_store_root)
    manifests: dict[str, EvidenceManifest] = {}
    task_contracts: dict[str, tuple[Any, ...]] = {}
    task_source_signatures: dict[str, bytes] = {}
    snapshot = str(summary["cvelist_snapshot_sha"])
    for row in rows:
        evidence_id = str(row["evidence_id"])
        manifest = store.read_manifest(evidence_id, verify_objects=True)
        _validate_manifest_row(
            row,
            manifest,
            run_id=paths.run_id,
            snapshot=snapshot,
        )
        manifests[evidence_id] = manifest
        task_id = str(row["task_id"])
        contract = (
            row["provider"],
            row["repository_url"],
            row["requested_commit"],
            row["resolved_commit"],
            row["has_cpp_change"],
            row["source_file_evidence_count"],
        )
        prior_contract = task_contracts.setdefault(task_id, contract)
        if prior_contract != contract:
            raise AuditError(f"One task has conflicting index rows: {task_id}")
        source_signature = _manifest_source_signature(manifest)
        prior_sources = task_source_signatures.setdefault(task_id, source_signature)
        if prior_sources != source_signature:
            raise AuditError(f"One task has conflicting source manifests: {task_id}")

    if len(task_contracts) != _count(git, "complete_tasks"):
        raise AuditError("Unique complete Git tasks do not close with the evidence index.")
    cpp_task_count = sum(bool(contract[4]) for contract in task_contracts.values())
    if cpp_task_count != _count(git, "cpp_tasks"):
        raise AuditError("C/C++ task count does not close with the terminal summary.")
    unique_task_source_count = sum(int(contract[5]) for contract in task_contracts.values())
    if unique_task_source_count != _count(git, "source_file_evidence_count"):
        raise AuditError("Task-level source-file count does not close with the summary.")

    metrics = _audit_metrics(rows, manifests, store)
    if metrics["scope"]["source_file_associations"] != sum(
        int(row["source_file_evidence_count"])
        for row in rows
        if row["has_cpp_change"]
    ):
        raise AuditError("Index and manifest source-file association counts differ.")

    _assert_unlocked(paths)
    index_sha_after = _sha256_file(paths.git_evidence_index_jsonl, "Git evidence index")
    summary_sha_after = _sha256_file(paths.summary, "acquisition summary")
    run_manifest_sha_after = _sha256_file(
        paths.run_manifest, "acquisition run manifest"
    )
    if index_sha_after != index_sha_before:
        raise AuditError("Git evidence index changed during the audit.")
    if summary_sha_after != _sha256_bytes(summary_bytes):
        raise AuditError("Acquisition summary changed during the audit.")
    if run_manifest_sha_after != _sha256_bytes(run_manifest_bytes):
        raise AuditError("Acquisition run manifest changed during the audit.")

    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "acquisition": {
            "run_id": paths.run_id,
            "status": summary["status"],
            "summary_schema_version": summary["schema_version"],
            "run_manifest_schema_version": run_manifest["schema_version"],
            "pipeline_schema_version": run_manifest["pipeline_schema_version"],
            "cvelist_snapshot_sha": snapshot,
            "index": {
                "path": paths.git_evidence_index_jsonl.name,
                "rows": len(rows),
                "sha256_declared": declared_sha,
                "sha256_before": index_sha_before,
                "sha256_after": index_sha_after,
            },
            "validation": {
                "terminal_status_verified": True,
                "run_lock_absent_before_and_after": True,
                "manifests_verified": len(manifests),
                "cas_objects_verified": True,
                "source_counts_closed": True,
            },
        },
        "thresholds": {
            "comparison": "strictly_greater_than",
            "percentile_method": (
                "nearest integer index on sorted values: "
                "((n-1)*percentile + 50)//100"
            ),
            "source_max_side_bytes": list(SOURCE_SIZE_THRESHOLDS),
            "source_files_per_evidence": list(SOURCE_COUNT_THRESHOLDS),
            "patch_bytes": list(PATCH_SIZE_THRESHOLDS),
            "changed_lines": list(CHANGED_LINE_THRESHOLDS),
        },
        **metrics,
    }


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _write_new_json(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Audit output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(
            dict(value),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise FileExistsError(f"Audit output already exists: {path}") from exc
        if os.name == "posix":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="diagvul collect audit-acquisition",
        description=(
            "Audit a terminal cvedata_collect acquisition without reading task state."
        )
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--acquisition-run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        root = args.data_root.expanduser().resolve(strict=True)
        output = args.output.expanduser().resolve(strict=False)
        for forbidden in (root / "raw", root / "runs"):
            if _is_within(output, forbidden):
                raise AuditError(
                    "Audit output must not be written into raw evidence or run state."
                )
        report = audit_acquisition(root, args.acquisition_run_id)
        paths = AcquisitionPaths(root, args.acquisition_run_id)
        _assert_unlocked(paths)
        current_index_sha = _sha256_file(
            paths.git_evidence_index_jsonl, "Git evidence index"
        )
        if current_index_sha != report["acquisition"]["index"]["sha256_after"]:
            raise AuditError("Git evidence index changed before report publication.")
        _write_new_json(output, report)
    except (AuditError, EvidenceError, FileExistsError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "status": "completed",
                "output": str(output),
                "run_id": args.acquisition_run_id,
                "index_sha256": report["acquisition"]["index"]["sha256_after"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
