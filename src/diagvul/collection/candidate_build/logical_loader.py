"""Strict logical-rollup reader for deterministic annotation candidate builds.

The logical rollup is the only scope authority.  Raw acquisition partitions are
used solely to read immutable evidence after an eligible logical association has
been selected.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import threading
from typing import Any, Iterable, Mapping

from diagvul.collection.source.loader import AcquisitionReader, SourceTask
from diagvul.collection.storage import read_json_object


ROLLUP_MANIFEST_SCHEMA = "cvedata_collect.acquisition_rollup_manifest.v1"
ROLLUP_SUMMARY_SCHEMA = "cvedata_collect.acquisition_rollup_summary.v1"
ROLLUP_CVE_SCHEMA = "cvedata_collect.acquisition_rollup_cve.v1"
ROLLUP_SOURCE_SCHEMA = "cvedata_collect.acquisition_rollup_source_file.v1"

_CVE_ID_PATTERN = re.compile(r"^CVE-([0-9]{4})-([0-9]{4,})$")
_FULL_GIT_SHA = re.compile(r"^[0-9a-f]{40}$")

_CVE_FIELDS = frozenset(
    {
        "annotation_eligible",
        "current_date_published",
        "cve_id",
        "disposition",
        "reconciliation_record_path",
        "reconciliation_snapshot_sha",
        "schema_version",
        "sources",
        "state_at_acquisition",
        "state_at_reconciliation",
    }
)
_SOURCE_FIELDS = frozenset(
    {
        "language",
        "new_blob",
        "new_path",
        "old_blob",
        "old_path",
        "parent",
        "schema_version",
        "sources",
        "status",
        "task_id",
    }
)
_SOURCE_ASSOCIATION_FIELDS = frozenset(
    {
        "annotation_eligible",
        "cve_disposition",
        "cve_id",
        "evidence_id",
        "source_run_id",
    }
)


def _strict_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"Blank JSONL row at {path}:{line_number}.")
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"JSONL row is not an object at {path}:{line_number}.")
            yield line_number, value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _parse_utc(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError(f"{field} must be an ISO-8601 UTC timestamp ending in Z.")
    try:
        parsed = datetime.fromisoformat(f"{value[:-1]}+00:00")
    except ValueError as exc:
        raise ValueError(f"{field} is not a valid ISO-8601 timestamp.") from exc
    if parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError(f"{field} must be expressed in UTC.")
    return parsed


def _blob_identity(value: Any, field: str) -> tuple[str, int, str, str | None] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {
        "sha256",
        "size",
        "media_type",
        "encoding",
    }:
        raise ValueError(f"{field} has an invalid artifact shape.")
    sha256 = value["sha256"]
    size = value["size"]
    media_type = value["media_type"]
    encoding = value["encoding"]
    if (
        not isinstance(sha256, str)
        or len(sha256) != 64
        or any(character not in "0123456789abcdef" for character in sha256)
        or type(size) is not int
        or size < 0
        or not isinstance(media_type, str)
        or not media_type
        or (encoding is not None and not isinstance(encoding, str))
    ):
        raise ValueError(f"{field} has invalid artifact values.")
    return sha256, size, media_type, encoding


@dataclass(frozen=True, slots=True)
class LogicalSourceTask:
    """One CVE-to-source association selected by the logical rollup."""

    logical_task_id: str
    cve_id: str
    date_published: str
    source_run_id: str
    source_task: SourceTask
    status: str
    old_path: str | None
    new_path: str | None
    reconciliation_snapshot_sha: str
    reconciliation_record_path: str

    @property
    def sort_key(self) -> tuple[str, str, str, int, str]:
        return (
            self.cve_id,
            self.source_run_id,
            self.source_task.evidence_id,
            self.source_task.source_file_index,
            self.logical_task_id,
        )


@dataclass(frozen=True, slots=True)
class ReconciliationCveRecord:
    cve_id: str
    snapshot_sha: str
    record_path: str
    sha256: str
    size: int
    record: Mapping[str, Any]

    def descriptor(self) -> dict[str, Any]:
        return {
            "reconciliation_snapshot_sha": self.snapshot_sha,
            "reconciliation_record_path": self.record_path,
            "reconciliation_record_sha256": self.sha256,
            "reconciliation_record_size": self.size,
        }


class LogicalRollupReader:
    """Validate one frozen rollup and expose its eligible source associations."""

    def __init__(
        self,
        data_root: Path,
        collection_id: str,
        *,
        date_start: datetime,
        date_end: datetime,
    ) -> None:
        self.data_root = Path(data_root)
        self.collection_id = collection_id
        self.rollup_root = self.data_root / "processed" / collection_id
        if not self.data_root.is_absolute():
            raise ValueError("candidate-build data_root must be absolute.")
        if not collection_id or PurePosixPath(collection_id).name != collection_id:
            raise ValueError(f"Invalid logical rollup collection id: {collection_id!r}.")
        if date_start.tzinfo is None or date_end.tzinfo is None:
            raise ValueError("candidate-build date range must be timezone-aware.")
        self.date_start = date_start.astimezone(timezone.utc)
        self.date_end = date_end.astimezone(timezone.utc)
        if self.date_start >= self.date_end:
            raise ValueError("candidate-build date_start must precede date_end.")
        self.summary, self.manifest = self._validate_rollup()
        self.reconciliation_snapshot_sha = self.summary[
            "reconciliation_snapshot_sha"
        ]
        self.reconciliation_repository = self.data_root / "cache" / "cvelistV5"
        if (
            self.reconciliation_repository.is_symlink()
            or not self.reconciliation_repository.is_dir()
            or not (self.reconciliation_repository / ".git").exists()
        ):
            raise FileNotFoundError(
                "Frozen CVE List reconciliation repository is unavailable: "
                f"{self.reconciliation_repository}."
            )
        self.reconciliation_paths: dict[str, str] = {}
        self._reconciliation_cache: dict[str, ReconciliationCveRecord] = {}
        self._reconciliation_lock = threading.Lock()
        self._validate_reconciliation_commit()
        self.source_run_ids = tuple(self.summary["source_run_ids"])
        self.readers = {
            run_id: AcquisitionReader(self.data_root, run_id)
            for run_id in self.source_run_ids
        }
        self.selected_cves = self._load_selected_cves()
        self.scope_counts: dict[str, Any] = {}

    def _validate_reconciliation_commit(self) -> None:
        snapshot = self.reconciliation_snapshot_sha
        if not isinstance(snapshot, str) or _FULL_GIT_SHA.fullmatch(snapshot) is None:
            raise ValueError("Logical rollup reconciliation snapshot is invalid.")
        try:
            result = subprocess.run(
                [
                    "git",
                    "--no-replace-objects",
                    "-C",
                    str(self.reconciliation_repository),
                    "rev-parse",
                    "--verify",
                    f"{snapshot}^{{commit}}",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError(
                "Frozen CVE List reconciliation commit cannot be verified."
            ) from exc
        if result.returncode != 0 or result.stdout.strip() != snapshot:
            raise ValueError("Frozen CVE List reconciliation commit is unavailable.")

    def read_reconciliation_cve(self, cve_id: str) -> ReconciliationCveRecord:
        """Read one CNA record from the exact reconciliation Git object."""

        if cve_id not in self.selected_cves:
            raise ValueError(f"CVE is outside the selected reconciliation scope: {cve_id}.")
        with self._reconciliation_lock:
            cached = self._reconciliation_cache.get(cve_id)
            if cached is not None:
                return cached
            record_path = self.reconciliation_paths[cve_id]
            try:
                result = subprocess.run(
                    [
                        "git",
                        "--no-replace-objects",
                        "-C",
                        str(self.reconciliation_repository),
                        "cat-file",
                        "blob",
                        f"{self.reconciliation_snapshot_sha}:{record_path}",
                    ],
                    check=False,
                    capture_output=True,
                    timeout=30,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise ValueError(
                    f"Cannot read reconciliation Git object for {cve_id}."
                ) from exc
            if result.returncode != 0:
                raise ValueError(
                    f"Cannot read reconciliation Git object for {cve_id}: "
                    f"{result.stderr.decode('utf-8', errors='replace').strip()}."
                )
            payload = result.stdout
            try:
                value = json.loads(payload.decode("utf-8", errors="strict"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Reconciliation record is not strict UTF-8 JSON: {cve_id}."
                ) from exc
            if not isinstance(value, Mapping):
                raise ValueError(f"Reconciliation record root is invalid: {cve_id}.")
            metadata = value.get("cveMetadata")
            if not isinstance(metadata, Mapping) or (
                metadata.get("cveId") != cve_id
                or metadata.get("state") != "PUBLISHED"
            ):
                raise ValueError(
                    f"Reconciliation record identity/state differs: {cve_id}."
                )
            if value.get("dataType") != "CVE_RECORD":
                raise ValueError(
                    f"Reconciliation record data type differs: {cve_id}."
                )
            containers = value.get("containers")
            if (
                not isinstance(containers, Mapping)
                or not isinstance(containers.get("cna"), Mapping)
            ):
                raise ValueError(
                    f"Reconciliation record has no CNA container: {cve_id}."
                )
            published = _parse_utc(
                metadata.get("datePublished"),
                f"{cve_id}.cveMetadata.datePublished",
            )
            expected_published = _parse_utc(
                self.selected_cves[cve_id],
                f"{cve_id}.current_date_published",
            )
            if published != expected_published:
                raise ValueError(
                    f"Reconciliation publication time differs for {cve_id}."
                )
            record = ReconciliationCveRecord(
                cve_id=cve_id,
                snapshot_sha=self.reconciliation_snapshot_sha,
                record_path=record_path,
                sha256=hashlib.sha256(payload).hexdigest(),
                size=len(payload),
                record=dict(value),
            )
            self._reconciliation_cache[cve_id] = record
            return record

    def _validate_rollup(self) -> tuple[dict[str, Any], dict[str, Any]]:
        summary_path = self.rollup_root / "summary.json"
        manifest_path = self.rollup_root / "manifest.json"
        if not summary_path.is_file():
            raise FileNotFoundError(summary_path)
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        summary = read_json_object(summary_path)
        manifest = read_json_object(manifest_path)
        if summary.get("schema_version") != ROLLUP_SUMMARY_SCHEMA:
            raise ValueError("Unsupported logical rollup summary schema.")
        if manifest.get("schema_version") != ROLLUP_MANIFEST_SCHEMA:
            raise ValueError("Unsupported logical rollup manifest schema.")
        if summary.get("collection_id") != self.collection_id:
            raise ValueError("Logical rollup summary collection id mismatch.")
        if manifest.get("collection_id") != self.collection_id:
            raise ValueError("Logical rollup manifest collection id mismatch.")
        if summary.get("status") not in {"completed", "completed_with_gaps"}:
            raise ValueError("Logical rollup is not terminal.")
        if summary.get("identity_sha256") != manifest.get("identity_sha256"):
            raise ValueError("Logical rollup summary/manifest identity mismatch.")
        reconciliation_snapshot = summary.get("reconciliation_snapshot_sha")
        identity_inputs = manifest.get("identity_inputs")
        reconciliation_identity = (
            identity_inputs.get("reconciliation")
            if isinstance(identity_inputs, Mapping)
            else None
        )
        if (
            not isinstance(reconciliation_snapshot, str)
            or _FULL_GIT_SHA.fullmatch(reconciliation_snapshot) is None
            or not isinstance(reconciliation_identity, Mapping)
            or reconciliation_identity.get("cvelist_snapshot_sha")
            != reconciliation_snapshot
        ):
            raise ValueError("Logical rollup reconciliation identity is invalid.")
        source_run_ids = summary.get("source_run_ids")
        if (
            not isinstance(source_run_ids, list)
            or not source_run_ids
            or len(set(source_run_ids)) != len(source_run_ids)
            or any(not isinstance(item, str) or not item for item in source_run_ids)
        ):
            raise ValueError("Logical rollup source_run_ids are invalid.")
        summary_range = summary.get("date_range")
        if not isinstance(summary_range, Mapping) or set(summary_range) != {"start", "end"}:
            raise ValueError("Logical rollup date_range is invalid.")
        rollup_start = _parse_utc(summary_range["start"], "rollup.date_range.start")
        rollup_end = _parse_utc(summary_range["end"], "rollup.date_range.end")
        if self.date_start < rollup_start or self.date_end > rollup_end:
            raise ValueError("Candidate-build date range lies outside the logical rollup.")

        artifacts = manifest.get("artifacts")
        if not isinstance(artifacts, Mapping) or not artifacts:
            raise ValueError("Logical rollup manifest has no artifacts map.")
        for name, descriptor in sorted(artifacts.items()):
            if not isinstance(name, str) or PurePosixPath(name).name != name:
                raise ValueError(f"Unsafe logical rollup artifact name: {name!r}.")
            if not isinstance(descriptor, Mapping):
                raise ValueError(f"Invalid logical rollup artifact descriptor: {name}.")
            expected_keys = {"path", "bytes", "sha256"}
            if name.endswith(".jsonl"):
                expected_keys.add("rows")
            if set(descriptor) != expected_keys or descriptor.get("path") != name:
                raise ValueError(f"Invalid logical rollup artifact descriptor: {name}.")
            path = self.rollup_root / name
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(path)
            if path.stat().st_size != descriptor["bytes"]:
                raise ValueError(f"Logical rollup artifact size mismatch: {path}.")
            if _sha256_file(path) != descriptor["sha256"]:
                raise ValueError(f"Logical rollup artifact hash mismatch: {path}.")
            if name.endswith(".jsonl"):
                with path.open("rb") as handle:
                    rows = sum(1 for _ in handle)
                if rows != descriptor["rows"]:
                    raise ValueError(f"Logical rollup artifact row mismatch: {path}.")
        return summary, manifest

    def _load_selected_cves(self) -> dict[str, str]:
        path = self.rollup_root / "cve_index.jsonl"
        selected: dict[str, str] = {}
        seen: set[str] = set()
        for line_number, value in _strict_jsonl(path):
            if set(value) != _CVE_FIELDS or value.get("schema_version") != ROLLUP_CVE_SCHEMA:
                raise ValueError(f"Invalid logical CVE row at {path}:{line_number}.")
            cve_id = value.get("cve_id")
            cve_match = (
                _CVE_ID_PATTERN.fullmatch(cve_id)
                if isinstance(cve_id, str)
                else None
            )
            if cve_match is None or cve_id in seen:
                raise ValueError(f"Duplicate or invalid CVE id at {path}:{line_number}.")
            seen.add(cve_id)
            eligible = value.get("annotation_eligible")
            if type(eligible) is not bool:
                raise ValueError(f"Invalid annotation_eligible for {cve_id}.")
            if not eligible:
                if value.get("state_at_reconciliation") != "REJECTED":
                    raise ValueError(
                        f"Ineligible CVE has an unexpected current state: {cve_id}."
                    )
                continue
            published = _parse_utc(
                value.get("current_date_published"),
                f"{cve_id}.current_date_published",
            )
            if eligible and self.date_start <= published < self.date_end:
                if value.get("state_at_reconciliation") != "PUBLISHED":
                    raise ValueError(f"Eligible CVE is not currently PUBLISHED: {cve_id}.")
                snapshot = value.get("reconciliation_snapshot_sha")
                record_path = value.get("reconciliation_record_path")
                pure_path = (
                    PurePosixPath(record_path)
                    if isinstance(record_path, str)
                    else None
                )
                assert cve_match is not None
                year, sequence = cve_match.groups()
                expected_record_path = (
                    f"cves/{year}/{int(sequence) // 1000}xxx/{cve_id}.json"
                )
                if (
                    snapshot != self.reconciliation_snapshot_sha
                    or pure_path is None
                    or pure_path.is_absolute()
                    or not pure_path.parts
                    or pure_path.parts[0] != "cves"
                    or any(part in {"", ".", ".."} for part in pure_path.parts)
                    or pure_path.suffix != ".json"
                    or pure_path.as_posix() != record_path
                    or record_path != expected_record_path
                ):
                    raise ValueError(
                        f"Eligible CVE reconciliation path/snapshot is invalid: {cve_id}."
                    )
                selected[cve_id] = value["current_date_published"]
                self.reconciliation_paths[cve_id] = record_path
        expected = self.manifest["artifacts"]["cve_index.jsonl"]["rows"]
        if len(seen) != expected:
            raise ValueError("Logical CVE index row closure failed.")
        return selected

    @staticmethod
    def _source_matches(row: Mapping[str, Any], source: Any) -> bool:
        return (
            source.status == row["status"]
            and source.parent == row["parent"]
            and source.language == row["language"]
            and source.old_path == row["old_path"]
            and source.new_path == row["new_path"]
            and (
                None if source.old_blob is None else (
                    source.old_blob.sha256,
                    source.old_blob.size,
                    source.old_blob.media_type,
                    source.old_blob.encoding,
                )
            )
            == _blob_identity(row["old_blob"], "source.old_blob")
            and (
                None if source.new_blob is None else (
                    source.new_blob.sha256,
                    source.new_blob.size,
                    source.new_blob.media_type,
                    source.new_blob.encoding,
                )
            )
            == _blob_identity(row["new_blob"], "source.new_blob")
        )

    def tasks(self, *, max_items: int | None = None) -> tuple[LogicalSourceTask, ...]:
        if max_items is not None and (type(max_items) is not int or max_items < 1):
            raise ValueError("max_items must be a positive integer when provided.")
        path = self.rollup_root / "source_file_index.jsonl"
        tasks: list[LogicalSourceTask] = []
        seen_associations: set[tuple[str, str, int, str]] = set()
        statuses: Counter[str] = Counter()
        selected_cves_with_source: set[str] = set()
        for line_number, row in _strict_jsonl(path):
            if set(row) != _SOURCE_FIELDS or row.get("schema_version") != ROLLUP_SOURCE_SCHEMA:
                raise ValueError(f"Invalid logical source row at {path}:{line_number}.")
            associations = row.get("sources")
            if not isinstance(associations, list) or not associations:
                raise ValueError(f"Logical source row has no associations at {path}:{line_number}.")
            for association in associations:
                if not isinstance(association, Mapping) or set(association) != _SOURCE_ASSOCIATION_FIELDS:
                    raise ValueError(f"Invalid source association at {path}:{line_number}.")
                cve_id = association["cve_id"]
                if cve_id not in self.selected_cves:
                    continue
                if association["annotation_eligible"] is not True or association["cve_disposition"] != "eligible":
                    raise ValueError(f"Selected CVE has an ineligible source association: {cve_id}.")
                source_run_id = association["source_run_id"]
                reader = self.readers.get(source_run_id)
                if reader is None:
                    raise ValueError(f"Unknown source acquisition in logical association: {source_run_id}.")
                evidence_id = association["evidence_id"]
                manifest = reader.store.read_manifest(evidence_id, verify_objects=False)
                if (
                    manifest.acquisition_run_id != source_run_id
                    or manifest.evidence_id != evidence_id
                    or manifest.cve_id != cve_id
                    or manifest.acquisition_status != "complete"
                    or manifest.resolved_commit is None
                ):
                    raise ValueError(f"Logical source association/manifest mismatch: {evidence_id}.")
                matches = [
                    index
                    for index, source in enumerate(manifest.source_files)
                    if self._source_matches(row, source)
                ]
                if len(matches) != 1:
                    raise ValueError(
                        "Logical source row does not uniquely identify its raw source file: "
                        f"{evidence_id}, matches={matches}."
                    )
                source_file_index = matches[0]
                key = (source_run_id, evidence_id, source_file_index, cve_id)
                if key in seen_associations:
                    raise ValueError(f"Duplicate logical source association: {key}.")
                seen_associations.add(key)
                stable = json.dumps(key, separators=(",", ":"), ensure_ascii=False)
                logical_id = hashlib.sha256(stable.encode("utf-8")).hexdigest()
                source_task = SourceTask(
                    task_id=logical_id,
                    evidence_id=evidence_id,
                    cve_id=cve_id,
                    repository=manifest.repository_url,
                    fix_commit=manifest.resolved_commit,
                    source_file_index=source_file_index,
                )
                tasks.append(
                    LogicalSourceTask(
                        logical_task_id=logical_id,
                        cve_id=cve_id,
                        date_published=self.selected_cves[cve_id],
                        source_run_id=source_run_id,
                        source_task=source_task,
                        status=row["status"],
                        old_path=row["old_path"],
                        new_path=row["new_path"],
                        reconciliation_snapshot_sha=self.reconciliation_snapshot_sha,
                        reconciliation_record_path=self.reconciliation_paths[cve_id],
                    )
                )
                statuses[row["status"]] += 1
                selected_cves_with_source.add(cve_id)
        ordered = tuple(sorted(tasks, key=lambda item: item.sort_key))
        self.scope_counts = {
            "eligible_cves": len(self.selected_cves),
            "cves_with_source_evidence": len(selected_cves_with_source),
            "cves_without_source_evidence": len(
                set(self.selected_cves) - selected_cves_with_source
            ),
            "source_associations": len(ordered),
            "source_status": dict(sorted(statuses.items())),
        }
        return ordered if max_items is None else ordered[:max_items]


__all__ = [
    "LogicalRollupReader",
    "LogicalSourceTask",
    "ReconciliationCveRecord",
]
