from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import tempfile
from typing import Any, Iterable, Iterator, Mapping
import uuid

from .schema import FailureRecord, FunctionPair, ProvenanceRecord, utc_now_iso


RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
GIT_SHA_PATTERN = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
FINGERPRINT_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")
ITEM_STATUSES = frozenset({"accepted", "rejected", "retryable"})
MANIFEST_SCHEMA_VERSION = "cvedata_collect.run_manifest.v1"
CHECKPOINT_SCHEMA_VERSION = "cvedata_collect.checkpoint.v1"
RESUME_IDENTITY_FIELDS = (
    "schema_version",
    "run_id",
    "config_fingerprint",
    "cvelist_snapshot_sha",
    "target_samples",
    "max_candidates",
)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def _fsync_directory(path: Path) -> None:
    if os.name != "posix":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(Path(path), text.encode("utf-8"))


def atomic_write_json(path: Path, value: Any) -> None:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        default=_json_default,
    )
    atomic_write_text(Path(path), f"{payload}\n")


def atomic_write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    count = 0
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                if not isinstance(row, Mapping):
                    raise TypeError(f"JSONL row {count} is not a mapping.")
                handle.write(
                    json.dumps(
                        dict(row),
                        ensure_ascii=False,
                        separators=(",", ":"),
                        default=_json_default,
                    )
                )
                handle.write("\n")
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)
    return count


def read_json_object(path: Path) -> dict[str, Any]:
    path = Path(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"Blank JSONL row at {path}:{line_number}.")
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"JSONL row is not an object at {path}:{line_number}.")
            result.append(value)
    return result


@dataclass(frozen=True, slots=True)
class CollectionLayout:
    data_root: Path

    def __post_init__(self) -> None:
        if not self.data_root.is_absolute():
            raise ValueError(f"Collection data root must be absolute: {self.data_root}")

    @property
    def raw_cvelist(self) -> Path:
        return self.data_root / "raw" / "cvelist"

    @property
    def raw_nvd(self) -> Path:
        return self.data_root / "raw" / "nvd"

    @property
    def raw_patches(self) -> Path:
        return self.data_root / "raw" / "patches"

    @property
    def repository_cache(self) -> Path:
        return self.data_root / "cache" / "repositories"

    def run(self, run_id: str) -> RunLayout:
        return RunLayout(self.data_root, run_id)


@dataclass(frozen=True, slots=True)
class RunLayout:
    data_root: Path
    run_id: str

    def __post_init__(self) -> None:
        if not self.data_root.is_absolute():
            raise ValueError(f"Collection data root must be absolute: {self.data_root}")
        if not RUN_ID_PATTERN.fullmatch(self.run_id):
            raise ValueError(
                "Run id must contain only letters, digits, `.`, `_`, or `-`, "
                "must not begin with punctuation, and must be <= 128 characters."
            )

    @property
    def run_root(self) -> Path:
        return self.data_root / "runs" / self.run_id

    @property
    def manifest(self) -> Path:
        return self.run_root / "run_manifest.json"

    @property
    def checkpoint(self) -> Path:
        return self.run_root / "checkpoint.json"

    @property
    def lock(self) -> Path:
        return self.run_root / "run.lock"

    @property
    def interim_root(self) -> Path:
        return self.data_root / "interim" / self.run_id

    def item_dir(self, status: str) -> Path:
        if status not in ITEM_STATUSES:
            raise ValueError(f"Unsupported item status: {status!r}.")
        return self.interim_root / status

    @property
    def processed_root(self) -> Path:
        return self.data_root / "processed" / self.run_id

    @property
    def function_pairs_jsonl(self) -> Path:
        return self.processed_root / "function_pairs.jsonl"

    @property
    def provenance_jsonl(self) -> Path:
        return self.processed_root / "provenance.jsonl"

    @property
    def summary(self) -> Path:
        return self.processed_root / "summary.json"

    def create_directories(self) -> None:
        for path in (
            self.run_root,
            *(self.item_dir(status) for status in sorted(ITEM_STATUSES)),
            self.processed_root,
        ):
            path.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True, slots=True)
class RunCheckpoint:
    run_id: str
    candidate_cursor: int
    attempted_candidates: int
    accepted_samples: int
    rejected_candidates: int
    retryable_errors: int
    updated_at: str
    schema_version: str = CHECKPOINT_SCHEMA_VERSION

    def validate(self) -> None:
        if not RUN_ID_PATTERN.fullmatch(self.run_id):
            raise ValueError(f"Invalid checkpoint run id: {self.run_id!r}.")
        for field, value in (
            ("candidate_cursor", self.candidate_cursor),
            ("attempted_candidates", self.attempted_candidates),
            ("accepted_samples", self.accepted_samples),
            ("rejected_candidates", self.rejected_candidates),
            ("retryable_errors", self.retryable_errors),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"Checkpoint `{field}` must be a non-negative integer.")
        if self.candidate_cursor < self.attempted_candidates:
            raise ValueError("Checkpoint cursor cannot precede attempted candidate count.")
        if self.schema_version != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError(f"Unsupported checkpoint schema: {self.schema_version!r}.")
        normalized = (
            f"{self.updated_at[:-1]}+00:00"
            if isinstance(self.updated_at, str) and self.updated_at.endswith("Z")
            else self.updated_at
        )
        try:
            parsed = datetime.fromisoformat(normalized)
        except (TypeError, ValueError) as exc:
            raise ValueError("Checkpoint `updated_at` must be an ISO-8601 timestamp.") from exc
        if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
            raise ValueError("Checkpoint `updated_at` must be expressed in UTC.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "candidate_cursor": self.candidate_cursor,
            "attempted_candidates": self.attempted_candidates,
            "accepted_samples": self.accepted_samples,
            "rejected_candidates": self.rejected_candidates,
            "retryable_errors": self.retryable_errors,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> RunCheckpoint:
        result = cls(
            schema_version=value.get("schema_version", ""),
            run_id=value.get("run_id", ""),
            candidate_cursor=value.get("candidate_cursor"),
            attempted_candidates=value.get("attempted_candidates"),
            accepted_samples=value.get("accepted_samples"),
            rejected_candidates=value.get("rejected_candidates"),
            retryable_errors=value.get("retryable_errors"),
            updated_at=value.get("updated_at", ""),
        )
        result.validate()
        return result


class RunStorage:
    def __init__(self, layout: RunLayout) -> None:
        self.layout = layout

    def initialize(self, manifest: Mapping[str, Any], *, resume: bool) -> dict[str, Any]:
        payload = dict(manifest)
        payload.setdefault("schema_version", MANIFEST_SCHEMA_VERSION)
        required = set(RESUME_IDENTITY_FIELDS)
        missing = sorted(required - set(payload))
        if missing:
            raise ValueError(f"Run manifest is missing identity fields: {missing}")
        if payload["schema_version"] != MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"Unsupported run manifest schema: {payload['schema_version']!r}.")
        if payload["run_id"] != self.layout.run_id:
            raise ValueError("Run manifest id does not match storage layout.")
        if not FINGERPRINT_PATTERN.fullmatch(str(payload["config_fingerprint"])):
            raise ValueError("Run manifest has an invalid config fingerprint.")
        if not GIT_SHA_PATTERN.fullmatch(str(payload["cvelist_snapshot_sha"])):
            raise ValueError("Run manifest requires a full CVE List Git snapshot hash.")
        for field in ("target_samples", "max_candidates"):
            if type(payload[field]) is not int or payload[field] < 1:
                raise ValueError(f"Run manifest `{field}` must be a positive integer.")
        if payload["max_candidates"] < payload["target_samples"]:
            raise ValueError("Run manifest max_candidates must cover target_samples.")

        self.layout.create_directories()
        if self.layout.manifest.exists():
            if not resume:
                raise FileExistsError(
                    f"Run already exists; pass --resume or choose a new id: {self.layout.run_id}"
                )
            existing = read_json_object(self.layout.manifest)
            mismatches = {
                field: {"existing": existing.get(field), "current": payload.get(field)}
                for field in RESUME_IDENTITY_FIELDS
                if existing.get(field) != payload.get(field)
            }
            if mismatches:
                raise ValueError(
                    "Cannot resume with a different collection contract: "
                    f"{mismatches}"
                )
            return existing
        if resume:
            raise FileNotFoundError(
                f"Cannot resume because run manifest is missing: {self.layout.manifest}"
            )
        payload.setdefault("created_at", utc_now_iso())
        atomic_write_json(self.layout.manifest, payload)
        return payload

    @contextmanager
    def acquire_lock(self) -> Iterator[None]:
        self.layout.run_root.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex
        payload = {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "created_at": utc_now_iso(),
            "token": token,
        }
        try:
            descriptor = os.open(
                self.layout.lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
            )
        except FileExistsError as exc:
            raise FileExistsError(
                f"Run is locked: {self.layout.lock}. Inspect it before removing a stale lock."
            ) from exc
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            yield
        finally:
            try:
                current = read_json_object(self.layout.lock)
                if current.get("token") != token:
                    raise RuntimeError("Run lock ownership changed while the process was active.")
                self.layout.lock.unlink()
            finally:
                _fsync_directory(self.layout.run_root)

    def read_checkpoint(self) -> RunCheckpoint | None:
        if not self.layout.checkpoint.exists():
            return None
        checkpoint = RunCheckpoint.from_mapping(read_json_object(self.layout.checkpoint))
        if checkpoint.run_id != self.layout.run_id:
            raise ValueError("Checkpoint run id does not match storage layout.")
        return checkpoint

    def write_checkpoint(self, checkpoint: RunCheckpoint) -> None:
        if checkpoint.run_id != self.layout.run_id:
            raise ValueError("Checkpoint run id does not match storage layout.")
        atomic_write_json(self.layout.checkpoint, checkpoint.to_dict())

    def write_item(self, status: str, item_key: str, payload: Mapping[str, Any]) -> Path:
        if status not in ITEM_STATUSES:
            raise ValueError(f"Unsupported item status: {status!r}.")
        if not item_key.strip():
            raise ValueError("Item key must not be empty.")
        digest = hashlib.sha256(item_key.encode("utf-8")).hexdigest()
        path = self.layout.item_dir(status) / f"{digest}.json"
        document = {"item_key": item_key, **dict(payload)}
        atomic_write_json(path, document)
        return path

    def write_failure(self, failure: FailureRecord) -> Path:
        status = "retryable" if failure.retryable else "rejected"
        return self.write_item(status, failure.task_key, failure.to_dict())

    def write_function_pairs(self, pairs: Iterable[FunctionPair]) -> int:
        rows: list[dict[str, Any]] = []
        ids: set[int] = set()
        source_ids: set[str] = set()
        for pair in pairs:
            row = pair.to_dict(final=True)
            if pair.id in ids:
                raise ValueError(f"Duplicate sample id: {pair.id}")
            if pair.source_id in source_ids:
                raise ValueError(f"Duplicate source_id: {pair.source_id}")
            ids.add(pair.id)
            source_ids.add(pair.source_id)
            rows.append(row)
        if not rows:
            raise ValueError("Refusing to write an empty function-pair dataset.")
        if ids != set(range(len(rows))):
            raise ValueError("Final sample ids must be contiguous and start at zero.")
        return atomic_write_jsonl(self.layout.function_pairs_jsonl, rows)

    def write_provenance(self, records: Iterable[ProvenanceRecord]) -> int:
        rows = [record.to_dict() for record in records]
        if not rows:
            raise ValueError("Refusing to write empty provenance.")
        return atomic_write_jsonl(self.layout.provenance_jsonl, rows)
