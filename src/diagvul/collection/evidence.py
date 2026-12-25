"""Immutable, content-addressed storage for raw CVE commit evidence.

The evidence layer is deliberately independent from collection policy and from
the final dataset schema.  Objects are written first and an immutable manifest
is published last.  A crash between those operations can therefore leave only
harmless orphan objects; repeating the operation is idempotent.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit


EVIDENCE_SCHEMA_VERSION = "cvedata_collect.evidence_manifest.v3"
ACQUISITION_STATUSES = frozenset(
    {"complete", "metadata_only", "retryable_incomplete", "permanent_failure"}
)
REFERENCE_PROVIDERS = frozenset({"github", "gitlab", "kernel"})
LANGUAGES = frozenset({"c", "cpp"})
PATCH_SCOPES = frozenset({"c_cpp_changed_paths", "none"})

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_FULL_GIT_SHA = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
_REQUESTED_GIT_SHA = re.compile(r"^(?:[0-9a-f]{7,40}|[0-9a-f]{64})$")
_CVE_ID = re.compile(r"^CVE-\d{4}-\d{4,}$")
_ERROR_CODE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_FILE_STATUS = re.compile(r"^[ACDMRTUXB](?:\d{1,3})?$")
_C_SUFFIXES = frozenset({".c"})
_CPP_SUFFIXES = frozenset(
    {".cc", ".cpp", ".cxx", ".c++", ".h", ".hh", ".hpp", ".hxx", ".inl"}
)


class EvidenceError(RuntimeError):
    """Base class for evidence schema and storage failures."""


class EvidenceSchemaError(EvidenceError, ValueError):
    """Raised when a manifest violates the strict evidence contract."""


class EvidenceObjectError(EvidenceError):
    """Raised when a CAS object is missing, unsafe, or corrupted."""


class EvidenceManifestConflict(EvidenceError):
    """Raised when an immutable manifest id already names different evidence."""


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], field: str
) -> None:
    missing = sorted(expected - set(value))
    extra = sorted(set(value) - expected)
    if missing or extra:
        raise EvidenceSchemaError(
            f"`{field}` has an invalid shape; missing={missing}, extra={extra}."
        )


def _require_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvidenceSchemaError(f"`{field}` must be a non-empty string.")
    if "\x00" in value:
        raise EvidenceSchemaError(f"`{field}` must not contain NUL bytes.")
    return value


def _require_https_url(value: Any, field: str) -> str:
    text = _require_string(value, field)
    try:
        parsed = urlsplit(text)
        port = parsed.port
    except ValueError as exc:
        raise EvidenceSchemaError(f"`{field}` is not a valid HTTPS URL.") from exc
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or port not in (None, 443)
        or parsed.fragment
    ):
        raise EvidenceSchemaError(
            f"`{field}` must be an absolute credential-free HTTPS URL."
        )
    return text


def _require_utc_timestamp(value: Any, field: str) -> str:
    text = _require_string(value, field)
    normalized = f"{text[:-1]}+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise EvidenceSchemaError(f"`{field}` must be an ISO-8601 timestamp.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise EvidenceSchemaError(f"`{field}` must be expressed in UTC.")
    return text


def _require_repository_path(value: Any, field: str) -> str:
    text = _require_string(value, field)
    path = PurePosixPath(text)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise EvidenceSchemaError(f"`{field}` must be a safe repository-relative path.")
    return text


def _validate_json_value(value: Any, field: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise EvidenceSchemaError(f"`{field}` contains a non-finite number.")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{field}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise EvidenceSchemaError(f"`{field}` contains a non-string object key.")
            _validate_json_value(item, f"{field}.{key}")
        return
    raise EvidenceSchemaError(
        f"`{field}` contains non-JSON value of type {type(value).__name__}."
    )


@dataclass(frozen=True, slots=True)
class ArtifactRef:
    """Portable reference to one immutable object in the evidence CAS."""

    sha256: str
    size: int
    media_type: str
    encoding: str | None = None

    def validate(self) -> None:
        if not isinstance(self.sha256, str) or not _SHA256.fullmatch(self.sha256):
            raise EvidenceSchemaError(f"Invalid artifact SHA-256: {self.sha256!r}.")
        if type(self.size) is not int or self.size < 0:
            raise EvidenceSchemaError("Artifact `size` must be a non-negative integer.")
        _require_string(self.media_type, "artifact.media_type")
        if self.encoding is not None:
            _require_string(self.encoding, "artifact.encoding")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "sha256": self.sha256,
            "size": self.size,
            "media_type": self.media_type,
            "encoding": self.encoding,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> ArtifactRef:
        if not isinstance(value, Mapping):
            raise EvidenceSchemaError("Artifact reference must be a JSON object.")
        _require_exact_keys(
            value, {"sha256", "size", "media_type", "encoding"}, "artifact"
        )
        result = cls(
            sha256=value["sha256"],
            size=value["size"],
            media_type=value["media_type"],
            encoding=value["encoding"],
        )
        result.validate()
        return result


@dataclass(frozen=True, slots=True)
class FileStatus:
    """One unfiltered entry from the commit's name-status diff."""

    parent: str | None
    status: str
    old_path: str | None
    new_path: str | None

    def validate(self) -> None:
        if self.parent is not None and (
            not isinstance(self.parent, str) or not _FULL_GIT_SHA.fullmatch(self.parent)
        ):
            raise EvidenceSchemaError(
                "File-status parent must be null or a full lowercase Git hash."
            )
        if not isinstance(self.status, str) or not _FILE_STATUS.fullmatch(self.status):
            raise EvidenceSchemaError(f"Invalid Git file status: {self.status!r}.")
        kind = self.status[0]
        if self.old_path is not None:
            _require_repository_path(self.old_path, "file_status.old_path")
        if self.new_path is not None:
            _require_repository_path(self.new_path, "file_status.new_path")
        if kind == "A":
            if self.old_path is not None or self.new_path is None:
                raise EvidenceSchemaError("Added files require only `new_path`.")
        elif kind == "D":
            if self.old_path is None or self.new_path is not None:
                raise EvidenceSchemaError("Deleted files require only `old_path`.")
        elif self.old_path is None or self.new_path is None:
            raise EvidenceSchemaError(
                f"Git status {self.status!r} requires both old and new paths."
            )

    @property
    def key(self) -> tuple[str | None, str, str | None, str | None]:
        return self.parent, self.status, self.old_path, self.new_path

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "parent": self.parent,
            "status": self.status,
            "old_path": self.old_path,
            "new_path": self.new_path,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> FileStatus:
        if not isinstance(value, Mapping):
            raise EvidenceSchemaError("File status must be a JSON object.")
        _require_exact_keys(
            value, {"parent", "status", "old_path", "new_path"}, "file_status"
        )
        result = cls(
            parent=value["parent"],
            status=value["status"],
            old_path=value["old_path"],
            new_path=value["new_path"],
        )
        result.validate()
        return result


@dataclass(frozen=True, slots=True)
class SourceBlobEvidence:
    """Complete vulnerable/fixed blobs for one C/C++ file in the raw diff."""

    parent: str | None
    status: str
    old_path: str | None
    new_path: str | None
    language: str
    old_blob: ArtifactRef | None
    new_blob: ArtifactRef | None

    def validate(self) -> None:
        if self.parent is not None and (
            not isinstance(self.parent, str) or not _FULL_GIT_SHA.fullmatch(self.parent)
        ):
            raise EvidenceSchemaError(
                "Source-file parent must be null or a full lowercase Git hash."
            )
        if not isinstance(self.status, str) or not _FILE_STATUS.fullmatch(self.status):
            raise EvidenceSchemaError(f"Invalid source file status: {self.status!r}.")
        kind = self.status[0]
        if self.old_path is not None:
            _require_repository_path(self.old_path, "source_file.old_path")
        if self.new_path is not None:
            _require_repository_path(self.new_path, "source_file.new_path")
        if kind == "A":
            if (
                self.old_path is not None
                or self.old_blob is not None
                or self.new_path is None
                or self.new_blob is None
            ):
                raise EvidenceSchemaError(
                    "Added source files require only `new_path` and `new_blob`."
                )
        elif kind == "D":
            if (
                self.old_path is None
                or self.old_blob is None
                or self.new_path is not None
                or self.new_blob is not None
            ):
                raise EvidenceSchemaError(
                    "Deleted source files require only `old_path` and `old_blob`."
                )
        elif (
            self.old_path is None
            or self.old_blob is None
            or self.new_path is None
            or self.new_blob is None
        ):
            raise EvidenceSchemaError(
                f"Git status {self.status!r} requires both old and new source blobs."
            )
        if self.language not in LANGUAGES:
            raise EvidenceSchemaError(f"Unsupported source language: {self.language!r}.")
        paths = tuple(
            path for path in (self.old_path, self.new_path) if path is not None
        )
        suffixes = {Path(path).suffix for path in paths}
        if self.language == "c":
            if any(suffix != ".c" for suffix in suffixes):
                raise EvidenceSchemaError("C source evidence must use `.c` paths.")
        else:
            if any(
                suffix != ".C" and suffix.lower() not in _CPP_SUFFIXES
                for suffix in suffixes
            ):
                raise EvidenceSchemaError(
                    "C++ source evidence has a path outside the supported suffixes."
                )
        for blob in (self.old_blob, self.new_blob):
            if blob is None:
                continue
            if not isinstance(blob, ArtifactRef):
                raise EvidenceSchemaError(
                    "Source blob references must be ArtifactRef objects or null."
                )
            blob.validate()
            if blob.encoding not in {None, "utf-8"}:
                raise EvidenceSchemaError(
                    "Source blob artifacts must use UTF-8 or leave encoding null."
                )

    @property
    def status_key(self) -> tuple[str | None, str, str | None, str | None]:
        return self.parent, self.status, self.old_path, self.new_path

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "parent": self.parent,
            "status": self.status,
            "old_path": self.old_path,
            "new_path": self.new_path,
            "language": self.language,
            "old_blob": None if self.old_blob is None else self.old_blob.to_dict(),
            "new_blob": None if self.new_blob is None else self.new_blob.to_dict(),
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> SourceBlobEvidence:
        if not isinstance(value, Mapping):
            raise EvidenceSchemaError("Source blob evidence must be a JSON object.")
        _require_exact_keys(
            value,
            {
                "parent",
                "status",
                "old_path",
                "new_path",
                "language",
                "old_blob",
                "new_blob",
            },
            "source_file",
        )
        old_blob = value["old_blob"]
        new_blob = value["new_blob"]
        result = cls(
            parent=value["parent"],
            status=value["status"],
            old_path=value["old_path"],
            new_path=value["new_path"],
            language=value["language"],
            old_blob=None if old_blob is None else ArtifactRef.from_mapping(old_blob),
            new_blob=None if new_blob is None else ArtifactRef.from_mapping(new_blob),
        )
        result.validate()
        return result


@dataclass(frozen=True, slots=True)
class AcquisitionFailure:
    stage: str
    code: str
    message: str
    retryable: bool
    context: Mapping[str, Any]

    def validate(self) -> None:
        _require_string(self.stage, "acquisition_error.stage")
        if not isinstance(self.code, str) or not _ERROR_CODE.fullmatch(self.code):
            raise EvidenceSchemaError(f"Invalid acquisition error code: {self.code!r}.")
        _require_string(self.message, "acquisition_error.message")
        if type(self.retryable) is not bool:
            raise EvidenceSchemaError("Acquisition error `retryable` must be boolean.")
        if not isinstance(self.context, Mapping):
            raise EvidenceSchemaError("Acquisition error `context` must be an object.")
        _validate_json_value(self.context, "acquisition_error.context")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "stage": self.stage,
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "context": dict(self.context),
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> AcquisitionFailure:
        if not isinstance(value, Mapping):
            raise EvidenceSchemaError("Acquisition error must be a JSON object.")
        _require_exact_keys(
            value, {"stage", "code", "message", "retryable", "context"}, "error"
        )
        result = cls(
            stage=value["stage"],
            code=value["code"],
            message=value["message"],
            retryable=value["retryable"],
            context=value["context"],
        )
        result.validate()
        return result


@dataclass(frozen=True, slots=True)
class EvidenceManifest:
    """Strict immutable manifest for one CVE commit reference acquisition."""

    evidence_id: str
    acquisition_run_id: str
    cve_id: str
    cvelist_snapshot_sha: str
    cve_record_artifact: ArtifactRef
    reference_url: str
    reference_provider: str
    reference_containers: tuple[str, ...]
    reference_tags: tuple[str, ...]
    repository_url: str
    requested_commit: str
    resolved_commit: str | None
    parents: tuple[str, ...]
    message_artifact: ArtifactRef | None
    patch_artifact: ArtifactRef | None
    patch_scope: str
    file_statuses: tuple[FileStatus, ...]
    source_files: tuple[SourceBlobEvidence, ...]
    acquisition_status: str
    error: AcquisitionFailure | None
    acquired_at: str
    schema_version: str = EVIDENCE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.parents, list):
            object.__setattr__(self, "parents", tuple(self.parents))
        if isinstance(self.file_statuses, list):
            object.__setattr__(self, "file_statuses", tuple(self.file_statuses))
        if isinstance(self.source_files, list):
            object.__setattr__(self, "source_files", tuple(self.source_files))
        self.validate()

    def validate(self) -> None:
        if self.schema_version != EVIDENCE_SCHEMA_VERSION:
            raise EvidenceSchemaError(
                f"Unsupported evidence schema {self.schema_version!r}; "
                f"expected {EVIDENCE_SCHEMA_VERSION!r}."
            )
        evidence_id = _require_string(self.evidence_id, "evidence_id")
        if len(evidence_id) > 512 or any(ord(character) < 32 for character in evidence_id):
            raise EvidenceSchemaError("`evidence_id` is too long or contains control bytes.")
        if (
            not isinstance(self.acquisition_run_id, str)
            or not _RUN_ID.fullmatch(self.acquisition_run_id)
        ):
            raise EvidenceSchemaError(
                f"Invalid acquisition run id: {self.acquisition_run_id!r}."
            )
        if not isinstance(self.cve_id, str) or not _CVE_ID.fullmatch(self.cve_id):
            raise EvidenceSchemaError(f"Invalid CVE identifier: {self.cve_id!r}.")
        if (
            not isinstance(self.cvelist_snapshot_sha, str)
            or not _FULL_GIT_SHA.fullmatch(self.cvelist_snapshot_sha)
        ):
            raise EvidenceSchemaError("CVE List snapshot must be a full lowercase Git hash.")
        self.cve_record_artifact.validate()
        if self.cve_record_artifact.media_type != "application/json":
            raise EvidenceSchemaError("CVE record artifact must use `application/json`.")
        if self.cve_record_artifact.encoding != "utf-8":
            raise EvidenceSchemaError("CVE record artifact must declare UTF-8 encoding.")
        _require_https_url(self.reference_url, "reference_url")
        if self.reference_provider not in REFERENCE_PROVIDERS:
            raise EvidenceSchemaError(
                f"Unsupported reference provider: {self.reference_provider!r}."
            )
        for field, values in (
            ("reference_containers", self.reference_containers),
            ("reference_tags", self.reference_tags),
        ):
            if not isinstance(values, tuple):
                raise EvidenceSchemaError(f"`{field}` must be a sequence.")
            for index, item in enumerate(values):
                _require_string(item, f"{field}[{index}]")
            if values != tuple(sorted(values)):
                raise EvidenceSchemaError(f"`{field}` must use deterministic order.")
            if len(set(values)) != len(values):
                raise EvidenceSchemaError(f"`{field}` contains duplicate values.")
        _require_https_url(self.repository_url, "repository_url")
        if (
            not isinstance(self.requested_commit, str)
            or not _REQUESTED_GIT_SHA.fullmatch(self.requested_commit)
        ):
            raise EvidenceSchemaError("Requested commit must be a lowercase Git hash.")
        if self.resolved_commit is not None and (
            not isinstance(self.resolved_commit, str)
            or not _FULL_GIT_SHA.fullmatch(self.resolved_commit)
        ):
            raise EvidenceSchemaError("Resolved commit must be a full lowercase Git hash.")
        if not isinstance(self.parents, tuple):
            raise EvidenceSchemaError("`parents` must be a sequence.")
        if len(set(self.parents)) != len(self.parents):
            raise EvidenceSchemaError("`parents` contains duplicate commits.")
        if any(not isinstance(item, str) or not _FULL_GIT_SHA.fullmatch(item) for item in self.parents):
            raise EvidenceSchemaError("Every parent must be a full lowercase Git hash.")
        if self.resolved_commit is None and self.parents:
            raise EvidenceSchemaError("Unresolved evidence cannot declare parent commits.")

        if self.message_artifact is not None:
            self.message_artifact.validate()
            if self.message_artifact.media_type != "text/plain":
                raise EvidenceSchemaError("Commit message artifact must use `text/plain`.")
            if self.message_artifact.encoding not in {None, "utf-8"}:
                raise EvidenceSchemaError(
                    "Commit message artifacts must use UTF-8 or leave encoding null."
                )
        if self.patch_artifact is not None:
            self.patch_artifact.validate()
        if self.patch_scope not in PATCH_SCOPES:
            raise EvidenceSchemaError(f"Unsupported patch scope: {self.patch_scope!r}.")
        if (self.patch_artifact is None) != (self.patch_scope == "none"):
            raise EvidenceSchemaError(
                "Patch artifact presence and patch scope are inconsistent."
            )

        if not isinstance(self.file_statuses, tuple) or not isinstance(self.source_files, tuple):
            raise EvidenceSchemaError("File evidence fields must be sequences.")
        for item in self.file_statuses:
            if not isinstance(item, FileStatus):
                raise EvidenceSchemaError("`file_statuses` contains a non-FileStatus item.")
            item.validate()
        for item in self.source_files:
            if not isinstance(item, SourceBlobEvidence):
                raise EvidenceSchemaError("`source_files` contains an invalid item.")
            item.validate()
        declared_parents = set(self.parents)
        for field, items in (
            ("file_statuses", self.file_statuses),
            ("source_files", self.source_files),
        ):
            for item in items:
                if self.parents:
                    if item.parent is None or item.parent not in declared_parents:
                        raise EvidenceSchemaError(
                            f"`{field}` parent must name one of the manifest parents."
                        )
                elif item.parent is not None:
                    raise EvidenceSchemaError(
                        f"Root-commit `{field}` entries must use a null parent."
                    )
        status_keys = [item.key for item in self.file_statuses]
        if len(set(status_keys)) != len(status_keys):
            raise EvidenceSchemaError("`file_statuses` contains duplicate entries.")
        source_keys = [item.status_key for item in self.source_files]
        if len(set(source_keys)) != len(source_keys):
            raise EvidenceSchemaError("`source_files` contains duplicate entries.")
        status_key_set = set(status_keys)
        missing_status = [key for key in source_keys if key not in status_key_set]
        if missing_status:
            raise EvidenceSchemaError(
                f"Source blob evidence has no matching file status: {missing_status}."
            )
        parent_order = {parent: index for index, parent in enumerate(self.parents)}

        def _parent_rank(parent: str | None) -> int:
            return -1 if parent is None else parent_order[parent]

        expected_status_order = sorted(
            status_keys,
            key=lambda item: (
                _parent_rank(item[0]),
                item[2] or "",
                item[3] or "",
                item[1],
            ),
        )
        if status_keys != expected_status_order:
            raise EvidenceSchemaError(
                "`file_statuses` must use deterministic parent and path order."
            )
        expected_source_order = sorted(
            source_keys,
            key=lambda item: (
                _parent_rank(item[0]),
                item[2] or "",
                item[3] or "",
                item[1],
            ),
        )
        if source_keys != expected_source_order:
            raise EvidenceSchemaError(
                "`source_files` must use deterministic parent and path order."
            )

        if self.acquisition_status not in ACQUISITION_STATUSES:
            raise EvidenceSchemaError(
                f"Unsupported acquisition status: {self.acquisition_status!r}."
            )
        if self.error is not None:
            if not isinstance(self.error, AcquisitionFailure):
                raise EvidenceSchemaError("`error` must be AcquisitionFailure or null.")
            self.error.validate()
        if self.acquisition_status in {"complete", "metadata_only"} and self.error is not None:
            raise EvidenceSchemaError("Successful acquisition statuses cannot contain an error.")
        if self.acquisition_status in {"retryable_incomplete", "permanent_failure"}:
            if self.error is None:
                raise EvidenceSchemaError("Failed acquisition statuses require an error.")
            expected_retryable = self.acquisition_status == "retryable_incomplete"
            if self.error.retryable is not expected_retryable:
                raise EvidenceSchemaError(
                    "Acquisition status and error retryability are inconsistent."
                )
        if self.acquisition_status == "complete":
            if self.resolved_commit is None:
                raise EvidenceSchemaError("Complete evidence requires a resolved commit.")
            if self.message_artifact is None or self.patch_artifact is None:
                raise EvidenceSchemaError(
                    "Complete evidence requires commit-message and selected-path patch artifacts."
                )
        if self.acquisition_status == "metadata_only":
            if self.resolved_commit is None or self.message_artifact is None:
                raise EvidenceSchemaError(
                    "Metadata-only evidence requires resolved commit metadata and message."
                )
            if self.patch_artifact is not None or self.file_statuses or self.source_files:
                raise EvidenceSchemaError(
                    "Metadata-only evidence cannot claim diff or source-blob completeness."
                )
        _require_utc_timestamp(self.acquired_at, "acquired_at")

    def artifact_refs(self) -> tuple[ArtifactRef, ...]:
        values: list[ArtifactRef] = [self.cve_record_artifact]
        if self.message_artifact is not None:
            values.append(self.message_artifact)
        if self.patch_artifact is not None:
            values.append(self.patch_artifact)
        for source in self.source_files:
            if source.old_blob is not None:
                values.append(source.old_blob)
            if source.new_blob is not None:
                values.append(source.new_blob)
        unique: dict[tuple[str, int], ArtifactRef] = {}
        for item in values:
            unique.setdefault((item.sha256, item.size), item)
        return tuple(unique.values())

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "evidence_id": self.evidence_id,
            "acquisition_run_id": self.acquisition_run_id,
            "cve_id": self.cve_id,
            "cvelist_snapshot_sha": self.cvelist_snapshot_sha,
            "cve_record_artifact": self.cve_record_artifact.to_dict(),
            "reference_url": self.reference_url,
            "reference_provider": self.reference_provider,
            "reference_containers": list(self.reference_containers),
            "reference_tags": list(self.reference_tags),
            "repository_url": self.repository_url,
            "requested_commit": self.requested_commit,
            "resolved_commit": self.resolved_commit,
            "parents": list(self.parents),
            "message_artifact": (
                None if self.message_artifact is None else self.message_artifact.to_dict()
            ),
            "patch_artifact": (
                None if self.patch_artifact is None else self.patch_artifact.to_dict()
            ),
            "patch_scope": self.patch_scope,
            "file_statuses": [item.to_dict() for item in self.file_statuses],
            "source_files": [item.to_dict() for item in self.source_files],
            "acquisition_status": self.acquisition_status,
            "error": None if self.error is None else self.error.to_dict(),
            "acquired_at": self.acquired_at,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> EvidenceManifest:
        if not isinstance(value, Mapping):
            raise EvidenceSchemaError("Evidence manifest must be a JSON object.")
        fields = {
            "schema_version",
            "evidence_id",
            "acquisition_run_id",
            "cve_id",
            "cvelist_snapshot_sha",
            "cve_record_artifact",
            "reference_url",
            "reference_provider",
            "reference_containers",
            "reference_tags",
            "repository_url",
            "requested_commit",
            "resolved_commit",
            "parents",
            "message_artifact",
            "patch_artifact",
            "patch_scope",
            "file_statuses",
            "source_files",
            "acquisition_status",
            "error",
            "acquired_at",
        }
        _require_exact_keys(value, fields, "evidence_manifest")
        for field in (
            "parents",
            "reference_containers",
            "reference_tags",
            "file_statuses",
            "source_files",
        ):
            if not isinstance(value[field], list):
                raise EvidenceSchemaError(f"`{field}` must be a JSON array.")
        message = value["message_artifact"]
        patch = value["patch_artifact"]
        error = value["error"]
        result = cls(
            schema_version=value["schema_version"],
            evidence_id=value["evidence_id"],
            acquisition_run_id=value["acquisition_run_id"],
            cve_id=value["cve_id"],
            cvelist_snapshot_sha=value["cvelist_snapshot_sha"],
            cve_record_artifact=ArtifactRef.from_mapping(value["cve_record_artifact"]),
            reference_url=value["reference_url"],
            reference_provider=value["reference_provider"],
            reference_containers=tuple(value["reference_containers"]),
            reference_tags=tuple(value["reference_tags"]),
            repository_url=value["repository_url"],
            requested_commit=value["requested_commit"],
            resolved_commit=value["resolved_commit"],
            parents=tuple(value["parents"]),
            message_artifact=(None if message is None else ArtifactRef.from_mapping(message)),
            patch_artifact=None if patch is None else ArtifactRef.from_mapping(patch),
            patch_scope=value["patch_scope"],
            file_statuses=tuple(FileStatus.from_mapping(item) for item in value["file_statuses"]),
            source_files=tuple(
                SourceBlobEvidence.from_mapping(item) for item in value["source_files"]
            ),
            acquisition_status=value["acquisition_status"],
            error=None if error is None else AcquisitionFailure.from_mapping(error),
            acquired_at=value["acquired_at"],
        )
        result.validate()
        return result


def _fsync_directory(path: Path) -> None:
    if os.name != "posix":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class EvidenceStore:
    """Content-addressed objects plus atomically published immutable manifests."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.objects_root = self.root / "objects" / "sha256"
        self.manifests_root = self.root / "manifests"
        self._verified_objects: set[
            tuple[str, str, int, int, int, int, int]
        ] = set()

    def object_path(self, sha256: str) -> Path:
        if not isinstance(sha256, str) or not _SHA256.fullmatch(sha256):
            raise EvidenceSchemaError(f"Invalid SHA-256 object id: {sha256!r}.")
        return self.objects_root / sha256[:2] / sha256

    def manifest_path(self, evidence_id: str) -> Path:
        _require_string(evidence_id, "evidence_id")
        digest = hashlib.sha256(evidence_id.encode("utf-8")).hexdigest()
        return self.manifests_root / digest[:2] / f"{digest}.json"

    def put_bytes(
        self,
        payload: bytes,
        *,
        media_type: str,
        encoding: str | None = None,
    ) -> ArtifactRef:
        if not isinstance(payload, bytes):
            raise TypeError("CAS payload must be bytes.")
        _require_string(media_type, "artifact.media_type")
        if encoding is not None:
            _require_string(encoding, "artifact.encoding")
        digest = hashlib.sha256(payload).hexdigest()
        reference = ArtifactRef(
            sha256=digest,
            size=len(payload),
            media_type=media_type,
            encoding=encoding,
        )
        path = self.object_path(digest)
        if path.exists() or path.is_symlink():
            self._verify_object(reference)
            return reference
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            dir=path.parent, prefix=f".{digest}.", suffix=".tmp"
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                self._verify_object(reference)
            else:
                _fsync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)
        self._verify_object(reference)
        return reference

    def put_text(self, text: str, *, media_type: str) -> ArtifactRef:
        if not isinstance(text, str):
            raise TypeError("Text artifact must be a string.")
        return self.put_bytes(
            text.encode("utf-8"), media_type=media_type, encoding="utf-8"
        )

    def _object_cache_key(
        self,
        reference: ArtifactRef,
        path: Path,
    ) -> tuple[str, str, int, int, int, int, int]:
        reference.validate()
        try:
            metadata = path.lstat()
        except FileNotFoundError as exc:
            raise EvidenceObjectError(
                f"Evidence object is missing: {reference.sha256}."
            ) from exc
        if not stat.S_ISREG(metadata.st_mode):
            raise EvidenceObjectError(f"Evidence object is not a regular file: {path}.")
        if metadata.st_size != reference.size:
            raise EvidenceObjectError(
                f"Evidence object size mismatch for {reference.sha256}: "
                f"expected {reference.size}, got {metadata.st_size}."
            )
        return (
            reference.sha256,
            str(path),
            metadata.st_dev,
            metadata.st_ino,
            metadata.st_size,
            metadata.st_mtime_ns,
            metadata.st_ctime_ns,
        )

    def _read_and_verify_uncached(
        self,
        reference: ArtifactRef,
        path: Path,
        before_key: tuple[str, str, int, int, int, int, int],
    ) -> bytes:
        try:
            payload = path.read_bytes()
        except OSError as exc:
            raise EvidenceObjectError(f"Unable to read evidence object: {path}.") from exc
        after_key = self._object_cache_key(reference, path)
        if after_key != before_key:
            raise EvidenceObjectError(
                f"Evidence object changed while it was being read: {path}."
            )
        if len(payload) != reference.size:
            raise EvidenceObjectError(
                f"Evidence object size mismatch for {reference.sha256}: "
                f"expected {reference.size}, got {len(payload)}."
            )
        actual = hashlib.sha256(payload).hexdigest()
        if actual != reference.sha256:
            raise EvidenceObjectError(
                f"Evidence object hash mismatch: expected {reference.sha256}, got {actual}."
            )
        self._verified_objects.add(before_key)
        return payload

    def _verify_object(self, reference: ArtifactRef) -> None:
        path = self.object_path(reference.sha256)
        cache_key = self._object_cache_key(reference, path)
        if cache_key in self._verified_objects:
            return
        self._read_and_verify_uncached(reference, path, cache_key)

    def _read_object(self, reference: ArtifactRef) -> bytes:
        path = self.object_path(reference.sha256)
        cache_key = self._object_cache_key(reference, path)
        if cache_key not in self._verified_objects:
            return self._read_and_verify_uncached(reference, path, cache_key)
        try:
            payload = path.read_bytes()
        except OSError as exc:
            raise EvidenceObjectError(f"Unable to read evidence object: {path}.") from exc
        after_key = self._object_cache_key(reference, path)
        if after_key != cache_key:
            raise EvidenceObjectError(
                f"Evidence object changed while it was being read: {path}."
            )
        if len(payload) != reference.size:
            raise EvidenceObjectError(
                f"Evidence object size mismatch for {reference.sha256}: "
                f"expected {reference.size}, got {len(payload)}."
            )
        return payload

    def read_bytes(self, reference: ArtifactRef) -> bytes:
        return self._read_object(reference)

    def read_text(self, reference: ArtifactRef) -> str:
        if reference.encoding != "utf-8":
            raise EvidenceObjectError("Text reads require an artifact declaring UTF-8.")
        payload = self._read_object(reference)
        try:
            return payload.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise EvidenceObjectError(
                f"Evidence object is not valid UTF-8: {reference.sha256}."
            ) from exc

    def verify_manifest_objects(self, manifest: EvidenceManifest) -> None:
        manifest.validate()
        for reference in manifest.artifact_refs():
            self._verify_object(reference)

    @staticmethod
    def _manifest_bytes(manifest: EvidenceManifest) -> bytes:
        payload = json.dumps(
            manifest.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return f"{payload}\n".encode("utf-8")

    def write_manifest(
        self, manifest: EvidenceManifest, *, verify_objects: bool = True
    ) -> Path:
        manifest.validate()
        if verify_objects:
            self.verify_manifest_objects(manifest)
        path = self.manifest_path(manifest.evidence_id)
        if path.exists() or path.is_symlink():
            existing = self._read_manifest_path(path, verify_objects=verify_objects)
            if existing.to_dict() != manifest.to_dict():
                raise EvidenceManifestConflict(
                    f"Evidence id already names a different immutable manifest: "
                    f"{manifest.evidence_id}."
                )
            return path
        payload = self._manifest_bytes(manifest)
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
            try:
                os.link(temporary, path)
            except FileExistsError:
                existing = self._read_manifest_path(
                    path, verify_objects=verify_objects
                )
                if existing.to_dict() != manifest.to_dict():
                    raise EvidenceManifestConflict(
                        "Concurrent writer published different evidence for "
                        f"{manifest.evidence_id}."
                    )
            else:
                _fsync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)
        return path

    def _read_manifest_path(
        self, path: Path, *, verify_objects: bool
    ) -> EvidenceManifest:
        try:
            metadata = path.lstat()
        except FileNotFoundError as exc:
            raise EvidenceObjectError(f"Evidence manifest is missing: {path}.") from exc
        if not stat.S_ISREG(metadata.st_mode):
            raise EvidenceObjectError(f"Evidence manifest is not a regular file: {path}.")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EvidenceSchemaError(f"Invalid evidence manifest JSON: {path}.") from exc
        manifest = EvidenceManifest.from_mapping(raw)
        if self.manifest_path(manifest.evidence_id) != path:
            raise EvidenceSchemaError(
                f"Manifest evidence id does not match its storage path: {path}."
            )
        if verify_objects:
            self.verify_manifest_objects(manifest)
        return manifest

    def read_manifest(
        self, evidence_id: str, *, verify_objects: bool = True
    ) -> EvidenceManifest:
        return self._read_manifest_path(
            self.manifest_path(evidence_id), verify_objects=verify_objects
        )

    def iter_manifests(self, *, verify_objects: bool = True) -> Iterable[EvidenceManifest]:
        if not self.manifests_root.exists():
            return
        for path in sorted(self.manifests_root.glob("*/*.json")):
            yield self._read_manifest_path(path, verify_objects=verify_objects)
