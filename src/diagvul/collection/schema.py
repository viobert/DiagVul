from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import re
from typing import Any, Mapping
from urllib.parse import urlparse


FUNCTION_PAIR_FIELDS = (
    "id",
    "source_id",
    "split",
    "project",
    "cwe_id",
    "code",
    "fixed_code",
    "lines",
    "description",
    "label",
)
VALID_SPLITS = frozenset({"all", "train", "valid", "test"})
VALID_LANGUAGES = frozenset({"c", "cpp"})
VALID_FAILURE_STAGES = frozenset(
    {
        "candidate",
        "cvelist",
        "nvd",
        "reference",
        "repository",
        "diff",
        "extract",
        "validate",
        "write",
    }
)
CVE_PATTERN = re.compile(r"^CVE-\d{4}-\d{4,}$")
CWE_PATTERN = re.compile(r"^CWE-[1-9]\d*$")
COMMIT_PATTERN = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
FAILURE_CODE_PATTERN = re.compile(r"^[a-z][a-z0-9_]{1,63}$")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _require_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"`{field}` must be a non-empty string.")
    return value.strip()


def _validate_utc_timestamp(value: str, field: str) -> str:
    text = _require_string(value, field)
    normalized = f"{text[:-1]}+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"`{field}` is not an ISO-8601 datetime: {value!r}.") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"`{field}` must include a timezone.")
    if parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError(f"`{field}` must be expressed in UTC.")
    return text


def _validate_https_url(value: str, field: str) -> str:
    text = _require_string(value, field)
    parsed = urlparse(text)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"`{field}` must be an absolute HTTPS URL: {value!r}.")
    return text


@dataclass(frozen=True, slots=True)
class FunctionPair:
    id: int
    source_id: str
    split: str
    project: str
    cwe_id: tuple[str, ...]
    code: str
    fixed_code: str
    lines: tuple[int, ...]
    description: str
    label: bool

    def __post_init__(self) -> None:
        if isinstance(self.cwe_id, list):
            object.__setattr__(self, "cwe_id", tuple(self.cwe_id))
        if isinstance(self.lines, list):
            object.__setattr__(self, "lines", tuple(self.lines))
        self.validate(final=False)

    def validate(self, *, final: bool = True) -> None:
        if type(self.id) is not int or self.id < (-1 if not final else 0):
            expectation = ">= 0" if final else ">= -1"
            raise ValueError(f"`id` must be an integer {expectation}, got {self.id!r}.")
        _require_string(self.source_id, "source_id")
        if self.split not in VALID_SPLITS:
            raise ValueError(f"Unsupported split `{self.split}`.")
        _require_string(self.project, "project")
        if not isinstance(self.cwe_id, tuple):
            raise ValueError("`cwe_id` must be a sequence of CWE identifiers.")
        if len(set(self.cwe_id)) != len(self.cwe_id):
            raise ValueError("`cwe_id` contains duplicates.")
        for cwe in self.cwe_id:
            if not isinstance(cwe, str) or not CWE_PATTERN.fullmatch(cwe):
                raise ValueError(f"Invalid CWE identifier: {cwe!r}.")
        if not isinstance(self.code, str) or not self.code.strip():
            raise ValueError("`code` must contain the complete vulnerable function.")
        if not isinstance(self.fixed_code, str) or not self.fixed_code.strip():
            raise ValueError("`fixed_code` must contain the complete fixed function.")
        if "\x00" in self.code or "\x00" in self.fixed_code:
            raise ValueError("Function source must not contain NUL bytes.")
        if self.code == self.fixed_code:
            raise ValueError("`code` and `fixed_code` must differ.")
        if not isinstance(self.lines, tuple) or not self.lines:
            raise ValueError("`lines` must contain at least one function-relative line.")
        if any(type(line) is not int or line < 1 for line in self.lines):
            raise ValueError("Every entry in `lines` must be a positive integer.")
        if tuple(sorted(set(self.lines))) != self.lines:
            raise ValueError("`lines` must be sorted and contain no duplicates.")
        code_line_count = len(self.code.splitlines())
        if self.lines[-1] > code_line_count:
            raise ValueError(
                f"Function-relative line {self.lines[-1]} exceeds code length "
                f"{code_line_count}."
            )
        _require_string(self.description, "description")
        if type(self.label) is not bool or not self.label:
            raise ValueError("A collected CVE function pair must have `label: true`.")

    def with_id(self, sample_id: int) -> FunctionPair:
        result = replace(self, id=sample_id)
        result.validate(final=True)
        return result

    def with_cwe_ids(self, cwe_ids: list[str] | tuple[str, ...]) -> FunctionPair:
        return replace(self, cwe_id=tuple(cwe_ids))

    def to_dict(self, *, final: bool = True) -> dict[str, Any]:
        self.validate(final=final)
        return {
            "id": self.id,
            "source_id": self.source_id,
            "split": self.split,
            "project": self.project,
            "cwe_id": list(self.cwe_id),
            "code": self.code,
            "fixed_code": self.fixed_code,
            "lines": list(self.lines),
            "description": self.description,
            "label": self.label,
        }

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any], *, final: bool = True
    ) -> FunctionPair:
        keys = tuple(value.keys())
        if set(keys) != set(FUNCTION_PAIR_FIELDS):
            missing = sorted(set(FUNCTION_PAIR_FIELDS) - set(keys))
            extra = sorted(set(keys) - set(FUNCTION_PAIR_FIELDS))
            raise ValueError(
                f"FunctionPair must have exactly ten fields; missing={missing}, extra={extra}."
            )
        cwes = value["cwe_id"]
        lines = value["lines"]
        if not isinstance(cwes, (list, tuple)):
            raise ValueError("`cwe_id` must be a JSON array.")
        if not isinstance(lines, (list, tuple)):
            raise ValueError("`lines` must be a JSON array.")
        result = cls(
            id=value["id"],
            source_id=value["source_id"],
            split=value["split"],
            project=value["project"],
            cwe_id=tuple(cwes),
            code=value["code"],
            fixed_code=value["fixed_code"],
            lines=tuple(lines),
            description=value["description"],
            label=value["label"],
        )
        result.validate(final=final)
        return result


@dataclass(frozen=True, slots=True)
class ArtifactProvenance:
    url: str
    retrieved_at: str
    sha256: str
    local_path: str
    etag: str | None = None

    def validate(self) -> None:
        _validate_https_url(self.url, "artifact.url")
        _validate_utc_timestamp(self.retrieved_at, "artifact.retrieved_at")
        if not SHA256_PATTERN.fullmatch(self.sha256):
            raise ValueError(f"Invalid artifact SHA-256: {self.sha256!r}.")
        _require_string(self.local_path, "artifact.local_path")
        if self.etag is not None and not self.etag.strip():
            raise ValueError("`artifact.etag` cannot be blank when present.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "url": self.url,
            "retrieved_at": self.retrieved_at,
            "sha256": self.sha256,
            "local_path": self.local_path,
            "etag": self.etag,
        }


@dataclass(frozen=True, slots=True)
class ProvenanceRecord:
    source_id: str
    cve_id: str
    repository_url: str
    fix_commit: str
    parent_commit: str
    file_path: str
    function_name: str
    language: str
    cvelist_snapshot_sha: str
    artifacts: tuple[ArtifactProvenance, ...]
    canonical_upstream_commit: str | None = None
    schema_version: str = "cvedata_collect.provenance.v1"

    def validate(self) -> None:
        _require_string(self.source_id, "provenance.source_id")
        if not CVE_PATTERN.fullmatch(self.cve_id):
            raise ValueError(f"Invalid CVE identifier: {self.cve_id!r}.")
        _validate_https_url(self.repository_url, "provenance.repository_url")
        if not COMMIT_PATTERN.fullmatch(self.fix_commit):
            raise ValueError(f"Fix commit must be a full Git hash: {self.fix_commit!r}.")
        if not COMMIT_PATTERN.fullmatch(self.parent_commit):
            raise ValueError(
                f"Parent commit must be a full Git hash: {self.parent_commit!r}."
            )
        if self.fix_commit == self.parent_commit:
            raise ValueError("Fix and parent commits must differ.")
        _require_string(self.file_path, "provenance.file_path")
        if self.file_path.startswith("/") or ".." in self.file_path.split("/"):
            raise ValueError("`provenance.file_path` must be repository-relative.")
        _require_string(self.function_name, "provenance.function_name")
        if self.language not in VALID_LANGUAGES:
            raise ValueError(f"Unsupported language: {self.language!r}.")
        if not COMMIT_PATTERN.fullmatch(self.cvelist_snapshot_sha):
            raise ValueError("CVE List snapshot must be a full Git hash.")
        if not self.artifacts:
            raise ValueError("Provenance must contain at least one raw artifact.")
        for artifact in self.artifacts:
            artifact.validate()
        if self.canonical_upstream_commit is not None and not COMMIT_PATTERN.fullmatch(
            self.canonical_upstream_commit
        ):
            raise ValueError("Canonical upstream commit must be a full Git hash.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "source_id": self.source_id,
            "cve_id": self.cve_id,
            "repository_url": self.repository_url,
            "fix_commit": self.fix_commit,
            "parent_commit": self.parent_commit,
            "canonical_upstream_commit": self.canonical_upstream_commit,
            "file_path": self.file_path,
            "function_name": self.function_name,
            "language": self.language,
            "cvelist_snapshot_sha": self.cvelist_snapshot_sha,
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
        }


@dataclass(frozen=True, slots=True)
class FailureRecord:
    task_key: str
    cve_id: str
    stage: str
    failure_code: str
    message: str
    retryable: bool
    attempt: int
    occurred_at: str
    url: str | None = None
    context: Mapping[str, Any] | None = None
    schema_version: str = "cvedata_collect.failure.v1"

    def validate(self) -> None:
        _require_string(self.task_key, "failure.task_key")
        if not CVE_PATTERN.fullmatch(self.cve_id):
            raise ValueError(f"Invalid CVE identifier: {self.cve_id!r}.")
        if self.stage not in VALID_FAILURE_STAGES:
            raise ValueError(f"Unsupported failure stage: {self.stage!r}.")
        if not FAILURE_CODE_PATTERN.fullmatch(self.failure_code):
            raise ValueError(f"Invalid failure code: {self.failure_code!r}.")
        _require_string(self.message, "failure.message")
        if type(self.retryable) is not bool:
            raise ValueError("`failure.retryable` must be boolean.")
        if type(self.attempt) is not int or self.attempt < 1:
            raise ValueError("`failure.attempt` must be a positive integer.")
        _validate_utc_timestamp(self.occurred_at, "failure.occurred_at")
        if self.url is not None:
            _validate_https_url(self.url, "failure.url")
        if self.context is not None and not isinstance(self.context, Mapping):
            raise ValueError("`failure.context` must be a mapping when present.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "task_key": self.task_key,
            "cve_id": self.cve_id,
            "stage": self.stage,
            "failure_code": self.failure_code,
            "message": self.message,
            "retryable": self.retryable,
            "attempt": self.attempt,
            "occurred_at": self.occurred_at,
            "url": self.url,
            "context": dict(self.context or {}),
        }
