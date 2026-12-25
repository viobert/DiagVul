"""Fail-closed, offline audit for one completed candidate-build run."""

from __future__ import annotations

import argparse
import sys

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping, Sequence
import uuid

from diagvul.collection.evidence import EvidenceManifest
from diagvul.collection.source.extract import extract_candidate_inventory_isolated
from diagvul.collection.source.loader import AcquisitionReader, SourceTask
from diagvul.collection.source.rendering import (
    GPT2_TOKENIZER_REVISION,
    _render_side,
    build_tokenizer,
)
from diagvul.collection.source.schema import SourceBlock
from diagvul.collection.storage import atomic_write_json, atomic_write_jsonl
from diagvul.clean.tokenization import count_code_tokens
from diagvul.common.schema import REQUIRED_COLUMNS

from .config import CandidateBuildConfig
from .clusters import edit_signature_sha256, lineage_cluster_ids, repair_cluster_id
from .audited_scope import (
    audited_scope_policy_descriptor,
    audited_vul_scope_decision,
)
from .logical_loader import LogicalRollupReader
from .metadata import (
    CweClaim,
    MetadataClaims,
    extract_acquisition_description,
    extract_metadata_claims,
    extract_metadata_claims_from_manifest,
)
from .semantic_policy import (
    association_description_path_mismatch,
    extract_explicit_component_names,
    extract_explicit_source_paths,
    extract_strong_explicit_function_names,
    generic_fork_merge_commit_message,
    nonrepair_commit_message_issue,
    nonproduction_source_issue,
    source_path_is_bundled_dependency,
    source_path_risk_categories,
    symbol_is_explicitly_named,
    vul_association_explicit_component_matches,
    vul_association_is_dependency_bundle,
    vul_association_metadata_relevance_score,
    vul_association_negative_scope_issue,
    vul_association_neutral_alignment_callsite_issue,
    vul_association_nonexecutable_issue,
    vul_association_opaque_dependency_update_issue,
    vul_association_metadata_sort_key,
    vul_association_strong_function_matches,
)
from .pipeline import (
    ITEM_SCHEMA_VERSION,
    NONVUL_STATE_BACKUP_LIMIT,
    PIPELINE_SCHEMA_VERSION,
    PROVENANCE_SCHEMA_VERSION,
    RUN_MANIFEST_SCHEMA_VERSION,
    candidate_build_implementation_sha256,
)
from .source_roles import (
    SOURCE_ROLE_ISSUE_CODE,
    SourceRoleResult,
    build_source_role_decisions,
    source_role_review_issue,
)


AUDIT_SCHEMA_VERSION = "cvedata_collect.candidate_build.audit.v5"
SAMPLE_SCHEMA_VERSION = "cvedata_collect.candidate_build.audit_sample.v2"
REVIEW_SCHEMA_VERSION = "cvedata_collect.candidate_build.automatic_review.v2"
FIXED_SAMPLE_SEED = "diagvul-candidate-build-audit-v2"
GENERIC_MERGE_MASS_MIN_PAIRS = 10
GENERIC_MERGE_MASS_MIN_CPP_FILES = 10
GENERIC_MERGE_ANCHOR_MIN_PAIRS = 2
GENERIC_MERGE_ANCHOR_MIN_CPP_FILES = 4
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
BARE_SHA256 = re.compile(r"^[0-9a-f]{64}$")
CVE_ID_PATTERN = re.compile(r"^CVE-\d{4}-\d{4,}$")
CWE_ID_PATTERN = re.compile(r"^CWE-[1-9][0-9]*$")
FULL_GIT_SHA = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
REQUESTED_GIT_SHA = re.compile(r"^[0-9a-f]{7,64}$")
WINDOWS_SIGNATURE_MACROS = (
    "STDMETHODCALLTYPE",
    "_Inout_opt_",
    "_In_opt_",
    "_Out_opt_",
    "_Inout_",
    "_Out_",
    "_In_",
)
ProgressCallback = Callable[[str], None]

PROVENANCE_BASE_FIELDS = frozenset(
    {
        "schema_version",
        "source_id",
        "candidate_kind",
        "content_key_sha256",
        "code_sha256",
        "fixed_code_sha256",
        "token_count",
        "primary_association_index",
        "associations",
    }
)
VUL_PROVENANCE_CLUSTER_FIELDS = frozenset(
    {
        "edit_signature_sha256",
        "repair_cluster_id",
        "lineage_cluster_ids",
    }
)
ASSOCIATION_BASE_FIELDS = frozenset(
    {
        "logical_task_id",
        "cve_id",
        "date_published",
        "source_run_id",
        "evidence_id",
        "provider",
        "reference_url",
        "reference_containers",
        "reference_tags",
        "repository",
        "project",
        "cvelist_snapshot_sha",
        "cve_record_artifact_sha256",
        "reconciliation_snapshot_sha",
        "reconciliation_record_path",
        "reconciliation_record_sha256",
        "reconciliation_record_size",
        "requested_commit",
        "fix_commit",
        "parent_commit",
        "commit_message",
        "message_artifact_sha256",
        "evidence_changed_file_count",
        "evidence_source_file_count",
        "source_file_index",
        "language",
        "old_path",
        "new_path",
        "old_blob_sha256",
        "new_blob_sha256",
        "patch_artifact_sha256",
        "file_patch_sha256",
        "parser_compatibility",
        "isolation_issues",
    }
)
VUL_ASSOCIATION_FIELDS = ASSOCIATION_BASE_FIELDS | frozenset(
    {
        "candidate_kind",
        "group_index",
        "selected_block_ids",
        "blocks",
        "before_changed_original_lines",
        "after_changed_original_lines",
        "rendered_lines",
        "before_line_map",
        "after_line_map",
        "metadata",
    }
)
NONVUL_ASSOCIATION_FIELDS = ASSOCIATION_BASE_FIELDS | frozenset(
    {
        "candidate_kind",
        "block_id",
        "kind",
        "symbol",
        "direct_call_spellings",
        "before_range",
        "after_range",
        "unchanged_sha256",
    }
)
INTERIM_STATE_FIELDS = frozenset(
    {
        "schema_version",
        "logical_task_id",
        "source",
        "status",
        "vul_candidates",
        "nonvul_candidates",
        "nonvul_pool_total",
        "issues",
        "content_sha256",
    }
)
INTERIM_VUL_CANDIDATE_FIELDS = frozenset(
    {
        "code",
        "fixed_code",
        "lines",
        "description",
        "cwe_id",
        "project",
        "association",
    }
)
INTERIM_NONVUL_CANDIDATE_FIELDS = frozenset({"code", "project", "association"})
STATE_INVENTORY_SCHEMA_VERSION = (
    "cvedata_collect.candidate_build.state_inventory.v1"
)

_GENERATED_PATH = re.compile(
    r"(\.zep\.[ch]$|\.pb\.(?:cc|h)$|\.tab\.[ch]$|lex\.yy\.[ch]$|"
    r"(?:^|/)(?:generated|autogen)(?:/|$)|generated[_.-])"
)


class CandidateAuditError(RuntimeError):
    """A hard candidate audit gate failed."""


@dataclass(frozen=True, slots=True)
class _InputPaths:
    data_root: Path
    run_id: str

    @property
    def processed_root(self) -> Path:
        return self.data_root / "processed" / self.run_id

    @property
    def summary(self) -> Path:
        return self.processed_root / "summary.json"

    @property
    def records(self) -> Path:
        return self.processed_root / "records.jsonl"

    @property
    def provenance(self) -> Path:
        return self.processed_root / "provenance.jsonl"

    @property
    def review(self) -> Path:
        return self.processed_root / "review.jsonl"

    @property
    def annotation_manifest(self) -> Path:
        return self.processed_root / "annotation_manifest.jsonl"

    @property
    def hf_dataset(self) -> Path:
        return self.processed_root / "hf_dataset"

    @property
    def run_manifest(self) -> Path:
        return self.data_root / "runs" / self.run_id / "candidate_build_manifest.json"

    @property
    def items_root(self) -> Path:
        return self.data_root / "interim" / self.run_id / "candidate_build" / "items"


@dataclass(frozen=True, slots=True)
class _InterimStateFile:
    path: Path
    logical_task_id: str
    content_sha256: str


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_text(value: str) -> str:
    return _sha256_bytes(value.encode("utf-8"))


def _sha256_json(value: Any) -> str:
    return _sha256_bytes(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    )


def _regular_bytes(path: Path, field: str) -> bytes:
    try:
        before = path.lstat()
    except FileNotFoundError as exc:
        raise CandidateAuditError(f"Missing {field}: {path}.") from exc
    if not stat.S_ISREG(before.st_mode):
        raise CandidateAuditError(f"{field} is not a regular file: {path}.")
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise CandidateAuditError(f"Unable to read {field}: {path}.") from exc
    after = path.lstat()
    identity = lambda value: (
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )
    if identity(before) != identity(after):
        raise CandidateAuditError(f"{field} changed while it was read: {path}.")
    return payload


def _sha256_file(path: Path, field: str) -> str:
    return _sha256_bytes(_regular_bytes(path, field))


def audit_implementation_sha256() -> str:
    """Fingerprint the audit and every local module that can affect its verdict."""

    candidate_root = Path(__file__).resolve().parent
    extraction_root = candidate_root.parent / "source"
    source_root = candidate_root.parents[1]
    paths = [
        *(
            candidate_root / name
            for name in (
                "audit.py",
                "audited_scope.py",
                "clusters.py",
                "config.py",
                "logical_loader.py",
                "metadata.py",
                "pipeline.py",
                "semantic_policy.py",
                "source_roles.py",
            )
        ),
        extraction_root / "extract.py",
        extraction_root / "loader.py",
        extraction_root / "schema.py",
        extraction_root / "rendering.py",
        candidate_root.parent / "evidence.py",
        candidate_root.parent / "storage.py",
        source_root / "clean" / "tokenization.py",
        source_root / "common" / "schema.py",
    ]
    return _sha256_bytes(
        json.dumps(
            {
                str(path.relative_to(source_root)): _sha256_file(
                    path, "candidate audit implementation dependency"
                )
                for path in paths
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )


def _sha256_tree(path: Path) -> str:
    if not path.is_dir() or path.is_symlink():
        raise CandidateAuditError(f"HF dataset is not a regular directory: {path}.")
    digest = hashlib.sha256()
    for item in sorted(candidate for candidate in path.rglob("*") if candidate.is_file()):
        if item.is_symlink():
            raise CandidateAuditError(f"HF dataset contains a symlink: {item}.")
        relative = item.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(_regular_bytes(item, "HF dataset artifact"))
    return digest.hexdigest()


def _json_object(path: Path, field: str) -> dict[str, Any]:
    payload = _regular_bytes(path, field)
    try:
        value = json.loads(payload.decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CandidateAuditError(f"Invalid JSON in {field}: {path}.") from exc
    if not isinstance(value, dict):
        raise CandidateAuditError(f"{field} must contain a JSON object.")
    return value


def _jsonl(path: Path, field: str) -> list[dict[str, Any]]:
    payload = _regular_bytes(path, field)
    try:
        text = payload.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise CandidateAuditError(f"{field} is not UTF-8: {path}.") from exc
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            raise CandidateAuditError(f"Blank JSONL row at {path}:{line_number}.")
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CandidateAuditError(
                f"Invalid JSONL at {path}:{line_number}: {exc}."
            ) from exc
        if not isinstance(value, dict):
            raise CandidateAuditError(
                f"JSONL row is not an object at {path}:{line_number}."
            )
        rows.append(value)
    return rows


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CandidateAuditError(f"{field} must be an object.")
    return value


def _exact_fields(value: Mapping[str, Any], expected: frozenset[str], field: str) -> None:
    if set(value) != expected:
        missing = sorted(expected - set(value))
        extra = sorted(set(value) - expected)
        raise CandidateAuditError(
            f"{field} has invalid fields; missing={missing}, extra={extra}."
        )


def _json_normalized(value: Any, field: str) -> Any:
    """Return the exact JSON representation or fail on non-JSON values."""

    try:
        return json.loads(
            json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        )
    except (TypeError, ValueError) as exc:
        raise CandidateAuditError(f"{field} is not strict JSON data.") from exc


def _validate_isolation_issue(value: Any, field: str) -> dict[str, Any]:
    issue = _mapping(value, field)
    if set(issue) != {"code", "message", "review", "context"}:
        raise CandidateAuditError(f"{field} has invalid isolation issue fields.")
    if (
        not isinstance(issue["code"], str)
        or not issue["code"]
        or not isinstance(issue["message"], str)
        or not issue["message"]
        or issue["review"] is not True
    ):
        raise CandidateAuditError(f"{field} has invalid isolation issue values.")
    context = _mapping(issue["context"], f"{field}.context")
    if set(context) != {
        "scope",
        "hunk_indices",
        "before_changed_lines",
        "after_changed_lines",
        "cause_context",
    }:
        raise CandidateAuditError(f"{field}.context has invalid fields.")
    if context["scope"] not in {"hunk", "component"}:
        raise CandidateAuditError(f"{field}.context.scope is invalid.")
    hunk_indices = context["hunk_indices"]
    if (
        not isinstance(hunk_indices, list)
        or not hunk_indices
        or any(type(item) is not int or item < 0 for item in hunk_indices)
        or hunk_indices != sorted(set(hunk_indices))
    ):
        raise CandidateAuditError(f"{field}.context.hunk_indices is invalid.")
    _sorted_positive_lines(
        context["before_changed_lines"],
        f"{field}.context.before_changed_lines",
    )
    _sorted_positive_lines(
        context["after_changed_lines"],
        f"{field}.context.after_changed_lines",
    )
    if not context["before_changed_lines"] and not context["after_changed_lines"]:
        raise CandidateAuditError(f"{field} identifies no changed line.")
    _mapping(context["cause_context"], f"{field}.context.cause_context")
    return _json_normalized(dict(issue), field)


def _isolation_issue_sort_key(issue: Mapping[str, Any]) -> tuple[Any, ...]:
    context = issue["context"]
    return (
        tuple(context["hunk_indices"]),
        context["scope"],
        issue["code"],
        issue["message"],
    )


def _validate_isolation_issues(value: Any, field: str) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise CandidateAuditError(f"{field} must be an array.")
    issues = [
        _validate_isolation_issue(item, f"{field}[{index}]")
        for index, item in enumerate(value)
    ]
    if issues != sorted(issues, key=_isolation_issue_sort_key):
        raise CandidateAuditError(f"{field} is not in canonical order.")
    fingerprints = [_sha256_json(issue) for issue in issues]
    if len(fingerprints) != len(set(fingerprints)):
        raise CandidateAuditError(f"{field} contains duplicate issues.")
    return issues


def _sorted_positive_lines(value: Any, field: str, *, allow_empty: bool = True) -> list[int]:
    if not isinstance(value, list) or any(type(item) is not int or item < 1 for item in value):
        raise CandidateAuditError(f"{field} must contain positive integer lines.")
    if value != sorted(set(value)):
        raise CandidateAuditError(f"{field} must be sorted and unique.")
    if not allow_empty and not value:
        raise CandidateAuditError(f"{field} must not be empty.")
    return value


def _cwe_key(value: str) -> tuple[int, str]:
    return int(value.removeprefix("CWE-")), value


def _validate_record(record: Mapping[str, Any], expected_id: int) -> None:
    if list(record) != REQUIRED_COLUMNS:
        raise CandidateAuditError(
            f"Record {expected_id} fields differ from annotation contract."
        )
    if type(record["id"]) is not int or record["id"] != expected_id:
        raise CandidateAuditError("Candidate record ids must be contiguous integers.")
    for field in ("source_id", "split", "project", "code", "fixed_code", "description"):
        if not isinstance(record[field], str):
            raise CandidateAuditError(f"Record {expected_id} {field} must be a string.")
    if not record["source_id"] or record["split"] != "all" or not record["project"]:
        raise CandidateAuditError(f"Record {expected_id} identity/split is invalid.")
    if not record["code"].strip() or "\x00" in record["code"]:
        raise CandidateAuditError(f"Record {expected_id} code is empty or contains NUL.")
    cwes = record["cwe_id"]
    if not isinstance(cwes, list) or any(
        not isinstance(item, str) or not CWE_ID_PATTERN.fullmatch(item) for item in cwes
    ):
        raise CandidateAuditError(f"Record {expected_id} has invalid CWE identifiers.")
    if cwes != sorted(set(cwes), key=_cwe_key):
        raise CandidateAuditError(f"Record {expected_id} CWE identifiers are not canonical.")
    lines = _sorted_positive_lines(record["lines"], f"record[{expected_id}].lines")
    if any(line > len(record["code"].splitlines()) for line in lines):
        raise CandidateAuditError(f"Record {expected_id} lines are outside code.")
    if type(record["label"]) is not bool:
        raise CandidateAuditError(f"Record {expected_id} label must be boolean.")
    if record["label"]:
        if (
            not record["source_id"].startswith("fresh_cve_vul_")
            or not record["fixed_code"].strip()
            or record["fixed_code"] == record["code"]
            or not record["description"].strip()
        ):
            raise CandidateAuditError(f"Record {expected_id} violates vul invariants.")
    elif (
        not record["source_id"].startswith("fresh_cve_nonvul_")
        or record["fixed_code"]
        or record["cwe_id"]
        or record["lines"]
        or record["description"]
    ):
        raise CandidateAuditError(f"Record {expected_id} violates nonvul invariants.")


def _validate_hash(value: Any, field: str) -> str:
    if not isinstance(value, str) or not BARE_SHA256.fullmatch(value):
        raise CandidateAuditError(f"{field} must be a bare SHA-256 digest.")
    return value


def _validate_range(value: Any, field: str) -> tuple[int, int]:
    raw = _mapping(value, field)
    if set(raw) != {"start_line", "end_line"}:
        raise CandidateAuditError(f"{field} has invalid fields.")
    start, end = raw["start_line"], raw["end_line"]
    if type(start) is not int or type(end) is not int or start < 1 or end < start:
        raise CandidateAuditError(f"{field} is not a valid inclusive line range.")
    return start, end


def _validate_metadata_shape(value: Any, field: str) -> MetadataClaims:
    raw = _mapping(value, field)
    expected = {
        "description",
        "description_source",
        "description_artifact_sha256",
        "cwe_ids",
        "cwe_claims",
    }
    if set(raw) != expected:
        raise CandidateAuditError(f"{field} has invalid metadata fields.")
    claim_rows = raw["cwe_claims"]
    if not isinstance(claim_rows, list):
        raise CandidateAuditError(f"{field}.cwe_claims must be an array.")
    claims: list[CweClaim] = []
    try:
        for index, claim in enumerate(claim_rows):
            claim_map = _mapping(claim, f"{field}.cwe_claims[{index}]")
            if set(claim_map) != {"cwe_id", "source", "artifact_sha256"}:
                raise CandidateAuditError(
                    f"{field}.cwe_claims[{index}] has invalid fields."
                )
            claims.append(
                CweClaim(
                    cwe_id=claim_map["cwe_id"],
                    source=claim_map["source"],
                    artifact_sha256=claim_map["artifact_sha256"],
                )
            )
        cwe_ids = raw["cwe_ids"]
        if not isinstance(cwe_ids, list):
            raise CandidateAuditError(f"{field}.cwe_ids must be an array.")
        result = MetadataClaims(
            description=raw["description"],
            description_source=raw["description_source"],
            description_artifact_sha256=raw["description_artifact_sha256"],
            cwe_ids=tuple(cwe_ids),
            cwe_claims=tuple(claims),
        )
    except (TypeError, ValueError) as exc:
        raise CandidateAuditError(f"Invalid {field}: {exc}") from exc
    if result.to_dict() != dict(raw):
        raise CandidateAuditError(f"{field} is not in canonical persisted form.")
    return result


def _logical_task_id(association: Mapping[str, Any]) -> str:
    key = (
        association["source_run_id"],
        association["evidence_id"],
        association["source_file_index"],
        association["cve_id"],
    )
    stable = json.dumps(key, separators=(",", ":"), ensure_ascii=False)
    return _sha256_text(stable)


def _validate_association_base(
    association: Mapping[str, Any],
    *,
    kind: str,
    logical: LogicalRollupReader,
    manifest_cache: dict[tuple[str, str], EvidenceManifest],
) -> tuple[AcquisitionReader, EvidenceManifest, Any, Any]:
    expected = VUL_ASSOCIATION_FIELDS if kind == "vul" else NONVUL_ASSOCIATION_FIELDS
    _exact_fields(association, expected, f"{kind} association")
    if association["candidate_kind"] != kind:
        raise CandidateAuditError("Association candidate_kind differs from provenance.")
    cve_id = association["cve_id"]
    if not isinstance(cve_id, str) or not CVE_ID_PATTERN.fullmatch(cve_id):
        raise CandidateAuditError("Association has an invalid CVE id.")
    expected_date = logical.selected_cves.get(cve_id)
    if expected_date is None or association["date_published"] != expected_date:
        raise CandidateAuditError(
            f"Association CVE is outside the eligible audit interval: {cve_id}."
        )
    try:
        reconciliation = logical.read_reconciliation_cve(cve_id)
    except Exception as exc:
        raise CandidateAuditError(
            f"Association reconciliation record cannot be reloaded: {cve_id}."
        ) from exc
    if any(
        association.get(field) != value
        for field, value in reconciliation.descriptor().items()
    ):
        raise CandidateAuditError(
            f"Association reconciliation descriptor differs: {cve_id}."
        )
    source_run_id = association["source_run_id"]
    reader = logical.readers.get(source_run_id)
    if reader is None:
        raise CandidateAuditError(f"Association uses an unknown source run: {source_run_id}.")
    if not isinstance(association["logical_task_id"], str) or not BARE_SHA256.fullmatch(
        association["logical_task_id"]
    ):
        raise CandidateAuditError("Association logical_task_id is invalid.")
    if association["logical_task_id"] != _logical_task_id(association):
        raise CandidateAuditError("Association logical_task_id is not deterministic.")
    for field in (
        "old_blob_sha256",
        "new_blob_sha256",
        "patch_artifact_sha256",
        "file_patch_sha256",
    ):
        _validate_hash(association[field], f"association.{field}")
    if (
        type(association["source_file_index"]) is not int
        or association["source_file_index"] < 0
        or association["language"] not in {"c", "cpp"}
        or association["provider"] not in {"github", "gitlab", "kernel"}
        or not isinstance(association["old_path"], str)
        or not association["old_path"]
        or not isinstance(association["new_path"], str)
        or not association["new_path"]
        or not isinstance(association["project"], str)
        or not association["project"]
    ):
        raise CandidateAuditError("Association source identity fields are invalid.")
    if not FULL_GIT_SHA.fullmatch(str(association["fix_commit"])) or not FULL_GIT_SHA.fullmatch(
        str(association["parent_commit"])
    ):
        raise CandidateAuditError("Association commits are invalid.")
    tags = association["reference_tags"]
    if not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags):
        raise CandidateAuditError("Association reference_tags are invalid.")
    containers = association["reference_containers"]
    if (
        not isinstance(containers, list)
        or any(not isinstance(item, str) or not item for item in containers)
        or containers != sorted(set(containers))
        or not REQUESTED_GIT_SHA.fullmatch(str(association["requested_commit"]))
        or not FULL_GIT_SHA.fullmatch(str(association["cvelist_snapshot_sha"]))
        or not isinstance(association["commit_message"], str)
        or not association["commit_message"].strip()
        or type(association["evidence_changed_file_count"]) is not int
        or association["evidence_changed_file_count"] < 1
        or type(association["evidence_source_file_count"]) is not int
        or association["evidence_source_file_count"] < 1
    ):
        raise CandidateAuditError("Association commit/evidence context is invalid.")
    _validate_hash(
        association["cve_record_artifact_sha256"],
        "association.cve_record_artifact_sha256",
    )
    _validate_hash(
        association["message_artifact_sha256"],
        "association.message_artifact_sha256",
    )
    isolation_issues = _validate_isolation_issues(
        association["isolation_issues"],
        "association.isolation_issues",
    )
    if isolation_issues != association["isolation_issues"]:
        raise CandidateAuditError("Association isolation issues are not canonical JSON.")
    compatibility = association["parser_compatibility"]
    if not isinstance(compatibility, list) or any(
        token not in WINDOWS_SIGNATURE_MACROS for token in compatibility
    ):
        raise CandidateAuditError("Association parser_compatibility is invalid.")
    expected_compatibility = [
        token for token in WINDOWS_SIGNATURE_MACROS if token in set(compatibility)
    ]
    if compatibility != expected_compatibility:
        raise CandidateAuditError("Association parser_compatibility is not canonical.")

    cache_key = (source_run_id, association["evidence_id"])
    manifest = manifest_cache.get(cache_key)
    if manifest is None:
        try:
            manifest = reader.store.read_manifest(
                association["evidence_id"], verify_objects=False
            )
        except Exception as exc:
            raise CandidateAuditError(
                f"Unable to read association manifest: {association['evidence_id']}."
            ) from exc
        manifest_cache[cache_key] = manifest
    if (
        manifest.acquisition_run_id != source_run_id
        or manifest.evidence_id != association["evidence_id"]
        or manifest.cve_id != cve_id
        or manifest.acquisition_status != "complete"
        or manifest.reference_provider != association["provider"]
        or manifest.reference_url != association["reference_url"]
        or list(manifest.reference_containers) != containers
        or list(manifest.reference_tags) != tags
        or manifest.repository_url != association["repository"]
        or manifest.cvelist_snapshot_sha != association["cvelist_snapshot_sha"]
        or manifest.cve_record_artifact.sha256
        != association["cve_record_artifact_sha256"]
        or manifest.requested_commit != association["requested_commit"]
        or manifest.resolved_commit != association["fix_commit"]
        or manifest.message_artifact is None
        or manifest.message_artifact.sha256
        != association["message_artifact_sha256"]
        or len(manifest.file_statuses)
        != association["evidence_changed_file_count"]
        or len(manifest.source_files) != association["evidence_source_file_count"]
        or manifest.patch_artifact is None
        or manifest.patch_artifact.sha256 != association["patch_artifact_sha256"]
    ):
        raise CandidateAuditError(
            f"Association differs from evidence manifest: {association['evidence_id']}."
        )
    index = association["source_file_index"]
    if not 0 <= index < len(manifest.source_files):
        raise CandidateAuditError("Association source_file_index is outside manifest.")
    source = manifest.source_files[index]
    if (
        source.status != "M"
        or source.parent != association["parent_commit"]
        or source.language != association["language"]
        or source.old_path != association["old_path"]
        or source.new_path != association["new_path"]
        or source.old_blob is None
        or source.new_blob is None
        or source.old_blob.sha256 != association["old_blob_sha256"]
        or source.new_blob.sha256 != association["new_blob_sha256"]
    ):
        raise CandidateAuditError("Association differs from manifest source evidence.")
    _reject_non_first_parent_merge_delta(manifest, source.parent)
    return reader, manifest, source, reconciliation


def _validate_metadata_source(
    metadata: MetadataClaims,
    *,
    reader: AcquisitionReader,
    manifest: EvidenceManifest,
    reconciliation: Any,
    cache: dict[tuple[str, str, str, str, str], dict[str, Any]],
) -> None:
    fingerprint = _sha256_json(metadata.to_dict())
    key = (
        reader.acquisition_run_id,
        manifest.cve_id,
        manifest.cve_record_artifact.sha256,
        reconciliation.sha256,
        fingerprint,
    )
    observed = cache.get(key)
    if observed is None:
        try:
            acquisition_description = extract_acquisition_description(
                manifest,
                reader,
            )
        except Exception as exc:
            raise CandidateAuditError(
                f"Acquisition description cannot be reproduced for "
                f"{manifest.evidence_id}."
            ) from exc
        material = SimpleNamespace(
            task=SimpleNamespace(cve_id=manifest.cve_id),
            manifest=manifest,
            description=acquisition_description.description,
            description_source=acquisition_description.description_source,
        )
        try:
            observed = extract_metadata_claims(
                material,
                reader,
                reconciliation=reconciliation,
            ).to_dict()
        except Exception as exc:
            raise CandidateAuditError(
                f"Metadata claims cannot be reproduced for {manifest.evidence_id}."
            ) from exc
        cache[key] = observed
    if observed != metadata.to_dict():
        raise CandidateAuditError(
            f"Metadata claims differ from raw artifacts for {manifest.evidence_id}."
        )


def _render_vul_association(
    association: Mapping[str, Any],
    *,
    record: Mapping[str, Any],
) -> MetadataClaims:
    blocks_raw = association["blocks"]
    if not isinstance(blocks_raw, list) or not blocks_raw:
        raise CandidateAuditError("Vul association blocks must not be empty.")
    try:
        blocks = tuple(SourceBlock.from_mapping(item) for item in blocks_raw)
        code, before_map = _render_side(blocks, side="before")
        fixed_code, after_map = _render_side(blocks, side="after")
    except Exception as exc:
        raise CandidateAuditError("Vul association blocks cannot be re-rendered.") from exc
    selected = association["selected_block_ids"]
    if not isinstance(selected, list) or selected != [block.block_id for block in blocks]:
        raise CandidateAuditError("Vul selected_block_ids differ from persisted blocks.")
    if code != record["code"] or fixed_code != record["fixed_code"]:
        raise CandidateAuditError("Vul association re-render differs from final record.")
    if association["before_line_map"] != [item.to_dict() for item in before_map]:
        raise CandidateAuditError("Vul before_line_map differs from deterministic render.")
    if association["after_line_map"] != [item.to_dict() for item in after_map]:
        raise CandidateAuditError("Vul after_line_map differs from deterministic render.")
    before_changed = _sorted_positive_lines(
        association["before_changed_original_lines"],
        "association.before_changed_original_lines",
    )
    after_changed = _sorted_positive_lines(
        association["after_changed_original_lines"],
        "association.after_changed_original_lines",
    )
    if not before_changed and not after_changed:
        raise CandidateAuditError("Vul association contains no changed source line.")
    mapped_before = {
        item.original_line
        for item in before_map
        if not item.separator and item.original_line in set(before_changed)
    }
    if mapped_before != set(before_changed):
        raise CandidateAuditError("Vul changed lines are not fully represented in code.")
    rendered_lines = sorted(
        {
            item.rendered_line
            for item in before_map
            if not item.separator and item.original_line in set(before_changed)
        }
    )
    if association["rendered_lines"] != rendered_lines:
        raise CandidateAuditError("Vul rendered_lines differ from changed-line mapping.")
    if type(association["group_index"]) is not int or association["group_index"] < 0:
        raise CandidateAuditError("Vul group_index is invalid.")
    return _validate_metadata_shape(association["metadata"], "association.metadata")


def _validate_nonvul_association_internal(
    association: Mapping[str, Any], record: Mapping[str, Any]
) -> None:
    if (
        not isinstance(association["block_id"], str)
        or not association["block_id"]
        or association["kind"] not in {"function", "method"}
        or (
            association["symbol"] is not None
            and not isinstance(association["symbol"], str)
        )
    ):
        raise CandidateAuditError("Nonvul block identity is invalid.")
    direct_call_spellings = association["direct_call_spellings"]
    if (
        not isinstance(direct_call_spellings, list)
        or any(
            not isinstance(spelling, str) or not spelling
            for spelling in direct_call_spellings
        )
        or direct_call_spellings != sorted(set(direct_call_spellings))
    ):
        raise CandidateAuditError(
            "Nonvul direct_call_spellings must be sorted unique non-empty strings."
        )
    before_start, before_end = _validate_range(
        association["before_range"], "association.before_range"
    )
    after_start, after_end = _validate_range(
        association["after_range"], "association.after_range"
    )
    if before_end - before_start != after_end - after_start:
        raise CandidateAuditError("Nonvul before/after ranges have different lengths.")
    if before_end - before_start + 1 != len(record["code"].splitlines()):
        raise CandidateAuditError("Nonvul range length differs from record code.")
    if association["unchanged_sha256"] != _sha256_text(record["code"]):
        raise CandidateAuditError("Nonvul unchanged hash differs from record code.")


def _association_identity(association: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        association["source_run_id"],
        association["evidence_id"],
        association["source_file_index"],
        association["cve_id"],
        association.get("group_index"),
        association.get("block_id"),
    )


def _association_sort_key(association: Mapping[str, Any]) -> tuple[Any, ...]:
    if association.get("candidate_kind") == "vul":
        return vul_association_metadata_sort_key(association)
    before_range = association.get("before_range")
    before_start = (
        before_range.get("start_line", -1)
        if isinstance(before_range, Mapping)
        else -1
    )
    return (
        0,
        False,
        association.get("cve_id"),
        association.get("repository"),
        association.get("fix_commit"),
        association.get("old_path") or "",
        association.get("new_path") or "",
        association.get("group_index", -1),
        before_start,
        association.get("evidence_id"),
        association.get("logical_task_id"),
    )


def _validate_provenance(
    record: Mapping[str, Any],
    provenance: Mapping[str, Any],
    *,
    logical: LogicalRollupReader,
    tokenizer: Any,
    max_src_tokens: int,
    manifest_cache: dict[tuple[str, str], EvidenceManifest],
    metadata_cache: dict[tuple[str, str, str, str, str], dict[str, Any]],
    nonvul_metadata_cache: dict[tuple[str, str, str], MetadataClaims],
    isolation_reviews: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    kind = "vul" if record["label"] else "nonvul"
    expected_fields = (
        PROVENANCE_BASE_FIELDS | VUL_PROVENANCE_CLUSTER_FIELDS
        if kind == "vul"
        else PROVENANCE_BASE_FIELDS
    )
    _exact_fields(provenance, expected_fields, "provenance")
    if provenance["schema_version"] != PROVENANCE_SCHEMA_VERSION:
        raise CandidateAuditError("Unsupported candidate provenance schema.")
    if provenance["source_id"] != record["source_id"]:
        raise CandidateAuditError("Record/provenance source_id mismatch.")
    if provenance["candidate_kind"] != kind:
        raise CandidateAuditError("Record/provenance candidate kind mismatch.")
    code_sha = _sha256_text(record["code"])
    if provenance["code_sha256"] != code_sha:
        raise CandidateAuditError("Provenance code hash differs from record.")
    if kind == "vul":
        fixed_sha = _sha256_text(record["fixed_code"])
        content_key = _sha256_text(f"{record['code']}\0{record['fixed_code']}")
        if provenance["fixed_code_sha256"] != fixed_sha:
            raise CandidateAuditError("Provenance fixed-code hash differs from record.")
        edit_signature = edit_signature_sha256(record["code"], record["fixed_code"])
        if (
            provenance["edit_signature_sha256"] != edit_signature
            or provenance["repair_cluster_id"] != repair_cluster_id(edit_signature)
        ):
            raise CandidateAuditError("Vul advisory cluster identifiers differ.")
        expected_source_id = f"fresh_cve_vul_{content_key}"
    else:
        content_key = code_sha
        if provenance["fixed_code_sha256"] is not None:
            raise CandidateAuditError("Nonvul provenance has a fixed-code hash.")
        expected_source_id = f"fresh_cve_nonvul_{content_key}"
    if (
        provenance["content_key_sha256"] != content_key
        or record["source_id"] != expected_source_id
    ):
        raise CandidateAuditError("Candidate content key/source_id is not deterministic.")
    expected_tokens = count_code_tokens(
        tokenizer,
        f"{record['code']}\n{record['fixed_code']}" if kind == "vul" else record["code"],
    )
    if type(provenance["token_count"]) is not int or provenance["token_count"] != expected_tokens:
        raise CandidateAuditError("Provenance token_count differs from code.")
    if expected_tokens > max_src_tokens:
        raise CandidateAuditError(
            f"Candidate exceeds the configured {max_src_tokens:,}-token hard limit."
        )
    associations = provenance["associations"]
    if not isinstance(associations, list) or not associations:
        raise CandidateAuditError("Candidate provenance has no associations.")
    primary = provenance["primary_association_index"]
    if type(primary) is not int or primary != 0 or not 0 <= primary < len(associations):
        raise CandidateAuditError("Provenance primary_association_index is invalid.")
    identities: set[tuple[Any, ...]] = set()
    cve_ids: set[str] = set()
    for association_index, raw_association in enumerate(associations):
        association = _mapping(
            raw_association,
            f"provenance.associations[{association_index}]",
        )
        reader, manifest, _source, reconciliation = _validate_association_base(
            association,
            kind=kind,
            logical=logical,
            manifest_cache=manifest_cache,
        )
        expected_isolation = list(
            isolation_reviews.get(association["logical_task_id"], ())
        )
        if association["isolation_issues"] != expected_isolation:
            raise CandidateAuditError(
                "Association isolation context differs from the review ledger."
            )
        identity = _association_identity(association)
        if identity in identities:
            raise CandidateAuditError("Candidate provenance contains duplicate associations.")
        identities.add(identity)
        cve_ids.add(association["cve_id"])
        if kind == "vul":
            metadata = _render_vul_association(association, record=record)
            _validate_metadata_source(
                metadata,
                reader=reader,
                manifest=manifest,
                reconciliation=reconciliation,
                cache=metadata_cache,
            )
            semantic_issues = (
                nonrepair_commit_message_issue(association["commit_message"]),
                vul_association_nonexecutable_issue(association),
                vul_association_negative_scope_issue(association),
                vul_association_opaque_dependency_update_issue(association),
                vul_association_neutral_alignment_callsite_issue(association),
            )
            if any(issue is not None for issue in semantic_issues):
                raise CandidateAuditError(
                    "A deterministically excluded non-repair vulnerability "
                    "candidate reached output."
                )
            audited_scope = audited_vul_scope_decision(association)
            if audited_scope is not None and not audited_scope["allowed"]:
                raise CandidateAuditError(
                    "A vulnerability association violates its human-audited "
                    "positive multi-fix commit scope."
                )
            if association_description_path_mismatch(association):
                raise CandidateAuditError(
                    "A vulnerability candidate contradicts an explicit source path "
                    "in its advisory description."
                )
        else:
            _validate_nonvul_association_internal(association, record)
            metadata_key = (
                association["source_run_id"],
                association["evidence_id"],
                reconciliation.sha256,
            )
            claims = nonvul_metadata_cache.get(metadata_key)
            if claims is None:
                try:
                    claims = extract_metadata_claims_from_manifest(
                        manifest,
                        reader,
                        reconciliation=reconciliation,
                    )
                except Exception as exc:
                    raise CandidateAuditError(
                        "Nonvul advisory metadata cannot be reproduced."
                    ) from exc
                nonvul_metadata_cache[metadata_key] = claims
            symbol = association.get("symbol")
            if symbol is not None and symbol_is_explicitly_named(
                claims.description,
                symbol,
            ):
                raise CandidateAuditError(
                    "An advisory-named function survived as a nonvul candidate."
                )
    if associations != sorted(associations, key=_association_sort_key):
        raise CandidateAuditError("Candidate provenance associations are not canonical.")
    if kind == "vul" and provenance["lineage_cluster_ids"] != lineage_cluster_ids(
        provenance["edit_signature_sha256"],
        (association["repository"] for association in associations),
    ):
        raise CandidateAuditError("Vul lineage cluster identifiers differ.")
    primary_association = associations[primary]
    if record["project"] != primary_association["project"]:
        raise CandidateAuditError("Record project differs from primary association.")
    if kind == "vul":
        primary_metadata = primary_association["metadata"]
        if record["description"] != primary_metadata["description"]:
            raise CandidateAuditError("Record description differs from primary association.")
        if record["cwe_id"] != primary_metadata["cwe_ids"]:
            raise CandidateAuditError("Record CWE values differ from primary association.")
        if record["lines"] != primary_association["rendered_lines"]:
            raise CandidateAuditError("Record lines differ from primary association.")
    return {
        "candidate_kind": kind,
        "association_count": len(associations),
        "cve_ids": sorted(cve_ids),
        "token_count": expected_tokens,
    }


def _path_risks(path: str) -> set[str]:
    lowered = path.lower()
    risks: set[str] = set()
    categories = set(source_path_risk_categories(path))
    if "test" in categories:
        risks.add("path_test")
    if categories & {"benchmark", "demo", "example", "fuzz"}:
        risks.add("path_demo")
    if source_path_is_bundled_dependency(path):
        risks.add("path_vendor")
    if _GENERATED_PATH.search(lowered):
        risks.add("path_generated")
    return risks


def _risk_reasons(record: Mapping[str, Any], provenance: Mapping[str, Any]) -> tuple[str, ...]:
    risks: set[str] = set()
    associations = provenance["associations"]
    if len(associations) > 1:
        risks.add("multi_association")
    if provenance["token_count"] > 8_000:
        risks.add("token_over_8000")
    if record["label"] and not record["lines"]:
        risks.add("vul_lines_empty")
    for association in associations:
        if association["isolation_issues"]:
            risks.add("partial_isolation")
        if association.get("evidence_changed_file_count", 0) > 100:
            risks.add("large_commit_over_100_files")
        if association.get("evidence_source_file_count", 0) > 50:
            risks.add("large_cpp_change_over_50_files")
        if association["parser_compatibility"]:
            risks.add("macro_shadow")
        if record["label"] and len(association["blocks"]) > 1:
            risks.add("multi_block")
        if record["label"] and association_description_path_mismatch(association):
            risks.add("metadata_path_mismatch")
        for path in (association["old_path"], association["new_path"]):
            risks.update(_path_risks(path))
    return tuple(sorted(risks))


def _expected_vul_scope_gate_identities(
    raw_candidates: Iterable[Mapping[str, Any]],
    *,
    tokenizer: Any,
    max_src_tokens: int,
    semantic_vul_side_hashes: set[str] | None = None,
) -> tuple[set[tuple[str, int]], dict[str, int]]:
    """Independently replay the producer's ordered vul scope gates.

    Human-audited positive scope and explicit advisory scope are resolved over
    every raw interim candidate.  The token gate is applied next.  Only bundled-
    dependency candidates that pass all earlier gates participate in the same-
    scope maximum, preventing an ineligible high score from suppressing the
    actual eligible repair.
    """

    rows: list[dict[str, Any]] = []
    signals: dict[tuple[str, str, str], dict[str, Any]] = {}
    identities: set[tuple[str, int]] = set()
    for index, candidate in enumerate(raw_candidates):
        raw = _mapping(candidate, f"interim vul candidate[{index}]")
        association = _mapping(
            raw.get("association"),
            f"interim vul candidate[{index}].association",
        )
        logical_task_id = association.get("logical_task_id")
        group_index = association.get("group_index")
        if (
            not isinstance(logical_task_id, str)
            or not BARE_SHA256.fullmatch(logical_task_id)
            or type(group_index) is not int
            or group_index < 0
        ):
            raise CandidateAuditError(
                "Interim vulnerability candidate identity is invalid."
            )
        identity = (logical_task_id, group_index)
        if identity in identities:
            raise CandidateAuditError(
                "Interim vulnerability candidate identity is duplicated."
            )
        identities.add(identity)
        scope_values = (
            association.get("cve_id"),
            association.get("repository"),
            association.get("fix_commit"),
        )
        if any(not isinstance(value, str) or not value for value in scope_values):
            raise CandidateAuditError(
                "Interim vulnerability candidate scope is invalid."
            )
        scope = (scope_values[0], scope_values[1], scope_values[2])
        metadata = _mapping(
            association.get("metadata"),
            f"interim vul candidate[{index}].association.metadata",
        )
        description = metadata.get("description")
        if not isinstance(description, str) or not description.strip():
            raise CandidateAuditError(
                "Interim vulnerability candidate description is invalid."
            )
        strong_names = extract_strong_explicit_function_names(description)
        components = extract_explicit_component_names(description)
        explicit_source_paths = extract_explicit_source_paths(description)
        commit_message = association.get("commit_message")
        if not isinstance(commit_message, str) or not commit_message.strip():
            raise CandidateAuditError(
                "Interim vulnerability candidate commit message is invalid."
            )
        generic_fork_merge = generic_fork_merge_commit_message(commit_message)
        scope_signals = signals.setdefault(
            scope,
            {
                "strong_names": strong_names,
                "components": components,
                "explicit_source_paths": explicit_source_paths,
                "strong_match_count": 0,
                "component_match_count": 0,
                "candidate_count": 0,
                "generic_fork_merge": generic_fork_merge,
                "max_changed_file_count": 0,
                "max_cpp_file_count": 0,
                "token_eligible_exact_pair_keys": set(),
                "oversized_candidate_count": 0,
            },
        )
        if (
            scope_signals["strong_names"] != strong_names
            or scope_signals["components"] != components
            or scope_signals["explicit_source_paths"] != explicit_source_paths
            or scope_signals["generic_fork_merge"] != generic_fork_merge
        ):
            raise CandidateAuditError(
                "Same-CVE commit metadata differs across interim candidates."
            )
        strong_matches = vul_association_strong_function_matches(association)
        component_matches = vul_association_explicit_component_matches(association)
        if strong_matches:
            scope_signals["strong_match_count"] += 1
        if component_matches:
            scope_signals["component_match_count"] += 1
        changed_file_count = association.get("evidence_changed_file_count")
        cpp_file_count = association.get("evidence_source_file_count")
        if (
            type(changed_file_count) is not int
            or changed_file_count < 1
            or type(cpp_file_count) is not int
            or cpp_file_count < 1
            or cpp_file_count > changed_file_count
        ):
            raise CandidateAuditError(
                "Interim vulnerability candidate evidence file counts are invalid."
            )
        scope_signals["candidate_count"] += 1
        scope_signals["max_changed_file_count"] = max(
            scope_signals["max_changed_file_count"], changed_file_count
        )
        scope_signals["max_cpp_file_count"] = max(
            scope_signals["max_cpp_file_count"], cpp_file_count
        )
        code = raw.get("code")
        fixed_code = raw.get("fixed_code")
        if (
            not isinstance(code, str)
            or not code.strip()
            or not isinstance(fixed_code, str)
            or not fixed_code.strip()
            or code == fixed_code
        ):
            raise CandidateAuditError(
                "Interim vulnerability candidate code pair is invalid."
            )
        try:
            token_count = count_code_tokens(
                tokenizer,
                f"{code}\n{fixed_code}",
            )
        except Exception as exc:
            raise CandidateAuditError(
                "Interim vulnerability candidate token count cannot be reproduced."
            ) from exc
        if token_count > max_src_tokens:
            scope_signals["oversized_candidate_count"] += 1
        else:
            scope_signals["token_eligible_exact_pair_keys"].add(
                _sha256_text(f"{code}\0{fixed_code}")
            )
        bundle = vul_association_is_dependency_bundle(association)
        score = (
            vul_association_metadata_relevance_score(association)
            if bundle
            else None
        )
        audited_scope = audited_vul_scope_decision(association)
        if audited_scope is not None and (
            not isinstance(audited_scope, Mapping)
            or type(audited_scope.get("allowed")) is not bool
        ):
            raise CandidateAuditError(
                "Human-audited vulnerability scope decision is invalid."
            )
        if bundle and type(score) is not int:
            raise CandidateAuditError(
                "Bundled-dependency candidate relevance score is invalid."
            )
        rows.append(
            {
                "identity": identity,
                "scope": scope,
                "strong_matches": bool(strong_matches),
                "component_matches": bool(component_matches),
                "audited_scope_eligible": (
                    audited_scope is None or audited_scope["allowed"]
                ),
                "audited_scope_present": audited_scope is not None,
                "code": code,
                "fixed_code": fixed_code,
                "token_count": token_count,
                "bundle": bundle,
                "score": score,
            }
        )

    explicit_eligible = 0
    token_eligible = 0
    bundle_rows: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        scope_signals = signals[row["scope"]]
        audited_positive = row["audited_scope_eligible"] and row[
            "audited_scope_present"
        ]
        row["explicit_eligible"] = row["audited_scope_eligible"] and (
            audited_positive
            or not (
                (
                    scope_signals["strong_names"]
                    and not row["strong_matches"]
                    and (
                        scope_signals["strong_match_count"]
                        or not scope_signals["explicit_source_paths"]
                    )
                )
                or (
                    scope_signals["component_match_count"]
                    and not row["component_matches"]
                )
                or (
                    row["token_count"] <= max_src_tokens
                    and scope_signals["generic_fork_merge"]
                    and not scope_signals["strong_match_count"]
                    and not scope_signals["component_match_count"]
                    and not scope_signals["explicit_source_paths"]
                    and (
                        (
                            len(scope_signals["token_eligible_exact_pair_keys"])
                            >= GENERIC_MERGE_MASS_MIN_PAIRS
                            and scope_signals["max_cpp_file_count"]
                            >= GENERIC_MERGE_MASS_MIN_CPP_FILES
                        )
                        or (
                            scope_signals["oversized_candidate_count"] >= 1
                            and len(
                                scope_signals["token_eligible_exact_pair_keys"]
                            )
                            >= GENERIC_MERGE_ANCHOR_MIN_PAIRS
                            and scope_signals["max_cpp_file_count"]
                            >= GENERIC_MERGE_ANCHOR_MIN_CPP_FILES
                        )
                    )
                )
            )
        )
        if not row["explicit_eligible"]:
            continue
        explicit_eligible += 1
        if semantic_vul_side_hashes is not None:
            semantic_vul_side_hashes.update(
                (_sha256_text(row["code"]), _sha256_text(row["fixed_code"]))
            )
        row["token_eligible"] = row["token_count"] <= max_src_tokens
        if not row["token_eligible"]:
            continue
        token_eligible += 1
        if row["bundle"]:
            bundle_rows[row["scope"]].append(row)

    bundle_max = {
        scope: max(row["score"] for row in scoped_rows)
        for scope, scoped_rows in bundle_rows.items()
    }
    expected: set[tuple[str, int]] = set()
    for row in rows:
        if not row.get("explicit_eligible") or not row.get("token_eligible"):
            continue
        if not row["bundle"]:
            expected.add(row["identity"])
            continue
        scoped_rows = bundle_rows[row["scope"]]
        maximum = bundle_max[row["scope"]]
        if maximum > 0 and (
            len(scoped_rows) == 1 or row["score"] == maximum
        ):
            expected.add(row["identity"])

    return expected, {
        "raw_vul_candidates": len(rows),
        "explicit_scope_eligible": explicit_eligible,
        "token_eligible": token_eligible,
        "accepted_vul_associations": len(expected),
        "scope_gate_replay_failures": 0,
    }


def _verify_scoped_vul_gate_replay(
    state_files: Sequence["_InterimStateFile"],
    provenance: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    max_src_tokens: int,
    semantic_vul_side_hashes: set[str] | None = None,
) -> dict[str, int]:
    """Require final vul provenance to equal the independently replayed state set."""

    def raw_candidates() -> Iterable[Mapping[str, Any]]:
        for entry in state_files:
            state = _read_bound_interim_state(entry)
            yield from state["vul_candidates"]

    expected, statistics = _expected_vul_scope_gate_identities(
        raw_candidates(),
        tokenizer=tokenizer,
        max_src_tokens=max_src_tokens,
        semantic_vul_side_hashes=semantic_vul_side_hashes,
    )
    actual: set[tuple[str, int]] = set()
    for sidecar_index, sidecar in enumerate(provenance):
        if sidecar.get("candidate_kind") != "vul":
            continue
        associations = sidecar.get("associations")
        if not isinstance(associations, list):
            raise CandidateAuditError(
                f"Vul provenance[{sidecar_index}] associations are invalid."
            )
        for association_index, raw_association in enumerate(associations):
            association = _mapping(
                raw_association,
                f"provenance[{sidecar_index}].associations[{association_index}]",
            )
            logical_task_id = association.get("logical_task_id")
            group_index = association.get("group_index")
            if (
                not isinstance(logical_task_id, str)
                or not BARE_SHA256.fullmatch(logical_task_id)
                or type(group_index) is not int
                or group_index < 0
            ):
                raise CandidateAuditError(
                    "Final vulnerability association identity is invalid."
                )
            identity = (logical_task_id, group_index)
            if identity in actual:
                raise CandidateAuditError(
                    "Final vulnerability association identity is duplicated."
                )
            actual.add(identity)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise CandidateAuditError(
            "Final vulnerability associations differ from the independently "
            "replayed interim scope gates: "
            f"missing={missing[:10]}, extra={extra[:10]}."
        )
    return statistics


def _verify_nonvul_has_retained_same_file_vul(
    provenance: Sequence[Mapping[str, Any]],
) -> None:
    retained_tasks = {
        association["logical_task_id"]
        for sidecar in provenance
        if sidecar["candidate_kind"] == "vul"
        for association in sidecar["associations"]
    }
    leaks = sorted(
        (sidecar["source_id"], association["logical_task_id"])
        for sidecar in provenance
        if sidecar["candidate_kind"] == "nonvul"
        for association in sidecar["associations"]
        if association["logical_task_id"] not in retained_tasks
    )
    if leaks:
        raise CandidateAuditError(
            "Nonvul candidates lack a retained same-file vul association: "
            f"{leaks[:10]}."
        )


def _changed_symbol_call_aliases(
    symbols: Iterable[str],
) -> tuple[frozenset[str], frozenset[str]]:
    """Return exact qualified aliases and all changed-symbol basenames.

    A call AST can preserve a fully-qualified name, a qualified suffix, or only
    a basename.  Qualified aliases are accepted only when unique.  Every
    basename remains an exclusion signal: the producer deliberately treats an
    unresolved or ambiguous basename conservatively rather than emitting a
    potentially vulnerable nonvul candidate.
    """

    targets_by_alias: dict[str, set[str]] = defaultdict(set)
    canonical = tuple(sorted(set(symbols)))
    for symbol in canonical:
        if not isinstance(symbol, str) or not symbol:
            raise CandidateAuditError(
                "Changed function symbols must be non-empty strings."
            )
        normalized = symbol.removeprefix("::")
        parts = tuple(normalized.split("::"))
        if any(not part for part in parts):
            raise CandidateAuditError(
                f"Changed function symbol is malformed: {symbol!r}."
            )
        for start in range(len(parts)):
            alias = "::".join(parts[start:])
            targets_by_alias[alias].add(symbol)
    qualified = frozenset(
        alias
        for alias, targets in targets_by_alias.items()
        if "::" in alias and len(targets) == 1
    )
    basenames = frozenset(
        symbol.removeprefix("::").rsplit("::", 1)[-1]
        for symbol in canonical
    )
    return qualified, basenames


def _retained_vul_nonvul_gate_context(
    provenance: Sequence[Mapping[str, Any]],
) -> tuple[
    set[str],
    dict[tuple[str, str, str], tuple[frozenset[str], frozenset[str]]],
]:
    """Derive same-file eligibility and changed-call aliases from final vul rows."""

    retained_tasks: set[str] = set()
    symbols_by_scope: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for sidecar in provenance:
        if sidecar.get("candidate_kind") != "vul":
            continue
        for association in sidecar["associations"]:
            logical_task_id = association.get("logical_task_id")
            if isinstance(logical_task_id, str) and logical_task_id:
                retained_tasks.add(logical_task_id)
            scope = (
                association["cve_id"],
                association["repository"],
                association["fix_commit"],
            )
            for block in association["blocks"]:
                if (
                    block.get("patch_seeded") is not True
                    or block.get("kind") not in {"function", "method"}
                ):
                    continue
                symbol = block.get("symbol")
                if not isinstance(symbol, str) or not symbol:
                    raise CandidateAuditError(
                        "Patch-seeded retained function/method has no stable symbol."
                    )
                symbols_by_scope[scope].add(symbol)
    return retained_tasks, {
        scope: _changed_symbol_call_aliases(symbols)
        for scope, symbols in symbols_by_scope.items()
    }


def _changed_direct_call_spellings(
    association: Mapping[str, Any],
    aliases_by_scope: Mapping[
        tuple[str, str, str], tuple[frozenset[str], frozenset[str]]
    ],
) -> tuple[str, ...]:
    scope = (
        association["cve_id"],
        association["repository"],
        association["fix_commit"],
    )
    qualified, basenames = aliases_by_scope.get(
        scope, (frozenset(), frozenset())
    )
    return tuple(
        sorted(
            spelling
            for spelling in set(association["direct_call_spellings"])
            if (
                spelling.removeprefix("::") in qualified
                or spelling.removeprefix("::").rsplit("::", 1)[-1] in basenames
            )
        )
    )


def _verify_changed_symbol_direct_callers(
    provenance: Sequence[Mapping[str, Any]],
) -> None:
    """Reject nonvul output that directly calls a changed vul function.

    The relation is intentionally restricted to the same CVE, repository and
    fix commit.  It is reconstructed from final vul provenance rather than
    trusting a producer-side exclusion ledger.
    """

    _retained_tasks, aliases_by_scope = _retained_vul_nonvul_gate_context(
        provenance
    )
    leaks: list[tuple[str, tuple[str, str, str], tuple[str, ...]]] = []
    for sidecar in provenance:
        if sidecar.get("candidate_kind") != "nonvul":
            continue
        source_id = sidecar.get("source_id")
        if not isinstance(source_id, str):
            raise CandidateAuditError("Nonvul provenance source_id is invalid.")
        for association in sidecar["associations"]:
            scope = (
                association["cve_id"],
                association["repository"],
                association["fix_commit"],
            )
            matched = _changed_direct_call_spellings(
                association, aliases_by_scope
            )
            if matched:
                leaks.append((source_id, scope, matched))
    if leaks:
        raise CandidateAuditError(
            "Nonvul candidates directly call patch-seeded vulnerability "
            f"functions in the same CVE/repository/commit scope: {sorted(leaks)[:10]}."
        )


def _verify_nonvul_selection_replay(
    state_files: Sequence["_InterimStateFile"],
    provenance: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    max_src_tokens: int,
    scoped_cves: Iterable[str],
    nonvul_per_cve: int,
    nonvul_target_min: int,
    semantic_vul_side_hashes: Iterable[str],
    producer_statistics: Mapping[str, Any],
) -> dict[str, Any]:
    """Replay per-CVE top-k and global code dedup from bound interim states."""

    cves = tuple(sorted(set(scoped_cves)))
    if not cves or any(not isinstance(cve_id, str) or not cve_id for cve_id in cves):
        raise CandidateAuditError("Scoped CVE identities are invalid for nonvul replay.")
    retained_tasks, aliases_by_scope = _retained_vul_nonvul_gate_context(
        provenance
    )
    seen_state_tasks: set[str] = set()
    for entry in state_files:
        logical_task_id = entry.logical_task_id
        if logical_task_id in seen_state_tasks:
            raise CandidateAuditError(
                "Interim task is duplicated during nonvul selection replay."
            )
        seen_state_tasks.add(logical_task_id)

    changed_direct_caller_excluded: set[tuple[str, str]] = set()
    for entry in state_files:
        state = _read_bound_interim_state(entry)
        logical_task_id = state["logical_task_id"]
        if logical_task_id not in retained_tasks:
            continue
        state_cve = state["source"]["cve_id"]
        for raw_candidate in state["nonvul_candidates"]:
            candidate = _mapping(raw_candidate, "interim nonvul replay candidate")
            association = _mapping(
                candidate.get("association"),
                "interim nonvul replay association",
            )
            if association.get("cve_id") != state_cve:
                raise CandidateAuditError(
                    "Interim nonvul candidate/state CVE identities differ."
                )
            if _changed_direct_call_spellings(association, aliases_by_scope):
                changed_direct_caller_excluded.add(
                    (state_cve, _sha256_text(candidate["code"]))
                )

    selected_by_cve: dict[str, dict[str, dict[str, Any]]] = {
        cve_id: {} for cve_id in cves
    }
    seen_by_cve: dict[str, set[str]] = defaultdict(set)
    semantic_hashes = set(semantic_vul_side_hashes)
    eligible_truncated_cves: set[str] = set()
    all_truncated_cves: set[str] = set()
    truncated_sources = 0
    raw_pool_total = 0
    retained_pool_total = 0
    no_retained_vul_removed = 0
    cross_label_removed = 0
    oversized_removed = 0

    def rank(cve_id: str, candidate: Mapping[str, Any]) -> tuple[str, str]:
        return (
            _sha256_text(f"{cve_id}\0{candidate['code']}"),
            candidate["code_sha256"],
        )

    for entry in state_files:
        state = _read_bound_interim_state(entry)
        logical_task_id = state["logical_task_id"]
        cve_id = state["source"]["cve_id"]
        if cve_id not in selected_by_cve:
            raise CandidateAuditError(
                f"Interim state CVE is outside replay scope: {cve_id}."
            )
        pool_total = state["nonvul_pool_total"]
        retained_candidates = state["nonvul_candidates"]
        raw_pool_total += pool_total
        retained_pool_total += len(retained_candidates)
        if pool_total > len(retained_candidates):
            truncated_sources += 1
            all_truncated_cves.add(cve_id)
        if logical_task_id not in retained_tasks:
            no_retained_vul_removed += len(retained_candidates)
            continue
        if pool_total > len(retained_candidates):
            eligible_truncated_cves.add(cve_id)
        selected = selected_by_cve[cve_id]
        seen = seen_by_cve[cve_id]
        for raw_candidate in retained_candidates:
            candidate = _mapping(raw_candidate, "interim nonvul replay candidate")
            association = _mapping(
                candidate.get("association"),
                "interim nonvul replay association",
            )
            code = candidate.get("code")
            if not isinstance(code, str) or not code:
                raise CandidateAuditError("Interim nonvul replay code is invalid.")
            code_sha = _sha256_text(code)
            if association.get("cve_id") != cve_id:
                raise CandidateAuditError(
                    "Interim nonvul candidate/state CVE identities differ."
                )
            if (cve_id, code_sha) in changed_direct_caller_excluded:
                seen.add(code_sha)
                continue
            if code_sha in seen:
                existing = selected.get(code_sha)
                if existing is not None:
                    if existing["code"] != code:
                        raise CandidateAuditError(
                            "SHA-256 collision in replayed nonvul code deduplication."
                        )
                    existing["associations"].append(candidate)
                continue
            seen.add(code_sha)
            if code_sha in semantic_hashes:
                cross_label_removed += 1
                continue
            try:
                token_count = count_code_tokens(tokenizer, code)
            except Exception as exc:
                raise CandidateAuditError(
                    "Interim nonvul token count cannot be reproduced."
                ) from exc
            if token_count > max_src_tokens:
                oversized_removed += 1
                continue
            grouped = {
                "code_sha256": code_sha,
                "code": code,
                "associations": [candidate],
                "token_count": token_count,
            }
            if len(selected) < nonvul_per_cve:
                selected[code_sha] = grouped
                continue
            worst_sha, worst = max(
                selected.items(), key=lambda item: rank(cve_id, item[1])
            )
            if rank(cve_id, grouped) < rank(cve_id, worst):
                del selected[worst_sha]
                selected[code_sha] = grouped

    chosen_by_cve: dict[str, list[dict[str, Any]]] = {}
    per_cve_counts: dict[str, int] = {}
    for cve_id in cves:
        chosen = sorted(
            selected_by_cve[cve_id].values(),
            key=lambda candidate: rank(cve_id, candidate),
        )
        if len(chosen) < nonvul_per_cve and cve_id in eligible_truncated_cves:
            raise CandidateAuditError(
                "Cannot prove deterministic nonvul refill from a truncated retained "
                f"state pool for {cve_id}."
            )
        chosen_by_cve[cve_id] = chosen
        per_cve_counts[cve_id] = len(chosen)

    expected_global: dict[str, dict[str, Any]] = {}
    for cve_id in cves:
        for candidate in chosen_by_cve[cve_id]:
            code_sha = candidate["code_sha256"]
            group = expected_global.get(code_sha)
            if group is None:
                group = {
                    "code": candidate["code"],
                    "token_count": candidate["token_count"],
                    "associations": [],
                }
                expected_global[code_sha] = group
            elif group["code"] != candidate["code"]:
                raise CandidateAuditError(
                    "SHA-256 collision in replayed global nonvul deduplication."
                )
            group["associations"].extend(candidate["associations"])

    actual_global: dict[str, Mapping[str, Any]] = {}
    for sidecar in provenance:
        if sidecar.get("candidate_kind") != "nonvul":
            continue
        code_sha = sidecar.get("code_sha256")
        if not isinstance(code_sha, str) or not BARE_SHA256.fullmatch(code_sha):
            raise CandidateAuditError("Final nonvul code SHA-256 is invalid.")
        if code_sha in actual_global:
            raise CandidateAuditError(
                "Final nonvul code SHA-256 survived global deduplication twice."
            )
        actual_global[code_sha] = sidecar
    if set(actual_global) != set(expected_global):
        missing = sorted(set(expected_global) - set(actual_global))
        extra = sorted(set(actual_global) - set(expected_global))
        raise CandidateAuditError(
            "Final nonvul candidates differ from independently replayed per-CVE "
            f"selection: missing={missing[:10]}, extra={extra[:10]}."
        )
    for code_sha, expected in expected_global.items():
        actual = actual_global[code_sha]
        expected_associations = [
            candidate["association"]
            for candidate in sorted(
                expected["associations"],
                key=lambda item: _association_sort_key(item["association"]),
            )
        ]
        if (
            actual.get("token_count") != expected["token_count"]
            or actual.get("associations") != expected_associations
        ):
            raise CandidateAuditError(
                "Final nonvul provenance differs from replayed cross-task/content "
                f"deduplication for {code_sha}."
            )

    count_distribution = {
        str(count): frequency
        for count, frequency in sorted(Counter(per_cve_counts.values()).items())
    }
    replayed_statistics: dict[str, Any] = {
        "raw_nonvul_file_pool_candidates": raw_pool_total,
        "retained_nonvul_file_pool_candidates": retained_pool_total,
        "no_retained_vul_same_file_nonvul_removed": no_retained_vul_removed,
        "nonvul_state_pool_truncated_sources": truncated_sources,
        "nonvul_state_pool_truncated_cves": len(all_truncated_cves),
        "eligible_nonvul_state_pool_truncated_cves": len(
            eligible_truncated_cves
        ),
        "nonvul_candidates": len(expected_global),
        "cross_label_nonvul_removed": cross_label_removed,
        "changed_symbol_direct_caller_nonvul_removed": len(
            changed_direct_caller_excluded
        ),
        "oversized_nonvul_removed": oversized_removed,
        "source_cves": len(cves),
        "nonvul_cves": sum(count > 0 for count in per_cve_counts.values()),
        "nonvul_cves_zero_selected": sum(
            count == 0 for count in per_cve_counts.values()
        ),
        "nonvul_cves_below_target_min": sum(
            count < nonvul_target_min for count in per_cve_counts.values()
        ),
        "nonvul_per_cve_before_global_dedup": count_distribution,
    }
    for field, expected in replayed_statistics.items():
        actual = producer_statistics.get(field)
        if field == "nonvul_per_cve_before_global_dedup" and isinstance(
            actual, Mapping
        ):
            actual = {str(key): value for key, value in actual.items()}
        if actual != expected:
            raise CandidateAuditError(
                "Candidate-build nonvul selection statistic does not reproduce: "
                f"{field}; expected={expected!r}, actual={actual!r}."
            )
    return {
        "status": "passed",
        "target_per_cve": nonvul_per_cve,
        "target_min_per_cve": nonvul_target_min,
        **replayed_statistics,
    }


def _selection_score(source_id: str) -> str:
    return _sha256_text(f"{FIXED_SAMPLE_SEED}\0{source_id}")


def _build_sample_manifest(
    records: Sequence[Mapping[str, Any]],
    provenance: Sequence[Mapping[str, Any]],
    validated: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not (len(records) == len(provenance) == len(validated)):
        raise CandidateAuditError("Sampling inputs do not have equal row counts.")
    selected: dict[str, set[str]] = defaultdict(set)
    risk_by_source: dict[str, tuple[str, ...]] = {}
    score_by_source: dict[str, str] = {}
    record_by_source = {record["source_id"]: record for record in records}
    provenance_by_source = {
        sidecar["source_id"]: sidecar for sidecar in provenance
    }
    validated_by_source = {
        record["source_id"]: check
        for record, check in zip(records, validated, strict=True)
    }
    for record, sidecar in zip(records, provenance, strict=True):
        source_id = record["source_id"]
        risks = _risk_reasons(record, sidecar)
        risk_by_source[source_id] = risks
        score_by_source[source_id] = _selection_score(source_id)
        selected[source_id].update(f"risk:{risk}" for risk in risks)

    ordinary_vul = sorted(
        (
            record["source_id"]
            for record in records
            if record["label"] and not risk_by_source[record["source_id"]]
        ),
        key=lambda source_id: (score_by_source[source_id], source_id),
    )
    vul_target = math.ceil(len(ordinary_vul) * 0.25)
    for source_id in ordinary_vul[:vul_target]:
        selected[source_id].add("random:ordinary_vul_25_percent")

    nonvul_by_cve: dict[str, list[str]] = defaultdict(list)
    for record, check in zip(records, validated, strict=True):
        if record["label"]:
            continue
        for cve_id in check["cve_ids"]:
            nonvul_by_cve[cve_id].append(record["source_id"])
    for cve_id, source_ids in sorted(nonvul_by_cve.items()):
        already = [source_id for source_id in source_ids if selected[source_id]]
        if already:
            chosen = min(already, key=lambda value: (score_by_source[value], value))
        else:
            chosen = min(source_ids, key=lambda value: (score_by_source[value], value))
        selected[chosen].add(f"coverage:nonvul_cve:{cve_id}")

    remaining_nonvul = sorted(
        (
            record["source_id"]
            for record in records
            if not record["label"] and not selected[record["source_id"]]
        ),
        key=lambda source_id: (score_by_source[source_id], source_id),
    )
    nonvul_target = math.ceil(len(remaining_nonvul) * 0.10)
    for source_id in remaining_nonvul[:nonvul_target]:
        selected[source_id].add("random:remaining_nonvul_10_percent")

    sample_rows: list[dict[str, Any]] = []
    for record in records:
        source_id = record["source_id"]
        reasons = sorted(selected[source_id])
        if not reasons:
            continue
        check = validated_by_source[source_id]
        sidecar = provenance_by_source[source_id]
        sample_rows.append(
            {
                "schema_version": SAMPLE_SCHEMA_VERSION,
                "sample_index": len(sample_rows),
                "record_id": record["id"],
                "source_id": source_id,
                "candidate_kind": check["candidate_kind"],
                "label": record["label"],
                "cve_ids": check["cve_ids"],
                "association_count": check["association_count"],
                "risk_reasons": list(risk_by_source[source_id]),
                "inclusion_reasons": reasons,
                "selection_score_sha256": score_by_source[source_id],
                "record_sha256": _sha256_json(record),
                "provenance_sha256": _sha256_json(sidecar),
            }
        )
    counts = Counter(row["candidate_kind"] for row in sample_rows)
    statistics = {
        "seed": FIXED_SAMPLE_SEED,
        "samples": len(sample_rows),
        "candidate_kind": dict(sorted(counts.items())),
        "risk_routed": sum(bool(row["risk_reasons"]) for row in sample_rows),
        "ordinary_vul_population": len(ordinary_vul),
        "ordinary_vul_selected": vul_target,
        "nonvul_cves_covered": len(nonvul_by_cve),
        "remaining_nonvul_population": len(remaining_nonvul),
        "remaining_nonvul_selected": nonvul_target,
    }
    return sample_rows, statistics


def _block_matches_source(
    code: str,
    source: str,
    *,
    start_line: int,
    end_line: int,
) -> bool:
    lines = source.splitlines(keepends=True)
    if start_line < 1 or end_line < start_line or end_line > len(lines):
        return False
    region = "".join(lines[start_line - 1 : end_line])
    return bool(code) and code in region


def _load_material(
    association: Mapping[str, Any],
    *,
    readers: Mapping[str, AcquisitionReader],
    cache: dict[tuple[str, str, int, str], Any],
) -> tuple[AcquisitionReader, Any]:
    source_run_id = association["source_run_id"]
    reader = readers.get(source_run_id)
    if reader is None:
        raise CandidateAuditError(f"Sample uses unknown source run: {source_run_id}.")
    key = (
        source_run_id,
        association["evidence_id"],
        association["source_file_index"],
        association["cve_id"],
    )
    material = cache.get(key)
    if material is None:
        task = SourceTask(
            task_id=association["logical_task_id"],
            evidence_id=association["evidence_id"],
            cve_id=association["cve_id"],
            repository=association["repository"],
            fix_commit=association["fix_commit"],
            source_file_index=association["source_file_index"],
        )
        try:
            material = reader.load(task)
        except Exception as exc:
            raise CandidateAuditError(
                f"Independent source reload failed: {association['evidence_id']}."
            ) from exc
        cache[key] = material
    return reader, material


def _verify_material_identity(
    association: Mapping[str, Any], reader: AcquisitionReader, material: Any
) -> None:
    source = material.source
    manifest = material.manifest
    if (
        reader.acquisition_run_id != association["source_run_id"]
        or manifest.evidence_id != association["evidence_id"]
        or manifest.cve_id != association["cve_id"]
        or manifest.reference_provider != association["provider"]
        or manifest.reference_url != association["reference_url"]
        or manifest.repository_url != association["repository"]
        or manifest.resolved_commit != association["fix_commit"]
        or manifest.requested_commit != association["requested_commit"]
        or manifest.message_artifact is None
        or manifest.message_artifact.sha256
        != association["message_artifact_sha256"]
        or material.commit_message != association["commit_message"]
        or material.project != association["project"]
        or material.parent_commit != association["parent_commit"]
        or material.language != association["language"]
        or source.old_path != association["old_path"]
        or source.new_path != association["new_path"]
        or source.old_blob is None
        or source.new_blob is None
        or source.old_blob.sha256 != association["old_blob_sha256"]
        or source.new_blob.sha256 != association["new_blob_sha256"]
        or _sha256_text(material.file_patch) != association["file_patch_sha256"]
    ):
        raise CandidateAuditError("Independent source material differs from association.")
    _reject_non_first_parent_merge_delta(
        material.manifest,
        material.parent_commit,
    )


def _reject_non_first_parent_merge_delta(
    manifest: EvidenceManifest,
    parent_commit: str,
) -> None:
    """Independently enforce first-parent-only candidate evidence for merges."""

    if len(manifest.parents) > 1 and parent_commit != manifest.parents[0]:
        raise CandidateAuditError(
            "A non-first-parent merge delta reached candidate output."
        )


def _isolated_inventory_outcome(
    material: Any, *, inventory_cache: dict[int, Any]
) -> Any:
    cache_key = id(material)
    outcome = inventory_cache.get(cache_key)
    if outcome is not None:
        return outcome
    try:
        outcome = extract_candidate_inventory_isolated(
            before_source=material.before_code,
            after_source=material.after_code,
            language=material.language,
            patch=material.file_patch,
        )
    except Exception as exc:
        raise CandidateAuditError(
            "Sample candidate inventory cannot be re-extracted."
        ) from exc
    inventory_cache[cache_key] = outcome
    return outcome


def _verify_vul_sample_association(
    record: Mapping[str, Any],
    association: Mapping[str, Any],
    material: Any,
    *,
    inventory_cache: dict[int, Any],
) -> None:
    outcome = _isolated_inventory_outcome(
        material,
        inventory_cache=inventory_cache,
    )
    observed_issues = [
        _json_normalized(issue.to_review_dict(), "sample isolation issue")
        for issue in outcome.issues
    ]
    if observed_issues != association["isolation_issues"]:
        raise CandidateAuditError("Sample vul isolation issues differ after reload.")
    inventory = outcome.inventory
    if list(inventory.parser_compatibility) != association["parser_compatibility"]:
        raise CandidateAuditError("Sample vul parser compatibility differs.")
    inventory_matches = [
        group
        for group in inventory.vulnerability_groups
        if [block.block_id for block in group.blocks]
        == association["selected_block_ids"]
        and list(group.before_changed_lines)
        == association["before_changed_original_lines"]
        and list(group.after_changed_lines)
        == association["after_changed_original_lines"]
    ]
    if len(inventory_matches) != 1:
        raise CandidateAuditError(
            "Sample vul group is not uniquely reproducible through isolated extraction."
        )
    inventory_group = inventory_matches[0]
    if [block.to_dict() for block in inventory_group.blocks] != association["blocks"]:
        raise CandidateAuditError(
            "Sample vul persisted blocks differ from isolated re-extraction."
        )
    try:
        blocks = tuple(SourceBlock.from_mapping(item) for item in association["blocks"])
    except Exception as exc:
        raise CandidateAuditError("Sample vul blocks are invalid.") from exc
    for block in blocks:
        for code, line_range, source in (
            (block.before_code, block.before_range, material.before_code),
            (block.after_code, block.after_range, material.after_code),
        ):
            if code is None or line_range is None:
                if code is not None or line_range is not None:
                    raise CandidateAuditError("Sample vul block code/range presence differs.")
                continue
            if not _block_matches_source(
                code,
                source,
                start_line=line_range.start_line,
                end_line=line_range.end_line,
            ):
                raise CandidateAuditError(
                    "Sample vul block is not contained in its exact CAS line range: "
                    f"{block.block_id}, {line_range.start_line}-{line_range.end_line}."
                )
    code, before_map = _render_side(blocks, side="before")
    fixed_code, after_map = _render_side(blocks, side="after")
    if code != record["code"] or fixed_code != record["fixed_code"]:
        raise CandidateAuditError("Sample vul CAS blocks do not reproduce final record.")
    expected_lines = sorted(
        {
            origin.rendered_line
            for origin in before_map
            if not origin.separator
            and origin.original_line in set(association["before_changed_original_lines"])
        }
    )
    if expected_lines != association["rendered_lines"]:
        raise CandidateAuditError("Sample vul lines do not reproduce from CAS blocks.")
    if [item.to_dict() for item in before_map] != association["before_line_map"]:
        raise CandidateAuditError("Sample vul before line map differs after CAS reload.")
    if [item.to_dict() for item in after_map] != association["after_line_map"]:
        raise CandidateAuditError("Sample vul after line map differs after CAS reload.")


def _verify_nonvul_sample_association(
    record: Mapping[str, Any],
    association: Mapping[str, Any],
    material: Any,
    *,
    inventory_cache: dict[int, Any],
) -> None:
    outcome = _isolated_inventory_outcome(
        material,
        inventory_cache=inventory_cache,
    )
    observed_issues = [
        _json_normalized(issue.to_review_dict(), "sample isolation issue")
        for issue in outcome.issues
    ]
    if observed_issues != association["isolation_issues"]:
        raise CandidateAuditError("Sample nonvul isolation issues differ after reload.")
    inventory = outcome.inventory
    if list(inventory.parser_compatibility) != association["parser_compatibility"]:
        raise CandidateAuditError("Sample nonvul parser compatibility differs.")
    matches = [
        block
        for block in inventory.nonvul_blocks
        if block.block_id == association["block_id"]
    ]
    if len(matches) != 1:
        raise CandidateAuditError("Sample nonvul block_id is not uniquely reproducible.")
    block = matches[0]
    call_sets = [
        item
        for item in inventory.nonvul_direct_calls
        if item.caller_block_id == association["block_id"]
    ]
    if len(call_sets) != 1:
        raise CandidateAuditError(
            "Sample nonvul direct calls are not uniquely reproducible."
        )
    call_set = call_sets[0]
    if (
        block.kind.value not in {"function", "method"}
        or block.before_code is None
        or block.after_code is None
        or block.before_code != block.after_code
        or block.patch_seeded
        or block.before_code != record["code"]
        or block.symbol != association["symbol"]
        or block.before_range is None
        or block.after_range is None
        or block.before_range.to_dict() != association["before_range"]
        or block.after_range.to_dict() != association["after_range"]
        or call_set.caller_symbol != association["symbol"]
        or list(call_set.direct_call_spellings)
        != association["direct_call_spellings"]
    ):
        raise CandidateAuditError("Sample nonvul function differs from extracted inventory.")


def _verify_sample_records(
    sample_rows: Sequence[Mapping[str, Any]],
    *,
    records_by_source: Mapping[str, Mapping[str, Any]],
    provenance_by_source: Mapping[str, Mapping[str, Any]],
    readers: Mapping[str, AcquisitionReader],
    logical: LogicalRollupReader,
    progress: ProgressCallback | None,
) -> dict[str, dict[str, Any]]:
    material_cache: dict[tuple[str, str, int, str], Any] = {}
    inventory_cache: dict[int, Any] = {}
    results: dict[str, dict[str, Any]] = {}
    for sample_index, sample in enumerate(sample_rows, start=1):
        source_id = sample["source_id"]
        record = records_by_source[source_id]
        sidecar = provenance_by_source[source_id]
        association_reviews: list[dict[str, Any]] = []
        for association in sidecar["associations"]:
            reader, material = _load_material(
                association,
                readers=readers,
                cache=material_cache,
            )
            _verify_material_identity(association, reader, material)
            reconciliation = logical.read_reconciliation_cve(
                association["cve_id"]
            )
            if any(
                association.get(field) != value
                for field, value in reconciliation.descriptor().items()
            ):
                raise CandidateAuditError(
                    f"Sample reconciliation descriptor differs for {source_id}."
                )
            if record["label"]:
                metadata = _validate_metadata_shape(
                    association["metadata"], "sample.association.metadata"
                )
                try:
                    observed = extract_metadata_claims(
                        material,
                        reader,
                        reconciliation=reconciliation,
                    )
                except Exception as exc:
                    raise CandidateAuditError(
                        f"Sample metadata reload failed for {source_id}."
                    ) from exc
                if observed.to_dict() != metadata.to_dict():
                    raise CandidateAuditError(
                        f"Sample metadata differs after CAS reload for {source_id}."
                    )
                _verify_vul_sample_association(
                    record,
                    association,
                    material,
                    inventory_cache=inventory_cache,
                )
            else:
                _verify_nonvul_sample_association(
                    record,
                    association,
                    material,
                    inventory_cache=inventory_cache,
                )
            association_reviews.append(
                {
                    "source_run_id": association["source_run_id"],
                    "evidence_id": association["evidence_id"],
                    "source_file_index": association["source_file_index"],
                    "cve_id": association["cve_id"],
                    "status": "passed",
                }
            )
        results[source_id] = {
            "status": "passed",
            "associations_verified": len(association_reviews),
            "association_reviews": association_reviews,
        }
        if progress is not None and (
            sample_index % 100 == 0 or sample_index == len(sample_rows)
        ):
            progress(
                f"candidate-audit CAS samples {sample_index:,}/{len(sample_rows):,}."
            )
    return results


def _logical_source_descriptor(task: Any) -> dict[str, Any]:
    return {
        "logical_task_id": task.logical_task_id,
        "cve_id": task.cve_id,
        "date_published": task.date_published,
        "source_run_id": task.source_run_id,
        "task_id": task.source_task.task_id,
        "evidence_id": task.source_task.evidence_id,
        "repository": task.source_task.repository,
        "fix_commit": task.source_task.fix_commit,
        "source_file_index": task.source_task.source_file_index,
        "status": task.status,
        "old_path": task.old_path,
        "new_path": task.new_path,
        "reconciliation_snapshot_sha": task.reconciliation_snapshot_sha,
        "reconciliation_record_path": task.reconciliation_record_path,
    }


def _validate_interim_association_identity(
    association: Mapping[str, Any],
    *,
    task: Any,
    kind: str,
    field: str,
) -> None:
    expected_fields = VUL_ASSOCIATION_FIELDS if kind == "vul" else NONVUL_ASSOCIATION_FIELDS
    _exact_fields(association, expected_fields, field)
    expected_identity = {
        "logical_task_id": task.logical_task_id,
        "cve_id": task.cve_id,
        "date_published": task.date_published,
        "source_run_id": task.source_run_id,
        "evidence_id": task.source_task.evidence_id,
        "repository": task.source_task.repository,
        "fix_commit": task.source_task.fix_commit,
        "source_file_index": task.source_task.source_file_index,
        "old_path": task.old_path,
        "new_path": task.new_path,
        "reconciliation_snapshot_sha": task.reconciliation_snapshot_sha,
        "reconciliation_record_path": task.reconciliation_record_path,
    }
    changed = sorted(
        key
        for key, expected in expected_identity.items()
        if association.get(key) != expected
    )
    if changed:
        raise CandidateAuditError(
            f"{field} differs from its scoped logical task: {changed}."
        )
    if association.get("candidate_kind") != kind:
        raise CandidateAuditError(f"{field}.candidate_kind is invalid.")
    if association.get("language") not in {"c", "cpp"}:
        raise CandidateAuditError(f"{field}.language is invalid.")
    if not FULL_GIT_SHA.fullmatch(str(association.get("fix_commit"))) or not FULL_GIT_SHA.fullmatch(
        str(association.get("parent_commit"))
    ):
        raise CandidateAuditError(f"{field} commit identity is invalid.")
    for name in (
        "cve_record_artifact_sha256",
        "reconciliation_record_sha256",
        "message_artifact_sha256",
        "old_blob_sha256",
        "new_blob_sha256",
        "patch_artifact_sha256",
        "file_patch_sha256",
    ):
        _validate_hash(association.get(name), f"{field}.{name}")
    if (
        type(association.get("reconciliation_record_size")) is not int
        or association["reconciliation_record_size"] < 1
        or not isinstance(association.get("commit_message"), str)
        or not isinstance(association.get("project"), str)
        or not association["project"]
        or not isinstance(association.get("parser_compatibility"), list)
    ):
        raise CandidateAuditError(f"{field} values are invalid.")
    _validate_isolation_issues(
        association.get("isolation_issues"),
        f"{field}.isolation_issues",
    )


def _validate_interim_vul_candidate(
    candidate: Mapping[str, Any],
    *,
    task: Any,
    field: str,
) -> None:
    _exact_fields(candidate, INTERIM_VUL_CANDIDATE_FIELDS, field)
    association = _mapping(candidate.get("association"), f"{field}.association")
    _validate_interim_association_identity(
        association,
        task=task,
        kind="vul",
        field=f"{field}.association",
    )
    if (
        not isinstance(candidate.get("code"), str)
        or not candidate["code"].strip()
        or not isinstance(candidate.get("fixed_code"), str)
        or not candidate["fixed_code"].strip()
        or candidate["code"] == candidate["fixed_code"]
        or not isinstance(candidate.get("description"), str)
        or not candidate["description"].strip()
        or not isinstance(candidate.get("cwe_id"), list)
        or not isinstance(candidate.get("project"), str)
        or not candidate["project"]
    ):
        raise CandidateAuditError(f"{field} values are invalid.")
    metadata = _render_vul_association(association, record=candidate)
    if (
        candidate["description"] != metadata.description
        or candidate["cwe_id"] != list(metadata.cwe_ids)
        or candidate["project"] != association["project"]
        or candidate.get("lines") != association.get("rendered_lines")
    ):
        raise CandidateAuditError(f"{field} metadata/render identity differs.")


def _validate_interim_nonvul_candidate(
    candidate: Mapping[str, Any],
    *,
    task: Any,
    field: str,
) -> None:
    _exact_fields(candidate, INTERIM_NONVUL_CANDIDATE_FIELDS, field)
    association = _mapping(candidate.get("association"), f"{field}.association")
    _validate_interim_association_identity(
        association,
        task=task,
        kind="nonvul",
        field=f"{field}.association",
    )
    code = candidate.get("code")
    if (
        not isinstance(code, str)
        or not code.strip()
        or not isinstance(candidate.get("project"), str)
        or not candidate["project"]
        or candidate["project"] != association["project"]
    ):
        raise CandidateAuditError(f"{field} values are invalid.")
    _validate_nonvul_association_internal(association, candidate)


def _validate_interim_state(
    value: Mapping[str, Any],
    *,
    task: Any,
    path: Path,
) -> str:
    _exact_fields(value, INTERIM_STATE_FIELDS, f"interim state {path}")
    logical_task_id = value.get("logical_task_id")
    content_sha256 = value.get("content_sha256")
    if (
        value.get("schema_version") != ITEM_SCHEMA_VERSION
        or logical_task_id != task.logical_task_id
        or not isinstance(logical_task_id, str)
        or not BARE_SHA256.fullmatch(logical_task_id)
        or not isinstance(content_sha256, str)
        or not BARE_SHA256.fullmatch(content_sha256)
    ):
        raise CandidateAuditError(f"Interim state identity/schema is invalid: {path}.")
    unhashed = dict(value)
    unhashed.pop("content_sha256")
    try:
        expected_content_sha256 = _sha256_json(
            _json_normalized(unhashed, f"interim state {path}")
        )
    except (TypeError, ValueError) as exc:
        raise CandidateAuditError(
            f"Interim state content cannot be hashed: {path}."
        ) from exc
    if content_sha256 != expected_content_sha256:
        raise CandidateAuditError(f"Interim state content_sha256 differs: {path}.")
    source = _mapping(value.get("source"), f"interim state {path}.source")
    if dict(source) != _logical_source_descriptor(task):
        raise CandidateAuditError(
            f"Interim state source differs from its scoped logical task: {path}."
        )
    status = value.get("status")
    vul_candidates = value.get("vul_candidates")
    nonvul_candidates = value.get("nonvul_candidates")
    issues = value.get("issues")
    pool_total = value.get("nonvul_pool_total")
    if (
        status not in {"processed", "processed_with_review", "review", "excluded"}
        or not isinstance(vul_candidates, list)
        or not isinstance(nonvul_candidates, list)
        or not isinstance(issues, list)
        or type(pool_total) is not int
        or pool_total < 0
        or len(nonvul_candidates) != min(pool_total, NONVUL_STATE_BACKUP_LIMIT)
    ):
        raise CandidateAuditError(f"Interim state values are invalid: {path}.")
    if (
        (status == "processed" and issues)
        or (status == "processed_with_review" and not issues)
        or (status in {"review", "excluded"} and not issues)
        or (status == "excluded" and (vul_candidates or nonvul_candidates))
    ):
        raise CandidateAuditError(f"Interim state status/content differs: {path}.")
    normalized_issues: list[dict[str, Any]] = []
    for issue_index, raw_issue in enumerate(issues):
        issue = _mapping(raw_issue, f"interim state {path}.issues[{issue_index}]")
        expected_issue_fields = {"code", "message", "review", "context"}
        if "group_index" in issue:
            expected_issue_fields.add("group_index")
        if (
            set(issue) != expected_issue_fields
            or not isinstance(issue.get("code"), str)
            or not issue["code"]
            or not isinstance(issue.get("message"), str)
            or not issue["message"]
            or type(issue.get("review")) is not bool
            or not isinstance(issue.get("context"), Mapping)
            or (
                "group_index" in issue
                and (
                    type(issue["group_index"]) is not int
                    or issue["group_index"] < 0
                )
            )
        ):
            raise CandidateAuditError(
                f"Interim state issue is invalid: {path}:{issue_index}."
            )
        normalized_issues.append(
            _json_normalized(dict(issue), f"interim state {path}.issues[{issue_index}]")
        )
    identities: set[tuple[str, Any]] = set()
    for candidate_index, raw_candidate in enumerate(vul_candidates):
        candidate = _mapping(
            raw_candidate,
            f"interim state {path}.vul_candidates[{candidate_index}]",
        )
        _validate_interim_vul_candidate(
            candidate,
            task=task,
            field=f"interim state {path}.vul_candidates[{candidate_index}]",
        )
        identity = ("vul", candidate["association"]["group_index"])
        if identity in identities:
            raise CandidateAuditError(
                f"Interim state candidate identity is duplicated: {path}."
            )
        identities.add(identity)
    for candidate_index, raw_candidate in enumerate(nonvul_candidates):
        candidate = _mapping(
            raw_candidate,
            f"interim state {path}.nonvul_candidates[{candidate_index}]",
        )
        _validate_interim_nonvul_candidate(
            candidate,
            task=task,
            field=f"interim state {path}.nonvul_candidates[{candidate_index}]",
        )
        identity = ("nonvul", candidate["association"]["block_id"])
        if identity in identities:
            raise CandidateAuditError(
                f"Interim state candidate identity is duplicated: {path}."
            )
        identities.add(identity)
    isolation_issues = [
        issue
        for issue in normalized_issues
        if issue["context"].get("scope") in {"hunk", "component"}
    ]
    for candidate in (*vul_candidates, *nonvul_candidates):
        if candidate["association"]["isolation_issues"] != isolation_issues:
            raise CandidateAuditError(
                f"Interim state isolation context differs: {path}."
            )
    return content_sha256


def _item_tree_snapshot(
    items_root: Path,
) -> tuple[tuple[int, int, int, int, int], set[Path], set[Path]]:
    try:
        root_stat = items_root.lstat()
    except FileNotFoundError as exc:
        raise CandidateAuditError(
            f"Candidate-build interim items root is missing: {items_root}."
        ) from exc
    if not stat.S_ISDIR(root_stat.st_mode) or items_root.is_symlink():
        raise CandidateAuditError(
            f"Candidate-build interim items root is not a regular directory: {items_root}."
        )
    directories: set[Path] = set()
    files: set[Path] = set()
    try:
        root_entries = tuple(items_root.iterdir())
    except OSError as exc:
        raise CandidateAuditError(
            f"Unable to enumerate candidate-build interim items: {items_root}."
        ) from exc
    for entry in root_entries:
        entry_stat = entry.lstat()
        if stat.S_ISLNK(entry_stat.st_mode):
            raise CandidateAuditError(
                f"Candidate-build interim item inventory contains a symlink: {entry}."
            )
        if not stat.S_ISDIR(entry_stat.st_mode):
            raise CandidateAuditError(
                f"Candidate-build interim item inventory has an extra entry: {entry}."
            )
        directories.add(entry)
        for child in tuple(entry.iterdir()):
            child_stat = child.lstat()
            if stat.S_ISLNK(child_stat.st_mode):
                raise CandidateAuditError(
                    "Candidate-build interim item inventory contains a symlink: "
                    f"{child}."
                )
            if not stat.S_ISREG(child_stat.st_mode):
                raise CandidateAuditError(
                    f"Candidate-build interim item inventory has an extra entry: {child}."
                )
            files.add(child)
    identity = (
        root_stat.st_dev,
        root_stat.st_ino,
        root_stat.st_size,
        root_stat.st_mtime_ns,
        root_stat.st_ctime_ns,
    )
    return identity, directories, files


def _load_scoped_interim_state_inventory(
    items_root: Path,
    *,
    tasks: Sequence[Any],
    expected_inventory: Mapping[str, Any],
) -> tuple[tuple[_InterimStateFile, ...], dict[str, Any]]:
    """Load exactly one canonical, sealed interim item for every scoped task."""

    tasks_by_id = {task.logical_task_id: task for task in tasks}
    if len(tasks_by_id) != len(tasks) or any(
        not isinstance(logical_task_id, str)
        or not BARE_SHA256.fullmatch(logical_task_id)
        for logical_task_id in tasks_by_id
    ):
        raise CandidateAuditError("Scoped logical tasks have invalid/duplicate identities.")
    expected_files = {
        items_root / logical_task_id[:2] / f"{logical_task_id}.json"
        for logical_task_id in tasks_by_id
    }
    expected_directories = {path.parent for path in expected_files}
    root_identity, actual_directories, actual_files = _item_tree_snapshot(items_root)
    if actual_directories != expected_directories or actual_files != expected_files:
        missing = sorted(str(path) for path in expected_files - actual_files)
        extra = sorted(str(path) for path in actual_files - expected_files)
        extra_directories = sorted(
            str(path) for path in actual_directories - expected_directories
        )
        raise CandidateAuditError(
            "Candidate-build interim item inventory differs from scoped tasks: "
            f"missing={missing[:5]}, extra={extra[:5]}, "
            f"extra_directories={extra_directories[:5]}."
        )

    state_files: list[_InterimStateFile] = []
    inventory_rows: list[list[str]] = []
    for logical_task_id in sorted(tasks_by_id):
        path = items_root / logical_task_id[:2] / f"{logical_task_id}.json"
        value = _json_object(path, "candidate-build interim item")
        content_sha256 = _validate_interim_state(
            value,
            task=tasks_by_id[logical_task_id],
            path=path,
        )
        state_files.append(
            _InterimStateFile(
                path=path,
                logical_task_id=logical_task_id,
                content_sha256=content_sha256,
            )
        )
        inventory_rows.append([logical_task_id, content_sha256])

    final_root_identity, final_directories, final_files = _item_tree_snapshot(items_root)
    if (
        final_root_identity != root_identity
        or final_directories != actual_directories
        or final_files != actual_files
    ):
        raise CandidateAuditError(
            "Candidate-build interim item inventory changed while it was read."
        )
    actual_inventory = {
        "schema_version": STATE_INVENTORY_SCHEMA_VERSION,
        "items": len(inventory_rows),
        "identity_sha256": f"sha256:{_sha256_json(inventory_rows)}",
    }
    if dict(expected_inventory) != actual_inventory:
        raise CandidateAuditError(
            "Candidate-build summary state inventory differs from scoped interim items."
        )
    return tuple(state_files), actual_inventory


def _read_bound_interim_state(entry: _InterimStateFile) -> dict[str, Any]:
    """Re-read one validated state while preserving its inventory binding."""

    value = _json_object(entry.path, "candidate-build interim item replay")
    unhashed = dict(value)
    content_sha256 = unhashed.pop("content_sha256", None)
    try:
        actual = _sha256_json(
            _json_normalized(unhashed, "candidate-build interim item replay")
        )
    except (TypeError, ValueError) as exc:
        raise CandidateAuditError(
            f"Candidate-build interim item cannot be rebound: {entry.path}."
        ) from exc
    if (
        set(value) != INTERIM_STATE_FIELDS
        or value.get("logical_task_id") != entry.logical_task_id
        or content_sha256 != entry.content_sha256
        or actual != entry.content_sha256
    ):
        raise CandidateAuditError(
            f"Candidate-build interim item changed after inventory validation: {entry.path}."
        )
    return value


def _validate_review_ledger(
    rows: Sequence[Mapping[str, Any]],
    *,
    tasks: Sequence[Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Close every review/gap row against the exact logical source scope."""

    tasks_by_id = {task.logical_task_id: task for task in tasks}
    if len(tasks_by_id) != len(tasks):
        raise CandidateAuditError("Logical audit tasks contain duplicate identities.")
    isolation_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    codes: Counter[str] = Counter()
    routes: Counter[str] = Counter()
    fingerprints: set[str] = set()
    for index, raw in enumerate(rows):
        row = _mapping(raw, f"review[{index}]")
        expected_fields = {
            "logical_task_id",
            "source",
            "code",
            "message",
            "review",
            "context",
        }
        if "group_index" in row:
            expected_fields.add("group_index")
        if set(row) != expected_fields:
            raise CandidateAuditError(f"review[{index}] has invalid fields.")
        logical_task_id = row["logical_task_id"]
        task = tasks_by_id.get(logical_task_id)
        if task is None:
            raise CandidateAuditError(
                f"review[{index}] is outside the processed logical scope."
            )
        source = _mapping(row["source"], f"review[{index}].source")
        if dict(source) != _logical_source_descriptor(task):
            raise CandidateAuditError(
                f"review[{index}] source differs from the logical rollup."
            )
        if (
            not isinstance(row["code"], str)
            or not row["code"]
            or not isinstance(row["message"], str)
            or not row["message"]
            or type(row["review"]) is not bool
            or not isinstance(row["context"], Mapping)
        ):
            raise CandidateAuditError(f"review[{index}] has invalid values.")
        if "group_index" in row and (
            type(row["group_index"]) is not int or row["group_index"] < 0
        ):
            raise CandidateAuditError(f"review[{index}].group_index is invalid.")
        normalized = _json_normalized(dict(row), f"review[{index}]")
        fingerprint = _sha256_json(normalized)
        if fingerprint in fingerprints:
            raise CandidateAuditError("Review ledger contains an exact duplicate row.")
        fingerprints.add(fingerprint)
        codes[row["code"]] += 1
        routes["review" if row["review"] else "excluded"] += 1
        context = row["context"]
        if isinstance(context, Mapping) and context.get("scope") in {
            "hunk",
            "component",
        }:
            if "group_index" in row:
                raise CandidateAuditError(
                    "An isolated hunk/component review cannot carry group_index."
                )
            isolation_by_task[logical_task_id].append(
                _validate_isolation_issue(
                    {
                        "code": row["code"],
                        "message": row["message"],
                        "review": row["review"],
                        "context": dict(context),
                    },
                    f"review[{index}]",
                )
            )
    for logical_task_id, issues in isolation_by_task.items():
        if issues != sorted(issues, key=_isolation_issue_sort_key):
            raise CandidateAuditError(
                f"Isolation reviews are not canonical for {logical_task_id}."
            )
    statistics = {
        "rows": len(rows),
        "route": dict(sorted(routes.items())),
        "issue_code": dict(sorted(codes.items())),
        "isolation_rows": sum(len(value) for value in isolation_by_task.values()),
        "isolation_tasks": len(isolation_by_task),
        "traceability_failures": 0,
    }
    return dict(isolation_by_task), statistics


def _verify_source_exclusion_ledger(
    rows: Sequence[Mapping[str, Any]],
    *,
    tasks: Sequence[Any],
    role_result: SourceRoleResult,
    provenance: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Prove every deterministic source exclusion is exact and has no output."""

    expected: dict[str, dict[str, Any]] = {}
    role_tasks = 0
    nonproduction_tasks = 0
    for task in tasks:
        decision = role_result.decisions_by_logical_task_id.get(
            task.logical_task_id
        )
        if decision is not None:
            issue = source_role_review_issue(decision)
            role_tasks += 1
        else:
            issue = nonproduction_source_issue(task.old_path, task.new_path)
            if issue is None:
                continue
            nonproduction_tasks += 1
        expected[task.logical_task_id] = {
            "logical_task_id": task.logical_task_id,
            "source": _logical_source_descriptor(task),
            **issue,
        }

    policy_codes = {SOURCE_ROLE_ISSUE_CODE, "nonproduction_source_path"}
    actual: dict[str, dict[str, Any]] = {}
    for raw in rows:
        if raw.get("code") not in policy_codes:
            continue
        logical_task_id = raw.get("logical_task_id")
        if not isinstance(logical_task_id, str) or logical_task_id in actual:
            raise CandidateAuditError(
                "Source-exclusion review rows are duplicated or malformed."
            )
        actual[logical_task_id] = dict(raw)
    if actual != expected:
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        changed = sorted(
            logical_task_id
            for logical_task_id in set(actual).intersection(expected)
            if actual[logical_task_id] != expected[logical_task_id]
        )
        raise CandidateAuditError(
            "Deterministic source-exclusion ledger differs: "
            f"missing={missing[:10]}, extra={extra[:10]}, changed={changed[:10]}."
        )

    output_tasks: set[str] = set()
    for sidecar in provenance:
        associations = sidecar.get("associations")
        if not isinstance(associations, list):
            raise CandidateAuditError(
                "Candidate provenance associations are invalid during exclusion audit."
            )
        for association in associations:
            if not isinstance(association, Mapping):
                raise CandidateAuditError(
                    "Candidate provenance association is invalid during exclusion audit."
                )
            logical_task_id = association.get("logical_task_id")
            if isinstance(logical_task_id, str):
                output_tasks.add(logical_task_id)
    leaked = sorted(set(expected).intersection(output_tasks))
    if leaked:
        raise CandidateAuditError(
            f"Deterministically excluded source tasks reached output: {leaked[:10]}."
        )
    return {
        "excluded_scoped_logical_tasks": len(expected),
        "source_role_tasks": role_tasks,
        "nonproduction_path_tasks": nonproduction_tasks,
        "output_leaks": 0,
    }


def _verify_isolation_review_replay(
    isolation_reviews: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    tasks_by_id: Mapping[str, Any],
    readers: Mapping[str, AcquisitionReader],
    progress: ProgressCallback | None,
) -> dict[str, Any]:
    """Re-extract every isolated task and prove its issue ledger is complete."""

    issue_count = 0
    for task_index, logical_task_id in enumerate(sorted(isolation_reviews), start=1):
        task = tasks_by_id[logical_task_id]
        if task.status != "M":
            raise CandidateAuditError(
                "An isolation review is attached to a non-pairable source task."
            )
        reader = readers[task.source_run_id]
        try:
            material = reader.load(task.source_task)
            outcome = extract_candidate_inventory_isolated(
                before_source=material.before_code,
                after_source=material.after_code,
                language=material.language,
                patch=material.file_patch,
            )
        except Exception as exc:
            raise CandidateAuditError(
                f"Isolation review cannot be replayed for {logical_task_id}."
            ) from exc
        observed = [
            _json_normalized(issue.to_review_dict(), "replayed isolation issue")
            for issue in outcome.issues
        ]
        expected = [dict(issue) for issue in isolation_reviews[logical_task_id]]
        if observed != expected:
            raise CandidateAuditError(
                f"Isolation review ledger differs after replay for {logical_task_id}."
            )
        issue_count += len(observed)
        if progress is not None and (
            task_index % 100 == 0 or task_index == len(isolation_reviews)
        ):
            progress(
                "candidate-audit isolation reviews "
                f"{task_index:,}/{len(isolation_reviews):,}."
            )
    return {
        "tasks": len(isolation_reviews),
        "issues": issue_count,
        "replay_failures": 0,
    }


def _load_and_verify_inputs(
    paths: _InputPaths,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    CandidateBuildConfig,
]:
    summary = _json_object(paths.summary, "candidate-build summary")
    if (
        summary.get("schema_version") != PIPELINE_SCHEMA_VERSION
        or summary.get("status")
        not in {
            "completed",
            "completed_with_gaps",
            "completed_limited",
            "completed_limited_with_gaps",
        }
        or summary.get("run_id") != paths.run_id
    ):
        raise CandidateAuditError("Candidate-build summary is not a supported terminal run.")
    identity = _mapping(summary.get("identity"), "summary.identity")
    unhashed_identity = dict(identity)
    claimed_identity_sha256 = unhashed_identity.pop("identity_sha256", None)
    if claimed_identity_sha256 != f"sha256:{_sha256_json(unhashed_identity)}":
        raise CandidateAuditError("Candidate-build identity hash differs.")
    if (
        identity.get("implementation_sha256")
        != candidate_build_implementation_sha256()
    ):
        raise CandidateAuditError(
            "Candidate build was not produced by the current implementation."
        )
    config_raw = _mapping(identity.get("config"), "summary.identity.config")
    try:
        config = CandidateBuildConfig.from_mapping(config_raw, env={})
    except Exception as exc:
        raise CandidateAuditError("Candidate-build config in summary is invalid.") from exc
    if config.data_root != paths.data_root:
        raise CandidateAuditError("Candidate-build config data_root differs from audit input.")
    outputs = _mapping(summary.get("outputs"), "summary.outputs")
    expected_paths = {
        "root": paths.processed_root,
        "records_jsonl": paths.records,
        "provenance_jsonl": paths.provenance,
        "review_jsonl": paths.review,
        "annotation_manifest_jsonl": paths.annotation_manifest,
        "hf_dataset": paths.hf_dataset,
    }
    for field, expected in expected_paths.items():
        if Path(str(outputs.get(field))) != expected:
            raise CandidateAuditError(f"summary.outputs.{field} differs from canonical path.")
    for field, hash_field in (
        ("records_jsonl", "records_jsonl_sha256"),
        ("provenance_jsonl", "provenance_jsonl_sha256"),
        ("review_jsonl", "review_jsonl_sha256"),
        ("annotation_manifest_jsonl", "annotation_manifest_jsonl_sha256"),
    ):
        expected_hash = _validate_hash(outputs.get(hash_field), f"summary.outputs.{hash_field}")
        if _sha256_file(Path(outputs[field]), field) != expected_hash:
            raise CandidateAuditError(f"Candidate-build output hash mismatch: {field}.")
    hf_hash = _validate_hash(
        outputs.get("hf_dataset_sha256"), "summary.outputs.hf_dataset_sha256"
    )
    if _sha256_tree(paths.hf_dataset) != hf_hash:
        raise CandidateAuditError("Candidate-build HF dataset hash mismatch.")

    run_manifest = _json_object(paths.run_manifest, "candidate-build run manifest")
    if (
        run_manifest.get("schema_version") != RUN_MANIFEST_SCHEMA_VERSION
        or run_manifest.get("status") != "completed"
        or run_manifest.get("identity") != dict(identity)
        or Path(str(run_manifest.get("summary"))) != paths.summary
        or run_manifest.get("summary_sha256")
        != _sha256_file(paths.summary, "candidate-build summary")
    ):
        raise CandidateAuditError("Candidate-build run manifest does not close.")

    records = _jsonl(paths.records, "candidate records")
    provenance = _jsonl(paths.provenance, "candidate provenance")
    reviews = _jsonl(paths.review, "candidate review ledger")
    annotation_manifest = _jsonl(
        paths.annotation_manifest,
        "candidate annotation manifest",
    )
    if not records or len(records) != len(provenance):
        raise CandidateAuditError("Candidate records/provenance counts are empty or unequal.")
    if len(annotation_manifest) != len(records):
        raise CandidateAuditError(
            "Candidate annotation manifest count differs from records."
        )
    dataset_summary = _mapping(summary.get("dataset"), "summary.dataset")
    label_summary = _mapping(dataset_summary.get("label"), "summary.dataset.label")
    split_summary = _mapping(dataset_summary.get("split"), "summary.dataset.split")
    if (
        dataset_summary.get("samples") != len(records)
        or dataset_summary.get("fields") != REQUIRED_COLUMNS
        or dict(split_summary) != {"all": len(records)}
        or label_summary.get("vul_candidate") != sum(bool(row.get("label")) for row in records)
        or label_summary.get("nonvul_candidate")
        != sum(row.get("label") is False for row in records)
    ):
        raise CandidateAuditError("Candidate-build summary dataset counts do not close.")
    statistics = _mapping(summary.get("statistics"), "summary.statistics")
    if statistics.get("review_items") != len(reviews):
        raise CandidateAuditError("Candidate-build review ledger count does not close.")
    if any(not isinstance(row.get("code"), str) for row in reviews):
        raise CandidateAuditError("Candidate-build review issue code is invalid.")
    expected_review_codes = dict(
        sorted(Counter(row["code"] for row in reviews).items())
    )
    if statistics.get("review_issue_code") != expected_review_codes:
        raise CandidateAuditError(
            "Candidate-build review issue-code counts do not close."
        )
    if summary.get("annotation_complete") is not False:
        raise CandidateAuditError("Candidate build incorrectly claims completed annotation.")
    expected_routes = {
        route: count
        for route, count in (
            ("vul_annotation", label_summary.get("vul_candidate")),
            ("nonvul_assessment", label_summary.get("nonvul_candidate")),
        )
        if count
    }
    if summary.get("annotation_routes") != expected_routes:
        raise CandidateAuditError("Candidate annotation route counts do not close.")
    for index, (record, manifest_item) in enumerate(
        zip(records, annotation_manifest, strict=True)
    ):
        expected_manifest_item = {
            "schema_version": "flow4.annotation_run_manifest_item.v1",
            "run_id": f"annotation_{paths.run_id}",
            "shard_id": index // 100,
            "row_index": index,
            "sample_id": str(index),
            "label": record.get("label"),
            "split": "all",
            "source_id": record.get("source_id"),
        }
        if manifest_item != expected_manifest_item:
            raise CandidateAuditError(
                f"Candidate annotation manifest differs at row {index}."
            )
    scope = _mapping(summary.get("scope"), "summary.scope")
    if scope.get("date_range") != config.date_range.to_dict():
        raise CandidateAuditError("Candidate-build scope date range differs from config.")
    policy = _mapping(summary.get("policy"), "summary.policy")
    required_policy = {
        "same_file_only": True,
        "vul_unit": "connected_patch_seed_group_plus_direct_dependencies",
        "direct_dependency_resolution": "same_file_unique_definition_only",
        "shared_dependency_seed_merge": False,
        "line_addressable_groups": True,
        "nonvul_unit": "unchanged_complete_function_or_method",
        "nonvul_per_cve": config.nonvul_per_cve,
        "nonvul_target_min": config.nonvul_target_min,
        "exact_dedup": True,
        "cross_label_exact_code_forbidden": True,
        "source_role_gate": "same_cve_repository_fixes_trailer_v1",
        "merge_commit_source_delta": "first_parent_only_v1",
        "nonproduction_source_paths": "excluded_v2",
        "advisory_path_mismatched_vul": "excluded_v2",
        "nonrepair_commit_messages": "excluded",
        "nonexecutable_vul_changes": "excluded_v3",
        "explicit_advisory_negative_scope": "excluded_v1",
        "opaque_dependency_version_updates": "excluded_v1",
        "neutral_alignment_callsites": "excluded",
        "explicit_advisory_scope_relevance": (
            "strong_function_required_when_matched_or_no_explicit_cpp_path_"
            "and_matched_component_required_v2"
        ),
        "bundled_dependency_update_relevance": (
            "after_explicit_and_token_gates_positive_only_scope_max_v2"
        ),
        "generic_fork_merge_without_positive_scope_evidence": (
            "exclude_token_eligible_pairs_at_10_pairs_10_cpp_files_or_when_"
            "oversized_anchor_lost_at_2_pairs_4_cpp_files_v1"
        ),
        "human_audited_positive_scope": audited_scope_policy_descriptor(),
        "nonvul_requires_retained_same_file_vul": True,
        "advisory_named_nonvul": "excluded",
        "symbol_connected_nonvul": "excluded",
        "changed_symbol_direct_caller_nonvul": (
            "excluded_same_cve_repository_commit_one_hop_ast_conservative_basename"
        ),
        "multi_cve_primary_metadata": "deterministic_relevance_ranked",
        "tokenizer": config.tokenizer_name,
        "tokenizer_revision": GPT2_TOKENIZER_REVISION,
        "max_src_tokens": config.max_src_tokens,
        "truncation": False,
    }
    if dict(policy) != required_policy:
        raise CandidateAuditError("Candidate-build policy differs from audited contract.")

    try:
        from datasets import load_from_disk

        dataset = load_from_disk(str(paths.hf_dataset))
    except Exception as exc:
        raise CandidateAuditError("Unable to load candidate HF dataset offline.") from exc
    if list(dataset.column_names) != REQUIRED_COLUMNS or len(dataset) != len(records):
        raise CandidateAuditError("HF dataset schema/count differs from records JSONL.")
    for index, record in enumerate(records):
        if dict(dataset[index]) != record:
            raise CandidateAuditError(f"HF dataset row differs at index {index}.")
    return summary, records, provenance, reviews, config


def _write_audit_outputs(
    output_dir: Path,
    *,
    sample_rows: list[dict[str, Any]],
    review_rows: list[dict[str, Any]],
    summary: dict[str, Any],
) -> dict[str, Any]:
    if not output_dir.is_absolute():
        raise CandidateAuditError("Audit output_dir must be absolute.")
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Audit output directory already exists: {output_dir}.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.parent / f".{output_dir.name}.staging.{uuid.uuid4().hex}"
    staging.mkdir(parents=False, exist_ok=False)
    try:
        sample_path = staging / "sample_manifest.jsonl"
        review_path = staging / "automatic_review.jsonl"
        atomic_write_jsonl(sample_path, sample_rows)
        atomic_write_jsonl(review_path, review_rows)
        completed = {
            **summary,
            "outputs": {
                "root": str(output_dir),
                "audit_summary": str(output_dir / "audit_summary.json"),
                "sample_manifest": str(output_dir / sample_path.name),
                "sample_manifest_sha256": _sha256_file(
                    sample_path, "sample manifest"
                ),
                "automatic_review": str(output_dir / review_path.name),
                "automatic_review_sha256": _sha256_file(
                    review_path, "automatic review"
                ),
            },
        }
        atomic_write_json(staging / "audit_summary.json", completed)
        os.replace(staging, output_dir)
        return completed
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def run_candidate_audit(
    *,
    data_root: Path,
    run_id: str,
    output_dir: Path,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Audit every candidate and independently reload the deterministic sample."""

    data_root = Path(data_root)
    output_dir = Path(output_dir)
    if not data_root.is_absolute():
        raise CandidateAuditError("Candidate audit data_root must be absolute.")
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise CandidateAuditError(f"Invalid candidate-build run id: {run_id!r}.")
    paths = _InputPaths(data_root=data_root, run_id=run_id)
    if not output_dir.is_absolute():
        raise CandidateAuditError("Audit output_dir must be absolute.")
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Audit output directory already exists: {output_dir}.")
    implementation_sha256 = audit_implementation_sha256()
    if output_dir == paths.processed_root or paths.processed_root in output_dir.parents:
        raise CandidateAuditError("Audit output_dir must not modify the canonical run.")
    summary, records, provenance, review_ledger, config = _load_and_verify_inputs(
        paths
    )
    input_guard = {
        "summary_sha256": _sha256_file(paths.summary, "candidate-build summary"),
        "records_sha256": _sha256_file(paths.records, "candidate records"),
        "provenance_sha256": _sha256_file(
            paths.provenance, "candidate provenance"
        ),
        "review_sha256": _sha256_file(paths.review, "candidate review ledger"),
        "annotation_manifest_sha256": _sha256_file(
            paths.annotation_manifest,
            "candidate annotation manifest",
        ),
        "hf_dataset_sha256": _sha256_tree(paths.hf_dataset),
    }

    logical = LogicalRollupReader(
        data_root,
        config.rollup_collection_id,
        date_start=config.date_start,
        date_end=config.date_end,
    )
    identity = summary["identity"]
    if identity.get("logical_rollup_identity_sha256") != logical.summary.get(
        "identity_sha256"
    ):
        raise CandidateAuditError("Candidate build/logical rollup identity mismatch.")
    if identity.get("reconciliation_snapshot_sha") != (
        logical.reconciliation_snapshot_sha
    ):
        raise CandidateAuditError(
            "Candidate build/reconciliation snapshot identity mismatch."
        )
    max_items = identity.get("max_items")
    if max_items is not None and (type(max_items) is not int or max_items < 1):
        raise CandidateAuditError("Candidate build max_items identity is invalid.")
    all_logical_tasks = logical.tasks()
    logical_tasks = (
        all_logical_tasks
        if max_items is None
        else all_logical_tasks[:max_items]
    )
    expected_scope = {
        **logical.scope_counts,
        "processed_source_associations": len(logical_tasks),
        "limited": max_items is not None,
        "max_items": max_items,
        "date_range": config.date_range.to_dict(),
    }
    if summary.get("scope") != expected_scope:
        raise CandidateAuditError("Candidate-build scope does not close to the rollup.")
    tasks_by_id = {task.logical_task_id: task for task in logical_tasks}
    statistics = _mapping(summary.get("statistics"), "summary.statistics")
    expected_state_inventory = _mapping(
        statistics.get("state_inventory"),
        "summary.statistics.state_inventory",
    )
    state_files, state_inventory = _load_scoped_interim_state_inventory(
        paths.items_root,
        tasks=logical_tasks,
        expected_inventory=expected_state_inventory,
    )
    state_files_by_task = {
        entry.logical_task_id: entry for entry in state_files
    }
    state_files = tuple(
        state_files_by_task[task.logical_task_id] for task in logical_tasks
    )
    input_guard["state_inventory_identity_sha256"] = state_inventory[
        "identity_sha256"
    ]
    source_role_result = build_source_role_decisions(
        all_logical_tasks,
        logical.readers,
    )
    scoped_task_ids = set(tasks_by_id)
    expected_role_statistics = {
        **source_role_result.stats.to_dict(),
        "excluded_scoped_logical_tasks": sum(
            logical_task_id in scoped_task_ids
            for logical_task_id in source_role_result.decisions_by_logical_task_id
        ),
    }
    if summary["statistics"].get("source_role_gate") != expected_role_statistics:
        raise CandidateAuditError(
            "Candidate-build source-role statistics do not reproduce."
        )
    isolation_reviews, review_statistics = _validate_review_ledger(
        review_ledger,
        tasks=logical_tasks,
    )

    tokenizer = build_tokenizer(config.tokenizer_name)
    manifest_cache: dict[tuple[str, str], EvidenceManifest] = {}
    metadata_cache: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    nonvul_metadata_cache: dict[tuple[str, str, str], MetadataClaims] = {}
    validated: list[dict[str, Any]] = []
    source_ids: set[str] = set()
    vul_pairs: set[tuple[str, str]] = set()
    vul_side_codes: set[str] = set()
    nonvul_codes: set[str] = set()
    nonvul_cve_rows: Counter[str] = Counter()
    for index, (record, sidecar) in enumerate(zip(records, provenance, strict=True)):
        try:
            _validate_record(record, index)
            if record["source_id"] in source_ids:
                raise CandidateAuditError("Candidate source_id is duplicated.")
            source_ids.add(record["source_id"])
            check = _validate_provenance(
                record,
                sidecar,
                logical=logical,
                tokenizer=tokenizer,
                max_src_tokens=config.max_src_tokens,
                manifest_cache=manifest_cache,
                metadata_cache=metadata_cache,
                nonvul_metadata_cache=nonvul_metadata_cache,
                isolation_reviews=isolation_reviews,
            )
            validated.append(check)
            if record["label"]:
                pair = (record["code"], record["fixed_code"])
                if pair in vul_pairs:
                    raise CandidateAuditError("Exact vul pair survived deduplication.")
                vul_pairs.add(pair)
                vul_side_codes.update(pair)
            else:
                if record["code"] in nonvul_codes:
                    raise CandidateAuditError("Exact nonvul code survived deduplication.")
                nonvul_codes.add(record["code"])
                for cve_id in check["cve_ids"]:
                    nonvul_cve_rows[cve_id] += 1
        except CandidateAuditError as exc:
            raise CandidateAuditError(
                f"Hard gate failed for record {index} ({record.get('source_id')}): {exc}"
            ) from exc
        if progress is not None and (index + 1) % 1_000 == 0:
            progress(f"candidate-audit automatic gates {index + 1:,}/{len(records):,}.")
    if vul_side_codes & nonvul_codes:
        raise CandidateAuditError("Exact code occurs in both vul and nonvul routes.")
    semantic_vul_side_hashes: set[str] = set()
    vul_scope_gate_replay = _verify_scoped_vul_gate_replay(
        state_files,
        provenance,
        tokenizer=tokenizer,
        max_src_tokens=config.max_src_tokens,
        semantic_vul_side_hashes=semantic_vul_side_hashes,
    )
    if (
        statistics.get("raw_vul_candidates")
        != vul_scope_gate_replay["raw_vul_candidates"]
        or statistics.get("oversized_vul_removed")
        != vul_scope_gate_replay["explicit_scope_eligible"]
        - vul_scope_gate_replay["token_eligible"]
    ):
        raise CandidateAuditError(
            "Candidate-build vul scope/token statistics do not reproduce."
        )
    _verify_nonvul_has_retained_same_file_vul(provenance)
    _verify_changed_symbol_direct_callers(provenance)
    nonvul_selection_replay = _verify_nonvul_selection_replay(
        state_files,
        provenance,
        tokenizer=tokenizer,
        max_src_tokens=config.max_src_tokens,
        scoped_cves=(task.cve_id for task in logical_tasks),
        nonvul_per_cve=config.nonvul_per_cve,
        nonvul_target_min=config.nonvul_target_min,
        semantic_vul_side_hashes=semantic_vul_side_hashes,
        producer_statistics=statistics,
    )
    over_limit = {
        cve_id: count
        for cve_id, count in nonvul_cve_rows.items()
        if count > config.nonvul_per_cve
    }
    if over_limit:
        raise CandidateAuditError(f"CVE nonvul count exceeds seven: {over_limit}.")

    source_exclusions = _verify_source_exclusion_ledger(
        review_ledger,
        tasks=logical_tasks,
        role_result=source_role_result,
        provenance=provenance,
    )

    sample_rows, sample_statistics = _build_sample_manifest(
        records, provenance, validated
    )
    if not sample_rows:
        raise CandidateAuditError("Candidate audit sampling produced no row.")
    fresh_readers = {
        run: AcquisitionReader(data_root, run) for run in logical.source_run_ids
    }
    isolation_replay = _verify_isolation_review_replay(
        isolation_reviews,
        tasks_by_id=tasks_by_id,
        readers=fresh_readers,
        progress=progress,
    )
    records_by_source = {record["source_id"]: record for record in records}
    provenance_by_source = {
        sidecar["source_id"]: sidecar for sidecar in provenance
    }
    sample_results = _verify_sample_records(
        sample_rows,
        records_by_source=records_by_source,
        provenance_by_source=provenance_by_source,
        readers=fresh_readers,
        logical=logical,
        progress=progress,
    )
    samples_by_source = {row["source_id"]: row for row in sample_rows}
    review_rows: list[dict[str, Any]] = []
    for record, sidecar, check in zip(records, provenance, validated, strict=True):
        source_id = record["source_id"]
        sample = samples_by_source.get(source_id)
        review_rows.append(
            {
                "schema_version": REVIEW_SCHEMA_VERSION,
                "record_id": record["id"],
                "source_id": source_id,
                "candidate_kind": check["candidate_kind"],
                "cve_ids": check["cve_ids"],
                "association_count": check["association_count"],
                "hard_gate_status": "passed",
                "metadata_claims_status": "passed" if record["label"] else "not_applicable",
                "primary_context_status": "passed",
                "risk_reasons": list(_risk_reasons(record, sidecar)),
                "sampled": sample is not None,
                "sample_inclusion_reasons": (
                    [] if sample is None else sample["inclusion_reasons"]
                ),
                "independent_cas_review": sample_results.get(source_id),
            }
        )

    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    audit_summary = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "status": "passed",
        "run_id": run_id,
        "audited_at": now,
        "offline": True,
        "implementation_sha256": implementation_sha256,
        "canonical_summary_modified": False,
        "input": {
            "processed_root": str(paths.processed_root),
            **input_guard,
        },
        "automatic_gate": {
            "records": len(records),
            "vul_candidates": sum(record["label"] for record in records),
            "nonvul_candidates": sum(not record["label"] for record in records),
            "associations": sum(item["association_count"] for item in validated),
            "eligible_cves": len(
                {
                    cve_id
                    for item in validated
                    for cve_id in item["cve_ids"]
                }
            ),
            "metadata_artifact_claim_sets": len(metadata_cache),
            "nonvul_metadata_screenings": len(nonvul_metadata_cache),
            "nonvul_cves": len(nonvul_cve_rows),
            "nonvul_per_cve_max": max(nonvul_cve_rows.values(), default=0),
            "hard_gate_failures": 0,
        },
        "vul_scope_gate_replay": vul_scope_gate_replay,
        "nonvul_selection_replay": nonvul_selection_replay,
        "review_ledger": review_statistics,
        "source_exclusions": source_exclusions,
        "isolation_replay": isolation_replay,
        "sample": sample_statistics,
    }
    final_guard = {
        "summary_sha256": _sha256_file(paths.summary, "candidate-build summary"),
        "records_sha256": _sha256_file(paths.records, "candidate records"),
        "provenance_sha256": _sha256_file(
            paths.provenance, "candidate provenance"
        ),
        "review_sha256": _sha256_file(paths.review, "candidate review ledger"),
        "annotation_manifest_sha256": _sha256_file(
            paths.annotation_manifest,
            "candidate annotation manifest",
        ),
        "hf_dataset_sha256": _sha256_tree(paths.hf_dataset),
        "state_inventory_identity_sha256": state_inventory["identity_sha256"],
    }
    if final_guard != input_guard:
        raise CandidateAuditError("Canonical candidate inputs changed during audit.")
    if audit_implementation_sha256() != implementation_sha256:
        raise CandidateAuditError(
            "Candidate audit implementation changed while the audit was active."
        )
    return _write_audit_outputs(
        output_dir,
        sample_rows=sample_rows,
        review_rows=review_rows,
        summary=audit_summary,
    )


__all__ = [
    "AUDIT_SCHEMA_VERSION",
    "CandidateAuditError",
    "FIXED_SAMPLE_SEED",
    "audit_implementation_sha256",
    "run_candidate_audit",
]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diagvul collect audit-candidates",
        description="Audit a completed candidate-build run without network access."
    )
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        summary = run_candidate_audit(
            data_root=args.data_root.resolve(),
            run_id=args.run_id,
            output_dir=args.output_dir.resolve(),
            progress=lambda message: print(message, flush=True),
        )
    except (CandidateAuditError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"candidate-build audit failed: {exc}", file=sys.stderr)
        return 1
    print(
        "candidate-build audit passed: "
        f"{summary['automatic_gate']['records']:,} records; "
        f"{summary['sample']['samples']:,} independently reloaded samples.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
