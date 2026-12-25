"""Deterministic construction of annotation-ready vul/nonvul candidates."""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence
import uuid

from diagvul.collection.source.extract import ExtractionError
from diagvul.collection.source.extract import (
    SourceCallEdge,
    extract_candidate_inventory_isolated,
)
from diagvul.collection.source.loader import SourceMaterial, SourceReadError
from diagvul.collection.source.schema import SourceBlock
from diagvul.collection.source.rendering import (
    GPT2_TOKENIZER_REVISION,
    _render_side,
    build_tokenizer,
)
from diagvul.collection.storage import (
    atomic_write_json,
    atomic_write_jsonl,
    read_json_object,
    read_jsonl,
)
from diagvul.clean.tokenization import count_code_tokens
from diagvul.common.schema import FEATURES, REQUIRED_COLUMNS

from .audited_scope import (
    audited_scope_policy_descriptor,
    audited_vul_scope_decision,
)
from .config import CandidateBuildConfig
from .clusters import edit_signature_sha256, lineage_cluster_ids, repair_cluster_id
from .logical_loader import LogicalRollupReader, LogicalSourceTask
from .metadata import extract_metadata_claims
from .semantic_policy import (
    association_description_path_mismatch,
    extract_explicit_component_names,
    extract_explicit_function_names,
    extract_explicit_program_paths,
    extract_explicit_source_paths,
    extract_strong_explicit_function_names,
    generic_fork_merge_commit_message,
    nonrepair_commit_message_issue,
    nonproduction_source_issue,
    unchanged_block_symbol_is_named,
    vul_association_negative_scope_issue,
    vul_association_neutral_alignment_callsite_issue,
    vul_association_nonexecutable_issue,
    vul_association_opaque_dependency_update_issue,
    vul_association_explicit_component_matches,
    vul_association_is_dependency_bundle,
    vul_association_metadata_relevance_score,
    vul_association_metadata_sort_key,
    vul_association_strong_function_matches,
)
from .source_roles import (
    SourceRoleDecision,
    build_source_role_decisions,
    source_role_review_issue,
)


PIPELINE_SCHEMA_VERSION = "cvedata_collect.candidate_build.pipeline.v4"
ITEM_SCHEMA_VERSION = "cvedata_collect.candidate_build.item.v4"
PROVENANCE_SCHEMA_VERSION = "cvedata_collect.candidate_provenance.v4"
RUN_MANIFEST_SCHEMA_VERSION = "cvedata_collect.candidate_build.run.v4"
NONVUL_STATE_BACKUP_LIMIT = 64
GENERIC_MERGE_MASS_MIN_PAIRS = 10
GENERIC_MERGE_MASS_MIN_CPP_FILES = 10
GENERIC_MERGE_ANCHOR_MIN_PAIRS = 2
GENERIC_MERGE_ANCHOR_MIN_CPP_FILES = 4
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
ProgressCallback = Callable[[str], None]


def _candidate_policy(config: CandidateBuildConfig) -> dict[str, Any]:
    config.validate()
    return {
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


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_text(value: str) -> str:
    return _sha256_bytes(value.encode("utf-8"))


def _sha256_json(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return _sha256_bytes(payload)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_tree(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(candidate for candidate in path.rglob("*") if candidate.is_file()):
        relative = item.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        with item.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def candidate_build_implementation_sha256() -> str:
    """Fingerprint only modules that can affect candidate-build output."""

    candidate_root = Path(__file__).resolve().parent
    extraction_root = candidate_root.parent / "source"
    source_root = candidate_root.parents[1]
    paths = [
        *(
            candidate_root / name
            for name in (
                "clusters.py",
                "config.py",
                "audited_scope.py",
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
        source_root / "annotate" / "inputs" / "contexts.py",
        source_root / "annotate" / "inputs" / "evidence.py",
        source_root / "annotate" / "runs" / "manifest.py",
    ]
    return _sha256_json(
        {
            str(path.relative_to(source_root)): _sha256_file(path)
            for path in paths
        }
    )


@dataclass(frozen=True, slots=True)
class CandidateBuildPaths:
    data_root: Path
    run_id: str

    def __post_init__(self) -> None:
        if not self.data_root.is_absolute():
            raise ValueError("candidate-build data_root must be absolute.")
        if not RUN_ID_PATTERN.fullmatch(self.run_id):
            raise ValueError(f"Invalid candidate-build run id: {self.run_id!r}.")

    @property
    def run_root(self) -> Path:
        return self.data_root / "runs" / self.run_id

    @property
    def manifest(self) -> Path:
        return self.run_root / "candidate_build_manifest.json"

    @property
    def lock(self) -> Path:
        return (
            self.data_root
            / "runs"
            / ".candidate_build_locks"
            / f"{self.run_id}.lock"
        )

    @property
    def interim_root(self) -> Path:
        return self.data_root / "interim" / self.run_id / "candidate_build"

    @property
    def items_root(self) -> Path:
        return self.interim_root / "items"

    @property
    def processed_root(self) -> Path:
        return self.data_root / "processed" / self.run_id

    @property
    def summary(self) -> Path:
        return self.processed_root / "summary.json"

    def item(self, logical_task_id: str) -> Path:
        return self.items_root / logical_task_id[:2] / f"{logical_task_id}.json"


def _state_inventory(
    items_root: Path,
    *,
    expected_paths: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Bind every canonical interim item by logical identity and content hash."""

    if items_root.is_symlink() or not items_root.is_dir():
        raise ValueError(f"Candidate-build items root is invalid: {items_root}.")
    entries = sorted(items_root.rglob("*"))
    if any(entry.is_symlink() for entry in entries):
        raise ValueError("Candidate-build item inventory contains a symlink.")
    files = [entry for entry in entries if entry.is_file()]
    directories = {entry for entry in entries if entry.is_dir()}
    if any(not entry.is_dir() and not entry.is_file() for entry in entries):
        raise ValueError("Candidate-build item inventory contains a special entry.")
    if directories != {path.parent for path in files}:
        raise ValueError("Candidate-build item inventory contains a non-canonical directory.")
    if expected_paths is not None and set(files) != set(expected_paths):
        missing = sorted(set(expected_paths) - set(files))
        extra = sorted(set(files) - set(expected_paths))
        raise ValueError(
            "Candidate-build item inventory differs from scoped tasks: "
            f"missing={missing[:5]}, extra={extra[:5]}."
        )

    rows: list[list[str]] = []
    seen: set[str] = set()
    for path in files:
        value = read_json_object(path)
        logical_task_id = value.get("logical_task_id")
        content_sha256 = value.get("content_sha256")
        if (
            value.get("schema_version") != ITEM_SCHEMA_VERSION
            or not isinstance(logical_task_id, str)
            or re.fullmatch(r"[0-9a-f]{64}", logical_task_id) is None
            or logical_task_id in seen
            or not isinstance(content_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", content_sha256) is None
        ):
            raise ValueError(f"Candidate-build item inventory row is invalid: {path}.")
        unhashed = dict(value)
        unhashed.pop("content_sha256", None)
        if content_sha256 != _sha256_json(unhashed):
            raise ValueError(f"Candidate-build item content hash differs: {path}.")
        expected_path = items_root / logical_task_id[:2] / f"{logical_task_id}.json"
        if path != expected_path:
            raise ValueError(f"Candidate-build item path is non-canonical: {path}.")
        seen.add(logical_task_id)
        rows.append([logical_task_id, content_sha256])
    rows.sort()
    return {
        "schema_version": "cvedata_collect.candidate_build.state_inventory.v1",
        "items": len(rows),
        "identity_sha256": f"sha256:{_sha256_json(rows)}",
    }


@contextmanager
def _run_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another candidate-build process owns {path}.") from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _identity(
    config: CandidateBuildConfig,
    reader: LogicalRollupReader,
    *,
    run_id: str,
    max_items: int | None,
) -> dict[str, Any]:
    source_acquisitions: dict[str, dict[str, str]] = {}
    for source_run_id, acquisition in sorted(reader.readers.items()):
        artifacts = {
            "summary_sha256": _sha256_file(acquisition.raw_root / "summary.json"),
            "run_manifest_sha256": _sha256_file(
                acquisition.run_root / "acquire_manifest.json"
            ),
            "git_evidence_index_sha256": _sha256_file(
                acquisition.git_index_path
            ),
        }
        nvd = acquisition.summary.get("nvd")
        if isinstance(nvd, Mapping) and nvd.get("enabled"):
            artifacts["nvd_index_sha256"] = _sha256_file(
                acquisition.raw_root / "nvd_index.jsonl"
            )
        source_acquisitions[source_run_id] = artifacts
    runtime_versions = {
        distribution: importlib.metadata.version(distribution)
        for distribution in (
            "tree-sitter",
            "tree-sitter-c",
            "tree-sitter-cpp",
            "datasets",
            "transformers",
        )
    }
    payload = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "run_id": run_id,
        "config": config.to_dict(),
        "logical_rollup_identity_sha256": reader.summary["identity_sha256"],
        "logical_rollup_manifest_sha256": _sha256_file(
            reader.rollup_root / "manifest.json"
        ),
        "reconciliation_snapshot_sha": reader.reconciliation_snapshot_sha,
        "source_acquisitions": source_acquisitions,
        "runtime_versions": runtime_versions,
        "implementation_sha256": candidate_build_implementation_sha256(),
        "max_items": max_items,
        "max_items_unit": "logical_source_associations",
        "tokenizer_revision": GPT2_TOKENIZER_REVISION,
    }
    payload["identity_sha256"] = f"sha256:{_sha256_json(payload)}"
    return payload


def _prepare_run(
    paths: CandidateBuildPaths,
    identity: Mapping[str, Any],
    *,
    resume: bool,
) -> dict[str, Any] | None:
    roots = (paths.run_root, paths.interim_root, paths.processed_root)
    if any(root.is_symlink() for root in roots) or paths.manifest.is_symlink():
        raise ValueError("Candidate-build run paths must not be symlinks.")
    existing = [root for root in roots if root.exists()]
    if existing and not paths.manifest.is_file():
        raise FileExistsError(
            "Candidate-build run id collides with foreign or incomplete unowned "
            f"artifacts: {existing}."
        )
    if paths.manifest.is_file():
        if not resume:
            raise FileExistsError(
                f"Candidate-build run already exists; use --resume: {paths.run_id}."
            )
        manifest = read_json_object(paths.manifest)
        if manifest.get("schema_version") != RUN_MANIFEST_SCHEMA_VERSION:
            raise ValueError("Unsupported candidate-build run manifest schema.")
        if manifest.get("identity") != dict(identity):
            raise ValueError("Candidate-build resume identity differs from its manifest.")
        if manifest.get("status") == "completed":
            allowed = {
                "schema_version",
                "status",
                "completed_at",
                "identity",
                "summary",
                "summary_sha256",
            }
            if manifest.get("recovered_published_output") is True:
                allowed.add("recovered_published_output")
            if (
                set(manifest) != allowed
                or manifest.get("summary") != str(paths.summary)
                or not isinstance(manifest.get("summary_sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", manifest["summary_sha256"])
                is None
            ):
                raise ValueError("Completed candidate-build run manifest differs.")
            if not paths.summary.is_file():
                raise FileNotFoundError(paths.summary)
            summary = read_json_object(paths.summary)
            if _sha256_file(paths.summary) != manifest.get("summary_sha256"):
                raise ValueError("Completed candidate-build summary hash mismatch.")
            _validate_completed(paths, summary, expected_identity=identity)
            return summary
        if manifest.get("status") != "running":
            raise ValueError("Candidate-build run manifest has an invalid status.")
        if set(manifest) != {"schema_version", "status", "created_at", "identity"}:
            raise ValueError("Running candidate-build run manifest fields differ.")
        if paths.processed_root.exists():
            if not paths.summary.is_file():
                raise FileExistsError(
                    "Candidate-build processed output exists without a summary; "
                    "explicit operator review is required."
                )
            summary = read_json_object(paths.summary)
            _validate_completed(paths, summary, expected_identity=identity)
            atomic_write_json(
                paths.manifest,
                {
                    "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
                    "status": "completed",
                    "completed_at": summary["completed_at"],
                    "identity": dict(identity),
                    "summary": str(paths.summary),
                    "summary_sha256": _sha256_file(paths.summary),
                    "recovered_published_output": True,
                },
            )
            return summary
        return None
    if resume:
        raise FileNotFoundError(
            f"Cannot resume candidate-build without a run manifest: {paths.manifest}."
        )
    paths.items_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        paths.manifest,
        {
            "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
            "status": "running",
            "created_at": _utc_now(),
            "identity": dict(identity),
        },
    )
    return None


def _base_association(
    logical: LogicalSourceTask,
    material: SourceMaterial,
    *,
    reconciliation: Any,
    isolation_issues: Sequence[Mapping[str, Any]],
    parser_compatibility: Sequence[str],
) -> dict[str, Any]:
    source = material.source
    if source.old_blob is None or source.new_blob is None or source.parent is None:
        raise AssertionError("A paired material unexpectedly lacks a source side.")
    manifest = material.manifest
    if manifest.message_artifact is None:
        raise AssertionError("A complete source material lacks its commit message artifact.")
    if (
        reconciliation.cve_id != logical.cve_id
        or reconciliation.snapshot_sha != logical.reconciliation_snapshot_sha
        or reconciliation.record_path != logical.reconciliation_record_path
    ):
        raise ValueError("Reconciliation record/logical source identity mismatch.")
    return {
        "logical_task_id": logical.logical_task_id,
        "cve_id": logical.cve_id,
        "date_published": logical.date_published,
        "source_run_id": logical.source_run_id,
        "evidence_id": manifest.evidence_id,
        "provider": manifest.reference_provider,
        "reference_url": manifest.reference_url,
        "reference_containers": list(manifest.reference_containers),
        "reference_tags": list(manifest.reference_tags),
        "repository": manifest.repository_url,
        "project": material.project,
        "cvelist_snapshot_sha": manifest.cvelist_snapshot_sha,
        "cve_record_artifact_sha256": manifest.cve_record_artifact.sha256,
        **reconciliation.descriptor(),
        "requested_commit": manifest.requested_commit,
        "fix_commit": manifest.resolved_commit,
        "parent_commit": source.parent,
        "commit_message": material.commit_message,
        "message_artifact_sha256": manifest.message_artifact.sha256,
        "evidence_changed_file_count": len(manifest.file_statuses),
        "evidence_source_file_count": len(manifest.source_files),
        "source_file_index": logical.source_task.source_file_index,
        "language": material.language,
        "old_path": source.old_path,
        "new_path": source.new_path,
        "old_blob_sha256": source.old_blob.sha256,
        "new_blob_sha256": source.new_blob.sha256,
        "patch_artifact_sha256": manifest.patch_artifact.sha256,
        "file_patch_sha256": _sha256_text(material.file_patch),
        "parser_compatibility": list(parser_compatibility),
        "isolation_issues": [dict(issue) for issue in isolation_issues],
    }


def _block_is_exact_source_slice(
    code: str,
    source_lines: Sequence[str],
    start_line: int,
    end_line: int,
) -> bool:
    if start_line < 1 or end_line < start_line or end_line > len(source_lines):
        return False
    region = "".join(source_lines[start_line - 1 : end_line])
    return code in region


def _validate_block_sources(
    blocks: Sequence[Any],
    *,
    before_lines: Sequence[str],
    after_lines: Sequence[str],
) -> None:
    for block in blocks:
        for code, line_range, source_lines in (
            (block.before_code, block.before_range, before_lines),
            (block.after_code, block.after_range, after_lines),
        ):
            if code is None or line_range is None:
                if code is not None or line_range is not None:
                    raise ValueError("Extracted block code/range presence differs.")
                continue
            if not _block_is_exact_source_slice(
                code,
                source_lines,
                line_range.start_line,
                line_range.end_line,
            ):
                raise ValueError(
                    f"Extracted block is not an exact immutable source slice: {block.block_id}."
                )


def _group_candidate(
    logical: LogicalSourceTask,
    material: SourceMaterial,
    group: Any,
    *,
    group_index: int,
    reconciliation: Any,
    isolation_issues: Sequence[Mapping[str, Any]],
    parser_compatibility: Sequence[str],
    metadata: Any,
    before_lines: Sequence[str],
    after_lines: Sequence[str],
) -> dict[str, Any]:
    _validate_block_sources(
        group.blocks,
        before_lines=before_lines,
        after_lines=after_lines,
    )
    code, before_map = _render_side(group.blocks, side="before")
    fixed_code, after_map = _render_side(group.blocks, side="after")
    if not code.strip() or not fixed_code.strip():
        raise ExtractionError(
            "missing_rendered_side",
            "A vulnerability group does not have complete before and after source.",
        )
    if code == fixed_code:
        raise ExtractionError(
            "unchanged_rendered_source",
            "A vulnerability group renders identical before and after source.",
        )
    changed_before = set(group.before_changed_lines)
    rendered_lines = sorted(
        {
            origin.rendered_line
            for origin in before_map
            if not origin.separator and origin.original_line in changed_before
        }
    )
    mapped_original = {
        origin.original_line
        for origin in before_map
        if not origin.separator and origin.original_line in changed_before
    }
    if mapped_original != changed_before:
        raise ExtractionError(
            "changed_line_render_mapping_incomplete",
            "Not every vulnerable-side changed line maps into the rendered group.",
            expected=tuple(sorted(changed_before)),
            mapped=tuple(sorted(item for item in mapped_original if item is not None)),
        )
    association = _base_association(
        logical,
        material,
        reconciliation=reconciliation,
        isolation_issues=isolation_issues,
        parser_compatibility=parser_compatibility,
    )
    association.update(
        {
            "candidate_kind": "vul",
            "group_index": group_index,
            "selected_block_ids": [block.block_id for block in group.blocks],
            "blocks": [block.to_dict() for block in group.blocks],
            "before_changed_original_lines": list(group.before_changed_lines),
            "after_changed_original_lines": list(group.after_changed_lines),
            "rendered_lines": rendered_lines,
            "before_line_map": [origin.to_dict() for origin in before_map],
            "after_line_map": [origin.to_dict() for origin in after_map],
            "metadata": metadata.to_dict(),
        }
    )
    return {
        "code": code,
        "fixed_code": fixed_code,
        "lines": rendered_lines,
        "description": metadata.description,
        "cwe_id": list(metadata.cwe_ids),
        "project": material.project,
        "association": association,
    }


def _nonvul_candidate(
    logical: LogicalSourceTask,
    material: SourceMaterial,
    block: Any,
    *,
    reconciliation: Any,
    isolation_issues: Sequence[Mapping[str, Any]],
    parser_compatibility: Sequence[str],
    direct_call_spellings: Sequence[str],
    before_lines: Sequence[str],
    after_lines: Sequence[str],
) -> dict[str, Any]:
    _validate_block_sources(
        (block,),
        before_lines=before_lines,
        after_lines=after_lines,
    )
    if (
        block.before_code is None
        or block.after_code is None
        or block.before_range is None
        or block.after_range is None
        or block.before_code != block.after_code
        or block.patch_seeded
        or block.kind.value not in {"function", "method"}
    ):
        raise ValueError("Nonvul inventory contains a changed or non-function block.")
    association = _base_association(
        logical,
        material,
        reconciliation=reconciliation,
        isolation_issues=isolation_issues,
        parser_compatibility=parser_compatibility,
    )
    association.update(
        {
            "candidate_kind": "nonvul",
            "block_id": block.block_id,
            "kind": block.kind.value,
            "symbol": block.symbol,
            "before_range": block.before_range.to_dict(),
            "after_range": block.after_range.to_dict(),
            "unchanged_sha256": _sha256_text(block.before_code),
            "direct_call_spellings": list(direct_call_spellings),
        }
    )
    return {
        "code": block.before_code,
        "project": material.project,
        "association": association,
    }


def _seal_state(value: Mapping[str, Any]) -> dict[str, Any]:
    state = dict(value)
    if "content_sha256" in state:
        raise ValueError("Candidate-build state payload already has a content hash.")
    state["content_sha256"] = _sha256_json(state)
    return state


def _failure_state(
    logical: LogicalSourceTask,
    *,
    code: str,
    message: str,
    review: bool,
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return _seal_state({
        "schema_version": ITEM_SCHEMA_VERSION,
        "logical_task_id": logical.logical_task_id,
        "source": _logical_source_identity(logical),
        "status": "review" if review else "excluded",
        "vul_candidates": [],
        "nonvul_candidates": [],
        "nonvul_pool_total": 0,
        "issues": [
            {
                "code": code,
                "message": message,
                "review": review,
                "context": dict(context or {}),
            }
        ],
    })


def _non_first_parent_merge_delta_issue(
    material: SourceMaterial,
) -> dict[str, Any] | None:
    """Exclude merge evidence that describes a delta against a later parent."""

    parents = material.manifest.parents
    if len(parents) <= 1:
        return None
    parent_commit = material.parent_commit
    try:
        parent_index = parents.index(parent_commit)
    except ValueError as exc:  # pragma: no cover - immutable manifest invariant
        raise ValueError(
            "Source material parent is absent from its immutable evidence manifest."
        ) from exc
    if parent_index == 0:
        return None
    return {
        "code": "non_first_parent_merge_delta_excluded",
        "message": (
            "A merge-commit source delta against a non-first parent is excluded "
            "from candidate construction."
        ),
        "review": False,
        "context": {
            "policy": "merge_first_parent_delta_only_v1",
            "fix_commit": material.manifest.resolved_commit,
            "parent_count": len(parents),
            "parent_index": parent_index,
            "first_parent_commit": parents[0],
            "parent_commit": parent_commit,
        },
    }


def _logical_source_identity(logical: LogicalSourceTask) -> dict[str, Any]:
    """Keep every item/review directly traceable without another index lookup."""

    return {
        "logical_task_id": logical.logical_task_id,
        "cve_id": logical.cve_id,
        "date_published": logical.date_published,
        "source_run_id": logical.source_run_id,
        "task_id": logical.source_task.task_id,
        "evidence_id": logical.source_task.evidence_id,
        "repository": logical.source_task.repository,
        "fix_commit": logical.source_task.fix_commit,
        "source_file_index": logical.source_task.source_file_index,
        "status": logical.status,
        "old_path": logical.old_path,
        "new_path": logical.new_path,
        "reconciliation_snapshot_sha": logical.reconciliation_snapshot_sha,
        "reconciliation_record_path": logical.reconciliation_record_path,
    }


def _advisory_nonvul_reach(
    description: str,
    blocks: Sequence[SourceBlock],
    edges: Sequence[SourceCallEdge],
) -> dict[str, dict[str, Any]]:
    """Return deterministic same-file distance-0..2 advisory call neighbors."""

    block_by_id = {block.block_id: block for block in blocks}
    if len(block_by_id) != len(blocks):
        raise ValueError("Nonvul call graph contains duplicate block ids.")
    anchors = sorted(
        block.block_id
        for block in blocks
        if unchanged_block_symbol_is_named(description, block.to_dict())
    )
    if not anchors:
        return {}

    adjacency: dict[str, set[str]] = {
        block_id: set() for block_id in block_by_id
    }
    edge_by_pair: dict[tuple[str, str], list[SourceCallEdge]] = defaultdict(list)
    for edge in edges:
        if (
            edge.caller_block_id not in block_by_id
            or edge.callee_block_id not in block_by_id
            or edge.caller_block_id == edge.callee_block_id
        ):
            raise ValueError("Nonvul direct-call edge has an invalid endpoint.")
        caller = block_by_id[edge.caller_block_id]
        callee = block_by_id[edge.callee_block_id]
        if caller.symbol != edge.caller_symbol or callee.symbol != edge.callee_symbol:
            raise ValueError("Nonvul direct-call edge symbol differs from its block.")
        adjacency[edge.caller_block_id].add(edge.callee_block_id)
        adjacency[edge.callee_block_id].add(edge.caller_block_id)
        edge_by_pair[
            tuple(sorted((edge.caller_block_id, edge.callee_block_id)))
        ].append(edge)

    best: dict[str, tuple[int, str, tuple[str, ...]]] = {}
    for anchor in anchors:
        queue: list[tuple[int, tuple[str, ...], str]] = [(0, (anchor,), anchor)]
        while queue:
            queue.sort()
            distance, path, current = queue.pop(0)
            candidate = (distance, anchor, path)
            existing = best.get(current)
            if existing is not None and existing <= candidate:
                continue
            best[current] = candidate
            if distance == 2:
                continue
            for neighbor in sorted(adjacency[current]):
                if neighbor in path:
                    continue
                queue.append((distance + 1, (*path, neighbor), neighbor))

    result: dict[str, dict[str, Any]] = {}
    for block_id, (distance, anchor, path) in sorted(best.items()):
        path_edges: list[dict[str, str]] = []
        for left, right in zip(path, path[1:]):
            pair = tuple(sorted((left, right)))
            path_edges.extend(
                edge.to_dict() for edge in sorted(edge_by_pair[pair])
            )
        result[block_id] = {
            "distance": distance,
            "anchor_block_id": anchor,
            "anchor_symbol": block_by_id[anchor].symbol,
            "block_path": list(path),
            "symbol_path": [block_by_id[item].symbol for item in path],
            "directed_call_edges": path_edges,
        }
    return result


def _process_task(
    logical: LogicalSourceTask,
    reader: LogicalRollupReader,
    *,
    nonvul_per_cve: int,
    source_role_decision: SourceRoleDecision | None = None,
) -> dict[str, Any]:
    if source_role_decision is not None:
        issue = source_role_review_issue(source_role_decision)
        return _failure_state(
            logical,
            code=issue["code"],
            message=issue["message"],
            review=issue["review"],
            context=issue["context"],
        )
    path_issue = nonproduction_source_issue(logical.old_path, logical.new_path)
    if path_issue is not None:
        return _failure_state(
            logical,
            code=path_issue["code"],
            message=path_issue["message"],
            review=path_issue["review"],
            context=path_issue["context"],
        )
    if logical.status != "M":
        return _failure_state(
            logical,
            code="missing_before_or_after_source",
            message=f"Source status {logical.status!r} is not pairable.",
            review=False,
            context={"status": logical.status},
        )
    acquisition = reader.readers[logical.source_run_id]
    try:
        material = acquisition.load(logical.source_task)
    except SourceReadError as exc:
        return _failure_state(
            logical,
            code=exc.code,
            message=str(exc),
            review=exc.review,
            context=exc.context,
        )
    merge_parent_issue = _non_first_parent_merge_delta_issue(material)
    if merge_parent_issue is not None:
        return _failure_state(
            logical,
            code=merge_parent_issue["code"],
            message=merge_parent_issue["message"],
            review=merge_parent_issue["review"],
            context=merge_parent_issue["context"],
        )
    reconciliation = reader.read_reconciliation_cve(logical.cve_id)
    metadata = extract_metadata_claims(
        material,
        acquisition,
        reconciliation=reconciliation,
    )
    before_lines = material.before_code.splitlines(keepends=True)
    after_lines = material.after_code.splitlines(keepends=True)
    try:
        outcome = extract_candidate_inventory_isolated(
            before_source=material.before_code,
            after_source=material.after_code,
            language=material.language,
            patch=material.file_patch,
        )
    except ExtractionError as exc:
        return _failure_state(
            logical,
            code=exc.code,
            message=str(exc),
            review=True,
            context=exc.context,
        )
    inventory = outcome.inventory

    vul_candidates: list[dict[str, Any]] = []
    isolation_issues = [dict(issue.to_review_dict()) for issue in outcome.issues]
    issues = list(isolation_issues)
    for group_index, group in enumerate(inventory.vulnerability_groups):
        try:
            candidate = _group_candidate(
                logical,
                material,
                group,
                group_index=group_index,
                reconciliation=reconciliation,
                isolation_issues=isolation_issues,
                parser_compatibility=inventory.parser_compatibility,
                metadata=metadata,
                before_lines=before_lines,
                after_lines=after_lines,
            )
            association = candidate["association"]
            semantic_issue = nonrepair_commit_message_issue(
                association["commit_message"]
            )
            if semantic_issue is None:
                semantic_issue = vul_association_nonexecutable_issue(association)
            if semantic_issue is None:
                semantic_issue = vul_association_negative_scope_issue(association)
            if semantic_issue is None:
                semantic_issue = vul_association_opaque_dependency_update_issue(
                    association
                )
            if semantic_issue is None:
                semantic_issue = (
                    vul_association_neutral_alignment_callsite_issue(association)
                )
            if semantic_issue is not None:
                issues.append(
                    {
                        **semantic_issue,
                        "context": {
                            **semantic_issue["context"],
                            "group_index": group_index,
                            "selected_block_ids": association[
                                "selected_block_ids"
                            ],
                            "description_source": metadata.description_source,
                            "description_artifact_sha256": (
                                metadata.description_artifact_sha256
                            ),
                        },
                    }
                )
                continue
            if association_description_path_mismatch(association):
                actual_paths = sorted(
                    {
                        path
                        for path in (
                            association.get("old_path"),
                            association.get("new_path"),
                        )
                        if path is not None
                    }
                )
                issues.append(
                    {
                        "code": "advisory_path_mismatched_vul_excluded",
                        "message": (
                            "The CVE description explicitly identifies a different "
                            "C/C++ source path than this vulnerability candidate."
                        ),
                        "review": False,
                        "context": {
                            "policy": "explicit_advisory_source_path_v2",
                            "group_index": group_index,
                            "explicit_source_paths": list(
                                extract_explicit_program_paths(metadata.description)
                            ),
                            "actual_source_paths": actual_paths,
                            "description_source": metadata.description_source,
                            "description_artifact_sha256": (
                                metadata.description_artifact_sha256
                            ),
                        },
                    }
                )
                continue
            vul_candidates.append(candidate)
        except ExtractionError as exc:
            issues.append(
                {
                    "code": exc.code,
                    "message": str(exc),
                    "review": True,
                    "context": dict(exc.context),
                    "group_index": group_index,
                }
            )

    nonvul_by_code: dict[str, dict[str, Any]] = {}
    if vul_candidates and inventory.nonvul_blocks:
        direct_calls_by_block = {
            item.caller_block_id: item
            for item in inventory.nonvul_direct_calls
        }
        if (
            len(direct_calls_by_block) != len(inventory.nonvul_direct_calls)
            or set(direct_calls_by_block)
            != {block.block_id for block in inventory.nonvul_blocks}
        ):
            raise ValueError(
                "Nonvul direct-call inventory does not cover each eligible block."
            )
        explicit_advisory_names = extract_explicit_function_names(
            metadata.description
        )
        advisory_reach = _advisory_nonvul_reach(
            metadata.description,
            inventory.nonvul_blocks,
            inventory.nonvul_call_edges,
        )
        for block in inventory.nonvul_blocks:
            direct_calls = direct_calls_by_block[block.block_id]
            if direct_calls.caller_symbol != block.symbol:
                raise ValueError(
                    "Nonvul direct-call caller differs from its eligible block."
                )
            reach = advisory_reach.get(block.block_id)
            if reach is not None and reach["distance"] == 0:
                issues.append(
                    {
                        "code": "advisory_named_nonvul_excluded",
                        "message": (
                            "An unchanged function explicitly named by the CVE "
                            "description cannot be a nonvul candidate."
                        ),
                        "review": False,
                        "context": {
                            "policy": "advisory_named_nonvul_v1",
                            "block_id": block.block_id,
                            "symbol": block.symbol,
                            "explicit_function_names": list(
                                explicit_advisory_names
                            ),
                            "description_source": metadata.description_source,
                            "description_artifact_sha256": (
                                metadata.description_artifact_sha256
                            ),
                        },
                    }
                )
                continue
            if reach is not None:
                issues.append(
                    {
                        "code": "symbol_connected_nonvul_excluded",
                        "message": (
                            "An unchanged function is within two direct-call edges "
                            "of a function explicitly named by the CVE description."
                        ),
                        "review": False,
                        "context": {
                            "policy": "advisory_named_call_neighborhood_v1",
                            "block_id": block.block_id,
                            "symbol": block.symbol,
                            "explicit_function_names": list(
                                explicit_advisory_names
                            ),
                            **reach,
                            "description_source": metadata.description_source,
                            "description_artifact_sha256": (
                                metadata.description_artifact_sha256
                            ),
                        },
                    }
                )
                continue
            candidate = _nonvul_candidate(
                logical,
                material,
                block,
                reconciliation=reconciliation,
                isolation_issues=isolation_issues,
                parser_compatibility=inventory.parser_compatibility,
                direct_call_spellings=direct_calls.direct_call_spellings,
                before_lines=before_lines,
                after_lines=after_lines,
            )
            code_sha = _sha256_text(candidate["code"])
            existing = nonvul_by_code.get(code_sha)
            if existing is not None and existing["code"] != candidate["code"]:
                raise ValueError("SHA-256 collision while selecting nonvul candidates.")
            if existing is None:
                nonvul_by_code[code_sha] = candidate
    ranked_nonvul = sorted(
        nonvul_by_code.values(),
        key=lambda item: (
            _sha256_text(f"{logical.cve_id}\0{item['code']}"),
            item["association"]["old_path"] or "",
            item["association"]["before_range"]["start_line"],
        ),
    )[: max(nonvul_per_cve, NONVUL_STATE_BACKUP_LIMIT)]
    if not vul_candidates:
        if not issues:
            issues.append(
                {
                    "code": "no_vulnerability_group",
                    "message": "Extraction produced no renderable vulnerability group.",
                    "review": True,
                    "context": {},
                }
            )
        status = "review"
    else:
        status = "processed_with_review" if issues else "processed"
    return _seal_state({
        "schema_version": ITEM_SCHEMA_VERSION,
        "logical_task_id": logical.logical_task_id,
        "source": _logical_source_identity(logical),
        "status": status,
        "vul_candidates": vul_candidates,
        "nonvul_candidates": ranked_nonvul,
        "nonvul_pool_total": len(nonvul_by_code),
        "issues": issues,
    })


def _validate_state_association(
    association: Mapping[str, Any],
    logical: LogicalSourceTask,
) -> None:
    expected = {
        "logical_task_id": logical.logical_task_id,
        "cve_id": logical.cve_id,
        "date_published": logical.date_published,
        "source_run_id": logical.source_run_id,
        "evidence_id": logical.source_task.evidence_id,
        "repository": logical.source_task.repository,
        "fix_commit": logical.source_task.fix_commit,
        "source_file_index": logical.source_task.source_file_index,
        "old_path": logical.old_path,
        "new_path": logical.new_path,
        "reconciliation_snapshot_sha": logical.reconciliation_snapshot_sha,
        "reconciliation_record_path": logical.reconciliation_record_path,
    }
    if any(association.get(key) != value for key, value in expected.items()):
        raise ValueError(
            f"Candidate-build state association differs from {logical.logical_task_id}."
        )
    if (
        not isinstance(association.get("reconciliation_record_sha256"), str)
        or re.fullmatch(r"[0-9a-f]{64}", association["reconciliation_record_sha256"])
        is None
        or type(association.get("reconciliation_record_size")) is not int
        or association["reconciliation_record_size"] < 1
        or not isinstance(association.get("isolation_issues"), list)
    ):
        raise ValueError("Candidate-build reconciliation/isolation context is invalid.")


def _validate_vul_state_candidate(
    candidate: Mapping[str, Any],
    logical: LogicalSourceTask,
) -> None:
    if set(candidate) != {
        "code",
        "fixed_code",
        "lines",
        "description",
        "cwe_id",
        "project",
        "association",
    }:
        raise ValueError("Candidate-build vul state candidate fields differ.")
    association = candidate.get("association")
    if not isinstance(association, Mapping):
        raise ValueError("Candidate-build vul state association is invalid.")
    _validate_state_association(association, logical)
    blocks_raw = association.get("blocks")
    if not isinstance(blocks_raw, list) or not blocks_raw:
        raise ValueError("Candidate-build vul state has no source blocks.")
    blocks = tuple(SourceBlock.from_mapping(block) for block in blocks_raw)
    selected_ids = association.get("selected_block_ids")
    if selected_ids != [block.block_id for block in blocks]:
        raise ValueError("Candidate-build vul selected block ids differ.")
    before, before_map = _render_side(blocks, side="before")
    after, after_map = _render_side(blocks, side="after")
    metadata = association.get("metadata")
    if (
        association.get("candidate_kind") != "vul"
        or candidate.get("code") != before
        or candidate.get("fixed_code") != after
        or before == after
        or association.get("before_line_map")
        != [origin.to_dict() for origin in before_map]
        or association.get("after_line_map")
        != [origin.to_dict() for origin in after_map]
        or candidate.get("lines") != association.get("rendered_lines")
        or not isinstance(metadata, Mapping)
        or candidate.get("description") != metadata.get("description")
        or candidate.get("cwe_id") != metadata.get("cwe_ids")
        or candidate.get("project") != association.get("project")
    ):
        raise ValueError("Candidate-build vul state candidate is internally inconsistent.")


def _validate_nonvul_state_candidate(
    candidate: Mapping[str, Any],
    logical: LogicalSourceTask,
) -> None:
    if set(candidate) != {"code", "project", "association"}:
        raise ValueError("Candidate-build nonvul state candidate fields differ.")
    code = candidate.get("code")
    association = candidate.get("association")
    if not isinstance(code, str) or not code.strip() or not isinstance(
        association, Mapping
    ):
        raise ValueError("Candidate-build nonvul state candidate is invalid.")
    _validate_state_association(association, logical)
    before_range = association.get("before_range")
    after_range = association.get("after_range")
    line_count = len(code.splitlines())

    def valid_range(value: Any) -> bool:
        return (
            isinstance(value, Mapping)
            and type(value.get("start_line")) is int
            and type(value.get("end_line")) is int
            and value["start_line"] >= 1
            and value["end_line"] - value["start_line"] + 1 == line_count
        )

    if (
        association.get("candidate_kind") != "nonvul"
        or association.get("kind") not in {"function", "method"}
        or association.get("unchanged_sha256") != _sha256_text(code)
        or candidate.get("project") != association.get("project")
        or not isinstance(association.get("direct_call_spellings"), list)
        or any(
            not isinstance(spelling, str) or not spelling or "\x00" in spelling
            for spelling in association.get("direct_call_spellings", ())
        )
        or association.get("direct_call_spellings")
        != sorted(set(association.get("direct_call_spellings", ())))
        or not valid_range(before_range)
        or not valid_range(after_range)
    ):
        raise ValueError(
            "Candidate-build nonvul state candidate is internally inconsistent."
        )


def _load_state(path: Path, logical: LogicalSourceTask) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Candidate-build item state must be a regular file: {path}.")
    value = read_json_object(path)
    content_sha256 = value.get("content_sha256")
    unhashed = dict(value)
    unhashed.pop("content_sha256", None)
    if (
        set(value)
        != {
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
        or value.get("schema_version") != ITEM_SCHEMA_VERSION
        or value.get("logical_task_id") != logical.logical_task_id
        or not isinstance(value.get("source"), Mapping)
        or dict(value["source"]) != _logical_source_identity(logical)
        or value.get("status")
        not in {"processed", "processed_with_review", "review", "excluded"}
        or not isinstance(value.get("vul_candidates"), list)
        or not isinstance(value.get("nonvul_candidates"), list)
        or type(value.get("nonvul_pool_total")) is not int
        or value["nonvul_pool_total"] < len(value["nonvul_candidates"])
        or not isinstance(value.get("issues"), list)
        or not isinstance(content_sha256, str)
        or content_sha256 != _sha256_json(unhashed)
    ):
        raise ValueError(f"Invalid candidate-build item state: {path}.")
    expected_retained = min(
        value["nonvul_pool_total"],
        NONVUL_STATE_BACKUP_LIMIT,
    )
    if len(value["nonvul_candidates"]) != expected_retained:
        raise ValueError(f"Candidate-build nonvul pool truncation differs: {path}.")
    for issue in value["issues"]:
        if (
            not isinstance(issue, Mapping)
            or set(issue) not in (
                {"code", "message", "review", "context"},
                {"code", "message", "review", "context", "group_index"},
            )
            or not isinstance(issue.get("code"), str)
            or not issue["code"]
            or not isinstance(issue.get("message"), str)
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
            raise ValueError(f"Candidate-build issue is invalid: {path}.")
    status = value["status"]
    if (
        (status == "processed" and value["issues"])
        or (status == "processed_with_review" and not value["issues"])
        or (status in {"review", "excluded"} and not value["issues"])
        or (status == "excluded" and (value["vul_candidates"] or value["nonvul_candidates"]))
    ):
        raise ValueError(f"Candidate-build state status/content differs: {path}.")
    for candidate in value["vul_candidates"]:
        if not isinstance(candidate, Mapping):
            raise ValueError(f"Candidate-build vul state row is invalid: {path}.")
        _validate_vul_state_candidate(candidate, logical)
    for candidate in value["nonvul_candidates"]:
        if not isinstance(candidate, Mapping):
            raise ValueError(f"Candidate-build nonvul state row is invalid: {path}.")
        _validate_nonvul_state_candidate(candidate, logical)
    isolation_issues = [
        issue
        for issue in value["issues"]
        if issue["context"].get("scope") in {"hunk", "component"}
    ]
    for candidate in (*value["vul_candidates"], *value["nonvul_candidates"]):
        if candidate["association"].get("isolation_issues") != isolation_issues:
            raise ValueError(
                f"Candidate-build isolation context differs from state issues: {path}."
            )
    return value


def _process_pending(
    paths: CandidateBuildPaths,
    tasks: Sequence[LogicalSourceTask],
    reader: LogicalRollupReader,
    *,
    config: CandidateBuildConfig,
    source_role_decisions: Mapping[str, SourceRoleDecision],
    progress: ProgressCallback | None,
) -> list[Path]:
    pending = [task for task in tasks if not paths.item(task.logical_task_id).is_file()]
    if progress is not None:
        progress(
            f"candidate-build logical source tasks {len(tasks):,}; pending {len(pending):,}."
        )
    completed = len(tasks) - len(pending)
    with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
        pending_iterator = iter(pending)
        future_to_task: dict[Any, LogicalSourceTask] = {}
        inflight_limit = max(config.max_workers, config.max_workers * 2)

        def submit_until_full() -> None:
            while len(future_to_task) < inflight_limit:
                try:
                    task = next(pending_iterator)
                except StopIteration:
                    return
                future = executor.submit(
                    _process_task,
                    task,
                    reader,
                    nonvul_per_cve=config.nonvul_per_cve,
                    source_role_decision=source_role_decisions.get(
                        task.logical_task_id
                    ),
                )
                future_to_task[future] = task

        submit_until_full()
        while future_to_task:
            done, _ = wait(tuple(future_to_task), return_when=FIRST_COMPLETED)
            for future in sorted(
                done,
                key=lambda item: future_to_task[item].sort_key,
            ):
                task = future_to_task.pop(future)
                try:
                    state = future.result()
                except Exception as exc:
                    raise RuntimeError(
                        "Candidate-build worker failed for "
                        f"logical_task_id={task.logical_task_id}, "
                        f"cve_id={task.cve_id}, "
                        f"path={task.old_path or task.new_path}."
                    ) from exc
                atomic_write_json(paths.item(task.logical_task_id), state)
                completed += 1
                if progress is not None and (
                    completed % 250 == 0 or completed == len(tasks)
                ):
                    progress(
                        f"candidate-build processed {completed:,}/{len(tasks):,}."
                    )
            submit_until_full()
    state_paths: list[Path] = []
    for task in tasks:
        path = paths.item(task.logical_task_id)
        if not path.is_file():
            raise FileNotFoundError(path)
        _load_state(path, task)
        state_paths.append(path)
    return state_paths


def _association_sort_key(value: Mapping[str, Any]) -> tuple[Any, ...]:
    if value.get("candidate_kind") == "vul":
        return vul_association_metadata_sort_key(value)
    return (
        0,
        False,
        value["cve_id"],
        value["repository"],
        value["fix_commit"],
        value.get("old_path") or "",
        value.get("new_path") or "",
        value.get("group_index", -1),
        value.get("before_range", {}).get("start_line", -1),
        value["evidence_id"],
        value["logical_task_id"],
    )


def _changed_symbol_alias_index(
    symbols: Iterable[str],
) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    """Build exact qualified aliases and every conservative basename target."""

    canonical = sorted(set(symbols))
    if any(not isinstance(symbol, str) or not symbol for symbol in canonical):
        raise ValueError("Changed function symbols must be non-empty strings.")
    qualified_targets: dict[str, set[str]] = defaultdict(set)
    basename_targets: dict[str, set[str]] = defaultdict(set)
    for symbol in canonical:
        normalized = symbol.removeprefix("::")
        parts = normalized.split("::")
        if any(not part for part in parts):
            raise ValueError(f"Changed function symbol is malformed: {symbol!r}.")
        basename_targets[parts[-1]].add(symbol)
        for index in range(len(parts) - 1):
            qualified_targets["::".join(parts[index:])].add(symbol)
    qualified = {
        alias: next(iter(targets))
        for alias, targets in sorted(qualified_targets.items())
        if len(targets) == 1
    }
    basenames = {
        alias: tuple(sorted(targets))
        for alias, targets in sorted(basename_targets.items())
    }
    return qualified, basenames


def _changed_symbol_direct_call_matches(
    direct_call_spellings: Sequence[str],
    alias_index: tuple[Mapping[str, str], Mapping[str, tuple[str, ...]]],
) -> tuple[dict[str, str], ...]:
    """Conservatively match one-hop calls to retained changed symbols.

    The extractor cannot yet canonicalize every namespace-qualified definition.
    A basename collision therefore excludes a nonvul candidate instead of
    guessing it is unrelated.  This deliberately trades recall for label safety.
    """

    qualified, basenames = alias_index
    matches: list[dict[str, str]] = []
    for raw_spelling in direct_call_spellings:
        if not isinstance(raw_spelling, str) or not raw_spelling:
            raise ValueError("Direct-call spellings must be non-empty strings.")
        spelling = raw_spelling.removeprefix("::")
        if "::" in spelling:
            changed_symbol = qualified.get(spelling)
            if changed_symbol is not None:
                targets = (changed_symbol,)
                match_kind = "qualified_alias"
            else:
                targets = basenames.get(spelling.rsplit("::", 1)[-1], ())
                match_kind = "conservative_qualified_basename"
        else:
            targets = basenames.get(spelling, ())
            match_kind = (
                "unique_basename"
                if len(targets) == 1
                else "conservative_ambiguous_basename"
            )
        for changed_symbol in targets:
            matches.append(
                {
                    "call_spelling": raw_spelling,
                    "matched_changed_symbol": changed_symbol,
                    "match_kind": match_kind,
                }
            )
    return tuple(
        sorted(
            matches,
            key=lambda item: (
                item["call_spelling"],
                item["matched_changed_symbol"],
                item["match_kind"],
            ),
        )
    )


def _deduplicate(
    state_paths: Sequence[Path],
    *,
    tokenizer: Any,
    config: CandidateBuildConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    vul_groups: dict[str, dict[str, Any]] = {}
    reviews: list[dict[str, Any]] = []
    review_issue_codes: Counter[str] = Counter()
    state_statuses: Counter[str] = Counter()
    raw_vul = accepted_raw_vul = oversized_vul = 0
    raw_nonvul_retained = raw_nonvul_file_pool = 0
    scoped_cves: set[str] = set()
    nonvul_truncated_cves: set[str] = set()
    nonvul_truncated_sources = 0
    source_by_task: dict[str, dict[str, Any]] = {}
    vul_side_hashes: set[str] = set()
    semantic_scope_signals: dict[tuple[str, str, str], dict[str, Any]] = {}
    dependency_scope_relevance: dict[tuple[str, str, str], dict[str, int]] = {}
    candidate_gate_details: dict[tuple[str, int], dict[str, Any]] = {}

    # Comparative scope signals prevent a CVE reference to a broad commit from
    # being copied to unrelated changed modules.  Only explicit function/API
    # names and bundled-dependency ranking are used as fail-closed evidence.
    for path in state_paths:
        state = read_json_object(path)
        for candidate in state["vul_candidates"]:
            association = candidate["association"]
            scope_key = (
                association["cve_id"],
                association["repository"],
                association["fix_commit"],
            )
            strong_names = extract_strong_explicit_function_names(
                association["metadata"]["description"]
            )
            explicit_components = extract_explicit_component_names(
                association["metadata"]["description"]
            )
            explicit_source_paths = extract_explicit_source_paths(
                association["metadata"]["description"]
            )
            generic_fork_merge = generic_fork_merge_commit_message(
                association["commit_message"]
            )
            signals = semantic_scope_signals.setdefault(
                scope_key,
                {
                    "strong_names": strong_names,
                    "explicit_components": explicit_components,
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
                signals["strong_names"] != strong_names
                or signals["explicit_components"] != explicit_components
                or signals["explicit_source_paths"] != explicit_source_paths
                or signals["generic_fork_merge"] != generic_fork_merge
            ):
                raise ValueError("Same-CVE commit metadata differs across candidates.")
            if vul_association_strong_function_matches(association):
                signals["strong_match_count"] += 1
            if vul_association_explicit_component_matches(association):
                signals["component_match_count"] += 1
            changed_file_count = association.get("evidence_changed_file_count")
            cpp_file_count = association.get("evidence_source_file_count")
            if (
                type(changed_file_count) is not int
                or changed_file_count < 1
                or type(cpp_file_count) is not int
                or cpp_file_count < 1
                or cpp_file_count > changed_file_count
            ):
                raise ValueError("Candidate evidence file counts are invalid.")
            signals["candidate_count"] += 1
            signals["max_changed_file_count"] = max(
                signals["max_changed_file_count"], changed_file_count
            )
            signals["max_cpp_file_count"] = max(
                signals["max_cpp_file_count"], cpp_file_count
            )
            preflight_token_count = count_code_tokens(
                tokenizer, f"{candidate['code']}\n{candidate['fixed_code']}"
            )
            if preflight_token_count > config.max_src_tokens:
                signals["oversized_candidate_count"] += 1
            else:
                signals["token_eligible_exact_pair_keys"].add(
                    _sha256_text(f"{candidate['code']}\0{candidate['fixed_code']}")
                )

    # Resolve every non-bundle hard gate before ranking bundled dependency
    # candidates.  Otherwise a high-scoring candidate that is later rejected
    # (for example by explicit advisory scope or the token limit) can dominate
    # the actual eligible fix and incorrectly empty the entire commit scope.
    for path in state_paths:
        state = read_json_object(path)
        for candidate in state["vul_candidates"]:
            association = candidate["association"]
            scope_key = (
                association["cve_id"],
                association["repository"],
                association["fix_commit"],
            )
            candidate_key = (
                association["logical_task_id"],
                association["group_index"],
            )
            if candidate_key in candidate_gate_details:
                raise ValueError("Duplicate vulnerability candidate state identity.")
            signals = semantic_scope_signals[scope_key]
            strong_matches = vul_association_strong_function_matches(association)
            component_matches = vul_association_explicit_component_matches(association)
            audited_scope = audited_vul_scope_decision(association)
            token_count = count_code_tokens(
                tokenizer, f"{candidate['code']}\n{candidate['fixed_code']}"
            )
            semantic_issue_code: str | None = None
            if audited_scope is not None and not audited_scope["allowed"]:
                semantic_issue_code = "audited_scope_mismatched_vul_excluded"
            # A human-audited positive match is authoritative for semantic
            # scope.  The generic advisory-name/component heuristics remain a
            # fallback only when no audited rule exists; otherwise a sink name
            # mentioned by an advisory can wrongly suppress the exact audited
            # caller group that repairs it.
            audited_positive = audited_scope is not None and audited_scope["allowed"]
            if (
                semantic_issue_code is None
                and not audited_positive
                and signals["strong_names"]
                and not strong_matches
            ):
                if signals["strong_match_count"]:
                    semantic_issue_code = (
                        "advisory_named_function_mismatched_vul_excluded"
                    )
                elif not signals["explicit_source_paths"]:
                    semantic_issue_code = (
                        "advisory_named_function_missing_vul_excluded"
                    )
            if (
                semantic_issue_code is None
                and not audited_positive
                and signals["component_match_count"]
                and not component_matches
            ):
                semantic_issue_code = "advisory_component_mismatched_vul_excluded"
            if (
                semantic_issue_code is None
                and not audited_positive
                and token_count <= config.max_src_tokens
                and signals["generic_fork_merge"]
                and not signals["strong_match_count"]
                and not signals["component_match_count"]
                and not signals["explicit_source_paths"]
                and (
                    (
                        len(signals["token_eligible_exact_pair_keys"])
                        >= GENERIC_MERGE_MASS_MIN_PAIRS
                        and signals["max_cpp_file_count"]
                        >= GENERIC_MERGE_MASS_MIN_CPP_FILES
                    )
                    or (
                        signals["oversized_candidate_count"] >= 1
                        and len(signals["token_eligible_exact_pair_keys"])
                        >= GENERIC_MERGE_ANCHOR_MIN_PAIRS
                        and signals["max_cpp_file_count"]
                        >= GENERIC_MERGE_ANCHOR_MIN_CPP_FILES
                    )
                )
            ):
                semantic_issue_code = (
                    "generic_fork_merge_no_positive_scope_evidence_excluded"
                )
            bundle = vul_association_is_dependency_bundle(association)
            score = (
                vul_association_metadata_relevance_score(association)
                if bundle
                else None
            )
            candidate_gate_details[candidate_key] = {
                "strong_matches": strong_matches,
                "component_matches": component_matches,
                "audited_scope": audited_scope,
                "semantic_issue_code": semantic_issue_code,
                "token_count": token_count,
                "dependency_bundle": bundle,
                "relevance_score": score,
            }
            if (
                bundle
                and semantic_issue_code is None
                and token_count <= config.max_src_tokens
            ):
                if not isinstance(score, int):  # pragma: no cover - invariant
                    raise AssertionError("Dependency relevance score is missing.")
                scope = dependency_scope_relevance.setdefault(
                    scope_key, {"candidate_count": 0, "max_score": score}
                )
                scope["candidate_count"] += 1
                scope["max_score"] = max(scope["max_score"], score)

    for path in state_paths:
        state = read_json_object(path)
        source = state.get("source")
        if not isinstance(source, Mapping):
            raise ValueError(f"Candidate-build state lacks source identity: {path}.")
        source = dict(source)
        cve_id = source.get("cve_id")
        if not isinstance(cve_id, str) or not cve_id:
            raise ValueError(f"Candidate-build state has invalid CVE identity: {path}.")
        source_by_task[state["logical_task_id"]] = source
        scoped_cves.add(cve_id)
        pool_total = state.get("nonvul_pool_total")
        if type(pool_total) is not int or pool_total < len(state["nonvul_candidates"]):
            raise ValueError(f"Candidate-build state has invalid nonvul pool: {path}.")
        raw_nonvul_file_pool += pool_total
        if pool_total > len(state["nonvul_candidates"]):
            nonvul_truncated_sources += 1
            nonvul_truncated_cves.add(cve_id)
        raw_nonvul_retained += len(state["nonvul_candidates"])
        state_statuses[state["status"]] += 1
        for issue in state["issues"]:
            review_issue_codes[issue["code"]] += 1
            reviews.append(
                {
                    "logical_task_id": state["logical_task_id"],
                    "source": source,
                    **issue,
                }
            )
        for candidate in state["vul_candidates"]:
            raw_vul += 1
            association = candidate["association"]
            scope_key = (
                association["cve_id"],
                association["repository"],
                association["fix_commit"],
            )
            candidate_key = (
                association["logical_task_id"],
                association["group_index"],
            )
            gate = candidate_gate_details[candidate_key]
            signals = semantic_scope_signals[scope_key]
            strong_matches = gate["strong_matches"]
            component_matches = gate["component_matches"]
            audited_scope = gate["audited_scope"]
            semantic_issue_code = gate["semantic_issue_code"]
            if semantic_issue_code is not None:
                if (
                    semantic_issue_code
                    == "generic_fork_merge_no_positive_scope_evidence_excluded"
                ):
                    issue_message = (
                        "A generic fork merge spans a broad candidate scope with "
                        "no positive advisory-to-code match; retaining the remaining "
                        "groups would be unsafe after scope expansion or loss of an "
                        "oversized repair anchor."
                    )
                    issue_policy = "generic_fork_merge_scope_v1"
                elif semantic_issue_code == "audited_scope_mismatched_vul_excluded":
                    issue_message = (
                        "A human-audited positive scope for this multi-fix commit "
                        "does not allow the changed path/symbol group for this CVE."
                    )
                    issue_policy = audited_scope["policy"]
                else:
                    issue_message = (
                        "The changed group does not contain the explicit advisory "
                        "function or API/module component required within this "
                        "same-CVE commit scope."
                    )
                    issue_policy = "explicit_advisory_component_scope_v2"
                review_issue_codes[semantic_issue_code] += 1
                reviews.append(
                    {
                        "logical_task_id": state["logical_task_id"],
                        "source": source,
                        "code": semantic_issue_code,
                        "message": issue_message,
                        "review": False,
                        "context": {
                            "policy": issue_policy,
                            "cve_id": association["cve_id"],
                            "repository": association["repository"],
                            "fix_commit": association["fix_commit"],
                            "group_index": association["group_index"],
                            "selected_block_ids": association[
                                "selected_block_ids"
                            ],
                            "strong_function_names": list(
                                signals["strong_names"]
                            ),
                            "strong_function_matches": list(strong_matches),
                            "explicit_components": list(
                                signals["explicit_components"]
                            ),
                            "explicit_source_paths": list(
                                signals["explicit_source_paths"]
                            ),
                            "component_matches": list(component_matches),
                            "scope_strong_match_count": signals[
                                "strong_match_count"
                            ],
                            "scope_component_match_count": signals[
                                "component_match_count"
                            ],
                            "scope_candidate_count": signals["candidate_count"],
                            "generic_fork_merge": signals[
                                "generic_fork_merge"
                            ],
                            "max_changed_file_count": signals[
                                "max_changed_file_count"
                            ],
                            "max_cpp_file_count": signals["max_cpp_file_count"],
                            "token_eligible_exact_pair_count": len(
                                signals["token_eligible_exact_pair_keys"]
                            ),
                            "oversized_candidate_count": signals[
                                "oversized_candidate_count"
                            ],
                            "audited_scope": audited_scope,
                        },
                    }
                )
                continue
            code = candidate["code"]
            fixed = candidate["fixed_code"]
            key = _sha256_text(f"{code}\0{fixed}")
            vul_side_hashes.update((_sha256_text(code), _sha256_text(fixed)))
            token_count = gate["token_count"]
            if token_count > config.max_src_tokens:
                oversized_vul += 1
                review_issue_codes["context_too_large"] += 1
                reviews.append(
                    {
                        "logical_task_id": state["logical_task_id"],
                        "source": source,
                        "code": "context_too_large",
                        "message": "Combined before/after candidate exceeds token limit.",
                        "review": True,
                        "context": {
                            "token_count": token_count,
                            "max_src_tokens": config.max_src_tokens,
                            "candidate_kind": "vul",
                            "content_key_sha256": key,
                            "group_index": candidate["association"]["group_index"],
                            "selected_block_ids": candidate["association"][
                                "selected_block_ids"
                            ],
                        },
                    }
                )
                continue
            if gate["dependency_bundle"]:
                relevance = dependency_scope_relevance[scope_key]
                score = gate["relevance_score"]
                max_score = relevance["max_score"]
                issue_code: str | None = None
                if max_score <= 0:
                    issue_code = "dependency_bundle_no_positive_relevance_excluded"
                elif relevance["candidate_count"] > 1 and score < max_score:
                    issue_code = "dependency_bundle_dominated_vul_excluded"
                if issue_code is not None:
                    review_issue_codes[issue_code] += 1
                    reviews.append(
                        {
                            "logical_task_id": state["logical_task_id"],
                            "source": source,
                            "code": issue_code,
                            "message": (
                                "A bundled dependency update does not provide "
                                "the strongest positive same-CVE metadata evidence "
                                "for this source group."
                            ),
                            "review": False,
                            "context": {
                                "policy": "bundled_dependency_update_relevance_v2",
                                "cve_id": association["cve_id"],
                                "repository": association["repository"],
                                "fix_commit": association["fix_commit"],
                                "group_index": association["group_index"],
                                "selected_block_ids": association[
                                    "selected_block_ids"
                                ],
                                "relevance_score": score,
                                "scope_max_relevance_score": max_score,
                                "scope_candidate_count": relevance[
                                    "candidate_count"
                                ],
                            },
                        }
                    )
                    continue
            accepted_raw_vul += 1
            group = vul_groups.get(key)
            if group is None:
                group = {
                    "code": code,
                    "fixed_code": fixed,
                    "associations": [],
                    "token_count": token_count,
                }
                vul_groups[key] = group
            elif group["code"] != code or group["fixed_code"] != fixed:
                raise ValueError("SHA-256 collision in vulnerability pair deduplication.")
            group["associations"].append(candidate)

    # The nonvul direct-caller gate must use exactly the patch-seeded symbols
    # that survive metadata and token filtering.  The independent audit
    # reconstructs the same set from final provenance; using pre-filter state
    # candidates here can turn an originally ambiguous basename into a final
    # unique one and make producer/audit decisions diverge.
    changed_symbols_by_scope: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    retained_vul_task_ids: set[str] = set()
    for group in vul_groups.values():
        for candidate in group["associations"]:
            association = candidate["association"]
            retained_vul_task_ids.add(association["logical_task_id"])
            scope_key = (
                association["cve_id"],
                association["repository"],
                association["fix_commit"],
            )
            for block in association["blocks"]:
                if (
                    block.get("patch_seeded") is True
                    and block.get("kind") in {"function", "method"}
                ):
                    symbol = block.get("symbol")
                    if not isinstance(symbol, str) or not symbol:
                        raise ValueError(
                            "Patch-seeded function/method has no stable symbol."
                        )
                    changed_symbols_by_scope[scope_key].add(symbol)
    changed_aliases_by_scope = {
        scope: _changed_symbol_alias_index(symbols)
        for scope, symbols in sorted(changed_symbols_by_scope.items())
    }
    changed_direct_caller_excluded: set[tuple[str, str]] = set()
    for path in state_paths:
        state = read_json_object(path)
        if state["logical_task_id"] not in retained_vul_task_ids:
            continue
        source = source_by_task[state["logical_task_id"]]
        cve_id = source["cve_id"]
        for candidate in state["nonvul_candidates"]:
            association = candidate["association"]
            scope_key = (
                association["cve_id"],
                association["repository"],
                association["fix_commit"],
            )
            alias_index = changed_aliases_by_scope.get(scope_key)
            if alias_index is None:
                continue
            matches = _changed_symbol_direct_call_matches(
                association["direct_call_spellings"],
                alias_index,
            )
            if not matches:
                continue
            code_sha = _sha256_text(candidate["code"])
            changed_direct_caller_excluded.add((cve_id, code_sha))
            first = matches[0]
            review_issue_codes[
                "changed_symbol_direct_caller_nonvul_excluded"
            ] += 1
            reviews.append(
                {
                    "logical_task_id": state["logical_task_id"],
                    "source": source,
                    "code": "changed_symbol_direct_caller_nonvul_excluded",
                    "message": (
                        "An unchanged function directly calls a patch-seeded "
                        "function or method retained for the same CVE commit."
                    ),
                    "review": False,
                    "context": {
                        "policy": (
                            "same_cve_repository_commit_retained_changed_symbol_"
                            "direct_caller_v2"
                        ),
                        "cve_id": association["cve_id"],
                        "repository": association["repository"],
                        "fix_commit": association["fix_commit"],
                        "block_id": association["block_id"],
                        "caller_symbol": association["symbol"],
                        "call_spelling": first["call_spelling"],
                        "matched_changed_symbol": first[
                            "matched_changed_symbol"
                        ],
                        "match_kind": first["match_kind"],
                        "matches": list(matches),
                        "scope_changed_symbols": sorted(
                            changed_symbols_by_scope[scope_key]
                        ),
                    },
                }
            )

    records_with_provenance: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for key, group in sorted(vul_groups.items()):
        associations = sorted(
            group["associations"],
            key=lambda item: _association_sort_key(item["association"]),
        )
        primary = associations[0]
        source_id = f"fresh_cve_vul_{key}"
        edit_signature = edit_signature_sha256(group["code"], group["fixed_code"])
        record = {
            "id": -1,
            "source_id": source_id,
            "split": "all",
            "project": primary["project"],
            "cwe_id": list(primary["cwe_id"]),
            "code": group["code"],
            "fixed_code": group["fixed_code"],
            "lines": list(primary["lines"]),
            "description": primary["description"],
            "label": True,
        }
        provenance = {
            "schema_version": PROVENANCE_SCHEMA_VERSION,
            "source_id": source_id,
            "candidate_kind": "vul",
            "content_key_sha256": key,
            "edit_signature_sha256": edit_signature,
            "repair_cluster_id": repair_cluster_id(edit_signature),
            "lineage_cluster_ids": lineage_cluster_ids(
                edit_signature,
                (
                    item["association"]["repository"]
                    for item in associations
                ),
            ),
            "code_sha256": _sha256_text(group["code"]),
            "fixed_code_sha256": _sha256_text(group["fixed_code"]),
            "token_count": group["token_count"],
            "primary_association_index": 0,
            "associations": [item["association"] for item in associations],
        }
        records_with_provenance.append((record, provenance))

    selected_by_cve: dict[str, dict[str, dict[str, Any]]] = {
        cve_id: {} for cve_id in scoped_cves
    }
    seen_by_cve: dict[str, set[str]] = defaultdict(set)
    cross_label_removed = oversized_nonvul = 0
    no_retained_vul_nonvul_removed = 0
    eligible_nonvul_truncated_cves: set[str] = set()

    def nonvul_rank(cve_id: str, candidate: Mapping[str, Any]) -> tuple[str, str]:
        return (
            _sha256_text(f"{cve_id}\0{candidate['code']}"),
            candidate["code_sha256"],
        )

    # A second streaming pass keeps only the final top-seven pool per CVE.
    # This avoids retaining every full function/association in memory while
    # preserving the exact deterministic ranking and refill behavior.
    for path in state_paths:
        state = read_json_object(path)
        source = source_by_task[state["logical_task_id"]]
        cve_id = source["cve_id"]
        if state["logical_task_id"] not in retained_vul_task_ids:
            removed = len(state["nonvul_candidates"])
            if removed:
                no_retained_vul_nonvul_removed += removed
                review_issue_codes[
                    "no_retained_vul_same_file_nonvul_excluded"
                ] += 1
                reviews.append(
                    {
                        "logical_task_id": state["logical_task_id"],
                        "source": source,
                        "code": "no_retained_vul_same_file_nonvul_excluded",
                        "message": (
                            "Same-file nonvul functions were removed because no "
                            "vulnerability candidate from that source file survived."
                        ),
                        "review": False,
                        "context": {
                            "policy": "retained_vul_same_file_nonvul_v1",
                            "candidate_count": removed,
                        },
                    }
                )
            continue
        if state["nonvul_pool_total"] > len(state["nonvul_candidates"]):
            eligible_nonvul_truncated_cves.add(cve_id)
        selected = selected_by_cve[cve_id]
        seen = seen_by_cve[cve_id]
        for candidate in state["nonvul_candidates"]:
            code = candidate["code"]
            code_sha = _sha256_text(code)
            if candidate["association"]["cve_id"] != cve_id:
                raise ValueError("Nonvul candidate/state CVE identities differ.")
            if (cve_id, code_sha) in changed_direct_caller_excluded:
                seen.add(code_sha)
                continue
            if code_sha in seen:
                existing = selected.get(code_sha)
                if existing is not None:
                    if existing["code"] != code:
                        raise ValueError(
                            "SHA-256 collision in nonvul code deduplication."
                        )
                    existing["associations"].append(candidate)
                continue
            seen.add(code_sha)
            if code_sha in vul_side_hashes:
                cross_label_removed += 1
                continue
            token_count = count_code_tokens(tokenizer, code)
            if token_count > config.max_src_tokens:
                oversized_nonvul += 1
                review_issue_codes["context_too_large"] += 1
                logical_task_id = candidate["association"]["logical_task_id"]
                reviews.append(
                    {
                        "logical_task_id": logical_task_id,
                        "source": source_by_task[logical_task_id],
                        "code": "context_too_large",
                        "message": "Nonvul function exceeds token limit.",
                        "review": True,
                        "context": {
                            "token_count": token_count,
                            "max_src_tokens": config.max_src_tokens,
                            "candidate_kind": "nonvul",
                            "code_sha256": code_sha,
                            "block_id": candidate["association"]["block_id"],
                        },
                    }
                )
                continue
            grouped = {
                "code_sha256": code_sha,
                "code": code,
                "associations": [candidate],
                "token_count": token_count,
            }
            if len(selected) < config.nonvul_per_cve:
                selected[code_sha] = grouped
                continue
            worst_sha, worst = max(
                selected.items(),
                key=lambda item: nonvul_rank(cve_id, item[1]),
            )
            if nonvul_rank(cve_id, grouped) < nonvul_rank(cve_id, worst):
                del selected[worst_sha]
                selected[code_sha] = grouped

    selected_nonvul: list[dict[str, Any]] = []
    nonvul_per_cve_counts: dict[str, int] = {}
    for cve_id in sorted(scoped_cves):
        chosen = sorted(
            selected_by_cve[cve_id].values(),
            key=lambda item: nonvul_rank(cve_id, item),
        )
        if (
            len(chosen) < config.nonvul_per_cve
            and cve_id in eligible_nonvul_truncated_cves
        ):
            raise ValueError(
                "Cannot prove deterministic nonvul refill after filtering because "
                f"the retained state pool was truncated for {cve_id}."
            )
        nonvul_per_cve_counts[cve_id] = len(chosen)
        selected_nonvul.extend(chosen)

    global_nonvul: dict[str, dict[str, Any]] = {}
    for candidate in selected_nonvul:
        group = global_nonvul.get(candidate["code_sha256"])
        if group is None:
            group = {
                "code": candidate["code"],
                "token_count": candidate["token_count"],
                "associations": [],
            }
            global_nonvul[candidate["code_sha256"]] = group
        elif group["code"] != candidate["code"]:
            raise ValueError("SHA-256 collision in global nonvul deduplication.")
        group["associations"].extend(candidate["associations"])

    for key, group in sorted(global_nonvul.items()):
        associations = sorted(
            group["associations"],
            key=lambda item: _association_sort_key(item["association"]),
        )
        primary = associations[0]
        source_id = f"fresh_cve_nonvul_{key}"
        record = {
            "id": -1,
            "source_id": source_id,
            "split": "all",
            "project": primary["project"],
            "cwe_id": [],
            "code": group["code"],
            "fixed_code": "",
            "lines": [],
            "description": "",
            "label": False,
        }
        provenance = {
            "schema_version": PROVENANCE_SCHEMA_VERSION,
            "source_id": source_id,
            "candidate_kind": "nonvul",
            "content_key_sha256": key,
            "code_sha256": key,
            "fixed_code_sha256": None,
            "token_count": group["token_count"],
            "primary_association_index": 0,
            "associations": [item["association"] for item in associations],
        }
        records_with_provenance.append((record, provenance))

    records_with_provenance.sort(
        key=lambda item: (not item[0]["label"], item[0]["source_id"])
    )
    records: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []
    for index, (record, provenance) in enumerate(records_with_provenance):
        record["id"] = index
        records.append(record)
        provenance_rows.append(provenance)
    statistics = {
        "state_status": dict(sorted(state_statuses.items())),
        "raw_vul_candidates": raw_vul,
        "oversized_vul_removed": oversized_vul,
        "exact_vul_pair_duplicate_excess": accepted_raw_vul - len(vul_groups),
        "raw_nonvul_file_pool_candidates": raw_nonvul_file_pool,
        "retained_nonvul_file_pool_candidates": raw_nonvul_retained,
        "no_retained_vul_same_file_nonvul_removed": (
            no_retained_vul_nonvul_removed
        ),
        "nonvul_state_pool_truncated_sources": nonvul_truncated_sources,
        "nonvul_state_pool_truncated_cves": len(nonvul_truncated_cves),
        "eligible_nonvul_state_pool_truncated_cves": len(
            eligible_nonvul_truncated_cves
        ),
        "vul_candidates": sum(row["label"] for row in records),
        "repair_clusters": len(
            {
                row["repair_cluster_id"]
                for row in provenance_rows
                if row["candidate_kind"] == "vul"
            }
        ),
        "lineage_clusters": len(
            {
                cluster_id
                for row in provenance_rows
                if row["candidate_kind"] == "vul"
                for cluster_id in row["lineage_cluster_ids"]
            }
        ),
        "nonvul_candidates": sum(not row["label"] for row in records),
        "cross_label_nonvul_removed": cross_label_removed,
        "changed_symbol_direct_caller_nonvul_removed": len(
            changed_direct_caller_excluded
        ),
        "oversized_nonvul_removed": oversized_nonvul,
        "source_cves": len(scoped_cves),
        "nonvul_cves": sum(value > 0 for value in nonvul_per_cve_counts.values()),
        "nonvul_cves_zero_selected": sum(
            value == 0 for value in nonvul_per_cve_counts.values()
        ),
        "nonvul_cves_below_target_min": sum(
            value < config.nonvul_target_min
            for value in nonvul_per_cve_counts.values()
        ),
        "nonvul_per_cve_before_global_dedup": dict(
            Counter(nonvul_per_cve_counts.values())
        ),
        "review_items": len(reviews),
        "review_issue_code": dict(sorted(review_issue_codes.items())),
    }
    return records, provenance_rows, reviews, statistics


def _validate_record(record: Mapping[str, Any], expected_id: int) -> None:
    if list(record) != REQUIRED_COLUMNS:
        raise ValueError(
            f"Candidate record fields differ from annotation contract: {list(record)}."
        )
    if type(record["id"]) is not int or record["id"] != expected_id:
        raise ValueError("Candidate record ids must be contiguous integers.")
    for field in ("source_id", "split", "project", "code", "fixed_code", "description"):
        if not isinstance(record[field], str):
            raise ValueError(f"Candidate record {field} must be a string.")
    if record["split"] != "all" or not record["source_id"] or not record["project"]:
        raise ValueError("Candidate record identity/split is invalid.")
    if not record["code"].strip() or "\x00" in record["code"]:
        raise ValueError("Candidate code must be non-empty UTF-8 text without NUL.")
    if not isinstance(record["cwe_id"], list) or any(
        not isinstance(value, str) or not re.fullmatch(r"CWE-[1-9]\d*", value)
        for value in record["cwe_id"]
    ):
        raise ValueError("Candidate CWE values are invalid.")
    if len(set(record["cwe_id"])) != len(record["cwe_id"]):
        raise ValueError("Candidate CWE values contain duplicates.")
    if not isinstance(record["lines"], list) or any(
        type(value) is not int for value in record["lines"]
    ):
        raise ValueError("Candidate lines must be integer arrays.")
    if record["lines"] != sorted(set(record["lines"])):
        raise ValueError("Candidate lines must be sorted and unique.")
    line_count = len(record["code"].splitlines())
    if any(line < 1 or line > line_count for line in record["lines"]):
        raise ValueError("Candidate lines are outside rendered code.")
    if type(record["label"]) is not bool:
        raise ValueError("Candidate label must be boolean.")
    if record["label"]:
        if (
            not record["fixed_code"].strip()
            or record["code"] == record["fixed_code"]
            or not record["description"].strip()
        ):
            raise ValueError("Vul candidate fields violate their route contract.")
    elif any(
        (
            record["fixed_code"],
            record["cwe_id"],
            record["lines"],
            record["description"],
        )
    ):
        raise ValueError("Nonvul candidate metadata must remain code-only.")


def _validate_annotation_contract(records: Sequence[dict[str, Any]]) -> dict[str, int]:
    from diagvul.annotate.inputs.contexts import build_contexts
    from diagvul.annotate.inputs.evidence import build_evidence_profile
    routes: Counter[str] = Counter()
    for record in records:
        profile = build_evidence_profile(dict(record))
        contexts = build_contexts(
            profile,
            cwe_method="traversal",
            cwe_retrieval_prompt_path=None,
        )
        route = contexts["route"]
        routes[route] += 1
        if record["label"]:
            if route != "vul_annotation" or "context_evidence_checker" not in contexts:
                raise ValueError("Vul candidate does not reach its metadata-aware route.")
        elif route != "nonvul_assessment" or set(contexts) != {
            "route",
            "security_profiler",
            "security_verifier",
        }:
            raise ValueError("Nonvul candidate does not reach the code-only route.")
    return dict(sorted(routes.items()))


def _write_outputs(
    paths: CandidateBuildPaths,
    *,
    records: list[dict[str, Any]],
    provenance: list[dict[str, Any]],
    reviews: list[dict[str, Any]],
    summary_base: Mapping[str, Any],
    expected_implementation_sha256: str,
) -> dict[str, Any]:
    from datasets import Dataset

    if paths.processed_root.exists():
        raise FileExistsError(paths.processed_root)
    staging = paths.processed_root.parent / f".{paths.run_id}.staging.{uuid.uuid4().hex}"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        records_path = staging / "records.jsonl"
        provenance_path = staging / "provenance.jsonl"
        review_path = staging / "review.jsonl"
        manifest_path = staging / "annotation_manifest.jsonl"
        atomic_write_jsonl(records_path, records)
        atomic_write_jsonl(provenance_path, provenance)
        atomic_write_jsonl(review_path, reviews)
        dataset = Dataset.from_list(records, features=FEATURES)
        dataset.save_to_disk(str(staging / "hf_dataset"))
        annotation_routes = _validate_annotation_contract(records)
        from diagvul.annotate.runs.manifest import build_manifest

        annotation_manifest = build_manifest(
            dataset=dataset,
            run_id=f"annotation_{paths.run_id}",
            start=0,
            limit=None,
            label_filter="all",
            shard_size=100,
            max_shards=None,
        )
        atomic_write_jsonl(manifest_path, annotation_manifest)
        output_hashes = {
            "records_jsonl_sha256": _sha256_file(records_path),
            "provenance_jsonl_sha256": _sha256_file(provenance_path),
            "review_jsonl_sha256": _sha256_file(review_path),
            "annotation_manifest_jsonl_sha256": _sha256_file(manifest_path),
            "hf_dataset_sha256": _sha256_tree(staging / "hf_dataset"),
        }
        summary = {
            **dict(summary_base),
            "completed_at": _utc_now(),
            "annotation_routes": annotation_routes,
            "outputs": {
                "root": str(paths.processed_root),
                "records_jsonl": str(paths.processed_root / "records.jsonl"),
                "provenance_jsonl": str(paths.processed_root / "provenance.jsonl"),
                "review_jsonl": str(paths.processed_root / "review.jsonl"),
                "annotation_manifest_jsonl": str(
                    paths.processed_root / "annotation_manifest.jsonl"
                ),
                "hf_dataset": str(paths.processed_root / "hf_dataset"),
                **output_hashes,
            },
        }
        atomic_write_json(staging / "summary.json", summary)
        if (
            candidate_build_implementation_sha256()
            != expected_implementation_sha256
        ):
            raise RuntimeError(
                "Candidate-build implementation changed while the run was active."
            )
        os.replace(staging, paths.processed_root)
        return summary
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _validate_completed(
    paths: CandidateBuildPaths,
    summary: Mapping[str, Any],
    *,
    expected_identity: Mapping[str, Any] | None = None,
) -> None:
    """Fail closed when a published candidate build is resumed or reused."""

    from datasets import load_from_disk

    expected_summary_keys = {
        "schema_version",
        "status",
        "run_id",
        "annotation_complete",
        "identity",
        "scope",
        "dataset",
        "statistics",
        "policy",
        "completed_at",
        "annotation_routes",
        "outputs",
    }
    if set(summary) != expected_summary_keys:
        raise ValueError(
            "Completed candidate-build summary fields differ from the contract: "
            f"{sorted(set(summary) ^ expected_summary_keys)}."
        )
    if summary.get("schema_version") != PIPELINE_SCHEMA_VERSION:
        raise ValueError("Unsupported completed candidate-build summary schema.")
    if summary.get("run_id") != paths.run_id:
        raise ValueError("Completed candidate-build summary run id differs.")
    if summary.get("status") not in {
        "completed",
        "completed_with_gaps",
        "completed_limited",
        "completed_limited_with_gaps",
    }:
        raise ValueError("Completed candidate-build summary has a non-terminal status.")
    if summary.get("annotation_complete") is not False:
        raise ValueError("Candidate-build output must not claim annotation completion.")
    identity = summary.get("identity")
    if not isinstance(identity, Mapping):
        raise ValueError("Completed candidate-build summary has no identity map.")
    unhashed_identity = dict(identity)
    claimed_identity_sha256 = unhashed_identity.pop("identity_sha256", None)
    if claimed_identity_sha256 != f"sha256:{_sha256_json(unhashed_identity)}":
        raise ValueError("Completed candidate-build identity hash differs.")
    if (
        identity.get("implementation_sha256")
        != candidate_build_implementation_sha256()
    ):
        raise ValueError("Completed candidate-build implementation differs.")
    if expected_identity is not None and dict(identity) != dict(expected_identity):
        raise ValueError("Completed candidate-build summary identity differs.")
    expected_status_base = (
        "completed_limited" if identity.get("max_items") is not None else "completed"
    )
    statistics_for_status = summary.get("statistics")
    has_gaps = (
        isinstance(statistics_for_status, Mapping)
        and type(statistics_for_status.get("review_items")) is int
        and statistics_for_status["review_items"] > 0
    )
    expected_status = (
        f"{expected_status_base}_with_gaps" if has_gaps else expected_status_base
    )
    if summary["status"] != expected_status:
        raise ValueError("Completed candidate-build status/max_items relationship differs.")
    if paths.summary.is_symlink():
        raise ValueError("Completed candidate-build summary must not be a symlink.")
    if paths.processed_root.is_symlink() or not paths.processed_root.is_dir():
        raise ValueError("Completed candidate-build root is missing or is a symlink.")

    outputs = summary.get("outputs")
    expected_output_paths = {
        "root": paths.processed_root,
        "records_jsonl": paths.processed_root / "records.jsonl",
        "provenance_jsonl": paths.processed_root / "provenance.jsonl",
        "review_jsonl": paths.processed_root / "review.jsonl",
        "annotation_manifest_jsonl": paths.processed_root
        / "annotation_manifest.jsonl",
        "hf_dataset": paths.processed_root / "hf_dataset",
    }
    expected_output_keys = {
        *expected_output_paths,
        "records_jsonl_sha256",
        "provenance_jsonl_sha256",
        "review_jsonl_sha256",
        "annotation_manifest_jsonl_sha256",
        "hf_dataset_sha256",
    }
    if not isinstance(outputs, Mapping) or set(outputs) != expected_output_keys:
        raise ValueError("Completed candidate-build outputs map differs from contract.")
    for name, expected_path in expected_output_paths.items():
        if outputs.get(name) != str(expected_path):
            raise ValueError(f"Completed candidate-build output path differs: {name}.")

    file_hash_names = {
        "records_jsonl": "records_jsonl_sha256",
        "provenance_jsonl": "provenance_jsonl_sha256",
        "review_jsonl": "review_jsonl_sha256",
        "annotation_manifest_jsonl": "annotation_manifest_jsonl_sha256",
    }
    for name, hash_name in file_hash_names.items():
        path = expected_output_paths[name]
        expected_hash = outputs[hash_name]
        if (
            path.is_symlink()
            or not path.is_file()
            or not isinstance(expected_hash, str)
            or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None
            or _sha256_file(path) != expected_hash
        ):
            raise ValueError(f"Completed candidate-build output differs: {path}.")
    hf_path = expected_output_paths["hf_dataset"]
    hf_hash = outputs["hf_dataset_sha256"]
    if (
        hf_path.is_symlink()
        or not hf_path.is_dir()
        or any(item.is_symlink() for item in hf_path.rglob("*"))
        or not isinstance(hf_hash, str)
        or re.fullmatch(r"[0-9a-f]{64}", hf_hash) is None
        or _sha256_tree(hf_path) != hf_hash
    ):
        raise ValueError("Completed candidate-build HF output differs from summary.")

    records = read_jsonl(expected_output_paths["records_jsonl"])
    provenance = read_jsonl(expected_output_paths["provenance_jsonl"])
    reviews = read_jsonl(expected_output_paths["review_jsonl"])
    annotation_manifest = read_jsonl(
        expected_output_paths["annotation_manifest_jsonl"]
    )
    dataset_summary = summary.get("dataset")
    statistics = summary.get("statistics")
    if not isinstance(dataset_summary, Mapping) or not isinstance(statistics, Mapping):
        raise ValueError("Completed candidate-build dataset/statistics maps are invalid.")
    sample_count = dataset_summary.get("samples")
    if type(sample_count) is not int or sample_count != len(records):
        raise ValueError("Completed candidate-build sample count differs from records.")
    if len(provenance) != len(records) or len(annotation_manifest) != len(records):
        raise ValueError("Completed candidate-build record-sidecar row counts differ.")
    if statistics.get("review_items") != len(reviews):
        raise ValueError("Completed candidate-build review count differs.")
    if any(not isinstance(row.get("code"), str) for row in reviews):
        raise ValueError("Completed candidate-build review issue code is invalid.")
    if statistics.get("review_issue_code") != dict(
        sorted(Counter(row["code"] for row in reviews).items())
    ):
        raise ValueError("Completed candidate-build review issue counts differ.")
    actual_state_inventory = _state_inventory(paths.items_root)
    scope = summary.get("scope")
    if (
        statistics.get("state_inventory") != actual_state_inventory
        or not isinstance(scope, Mapping)
        or scope.get("processed_source_associations")
        != actual_state_inventory["items"]
    ):
        raise ValueError("Completed candidate-build state inventory differs.")
    expected_labels = {
        "vul_candidate": sum(record.get("label") is True for record in records),
        "nonvul_candidate": sum(record.get("label") is False for record in records),
    }
    if (
        dataset_summary.get("label") != expected_labels
        or dataset_summary.get("split") != {"all": len(records)}
        or dataset_summary.get("fields") != REQUIRED_COLUMNS
    ):
        raise ValueError("Completed candidate-build dataset summary differs from rows.")
    expected_routes = {
        route: count
        for route, count in (
            ("vul_annotation", expected_labels["vul_candidate"]),
            ("nonvul_assessment", expected_labels["nonvul_candidate"]),
        )
        if count
    }
    if summary.get("annotation_routes") != expected_routes:
        raise ValueError("Completed candidate-build annotation route counts differ.")
    policy = summary.get("policy")
    try:
        completed_config = CandidateBuildConfig.from_mapping(
            identity["config"], env={}
        )
    except Exception as exc:
        raise ValueError("Completed candidate-build config is invalid.") from exc
    if (
        not isinstance(policy, Mapping)
        or dict(policy) != _candidate_policy(completed_config)
    ):
        raise ValueError("Completed candidate-build policy differs.")

    source_ids: set[str] = set()
    for index, (record, sidecar, manifest_item) in enumerate(
        zip(records, provenance, annotation_manifest, strict=True)
    ):
        _validate_record(record, index)
        source_id = record["source_id"]
        if source_id in source_ids:
            raise ValueError("Completed candidate-build source ids are not unique.")
        source_ids.add(source_id)
        expected_kind = "vul" if record["label"] else "nonvul"
        if (
            sidecar.get("schema_version") != PROVENANCE_SCHEMA_VERSION
            or sidecar.get("source_id") != source_id
            or sidecar.get("candidate_kind") != expected_kind
            or sidecar.get("code_sha256") != _sha256_text(record["code"])
            or sidecar.get("fixed_code_sha256")
            != (_sha256_text(record["fixed_code"]) if record["label"] else None)
            or sidecar.get("primary_association_index") != 0
            or not isinstance(sidecar.get("associations"), list)
            or not sidecar["associations"]
        ):
            raise ValueError(
                f"Completed candidate-build provenance differs at row {index}."
            )
        expected_content_key = _sha256_text(
            f"{record['code']}\0{record['fixed_code']}"
            if record["label"]
            else record["code"]
        )
        if sidecar.get("content_key_sha256") != expected_content_key:
            raise ValueError(
                f"Completed candidate-build content key differs at row {index}."
            )
        if manifest_item != {
            "schema_version": "flow4.annotation_run_manifest_item.v1",
            "run_id": f"annotation_{paths.run_id}",
            "shard_id": index // 100,
            "row_index": index,
            "sample_id": str(index),
            "label": record["label"],
            "split": "all",
            "source_id": source_id,
        }:
            raise ValueError(
                f"Completed candidate-build annotation manifest differs at row {index}."
            )

    dataset = load_from_disk(str(hf_path))
    if (
        list(dataset.column_names) != REQUIRED_COLUMNS
        or dataset.features != FEATURES
        or len(dataset) != len(records)
    ):
        raise ValueError("Completed candidate-build HF dataset schema/count differs.")
    for index, record in enumerate(records):
        if dict(dataset[index]) != record:
            raise ValueError(
                f"Completed candidate-build HF dataset differs at row {index}."
            )


def run_candidate_build(
    config: CandidateBuildConfig,
    *,
    run_id: str,
    resume: bool = False,
    max_items: int | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Build, deduplicate, validate, and export annotation-ready candidates."""

    config.validate()
    if max_items is not None and (type(max_items) is not int or max_items < 1):
        raise ValueError("max_items must be a positive integer when provided.")
    paths = CandidateBuildPaths(config.data_root, run_id)
    reader = LogicalRollupReader(
        config.data_root,
        config.rollup_collection_id,
        date_start=config.date_start,
        date_end=config.date_end,
    )
    identity = _identity(config, reader, run_id=run_id, max_items=max_items)
    with _run_lock(paths.lock):
        completed = _prepare_run(paths, identity, resume=resume)
        if completed is not None:
            _validate_completed(paths, completed, expected_identity=identity)
            return completed
        all_tasks = reader.tasks()
        tasks = all_tasks if max_items is None else all_tasks[:max_items]
        if not tasks:
            raise ValueError("Candidate-build scope contains no logical source association.")
        source_role_result = build_source_role_decisions(all_tasks, reader.readers)
        state_paths = _process_pending(
            paths,
            tasks,
            reader,
            config=config,
            source_role_decisions=source_role_result.decisions_by_logical_task_id,
            progress=progress,
        )
        state_inventory = _state_inventory(
            paths.items_root,
            expected_paths=state_paths,
        )
        tokenizer = build_tokenizer(config.tokenizer_name)
        records, provenance, reviews, statistics = _deduplicate(
            state_paths,
            tokenizer=tokenizer,
            config=config,
        )
        scoped_task_ids = {task.logical_task_id for task in tasks}
        statistics["source_role_gate"] = {
            **source_role_result.stats.to_dict(),
            "excluded_scoped_logical_tasks": sum(
                logical_task_id in scoped_task_ids
                for logical_task_id in source_role_result.decisions_by_logical_task_id
            ),
        }
        statistics["state_inventory"] = state_inventory
        if not records or not any(row["label"] for row in records):
            raise ValueError("Candidate-build produced no vulnerability candidate.")
        if len(records) != len(provenance):
            raise ValueError("Candidate records/provenance row counts differ.")
        source_ids: set[str] = set()
        vul_pairs: set[tuple[str, str]] = set()
        nonvul_codes: set[str] = set()
        vul_side_codes: set[str] = set()
        for index, (record, sidecar) in enumerate(zip(records, provenance, strict=True)):
            _validate_record(record, index)
            if sidecar.get("source_id") != record["source_id"]:
                raise ValueError("Candidate records/provenance order differs.")
            if record["source_id"] in source_ids:
                raise ValueError("Candidate source_id values are not unique.")
            source_ids.add(record["source_id"])
            if record["label"]:
                pair = (record["code"], record["fixed_code"])
                if pair in vul_pairs:
                    raise ValueError("Exact vulnerability pair survived deduplication.")
                vul_pairs.add(pair)
                vul_side_codes.update(pair)
            else:
                if record["code"] in nonvul_codes:
                    raise ValueError("Exact nonvul code survived deduplication.")
                nonvul_codes.add(record["code"])
        if vul_side_codes & nonvul_codes:
            raise ValueError("Exact code appears in both vul and nonvul routes.")
        status_base = "completed_limited" if max_items is not None else "completed"
        status = f"{status_base}_with_gaps" if reviews else status_base
        summary_base = {
            "schema_version": PIPELINE_SCHEMA_VERSION,
            "status": status,
            "run_id": run_id,
            "annotation_complete": False,
            "identity": identity,
            "scope": {
                **reader.scope_counts,
                "processed_source_associations": len(tasks),
                "limited": max_items is not None,
                "max_items": max_items,
                "date_range": config.date_range.to_dict(),
            },
            "dataset": {
                "samples": len(records),
                "label": {
                    "vul_candidate": sum(row["label"] for row in records),
                    "nonvul_candidate": sum(not row["label"] for row in records),
                },
                "split": {"all": len(records)},
                "fields": REQUIRED_COLUMNS,
            },
            "statistics": statistics,
            "policy": _candidate_policy(config),
        }
        summary = _write_outputs(
            paths,
            records=records,
            provenance=provenance,
            reviews=reviews,
            summary_base=summary_base,
            expected_implementation_sha256=identity["implementation_sha256"],
        )
        # Fresh outputs were validated during construction and atomically published.
        # Re-read and verify them only when reusing a completed run.
        atomic_write_json(
            paths.manifest,
            {
                "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
                "status": "completed",
                "completed_at": summary["completed_at"],
                "identity": identity,
                "summary": str(paths.summary),
                "summary_sha256": _sha256_file(paths.summary),
            },
        )
        if progress is not None:
            progress(
                "candidate-build completed: "
                f"{summary['dataset']['label']['vul_candidate']:,} vul and "
                f"{summary['dataset']['label']['nonvul_candidate']:,} nonvul."
            )
        return summary


__all__ = ["candidate_build_implementation_sha256", "run_candidate_build"]
