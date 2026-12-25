"""Determine whether a scoped referenced commit is an introducing commit.

This module intentionally reads only immutable evidence manifests and their
commit-message CAS objects.  It never loads patches or before/after source
blobs.  A decision is made only when a line-start ``Fixes: <sha>`` trailer in
one scoped commit uniquely identifies another scoped commit for the same CVE
and repository.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

from diagvul.collection.evidence import EvidenceManifest
from diagvul.collection.source.loader import AcquisitionReader

from .logical_loader import LogicalSourceTask


SOURCE_ROLE = "introducing_non_repair"
SOURCE_ROLE_ISSUE_CODE = "source_role_introducing_non_repair"
SOURCE_ROLE_ISSUE_MESSAGE = (
    "Another scoped referenced commit names this commit in a line-start Fixes "
    "trailer, so it is an introducing commit rather than a repair candidate."
)

# The suffix boundary is deliberately narrow.  In particular, prose containing
# ``Fixes:`` mid-line, indented trailers, tokens shorter than seven hexadecimal
# characters, and hexadecimal tokens longer than 64 characters are ignored.
_FIXES_TRAILER = re.compile(
    rb"(?m)^Fixes: ([0-9A-Fa-f]{7,64})(?=[ \t(\r]|$)"
)


class SourceRoleError(ValueError):
    """A source-role decision cannot be made without violating the contract."""

    def __init__(self, code: str, message: str, *, context: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.code = code
        self.context = dict(context)


@dataclass(frozen=True, order=True, slots=True)
class SourceRoleEvidence:
    """Minimal immutable provenance used by the source-role gate."""

    source_run_id: str
    evidence_id: str
    message_artifact_sha256: str

    def to_dict(self) -> dict[str, str]:
        return {
            "source_run_id": self.source_run_id,
            "evidence_id": self.evidence_id,
            "message_artifact_sha256": self.message_artifact_sha256,
        }


@dataclass(frozen=True, slots=True)
class SourceRoleRelation:
    """One repair commit's deterministic relation to an introducing commit."""

    fixing_commit: str
    introducing_commit: str
    fixes_prefixes: tuple[str, ...]
    fixing_evidence: tuple[SourceRoleEvidence, ...]

    @property
    def sort_key(self) -> tuple[str, str, tuple[str, ...]]:
        return self.fixing_commit, self.introducing_commit, self.fixes_prefixes

    def to_dict(self) -> dict[str, Any]:
        return {
            "fixing_commit": self.fixing_commit,
            "introducing_commit": self.introducing_commit,
            "fixes_prefixes": list(self.fixes_prefixes),
            "fixing_evidence": [item.to_dict() for item in self.fixing_evidence],
        }


@dataclass(frozen=True, slots=True)
class SourceRoleDecision:
    """A fail-closed decision excluding one commit from repair candidates."""

    cve_id: str
    repository: str
    introducing_commit: str
    introducing_evidence: tuple[SourceRoleEvidence, ...]
    logical_task_ids: tuple[str, ...]
    relations: tuple[SourceRoleRelation, ...]
    role: str = SOURCE_ROLE

    @property
    def fixing_commits(self) -> tuple[str, ...]:
        return tuple(sorted({item.fixing_commit for item in self.relations}))


@dataclass(frozen=True, slots=True)
class SourceRoleStats:
    scanned_unique_evidence: int
    excluded_commits: int
    excluded_logical_tasks: int

    def to_dict(self) -> dict[str, int]:
        return {
            "scanned_unique_evidence": self.scanned_unique_evidence,
            "excluded_commits": self.excluded_commits,
            "excluded_logical_tasks": self.excluded_logical_tasks,
        }


@dataclass(frozen=True, slots=True)
class SourceRoleResult:
    """Decisions keyed only by logical tasks that must be excluded."""

    decisions_by_logical_task_id: Mapping[str, SourceRoleDecision]
    stats: SourceRoleStats


@dataclass(slots=True)
class _EvidenceRead:
    manifest: EvidenceManifest
    message: bytes
    descriptor: SourceRoleEvidence


@dataclass(slots=True)
class _CommitRecord:
    cve_id: str
    repository: str
    commit: str
    message: bytes
    evidence: dict[tuple[str, str, str], SourceRoleEvidence]
    logical_task_ids: set[str]


def fixes_trailer_prefixes(message: bytes) -> tuple[str, ...]:
    """Return unique normalized SHA prefixes from accepted ``Fixes`` trailers."""

    if not isinstance(message, bytes):
        raise TypeError("Commit message must be bytes.")
    return tuple(
        sorted(
            {
                match.group(1).decode("ascii").lower()
                for match in _FIXES_TRAILER.finditer(message)
            }
        )
    )


def _fail(code: str, message: str, **context: Any) -> None:
    raise SourceRoleError(code, message, context=context)


def _logical_identity(task: LogicalSourceTask) -> tuple[Any, ...]:
    source = task.source_task
    return (
        task.logical_task_id,
        task.cve_id,
        task.date_published,
        task.source_run_id,
        source.task_id,
        source.evidence_id,
        source.cve_id,
        source.repository,
        source.fix_commit,
        source.source_file_index,
        task.status,
        task.old_path,
        task.new_path,
        task.reconciliation_snapshot_sha,
        task.reconciliation_record_path,
    )


def _read_and_validate_evidence(
    task: LogicalSourceTask,
    readers: Mapping[str, AcquisitionReader],
) -> _EvidenceRead:
    source_task = task.source_task
    if source_task.task_id != task.logical_task_id or source_task.cve_id != task.cve_id:
        _fail(
            "source_role_logical_identity_mismatch",
            "Logical source task and nested source task have different identities.",
            logical_task_id=task.logical_task_id,
            source_task_id=source_task.task_id,
            logical_cve_id=task.cve_id,
            source_cve_id=source_task.cve_id,
        )
    reader = readers.get(task.source_run_id)
    if reader is None:
        _fail(
            "source_role_missing_acquisition_reader",
            "No acquisition reader exists for a scoped source task.",
            logical_task_id=task.logical_task_id,
            source_run_id=task.source_run_id,
        )
    if reader.acquisition_run_id != task.source_run_id:
        _fail(
            "source_role_acquisition_reader_mismatch",
            "Acquisition reader identity does not match the scoped source task.",
            logical_task_id=task.logical_task_id,
            source_run_id=task.source_run_id,
            reader_run_id=reader.acquisition_run_id,
        )

    manifest = reader.store.read_manifest(source_task.evidence_id, verify_objects=False)
    if (
        manifest.evidence_id != source_task.evidence_id
        or manifest.acquisition_run_id != task.source_run_id
        or manifest.cve_id != task.cve_id
        or manifest.repository_url != source_task.repository
        or manifest.resolved_commit != source_task.fix_commit
        or manifest.acquisition_status != "complete"
    ):
        _fail(
            "source_role_evidence_identity_mismatch",
            "Evidence manifest identity does not match the scoped source task.",
            logical_task_id=task.logical_task_id,
            source_run_id=task.source_run_id,
            evidence_id=source_task.evidence_id,
        )
    index = source_task.source_file_index
    if type(index) is not int or not 0 <= index < len(manifest.source_files):
        _fail(
            "source_role_source_file_mismatch",
            "Scoped source-file index is outside its evidence manifest.",
            logical_task_id=task.logical_task_id,
            evidence_id=source_task.evidence_id,
            source_file_index=index,
        )
    source = manifest.source_files[index]
    if (
        source.status != task.status
        or source.old_path != task.old_path
        or source.new_path != task.new_path
    ):
        _fail(
            "source_role_source_file_mismatch",
            "Scoped source-file identity does not match its evidence manifest.",
            logical_task_id=task.logical_task_id,
            evidence_id=source_task.evidence_id,
            source_file_index=index,
        )
    if manifest.message_artifact is None:
        _fail(
            "source_role_missing_message_artifact",
            "Complete evidence has no commit-message artifact.",
            evidence_id=source_task.evidence_id,
        )
    message = reader.store.read_bytes(manifest.message_artifact)
    descriptor = SourceRoleEvidence(
        source_run_id=task.source_run_id,
        evidence_id=source_task.evidence_id,
        message_artifact_sha256=manifest.message_artifact.sha256,
    )
    return _EvidenceRead(manifest=manifest, message=message, descriptor=descriptor)


def _find_cycle(graph: Mapping[str, set[str]]) -> tuple[str, ...] | None:
    state: dict[str, int] = {}
    stack: list[str] = []
    positions: dict[str, int] = {}

    def visit(node: str) -> tuple[str, ...] | None:
        state[node] = 1
        positions[node] = len(stack)
        stack.append(node)
        for target in sorted(graph.get(node, ())):
            if state.get(target, 0) == 0:
                cycle = visit(target)
                if cycle is not None:
                    return cycle
            elif state[target] == 1:
                return tuple([*stack[positions[target] :], target])
        stack.pop()
        positions.pop(node)
        state[node] = 2
        return None

    for node in sorted(graph):
        if state.get(node, 0) == 0:
            cycle = visit(node)
            if cycle is not None:
                return cycle
    return None


def build_source_role_decisions(
    tasks: Sequence[LogicalSourceTask] | Iterable[LogicalSourceTask],
    readers: Mapping[str, AcquisitionReader],
) -> SourceRoleResult:
    """Build deterministic introducing/non-repair decisions for scoped tasks.

    Prefix resolution is partitioned by exact ``(cve_id, repository)``.  Any
    ambiguous prefix, self-reference, cycle, or immutable identity conflict
    aborts the whole decision build instead of silently weakening the gate.
    """

    unique_tasks: dict[str, LogicalSourceTask] = {}
    fingerprints: dict[str, tuple[Any, ...]] = {}
    for task in tasks:
        if not isinstance(task, LogicalSourceTask):
            raise TypeError("Source-role tasks must be LogicalSourceTask instances.")
        fingerprint = _logical_identity(task)
        existing = fingerprints.get(task.logical_task_id)
        if existing is not None:
            if existing != fingerprint:
                _fail(
                    "source_role_duplicate_logical_task",
                    "A logical task id names different scoped source identities.",
                    logical_task_id=task.logical_task_id,
                )
            continue
        fingerprints[task.logical_task_id] = fingerprint
        unique_tasks[task.logical_task_id] = task

    evidence_cache: dict[tuple[str, str], _EvidenceRead] = {}
    commits: dict[tuple[str, str, str], _CommitRecord] = {}
    for logical_task_id in sorted(unique_tasks):
        task = unique_tasks[logical_task_id]
        evidence_key = (task.source_run_id, task.source_task.evidence_id)
        evidence = evidence_cache.get(evidence_key)
        if evidence is None:
            evidence = _read_and_validate_evidence(task, readers)
            evidence_cache[evidence_key] = evidence
        else:
            # Every source-file association is still checked against the cached
            # manifest; only the immutable message object read is deduplicated.
            manifest = evidence.manifest
            source_task = task.source_task
            if (
                source_task.task_id != task.logical_task_id
                or source_task.cve_id != task.cve_id
                or manifest.cve_id != task.cve_id
                or manifest.repository_url != source_task.repository
                or manifest.resolved_commit != source_task.fix_commit
                or type(source_task.source_file_index) is not int
                or not 0 <= source_task.source_file_index < len(manifest.source_files)
            ):
                _fail(
                    "source_role_evidence_identity_mismatch",
                    "A repeated evidence association has a conflicting identity.",
                    logical_task_id=task.logical_task_id,
                    source_run_id=task.source_run_id,
                    evidence_id=source_task.evidence_id,
                )
            source = manifest.source_files[source_task.source_file_index]
            if (
                source.status != task.status
                or source.old_path != task.old_path
                or source.new_path != task.new_path
            ):
                _fail(
                    "source_role_source_file_mismatch",
                    "Scoped source-file identity does not match its evidence manifest.",
                    logical_task_id=task.logical_task_id,
                    evidence_id=source_task.evidence_id,
                    source_file_index=source_task.source_file_index,
                )

        manifest = evidence.manifest
        if manifest.resolved_commit is None:  # Guarded above; keeps the type exact.
            raise AssertionError("Complete scoped evidence unexpectedly lacks a commit.")
        commit_key = (task.cve_id, manifest.repository_url, manifest.resolved_commit)
        record = commits.get(commit_key)
        if record is None:
            record = _CommitRecord(
                cve_id=task.cve_id,
                repository=manifest.repository_url,
                commit=manifest.resolved_commit,
                message=evidence.message,
                evidence={},
                logical_task_ids=set(),
            )
            commits[commit_key] = record
        elif record.message != evidence.message:
            _fail(
                "source_role_commit_message_conflict",
                "The same scoped commit has different immutable commit messages.",
                cve_id=task.cve_id,
                repository=manifest.repository_url,
                commit=manifest.resolved_commit,
            )
        descriptor_key = (
            evidence.descriptor.source_run_id,
            evidence.descriptor.evidence_id,
            evidence.descriptor.message_artifact_sha256,
        )
        record.evidence[descriptor_key] = evidence.descriptor
        record.logical_task_ids.add(logical_task_id)

    scopes: dict[tuple[str, str], dict[str, _CommitRecord]] = {}
    for (cve_id, repository, commit), record in commits.items():
        scopes.setdefault((cve_id, repository), {})[commit] = record

    relations_by_target: dict[
        tuple[str, str, str], dict[tuple[str, str], set[str]]
    ] = {}
    for cve_id, repository in sorted(scopes):
        scope = scopes[(cve_id, repository)]
        graph: dict[str, set[str]] = {commit: set() for commit in scope}
        for fixing_commit in sorted(scope):
            record = scope[fixing_commit]
            for prefix in fixes_trailer_prefixes(record.message):
                matches = sorted(
                    commit for commit in scope if commit.startswith(prefix)
                )
                if not matches:
                    continue
                if len(matches) > 1:
                    _fail(
                        "source_role_ambiguous_prefix",
                        "A Fixes trailer prefix matches multiple scoped commits.",
                        cve_id=cve_id,
                        repository=repository,
                        fixing_commit=fixing_commit,
                        fixes_prefix=prefix,
                        matching_commits=matches,
                    )
                introducing_commit = matches[0]
                if introducing_commit == fixing_commit:
                    _fail(
                        "source_role_self_reference",
                        "A scoped commit's Fixes trailer identifies itself.",
                        cve_id=cve_id,
                        repository=repository,
                        commit=fixing_commit,
                        fixes_prefix=prefix,
                    )
                graph[fixing_commit].add(introducing_commit)
                target_key = (cve_id, repository, introducing_commit)
                relation_key = (fixing_commit, introducing_commit)
                relations_by_target.setdefault(target_key, {}).setdefault(
                    relation_key, set()
                ).add(prefix)
        cycle = _find_cycle(graph)
        if cycle is not None:
            _fail(
                "source_role_cycle",
                "Fixes trailer relations contain a cycle.",
                cve_id=cve_id,
                repository=repository,
                cycle=list(cycle),
            )

    decisions_by_task: dict[str, SourceRoleDecision] = {}
    for target_key in sorted(relations_by_target):
        cve_id, repository, introducing_commit = target_key
        target = commits[target_key]
        relations: list[SourceRoleRelation] = []
        for fixing_commit, relation_target in sorted(relations_by_target[target_key]):
            if relation_target != introducing_commit:
                raise AssertionError("Source-role relation target changed unexpectedly.")
            fixing = commits[(cve_id, repository, fixing_commit)]
            relations.append(
                SourceRoleRelation(
                    fixing_commit=fixing_commit,
                    introducing_commit=introducing_commit,
                    fixes_prefixes=tuple(
                        sorted(
                            relations_by_target[target_key][
                                (fixing_commit, relation_target)
                            ]
                        )
                    ),
                    fixing_evidence=tuple(sorted(fixing.evidence.values())),
                )
            )
        decision = SourceRoleDecision(
            cve_id=cve_id,
            repository=repository,
            introducing_commit=introducing_commit,
            introducing_evidence=tuple(sorted(target.evidence.values())),
            logical_task_ids=tuple(sorted(target.logical_task_ids)),
            relations=tuple(sorted(relations, key=lambda item: item.sort_key)),
        )
        for logical_task_id in decision.logical_task_ids:
            decisions_by_task[logical_task_id] = decision

    ordered_decisions = dict(sorted(decisions_by_task.items()))
    stats = SourceRoleStats(
        scanned_unique_evidence=len(evidence_cache),
        excluded_commits=len(relations_by_target),
        excluded_logical_tasks=len(ordered_decisions),
    )
    return SourceRoleResult(
        decisions_by_logical_task_id=MappingProxyType(ordered_decisions),
        stats=stats,
    )


def source_role_context(decision: SourceRoleDecision) -> dict[str, Any]:
    """Return the stable JSON-compatible context for state and audit records."""

    if not isinstance(decision, SourceRoleDecision) or decision.role != SOURCE_ROLE:
        raise TypeError("Expected an introducing/non-repair source-role decision.")
    return {
        "role": decision.role,
        "cve_id": decision.cve_id,
        "repository": decision.repository,
        "introducing_commit": decision.introducing_commit,
        "logical_task_ids": list(decision.logical_task_ids),
        "introducing_evidence": [
            item.to_dict() for item in decision.introducing_evidence
        ],
        "fixing_commits": list(decision.fixing_commits),
        "relations": [item.to_dict() for item in decision.relations],
    }


def source_role_review_issue(decision: SourceRoleDecision) -> dict[str, Any]:
    """Return the exact item-issue shape expected by candidate-build review."""

    return {
        "code": SOURCE_ROLE_ISSUE_CODE,
        "message": SOURCE_ROLE_ISSUE_MESSAGE,
        "review": False,
        "context": source_role_context(decision),
    }


__all__ = [
    "SOURCE_ROLE",
    "SOURCE_ROLE_ISSUE_CODE",
    "SourceRoleDecision",
    "SourceRoleError",
    "SourceRoleEvidence",
    "SourceRoleRelation",
    "SourceRoleResult",
    "SourceRoleStats",
    "build_source_role_decisions",
    "fixes_trailer_prefixes",
    "source_role_context",
    "source_role_review_issue",
]
