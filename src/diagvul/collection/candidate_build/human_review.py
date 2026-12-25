"""Build and close a deterministic human-review queue for candidate data.

The queue is a derived, immutable view of a completed candidate build and its
passed offline audit.  It never updates either canonical input.
"""

from __future__ import annotations

import argparse
import sys

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
from typing import Any, Iterable, Mapping, Sequence
import uuid

from diagvul.collection.storage import atomic_write_json, atomic_write_jsonl

from .audit import (
    AUDIT_SCHEMA_VERSION,
    REVIEW_SCHEMA_VERSION,
    SAMPLE_SCHEMA_VERSION,
    audit_implementation_sha256,
)
from .pipeline import PIPELINE_SCHEMA_VERSION, PROVENANCE_SCHEMA_VERSION


HUMAN_REVIEW_QUEUE_SCHEMA_VERSION = (
    "cvedata_collect.candidate_build.human_review_queue.v2"
)
HUMAN_REVIEW_SUMMARY_SCHEMA_VERSION = (
    "cvedata_collect.candidate_build.human_review_summary.v2"
)
HUMAN_REVIEW_VERDICT_SCHEMA_VERSION = (
    "cvedata_collect.candidate_build.human_review_verdict.v2"
)
HUMAN_REVIEW_RESULT_SCHEMA_VERSION = (
    "cvedata_collect.candidate_build.human_review_result.v2"
)
SELECTION_SEED = "diagvul-candidate-human-review-v1"
DEFAULT_VUL_TARGET = 500
DEFAULT_NONVUL_TARGET = 500
VALID_VERDICTS = frozenset({"PASS", "LOOSE", "SERIOUS"})
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

_MANDATORY_RISKS = frozenset({"macro_shadow", "path_vendor"})
_HIGH_RISKS = frozenset(
    {
        "partial_isolation",
        "metadata_path_mismatch",
        "path_generated",
        "large_commit_over_100_files",
        "large_cpp_change_over_50_files",
        "token_over_8000",
    }
)
_MEDIUM_RISKS = frozenset(
    {
        "multi_association",
        "multi_block",
        "vul_lines_empty",
        "path_test",
        "path_demo",
    }
)


class HumanReviewError(RuntimeError):
    """A fail-closed queue or verdict invariant failed."""


def _duplicate_rejecting_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise HumanReviewError(f"Duplicate JSON field: {key!r}.")
        result[key] = value
    return result


def _regular_bytes(path: Path, field: str) -> bytes:
    try:
        before = path.lstat()
    except FileNotFoundError as exc:
        raise HumanReviewError(f"Missing {field}: {path}.") from exc
    if not stat.S_ISREG(before.st_mode):
        raise HumanReviewError(f"{field} is not a regular file: {path}.")
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise HumanReviewError(f"Unable to read {field}: {path}.") from exc
    after = path.lstat()
    identity = lambda value: (
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )
    if identity(before) != identity(after):
        raise HumanReviewError(f"{field} changed while it was read: {path}.")
    return payload


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path, field: str) -> str:
    return _sha256_bytes(_regular_bytes(path, field))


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


def _json_object(path: Path, field: str) -> dict[str, Any]:
    payload = _regular_bytes(path, field)
    try:
        value = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_duplicate_rejecting_object,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HumanReviewError(f"Invalid {field}: {path}.") from exc
    if not isinstance(value, dict):
        raise HumanReviewError(f"{field} must be a JSON object: {path}.")
    return value


def _jsonl(path: Path, field: str) -> list[dict[str, Any]]:
    payload = _regular_bytes(path, field)
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HumanReviewError(f"Invalid UTF-8 in {field}: {path}.") from exc
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            raise HumanReviewError(f"Blank row in {field}: {path}:{line_number}.")
        try:
            value = json.loads(
                line,
                object_pairs_hook=_duplicate_rejecting_object,
            )
        except json.JSONDecodeError as exc:
            raise HumanReviewError(
                f"Invalid JSON in {field}: {path}:{line_number}."
            ) from exc
        if not isinstance(value, dict):
            raise HumanReviewError(
                f"Non-object row in {field}: {path}:{line_number}."
            )
        rows.append(value)
    return rows


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise HumanReviewError(f"{field} must be an object.")
    return value


def _sha(value: Any, field: str) -> str:
    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise HumanReviewError(f"{field} must be a lowercase SHA-256 digest.")
    return value


def _exact_fields(
    value: Mapping[str, Any], expected: Iterable[str], field: str
) -> None:
    expected_set = set(expected)
    if set(value) != expected_set:
        missing = sorted(expected_set - set(value))
        extra = sorted(set(value) - expected_set)
        raise HumanReviewError(
            f"{field} fields differ; missing={missing}, extra={extra}."
        )


def _canonical_candidate_paths(data_root: Path, run_id: str) -> dict[str, Path]:
    processed = data_root / "processed" / run_id
    return {
        "root": processed,
        "summary": processed / "summary.json",
        "records_jsonl": processed / "records.jsonl",
        "provenance_jsonl": processed / "provenance.jsonl",
    }


def _validate_candidate_summary(
    *, run_id: str, paths: Mapping[str, Path]
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    summary = _json_object(paths["summary"], "candidate summary")
    if (
        summary.get("schema_version") != PIPELINE_SCHEMA_VERSION
        or summary.get("run_id") != run_id
        or summary.get("status") not in {"completed", "completed_with_gaps"}
        or summary.get("annotation_complete") is not False
    ):
        raise HumanReviewError(
            "Human review requires a full, terminal, unannotated candidate build."
        )
    identity = _mapping(summary.get("identity"), "candidate summary.identity")
    scope = _mapping(summary.get("scope"), "candidate summary.scope")
    if identity.get("max_items") is not None or scope.get("limited") is not False:
        raise HumanReviewError("Limited/canary candidate builds are not formal inputs.")
    outputs = _mapping(summary.get("outputs"), "candidate summary.outputs")
    for name in ("root", "records_jsonl", "provenance_jsonl"):
        if Path(str(outputs.get(name))) != paths[name]:
            raise HumanReviewError(
                f"Candidate summary output path is not canonical: {name}."
            )
    for name in ("records_jsonl", "provenance_jsonl"):
        expected = _sha(
            outputs.get(f"{name}_sha256"),
            f"candidate summary.outputs.{name}_sha256",
        )
        if _sha256_file(paths[name], f"candidate {name}") != expected:
            raise HumanReviewError(f"Candidate {name} hash differs from summary.")
    records = _jsonl(paths["records_jsonl"], "candidate records")
    provenance = _jsonl(paths["provenance_jsonl"], "candidate provenance")
    if not records or len(records) != len(provenance):
        raise HumanReviewError("Candidate records/provenance counts are empty or unequal.")
    dataset = _mapping(summary.get("dataset"), "candidate summary.dataset")
    labels = _mapping(dataset.get("label"), "candidate summary.dataset.label")
    if (
        dataset.get("samples") != len(records)
        or labels.get("vul_candidate")
        != sum(record.get("label") is True for record in records)
        or labels.get("nonvul_candidate")
        != sum(record.get("label") is False for record in records)
    ):
        raise HumanReviewError("Candidate summary dataset counts do not close.")
    return summary, records, provenance


def _validate_record_provenance_alignment(
    records: Sequence[Mapping[str, Any]],
    provenance: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Mapping[str, Any]], dict[str, Mapping[str, Any]]]:
    records_by_source: dict[str, Mapping[str, Any]] = {}
    provenance_by_source: dict[str, Mapping[str, Any]] = {}
    for index, (record, sidecar) in enumerate(zip(records, provenance, strict=True)):
        source_id = record.get("source_id")
        if not isinstance(source_id, str) or not source_id:
            raise HumanReviewError(f"Candidate record {index} has no source_id.")
        if source_id in records_by_source:
            raise HumanReviewError(f"Duplicate candidate source_id: {source_id}.")
        if type(record.get("id")) is not int or record["id"] != index:
            raise HumanReviewError("Candidate record ids are not canonical and contiguous.")
        if type(record.get("label")) is not bool:
            raise HumanReviewError(f"Candidate {source_id} label is not boolean.")
        if sidecar.get("schema_version") != PROVENANCE_SCHEMA_VERSION:
            raise HumanReviewError(f"Unsupported provenance schema for {source_id}.")
        if sidecar.get("source_id") != source_id:
            raise HumanReviewError(
                f"Candidate record/provenance order differs at row {index}."
            )
        kind = "vul" if record["label"] else "nonvul"
        if sidecar.get("candidate_kind") != kind:
            raise HumanReviewError(f"Candidate kind differs for {source_id}.")
        associations = sidecar.get("associations")
        if not isinstance(associations, list) or not associations:
            raise HumanReviewError(f"Candidate {source_id} has no provenance associations.")
        records_by_source[source_id] = record
        provenance_by_source[source_id] = sidecar
    return records_by_source, provenance_by_source


def _validate_audit(
    *,
    audit_dir: Path,
    run_id: str,
    candidate_paths: Mapping[str, Path],
    records_by_source: Mapping[str, Mapping[str, Any]],
    provenance_by_source: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    summary_path = audit_dir / "audit_summary.json"
    sample_path = audit_dir / "sample_manifest.jsonl"
    automatic_path = audit_dir / "automatic_review.jsonl"
    audit = _json_object(summary_path, "candidate audit summary")
    if (
        audit.get("schema_version") != AUDIT_SCHEMA_VERSION
        or audit.get("status") != "passed"
        or audit.get("run_id") != run_id
        or audit.get("offline") is not True
        or audit.get("canonical_summary_modified") is not False
    ):
        raise HumanReviewError("Candidate audit is not a supported passed audit.")
    expected_implementation = audit_implementation_sha256()
    if audit.get("implementation_sha256") != expected_implementation:
        raise HumanReviewError(
            "Candidate audit was not produced by the current audit implementation."
        )
    audit_input = _mapping(audit.get("input"), "candidate audit.input")
    if Path(str(audit_input.get("processed_root"))) != candidate_paths["root"]:
        raise HumanReviewError("Candidate audit points at a different processed run.")
    input_hashes = {
        "summary_sha256": candidate_paths["summary"],
        "records_sha256": candidate_paths["records_jsonl"],
        "provenance_sha256": candidate_paths["provenance_jsonl"],
    }
    for field, path in input_hashes.items():
        expected = _sha(audit_input.get(field), f"candidate audit.input.{field}")
        if _sha256_file(path, f"audit-bound {field}") != expected:
            raise HumanReviewError(f"Candidate audit input hash differs: {field}.")
    outputs = _mapping(audit.get("outputs"), "candidate audit.outputs")
    expected_output_paths = {
        "root": audit_dir,
        "audit_summary": summary_path,
        "sample_manifest": sample_path,
        "automatic_review": automatic_path,
    }
    for field, path in expected_output_paths.items():
        if Path(str(outputs.get(field))) != path:
            raise HumanReviewError(f"Candidate audit output path differs: {field}.")
    for field, path in (
        ("sample_manifest", sample_path),
        ("automatic_review", automatic_path),
    ):
        expected = _sha(
            outputs.get(f"{field}_sha256"),
            f"candidate audit.outputs.{field}_sha256",
        )
        if _sha256_file(path, f"candidate audit {field}") != expected:
            raise HumanReviewError(f"Candidate audit output hash differs: {field}.")
    automatic_gate = _mapping(
        audit.get("automatic_gate"), "candidate audit.automatic_gate"
    )
    if (
        automatic_gate.get("records") != len(records_by_source)
        or automatic_gate.get("hard_gate_failures") != 0
        or automatic_gate.get("vul_candidates")
        != sum(record["label"] for record in records_by_source.values())
        or automatic_gate.get("nonvul_candidates")
        != sum(not record["label"] for record in records_by_source.values())
    ):
        raise HumanReviewError("Candidate audit automatic-gate counts do not close.")

    samples = _jsonl(sample_path, "candidate audit sample manifest")
    samples_by_source: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(samples):
        source_id = row.get("source_id")
        if (
            row.get("schema_version") != SAMPLE_SCHEMA_VERSION
            or row.get("sample_index") != index
            or not isinstance(source_id, str)
            or source_id not in records_by_source
            or source_id in samples_by_source
        ):
            raise HumanReviewError("Candidate audit sample manifest is not canonical.")
        record = records_by_source[source_id]
        sidecar = provenance_by_source[source_id]
        if (
            row.get("record_id") != record["id"]
            or row.get("label") is not record["label"]
            or row.get("candidate_kind") != sidecar["candidate_kind"]
            or row.get("association_count") != len(sidecar["associations"])
            or row.get("cve_ids") != list(_cve_ids(sidecar))
            or row.get("record_sha256") != _sha256_json(record)
            or row.get("provenance_sha256") != _sha256_json(sidecar)
            or not isinstance(row.get("risk_reasons"), list)
            or row["risk_reasons"] != sorted(set(row["risk_reasons"]))
            or not isinstance(row.get("inclusion_reasons"), list)
            or any(
                not isinstance(reason, str)
                for reason in row["inclusion_reasons"]
            )
            or not isinstance(row.get("selection_score_sha256"), str)
            or SHA256_PATTERN.fullmatch(row["selection_score_sha256"]) is None
        ):
            raise HumanReviewError(
                f"Audit sample does not bind candidate {source_id}."
            )
        samples_by_source[source_id] = row
    sample_summary = _mapping(audit.get("sample"), "candidate audit.sample")
    if sample_summary.get("samples") != len(samples):
        raise HumanReviewError("Candidate audit sample count does not close.")

    automatic = _jsonl(automatic_path, "candidate automatic review")
    automatic_by_source: dict[str, dict[str, Any]] = {}
    for row in automatic:
        source_id = row.get("source_id")
        if (
            not isinstance(source_id, str)
            or source_id not in records_by_source
            or source_id in automatic_by_source
            or row.get("schema_version") != REVIEW_SCHEMA_VERSION
            or row.get("record_id") != records_by_source[source_id]["id"]
            or row.get("candidate_kind")
            != provenance_by_source[source_id]["candidate_kind"]
            or row.get("hard_gate_status") != "passed"
            or not isinstance(row.get("risk_reasons"), list)
            or any(not isinstance(reason, str) for reason in row["risk_reasons"])
        ):
            raise HumanReviewError("Candidate automatic review is not one-to-one.")
        sample = samples_by_source.get(source_id)
        if row.get("sampled") is not (sample is not None):
            raise HumanReviewError("Automatic-review/sample routing differs.")
        if row["risk_reasons"] and sample is None:
            raise HumanReviewError(
                "A risk-routed automatic review is absent from the sample manifest."
            )
        if sample is not None and (
            row["risk_reasons"] != sample.get("risk_reasons")
            or row.get("sample_inclusion_reasons")
            != sample.get("inclusion_reasons")
        ):
            raise HumanReviewError("Automatic review differs from sample manifest.")
        automatic_by_source[source_id] = row
    if set(automatic_by_source) != set(records_by_source):
        raise HumanReviewError("Automatic review is not one-to-one with candidates.")
    return audit, samples_by_source, automatic_by_source


def _risk_tier(risks: Sequence[str]) -> str:
    risk_set = set(risks)
    if risk_set & _MANDATORY_RISKS:
        return "mandatory"
    if risk_set & _HIGH_RISKS:
        return "high"
    if risk_set & _MEDIUM_RISKS:
        return "medium"
    if risk_set:
        return "other_risk"
    return "ordinary"


def _size_bucket(token_count: int) -> str:
    if token_count <= 128:
        return "xs_le_128"
    if token_count <= 512:
        return "small_129_512"
    if token_count <= 2_048:
        return "medium_513_2048"
    if token_count <= 8_000:
        return "large_2049_8000"
    return "xl_over_8000"


def _selection_hash(source_id: str) -> str:
    return hashlib.sha256(f"{SELECTION_SEED}\0{source_id}".encode("utf-8")).hexdigest()


def _cve_ids(sidecar: Mapping[str, Any]) -> tuple[str, ...]:
    result = sorted(
        {
            association["cve_id"]
            for association in sidecar["associations"]
            if isinstance(association.get("cve_id"), str)
        }
    )
    if not result:
        raise HumanReviewError(f"Candidate {sidecar.get('source_id')} has no CVE id.")
    return tuple(result)


def _candidate_descriptor(
    record: Mapping[str, Any],
    sidecar: Mapping[str, Any],
    automatic: Mapping[str, Any],
) -> dict[str, Any]:
    risks = tuple(sorted(set(automatic["risk_reasons"])))
    if list(risks) != automatic["risk_reasons"]:
        raise HumanReviewError(
            f"Risk reasons are not sorted/unique: {record['source_id']}."
        )
    cwes = record.get("cwe_id")
    if not isinstance(cwes, list) or any(not isinstance(item, str) for item in cwes):
        raise HumanReviewError(f"Candidate {record['source_id']} CWE values are invalid.")
    token_count = sidecar.get("token_count")
    if type(token_count) is not int or token_count < 1:
        raise HumanReviewError(f"Candidate {record['source_id']} token count is invalid.")
    project = record.get("project")
    if not isinstance(project, str) or not project:
        raise HumanReviewError(f"Candidate {record['source_id']} project is invalid.")
    kind = sidecar["candidate_kind"]
    if kind == "vul":
        cluster = sidecar.get("repair_cluster_id")
        if not isinstance(cluster, str) or not cluster:
            raise HumanReviewError(
                f"Vulnerability candidate {record['source_id']} has no repair cluster."
            )
        diversity = (f"repair_cluster:{cluster}",)
    else:
        diversity = tuple(f"cve:{cve_id}" for cve_id in _cve_ids(sidecar))
    cwe_bucket = "+".join(sorted(set(cwes))) if cwes else "NO_CWE"
    descriptor = {
        "source_id": record["source_id"],
        "kind": kind,
        "risks": risks,
        "risk_tier": _risk_tier(risks),
        "project": project,
        "cwe_bucket": cwe_bucket,
        "size_bucket": _size_bucket(token_count),
        "diversity_keys": diversity,
        "selection_hash": _selection_hash(record["source_id"]),
    }
    descriptor["stratum"] = (
        descriptor["risk_tier"],
        project,
        cwe_bucket,
        descriptor["size_bucket"],
    )
    return descriptor


def _select_kind(
    descriptors: Sequence[dict[str, Any]], *, target: int, kind: str
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    if type(target) is not int or target < 1:
        raise HumanReviewError("Human-review targets must be positive integers.")
    population = sorted(
        (item for item in descriptors if item["kind"] == kind),
        key=lambda item: (item["selection_hash"], item["source_id"]),
    )
    target = min(target, len(population))
    if target == 0:
        raise HumanReviewError(f"No {kind} candidates are available for human review.")
    mandatory = [
        item
        for item in population
        if set(item["risks"]) & _MANDATORY_RISKS
    ]
    if len(mandatory) > target:
        raise HumanReviewError(
            f"{kind} has {len(mandatory)} mandatory macro/vendor risks, above "
            f"the review target {target}; refusing to omit mandatory cases."
        )
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    reasons: dict[str, list[str]] = defaultdict(list)
    diversity_seen: set[str] = set()
    stratum_count: Counter[tuple[str, str, str, str]] = Counter()
    tier_count: Counter[str] = Counter()
    project_count: Counter[str] = Counter()
    cwe_count: Counter[str] = Counter()
    size_count: Counter[str] = Counter()

    def add(item: dict[str, Any], *, mandatory_add: bool) -> None:
        source_id = item["source_id"]
        new_diversity = sorted(set(item["diversity_keys"]) - diversity_seen)
        if mandatory_add:
            reasons[source_id].extend(
                f"mandatory:risk:{risk}"
                for risk in item["risks"]
                if risk in _MANDATORY_RISKS
            )
        if new_diversity:
            prefix = "repair_cluster" if kind == "vul" else "cve"
            reasons[source_id].append(f"diversity:new_{prefix}")
        reasons[source_id].extend(
            (
                f"stratum:risk_tier:{item['risk_tier']}",
                f"stratum:project:{item['project']}",
                f"stratum:cwe:{item['cwe_bucket']}",
                f"stratum:size:{item['size_bucket']}",
                "selection:stable_hash_tiebreak",
            )
        )
        selected.append(item)
        selected_ids.add(source_id)
        diversity_seen.update(item["diversity_keys"])
        stratum_count[item["stratum"]] += 1
        tier_count[item["risk_tier"]] += 1
        project_count[item["project"]] += 1
        cwe_count[item["cwe_bucket"]] += 1
        size_count[item["size_bucket"]] += 1

    for item in mandatory:
        add(item, mandatory_add=True)

    while len(selected) < target:
        remaining = [item for item in population if item["source_id"] not in selected_ids]
        if not remaining:  # pragma: no cover - target is bounded by population
            raise AssertionError("Review selection exhausted before reaching its target.")

        def priority(item: Mapping[str, Any]) -> tuple[Any, ...]:
            novel_count = len(set(item["diversity_keys"]) - diversity_seen)
            return (
                0 if novel_count else 1,
                -novel_count,
                stratum_count[item["stratum"]],
                tier_count[item["risk_tier"]],
                project_count[item["project"]],
                cwe_count[item["cwe_bucket"]],
                size_count[item["size_bucket"]],
                item["selection_hash"],
                item["source_id"],
            )

        add(min(remaining, key=priority), mandatory_add=False)
    return selected, {key: sorted(set(value)) for key, value in reasons.items()}


def _compact_provenance(sidecar: Mapping[str, Any]) -> dict[str, Any]:
    association_fields = (
        "logical_task_id",
        "cve_id",
        "date_published",
        "provider",
        "reference_url",
        "repository",
        "project",
        "fix_commit",
        "parent_commit",
        "commit_message",
        "evidence_changed_file_count",
        "evidence_source_file_count",
        "language",
        "old_path",
        "new_path",
        "parser_compatibility",
        "isolation_issues",
        "selected_block_ids",
        "blocks",
        "before_changed_original_lines",
        "after_changed_original_lines",
        "rendered_lines",
        "metadata",
        "block_id",
        "kind",
        "symbol",
        "direct_call_spellings",
        "before_range",
        "after_range",
    )
    compact_associations = []
    for association in sidecar["associations"]:
        compact_associations.append(
            {field: association[field] for field in association_fields if field in association}
        )
    result = {
        "schema_version": sidecar["schema_version"],
        "source_id": sidecar["source_id"],
        "candidate_kind": sidecar["candidate_kind"],
        "content_key_sha256": sidecar["content_key_sha256"],
        "token_count": sidecar["token_count"],
        "primary_association_index": sidecar["primary_association_index"],
        "associations": compact_associations,
    }
    for field in (
        "edit_signature_sha256",
        "repair_cluster_id",
        "lineage_cluster_ids",
    ):
        if field in sidecar:
            result[field] = sidecar[field]
    return result


def _source_file_key(
    association: Mapping[str, Any], *, field: str
) -> tuple[str, str | None, str | None]:
    logical_task_id = association.get("logical_task_id")
    old_path = association.get("old_path")
    new_path = association.get("new_path")
    if not isinstance(logical_task_id, str) or not logical_task_id:
        raise HumanReviewError(f"{field}.logical_task_id is invalid.")
    if old_path is not None and (not isinstance(old_path, str) or not old_path):
        raise HumanReviewError(f"{field}.old_path is invalid.")
    if new_path is not None and (not isinstance(new_path, str) or not new_path):
        raise HumanReviewError(f"{field}.new_path is invalid.")
    if old_path is None and new_path is None:
        raise HumanReviewError(f"{field} has no source path.")
    return logical_task_id, old_path, new_path


def _line_ranges(values: Any, *, field: str) -> list[dict[str, int]]:
    if (
        not isinstance(values, list)
        or any(type(value) is not int or value < 1 for value in values)
        or values != sorted(set(values))
    ):
        raise HumanReviewError(f"{field} must be sorted unique positive line numbers.")
    ranges: list[dict[str, int]] = []
    for value in values:
        if ranges and value == ranges[-1]["end_line"] + 1:
            ranges[-1]["end_line"] = value
        else:
            ranges.append({"start_line": value, "end_line": value})
    return ranges


def _source_range(value: Any, *, field: str) -> dict[str, int] | None:
    if value is None:
        return None
    if (
        not isinstance(value, Mapping)
        or set(value) != {"start_line", "end_line"}
        or type(value.get("start_line")) is not int
        or type(value.get("end_line")) is not int
        or value["start_line"] < 1
        or value["end_line"] < value["start_line"]
    ):
        raise HumanReviewError(f"{field} is not a valid source range.")
    return {
        "start_line": value["start_line"],
        "end_line": value["end_line"],
    }


def _changed_block_summaries(
    association: Mapping[str, Any], *, field: str
) -> list[dict[str, Any]]:
    blocks = association.get("blocks")
    selected_ids = association.get("selected_block_ids")
    if (
        not isinstance(blocks, list)
        or not blocks
        or not isinstance(selected_ids, list)
        or selected_ids
        != [
            block.get("block_id")
            for block in blocks
            if isinstance(block, Mapping)
        ]
    ):
        raise HumanReviewError(f"{field} has invalid selected source blocks.")
    changed: list[dict[str, Any]] = []
    for index, block in enumerate(blocks):
        block_field = f"{field}.blocks[{index}]"
        if not isinstance(block, Mapping):
            raise HumanReviewError(f"{block_field} is not an object.")
        if block.get("patch_seeded") is not True:
            continue
        block_id = block.get("block_id")
        kind = block.get("kind")
        symbol = block.get("symbol")
        if (
            not isinstance(block_id, str)
            or not block_id
            or not isinstance(kind, str)
            or not kind
            or (symbol is not None and (not isinstance(symbol, str) or not symbol))
        ):
            raise HumanReviewError(f"{block_field} identity is invalid.")
        changed.append(
            {
                "block_id": block_id,
                "kind": kind,
                "symbol": symbol,
                "before_range": _source_range(
                    block.get("before_range"),
                    field=f"{block_field}.before_range",
                ),
                "after_range": _source_range(
                    block.get("after_range"),
                    field=f"{block_field}.after_range",
                ),
            }
        )
    if not changed:
        raise HumanReviewError(f"{field} has no patch-seeded changed block.")
    return sorted(
        changed,
        key=lambda value: (
            value["block_id"],
            -1
            if value["before_range"] is None
            else value["before_range"]["start_line"],
            -1
            if value["after_range"] is None
            else value["after_range"]["start_line"],
        ),
    )


def _retained_vul_index(
    *,
    records_by_source: Mapping[str, Mapping[str, Any]],
    provenance_by_source: Mapping[str, Mapping[str, Any]],
) -> dict[tuple[str, str | None, str | None], dict[str, list[Mapping[str, Any]]]]:
    result: dict[
        tuple[str, str | None, str | None],
        dict[str, list[Mapping[str, Any]]],
    ] = defaultdict(lambda: defaultdict(list))
    for source_id, record in records_by_source.items():
        if record["label"] is not True:
            continue
        sidecar = provenance_by_source[source_id]
        for index, association in enumerate(sidecar["associations"]):
            key = _source_file_key(
                association,
                field=f"vul provenance {source_id}.associations[{index}]",
            )
            result[key][source_id].append(association)
    return {
        key: {
            source_id: associations
            for source_id, associations in sorted(group.items())
        }
        for key, group in result.items()
    }


def _retained_candidate_summary(
    *, source_id: str, associations: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    blocks_by_hash: dict[str, dict[str, Any]] = {}
    before_lines: set[int] = set()
    after_lines: set[int] = set()
    rendered_lines: set[int] = set()
    for index, association in enumerate(associations):
        field = f"retained vul {source_id}.associations[{index}]"
        for block in _changed_block_summaries(association, field=field):
            blocks_by_hash[_sha256_json(block)] = block
        for values, target, name in (
            (association.get("before_changed_original_lines"), before_lines, "before"),
            (association.get("after_changed_original_lines"), after_lines, "after"),
            (association.get("rendered_lines"), rendered_lines, "rendered"),
        ):
            ranges = _line_ranges(values, field=f"{field}.{name}_changed_lines")
            for line_range in ranges:
                target.update(
                    range(line_range["start_line"], line_range["end_line"] + 1)
                )
    blocks = sorted(
        blocks_by_hash.values(),
        key=lambda value: (
            value["block_id"],
            -1
            if value["before_range"] is None
            else value["before_range"]["start_line"],
            -1
            if value["after_range"] is None
            else value["after_range"]["start_line"],
        ),
    )
    return {
        "source_id": source_id,
        "changed_blocks": blocks,
        "changed_symbols": sorted(
            {block["symbol"] for block in blocks if block["symbol"] is not None}
        ),
        "changed_lines": {
            "before_original": _line_ranges(
                sorted(before_lines), field=f"retained vul {source_id}.before lines"
            ),
            "after_original": _line_ranges(
                sorted(after_lines), field=f"retained vul {source_id}.after lines"
            ),
            "rendered": _line_ranges(
                sorted(rendered_lines), field=f"retained vul {source_id}.rendered lines"
            ),
        },
    }


def _same_file_retained_vul_context(
    *,
    nonvul_source_id: str,
    nonvul_sidecar: Mapping[str, Any],
    retained_index: Mapping[
        tuple[str, str | None, str | None],
        Mapping[str, Sequence[Mapping[str, Any]]],
    ],
) -> list[dict[str, Any]]:
    contexts: dict[tuple[str, str | None, str | None], dict[str, Any]] = {}
    task_paths: dict[str, tuple[str | None, str | None]] = {}
    for index, association in enumerate(nonvul_sidecar["associations"]):
        field = f"nonvul provenance {nonvul_source_id}.associations[{index}]"
        key = _source_file_key(association, field=field)
        logical_task_id, old_path, new_path = key
        path = (old_path, new_path)
        existing_path = task_paths.setdefault(logical_task_id, path)
        if existing_path != path:
            raise HumanReviewError(
                f"Nonvul {nonvul_source_id} maps one logical task to multiple files."
            )
        retained = retained_index.get(key)
        if not retained:
            raise HumanReviewError(
                f"Nonvul {nonvul_source_id} has no retained vul in logical task "
                f"{logical_task_id} and the same source file."
            )
        cve_id = association.get("cve_id")
        if not isinstance(cve_id, str) or not cve_id:
            raise HumanReviewError(f"{field}.cve_id is invalid.")
        retained_associations = [
            item
            for associations in retained.values()
            for item in associations
        ]
        descriptions: set[str] = set()
        cwe_values: set[tuple[str, ...]] = set()
        retained_cves: set[str] = set()
        for retained_association in retained_associations:
            metadata = retained_association.get("metadata")
            if not isinstance(metadata, Mapping):
                raise HumanReviewError(
                    f"Retained vul context for {logical_task_id} has no metadata."
                )
            description = metadata.get("description")
            cwes = metadata.get("cwe_ids")
            retained_cve = retained_association.get("cve_id")
            if (
                not isinstance(description, str)
                or not description.strip()
                or not isinstance(cwes, list)
                or any(not isinstance(value, str) or not value for value in cwes)
                or not isinstance(retained_cve, str)
            ):
                raise HumanReviewError(
                    f"Retained vul metadata for {logical_task_id} is invalid."
                )
            descriptions.add(description)
            cwe_values.add(tuple(sorted(set(cwes))))
            retained_cves.add(retained_cve)
        if len(descriptions) != 1 or len(cwe_values) != 1 or retained_cves != {cve_id}:
            raise HumanReviewError(
                f"Retained vul metadata differs within logical task {logical_task_id}."
            )
        context = {
            "logical_task_id": logical_task_id,
            "cve_id": cve_id,
            "description": next(iter(descriptions)),
            "cwe_id": list(next(iter(cwe_values))),
            "path": {"old_path": old_path, "new_path": new_path},
            "retained_vul_candidates": [
                _retained_candidate_summary(
                    source_id=source_id,
                    associations=associations,
                )
                for source_id, associations in sorted(retained.items())
            ],
        }
        existing = contexts.setdefault(key, context)
        if existing != context:
            raise HumanReviewError(
                f"Duplicate nonvul context differs for logical task {logical_task_id}."
            )
    return [
        contexts[key]
        for key in sorted(
            contexts,
            key=lambda value: tuple(item or "" for item in value),
        )
    ]


def _build_queue_rows(
    *,
    selected: Sequence[dict[str, Any]],
    reasons: Mapping[str, Sequence[str]],
    records_by_source: Mapping[str, Mapping[str, Any]],
    provenance_by_source: Mapping[str, Mapping[str, Any]],
    samples_by_source: Mapping[str, Mapping[str, Any]],
    retained_vul_index: Mapping[
        tuple[str, str | None, str | None],
        Mapping[str, Sequence[Mapping[str, Any]]],
    ],
) -> list[dict[str, Any]]:
    ordered = sorted(
        selected,
        key=lambda item: (
            item["kind"] != "vul",
            item["selection_hash"],
            item["source_id"],
        ),
    )
    rows: list[dict[str, Any]] = []
    for queue_index, item in enumerate(ordered):
        source_id = item["source_id"]
        record = records_by_source[source_id]
        sample = samples_by_source.get(source_id)
        risks = list(item["risks"])
        rows.append(
            {
                "schema_version": HUMAN_REVIEW_QUEUE_SCHEMA_VERSION,
                "queue_index": queue_index,
                "record_id": record["id"],
                "source_id": source_id,
                "candidate_kind": item["kind"],
                "label": record["label"],
                "record": dict(record),
                "provenance": _compact_provenance(provenance_by_source[source_id]),
                "same_file_retained_vul_context": (
                    []
                    if item["kind"] == "vul"
                    else _same_file_retained_vul_context(
                        nonvul_source_id=source_id,
                        nonvul_sidecar=provenance_by_source[source_id],
                        retained_index=retained_vul_index,
                    )
                ),
                "risk_reasons": risks,
                "audit_inclusion_reasons": (
                    [] if sample is None else list(sample["inclusion_reasons"])
                ),
                "queue_inclusion_reasons": list(reasons[source_id]),
                "selection_score_sha256": item["selection_hash"],
                "assigned_batch": int(item["selection_hash"][:8], 16) % 3,
                "enhanced_review": bool(risks),
            }
        )
    return rows


def _verdict_template(queue: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "schema_version": HUMAN_REVIEW_VERDICT_SCHEMA_VERSION,
            "queue_index": row["queue_index"],
            "record_id": row["record_id"],
            "source_id": row["source_id"],
            "assigned_batch": row["assigned_batch"],
            "enhanced_review": row["enhanced_review"],
            "reviewer_id": "",
            "verdict": "",
            "notes": "",
        }
        for row in queue
    ]


def build_human_review_queue(
    *,
    data_root: Path,
    run_id: str,
    audit_dir: Path,
    output_dir: Path,
    vul_target: int = DEFAULT_VUL_TARGET,
    nonvul_target: int = DEFAULT_NONVUL_TARGET,
) -> dict[str, Any]:
    """Create an immutable, deterministic stratified human-review queue."""

    data_root = Path(data_root)
    audit_dir = Path(audit_dir)
    output_dir = Path(output_dir)
    if not data_root.is_absolute() or not audit_dir.is_absolute() or not output_dir.is_absolute():
        raise HumanReviewError("data_root, audit_dir and output_dir must be absolute.")
    if RUN_ID_PATTERN.fullmatch(run_id) is None:
        raise HumanReviewError(f"Invalid candidate run id: {run_id!r}.")
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Human-review output already exists: {output_dir}.")
    paths = _canonical_candidate_paths(data_root, run_id)
    if output_dir == paths["root"] or paths["root"] in output_dir.parents:
        raise HumanReviewError("Human-review outputs must not modify the candidate run.")
    if output_dir == audit_dir or audit_dir in output_dir.parents:
        raise HumanReviewError("Human-review outputs must not modify the audit directory.")

    _candidate_summary, records, provenance = _validate_candidate_summary(
        run_id=run_id, paths=paths
    )
    records_by_source, provenance_by_source = _validate_record_provenance_alignment(
        records, provenance
    )
    _audit_summary, samples_by_source, automatic_by_source = _validate_audit(
        audit_dir=audit_dir,
        run_id=run_id,
        candidate_paths=paths,
        records_by_source=records_by_source,
        provenance_by_source=provenance_by_source,
    )
    input_guard = {
        "candidate_summary_sha256": _sha256_file(
            paths["summary"], "candidate summary"
        ),
        "records_jsonl_sha256": _sha256_file(
            paths["records_jsonl"], "candidate records"
        ),
        "provenance_jsonl_sha256": _sha256_file(
            paths["provenance_jsonl"], "candidate provenance"
        ),
        "audit_summary_sha256": _sha256_file(
            audit_dir / "audit_summary.json", "candidate audit summary"
        ),
        "sample_manifest_sha256": _sha256_file(
            audit_dir / "sample_manifest.jsonl", "candidate audit sample manifest"
        ),
        "automatic_review_sha256": _sha256_file(
            audit_dir / "automatic_review.jsonl", "candidate automatic review"
        ),
    }
    descriptors = [
        _candidate_descriptor(record, provenance_by_source[source_id], automatic_by_source[source_id])
        for source_id, record in records_by_source.items()
    ]
    vul, vul_reasons = _select_kind(descriptors, target=vul_target, kind="vul")
    nonvul, nonvul_reasons = _select_kind(
        descriptors, target=nonvul_target, kind="nonvul"
    )
    inclusion_reasons = {**vul_reasons, **nonvul_reasons}
    retained_index = _retained_vul_index(
        records_by_source=records_by_source,
        provenance_by_source=provenance_by_source,
    )
    queue = _build_queue_rows(
        selected=[*vul, *nonvul],
        reasons=inclusion_reasons,
        records_by_source=records_by_source,
        provenance_by_source=provenance_by_source,
        samples_by_source=samples_by_source,
        retained_vul_index=retained_index,
    )
    template = _verdict_template(queue)
    all_mandatory = {
        item["source_id"]
        for item in descriptors
        if set(item["risks"]) & _MANDATORY_RISKS
    }
    if not all_mandatory <= {row["source_id"] for row in queue}:
        raise HumanReviewError("Human-review selection omitted a mandatory risk row.")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.parent / f".{output_dir.name}.staging.{uuid.uuid4().hex}"
    staging.mkdir(parents=False, exist_ok=False)
    try:
        queue_path = staging / "review_queue.jsonl"
        template_path = staging / "verdict_template.jsonl"
        atomic_write_jsonl(queue_path, queue)
        atomic_write_jsonl(template_path, template)
        kind_counts = Counter(row["candidate_kind"] for row in queue)
        risk_counts = Counter(
            risk for row in queue for risk in row["risk_reasons"]
        )
        tier_counts = Counter(_risk_tier(row["risk_reasons"]) for row in queue)
        population_tier_counts = Counter(item["risk_tier"] for item in descriptors)
        cwe_counts = Counter(
            "+".join(sorted(set(row["record"]["cwe_id"])))
            if row["record"]["cwe_id"]
            else "NO_CWE"
            for row in queue
        )
        size_counts = Counter(
            _size_bucket(row["provenance"]["token_count"]) for row in queue
        )
        batch_counts = Counter(row["assigned_batch"] for row in queue)
        population_counts = Counter(item["kind"] for item in descriptors)
        now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        summary = {
            "schema_version": HUMAN_REVIEW_SUMMARY_SCHEMA_VERSION,
            "status": "ready_for_human_review",
            "run_id": run_id,
            "created_at": now,
            "selection_seed": SELECTION_SEED,
            "implementation_sha256": _sha256_file(
                Path(__file__), "human-review queue implementation"
            ),
            "input": {
                "candidate_summary": str(paths["summary"]),
                "candidate_summary_sha256": input_guard[
                    "candidate_summary_sha256"
                ],
                "records_jsonl": str(paths["records_jsonl"]),
                "records_jsonl_sha256": input_guard["records_jsonl_sha256"],
                "provenance_jsonl": str(paths["provenance_jsonl"]),
                "provenance_jsonl_sha256": input_guard[
                    "provenance_jsonl_sha256"
                ],
                "audit_summary": str(audit_dir / "audit_summary.json"),
                "audit_summary_sha256": input_guard["audit_summary_sha256"],
                "sample_manifest": str(audit_dir / "sample_manifest.jsonl"),
                "sample_manifest_sha256": input_guard[
                    "sample_manifest_sha256"
                ],
                "automatic_review": str(audit_dir / "automatic_review.jsonl"),
                "automatic_review_sha256": input_guard[
                    "automatic_review_sha256"
                ],
            },
            "selection": {
                "target": {"vul": vul_target, "nonvul": nonvul_target},
                "population": dict(sorted(population_counts.items())),
                "selected": dict(sorted(kind_counts.items())),
                "samples": len(queue),
                "mandatory_risk_population": len(all_mandatory),
                "mandatory_risk_selected": sum(
                    bool(set(row["risk_reasons"]) & _MANDATORY_RISKS)
                    for row in queue
                ),
                "enhanced_review": sum(
                    row["enhanced_review"] for row in queue
                ),
                "enhanced_review_rule": (
                    "risk_reasons_nonempty_requires_one_deeper_review"
                ),
                "population_risk_tier": dict(
                    sorted(population_tier_counts.items())
                ),
                "selected_risk_tier": dict(sorted(tier_counts.items())),
                "risk_reason": dict(sorted(risk_counts.items())),
                "cwe_bucket": dict(sorted(cwe_counts.items())),
                "size_bucket": dict(sorted(size_counts.items())),
                "assigned_batch": {
                    str(key): value for key, value in sorted(batch_counts.items())
                },
                "projects": len({row["record"]["project"] for row in queue}),
                "vul_repair_clusters": len(
                    {
                        row["provenance"]["repair_cluster_id"]
                        for row in queue
                        if row["candidate_kind"] == "vul"
                    }
                ),
                "nonvul_cves": len(
                    {
                        association["cve_id"]
                        for row in queue
                        if row["candidate_kind"] == "nonvul"
                        for association in row["provenance"]["associations"]
                    }
                ),
            },
            "outputs": {
                "root": str(output_dir),
                "review_queue": str(output_dir / queue_path.name),
                "review_queue_sha256": _sha256_file(queue_path, "review queue"),
                "verdict_template": str(output_dir / template_path.name),
                "verdict_template_sha256": _sha256_file(
                    template_path, "verdict template"
                ),
                "queue_summary": str(output_dir / "queue_summary.json"),
            },
        }
        atomic_write_json(staging / "queue_summary.json", summary)
        final_guard = {
            "candidate_summary_sha256": _sha256_file(
                paths["summary"], "candidate summary"
            ),
            "records_jsonl_sha256": _sha256_file(
                paths["records_jsonl"], "candidate records"
            ),
            "provenance_jsonl_sha256": _sha256_file(
                paths["provenance_jsonl"], "candidate provenance"
            ),
            "audit_summary_sha256": _sha256_file(
                audit_dir / "audit_summary.json", "candidate audit summary"
            ),
            "sample_manifest_sha256": _sha256_file(
                audit_dir / "sample_manifest.jsonl",
                "candidate audit sample manifest",
            ),
            "automatic_review_sha256": _sha256_file(
                audit_dir / "automatic_review.jsonl", "candidate automatic review"
            ),
        }
        if final_guard != input_guard:
            raise HumanReviewError(
                "Candidate or audit inputs changed while the review queue was built."
            )
        os.replace(staging, output_dir)
        return summary
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _validate_line_range_summary(value: Any, *, field: str) -> None:
    if not isinstance(value, list):
        raise HumanReviewError(f"{field} must be a list of compact line ranges.")
    previous_end = -1
    for index, line_range in enumerate(value):
        normalized = _source_range(line_range, field=f"{field}[{index}]")
        if normalized is None:  # pragma: no cover - _source_range receives an object
            raise AssertionError("A compact line range unexpectedly normalized to null.")
        if normalized["start_line"] <= previous_end + 1:
            raise HumanReviewError(f"{field} is not sorted and maximally compact.")
        previous_end = normalized["end_line"]


def _validate_same_file_context(
    *, row: Mapping[str, Any], field: str
) -> None:
    value = row.get("same_file_retained_vul_context")
    if not isinstance(value, list):
        raise HumanReviewError(f"{field} retained-vul context must be a list.")
    if row.get("candidate_kind") == "vul":
        if value:
            raise HumanReviewError(
                f"{field} vul row must not carry nonvul comparison context."
            )
        return
    if row.get("candidate_kind") != "nonvul" or not value:
        raise HumanReviewError(
            f"{field} nonvul row has no same-file retained-vul context."
        )
    provenance = _mapping(row.get("provenance"), f"{field}.provenance")
    associations = provenance.get("associations")
    if not isinstance(associations, list) or not associations:
        raise HumanReviewError(f"{field}.provenance has no associations.")
    expected_contexts: dict[tuple[str, str | None, str | None], str] = {}
    for index, association in enumerate(associations):
        if not isinstance(association, Mapping):
            raise HumanReviewError(
                f"{field}.provenance.associations[{index}] is invalid."
            )
        key = _source_file_key(
            association,
            field=f"{field}.provenance.associations[{index}]",
        )
        cve_id = association.get("cve_id")
        if not isinstance(cve_id, str) or not cve_id:
            raise HumanReviewError(
                f"{field}.provenance.associations[{index}].cve_id is invalid."
            )
        existing = expected_contexts.setdefault(key, cve_id)
        if existing != cve_id:
            raise HumanReviewError(f"{field} logical-task CVE identity differs.")

    actual_contexts: dict[tuple[str, str | None, str | None], str] = {}
    ordered_keys: list[tuple[str, str | None, str | None]] = []
    for context_index, context in enumerate(value):
        context_field = f"{field}.same_file_retained_vul_context[{context_index}]"
        if not isinstance(context, Mapping):
            raise HumanReviewError(f"{context_field} is not an object.")
        _exact_fields(
            context,
            {
                "logical_task_id",
                "cve_id",
                "description",
                "cwe_id",
                "path",
                "retained_vul_candidates",
            },
            context_field,
        )
        path = _mapping(context.get("path"), f"{context_field}.path")
        _exact_fields(path, {"old_path", "new_path"}, f"{context_field}.path")
        key = _source_file_key(
            {
                "logical_task_id": context.get("logical_task_id"),
                "old_path": path.get("old_path"),
                "new_path": path.get("new_path"),
            },
            field=context_field,
        )
        cve_id = context.get("cve_id")
        description = context.get("description")
        cwes = context.get("cwe_id")
        if (
            not isinstance(cve_id, str)
            or not cve_id
            or not isinstance(description, str)
            or not description.strip()
            or not isinstance(cwes, list)
            or any(not isinstance(cwe, str) or not cwe for cwe in cwes)
            or cwes != sorted(set(cwes))
            or key in actual_contexts
        ):
            raise HumanReviewError(f"{context_field} metadata is not canonical.")
        actual_contexts[key] = cve_id
        ordered_keys.append(key)
        candidates = context.get("retained_vul_candidates")
        if not isinstance(candidates, list) or not candidates:
            raise HumanReviewError(f"{context_field} has no retained vul candidate.")
        source_ids: list[str] = []
        for candidate_index, candidate in enumerate(candidates):
            candidate_field = (
                f"{context_field}.retained_vul_candidates[{candidate_index}]"
            )
            if not isinstance(candidate, Mapping):
                raise HumanReviewError(f"{candidate_field} is not an object.")
            _exact_fields(
                candidate,
                {
                    "source_id",
                    "changed_blocks",
                    "changed_symbols",
                    "changed_lines",
                },
                candidate_field,
            )
            source_id = candidate.get("source_id")
            blocks = candidate.get("changed_blocks")
            symbols = candidate.get("changed_symbols")
            lines = _mapping(
                candidate.get("changed_lines"), f"{candidate_field}.changed_lines"
            )
            if (
                not isinstance(source_id, str)
                or not source_id
                or not isinstance(blocks, list)
                or not blocks
                or not isinstance(symbols, list)
                or any(not isinstance(symbol, str) or not symbol for symbol in symbols)
                or symbols != sorted(set(symbols))
            ):
                raise HumanReviewError(f"{candidate_field} is not canonical.")
            source_ids.append(source_id)
            block_symbols: set[str] = set()
            block_hashes: list[str] = []
            for block_index, block in enumerate(blocks):
                block_field = f"{candidate_field}.changed_blocks[{block_index}]"
                if not isinstance(block, Mapping):
                    raise HumanReviewError(f"{block_field} is not an object.")
                _exact_fields(
                    block,
                    {"block_id", "kind", "symbol", "before_range", "after_range"},
                    block_field,
                )
                block_id = block.get("block_id")
                kind = block.get("kind")
                symbol = block.get("symbol")
                if (
                    not isinstance(block_id, str)
                    or not block_id
                    or not isinstance(kind, str)
                    or not kind
                    or (symbol is not None and (not isinstance(symbol, str) or not symbol))
                ):
                    raise HumanReviewError(f"{block_field} identity is invalid.")
                _source_range(block.get("before_range"), field=f"{block_field}.before_range")
                _source_range(block.get("after_range"), field=f"{block_field}.after_range")
                if symbol is not None:
                    block_symbols.add(symbol)
                block_hashes.append(_sha256_json(block))
            if len(block_hashes) != len(set(block_hashes)):
                raise HumanReviewError(f"{candidate_field} has duplicate changed blocks.")
            if symbols != sorted(block_symbols):
                raise HumanReviewError(
                    f"{candidate_field} changed symbols differ from changed blocks."
                )
            _exact_fields(
                lines,
                {"before_original", "after_original", "rendered"},
                f"{candidate_field}.changed_lines",
            )
            for name in ("before_original", "after_original", "rendered"):
                _validate_line_range_summary(
                    lines.get(name), field=f"{candidate_field}.changed_lines.{name}"
                )
        if source_ids != sorted(set(source_ids)):
            raise HumanReviewError(
                f"{context_field} retained vul source ids are not sorted/unique."
            )
    canonical_keys = sorted(
        ordered_keys,
        key=lambda key: tuple(item or "" for item in key),
    )
    if ordered_keys != canonical_keys or actual_contexts != expected_contexts:
        raise HumanReviewError(
            f"{field} retained-vul context does not cover each provenance logical task."
        )


def _validate_bound_queue_inputs(summary: Mapping[str, Any]) -> dict[str, str]:
    """Re-hash every canonical candidate/audit input bound into one queue."""

    inputs = _mapping(summary.get("input"), "human-review queue input")
    specifications = (
        ("candidate_summary", "candidate_summary_sha256", "candidate summary"),
        ("records_jsonl", "records_jsonl_sha256", "candidate records"),
        (
            "provenance_jsonl",
            "provenance_jsonl_sha256",
            "candidate provenance",
        ),
        ("audit_summary", "audit_summary_sha256", "candidate audit summary"),
        (
            "sample_manifest",
            "sample_manifest_sha256",
            "candidate audit sample manifest",
        ),
        (
            "automatic_review",
            "automatic_review_sha256",
            "candidate automatic review",
        ),
    )
    _exact_fields(
        inputs,
        {
            field
            for path_field, hash_field, _label in specifications
            for field in (path_field, hash_field)
        },
        "human-review queue input",
    )
    paths: dict[str, Path] = {}
    for path_field, _hash_field, _label in specifications:
        raw_path = inputs.get(path_field)
        if not isinstance(raw_path, str) or not raw_path:
            raise HumanReviewError(
                f"Human-review queue input path is invalid: {path_field}."
            )
        path = Path(raw_path)
        if not path.is_absolute():
            raise HumanReviewError(
                f"Human-review queue input path is not absolute: {path_field}."
            )
        paths[path_field] = path
    candidate_root = paths["candidate_summary"].parent
    audit_root = paths["audit_summary"].parent
    expected_paths = {
        "candidate_summary": candidate_root / "summary.json",
        "records_jsonl": candidate_root / "records.jsonl",
        "provenance_jsonl": candidate_root / "provenance.jsonl",
        "audit_summary": audit_root / "audit_summary.json",
        "sample_manifest": audit_root / "sample_manifest.jsonl",
        "automatic_review": audit_root / "automatic_review.jsonl",
    }
    if paths != expected_paths:
        raise HumanReviewError(
            "Human-review queue input paths are not canonical candidate/audit files."
        )

    guard: dict[str, str] = {}
    for path_field, hash_field, label in specifications:
        expected = _sha(inputs.get(hash_field), f"human-review queue input.{hash_field}")
        actual = _sha256_file(paths[path_field], label)
        if actual != expected:
            raise HumanReviewError(
                f"Human-review queue input hash differs: {path_field}."
            )
        guard[hash_field] = actual
    return guard


def _load_closed_queue(
    queue_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    summary_path = queue_dir / "queue_summary.json"
    queue_path = queue_dir / "review_queue.jsonl"
    template_path = queue_dir / "verdict_template.jsonl"
    summary = _json_object(summary_path, "human-review queue summary")
    if (
        summary.get("schema_version") != HUMAN_REVIEW_SUMMARY_SCHEMA_VERSION
        or summary.get("status") != "ready_for_human_review"
        or summary.get("implementation_sha256")
        != _sha256_file(Path(__file__), "human-review queue implementation")
    ):
        raise HumanReviewError("Human-review queue summary is not supported.")
    input_guard = _validate_bound_queue_inputs(summary)
    outputs = _mapping(summary.get("outputs"), "human-review queue outputs")
    if (
        Path(str(outputs.get("root"))) != queue_dir
        or Path(str(outputs.get("queue_summary"))) != summary_path
        or Path(str(outputs.get("review_queue"))) != queue_path
        or Path(str(outputs.get("verdict_template"))) != template_path
        or _sha256_file(queue_path, "human-review queue")
        != _sha(outputs.get("review_queue_sha256"), "review_queue_sha256")
        or _sha256_file(template_path, "human-review verdict template")
        != _sha(outputs.get("verdict_template_sha256"), "verdict_template_sha256")
    ):
        raise HumanReviewError("Human-review queue output binding differs.")
    queue = _jsonl(queue_path, "human-review queue")
    selection = _mapping(summary.get("selection"), "human-review selection")
    if (
        selection.get("samples") != len(queue)
        or selection.get("enhanced_review")
        != sum(row.get("enhanced_review") is True for row in queue)
        or selection.get("enhanced_review_rule")
        != "risk_reasons_nonempty_requires_one_deeper_review"
    ):
        raise HumanReviewError("Human-review queue count does not close.")
    expected_fields = {
        "schema_version",
        "queue_index",
        "record_id",
        "source_id",
        "candidate_kind",
        "label",
        "record",
        "provenance",
        "same_file_retained_vul_context",
        "risk_reasons",
        "audit_inclusion_reasons",
        "queue_inclusion_reasons",
        "selection_score_sha256",
        "assigned_batch",
        "enhanced_review",
    }
    seen: set[str] = set()
    for index, row in enumerate(queue):
        _exact_fields(row, expected_fields, f"human-review queue row {index}")
        source_id = row.get("source_id")
        record = row.get("record")
        provenance = row.get("provenance")
        risks = row.get("risk_reasons")
        selection_score = row.get("selection_score_sha256")
        if (
            row.get("schema_version") != HUMAN_REVIEW_QUEUE_SCHEMA_VERSION
            or row.get("queue_index") != index
            or not isinstance(source_id, str)
            or source_id in seen
            or row.get("candidate_kind") not in {"vul", "nonvul"}
            or type(row.get("label")) is not bool
            or row["label"] is not (row["candidate_kind"] == "vul")
            or not isinstance(selection_score, str)
            or SHA256_PATTERN.fullmatch(selection_score) is None
            or row.get("assigned_batch")
            != int(selection_score[:8], 16) % 3
            or type(row.get("enhanced_review")) is not bool
            or not isinstance(risks, list)
            or any(not isinstance(risk, str) or not risk for risk in risks)
            or risks != sorted(set(risks))
            or row["enhanced_review"] is not bool(risks)
            or not isinstance(record, Mapping)
            or record.get("source_id") != source_id
            or record.get("id") != row.get("record_id")
            or record.get("label") is not row.get("label")
            or not isinstance(provenance, Mapping)
            or provenance.get("source_id") != source_id
            or provenance.get("candidate_kind") != row.get("candidate_kind")
        ):
            raise HumanReviewError("Human-review queue rows are not canonical.")
        _validate_same_file_context(row=row, field=f"human-review queue row {index}")
        seen.add(source_id)
    template = _jsonl(template_path, "human-review verdict template")
    if template != _verdict_template(queue):
        raise HumanReviewError(
            "Human-review verdict template does not bind the canonical queue."
        )
    return summary, queue, input_guard


def validate_human_review_verdicts(
    *,
    queue_dir: Path,
    verdicts_path: Path,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Validate one consolidated verdict per queued row and close the gate."""

    queue_dir = Path(queue_dir)
    verdicts_path = Path(verdicts_path)
    output_path = None if output_path is None else Path(output_path)
    if not queue_dir.is_absolute() or not verdicts_path.is_absolute():
        raise HumanReviewError("queue_dir and verdicts_path must be absolute.")
    if output_path is not None:
        if not output_path.is_absolute():
            raise HumanReviewError("output_path must be absolute.")
        if output_path.exists() or output_path.is_symlink():
            raise FileExistsError(
                f"Human-review validation output already exists: {output_path}."
            )
    summary, queue, input_guard = _load_closed_queue(queue_dir)
    verdicts_guard = _sha256_file(verdicts_path, "human-review verdicts")
    verdicts = _jsonl(verdicts_path, "human-review verdicts")
    if len(verdicts) != len(queue):
        raise HumanReviewError("Human-review verdict count differs from queue count.")
    expected_fields = {
        "schema_version",
        "queue_index",
        "record_id",
        "source_id",
        "assigned_batch",
        "enhanced_review",
        "reviewer_id",
        "verdict",
        "notes",
    }
    queue_by_source = {row["source_id"]: row for row in queue}
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    for row in verdicts:
        _exact_fields(row, expected_fields, "human-review verdict")
        source_id = row["source_id"]
        expected = queue_by_source.get(source_id)
        if expected is None or source_id in seen:
            raise HumanReviewError("Human-review verdict source ids are not one-to-one.")
        if (
            row["schema_version"] != HUMAN_REVIEW_VERDICT_SCHEMA_VERSION
            or row["queue_index"] != expected["queue_index"]
            or row["record_id"] != expected["record_id"]
            or row["assigned_batch"] != expected["assigned_batch"]
            or row["enhanced_review"] is not expected["enhanced_review"]
        ):
            raise HumanReviewError(f"Verdict identity differs for {source_id}.")
        verdict = row["verdict"]
        if verdict not in VALID_VERDICTS:
            raise HumanReviewError(
                f"Verdict for {source_id} must be PASS, LOOSE, or SERIOUS."
            )
        if not isinstance(row["reviewer_id"], str) or not row["reviewer_id"].strip():
            raise HumanReviewError(f"Verdict for {source_id} has no reviewer_id.")
        if not isinstance(row["notes"], str):
            raise HumanReviewError(f"Verdict notes for {source_id} must be text.")
        if verdict in {"LOOSE", "SERIOUS"} and not row["notes"].strip():
            raise HumanReviewError(
                f"{verdict} verdict for {source_id} requires explanatory notes."
            )
        seen.add(source_id)
        counts[verdict] += 1
    if seen != set(queue_by_source):
        raise HumanReviewError("Human-review verdicts do not cover the entire queue.")
    status = "passed" if counts["SERIOUS"] == 0 else "failed"
    if _validate_bound_queue_inputs(summary) != input_guard:
        raise HumanReviewError(
            "Canonical candidate/audit inputs changed during verdict validation."
        )
    if _sha256_file(verdicts_path, "human-review verdicts") != verdicts_guard:
        raise HumanReviewError("Human-review verdicts changed during validation.")
    result = {
        "schema_version": HUMAN_REVIEW_RESULT_SCHEMA_VERSION,
        "status": status,
        "run_id": summary["run_id"],
        "queue_summary_sha256": _sha256_file(
            queue_dir / "queue_summary.json", "human-review queue summary"
        ),
        "verdicts_sha256": verdicts_guard,
        "reviewed": len(verdicts),
        "verdict": {name: counts[name] for name in sorted(VALID_VERDICTS)},
        "gate": "SERIOUS must equal zero",
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        staging = output_path.parent / (
            f".{output_path.name}.staging.{uuid.uuid4().hex}"
        )
        try:
            atomic_write_json(staging, result)
            if _validate_bound_queue_inputs(summary) != input_guard:
                raise HumanReviewError(
                    "Canonical candidate/audit inputs changed before verdict result "
                    "publication."
                )
            if _sha256_file(verdicts_path, "human-review verdicts") != verdicts_guard:
                raise HumanReviewError(
                    "Human-review verdicts changed before result publication."
                )
            try:
                os.link(staging, output_path)
            except FileExistsError as exc:
                raise FileExistsError(
                    "Human-review validation output appeared during publication: "
                    f"{output_path}."
                ) from exc
        finally:
            if staging.exists():
                staging.unlink()
    return result


__all__ = [
    "DEFAULT_NONVUL_TARGET",
    "DEFAULT_VUL_TARGET",
    "HUMAN_REVIEW_QUEUE_SCHEMA_VERSION",
    "HUMAN_REVIEW_RESULT_SCHEMA_VERSION",
    "HUMAN_REVIEW_SUMMARY_SCHEMA_VERSION",
    "HUMAN_REVIEW_VERDICT_SCHEMA_VERSION",
    "HumanReviewError",
    "SELECTION_SEED",
    "VALID_VERDICTS",
    "build_human_review_queue",
    "validate_human_review_verdicts",
]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diagvul collect review",
        description="Build and close a deterministic candidate human-review queue."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="Build the formal 500/500 queue.")
    build.add_argument("--data-root", required=True, type=Path)
    build.add_argument("--run-id", required=True)
    build.add_argument("--audit-dir", required=True, type=Path)
    build.add_argument("--output-dir", required=True, type=Path)

    validate = subparsers.add_parser(
        "validate", help="Validate completed verdicts and evaluate the SERIOUS gate."
    )
    validate.add_argument("--queue-dir", required=True, type=Path)
    validate.add_argument("--verdicts", required=True, type=Path)
    validate.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "build":
            result = build_human_review_queue(
                data_root=args.data_root.resolve(),
                run_id=args.run_id,
                audit_dir=args.audit_dir.resolve(),
                output_dir=args.output_dir.resolve(),
            )
            selected = result["selection"]["selected"]
            print(
                "candidate human-review queue ready: "
                f"{selected.get('vul', 0):,} vul, "
                f"{selected.get('nonvul', 0):,} nonvul; "
                f"{result['selection']['enhanced_review']:,} risk-routed rows "
                "require enhanced review.",
                flush=True,
            )
            return 0
        result = validate_human_review_verdicts(
            queue_dir=args.queue_dir.resolve(),
            verdicts_path=args.verdicts.resolve(),
            output_path=args.output.resolve(),
        )
    except (HumanReviewError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"candidate human review failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    return 0 if result["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
