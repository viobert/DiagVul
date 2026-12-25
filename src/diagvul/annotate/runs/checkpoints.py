"""Validate, resume and consolidate the paired artifacts of annotation shards.

Run scheduling owns when a shard executes. This module owns which persisted
records can be reused and how those records follow the immutable manifest.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from diagvul.annotate.result_protocol import count_result_outcomes, valid_result_record
from diagvul.annotate.runs.artifact_io import (
    read_json_object,
    read_jsonl_objects,
    write_json,
    write_jsonl,
)
from diagvul.annotate.runs.exports import (
    build_failed_annotated_dataset_record,
    normalize_annotated_dataset_record,
    prepare_annotated_dataset_export_records,
)


ANNOTATE_DATASET_RECORDS_FILENAME = "dataset_records.jsonl"
PARTIAL_SHARD_STATE_FILENAME = "partial_state.json"
PARTIAL_SHARD_STATE_SCHEMA_VERSION = "flow4.annotation_partial_shard_state.v1"
ShardRecordKind = Literal["results", "dataset"]


def available_shard_records(
    *,
    path: Path,
    expected_sample_ids: list[str],
    kind: ShardRecordKind,
) -> list[dict[str, Any]]:
    """Read an optional partial checkpoint, rejecting corrupt or foreign records."""
    if kind not in {"results", "dataset"}:
        raise ValueError(f"Unsupported shard record kind: {kind!r}")
    if not path.exists():
        return []
    records = read_jsonl_objects(path)
    if kind == "results" and any(not valid_result_record(record) for record in records):
        raise ValueError(f"{path} contains an invalid annotation result record.")
    description = "annotation result" if kind == "results" else "annotated dataset record"
    record_ids = [str(record.get("id")) for record in records]
    if len(set(record_ids)) != len(record_ids):
        raise ValueError(f"{path} contains duplicate {description} ids.")
    unexpected_ids = sorted(set(record_ids) - set(expected_sample_ids))
    if unexpected_ids:
        plural = "results" if kind == "results" else "annotated dataset records"
        raise ValueError(
            f"{path} contains {plural} outside the shard manifest: {unexpected_ids[:20]}"
        )
    return records


def complete_shard_records(
    *,
    path: Path,
    expected_sample_ids: list[str],
    kind: ShardRecordKind,
) -> list[dict[str, Any]] | None:
    """Probe completeness; partial recovery still performs the strict read above."""
    if not path.exists():
        return None
    try:
        records = available_shard_records(
            path=path, expected_sample_ids=expected_sample_ids, kind=kind,
        )
    except (OSError, ValueError):
        return None
    if len(records) != len(expected_sample_ids):
        return None
    return records


def _sample_ids_fingerprint(sample_ids: list[str]) -> str:
    payload = json.dumps(
        sample_ids,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def partial_shard_contract(
    *,
    run_id: str,
    shard_id: int,
    workflow_mode: str,
    run_config: dict[str, Any],
    expected_sample_ids: list[str],
) -> dict[str, Any]:
    return {
        "schema_version": PARTIAL_SHARD_STATE_SCHEMA_VERSION,
        "run_id": run_id,
        "shard_id": shard_id,
        "workflow_mode": workflow_mode,
        "config_fingerprint": run_config.get("config_fingerprint"),
        "annotation_contract_fingerprint": run_config.get(
            "annotation_contract_fingerprint"
        ),
        "cwe_artifact_fingerprint": run_config.get("cwe_artifact_fingerprint"),
        "sample_ids_fingerprint": _sample_ids_fingerprint(expected_sample_ids),
        "sample_count": len(expected_sample_ids),
    }


def partial_shard_resume_records(
    *,
    result_jsonl: Path,
    dataset_records_jsonl: Path,
    partial_state_path: Path,
    rows: list[dict[str, Any]],
    expected_sample_ids: list[str],
    expected_contract: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    result_records = available_shard_records(
        kind="results", path=result_jsonl, expected_sample_ids=expected_sample_ids,
    )
    dataset_records = available_shard_records(
        kind="dataset", path=dataset_records_jsonl, expected_sample_ids=expected_sample_ids,
    )
    if partial_state_path.exists():
        actual_contract = read_json_object(partial_state_path)
        mismatches = {
            key: {"expected": value, "actual": actual_contract.get(key)}
            for key, value in expected_contract.items()
            if actual_contract.get(key) != value
        }
        if mismatches:
            raise ValueError(
                "Partial-shard contract mismatch; refusing to mix annotation outputs: "
                f"{mismatches}"
            )
    elif result_records or dataset_records:
        raise ValueError(
            "Cannot reuse partial shard without a matching partial-state contract: "
            f"{partial_state_path}. Audit or remove the partial shard before resume."
        )
    else:
        write_json(
            partial_state_path,
            {
                **expected_contract,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            },
        )
    if dataset_records and not result_records:
        raise ValueError(
            "Partial shard has dataset records without annotation results; "
            f"audit the checkpoint before resume: {dataset_records_jsonl}."
        )

    results_by_id = {str(record.get("id")): record for record in result_records}
    datasets_by_id = {str(record.get("id")): record for record in dataset_records}
    rows_by_id = {str(row.get("id")): row for row in rows}
    reusable_results: list[dict[str, Any]] = []
    reusable_datasets: list[dict[str, Any]] = []
    for sample_id in expected_sample_ids:
        result_record = results_by_id.get(sample_id)
        if not result_record or result_record.get("execution") != "completed":
            continue
        decision = str(result_record.get("decision") or "")
        if decision == "review":
            continue
        dataset_record = datasets_by_id.get(sample_id)
        if (
            dataset_record is None
            and decision in {"rejected", "excluded"}
            and result_record.get("stop_node") == "vul_assessment_gate"
        ):
            dataset_record = build_failed_annotated_dataset_record(
                sample=rows_by_id[sample_id],
                error={},
            )
        if dataset_record is None:
            continue
        normalized_dataset = normalize_annotated_dataset_record(dataset_record)
        prepare_annotated_dataset_export_records(
            [normalized_dataset],
            policy="all-status",
            result_records=[result_record],
        )
        reusable_results.append(result_record)
        reusable_datasets.append(normalized_dataset)
    return reusable_results, reusable_datasets


def _collect_shard_records(
    *,
    manifest: list[dict[str, Any]],
    shards: list[tuple[int, list[dict[str, Any]]]],
    run_dir: Path,
    shard_states: list[dict[str, Any]] | None,
    allow_partial: bool,
    kind: ShardRecordKind,
) -> tuple[list[dict[str, Any]], int]:
    filename = "results.jsonl" if kind == "results" else ANNOTATE_DATASET_RECORDS_FILENAME
    description = "result" if kind == "results" else "dataset record"
    complete_description = "result JSONL" if kind == "results" else "dataset records JSONL"
    records_by_sample_id: dict[str, dict[str, Any]] = {}
    shard_state_by_id = {
        int(state["shard_id"]): state
        for state in shard_states or []
        if isinstance(state, dict) and "shard_id" in state
    }
    for shard_id, items in shards:
        path = run_dir / "shards" / f"shard_{shard_id:05d}" / filename
        expected_sample_ids = [str(item["sample_id"]) for item in items]
        shard_state = shard_state_by_id.get(shard_id)
        shard_status = str((shard_state or {}).get("status") or "")
        partial = allow_partial and shard_status not in {"completed", "skipped_complete"}
        reader = available_shard_records if partial else complete_shard_records
        records = reader(path=path, expected_sample_ids=expected_sample_ids, kind=kind)
        if records is None:
            if allow_partial and shard_state is None:
                continue
            raise ValueError(f"Shard {shard_id} does not have a complete {complete_description}.")
        for record in records:
            sample_id = str(record.get("id"))
            if sample_id in records_by_sample_id:
                raise ValueError(f"Duplicate {description} for sample_id={sample_id}.")
            records_by_sample_id[sample_id] = record

    ordered_records: list[dict[str, Any]] = []
    missing_count = 0
    for item in manifest:
        sample_id = str(item["sample_id"])
        if sample_id not in records_by_sample_id:
            if allow_partial:
                missing_count += 1
                continue
            raise ValueError(f"Missing {description} for sample_id={sample_id}.")
        ordered_records.append(records_by_sample_id[sample_id])
    return ordered_records, missing_count


def merge_shard_outputs(
    *,
    manifest: list[dict[str, Any]],
    shards: list[tuple[int, list[dict[str, Any]]]],
    run_dir: Path,
    shard_states: list[dict[str, Any]] | None = None,
    allow_partial: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate both artifact streams before writing their run-level projections."""
    results, missing_results = _collect_shard_records(
        manifest=manifest, shards=shards, run_dir=run_dir,
        shard_states=shard_states, allow_partial=allow_partial, kind="results",
    )
    dataset_records, missing_datasets = _collect_shard_records(
        manifest=manifest, shards=shards, run_dir=run_dir,
        shard_states=shard_states, allow_partial=allow_partial, kind="dataset",
    )
    result_path = run_dir / "all_results.jsonl"
    dataset_path = run_dir / ANNOTATE_DATASET_RECORDS_FILENAME
    decision_counts, outcome_counts = count_result_outcomes(results)
    write_jsonl(result_path, results)
    write_jsonl(dataset_path, dataset_records)
    return (
        {
            "all_results": result_path,
            "result_count": len(results),
            "decision_counts": decision_counts,
            "outcome_counts": outcome_counts,
            "review_count": sum(record.get("decision") == "review" for record in results),
            "failed_count": sum(record.get("execution") == "error" for record in results),
            "missing_count": missing_results,
            "records": results,
        },
        {
            "dataset_records_jsonl": dataset_path,
            "record_count": len(dataset_records),
            "missing_count": missing_datasets,
            "records": dataset_records,
        },
    )
