from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterator

from datasets import load_from_disk

from diagvul.annotate.result_protocol import count_result_outcomes, valid_result_record
from diagvul.annotate.runs.artifact_io import (
    json_default as _json_default,
    read_json_object as _read_json,
    read_jsonl_objects as _read_jsonl,
    write_csv as _write_csv,
    write_json as _write_json,
    write_jsonl as _write_jsonl,
)
from diagvul.annotate.runs.exports import normalize_annotated_dataset_record
from diagvul.annotate.runs.stats import build_annotation_run_stats
from diagvul.annotate.runs.logging import classify_error
from diagvul.annotate.runs.tables import (
    cwe_timing_csv_rows, error_summary_csv_rows, timing_csv_rows,
)
from diagvul.manual_quality_filter.registry import load_low_quality_samples


ANNOTATION_RUN_MERGE_POLICIES = {"error-recovery"}
MERGED_RUN_SCHEMA_VERSION = "flow4.annotation_merged_run_state.v3"
MERGE_MANIFEST_SCHEMA_VERSION = "flow4.annotation_run_merge_manifest_item.v1"


@dataclass(frozen=True)
class RunBundle:
    run_dir: Path
    state: dict[str, Any]
    manifest: list[dict[str, Any]]
    manifest_by_id: dict[str, dict[str, Any]]
    results_by_id: dict[str, dict[str, Any]]
    dataset_records_by_id: dict[str, dict[str, Any]]
    input_rows_by_id: dict[str, dict[str, Any]]
    input_fingerprints: dict[str, str]
    review_rows_by_id: dict[str, dict[str, str]]
    error_rows_by_id: dict[str, dict[str, str]]

    @property
    def run_id(self) -> str:
        return str(self.state.get("run_id") or self.run_dir.name)


def _read_csv_by_sample(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Annotation run CSV is missing: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        sample_id = str(row.get("sample_id") or "")
        if not sample_id:
            raise ValueError(f"{path} contains a row without sample_id.")
        if sample_id in result:
            raise ValueError(f"{path} contains duplicate sample_id={sample_id!r}.")
        result[sample_id] = row
    return result


def _index_unique(
    rows: list[dict[str, Any]],
    *,
    id_field: str,
    path: Path,
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = str(row.get(id_field) or "")
        if not sample_id:
            raise ValueError(f"{path} contains a row without {id_field}.")
        if sample_id in indexed:
            raise ValueError(f"{path} contains duplicate {id_field}={sample_id!r}.")
        indexed[sample_id] = row
    return indexed


def _input_fingerprint(row: dict[str, Any]) -> str:
    encoded = json.dumps(
        row,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _validate_result_and_dataset_record(
    *,
    sample_id: str,
    result: dict[str, Any],
    dataset_record: dict[str, Any],
    run_dir: Path,
) -> None:
    execution = str(result.get("execution") or "")
    decision = str(result.get("decision") or "")
    stop_node = str(result.get("stop_node") or "")
    if not valid_result_record(result):
        raise ValueError(
            f"{run_dir}: sample {sample_id} violates the annotation result protocol: "
            f"execution={execution!r}, decision={result.get('decision')!r}, "
            f"stop_node={stop_node!r}."
        )
    info_vul = dataset_record.get("info_vul") or []
    info_nonvul = dataset_record.get("info_nonvul") or []
    fixed_code = str(dataset_record.get("fixed_code") or "")
    accepted = execution == "completed" and decision == "accepted"
    if not accepted and fixed_code.strip():
        raise ValueError(
            f"{run_dir}: sample {sample_id} has fixed_code without an accepted result."
        )
    if accepted and bool(dataset_record.get("label")):
        if not fixed_code.strip() or not info_vul or info_nonvul:
            raise ValueError(
                f"{run_dir}: accepted vulnerability sample {sample_id} has an "
                "incomplete or inconsistent dataset record."
            )
    if accepted and not bool(dataset_record.get("label")):
        if info_vul or not info_nonvul:
            raise ValueError(
                f"{run_dir}: accepted non-vulnerability sample {sample_id} has an "
                "incomplete or inconsistent dataset record."
            )


def _load_manifest_rows(
    *,
    run_dir: Path,
    state: dict[str, Any],
    manifest: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    dataset_path = Path(str(state.get("dataset") or ""))
    if not dataset_path.is_absolute():
        dataset_path = (run_dir / dataset_path).resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Cannot verify annotation input identity; dataset is missing: {dataset_path}"
        )
    dataset = load_from_disk(str(dataset_path))
    rows: dict[str, dict[str, Any]] = {}
    fingerprints: dict[str, str] = {}
    for item in manifest:
        sample_id = str(item["sample_id"])
        row_index = item.get("row_index")
        if not isinstance(row_index, int):
            raise ValueError(
                f"{run_dir}: manifest sample {sample_id} has invalid row_index={row_index!r}."
            )
        row = dict(dataset[row_index])
        if str(row.get("id")) != sample_id:
            raise ValueError(
                f"{run_dir}: dataset row_index={row_index} id mismatch: "
                f"manifest={sample_id!r}, dataset={row.get('id')!r}."
            )
        rows[sample_id] = row
        fingerprints[sample_id] = _input_fingerprint(row)
    return rows, fingerprints


def load_annotation_run_bundle(run_dir: Path) -> RunBundle:
    run_dir = Path(run_dir).resolve()
    state_path = run_dir / "run_state.json"
    if not state_path.is_file():
        raise FileNotFoundError(f"Annotation run_state.json is missing: {state_path}")
    state = _read_json(state_path)
    if state.get("status") != "completed":
        raise ValueError(
            f"Only completed annotation runs can be merged: {run_dir} "
            f"status={state.get('status')!r}."
        )
    manifest = list(state.get("manifest") or [])
    if not manifest:
        raise ValueError(f"Annotation run has no manifest: {state_path}")
    manifest_by_id = _index_unique(manifest, id_field="sample_id", path=state_path)
    all_results_path = run_dir / "all_results.jsonl"
    dataset_records_path = run_dir / "dataset_records.jsonl"
    if not all_results_path.is_file() or not dataset_records_path.is_file():
        raise FileNotFoundError(
            f"Annotation run is missing all_results.jsonl or dataset_records.jsonl: {run_dir}"
        )
    results_by_id = _index_unique(
        _read_jsonl(all_results_path),
        id_field="id",
        path=all_results_path,
    )
    dataset_records_by_id = _index_unique(
        _read_jsonl(dataset_records_path),
        id_field="id",
        path=dataset_records_path,
    )
    expected_ids = set(manifest_by_id)
    for label, actual in (
        ("all_results", set(results_by_id)),
        ("dataset_records", set(dataset_records_by_id)),
    ):
        if actual != expected_ids:
            raise ValueError(
                f"{run_dir}: {label} sample set mismatch: "
                f"missing={sorted(expected_ids - actual)}, extra={sorted(actual - expected_ids)}."
            )
    for sample_id in expected_ids:
        _validate_result_and_dataset_record(
            sample_id=sample_id,
            result=results_by_id[sample_id],
            dataset_record=dataset_records_by_id[sample_id],
            run_dir=run_dir,
        )
    input_rows_by_id, input_fingerprints = _load_manifest_rows(
        run_dir=run_dir,
        state=state,
        manifest=manifest,
    )
    return RunBundle(
        run_dir=run_dir,
        state=state,
        manifest=manifest,
        manifest_by_id=manifest_by_id,
        results_by_id=results_by_id,
        dataset_records_by_id=dataset_records_by_id,
        input_rows_by_id=input_rows_by_id,
        input_fingerprints=input_fingerprints,
        review_rows_by_id=_read_csv_by_sample(run_dir / "review.csv"),
        error_rows_by_id=_read_csv_by_sample(run_dir / "errors.csv"),
    )


def _validate_overlay_identity(base: RunBundle, overlay: RunBundle) -> None:
    extra_ids = sorted(set(overlay.manifest_by_id) - set(base.manifest_by_id))
    if extra_ids:
        raise ValueError(
            f"Overlay run {overlay.run_id} contains sample ids outside base manifest: {extra_ids}."
        )
    base_mode = str(base.state.get("workflow_mode") or "")
    overlay_mode = str(overlay.state.get("workflow_mode") or "")
    if overlay_mode != base_mode:
        raise ValueError(
            f"Overlay workflow_mode mismatch: base={base_mode!r}, "
            f"overlay={overlay_mode!r}."
        )
    base_contract = (base.state.get("run_config") or base.state).get(
        "annotation_contract_fingerprint"
    )
    overlay_contract = (overlay.state.get("run_config") or overlay.state).get(
        "annotation_contract_fingerprint"
    )
    if overlay_contract != base_contract:
        raise ValueError(
            "Overlay annotation contract fingerprint mismatch: "
            f"base={base_contract!r}, overlay={overlay_contract!r}."
        )
    for sample_id, item in overlay.manifest_by_id.items():
        base_item = base.manifest_by_id[sample_id]
        for field in ("source_id", "label", "split"):
            if item.get(field) != base_item.get(field):
                raise ValueError(
                    f"Overlay sample {sample_id} {field} mismatch: "
                    f"base={base_item.get(field)!r}, overlay={item.get(field)!r}."
                )
        if overlay.input_fingerprints[sample_id] != base.input_fingerprints[sample_id]:
            raise ValueError(
                f"Overlay sample {sample_id} input fingerprint mismatch: "
                f"base={base.input_fingerprints[sample_id]}, "
                f"overlay={overlay.input_fingerprints[sample_id]}."
            )


def _normalize_code(value: Any) -> str:
    return str(value or "").replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")


def _manual_exclusions(
    *,
    base: RunBundle,
    table_path: Path | None,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    if table_path is None:
        return {}, None
    table_path = Path(table_path).resolve()
    samples = load_low_quality_samples(table_path)
    exclusions: dict[str, dict[str, Any]] = {}
    for sample in samples:
        row = base.input_rows_by_id.get(sample.sample_id)
        if row is None:
            continue
        if str(row.get("source_id")) != sample.source_id:
            raise ValueError(
                f"Manual quality table source_id mismatch for sample {sample.sample_id}."
            )
        if bool(row.get("label")) != sample.label:
            raise ValueError(
                f"Manual quality table label mismatch for sample {sample.sample_id}."
            )
        if _normalize_code(row.get("code")) != _normalize_code(sample.code):
            raise ValueError(
                f"Manual quality table code mismatch for sample {sample.sample_id}."
            )
        exclusions[sample.sample_id] = {
            "decision": sample.decision,
            "decided_at": sample.decided_at,
            "note": sample.note,
        }
    digest = hashlib.sha256(table_path.read_bytes()).hexdigest()
    return exclusions, f"sha256:{digest}"


def _timing_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Flatten raw node metrics to the table aggregator's per-call input. Keep
    # merge's agent/model keys and round-total-before-average behavior unchanged.
    def timing_items() -> Iterator[dict[str, Any]]:
        for record in records:
            for metric in record.get("node_metrics") or []:
                if not isinstance(metric, dict) or not str(metric.get("agent") or ""):
                    continue
                usage = metric.get("token_usage") or {}
                transport = metric.get("transport_metrics") or {}
                yield {
                    "agent": metric["agent"],
                    "model": metric.get("model"),
                    "calls": 1,
                    "total_ms": metric.get("duration_ms"),
                    "model_calls": usage.get("model_calls"),
                    "physical_attempts": transport.get("physical_attempts"),
                    "transport_retries": transport.get("transport_retries"),
                    "transport_failed_attempts": transport.get("failed_attempts"),
                    "transport_retry_wait_ms": transport.get("retry_wait_ms"),
                    "usage_available_calls": usage.get("usage_available_calls"),
                    "usage_missing_calls": usage.get("usage_missing_calls"),
                    "input_tokens": usage.get("input_tokens"),
                    "output_tokens": usage.get("output_tokens"),
                    "total_tokens": usage.get("total_tokens"),
                }

    return timing_csv_rows([{"timing": timing_items()}])


def _cwe_timing_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Preserve the historical merge schema's literal stage names.
    return cwe_timing_csv_rows(records, strip_stage=False)


def _trace_path(bundle: RunBundle, sample_id: str) -> str | None:
    item = bundle.manifest_by_id[sample_id]
    configured = ((bundle.state.get("run_config") or {}).get("trace_output"))
    trace_root = Path(str(configured)) if configured else bundle.run_dir / "trace"
    if not trace_root.is_absolute():
        trace_root = (bundle.run_dir / trace_root).resolve()
    path = trace_root / f"shard_{int(item.get('shard_id') or 0):05d}" / f"sample_{sample_id}"
    return str(path) if path.exists() else None


def _select_results(
    *,
    base: RunBundle,
    overlays: list[RunBundle],
    allow_unrecovered_errors: bool,
) -> tuple[
    dict[str, RunBundle],
    dict[str, list[dict[str, Any]]],
]:
    selected = {sample_id: base for sample_id in base.manifest_by_id}
    attempts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for overlay in overlays:
        _validate_overlay_identity(base, overlay)
        for sample_id in overlay.manifest_by_id:
            base_result = base.results_by_id[sample_id]
            if base_result.get("execution") != "error":
                raise ValueError(
                    f"error-recovery overlay {overlay.run_id} targets non-error base "
                    f"sample {sample_id}; use a future explicit replacement policy instead."
                )
            candidate = overlay.results_by_id[sample_id]
            attempts[sample_id].append(
                {
                    "run_id": overlay.run_id,
                    "execution": candidate.get("execution"),
                    "decision": candidate.get("decision"),
                }
            )
            if candidate.get("execution") == "completed":
                selected[sample_id] = overlay
    unrecovered = sorted(
        sample_id
        for sample_id, bundle in selected.items()
        if bundle.results_by_id[sample_id].get("execution") == "error"
    )
    if unrecovered and not allow_unrecovered_errors:
        raise ValueError(
            f"error-recovery merge left base errors unrecovered: {unrecovered}."
        )
    return selected, attempts


def _replace_path_prefix(value: Any, *, old: Path, new: Path) -> Any:
    if isinstance(value, dict):
        return {key: _replace_path_prefix(item, old=old, new=new) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_path_prefix(item, old=old, new=new) for item in value]
    if isinstance(value, str) and value.startswith(str(old)):
        return str(new) + value[len(str(old)) :]
    return value


def merge_annotation_runs(
    *,
    base_run_dir: Path,
    overlay_run_dirs: list[Path],
    output_run_dir: Path,
    policy: str = "error-recovery",
    manual_quality_table: Path | None = Path("manual_quality_filter/low_quality_samples.yaml"),
    allow_unrecovered_errors: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    if policy not in ANNOTATION_RUN_MERGE_POLICIES:
        raise ValueError(
            f"Unsupported annotation run merge policy {policy!r}; "
            f"expected one of {sorted(ANNOTATION_RUN_MERGE_POLICIES)}."
        )
    if not overlay_run_dirs:
        raise ValueError("At least one overlay run is required.")
    output_run_dir = Path(output_run_dir).resolve()
    if output_run_dir.exists():
        raise ValueError(f"Merged run output already exists: {output_run_dir}")
    base = load_annotation_run_bundle(base_run_dir)
    overlays = [load_annotation_run_bundle(path) for path in overlay_run_dirs]
    selected, attempts = _select_results(
        base=base,
        overlays=overlays,
        allow_unrecovered_errors=allow_unrecovered_errors,
    )
    exclusions, manual_table_fingerprint = _manual_exclusions(
        base=base,
        table_path=manual_quality_table,
    )
    ordered_ids = [str(item["sample_id"]) for item in base.manifest]
    source_counts = Counter(selected[sample_id].run_id for sample_id in ordered_ids)
    results = [selected[sample_id].results_by_id[sample_id] for sample_id in ordered_ids]
    dataset_records = [
        normalize_annotated_dataset_record(
            selected[sample_id].dataset_records_by_id[sample_id]
        )
        for sample_id in ordered_ids
    ]
    failed_ids = [
        sample_id
        for sample_id in ordered_ids
        if selected[sample_id].results_by_id[sample_id].get("execution") == "error"
    ]
    decision_counts, outcome_counts = count_result_outcomes(results)
    public_summary = {
        "schema_version": MERGED_RUN_SCHEMA_VERSION,
        "ok": not failed_ids,
        "dry_run": dry_run,
        "run_id": output_run_dir.name,
        "run_kind": "merged",
        "policy": policy,
        "base_run_id": base.run_id,
        "overlay_run_ids": [bundle.run_id for bundle in overlays],
        "selected_samples": len(ordered_ids),
        "source_counts": dict(sorted(source_counts.items())),
        "replaced_samples": sum(selected[sample_id] is not base for sample_id in ordered_ids),
        "failed_count": len(failed_ids),
        "decision_counts": decision_counts,
        "outcome_counts": outcome_counts,
        "manual_quality_excluded_sample_ids": sorted(exclusions),
        "output_run_dir": str(output_run_dir),
    }
    if dry_run:
        return public_summary

    output_run_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_run_dir.name}.merge-",
            dir=output_run_dir.parent,
        )
    ).resolve()
    try:
        merge_manifest: list[dict[str, Any]] = []
        trace_index: list[dict[str, Any]] = []
        merged_manifest: list[dict[str, Any]] = []
        review_rows: list[dict[str, str]] = []
        error_rows: list[dict[str, str]] = []
        for item in base.manifest:
            sample_id = str(item["sample_id"])
            source = selected[sample_id]
            selected_result = source.results_by_id[sample_id]
            excluded = exclusions.get(sample_id)
            merged_manifest.append(
                {
                    **item,
                    "run_id": output_run_dir.name,
                    "input_fingerprint": base.input_fingerprints[sample_id],
                }
            )
            merge_manifest.append(
                {
                    "schema_version": MERGE_MANIFEST_SCHEMA_VERSION,
                    "sample_id": sample_id,
                    "base_run_id": base.run_id,
                    "selected_run_id": source.run_id,
                    "base_execution": base.results_by_id[sample_id].get("execution"),
                    "selected_execution": selected_result.get("execution"),
                    "selected_decision": selected_result.get("decision"),
                    "replacement_reason": (
                        "base_execution_error_recovered" if source is not base else "base_retained"
                    ),
                    "overlay_attempts": attempts.get(sample_id, []),
                    "input_fingerprint": base.input_fingerprints[sample_id],
                    "manual_quality_excluded": excluded is not None,
                    "manual_quality_decision": (excluded or {}).get("decision"),
                    "manual_quality_note": (excluded or {}).get("note"),
                }
            )
            trace_index.append(
                {
                    "sample_id": sample_id,
                    "selected_run_id": source.run_id,
                    "source_trace_path": _trace_path(source, sample_id),
                }
            )
            if selected_result.get("decision") == "review":
                row = source.review_rows_by_id.get(sample_id)
                if row is None:
                    raise ValueError(
                        f"Selected review sample {sample_id} has no review.csv row "
                        f"in {source.run_id}."
                    )
                review_rows.append(row)
            if selected_result.get("execution") == "error":
                row = source.error_rows_by_id.get(sample_id)
                if row is None:
                    raise ValueError(
                        f"Selected error sample {sample_id} has no errors.csv row "
                        f"in {source.run_id}."
                    )
                error_rows.append(
                    {
                        **row,
                        "error_category": row.get("error_category")
                        or classify_error(
                            error_type=row.get("error_type"),
                            message=row.get("message"),
                            node=row.get("stop_node"),
                        ),
                    }
                )

        timing_rows = _timing_rows(results)
        cwe_timing_rows = _cwe_timing_rows(results)
        error_summary_rows = error_summary_csv_rows(error_rows)
        _write_jsonl(temp_dir / "all_results.jsonl", results)
        _write_jsonl(temp_dir / "dataset_records.jsonl", dataset_records)
        _write_jsonl(temp_dir / "merge_manifest.jsonl", merge_manifest)
        _write_jsonl(temp_dir / "trace_index.jsonl", trace_index)
        _write_csv(
            temp_dir / "review.csv",
            fieldnames=["sample_id", "label", "stop_node", "decision", "reason"],
            rows=review_rows,
        )
        _write_csv(
            temp_dir / "errors.csv",
            fieldnames=[
                "sample_id",
                "stop_node",
                "error_category",
                "error_type",
                "message",
            ],
            rows=error_rows,
        )
        _write_csv(
            temp_dir / "error_summary.csv",
            fieldnames=["stop_node", "error_category", "error_type", "count"],
            rows=error_summary_rows,
        )
        _write_csv(
            temp_dir / "timing.csv",
            fieldnames=[
                "agent",
                "model",
                "calls",
                "total_ms",
                "avg_ms",
                "model_calls",
                "physical_attempts",
                "transport_retries",
                "transport_failed_attempts",
                "transport_retry_wait_ms",
                "usage_status",
                "usage_available_calls",
                "usage_missing_calls",
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "avg_total_tokens",
            ],
            rows=timing_rows,
        )
        _write_csv(
            temp_dir / "cwe_timing.csv",
            fieldnames=[
                "stage",
                "calls",
                "error_count",
                "total_ms",
                "avg_ms",
                "p50_ms",
                "p95_ms",
                "max_ms",
                "avg_queue_wait_ms",
                "avg_provider_ms",
                "request_count",
                "model_calls",
                "usage_status",
                "input_tokens",
                "output_tokens",
                "total_tokens",
            ],
            rows=cwe_timing_rows,
        )
        stats = build_annotation_run_stats(
            run_dir=temp_dir,
            manifest=merged_manifest,
            records=results,
            timing_rows=timing_rows,
            error_rows=error_rows,
            cwe_timing_rows=cwe_timing_rows,
        )
        stats = _replace_path_prefix(
            stats,
            old=temp_dir,
            new=output_run_dir,
        )
        _write_json(temp_dir / "stats" / "summary.json", stats)
        run_state = {
            "schema_version": MERGED_RUN_SCHEMA_VERSION,
            "status": "completed",
            "ok": not failed_ids,
            "run_id": output_run_dir.name,
            "run_kind": "merged",
            "run_dir": str(output_run_dir),
            "dataset": str(base.state.get("dataset") or ""),
            "workflow_mode": str(base.state.get("workflow_mode") or ""),
            "label_filter": str(base.state.get("label_filter") or ""),
            "merge_policy": policy,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "base_run": str(base.run_dir),
            "overlay_runs": [str(bundle.run_dir) for bundle in overlays],
            "parent_runs": [
                {
                    "run_id": bundle.run_id,
                    "run_dir": str(bundle.run_dir),
                    "git_sha": (bundle.state.get("run_config") or {}).get("git_sha"),
                    "config_fingerprint": (bundle.state.get("run_config") or {}).get(
                        "config_fingerprint"
                    ),
                    "annotation_contract_fingerprint": (
                        bundle.state.get("run_config") or bundle.state
                    ).get("annotation_contract_fingerprint"),
                    "cwe_artifact_fingerprint": (
                        bundle.state.get("run_config") or {}
                    ).get("cwe_artifact_fingerprint"),
                }
                for bundle in [base, *overlays]
            ],
            "selected_samples": len(ordered_ids),
            "processed_samples": len(results),
            "unprocessed_samples": 0,
            "decision_counts": decision_counts,
            "outcome_counts": outcome_counts,
            "error_count": len(failed_ids),
            "review_count": sum(record.get("decision") == "review" for record in results),
            "failed_count": len(failed_ids),
            "source_counts": dict(sorted(source_counts.items())),
            "replaced_samples": sum(selected[sample_id] is not base for sample_id in ordered_ids),
            "manual_quality_table": str(Path(manual_quality_table).resolve())
            if manual_quality_table is not None
            else None,
            "manual_quality_table_fingerprint": manual_table_fingerprint,
            "manual_quality_excluded_sample_ids": sorted(exclusions),
            "outputs": {
                "run_state": str(output_run_dir / "run_state.json"),
                "merge_summary": str(output_run_dir / "merge_summary.json"),
                "merge_manifest": str(output_run_dir / "merge_manifest.jsonl"),
                "all_results": str(output_run_dir / "all_results.jsonl"),
                "dataset_records_jsonl": str(output_run_dir / "dataset_records.jsonl"),
                "review_csv": str(output_run_dir / "review.csv"),
                "errors_csv": str(output_run_dir / "errors.csv"),
                "error_summary_csv": str(output_run_dir / "error_summary.csv"),
                "timing_csv": str(output_run_dir / "timing.csv"),
                "cwe_timing_csv": str(output_run_dir / "cwe_timing.csv"),
                "trace_index": str(output_run_dir / "trace_index.jsonl"),
                **stats["outputs"],
            },
            "manifest": merged_manifest,
        }
        merge_summary = {
            **public_summary,
            "dry_run": False,
            "decision_counts": decision_counts,
            "outcome_counts": outcome_counts,
            "review_count": run_state["review_count"],
            "outputs": run_state["outputs"],
        }
        _write_json(temp_dir / "run_state.json", run_state)
        _write_json(temp_dir / "merge_summary.json", merge_summary)
        temp_dir.rename(output_run_dir)
        return merge_summary
    except BaseException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
