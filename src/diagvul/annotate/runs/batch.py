from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Any, TextIO

from datasets import load_from_disk
from langgraph.checkpoint.memory import MemorySaver

from diagvul.annotate.config import AnnotateConfig
from diagvul.annotate.runs.exports import (
    build_annotated_dataset_record,
    build_failed_annotated_dataset_record,
    build_failed_sample_result_jsonl_record,
    build_sample_result_jsonl_record,
    normalize_annotated_dataset_record,
    prepare_annotated_dataset_export_records,
    write_dataset_record_jsonl,
    write_annotated_dataset,
)
from diagvul.annotate.runs.circuit_breaker import (
    ShardCircuitBreaker as _ShardCircuitBreaker,
    sample_result_root_error as _sample_result_root_error,
)
from diagvul.annotate.runs.monitor import AnnotationRunMonitor
from diagvul.annotate.runs.artifact_io import write_json_line
from diagvul.annotate.runs.selection import iter_dataset_rows as _iter_dataset_rows
from diagvul.annotate.graph import build_annotation_workflow_graph
from diagvul.annotate.modes import (
    ANNOTATION_WORKFLOW_MODES,
    LABEL_FILTERS,
    ordered_agent_runs,
)
from diagvul.annotate.result_protocol import (
    COMPLETED_DECISION_ORDER,
    OUTCOME_ORDER,
    active_agent_errors as _active_agent_errors,
    result_outcome,
)
from diagvul.annotate.llm.providers import ProviderRegistry
from diagvul.annotate.llm.runtime import AnnotationWorkflowRuntime
from diagvul.annotate.inputs.contexts import build_contexts
from diagvul.annotate.cwe.traversal_runtime import CweGraph
from diagvul.annotate.cwe.catalog import check_cwe_index
from diagvul.annotate.inputs.evidence import build_evidence_profile
from diagvul.annotate.trace.artifacts import (
    normalize_agent_io_mode,
    write_annotation_workflow_debug_artifacts,
    write_incremental_agent_debug_artifact,
)


class CwePreflightTimeoutError(TimeoutError):
    def __init__(self, *, timeout_seconds: float) -> None:
        self.timeout_seconds = timeout_seconds
        super().__init__(
            "CWE retrieval preflight exceeded the "
            f"{timeout_seconds:g}s wall-clock timeout."
        )


@dataclass(frozen=True)
class AnnotationCheckpointGroup:
    """Physical checkpoint target for one shard inside a rolling execution."""

    group_id: int
    rows: list[dict[str, Any]]
    result_jsonl: Path
    dataset_records_jsonl: Path
    resume_result_records: list[dict[str, Any]]
    resume_dataset_records: list[dict[str, Any]]
    trace_output: Path | None = None


def _replace_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Atomically replace a JSONL checkpoint before appending new samples."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for record in records:
                write_json_line(handle, record)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _observe_timing_payloads(
    timing_by_agent_model: dict[tuple[str, str], dict[str, Any]],
    payloads: list[dict[str, Any]],
) -> None:
    for payload in payloads:
        agent = str(
            payload.get("agent_role")
            or payload.get("agent")
            or ""
        )
        if not agent:
            continue
        model = str(
            payload.get("model")
            or payload.get("model_profile")
            or payload.get("api_profile")
            or ""
        )
        timing = timing_by_agent_model.setdefault(
            (agent, model),
            {
                "agent": agent,
                "model": model,
                "calls": 0,
                "total_ms": 0.0,
                "model_calls": 0,
                "physical_attempts": 0,
                "transport_retries": 0,
                "transport_failed_attempts": 0,
                "transport_retry_wait_ms": 0.0,
                "usage_available_calls": 0,
                "usage_missing_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "input_tokens_observed": False,
                "output_tokens_observed": False,
                "total_tokens_observed": False,
            },
        )
        timing["calls"] += 1
        timing["total_ms"] += float(payload.get("duration_ms") or 0.0)
        usage = dict(payload.get("token_usage") or {})
        timing["model_calls"] += int(usage.get("model_calls") or 0)
        timing["usage_available_calls"] += int(
            usage.get("usage_available_calls") or 0
        )
        timing["usage_missing_calls"] += int(
            usage.get("usage_missing_calls") or 0
        )
        transport = dict(payload.get("transport_metrics") or {})
        timing["physical_attempts"] += int(
            transport.get("physical_attempts") or 0
        )
        timing["transport_retries"] += int(
            transport.get("transport_retries") or 0
        )
        timing["transport_failed_attempts"] += int(
            transport.get("failed_attempts") or 0
        )
        timing["transport_retry_wait_ms"] += float(
            transport.get("retry_wait_ms") or 0.0
        )
        for field in ("input_tokens", "output_tokens", "total_tokens"):
            value = usage.get(field)
            if value is not None:
                timing[field] += int(value)
                timing[f"{field}_observed"] = True


def _timing_rows(
    timing_by_agent_model: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "agent": timing["agent"],
            "model": timing["model"],
            "calls": timing["calls"],
            "total_ms": round(timing["total_ms"], 3),
            "avg_ms": round(timing["total_ms"] / timing["calls"], 3)
            if timing["calls"]
            else 0.0,
            "model_calls": timing["model_calls"],
            "physical_attempts": timing["physical_attempts"],
            "transport_retries": timing["transport_retries"],
            "transport_failed_attempts": timing["transport_failed_attempts"],
            "transport_retry_wait_ms": round(
                timing["transport_retry_wait_ms"],
                3,
            ),
            "usage_status": (
                "unavailable"
                if not timing["usage_available_calls"]
                else "partial"
                if timing["usage_missing_calls"]
                else "available"
            ),
            "usage_available_calls": timing["usage_available_calls"],
            "usage_missing_calls": timing["usage_missing_calls"],
            "input_tokens": timing["input_tokens"]
            if timing["input_tokens_observed"]
            else None,
            "output_tokens": timing["output_tokens"]
            if timing["output_tokens_observed"]
            else None,
            "total_tokens": timing["total_tokens"]
            if timing["total_tokens_observed"]
            else None,
            "avg_total_tokens": round(
                timing["total_tokens"] / timing["calls"],
                3,
            )
            if timing["calls"] and timing["total_tokens_observed"]
            else None,
        }
        for _key, timing in sorted(timing_by_agent_model.items())
    ]


def _timing_rows_from_result_records(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    timing_by_agent_model: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records:
        _observe_timing_payloads(
            timing_by_agent_model,
            [
                metric
                for metric in (record.get("node_metrics") or [])
                if isinstance(metric, dict)
            ],
        )
    return _timing_rows(timing_by_agent_model)


def _checkpoint_group_summary(
    *,
    group: AnnotationCheckpointGroup,
    result_records_by_sample: dict[str, dict[str, Any]],
    resumed_sample_ids: set[str],
    review_queue: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    duration_ms: float,
    cwe_preflight: dict[str, Any] | None,
    circuit_breaker: dict[str, Any],
) -> dict[str, Any]:
    group_ids = [str(row.get("id")) for row in group.rows]
    group_id_set = set(group_ids)
    records = [
        result_records_by_sample[sample_id]
        for sample_id in group_ids
        if sample_id in result_records_by_sample
    ]
    outcomes = Counter(result_outcome(record) for record in records)
    group_errors = [
        error
        for error in errors
        if str(error.get("sample_id") or "") in group_id_set
    ]
    group_review_queue = [
        item
        for item in review_queue
        if str(item.get("sample_id") or "") in group_id_set
    ]
    role_counts: Counter[str] = Counter()
    route_counts: Counter[str] = Counter()
    annotation_summaries = 0
    rows_by_id = {str(row.get("id")): row for row in group.rows}
    for record in records:
        sample_id = str(record.get("id"))
        route = (
            "vul_annotation"
            if bool(rows_by_id[sample_id].get("label"))
            else "nonvul_assessment"
        )
        agents = [
            str(item.get("agent") or "")
            for item in (record.get("workflow") or [])
            if str(item.get("agent") or "")
        ]
        role_counts.update(agents)
        route_counts[route] += len(agents)
        if "annotation_summarizer" in agents:
            annotation_summaries += 1
    complete = len(records) == len(group_ids)
    error_count = int(outcomes["error"])
    return {
        "schema_version": "flow4.annotation_workflow_summary.v3",
        "status": "completed" if complete else "aborted_circuit_breaker",
        "ok": complete and not group_errors and error_count == 0,
        "processed": len(records),
        "resumed_samples": len(group_id_set & resumed_sample_ids),
        "executed_samples": len(
            {
                str(record.get("id"))
                for record in records
            }
            - resumed_sample_ids
        ),
        "agent_runs": sum(role_counts.values()),
        "annotation_summaries": annotation_summaries,
        "decision_counts": {
            decision: int(outcomes[decision])
            for decision in COMPLETED_DECISION_ORDER
        },
        "outcome_counts": {
            outcome: int(outcomes[outcome])
            for outcome in OUTCOME_ORDER
        },
        "review_count": int(outcomes["review"]),
        "duration_ms": duration_ms,
        "routes": dict(sorted(route_counts.items())),
        "agent_roles": dict(sorted(role_counts.items())),
        "review_queue": group_review_queue,
        "errors": group_errors,
        "error_count": error_count,
        "timing": _timing_rows_from_result_records(records),
        "cwe_preflight": cwe_preflight,
        "circuit_breaker": circuit_breaker,
        "outputs": {
            "result_jsonl": str(group.result_jsonl),
            "dataset_records_jsonl": str(group.dataset_records_jsonl),
        },
    }


async def _await_with_wall_clock_timeout(
    awaitable: Any,
    *,
    timeout_seconds: float,
    timeout_error: TimeoutError,
) -> Any:
    task = asyncio.create_task(awaitable)
    try:
        return await asyncio.wait_for(
            asyncio.shield(task),
            timeout=timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        if task.done():
            return task.result()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise timeout_error from exc



def _annotation_workflow_sample_error_payload(
    *,
    sample: dict[str, Any],
    workflow_mode: str,
    error: Exception,
) -> dict[str, Any]:
    return {
        "schema_version": "flow4.annotation_workflow_sample_error.v1",
        "sample_id": str(sample.get("id")),
        "workflow_mode": workflow_mode,
        "label": bool(sample.get("label")),
        "stop_node": "workflow",
        "error_type": type(error).__name__,
        "error_category": "workflow_error",
        "message": str(error),
    }


def _annotation_workflow_sample_context_from_state(state: dict[str, Any]) -> dict[str, Any]:
    roles = list(state.get("agent_roles") or [])
    contexts = state.get("contexts") or {}
    result = {
        "schema_version": "flow4.annotation_workflow_sample_context.v2",
        "sample_id": state["sample_id"],
        "label": bool(state["label"]),
        "route": state["route"],
        "workflow_mode": state["workflow_mode"],
        "nonvul_assessment_mode": state.get("nonvul_assessment_mode", "gated"),
        "debug_force_full_trace": bool(state.get("debug_force_full_trace", False)),
        "agent_roles": roles,
        "execution": state.get("execution"),
        "decision": state.get("decision"),
        "stop_node": state.get("stop_node"),
        "review_queue": list(state.get("review_queue") or []),
        "agent_errors": list(state.get("agent_errors") or []),
        "evidence_profile": state["evidence_profile"],
        "contexts": {role: contexts[role] for role in roles if role in contexts},
    }
    if state.get("input_validation"):
        result["input_validation"] = dict(state["input_validation"])
    return result



def run_annotation_workflow_batch(
    *,
    config: AnnotateConfig,
    start: int = 0,
    limit: int | None,
    workflow_mode: str = "vulnerability_review",
    label_filter: str = "all",
    max_workers: int | None = None,
    trace_output: Path | None = None,
    agent_io_mode: str = "none",
    debug_force_full_trace: bool = False,
    dataset_output: Path | None = None,
    dataset_records_jsonl: Path | None = None,
    result_jsonl: Path | None = None,
    progress_stream: TextIO | None = None,
) -> dict[str, Any]:
    return asyncio.run(
        _run_annotation_workflow_batch_async(
            config=config,
            start=start,
            limit=limit,
            workflow_mode=workflow_mode,
            label_filter=label_filter,
            max_workers=max_workers,
            trace_output=trace_output,
            agent_io_mode=agent_io_mode,
            debug_force_full_trace=debug_force_full_trace,
            dataset_output=dataset_output,
            dataset_records_jsonl=dataset_records_jsonl,
            result_jsonl=result_jsonl,
            progress_stream=progress_stream,
        )
    )


def run_annotation_workflow_rows(
    *,
    config: AnnotateConfig,
    rows: list[dict[str, Any]],
    workflow_mode: str = "vulnerability_review",
    max_workers: int | None = None,
    trace_output: Path | None = None,
    agent_io_mode: str = "none",
    debug_force_full_trace: bool = False,
    dataset_output: Path | None = None,
    dataset_records_jsonl: Path | None = None,
    result_jsonl: Path | None = None,
    progress_stream: TextIO | None = None,
    selection: dict[str, Any] | None = None,
    monitor: AnnotationRunMonitor | None = None,
    resume_result_records: list[dict[str, Any]] | None = None,
    resume_dataset_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return asyncio.run(
        _run_annotation_workflow_rows_async(
            config=config,
            rows=rows,
            workflow_mode=workflow_mode,
            max_workers=max_workers,
            trace_output=trace_output,
            agent_io_mode=agent_io_mode,
            debug_force_full_trace=debug_force_full_trace,
            dataset_output=dataset_output,
            dataset_records_jsonl=dataset_records_jsonl,
            result_jsonl=result_jsonl,
            progress_stream=progress_stream,
            selection=selection,
            monitor=monitor,
            resume_result_records=resume_result_records,
            resume_dataset_records=resume_dataset_records,
        )
    )


def run_annotation_workflow_rolling(
    *,
    config: AnnotateConfig,
    checkpoint_groups: list[AnnotationCheckpointGroup],
    workflow_mode: str = "vulnerability_review",
    max_workers: int | None = None,
    agent_io_mode: str = "none",
    debug_force_full_trace: bool = False,
    progress_stream: TextIO | None = None,
    selection: dict[str, Any] | None = None,
    monitor: AnnotationRunMonitor | None = None,
) -> dict[str, Any]:
    """Run all pending physical shards through one continuously fed worker pool."""

    if not checkpoint_groups:
        raise ValueError("Rolling annotation requires at least one checkpoint group.")
    rows = [row for group in checkpoint_groups for row in group.rows]
    resume_results = [
        record
        for group in checkpoint_groups
        for record in group.resume_result_records
    ]
    resume_datasets = [
        record
        for group in checkpoint_groups
        for record in group.resume_dataset_records
    ]
    return asyncio.run(
        _run_annotation_workflow_rows_async(
            config=config,
            rows=rows,
            workflow_mode=workflow_mode,
            max_workers=max_workers,
            trace_output=None,
            agent_io_mode=agent_io_mode,
            debug_force_full_trace=debug_force_full_trace,
            dataset_output=None,
            dataset_records_jsonl=None,
            result_jsonl=None,
            progress_stream=progress_stream,
            selection=selection,
            monitor=monitor,
            resume_result_records=resume_results,
            resume_dataset_records=resume_datasets,
            checkpoint_groups=checkpoint_groups,
        )
    )


async def _run_annotation_workflow_batch_async(
    *,
    config: AnnotateConfig,
    start: int = 0,
    limit: int | None,
    workflow_mode: str,
    label_filter: str,
    max_workers: int | None,
    trace_output: Path | None,
    agent_io_mode: str,
    debug_force_full_trace: bool,
    dataset_output: Path | None,
    dataset_records_jsonl: Path | None,
    result_jsonl: Path | None,
    progress_stream: TextIO | None,
) -> dict[str, Any]:
    if limit is None:
        raise ValueError("diagvul annotate run-debug requires an explicit --limit.")
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}.")
    if label_filter not in LABEL_FILTERS:
        raise ValueError(f"Unsupported label_filter: {label_filter}")
    dataset = load_from_disk(str(config.input_path))
    rows = list(
        _iter_dataset_rows(
            dataset,
            start=start,
            limit=limit,
            label_filter=label_filter,
        )
    )
    return await _run_annotation_workflow_rows_async(
        config=config,
        rows=rows,
        workflow_mode=workflow_mode,
        max_workers=max_workers,
        trace_output=trace_output,
        agent_io_mode=agent_io_mode,
        debug_force_full_trace=debug_force_full_trace,
        dataset_output=dataset_output,
        dataset_records_jsonl=dataset_records_jsonl,
        result_jsonl=result_jsonl,
        progress_stream=progress_stream,
        selection={
            "kind": "start_limit",
            "start": start,
            "limit": limit,
            "label_filter": label_filter,
        },
    )


async def _run_annotation_workflow_rows_async(
    *,
    config: AnnotateConfig,
    rows: list[dict[str, Any]],
    workflow_mode: str,
    max_workers: int | None,
    trace_output: Path | None,
    agent_io_mode: str,
    debug_force_full_trace: bool,
    dataset_output: Path | None,
    dataset_records_jsonl: Path | None,
    result_jsonl: Path | None,
    progress_stream: TextIO | None,
    selection: dict[str, Any] | None,
    monitor: AnnotationRunMonitor | None = None,
    resume_result_records: list[dict[str, Any]] | None = None,
    resume_dataset_records: list[dict[str, Any]] | None = None,
    checkpoint_groups: list[AnnotationCheckpointGroup] | None = None,
) -> dict[str, Any]:
    if not rows:
        raise ValueError(
            f"No rows selected for annotation workflow selection={selection or {}}."
        )
    active_workers = config.runtime.max_workers if max_workers is None else max_workers
    if active_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {active_workers}.")
    if workflow_mode not in ANNOTATION_WORKFLOW_MODES:
        raise ValueError(f"Unsupported workflow_mode: {workflow_mode}")
    agent_io_mode = normalize_agent_io_mode(agent_io_mode)
    groups = list(checkpoint_groups or [])
    if groups and (
        result_jsonl is not None
        or dataset_records_jsonl is not None
        or dataset_output is not None
        or trace_output is not None
    ):
        raise ValueError(
            "Rolling checkpoint groups cannot be combined with single-batch output paths."
        )
    group_by_id: dict[int, AnnotationCheckpointGroup] = {}
    group_by_sample_id: dict[str, AnnotationCheckpointGroup] = {}
    for group in groups:
        if group.group_id in group_by_id:
            raise ValueError(f"Duplicate rolling checkpoint group id: {group.group_id}.")
        group_by_id[group.group_id] = group
        for row in group.rows:
            sample_id = str(row.get("id"))
            if sample_id in group_by_sample_id:
                raise ValueError(
                    f"Sample belongs to multiple rolling checkpoint groups: {sample_id}."
                )
            group_by_sample_id[sample_id] = group
    if groups:
        selected_ids = [str(row.get("id")) for row in rows]
        if set(selected_ids) != set(group_by_sample_id):
            raise ValueError(
                "Rolling checkpoint groups do not exactly cover the selected rows."
            )
        result_paths = [Path(group.result_jsonl) for group in groups]
        dataset_paths = [Path(group.dataset_records_jsonl) for group in groups]
        if len(set(result_paths)) != len(result_paths):
            raise ValueError("Rolling checkpoint groups must use distinct result paths.")
        if len(set(dataset_paths)) != len(dataset_paths):
            raise ValueError("Rolling checkpoint groups must use distinct dataset paths.")
    resumed_results = list(resume_result_records or [])
    resumed_dataset_rows = [
        normalize_annotated_dataset_record(record)
        for record in (resume_dataset_records or [])
    ]
    if len(resumed_results) != len(resumed_dataset_rows):
        raise ValueError(
            "Partial-shard resume requires one dataset record per result record."
        )
    row_by_id = {str(row.get("id")): row for row in rows}
    if len(row_by_id) != len(rows):
        raise ValueError("Selected annotation rows contain duplicate sample ids.")
    resumed_result_by_id: dict[str, dict[str, Any]] = {}
    resumed_dataset_by_id: dict[str, dict[str, Any]] = {}
    for result_record, dataset_record in zip(
        resumed_results,
        resumed_dataset_rows,
        strict=True,
    ):
        sample_id = str(result_record.get("id"))
        if sample_id not in row_by_id:
            raise ValueError(
                f"Partial-shard result is outside the selected rows: {sample_id}."
            )
        if sample_id in resumed_result_by_id:
            raise ValueError(f"Duplicate partial-shard result id: {sample_id}.")
        if str(dataset_record.get("id")) != sample_id:
            raise ValueError(
                f"Partial-shard result/dataset id mismatch: {sample_id}."
            )
        if result_record.get("execution") != "completed":
            raise ValueError(
                f"Partial-shard resume cannot reuse execution error: {sample_id}."
            )
        if result_record.get("decision") == "review":
            raise ValueError(
                f"Partial-shard resume cannot reuse review without review queue: {sample_id}."
            )
        result_outcome(result_record)
        prepare_annotated_dataset_export_records(
            [dataset_record],
            policy="all-status",
            result_records=[result_record],
        )
        resumed_result_by_id[sample_id] = result_record
        resumed_dataset_by_id[sample_id] = dataset_record
    resumed_sample_ids = set(resumed_result_by_id)
    pending_rows = [
        row for row in rows if str(row.get("id")) not in resumed_sample_ids
    ]
    batch_started_monotonic = time.perf_counter()
    label_filter = str((selection or {}).get("label_filter") or "all")
    requires_cwe_retrieval = (
        workflow_mode == "full"
        and config.cwe.method == "retrieval"
        and label_filter != "nonvul"
    )

    cwe_graph = (
        CweGraph.load(
            config.cwe.artifacts_dir,
            view_id=config.cwe.view_id,
            expected_version=config.cwe.version,
        )
        if workflow_mode == "full" and config.cwe.method == "traversal"
        else None
    )
    if requires_cwe_retrieval:
        check_cwe_index(config.cwe.artifacts_dir)
    providers = ProviderRegistry(config)
    runtime = AnnotationWorkflowRuntime(
        config=config,
        providers=providers,
        cwe_graph=cwe_graph,
        capture_model_io=(
            (
                trace_output is not None
                or any(group.trace_output is not None for group in groups)
            )
            and agent_io_mode != "none"
        ),
        enable_cwe_retrieval=requires_cwe_retrieval,
    )
    cwe_preflight: dict[str, Any] | None = None
    if (
        workflow_mode == "full"
        and config.cwe.method == "retrieval"
        and label_filter == "nonvul"
    ):
        cwe_preflight = {
            "status": "skipped",
            "reason": "label_filter_nonvul",
        }
    elif requires_cwe_retrieval:
        if runtime.cwe_retrieval_runtime is None:
            await runtime.aclose()
            raise ValueError("CWE retrieval runtime was not initialized for preflight.")
        try:
            preflight_timeout = float(config.runtime.node_timeout_seconds)
            cwe_preflight = await _await_with_wall_clock_timeout(
                runtime.cwe_retrieval_runtime.check_services(),
                timeout_seconds=preflight_timeout,
                timeout_error=CwePreflightTimeoutError(
                    timeout_seconds=preflight_timeout,
                ),
            )
        except Exception:
            await runtime.aclose()
            raise
    checkpointer = MemorySaver()
    app = build_annotation_workflow_graph(
        runtime=runtime,
        checkpointer=checkpointer,
        cwe_index_path=config.cwe.metadata_path,
    )
    async def invoke_sample_safely(sample: dict[str, Any]) -> dict[str, Any]:
        incremental_agent_runs: list[dict[str, Any]] = []
        try:
            sample_id = str(sample.get("id"))
            sample_trace_output = (
                group_by_sample_id[sample_id].trace_output
                if groups
                else trace_output
            )
            incremental_sample_context: dict[str, Any] | None = None
            if sample_trace_output is not None:
                evidence_profile = build_evidence_profile(
                    sample,
                    cwe_index_path=config.cwe.metadata_path,
                )
                contexts = build_contexts(
                    evidence_profile,
                    cwe_method=config.cwe.method,
                    cwe_retrieval_prompt_path=(
                        Path(str(config.cwe.retrieval["validator"]["prompt_path"]))
                        if config.cwe.method == "retrieval"
                        else None
                    ),
                )
                planned_roles = list(contexts.get("agent_roles") or [])
                incremental_sample_context = {
                    "schema_version": "flow4.annotation_workflow_sample_context.v2",
                    "sample_id": sample_id,
                    "label": bool(sample.get("label")),
                    "route": contexts["route"],
                    "workflow_mode": workflow_mode,
                    "nonvul_assessment_mode": config.runtime.nonvul_assessment_mode,
                    "agent_io_mode": agent_io_mode,
                    "debug_force_full_trace": debug_force_full_trace,
                    "agent_roles": planned_roles,
                    "execution": None,
                    "decision": None,
                    "stop_node": None,
                    "review_queue": [],
                    "agent_errors": [],
                    "evidence_profile": evidence_profile,
                    "contexts": {
                        role: contexts[role] for role in planned_roles if role in contexts
                    },
                }

            def observe_agent_run(run: dict[str, Any]) -> None:
                incremental_agent_runs.append(run)
                if sample_trace_output is not None:
                    write_incremental_agent_debug_artifact(
                        sample_context=incremental_sample_context or {},
                        agent_runs=incremental_agent_runs,
                        output_dir=sample_trace_output,
                        run=run,
                        sample_dir_layout="nested",
                        agent_io_mode=agent_io_mode,
                    )

            runtime.set_agent_run_observer(observe_agent_run)
            if monitor is not None and hasattr(runtime, "set_runtime_event_observer"):
                def observe_runtime_event(item: dict[str, Any]) -> None:
                    event = str(item.get("event") or "")
                    monitor.emit(
                        event,
                        **{key: value for key, value in item.items() if key != "event"},
                    )

                runtime.set_runtime_event_observer(observe_runtime_event)
            thread_id = f"annotation-workflow:{workflow_mode}:{sample_id}"
            try:
                state = await app.ainvoke(
                    {
                        "sample": sample,
                        "workflow_mode": workflow_mode,
                        "debug_force_full_trace": debug_force_full_trace,
                    },
                    config={
                        "configurable": {
                            "thread_id": thread_id,
                        }
                    },
                )
            finally:
                runtime.set_agent_run_observer(None)
                if hasattr(runtime, "set_runtime_event_observer"):
                    runtime.set_runtime_event_observer(None)
                await checkpointer.adelete_thread(thread_id)
            sample_errors = list(_active_agent_errors(state))
            sample_errors.extend(list(state.get("errors") or []))
            return {
                "ok": state.get("execution") != "error" and not sample_errors,
                "sample_id": str(state["sample_id"]),
                "sample": sample,
                "state": state,
                "sample_context": _annotation_workflow_sample_context_from_state(state),
                "payloads": ordered_agent_runs(
                    list(state.get("agent_runs") or []),
                    list(state.get("agent_roles") or []),
                ),
                "trace_payloads": ordered_agent_runs(
                    list(incremental_agent_runs),
                    list(state.get("agent_roles") or []),
                ),
                "observability_payloads": list(incremental_agent_runs),
                "errors": sample_errors,
            }
        except Exception as exc:
            runtime.set_agent_run_observer(None)
            if hasattr(runtime, "set_runtime_event_observer"):
                runtime.set_runtime_event_observer(None)
            return {
                "ok": False,
                "sample_id": str(sample.get("id")),
                "sample": sample,
                "observability_payloads": list(incremental_agent_runs),
                "error": _annotation_workflow_sample_error_payload(
                    sample={
                        "id": sample.get("id"),
                        "label": sample.get("label"),
                    },
                    workflow_mode=workflow_mode,
                    error=exc,
                ),
            }

    ordered_resumed_results = [
        resumed_result_by_id[str(row.get("id"))]
        for row in rows
        if str(row.get("id")) in resumed_result_by_id
    ]
    ordered_resumed_dataset_rows = [
        resumed_dataset_by_id[str(row.get("id"))]
        for row in rows
        if str(row.get("id")) in resumed_dataset_by_id
    ]
    processed = len(ordered_resumed_results)
    pending_processed = 0
    agent_run_count = 0
    role_counts: Counter[str] = Counter()
    route_counts: Counter[str] = Counter()
    decision_counts: Counter[str] = Counter()
    execution_error_count = 0
    annotation_summary_count = 0
    review_queue: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    timing_by_agent_model: dict[tuple[str, str], dict[str, Any]] = {}
    result_records_by_sample: dict[str, dict[str, Any]] = {
        str(record.get("id")): record for record in ordered_resumed_results
    }
    dataset_records_by_sample: dict[str, dict[str, Any]] = {
        str(record.get("id")): record for record in ordered_resumed_dataset_rows
    }
    dataset_record_rows: list[dict[str, Any]] = list(
        ordered_resumed_dataset_rows
    )
    trace_reports: list[str] = []
    result_jsonl_handle = None
    dataset_records_jsonl_handle = None
    grouped_result_handles: dict[int, Any] = {}
    grouped_dataset_handles: dict[int, Any] = {}
    need_dataset_records = (
        dataset_output is not None
        or dataset_records_jsonl is not None
        or bool(groups)
    )

    def record_observability_payloads(payloads: list[dict[str, Any]]) -> None:
        _observe_timing_payloads(timing_by_agent_model, payloads)

    for result_record in ordered_resumed_results:
        sample_id = str(result_record.get("id"))
        sample = row_by_id[sample_id]
        workflow = list(result_record.get("workflow") or [])
        route = "vul_annotation" if bool(sample.get("label")) else "nonvul_assessment"
        for item in workflow:
            agent = str(item.get("agent") or "")
            if not agent:
                raise ValueError(
                    f"Partial-shard workflow item has no agent: {sample_id}."
                )
            agent_run_count += 1
            role_counts[agent] += 1
            route_counts[route] += 1
        if any(item.get("agent") == "annotation_summarizer" for item in workflow):
            annotation_summary_count += 1
        decision_counts[result_outcome(result_record)] += 1
        record_observability_payloads(
            [
                {
                    "agent_role": metric.get("agent"),
                    "model": metric.get("model"),
                    "duration_ms": metric.get("duration_ms"),
                    "token_usage": metric.get("token_usage"),
                    "transport_metrics": metric.get("transport_metrics"),
                }
                for metric in (result_record.get("node_metrics") or [])
                if isinstance(metric, dict)
            ]
        )

    try:
        if groups:
            for group in groups:
                group_ids = [str(row.get("id")) for row in group.rows]
                supplied_result_ids = {
                    str(record.get("id"))
                    for record in group.resume_result_records
                }
                supplied_dataset_ids = {
                    str(record.get("id"))
                    for record in group.resume_dataset_records
                }
                if supplied_result_ids != supplied_dataset_ids:
                    raise ValueError(
                        "Rolling checkpoint group requires paired resume records: "
                        f"group={group.group_id}."
                    )
                unexpected_resume_ids = supplied_result_ids - set(group_ids)
                if unexpected_resume_ids:
                    raise ValueError(
                        "Rolling checkpoint group contains resume records outside "
                        f"its rows: group={group.group_id} "
                        f"ids={sorted(unexpected_resume_ids)[:20]}."
                    )
                group_results = [
                    resumed_result_by_id[sample_id]
                    for sample_id in group_ids
                    if sample_id in resumed_result_by_id
                ]
                group_datasets = [
                    resumed_dataset_by_id[sample_id]
                    for sample_id in group_ids
                    if sample_id in resumed_dataset_by_id
                ]
                _replace_jsonl(group.result_jsonl, group_results)
                _replace_jsonl(group.dataset_records_jsonl, group_datasets)
                grouped_result_handles[group.group_id] = group.result_jsonl.open(
                    "a",
                    encoding="utf-8",
                )
                grouped_dataset_handles[
                    group.group_id
                ] = group.dataset_records_jsonl.open("a", encoding="utf-8")
        elif result_jsonl is not None:
            _replace_jsonl(result_jsonl, ordered_resumed_results)
            result_jsonl_handle = result_jsonl.open("a", encoding="utf-8")
        if dataset_records_jsonl is not None:
            _replace_jsonl(dataset_records_jsonl, ordered_resumed_dataset_rows)
            dataset_records_jsonl_handle = dataset_records_jsonl.open(
                "a",
                encoding="utf-8",
            )
    except BaseException:
        if result_jsonl_handle is not None:
            result_jsonl_handle.close()
        if dataset_records_jsonl_handle is not None:
            dataset_records_jsonl_handle.close()
        for handle in grouped_result_handles.values():
            handle.close()
        for handle in grouped_dataset_handles.values():
            handle.close()
        raise

    def checkpoint_result_record(record: dict[str, Any]) -> None:
        sample_id = str(record.get("id"))
        handle = (
            grouped_result_handles[group_by_sample_id[sample_id].group_id]
            if groups
            else result_jsonl_handle
        )
        if handle is not None:
            write_json_line(handle, record)
            handle.flush()
        result_records_by_sample[sample_id] = record

    def checkpoint_dataset_record(
        *,
        sample_id: str,
        record: dict[str, Any] | None,
    ) -> None:
        if record is None:
            return
        normalized = normalize_annotated_dataset_record(record)
        handle = (
            grouped_dataset_handles[group_by_sample_id[sample_id].group_id]
            if groups
            else dataset_records_jsonl_handle
        )
        if handle is not None:
            write_json_line(handle, normalized)
            handle.flush()
        dataset_records_by_sample[sample_id] = normalized
        dataset_record_rows.append(normalized)

    def record_sample_result(sample_result: dict[str, Any]) -> None:
        nonlocal agent_run_count, annotation_summary_count, execution_error_count
        observability_payloads = list(
            sample_result.get("observability_payloads")
            or sample_result.get("payloads")
            or []
        )
        record_observability_payloads(observability_payloads)
        if not sample_result["ok"] and "sample_context" not in sample_result:
            error_payload = sample_result["error"]
            errors.append(error_payload)
            dataset_record = (
                build_failed_annotated_dataset_record(
                    sample=sample_result["sample"],
                    error=error_payload,
                )
                if need_dataset_records
                else None
            )
            result_record = build_failed_sample_result_jsonl_record(
                sample=sample_result["sample"],
                error=error_payload,
                observability_runs=observability_payloads,
            )
            execution_error_count += 1
            sample_id = str(sample_result["sample"].get("id"))
            checkpoint_result_record(result_record)
            checkpoint_dataset_record(
                sample_id=sample_id,
                record=dataset_record,
            )
            return

        sample_context = sample_result["sample_context"]
        review_queue.extend(sample_result["state"].get("review_queue") or [])
        payloads = list(sample_result["payloads"])
        trace_payloads = list(sample_result.get("trace_payloads") or payloads)
        sample_id = str(sample_context["sample_id"])
        for payload in payloads:
            agent_run_count += 1
            role = str(payload["agent_role"])
            role_counts[role] += 1
            route_counts[payload["route"]] += 1
        if sample_result["state"].get("annotation_summary"):
            annotation_summary_count += 1
        if not sample_result["ok"]:
            errors.extend(sample_result.get("errors") or [])
        dataset_record = (
            build_annotated_dataset_record(
                sample=sample_result["sample"],
                state=sample_result["state"],
                agent_runs=payloads,
            )
            if need_dataset_records
            else None
        )
        result_record = build_sample_result_jsonl_record(
            state=sample_result["state"],
            agent_runs=payloads,
            observability_runs=observability_payloads,
        )
        if result_record["execution"] == "error":
            execution_error_count += 1
        else:
            decision_counts[str(result_record["decision"])] += 1
        checkpoint_result_record(result_record)
        checkpoint_dataset_record(
            sample_id=sample_id,
            record=dataset_record,
        )
        sample_trace_output = (
            group_by_sample_id[sample_id].trace_output
            if groups
            else trace_output
        )
        if sample_trace_output is not None:
            trace_report = write_annotation_workflow_debug_artifacts(
                sample_context=sample_context,
                agent_runs=trace_payloads,
                output_dir=sample_trace_output,
                summary=None,
                sample_dir_layout="nested",
                cwe_graph=cwe_graph,
                agent_io_mode=agent_io_mode,
            )
            trace_reports.append(str(trace_report))

    circuit_breaker = _ShardCircuitBreaker(config.runtime.circuit_breaker)
    circuit_breaker_event = asyncio.Event()

    async def worker(queue: asyncio.Queue[dict[str, Any]]) -> None:
        while not circuit_breaker_event.is_set():
            if monitor is not None:
                monitor.raise_if_failed()
            sample = await queue.get()
            try:
                if circuit_breaker_event.is_set():
                    break
                if monitor is not None:
                    monitor.raise_if_failed()
                    monitor.emit(
                        "sample_started",
                        sample_id=str(sample.get("id") or ""),
                    )
                sample_result = await invoke_sample_safely(sample)
                circuit_breaker.observe(sample_result)
                if circuit_breaker.tripped:
                    circuit_breaker_event.set()
                await result_queue.put(sample_result)
            finally:
                queue.task_done()

    sample_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    result_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for row in pending_rows:
        sample_queue.put_nowait(row)
    workers = [
        asyncio.create_task(worker(sample_queue))
        for _ in range(min(active_workers, len(pending_rows)))
    ]

    try:
        circuit_breaker_reported = False
        while pending_processed < len(pending_rows):
            if (
                circuit_breaker_event.is_set()
                and result_queue.empty()
                and all(task.done() for task in workers)
            ):
                break
            try:
                sample_result = await asyncio.wait_for(
                    result_queue.get(),
                    timeout=0.25,
                )
            except asyncio.TimeoutError:
                if monitor is not None:
                    monitor.raise_if_failed()
                if (
                    circuit_breaker_event.is_set()
                    and result_queue.empty()
                    and all(task.done() for task in workers)
                ):
                    break
                continue
            processed += 1
            pending_processed += 1
            record_sample_result(sample_result)
            if monitor is not None:
                if not sample_result["ok"] and "sample_context" not in sample_result:
                    root_error = dict(sample_result.get("error") or {})
                    monitor.emit(
                        "sample_finished",
                        sample_id=str(sample_result.get("sample_id") or ""),
                        execution="error",
                        decision=None,
                        stop_node=str(root_error.get("stop_node") or "workflow"),
                        node=str(
                            root_error.get("agent_role")
                            or root_error.get("agent")
                            or root_error.get("stop_node")
                            or "workflow"
                        ),
                        error_type=str(root_error.get("error_type") or "UnknownError"),
                        message=str(root_error.get("message") or ""),
                    )
                else:
                    state = sample_result.get("state") or {}
                    execution = str(state.get("execution") or "error")
                    root_error = (
                        _sample_result_root_error(sample_result)
                        if execution == "error" or not sample_result["ok"]
                        else {}
                    )
                    monitor.emit(
                        "sample_finished",
                        sample_id=str(sample_result.get("sample_id") or ""),
                        execution=execution,
                        decision=state.get("decision"),
                        stop_node=str(state.get("stop_node") or ""),
                        node=str(
                            root_error.get("agent_role")
                            or root_error.get("agent")
                            or state.get("stop_node")
                            or "workflow"
                        ),
                        error_type=str(root_error.get("error_type") or ""),
                        message=str(root_error.get("message") or ""),
                    )
            if circuit_breaker.tripped and not circuit_breaker_reported:
                circuit_breaker_reported = True
                if monitor is not None:
                    breaker = circuit_breaker.snapshot(
                        total_rows=len(pending_rows),
                        recorded_processed=pending_processed,
                    )
                    monitor.emit(
                        "circuit_breaker",
                        reason=str(breaker.get("reason") or "unknown"),
                        processed=int(
                            breaker.get("processed_at_trip") or pending_processed
                        ),
                        errors=int(breaker.get("error_count_at_trip") or 0),
                    )
                if progress_stream is not None:
                    breaker = circuit_breaker.snapshot(
                        total_rows=len(pending_rows),
                        recorded_processed=pending_processed,
                    )
                    print(
                        "annotate_workflow_circuit_breaker="
                        f"{breaker.get('reason')} "
                        f"processed={breaker.get('processed_at_trip')} "
                        f"error_count={breaker.get('error_count_at_trip')}",
                        file=progress_stream,
                        flush=True,
                    )
            if not sample_result["ok"]:
                if progress_stream is not None:
                    print(
                        f"annotate_workflow_error={sample_result['sample_id']}",
                        file=progress_stream,
                        flush=True,
                    )
                continue
            if progress_stream is not None:
                print(
                    f"annotate_workflow_processed={processed}",
                    file=progress_stream,
                    flush=True,
                )
    finally:
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        if hasattr(runtime, "aclose"):
            await runtime.aclose()
        if result_jsonl_handle is not None:
            result_jsonl_handle.close()
        if dataset_records_jsonl_handle is not None:
            dataset_records_jsonl_handle.close()
        for handle in grouped_result_handles.values():
            handle.close()
        for handle in grouped_dataset_handles.values():
            handle.close()

    circuit_breaker_summary = circuit_breaker.snapshot(
        total_rows=len(pending_rows),
        recorded_processed=pending_processed,
    )
    normalized_decision_counts = {
        decision: int(decision_counts[decision])
        for decision in COMPLETED_DECISION_ORDER
    }
    outcome_counts = {
        **normalized_decision_counts,
        "error": execution_error_count,
    }
    if sum(outcome_counts.values()) != processed:
        raise ValueError(
            "Annotation outcome counts do not close to processed samples: "
            f"{sum(outcome_counts.values())} != {processed}."
        )
    summary = {
        "schema_version": "flow4.annotation_workflow_summary.v3",
        "status": "aborted_circuit_breaker"
        if circuit_breaker.tripped
        else "completed",
        "ok": not errors and not circuit_breaker.tripped,
        "dataset": str(config.input_path),
        "output_root": str(config.output_root),
        "start": (selection or {}).get("start"),
        "limit": (selection or {}).get("limit", len(rows)),
        "label_filter": (selection or {}).get("label_filter", "explicit_rows"),
        "selection": selection or {"kind": "explicit_rows", "limit": len(rows)},
        "selected_sample_ids": [str(row.get("id")) for row in rows],
        "processed": processed,
        "resumed_samples": len(ordered_resumed_results),
        "executed_samples": pending_processed,
        "agent_runs": agent_run_count,
        "annotation_summaries": annotation_summary_count,
        "decision_counts": normalized_decision_counts,
        "outcome_counts": {
            outcome: int(outcome_counts[outcome]) for outcome in OUTCOME_ORDER
        },
        "review_count": decision_counts["review"],
        "workflow_mode": workflow_mode,
        "agent_io_mode": agent_io_mode,
        "debug_force_full_trace": debug_force_full_trace,
        "workers": active_workers,
        "duration_ms": round((time.perf_counter() - batch_started_monotonic) * 1000, 3),
        "model_profile_max_concurrency": config.model_profile_max_concurrency(),
        "routes": dict(sorted(route_counts.items())),
        "agent_roles": dict(sorted(role_counts.items())),
        "timing": _timing_rows(timing_by_agent_model),
        "review_queue": review_queue,
        "errors": errors,
        "error_count": execution_error_count,
        "circuit_breaker": circuit_breaker_summary,
        "cwe_preflight": cwe_preflight,
        "outputs": {},
    }
    if result_jsonl is not None:
        summary["outputs"]["result_jsonl"] = str(result_jsonl)
    if dataset_output is not None:
        annotated_dataset_records = [
            dataset_records_by_sample[str(row.get("id"))]
            for row in rows
            if str(row.get("id")) in dataset_records_by_sample
        ]
        annotated_summary = write_annotated_dataset(
            output_path=dataset_output,
            records=annotated_dataset_records,
            summary_path=None,
        )
        summary["outputs"]["dataset_output"] = str(dataset_output)
        summary["outputs"]["dataset_summary"] = str(
            dataset_output.parent / f"{dataset_output.name}_summary.json"
        )
        summary["dataset_summary"] = annotated_summary
    if dataset_records_jsonl is not None:
        write_dataset_record_jsonl(path=dataset_records_jsonl, records=dataset_record_rows)
        summary["outputs"]["dataset_records_jsonl"] = str(dataset_records_jsonl)
    if groups:
        for group in groups:
            group_dataset_records = [
                dataset_records_by_sample[str(row.get("id"))]
                for row in group.rows
                if str(row.get("id")) in dataset_records_by_sample
            ]
            write_dataset_record_jsonl(
                path=group.dataset_records_jsonl,
                records=group_dataset_records,
            )
        summary["checkpoint_group_summaries"] = {
            str(group.group_id): _checkpoint_group_summary(
                group=group,
                result_records_by_sample=result_records_by_sample,
                resumed_sample_ids=resumed_sample_ids,
                review_queue=review_queue,
                errors=errors,
                duration_ms=float(summary["duration_ms"]),
                cwe_preflight=cwe_preflight,
                circuit_breaker=circuit_breaker_summary,
            )
            for group in groups
        }
        summary["outputs"]["checkpoint_groups"] = [
            {
                "group_id": group.group_id,
                "result_jsonl": str(group.result_jsonl),
                "dataset_records_jsonl": str(group.dataset_records_jsonl),
                "trace_output": str(group.trace_output)
                if group.trace_output is not None
                else None,
            }
            for group in groups
        ]
    if trace_output is not None:
        summary["outputs"]["trace_output"] = str(trace_output)
        summary["outputs"]["agent_io_mode"] = agent_io_mode
        summary["outputs"]["trace_reports"] = trace_reports
    elif groups and trace_reports:
        summary["outputs"]["agent_io_mode"] = agent_io_mode
        summary["outputs"]["trace_reports"] = trace_reports
    if not summary["outputs"]:
        summary.pop("outputs")
    return summary
