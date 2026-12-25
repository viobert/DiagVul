from __future__ import annotations

from contextlib import contextmanager
from dataclasses import is_dataclass, replace
from datetime import datetime
from pathlib import Path
import signal
from threading import current_thread, main_thread
from types import SimpleNamespace
import time
from typing import Any, TextIO

from datasets import load_from_disk

from diagvul.annotate.runs.batch import (
    AnnotationCheckpointGroup,
    _timing_rows_from_result_records,
    run_annotation_workflow_rolling,
)
from diagvul.annotate.config import AnnotateConfig
from diagvul.annotate.result_protocol import (
    COMPLETED_DECISION_ORDER,
    OUTCOME_ORDER,
    count_result_outcomes,
)
from diagvul.annotate.runs.artifact_io import (
    read_json_object as _read_json,
    read_jsonl_objects as _read_jsonl,
    write_json as _write_json,
)
from diagvul.annotate.runs.checkpoints import (
    ANNOTATE_DATASET_RECORDS_FILENAME,
    PARTIAL_SHARD_STATE_FILENAME,
    available_shard_records,
    complete_shard_records,
    merge_shard_outputs,
    partial_shard_contract,
    partial_shard_resume_records,
)
from diagvul.annotate.runs.exports import (
    ANNOTATED_DATASET_EXPORT_POLICIES,
    filter_annotated_dataset_records,
    prepare_annotated_dataset_export_records,
    write_annotated_dataset,
)
from diagvul.annotate.modes import ANNOTATION_WORKFLOW_MODES
from diagvul.annotate.runs.manifest import (
    assert_resume_config_compatible as _assert_resume_config_compatible,
    build_manifest as _build_manifest,
    build_run_config as _build_run_config,
    group_manifest_by_shard as _group_manifest_by_shard,
    load_shard_rows as _load_shard_rows,
)
from diagvul.annotate.runs.stats import build_annotation_run_stats
from diagvul.annotate.runs.monitor import AnnotationRunMonitor
from diagvul.annotate.runs.tables import write_run_tables as _write_run_tables
from diagvul.annotate.trace.artifacts import normalize_agent_io_mode


DEFAULT_ANNOTATE_RUN_ROOT = Path("res/annotate_runs")
ANNOTATION_RUN_STATE_SCHEMA_VERSION = "flow4.annotation_run_state.v3"


class AnnotationRunTermination(KeyboardInterrupt):
    """Turn a catchable external stop signal into normal run finalization."""


@contextmanager
def _finalizable_termination_signals() -> Any:
    if current_thread() is not main_thread():
        yield
        return

    watched_signals = [signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        watched_signals.append(signal.SIGHUP)
    previous = {item: signal.getsignal(item) for item in watched_signals}

    def terminate(signum: int, _frame: Any) -> None:
        try:
            signal_name = signal.Signals(signum).name
        except ValueError:
            signal_name = str(signum)
        raise AnnotationRunTermination(f"received {signal_name}")

    for item in watched_signals:
        signal.signal(item, terminate)
    try:
        yield
    finally:
        for item, handler in previous.items():
            signal.signal(item, handler)


def _default_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _config_with_output_root(config: AnnotateConfig, output_root: Path) -> AnnotateConfig:
    if is_dataclass(config):
        return replace(config, output_root=output_root)
    values = vars(config).copy()
    values["output_root"] = output_root
    return SimpleNamespace(**values)


def _shard_state_from_batch(
    *,
    run_id: str,
    shard_id: int,
    samples: int,
    result_jsonl: Path,
    batch_summary: dict[str, Any],
) -> dict[str, Any]:
    review_queue = list(batch_summary.get("review_queue") or [])
    status = str(batch_summary.get("status") or "completed")
    raw_decision_counts = dict(batch_summary.get("decision_counts") or {})
    decision_counts = {
        decision: int(raw_decision_counts.get(decision) or 0)
        for decision in COMPLETED_DECISION_ORDER
    }
    error_count = int(
        batch_summary.get("error_count")
        if batch_summary.get("error_count") is not None
        else raw_decision_counts.get("error") or 0
    )
    raw_outcome_counts = dict(batch_summary.get("outcome_counts") or {})
    outcome_counts = {
        outcome: int(
            raw_outcome_counts.get(outcome)
            if outcome in raw_outcome_counts
            else error_count
            if outcome == "error"
            else decision_counts[outcome]
        )
        for outcome in OUTCOME_ORDER
    }
    state = {
        "schema_version": "flow4.annotation_run_shard_state.v3",
        "run_id": run_id,
        "shard_id": shard_id,
        "status": status,
        "samples": samples,
        "result_jsonl": str(result_jsonl),
        "ok": bool(batch_summary.get("ok", True)),
        "processed": int(batch_summary.get("processed") or 0),
        "resumed_samples": int(batch_summary.get("resumed_samples") or 0),
        "executed_samples": int(batch_summary.get("executed_samples") or 0),
        "agent_runs": int(batch_summary.get("agent_runs") or 0),
        "decision_counts": decision_counts,
        "outcome_counts": outcome_counts,
        "review_count": int(batch_summary.get("review_count") or 0),
        "error_count": error_count,
        "duration_ms": batch_summary.get("duration_ms"),
        "routes": batch_summary.get("routes") or {},
        "agent_roles": batch_summary.get("agent_roles") or {},
        "review_queue": review_queue,
        "errors": list(batch_summary.get("errors") or []),
        "timing": list(batch_summary.get("timing") or []),
        "cwe_preflight": batch_summary.get("cwe_preflight"),
    }
    if batch_summary.get("circuit_breaker") is not None:
        state["circuit_breaker"] = batch_summary.get("circuit_breaker")
    outputs = batch_summary.get("outputs") or {}
    if outputs.get("dataset_records_jsonl"):
        state["dataset_records_jsonl"] = str(outputs["dataset_records_jsonl"])
    return state


def _skipped_shard_state(
    *,
    previous: dict[str, Any] | None,
    shard_id: int,
    samples: int,
    result_jsonl: Path,
    records: list[dict[str, Any]] | None = None,
    rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if previous:
        state = dict(previous)
        state["status"] = "skipped_complete"
        state["samples"] = samples
        state["result_jsonl"] = str(result_jsonl)
        return state
    available_records = list(records or [])
    decision_counts, outcome_counts = count_result_outcomes(available_records)
    role_counts: dict[str, int] = {}
    route_counts: dict[str, int] = {}
    rows_by_id = {
        str(row.get("id")): row
        for row in (rows or [])
    }
    for record in available_records:
        sample_id = str(record.get("id"))
        route = (
            "vul_annotation"
            if bool((rows_by_id.get(sample_id) or {}).get("label"))
            else "nonvul_assessment"
        )
        for item in record.get("workflow") or []:
            agent = str(item.get("agent") or "")
            if not agent:
                continue
            role_counts[agent] = role_counts.get(agent, 0) + 1
            route_counts[route] = route_counts.get(route, 0) + 1
    return {
        "schema_version": "flow4.annotation_run_shard_state.v3",
        "shard_id": shard_id,
        "status": "skipped_complete",
        "samples": samples,
        "result_jsonl": str(result_jsonl),
        "ok": True,
        "processed": len(available_records),
        "resumed_samples": len(available_records),
        "executed_samples": 0,
        "agent_runs": sum(role_counts.values()),
        "decision_counts": decision_counts,
        "outcome_counts": outcome_counts,
        "review_count": int(decision_counts["review"]),
        "error_count": int(outcome_counts["error"]),
        "duration_ms": None,
        "routes": dict(sorted(route_counts.items())),
        "agent_roles": dict(sorted(role_counts.items())),
        "review_queue": [],
        "errors": [],
        "timing": _timing_rows_from_result_records(available_records),
    }


def _run_annotation_run_impl(
    *,
    config: AnnotateConfig,
    run_root: Path = DEFAULT_ANNOTATE_RUN_ROOT,
    run_id: str | None = None,
    start: int = 0,
    limit: int | None = None,
    workflow_mode: str = "full",
    label_filter: str = "all",
    shard_size: int | None = None,
    max_shards: int | None = None,
    resume: bool = False,
    max_workers: int | None = None,
    trace_output: Path | None = None,
    agent_io_mode: str = "none",
    debug_force_full_trace: bool = False,
    progress_stream: TextIO | None = None,
    progress_enabled: bool | None = None,
    run_log_enabled: bool | None = None,
    _monitor_holder: list[AnnotationRunMonitor] | None = None,
) -> dict[str, Any]:
    if workflow_mode not in ANNOTATION_WORKFLOW_MODES:
        raise ValueError(f"Unsupported workflow_mode: {workflow_mode}")
    agent_io_mode = normalize_agent_io_mode(agent_io_mode)
    active_shard_size = config.runtime.shard_size if shard_size is None else shard_size
    active_max_workers = config.runtime.max_workers if max_workers is None else max_workers
    if active_shard_size < 1:
        raise ValueError(f"shard_size must be >= 1, got {active_shard_size}.")
    if active_max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {active_max_workers}.")

    active_run_id = run_id or _default_run_id()
    run_dir = Path(run_root) / active_run_id
    run_state_path = run_dir / "run_state.json"
    current_run_config = _build_run_config(
        run_id=active_run_id,
        config=config,
        workflow_mode=workflow_mode,
        label_filter=label_filter,
        start=start,
        limit=limit,
        shard_size=active_shard_size,
        max_shards=max_shards,
        max_workers=active_max_workers,
        trace_output=trace_output,
        agent_io_mode=agent_io_mode,
    )

    if run_dir.exists() and not resume and any(run_dir.iterdir()):
        raise ValueError(f"Run directory already exists; use --resume or a new --run-id: {run_dir}")

    dataset = load_from_disk(str(config.input_path))
    previous_run_state = _read_json(run_state_path) if resume and run_state_path.exists() else None
    if (
        previous_run_state is not None
        and previous_run_state.get("schema_version")
        != ANNOTATION_RUN_STATE_SCHEMA_VERSION
    ):
        raise ValueError(
            "Cannot resume an annotate run created with an obsolete result protocol; "
            "start a new run_id."
        )
    previous_shards_by_id = {
        int(item["shard_id"]): item
        for item in (previous_run_state or {}).get("shard_states", [])
        if isinstance(item, dict) and "shard_id" in item
    }

    if previous_run_state is not None:
        existing_run_config = dict(previous_run_state.get("run_config") or {})
        if not existing_run_config:
            existing_run_config = {
                key: previous_run_state.get(key)
                for key in [
                    "run_id",
                    "dataset",
                    "workflow_mode",
                    "label_filter",
                    "start",
                    "limit",
                    "shard_size",
                    "max_shards",
                    "max_workers",
                    "trace_output",
                    "agent_io_mode",
                    "config_fingerprint",
                    "annotation_contract_fingerprint",
                    "cwe_artifact_fingerprint",
                ]
            }
        _assert_resume_config_compatible(
            existing=existing_run_config,
            current=current_run_config,
        )
        manifest = list(previous_run_state.get("manifest") or [])
        if not manifest:
            raise ValueError(f"Cannot resume run without manifest in {run_state_path}.")
        run_config = existing_run_config
    elif resume and run_dir.exists():
        raise ValueError(
            f"Cannot resume diagvul annotate run-batch without {run_state_path}."
        )
    else:
        manifest = _build_manifest(
            dataset=dataset,
            run_id=active_run_id,
            start=start,
            limit=limit,
            label_filter=label_filter,
            shard_size=active_shard_size,
            max_shards=max_shards,
        )
        run_config = {
            **current_run_config,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "selected_samples": len(manifest),
        }
    shards = _group_manifest_by_shard(manifest)
    observability = getattr(config, "observability", None)
    monitor = (
        AnnotationRunMonitor(
            config=observability,
            run_id=active_run_id,
            total_samples=len(manifest),
            total_shards=len(shards),
            run_state_path=run_state_path,
            progress_stream=progress_stream,
            resume=resume,
            progress_enabled=progress_enabled,
            run_log_enabled=run_log_enabled,
        )
        if observability is not None
        else None
    )
    if monitor is not None:
        if _monitor_holder is not None:
            _monitor_holder.append(monitor)
        monitor.start()
    monitor_outputs = monitor.output_paths() if monitor is not None else {}

    run_outputs = {
        **dict((previous_run_state or {}).get("outputs") or {}),
        "run_state": str(run_state_path),
        "all_results": str(run_dir / "all_results.jsonl"),
        "shards": str(run_dir / "shards"),
        **monitor_outputs,
    }
    running_run_state = {
        **run_config,
        "schema_version": ANNOTATION_RUN_STATE_SCHEMA_VERSION,
        "run_dir": str(run_dir),
        "status": "running",
        "ok": False,
        "run_config": run_config,
        "manifest": manifest,
        # Keep completed historical shard telemetry durable while a resumed shard
        # is in flight. Otherwise a second interruption can erase old timing and
        # error rows even though the corresponding result files remain complete.
        "shard_states": list((previous_run_state or {}).get("shard_states") or []),
        "outputs": run_outputs,
    }
    _write_json(run_state_path, running_run_state)

    executed_shards = 0
    skipped_shards = 0
    shard_states: list[dict[str, Any]] = []
    aborted_shard_state: dict[str, Any] | None = None
    run_started_monotonic = time.perf_counter()

    def checkpoint_shard_states() -> None:
        checkpoint_by_id = dict(previous_shards_by_id)
        checkpoint_by_id.update(
            {
                int(state["shard_id"]): state
                for state in shard_states
                if isinstance(state, dict) and "shard_id" in state
            }
        )
        _write_json(
            run_state_path,
            {
                **running_run_state,
                "checkpointed_at": datetime.now().isoformat(timespec="seconds"),
                "shard_states": [
                    checkpoint_by_id[shard_id]
                    for shard_id in sorted(checkpoint_by_id)
                ],
            },
        )

    checkpoint_groups: list[AnnotationCheckpointGroup] = []
    shard_items_by_id = {shard_id: items for shard_id, items in shards}
    for shard_id, items in shards:
        shard_name = f"shard_{shard_id:05d}"
        shard_dir = run_dir / "shards" / shard_name
        result_jsonl = shard_dir / "results.jsonl"
        dataset_records_jsonl = shard_dir / ANNOTATE_DATASET_RECORDS_FILENAME
        expected_sample_ids = [str(item["sample_id"]) for item in items]
        complete_records = (
            complete_shard_records(
                kind="results",
                path=result_jsonl,
                expected_sample_ids=expected_sample_ids,
            )
            if resume
            else None
        )
        complete_dataset_records = (
            complete_shard_records(
                kind="dataset",
                path=dataset_records_jsonl,
                expected_sample_ids=expected_sample_ids,
            )
            if resume
            else None
        )
        previous_shard_state = previous_shards_by_id.get(shard_id)
        reconstructable_without_state = (
            complete_records is not None
            and all(
                record.get("execution") == "completed"
                and record.get("decision") != "review"
                for record in complete_records
            )
        )
        if (
            complete_records is not None
            and complete_dataset_records is not None
            and (
                previous_shard_state is not None
                or reconstructable_without_state
            )
        ):
            skipped_shards += 1
            reconstruction_rows = (
                _load_shard_rows(dataset, items)
                if previous_shard_state is None
                else None
            )
            shard_states.append(
                _skipped_shard_state(
                    previous=previous_shard_state,
                    shard_id=shard_id,
                    samples=len(items),
                    result_jsonl=result_jsonl,
                    records=complete_records,
                    rows=reconstruction_rows,
                )
            )
            if monitor is not None:
                monitor.emit(
                    "shard_skipped",
                    shard_id=shard_id,
                    shard_number=shard_id + 1,
                    result_jsonl=str(result_jsonl),
                    records=complete_records,
                )
            if progress_stream is not None and monitor is None:
                print(f"annotate_run_skipped={shard_name}", file=progress_stream, flush=True)
            continue

        rows = _load_shard_rows(dataset, items)
        partial_state_path = shard_dir / PARTIAL_SHARD_STATE_FILENAME
        partial_contract = partial_shard_contract(
            run_id=active_run_id,
            shard_id=shard_id,
            workflow_mode=workflow_mode,
            run_config=run_config,
            expected_sample_ids=expected_sample_ids,
        )
        resume_result_records, resume_dataset_records = (
            partial_shard_resume_records(
                result_jsonl=result_jsonl,
                dataset_records_jsonl=dataset_records_jsonl,
                partial_state_path=partial_state_path,
                rows=rows,
                expected_sample_ids=expected_sample_ids,
                expected_contract=partial_contract,
            )
        )
        shard_trace_output = trace_output / shard_name if trace_output is not None else None
        checkpoint_groups.append(
            AnnotationCheckpointGroup(
                group_id=shard_id,
                rows=rows,
                result_jsonl=result_jsonl,
                dataset_records_jsonl=dataset_records_jsonl,
                resume_result_records=resume_result_records,
                resume_dataset_records=resume_dataset_records,
                trace_output=shard_trace_output,
            )
        )
        if monitor is not None:
            monitor.raise_if_failed()
            monitor.emit(
                "shard_queued",
                shard_id=shard_id,
                shard_number=shard_id + 1,
                samples=len(items),
                result_jsonl=str(result_jsonl),
                reused=len(resume_result_records),
                retry=len(items) - len(resume_result_records),
                records=resume_result_records,
            )
        if progress_stream is not None and monitor is None:
            print(
                f"annotate_run_queued={shard_name} "
                f"reused={len(resume_result_records)} "
                f"retry={len(items) - len(resume_result_records)}",
                file=progress_stream,
                flush=True,
            )

    if shard_states:
        checkpoint_shard_states()
    executed_shards = len(checkpoint_groups)
    if checkpoint_groups:
        rolling_rows = sum(len(group.rows) for group in checkpoint_groups)
        rolling_reused = sum(
            len(group.resume_result_records) for group in checkpoint_groups
        )
        first_shard = min(group.group_id for group in checkpoint_groups) + 1
        last_shard = max(group.group_id for group in checkpoint_groups) + 1
        if monitor is not None:
            monitor.raise_if_failed()
            monitor.emit(
                "rolling_dispatch_started",
                first_shard=first_shard,
                last_shard=last_shard,
                physical_shards=len(checkpoint_groups),
                samples=rolling_rows,
                reused=rolling_reused,
                retry=rolling_rows - rolling_reused,
                workers=active_max_workers,
            )
        if progress_stream is not None and monitor is None:
            print(
                "annotate_run_rolling_started="
                f"{first_shard}-{last_shard} "
                f"samples={rolling_rows} reused={rolling_reused} "
                f"retry={rolling_rows - rolling_reused} "
                f"workers={active_max_workers}",
                file=progress_stream,
                flush=True,
            )
        batch_summary = run_annotation_workflow_rolling(
            config=_config_with_output_root(config, run_dir),
            checkpoint_groups=checkpoint_groups,
            workflow_mode=workflow_mode,
            max_workers=active_max_workers,
            agent_io_mode=agent_io_mode,
            debug_force_full_trace=debug_force_full_trace,
            progress_stream=None if monitor is not None else progress_stream,
            monitor=monitor,
            selection={
                "kind": "annotate_run_rolling",
                "run_id": active_run_id,
                "shard_ids": [
                    group.group_id for group in checkpoint_groups
                ],
                "label_filter": label_filter,
            },
        )
        if monitor is not None:
            monitor.raise_if_failed()
        group_summaries = dict(
            batch_summary.get("checkpoint_group_summaries") or {}
        )
        batch_aborted = (
            str(batch_summary.get("status") or "") == "aborted_circuit_breaker"
        )
        breaker_sample_id = str(
            (batch_summary.get("circuit_breaker") or {}).get("sample_id") or ""
        )
        breaker_shard_id = next(
            (
                int(item["shard_id"])
                for item in manifest
                if str(item["sample_id"]) == breaker_sample_id
            ),
            checkpoint_groups[0].group_id if batch_aborted else -1,
        )
        for group in checkpoint_groups:
            shard_id = group.group_id
            items = shard_items_by_id[shard_id]
            expected_sample_ids = [str(item["sample_id"]) for item in items]
            group_summary = group_summaries.get(str(shard_id))
            if not isinstance(group_summary, dict):
                raise ValueError(
                    f"Rolling annotation omitted summary for shard {shard_id}."
                )
            shard_state = _shard_state_from_batch(
                run_id=active_run_id,
                shard_id=shard_id,
                samples=len(items),
                result_jsonl=group.result_jsonl,
                batch_summary=group_summary,
            )
            available_records = available_shard_records(
                kind="results",
                path=group.result_jsonl,
                expected_sample_ids=expected_sample_ids,
            )
            complete_records = complete_shard_records(
                kind="results",
                path=group.result_jsonl,
                expected_sample_ids=expected_sample_ids,
            )
            complete_dataset_records = complete_shard_records(
                kind="dataset",
                path=group.dataset_records_jsonl,
                expected_sample_ids=expected_sample_ids,
            )
            if complete_records is None or complete_dataset_records is None:
                if not batch_aborted:
                    raise ValueError(
                        f"Rolling execution finished without complete paired "
                        f"outputs for shard {shard_id}."
                    )
                shard_state["status"] = "aborted_circuit_breaker"
                if aborted_shard_state is None:
                    aborted_shard_state = shard_state
            elif batch_aborted and shard_id == breaker_shard_id:
                shard_state["status"] = "aborted_circuit_breaker"
                if aborted_shard_state is None:
                    aborted_shard_state = shard_state
            else:
                shard_state["status"] = "completed"
            shard_states.append(shard_state)
            checkpoint_shard_states()
            if monitor is not None:
                monitor.emit(
                    "shard_completed",
                    shard_id=shard_id,
                    shard_number=shard_id + 1,
                    processed=int(shard_state.get("processed") or 0),
                    errors=int(shard_state.get("error_count") or 0),
                    records=available_records,
                )
            if progress_stream is not None and monitor is None:
                print(
                    f"annotate_run_completed=shard_{shard_id:05d} "
                    f"processed={len(available_records)} "
                    f"status={shard_state['status']}",
                    file=progress_stream,
                    flush=True,
                )

    merge_summary, dataset_record_summary = merge_shard_outputs(
        manifest=manifest,
        shards=shards,
        run_dir=run_dir,
        shard_states=shard_states,
        allow_partial=aborted_shard_state is not None,
    )
    batch_error_count = sum(
        int(summary.get("error_count") or 0)
        for summary in shard_states
    )
    batch_ok = all(
        bool(summary.get("ok", True))
        for summary in shard_states
    )
    tables = _write_run_tables(
        run_dir=run_dir,
        manifest=manifest,
        records=merge_summary["records"],
        shard_states=shard_states,
    )
    result_sample_ids = {str(record.get("id")) for record in merge_summary["records"]}
    stats_manifest = [
        item
        for item in manifest
        if str(item["sample_id"]) in result_sample_ids
    ]
    stats_summary = build_annotation_run_stats(
        run_dir=run_dir,
        manifest=stats_manifest,
        records=merge_summary["records"],
        timing_rows=tables["timing_rows"],
        error_rows=tables["error_rows"],
        cwe_timing_rows=tables["cwe_timing_rows"],
    )
    duration_ms = round(
        (time.perf_counter() - run_started_monotonic) * 1000,
        3,
    )
    outputs = {
        "run_state": str(run_state_path),
        "all_results": str(merge_summary["all_results"]),
        "dataset_records_jsonl": str(dataset_record_summary["dataset_records_jsonl"]),
        "review_csv": str(tables["review_csv"]),
        "errors_csv": str(tables["errors_csv"]),
        "error_summary_csv": str(tables["error_summary_csv"]),
        "timing_csv": str(tables["timing_csv"]),
        "cwe_timing_csv": str(tables["cwe_timing_csv"]),
        "stats_summary": stats_summary["outputs"]["stats_summary"],
        "outcome_overview_png": stats_summary["outputs"]["outcome_overview_png"],
        "workflow_health_png": stats_summary["outputs"]["workflow_health_png"],
        "cwe_retrieval_health_png": stats_summary["outputs"]["cwe_retrieval_health_png"],
        "shards": str(run_dir / "shards"),
        **monitor_outputs,
    }
    run_status = (
        "aborted_circuit_breaker"
        if aborted_shard_state is not None
        else "completed"
    )
    run_state = {
        "schema_version": ANNOTATION_RUN_STATE_SCHEMA_VERSION,
        "status": run_status,
        "ok": bool(
            run_status == "completed"
            and batch_ok
            and merge_summary["failed_count"] == 0
        ),
        "run_id": active_run_id,
        "run_dir": str(run_dir),
        "dataset": str(config.input_path),
        "workflow_mode": workflow_mode,
        "label_filter": label_filter,
        "start": start,
        "limit": limit,
        "shard_size": active_shard_size,
        "max_workers": active_max_workers,
        "resume": resume,
        "trace_enabled": trace_output is not None,
        "agent_io_mode": agent_io_mode,
        "selected_samples": len(manifest),
        "processed_samples": merge_summary["result_count"],
        "unprocessed_samples": merge_summary["missing_count"],
        "shards": len(shards),
        "executed_shards": executed_shards,
        "skipped_shards": skipped_shards,
        "duration_ms": duration_ms,
        "batch_error_count": batch_error_count,
        "decision_counts": merge_summary["decision_counts"],
        "outcome_counts": merge_summary["outcome_counts"],
        "error_count": merge_summary["failed_count"],
        "review_count": merge_summary["review_count"],
        "failed_count": merge_summary["failed_count"],
        "aborted_shard_id": aborted_shard_state.get("shard_id")
        if aborted_shard_state is not None
        else None,
        "circuit_breaker": aborted_shard_state.get("circuit_breaker")
        if aborted_shard_state is not None
        else None,
        "outputs": outputs,
        "run_config": run_config,
        "manifest": manifest,
        "shard_states": shard_states,
    }
    _write_json(run_state_path, run_state)
    if monitor is not None:
        monitor.finish(
            status=run_status,
            reason=(
                "all_selected_samples_processed"
                if run_status == "completed"
                else "circuit_breaker:"
                + str((run_state.get("circuit_breaker") or {}).get("reason") or "unknown")
            ),
        )
    public_summary = {
        key: value
        for key, value in run_state.items()
        if key not in {"manifest", "shard_states"}
    }
    return public_summary


def _mark_run_terminal_error(
    *,
    run_state_path: Path,
    error: BaseException,
) -> None:
    if not run_state_path.is_file():
        return
    run_state = _read_json(run_state_path)
    interrupted = isinstance(error, (KeyboardInterrupt, SystemExit))
    run_state.update(
        {
            "status": "interrupted" if interrupted else "failed",
            "ok": False,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "terminal_error": {
                "error_type": type(error).__name__,
                "message": str(error),
            },
        }
    )
    _write_json(run_state_path, run_state)


def run_annotation_run(
    *,
    config: AnnotateConfig,
    run_root: Path = DEFAULT_ANNOTATE_RUN_ROOT,
    run_id: str | None = None,
    start: int = 0,
    limit: int | None = None,
    workflow_mode: str = "full",
    label_filter: str = "all",
    shard_size: int | None = None,
    max_shards: int | None = None,
    resume: bool = False,
    max_workers: int | None = None,
    trace_output: Path | None = None,
    agent_io_mode: str = "none",
    debug_force_full_trace: bool = False,
    progress_stream: TextIO | None = None,
    progress_enabled: bool | None = None,
    run_log_enabled: bool | None = None,
) -> dict[str, Any]:
    active_run_id = run_id or _default_run_id()
    run_state_path = Path(run_root) / active_run_id / "run_state.json"
    monitor_holder: list[AnnotationRunMonitor] = []
    try:
        with _finalizable_termination_signals():
            return _run_annotation_run_impl(
                config=config,
                run_root=run_root,
                run_id=active_run_id,
                start=start,
                limit=limit,
                workflow_mode=workflow_mode,
                label_filter=label_filter,
                shard_size=shard_size,
                max_shards=max_shards,
                resume=resume,
                max_workers=max_workers,
                trace_output=trace_output,
                agent_io_mode=agent_io_mode,
                debug_force_full_trace=debug_force_full_trace,
                progress_stream=progress_stream,
                progress_enabled=progress_enabled,
                run_log_enabled=run_log_enabled,
                _monitor_holder=monitor_holder,
            )
    except BaseException as exc:
        try:
            _mark_run_terminal_error(
                run_state_path=run_state_path,
                error=exc,
            )
        except Exception as state_exc:
            exc.add_note(f"Failed to finalize {run_state_path}: {state_exc}")
        if monitor_holder:
            try:
                monitor_holder[0].finish(
                    status=(
                        "interrupted"
                        if isinstance(exc, (KeyboardInterrupt, SystemExit))
                        else "failed"
                    ),
                    reason=f"{type(exc).__name__}: {exc}",
                    error=exc,
                    raise_on_failure=False,
                )
            except Exception as monitor_exc:
                exc.add_note(f"Failed to finalize run monitor: {monitor_exc}")
        raise


def _resolve_run_output_path(run_dir: Path, value: Any, *, default_name: str) -> Path:
    if value:
        path = Path(str(value))
        if path.exists():
            return path
        if not path.is_absolute():
            candidate = run_dir / path.name
            if candidate.exists():
                return candidate
        return path
    return run_dir / default_name


def export_annotation_run_dataset(
    *,
    run_dir: Path,
    output_path: Path,
    policy: str = "accepted-only",
    summary_path: Path | None = None,
    include_manual_quality_excluded: bool = False,
) -> dict[str, Any]:
    if policy not in ANNOTATED_DATASET_EXPORT_POLICIES:
        raise ValueError(
            "Unsupported annotated dataset export policy: "
            f"{policy!r}. Expected one of {sorted(ANNOTATED_DATASET_EXPORT_POLICIES)}."
        )
    run_state_path = run_dir / "run_state.json"
    if not run_state_path.is_file():
        raise FileNotFoundError(f"Annotation run_state.json not found: {run_state_path}")
    run_state = _read_json(run_state_path)
    outputs = run_state.get("outputs") or {}
    records_path = _resolve_run_output_path(
        run_dir,
        outputs.get("dataset_records_jsonl"),
        default_name=ANNOTATE_DATASET_RECORDS_FILENAME,
    )
    if not records_path.is_file():
        raise FileNotFoundError(
            "Annotation dataset records JSONL not found. "
            f"Expected {records_path}. Start a new diagvul annotate run-batch with the "
            "current code, then export again."
        )
    records = _read_jsonl(records_path)
    results_path = _resolve_run_output_path(
        run_dir,
        outputs.get("all_results"),
        default_name="all_results.jsonl",
    )
    if not results_path.is_file():
        raise FileNotFoundError(f"Annotation results JSONL not found: {results_path}")
    results_by_id = {str(item.get("id")): item for item in _read_jsonl(results_path)}
    if len(results_by_id) != len(records):
        raise ValueError("Annotation results and dataset records are not one-to-one.")
    manual_excluded_ids = {
        str(sample_id)
        for sample_id in run_state.get("manual_quality_excluded_sample_ids") or []
    }
    eligible_records = (
        records
        if include_manual_quality_excluded
        else [record for record in records if str(record.get("id")) not in manual_excluded_ids]
    )
    eligible_results = [results_by_id[str(record.get("id"))] for record in eligible_records]
    filtered_records, filtered_results = filter_annotated_dataset_records(
        eligible_records,
        policy=policy,
        result_records=eligible_results,
    )
    if not filtered_records:
        raise ValueError(
            "No annotated dataset records matched export policy "
            f"{policy!r}; input_records={len(records)}."
        )
    active_summary_path = summary_path or output_path.parent / f"{output_path.name}_summary.json"
    export_records = prepare_annotated_dataset_export_records(
        filtered_records,
        policy=policy,
        result_records=filtered_results,
    )
    dataset_summary = write_annotated_dataset(
        output_path=output_path,
        records=export_records,
        summary_path=active_summary_path,
    )
    source_decisions, source_outcomes = count_result_outcomes(
        results_by_id[str(record.get("id"))] for record in records
    )
    exported_decisions, exported_outcomes = count_result_outcomes(filtered_results)
    dataset_summary.update(
        {
            "schema_version": "flow4.annotation_dataset_export.v3",
            "output": str(output_path),
            "run_dir": str(run_dir),
            "run_id": str(run_state.get("run_id") or run_dir.name),
            "records_jsonl": str(records_path),
            "policy": policy,
            "input_records": len(records),
            "manual_quality_excluded_records": len(records) - len(eligible_records),
            "include_manual_quality_excluded": include_manual_quality_excluded,
            "exported_records": len(filtered_records),
            "source_decision_counts": source_decisions,
            "source_outcome_counts": source_outcomes,
            "exported_decision_counts": exported_decisions,
            "exported_outcome_counts": exported_outcomes,
        }
    )
    _write_json(active_summary_path, dataset_summary)
    return {
        "schema_version": "flow4.annotation_dataset_export.v3",
        "ok": True,
        "run_dir": str(run_dir),
        "run_id": str(run_state.get("run_id") or run_dir.name),
        "policy": policy,
        "input_records": len(records),
        "manual_quality_excluded_records": len(records) - len(eligible_records),
        "include_manual_quality_excluded": include_manual_quality_excluded,
        "exported_records": len(filtered_records),
        "outputs": {
            "dataset": str(output_path),
            "summary": str(active_summary_path),
            "records_jsonl": str(records_path),
        },
        "dataset_summary": dataset_summary,
    }
