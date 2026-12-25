from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

from diagvul.annotate.runs.artifact_io import json_default, write_csv
from diagvul.annotate.runs.logging import classify_error
from diagvul.annotate.runs.metrics import percentile


def _short_text(value: Any, *, limit: int = 500) -> str:
    if value in (None, "", [], {}):
        return ""
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False, default=json_default)
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return f"{text[: limit - 3]}..."


def _bool_text(value: Any) -> str:
    return "true" if bool(value) else "false"


def error_csv_rows(shard_states: list[dict[str, Any]]) -> list[dict[str, str]]:
    rows_by_sample: dict[str, dict[str, str]] = {}

    def root_cause_priority(row: dict[str, str]) -> int:
        error_type = row.get("error_type") or ""
        if error_type in {"AgentInvocationError", "InvalidAgentOutput"}:
            return 40
        if error_type and error_type != "SkippedDueToDependencyError":
            return 30
        if error_type == "SkippedDueToDependencyError":
            return 10
        if row.get("stop_node"):
            return 5
        return 0

    for shard_state in shard_states:
        for error in shard_state.get("errors") or []:
            if not isinstance(error, dict):
                continue
            sample_id = str(error.get("sample_id") or "")
            if not sample_id:
                continue
            row = {
                "sample_id": sample_id,
                "stop_node": str(
                    error.get("agent_role")
                    or error.get("agent")
                    or error.get("gate")
                    or error.get("stop_node")
                    or ""
                ),
                "error_type": str(error.get("error_type") or ""),
                "message": _short_text(error.get("message")),
            }
            row["error_category"] = classify_error(
                error_type=row["error_type"],
                message=row["message"],
                node=row["stop_node"],
            )
            existing = rows_by_sample.get(sample_id)
            if existing is None:
                rows_by_sample[sample_id] = row
            elif root_cause_priority(row) > root_cause_priority(existing):
                rows_by_sample[sample_id] = row
    return list(rows_by_sample.values())


def error_summary_csv_rows(
    error_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    counts = Counter(
        (
            str(row.get("stop_node") or "workflow"),
            str(row.get("error_category") or "other"),
            str(row.get("error_type") or "UnknownError"),
        )
        for row in error_rows
    )
    return [
        {
            "stop_node": stop_node,
            "error_category": error_category,
            "error_type": error_type,
            "count": count,
        }
        for (stop_node, error_category, error_type), count in sorted(
            counts.items(),
            key=lambda item: (-item[1], *item[0]),
        )
    ]


def review_csv_rows(
    *,
    manifest: list[dict[str, Any]],
    records: list[dict[str, Any]],
    shard_states: list[dict[str, Any]],
) -> list[dict[str, str]]:
    manifest_by_sample = {str(item["sample_id"]): item for item in manifest}
    queue_by_sample: dict[str, dict[str, Any]] = {}
    for shard_state in shard_states:
        for item in shard_state.get("review_queue") or []:
            if isinstance(item, dict):
                queue_by_sample.setdefault(str(item.get("sample_id") or ""), item)

    rows: list[dict[str, str]] = []
    for record in records:
        if record.get("decision") != "review":
            continue
        sample_id = str(record.get("id") or "")
        manifest_item = manifest_by_sample.get(sample_id, {})
        if sample_id in queue_by_sample:
            item = queue_by_sample[sample_id]
            rows.append(
                {
                    "sample_id": sample_id,
                    "label": _bool_text(manifest_item.get("label")),
                    "stop_node": str(record.get("stop_node") or ""),
                    "decision": str(
                        item.get("verifier_decision")
                        or item.get("decision")
                        or item.get("status")
                        or item.get("conflict_type")
                        or "review"
                    ),
                    "reason": _short_text(
                        item.get("reason")
                        or item.get("message")
                        or item.get("conflict_type")
                        or ""
                    ),
                }
            )
            continue
        raise ValueError(
            f"Review annotation record for sample {sample_id!r} is missing a "
            "matching review_queue item."
        )
    return rows


def timing_csv_rows(shard_states: list[dict[str, Any]]) -> list[dict[str, Any]]:
    timing_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for shard_state in shard_states:
        for item in shard_state.get("timing") or []:
            if not isinstance(item, dict):
                continue
            agent = str(item.get("agent") or "")
            model = str(item.get("model") or "")
            calls = int(item.get("calls") or 0)
            total_ms = float(item.get("total_ms") or 0.0)
            key = (agent, model)
            row = timing_by_key.setdefault(
                key,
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
            row["calls"] += calls
            row["total_ms"] += total_ms
            row["model_calls"] += int(item.get("model_calls") or 0)
            row["physical_attempts"] += int(item.get("physical_attempts") or 0)
            row["transport_retries"] += int(item.get("transport_retries") or 0)
            row["transport_failed_attempts"] += int(
                item.get("transport_failed_attempts") or 0
            )
            row["transport_retry_wait_ms"] += float(
                item.get("transport_retry_wait_ms") or 0.0
            )
            row["usage_available_calls"] += int(
                item.get("usage_available_calls") or 0
            )
            row["usage_missing_calls"] += int(item.get("usage_missing_calls") or 0)
            for field in ["input_tokens", "output_tokens", "total_tokens"]:
                value = item.get(field)
                if value is not None:
                    row[field] += int(value)
                    row[f"{field}_observed"] = True
    rows: list[dict[str, Any]] = []
    for _key, row in sorted(timing_by_key.items()):
        calls = int(row["calls"])
        total_ms = round(float(row["total_ms"]), 3)
        rows.append(
            {
                "agent": row["agent"],
                "model": row["model"],
                "calls": calls,
                "total_ms": total_ms,
                "avg_ms": round(total_ms / calls, 3) if calls else 0.0,
                "model_calls": row["model_calls"],
                "physical_attempts": row["physical_attempts"],
                "transport_retries": row["transport_retries"],
                "transport_failed_attempts": row["transport_failed_attempts"],
                "transport_retry_wait_ms": round(
                    row["transport_retry_wait_ms"],
                    3,
                ),
                "usage_status": (
                    "unavailable"
                    if not row["usage_available_calls"]
                    else "partial"
                    if row["usage_missing_calls"]
                    else "available"
                ),
                "usage_available_calls": row["usage_available_calls"],
                "usage_missing_calls": row["usage_missing_calls"],
                "input_tokens": row["input_tokens"]
                if row["input_tokens_observed"]
                else None,
                "output_tokens": row["output_tokens"]
                if row["output_tokens_observed"]
                else None,
                "total_tokens": row["total_tokens"]
                if row["total_tokens_observed"]
                else None,
                "avg_total_tokens": round(row["total_tokens"] / calls, 3)
                if calls and row["total_tokens_observed"]
                else None,
            }
        )
    return rows


def cwe_timing_csv_rows(
    records: list[dict[str, Any]], *, strip_stage: bool = True,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        for metric in record.get("substage_metrics") or []:
            if (
                not isinstance(metric, dict)
                or metric.get("agent") != "cwe_candidate_validator"
            ):
                continue
            stage = str(metric.get("stage") or "")
            if strip_stage:
                stage = stage.strip()
            if not stage:
                raise ValueError(
                    f"CWE substage metric missing stage for sample {record.get('id')}."
                )
            grouped[stage].append(metric)
    rows: list[dict[str, Any]] = []
    for stage, metrics in sorted(grouped.items()):
        durations = [float(item.get("duration_ms") or 0.0) for item in metrics]
        usages = [item.get("token_usage") or {} for item in metrics]
        model_calls = sum(int(item.get("model_calls") or 0) for item in usages)
        available_calls = sum(
            int(item.get("usage_available_calls") or 0) for item in usages
        )
        missing_calls = sum(
            int(item.get("usage_missing_calls") or 0) for item in usages
        )

        def token_total(field: str) -> int | None:
            values = [
                item.get(field) for item in usages if item.get(field) is not None
            ]
            return sum(int(value) for value in values) if values else None

        rows.append(
            {
                "stage": stage,
                "calls": len(metrics),
                "error_count": sum(item.get("status") == "error" for item in metrics),
                "total_ms": round(sum(durations), 3),
                "avg_ms": round(sum(durations) / len(durations), 3),
                "p50_ms": round(percentile(durations, 0.50), 3),
                "p95_ms": round(percentile(durations, 0.95), 3),
                "max_ms": round(max(durations), 3),
                "avg_queue_wait_ms": round(
                    sum(float(item.get("queue_wait_ms") or 0.0) for item in metrics)
                    / len(metrics),
                    3,
                ),
                "avg_provider_ms": round(
                    sum(float(item.get("provider_ms") or 0.0) for item in metrics)
                    / len(metrics),
                    3,
                ),
                "request_count": sum(
                    int(item.get("request_count") or 0) for item in metrics
                ),
                "model_calls": model_calls,
                "usage_status": (
                    "unavailable"
                    if not available_calls
                    else "partial"
                    if missing_calls
                    else "available"
                ),
                "input_tokens": token_total("input_tokens"),
                "output_tokens": token_total("output_tokens"),
                "total_tokens": token_total("total_tokens"),
            }
        )
    return rows


def write_run_tables(
    *,
    run_dir: Path,
    manifest: list[dict[str, Any]],
    records: list[dict[str, Any]],
    shard_states: list[dict[str, Any]],
) -> dict[str, Any]:
    review_csv = run_dir / "review.csv"
    errors_csv = run_dir / "errors.csv"
    error_summary_csv = run_dir / "error_summary.csv"
    timing_csv = run_dir / "timing.csv"
    cwe_timing_csv = run_dir / "cwe_timing.csv"
    review_rows = review_csv_rows(
        manifest=manifest,
        records=records,
        shard_states=shard_states,
    )
    error_rows = error_csv_rows(shard_states)
    error_summary_rows = error_summary_csv_rows(error_rows)
    timing_rows = timing_csv_rows(shard_states)
    cwe_timing_rows = cwe_timing_csv_rows(records)
    write_csv(
        review_csv,
        fieldnames=["sample_id", "label", "stop_node", "decision", "reason"],
        rows=review_rows,
    )
    write_csv(
        errors_csv,
        fieldnames=[
            "sample_id",
            "stop_node",
            "error_category",
            "error_type",
            "message",
        ],
        rows=error_rows,
    )
    write_csv(
        error_summary_csv,
        fieldnames=["stop_node", "error_category", "error_type", "count"],
        rows=error_summary_rows,
    )
    write_csv(
        timing_csv,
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
    write_csv(
        cwe_timing_csv,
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
    return {
        "review_csv": review_csv,
        "errors_csv": errors_csv,
        "error_summary_csv": error_summary_csv,
        "timing_csv": timing_csv,
        "cwe_timing_csv": cwe_timing_csv,
        "review_rows": review_rows,
        "error_rows": error_rows,
        "error_summary_rows": error_summary_rows,
        "timing_rows": timing_rows,
        "cwe_timing_rows": cwe_timing_rows,
    }
