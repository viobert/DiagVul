from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from diagvul.annotate.result_protocol import (
    COMPLETED_DECISION_ORDER,
    OUTCOME_ORDER,
    result_outcome,
)
from diagvul.annotate.runs.artifact_io import write_json
from diagvul.annotate.runs.metrics import percentile as _percentile


OUTCOME_KEYS = {
    "accepted": "A",
    "rejected": "R",
    "review": "V",
    "excluded": "Ex",
    "error": "Error",
}
LABEL_ORDER = ["vul", "nonvul"]
OUTCOME_COLORS = {
    "accepted": "#2f8f5b",
    "rejected": "#c44e52",
    "review": "#d98c26",
    "excluded": "#7b61a8",
    "error": "#4c4c4c",
}
HEALTH_COLORS = {
    "stops": "#8E8BFE",
    "runtime": "#FEA3A2",
    "tokens": "#73C8A9",
    "errors": "#F6C85F",
}


def _label_key(value: Any) -> str:
    return "vul" if bool(value) else "nonvul"


def _empty_outcome_counts() -> dict[str, int]:
    return {outcome: 0 for outcome in OUTCOME_ORDER}


def _outcome_key(record: dict[str, Any]) -> str:
    if "execution" not in record:
        raise ValueError(
            f"Annotation record for sample {record.get('id')} is missing `execution`."
        )
    try:
        return result_outcome(record)
    except ValueError as exc:
        raise ValueError(
            f"Invalid annotation outcome for sample {record.get('id')}: {exc}"
        ) from exc


def _stop_node_key(record: dict[str, Any]) -> str:
    stop_node = str(record.get("stop_node") or "")
    if stop_node:
        return stop_node
    if _outcome_key(record) == "error":
        return "error"
    raise ValueError(
        f"Completed annotation record for sample {record.get('id')} is missing "
        "`stop_node`."
    )


def _plot_imports() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Annotation stats PNG generation requires matplotlib. "
            "Install matplotlib in the project environment or disable stats generation."
        ) from exc
    return plt


def _bar_label(ax: Any, *, x: float, value: float, text: str, max_value: float) -> None:
    y = value + max(max_value * 0.025, 0.08)
    ax.text(x, y, text, ha="center", va="bottom", fontsize=8, color="#222222")


def _write_outcome_overview_png(
    *,
    path: Path,
    outcome_by_label: dict[str, dict[str, int]],
    label_counts: dict[str, int],
    total_samples: int,
) -> None:
    plt = _plot_imports()
    path.parent.mkdir(parents=True, exist_ok=True)

    max_count = max(
        [1]
        + [
            outcome_by_label[label][outcome]
            for label in LABEL_ORDER
            for outcome in OUTCOME_ORDER
        ]
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180, sharey=True)
    for ax, label in zip(axes, LABEL_ORDER):
        counts = outcome_by_label[label]
        values = [counts[outcome] for outcome in OUTCOME_ORDER]
        bars = ax.bar(
            range(len(OUTCOME_ORDER)),
            values,
            color=[OUTCOME_COLORS[outcome] for outcome in OUTCOME_ORDER],
            edgecolor="#333333",
            linewidth=0.5,
        )
        label_total = int(label_counts.get(label, 0))
        label_percent = label_total / total_samples * 100 if total_samples else 0.0
        ax.set_title("Vul samples" if label == "vul" else "Non-vul samples")
        ax.text(
            0.98,
            0.96,
            f"total = {label_total}\n{label_percent:.1f}% of run",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            color="#222222",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "#f7f7f7",
                "edgecolor": "#cccccc",
                "linewidth": 0.6,
            },
        )
        ax.set_xticks(
            range(len(OUTCOME_ORDER)),
            [
                "A\nAccepted",
                "R\nRejected",
                "V\nReview",
                "Ex\nExcluded",
                "Error\nExecution",
            ],
        )
        ax.set_ylim(0, max_count * 1.35)
        ax.grid(axis="y", color="#dddddd", linewidth=0.7, alpha=0.8)
        ax.set_axisbelow(True)
        for index, bar in enumerate(bars):
            value = int(values[index])
            within_label = value / label_total * 100 if label_total else 0.0
            _bar_label(
                ax,
                x=bar.get_x() + bar.get_width() / 2,
                value=float(value),
                text=f"{value}\n{within_label:.1f}%",
                max_value=float(max_count),
            )
    axes[0].set_ylabel("Samples")
    fig.suptitle(
        "Annotation Outcomes (A/R/V/Ex + Error)",
        fontsize=13,
        fontweight="semibold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def _timing_by_agent(timing_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_agent: dict[str, dict[str, Any]] = {}
    for row in timing_rows:
        agent = str(row.get("agent") or "unknown")
        calls = int(row.get("calls") or 0)
        total_ms = float(row.get("total_ms") or 0.0)
        item = by_agent.setdefault(
            agent,
            {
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
        item["calls"] += calls
        item["total_ms"] += total_ms
        item["model_calls"] += int(row.get("model_calls") or 0)
        item["physical_attempts"] += int(row.get("physical_attempts") or 0)
        item["transport_retries"] += int(row.get("transport_retries") or 0)
        item["transport_failed_attempts"] += int(
            row.get("transport_failed_attempts") or 0
        )
        item["transport_retry_wait_ms"] += float(
            row.get("transport_retry_wait_ms") or 0.0
        )
        item["usage_available_calls"] += int(row.get("usage_available_calls") or 0)
        item["usage_missing_calls"] += int(row.get("usage_missing_calls") or 0)
        for field in ["input_tokens", "output_tokens", "total_tokens"]:
            value = row.get(field)
            if value not in (None, ""):
                item[field] += int(value)
                item[f"{field}_observed"] = True
    result: list[dict[str, Any]] = []
    for agent, item in sorted(by_agent.items()):
        calls = int(item["calls"])
        total_ms = float(item["total_ms"])
        result.append(
            {
                "agent": agent,
                "calls": calls,
                "total_ms": round(total_ms, 3),
                "avg_ms": round(total_ms / calls, 3) if calls else 0.0,
                "model_calls": item["model_calls"],
                "physical_attempts": item["physical_attempts"],
                "transport_retries": item["transport_retries"],
                "transport_failed_attempts": item["transport_failed_attempts"],
                "transport_retry_wait_ms": round(
                    item["transport_retry_wait_ms"],
                    3,
                ),
                "usage_status": (
                    "unavailable"
                    if not item["usage_available_calls"]
                    else "partial"
                    if item["usage_missing_calls"]
                    else "available"
                ),
                "usage_available_calls": item["usage_available_calls"],
                "usage_missing_calls": item["usage_missing_calls"],
                "input_tokens": item["input_tokens"]
                if item["input_tokens_observed"]
                else None,
                "output_tokens": item["output_tokens"]
                if item["output_tokens_observed"]
                else None,
                "total_tokens": item["total_tokens"]
                if item["total_tokens_observed"]
                else None,
                "avg_total_tokens": round(item["total_tokens"] / calls, 3)
                if calls and item["total_tokens_observed"]
                else None,
            }
        )
    return result


def _horizontal_counts(
    ax: Any,
    *,
    title: str,
    values: list[tuple[str, float]],
    value_suffix: str = "",
    color: str = HEALTH_COLORS["stops"],
) -> None:
    if not values:
        ax.text(0.5, 0.5, "No records", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        ax.set_axis_off()
        return
    names = [name for name, _value in values]
    counts = [value for _name, value in values]
    ax.barh(range(len(values)), counts, color=color, edgecolor="#555555", linewidth=0.4)
    ax.set_yticks(range(len(values)), names)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.grid(axis="x", color="#dddddd", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    max_value = max(counts) if counts else 1.0
    ax.set_xlim(0, max_value * 1.18 if max_value else 1.0)
    for index, value in enumerate(counts):
        ax.text(
            value + max(max_value * 0.015, 0.05),
            index,
            f"{value:,.1f}{value_suffix}"
            if isinstance(value, float) and value % 1
            else f"{int(value):,}{value_suffix}",
            va="center",
            fontsize=8,
            color="#222222",
        )


def _write_workflow_health_png(
    *,
    path: Path,
    stop_node_counts: dict[str, int],
    timing_by_agent: list[dict[str, Any]],
    error_type_counts: dict[str, int],
) -> None:
    plt = _plot_imports()
    path.parent.mkdir(parents=True, exist_ok=True)

    include_errors = bool(error_type_counts)
    panel_count = 4 if include_errors else 3
    fig_height = 9.4 if include_errors else 7.4
    fig, axes = plt.subplots(panel_count, 1, figsize=(10.5, fig_height), dpi=180)
    if panel_count == 1:
        axes = [axes]

    stop_values = sorted(
        ((name, float(count)) for name, count in stop_node_counts.items()),
        key=lambda item: (-item[1], item[0]),
    )[:12]
    _horizontal_counts(
        axes[0],
        title="Stop Node Distribution",
        values=stop_values,
        color=HEALTH_COLORS["stops"],
    )

    timing_values = sorted(
        (
            (str(row["agent"]), float(row["avg_ms"]) / 1000.0)
            for row in timing_by_agent
            if int(row.get("calls") or 0) > 0
        ),
        key=lambda item: (-item[1], item[0]),
    )[:12]
    _horizontal_counts(
        axes[1],
        title="Average Agent Runtime",
        values=timing_values,
        value_suffix="s",
        color=HEALTH_COLORS["runtime"],
    )

    token_values = sorted(
        (
            (str(row["agent"]), float(row["avg_total_tokens"]))
            for row in timing_by_agent
            if int(row.get("calls") or 0) > 0
            and row.get("avg_total_tokens") is not None
        ),
        key=lambda item: (-item[1], item[0]),
    )[:12]
    _horizontal_counts(
        axes[2],
        title="Average Tokens per Agent Invocation",
        values=token_values,
        color=HEALTH_COLORS["tokens"],
    )

    if include_errors:
        error_values = sorted(
            ((name, float(count)) for name, count in error_type_counts.items()),
            key=lambda item: (-item[1], item[0]),
        )[:12]
        _horizontal_counts(
            axes[3],
            title="Error Type Distribution",
            values=error_values,
            color=HEALTH_COLORS["errors"],
        )

    fig.suptitle("Annotation Workflow Health", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def _write_cwe_retrieval_health_png(
    *,
    path: Path,
    end_to_end_ms: list[float],
    cwe_timing_rows: list[dict[str, Any]],
) -> None:
    plt = _plot_imports()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180)
    if end_to_end_ms:
        values = [
            _percentile(end_to_end_ms, 0.50) / 1000.0,
            _percentile(end_to_end_ms, 0.95) / 1000.0,
            max(end_to_end_ms) / 1000.0,
        ]
        axes[0].bar(["P50", "P95", "Max"], values, color=["#73C8A9", "#F6C85F", "#FEA3A2"])
        for index, value in enumerate(values):
            axes[0].text(index, value, f"{value:.2f}s", ha="center", va="bottom", fontsize=8)
        axes[0].set_ylabel("Seconds")
        axes[0].grid(axis="y", color="#dddddd", linewidth=0.7, alpha=0.8)
    else:
        axes[0].text(
            0.5,
            0.5,
            "No CWE retrieval runs",
            ha="center",
            va="center",
            transform=axes[0].transAxes,
        )
        axes[0].set_axis_off()
    axes[0].set_title("CWE End-to-End Runtime")

    rows = [row for row in cwe_timing_rows if int(row.get("calls") or 0) > 0]
    if rows:
        names = [str(row["stage"]) for row in rows]
        provider = [float(row.get("avg_provider_ms") or 0.0) / 1000.0 for row in rows]
        queue = [float(row.get("avg_queue_wait_ms") or 0.0) / 1000.0 for row in rows]
        other = [
            max(float(row.get("avg_ms") or 0.0) / 1000.0 - provider[index] - queue[index], 0.0)
            for index, row in enumerate(rows)
        ]
        y = list(range(len(rows)))
        axes[1].barh(y, provider, color="#8E8BFE", label="provider")
        axes[1].barh(y, queue, left=provider, color="#F6C85F", label="queue")
        axes[1].barh(
            y,
            other,
            left=[provider[index] + queue[index] for index in y],
            color="#73C8A9",
            label="local/overhead",
        )
        axes[1].set_yticks(y, names)
        axes[1].invert_yaxis()
        axes[1].set_xlabel("Average seconds")
        axes[1].legend(fontsize=8)
        axes[1].grid(axis="x", color="#dddddd", linewidth=0.7, alpha=0.8)
    else:
        axes[1].text(
            0.5,
            0.5,
            "No substage metrics",
            ha="center",
            va="center",
            transform=axes[1].transAxes,
        )
        axes[1].set_axis_off()
    axes[1].set_title("CWE Critical-Path Segments")
    fig.suptitle("CWE Retrieval Health", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path)
    plt.close(fig)


def build_annotation_run_stats(
    *,
    run_dir: Path,
    manifest: list[dict[str, Any]],
    records: list[dict[str, Any]],
    timing_rows: list[dict[str, Any]],
    error_rows: list[dict[str, Any]],
    cwe_timing_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if len(records) != len(manifest):
        raise ValueError(
            f"Cannot build annotation stats with record/manifest mismatch: "
            f"{len(records)} != {len(manifest)}"
        )

    manifest_by_sample = {str(item["sample_id"]): item for item in manifest}
    label_counts: Counter[str] = Counter()
    outcome_counts: Counter[str] = Counter()
    stop_node_counts: Counter[str] = Counter()
    outcome_by_label = {label: _empty_outcome_counts() for label in LABEL_ORDER}

    for record in records:
        sample_id = str(record.get("id") or "")
        if sample_id not in manifest_by_sample:
            raise ValueError(f"Cannot build annotation stats for unknown sample_id={sample_id!r}.")
        label = _label_key(manifest_by_sample[sample_id].get("label"))
        outcome = _outcome_key(record)
        label_counts[label] += 1
        outcome_counts[outcome] += 1
        outcome_by_label[label][outcome] += 1
        stop_node_counts[_stop_node_key(record)] += 1

    normalized_label_counts = {label: int(label_counts[label]) for label in LABEL_ORDER}
    normalized_outcome_counts = {
        outcome: int(outcome_counts[outcome]) for outcome in OUTCOME_ORDER
    }
    normalized_decision_counts = {
        decision: normalized_outcome_counts[decision]
        for decision in COMPLETED_DECISION_ORDER
    }
    decision_by_label = {
        label: {
            decision: outcome_by_label[label][decision]
            for decision in COMPLETED_DECISION_ORDER
        }
        for label in LABEL_ORDER
    }
    timing_by_agent = _timing_by_agent(timing_rows)
    error_type_counts = Counter(
        str(row.get("error_type") or "unknown") for row in error_rows
    )

    stats_dir = run_dir / "stats"
    outcome_overview_png = stats_dir / "outcome_overview.png"
    workflow_health_png = stats_dir / "workflow_health.png"
    cwe_retrieval_health_png = stats_dir / "cwe_retrieval_health.png"
    summary_path = stats_dir / "summary.json"

    _write_outcome_overview_png(
        path=outcome_overview_png,
        outcome_by_label=outcome_by_label,
        label_counts=normalized_label_counts,
        total_samples=len(records),
    )
    _write_workflow_health_png(
        path=workflow_health_png,
        stop_node_counts=dict(sorted(stop_node_counts.items())),
        timing_by_agent=timing_by_agent,
        error_type_counts=dict(sorted(error_type_counts.items())),
    )
    cwe_timing_rows = list(cwe_timing_rows or [])
    cwe_end_to_end_ms = [
        float(metric.get("duration_ms") or 0.0)
        for record in records
        for metric in record.get("node_metrics") or []
        if isinstance(metric, dict) and metric.get("agent") == "cwe_candidate_validator"
    ]
    _write_cwe_retrieval_health_png(
        path=cwe_retrieval_health_png,
        end_to_end_ms=cwe_end_to_end_ms,
        cwe_timing_rows=cwe_timing_rows,
    )

    summary = {
        "schema_version": "flow4.annotation_run_stats.v3",
        "selected_samples": len(records),
        "label_counts": normalized_label_counts,
        "label_percentages": {
            label: round(count / len(records) * 100, 3) if records else 0.0
            for label, count in normalized_label_counts.items()
        },
        "decision_counts": normalized_decision_counts,
        "outcome_counts": normalized_outcome_counts,
        "arvex_error_counts": {
            OUTCOME_KEYS[outcome]: normalized_outcome_counts[outcome]
            for outcome in OUTCOME_ORDER
        },
        "error_count": normalized_outcome_counts["error"],
        "decision_by_label": decision_by_label,
        "outcome_by_label": outcome_by_label,
        "stop_node_counts": dict(sorted(stop_node_counts.items())),
        "timing_by_agent": timing_by_agent,
        "token_usage_by_agent": [
            {
                key: row.get(key)
                for key in [
                    "agent",
                    "calls",
                    "model_calls",
                    "usage_status",
                    "usage_available_calls",
                    "usage_missing_calls",
                    "input_tokens",
                    "output_tokens",
                    "total_tokens",
                    "avg_total_tokens",
                ]
            }
            for row in timing_by_agent
        ],
        "transport_by_agent": [
            {
                key: row.get(key)
                for key in [
                    "agent",
                    "calls",
                    "physical_attempts",
                    "transport_retries",
                    "transport_failed_attempts",
                    "transport_retry_wait_ms",
                ]
            }
            for row in timing_by_agent
        ],
        "error_type_counts": dict(sorted(error_type_counts.items())),
        "cwe_retrieval": {
            "calls": len(cwe_end_to_end_ms),
            "end_to_end_ms": {
                "p50": round(_percentile(cwe_end_to_end_ms, 0.50), 3),
                "p95": round(_percentile(cwe_end_to_end_ms, 0.95), 3),
                "max": round(max(cwe_end_to_end_ms), 3) if cwe_end_to_end_ms else 0.0,
            },
            "stages": cwe_timing_rows,
        },
        "outputs": {
            "stats_dir": str(stats_dir),
            "stats_summary": str(summary_path),
            "outcome_overview_png": str(outcome_overview_png),
            "workflow_health_png": str(workflow_health_png),
            "cwe_retrieval_health_png": str(cwe_retrieval_health_png),
        },
    }
    write_json(summary_path, summary, trailing_newline=True)
    return summary
