from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping


COMPLETED_DECISION_ORDER = ("accepted", "rejected", "review", "excluded")
COMPLETED_DECISIONS = frozenset(COMPLETED_DECISION_ORDER)
OUTCOME_ORDER = (*COMPLETED_DECISION_ORDER, "error")
EXECUTION_STATES = frozenset({"completed", "error"})


def active_agent_errors(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    successful_attempts: dict[str, int] = {}
    legacy_successful_roles: set[str] = set()
    for run in state.get("agent_runs") or []:
        role = str(run.get("agent_role") or "")
        if not role or run.get("status") == "error":
            continue
        attempt = int(run.get("agent_attempt") or 0)
        if attempt > 0:
            successful_attempts[role] = max(
                successful_attempts.get(role, 0),
                attempt,
            )
        else:
            legacy_successful_roles.add(role)

    active: list[dict[str, Any]] = []
    for error in state.get("agent_errors") or []:
        role = str(error.get("agent_role") or "")
        attempt = int(error.get("agent_attempt") or 0)
        if attempt > 0:
            if successful_attempts.get(role, 0) <= attempt:
                active.append(error)
            continue
        if role not in legacy_successful_roles and role not in successful_attempts:
            active.append(error)
    return active


def result_update(
    *,
    execution: str,
    decision: str | None,
    stop_node: str | None,
) -> dict[str, Any]:
    if execution not in EXECUTION_STATES:
        raise ValueError(f"Unsupported execution state: {execution!r}.")
    if execution == "error" and decision is not None:
        raise ValueError("decision must be None when execution=error.")
    if execution == "completed" and decision not in COMPLETED_DECISIONS:
        raise ValueError("completed execution requires a final decision.")
    return {
        "execution": execution,
        "decision": decision,
        "stop_node": stop_node,
    }


def result_outcome(record: Mapping[str, Any]) -> str:
    """Return the five-way observable outcome for a validated result record."""
    execution = record.get("execution")
    decision = record.get("decision")
    if execution == "error":
        if decision is not None:
            raise ValueError("decision must be None when execution=error.")
        return "error"
    if execution != "completed":
        raise ValueError(f"Unsupported execution state: {execution!r}.")
    if decision not in COMPLETED_DECISIONS:
        raise ValueError(
            "completed execution requires one of: "
            + ", ".join(COMPLETED_DECISION_ORDER)
            + "."
        )
    return str(decision)


def count_result_outcomes(
    records: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, int], dict[str, int]]:
    """Count completed decisions and five-way outcomes without conflating errors."""
    counts = Counter(result_outcome(record) for record in records)
    decision_counts = {
        decision: int(counts[decision]) for decision in COMPLETED_DECISION_ORDER
    }
    outcome_counts = {outcome: int(counts[outcome]) for outcome in OUTCOME_ORDER}
    return decision_counts, outcome_counts


def root_error_stop_node(state: Mapping[str, Any]) -> str | None:
    errors = active_agent_errors(state)
    root_errors = [
        error
        for error in errors
        if error.get("error_type") != "SkippedDueToDependencyError"
    ]
    selected = (root_errors or errors)[0] if errors else None
    if selected is not None:
        return str(selected.get("agent_role") or "") or None
    workflow_errors = list(state.get("errors") or [])
    if workflow_errors:
        return str(workflow_errors[0].get("gate") or "") or None
    return None


def workflow_error_update(
    state: Mapping[str, Any],
    *,
    stop_node: str | None,
    message: str,
) -> dict[str, Any]:
    return {
        **result_update(execution="error", decision=None, stop_node=stop_node),
        "errors": [
            {
                "schema_version": "flow4.annotation_workflow_gate_error.v1",
                "sample_id": str(state.get("sample_id", "")),
                "workflow_mode": str(state.get("workflow_mode", "")),
                "route": str(state.get("route", "")),
                "gate": stop_node,
                "message": message,
            }
        ],
    }


def valid_result_record(record: Mapping[str, Any]) -> bool:
    execution = record.get("execution")
    decision = record.get("decision")
    if execution == "completed" and decision not in COMPLETED_DECISIONS:
        return False
    if execution == "error" and decision is not None:
        return False
    if execution not in EXECUTION_STATES:
        return False
    if execution == "completed" and not str(record.get("stop_node") or ""):
        return False
    return True
