"""Safety Grounding: gated or complete independent assessments and retention."""
from __future__ import annotations

from typing import Any
from langgraph.graph import END, START, StateGraph
from diagvul.annotate.result_protocol import result_update as _result_update, workflow_error_update as _workflow_error_update
from diagvul.annotate.schema import AnnotationState
from diagvul.annotate.subgraphs.runtime import _add_agent_node, _has_active_agent_error, _latest_agent_run


SECURITY_RISK_SURFACES = {
    "none",
    "memory_bounds",
    "pointer_lifetime",
    "resource_state",
    "injection_path",
    "auth_logic",
    "concurrency",
    "recursion",
    "other",
}


def _nonvul_assessment_review_item(
    state: AnnotationState,
    *,
    role: str,
    gate: str,
) -> dict[str, Any] | None:
    if state.get("route") != "nonvul_assessment":
        return None
    run = _latest_agent_run(state, role)
    if run is None:
        return None
    response = run.get("structured_response") or {}
    decision = str(response.get("decision") or "")
    if decision != "uncertain":
        return None
    reason_fields = (
        ("reason",)
        if role == "security_profiler"
        else ("final_reason", "reject_reason")
    )
    reason = next(
        (
            str(response.get(field) or "").strip()
            for field in reason_fields
            if str(response.get(field) or "").strip()
        ),
        "Non-vulnerable assessment requires human review.",
    )
    return {
        "schema_version": "flow4.annotation_workflow_review_queue_item.v1",
        "sample_id": str(state.get("sample_id", "")),
        "workflow_mode": str(state.get("workflow_mode", "")),
        "route": str(state.get("route", "")),
        "gate": gate,
        "verifier_decision": decision or "missing",
        "reason": reason,
        "agent_roles": list(state.get("agent_roles") or []),
        "risk_surface": response.get("risk_surface") or "",
        "quality": response.get("quality") or "",
    }


def build_nonvul_assessment_subgraph(
    runtime: Any, *, mode: str = "gated"
) -> Any:
    if mode not in ("gated", "independent_full"):
        raise ValueError(f"Unsupported non-vul assessment mode: {mode!r}.")
    graph = StateGraph(AnnotationState)
    _add_agent_node(graph, runtime, "security_profiler")
    _add_agent_node(graph, runtime, "security_verifier")

    def profile_gate(state: AnnotationState) -> dict[str, Any]:
        if _has_active_agent_error(state, "security_profiler"):
            return _result_update(
                execution="error",
                decision=None,
                stop_node="security_profiler",
            )
        if mode == "independent_full":
            # Both independent judgments run before retention gates. A second-pass
            # failure must remain an error even when the profiler rejects the row.
            if _has_active_agent_error(state, "security_verifier"):
                return _result_update(
                    execution="error", decision=None, stop_node="security_verifier"
                )
            if _latest_agent_run(state, "security_verifier") is None:
                return _workflow_error_update(
                    state,
                    stop_node="security_verifier",
                    message="Full non-vul assessment requires both agent results.",
                )
        run = _latest_agent_run(state, "security_profiler")
        if run is None:
            return _workflow_error_update(
                state,
                stop_node="security_profiler",
                message="Security profiler did not produce a result.",
            )
        response = run.get("structured_response") or {}
        decision = str(response.get("decision") or "").strip()
        risk_surface = str(response.get("risk_surface") or "").strip()
        if risk_surface not in SECURITY_RISK_SURFACES:
            return _workflow_error_update(
                state,
                stop_node="profile_gate",
                message=(
                    "Unsupported security_profiler risk_surface: "
                    f"{risk_surface or 'missing'}."
                ),
            )
        if decision == "non_vul":
            if risk_surface != "none":
                return {}
            return _result_update(
                execution="completed",
                decision="rejected",
                stop_node="profile_gate",
            )
        if decision == "vul":
            return _result_update(
                execution="completed",
                decision="rejected",
                stop_node="profile_gate",
            )
        review_item = _nonvul_assessment_review_item(
            state,
            role="security_profiler",
            gate="profile_gate",
        )
        if decision == "uncertain" and review_item is not None:
            return {
                "review_queue": [review_item],
                **_result_update(
                    execution="completed",
                    decision="review",
                    stop_node="profile_gate",
                ),
            }
        return _workflow_error_update(
            state,
            stop_node="profile_gate",
            message=f"Unsupported security_profiler decision: {decision or 'missing'}.",
        )

    def after_profile_gate(state: AnnotationState) -> str:
        if state.get("execution"):
            return "end"
        return "verifier_gate" if mode == "independent_full" else "security_verifier"

    def verifier_gate(state: AnnotationState) -> dict[str, Any]:
        if _has_active_agent_error(state, "security_verifier"):
            return _result_update(
                execution="error",
                decision=None,
                stop_node="security_verifier",
            )
        run = _latest_agent_run(state, "security_verifier")
        if run is None:
            return _workflow_error_update(
                state,
                stop_node="security_verifier",
                message="Security verifier did not produce a result.",
            )
        response = run.get("structured_response") or {}
        decision = str(response.get("decision") or "").strip()
        quality = str(response.get("quality") or "").strip()
        if decision == "non_vul":
            if quality in {"high", "medium"}:
                return _result_update(
                    execution="completed",
                    decision="accepted",
                    stop_node="verifier_gate",
                )
            if quality in {"low", "reject"}:
                return _result_update(
                    execution="completed",
                    decision="rejected",
                    stop_node="verifier_gate",
                )
            return _workflow_error_update(
                state,
                stop_node="verifier_gate",
                message=(
                    "Unsupported security_verifier quality for decision=non_vul: "
                    f"{quality or 'missing'}."
                ),
            )
        if decision == "vul":
            return _result_update(
                execution="completed",
                decision="rejected",
                stop_node="verifier_gate",
            )
        review_item = _nonvul_assessment_review_item(
            state,
            role="security_verifier",
            gate="verifier_gate",
        )
        if decision == "uncertain" and review_item is not None:
            return {
                "review_queue": [review_item],
                **_result_update(
                    execution="completed",
                    decision="review",
                    stop_node="verifier_gate",
                ),
            }
        return _workflow_error_update(
            state,
            stop_node="verifier_gate",
            message=f"Unsupported security_verifier decision: {decision or 'missing'}.",
        )

    graph.add_node("profile_gate", profile_gate)
    graph.add_node("verifier_gate", verifier_gate)
    graph.add_edge(START, "security_profiler")
    if mode == "independent_full":
        graph.add_edge("security_profiler", "security_verifier")
        graph.add_edge("security_verifier", "profile_gate")
        next_gate = "verifier_gate"
    else:
        graph.add_edge("security_profiler", "profile_gate")
        graph.add_edge("security_verifier", "verifier_gate")
        next_gate = "security_verifier"
    graph.add_conditional_edges(
        "profile_gate",
        after_profile_gate,
        {next_gate: next_gate, "end": END},
    )
    graph.add_edge("verifier_gate", END)
    return graph.compile(name="nonvul_assessment")
