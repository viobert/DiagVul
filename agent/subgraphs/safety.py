"""Safety Grounding: gated or complete independent assessments and retention."""
from __future__ import annotations

from typing import Any
from langgraph.graph import END, START, StateGraph
from agent.result_protocol import (
    result_update as _result_update,
    workflow_error_update as _workflow_error_update,
)
from agent.schema import AnnotationState
from agent.subgraphs.runtime import _add_agent_node, _has_active_agent_error, _latest_agent_run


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
        if (
            state.get("route") == "nonvul_assessment"
            and str(response.get("decision") or "") == "uncertain"
        ):
            return _result_update(
                execution="completed",
                decision="review",
                stop_node="profile_gate",
            )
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
        if (
            state.get("route") == "nonvul_assessment"
            and str(response.get("decision") or "") == "uncertain"
        ):
            return _result_update(
                execution="completed",
                decision="review",
                stop_node="verifier_gate",
            )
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
