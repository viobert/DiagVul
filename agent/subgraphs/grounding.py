"""Vulnerability Grounding: independent evidence checks and reconciliation."""
from __future__ import annotations

import copy
from typing import Any
from langgraph.graph import END, START, StateGraph
from agent.repair.registry import PRIMARY, prepare_localization_requests
from agent.result_protocol import (
    active_agent_errors as _active_agent_errors,
    result_update as _result_update,
    root_error_stop_node as _root_error_stop_node,
    workflow_error_update as _workflow_error_update,
)
from agent.schema import AnnotationState
from agent.subgraphs.runtime import _add_agent_node, _latest_agent_run


def _verifier_reason_issues(verifier_response: dict[str, Any]) -> list[dict[str, Any]]:
    reason = verifier_response.get("reason")
    if not isinstance(reason, list):
        return []
    return [item for item in reason if isinstance(item, dict)]


def build_vul_assessment_subgraph(runtime: Any) -> Any:
    graph = StateGraph(AnnotationState)
    _add_agent_node(graph, runtime, "code_evidence_checker")
    _add_agent_node(graph, runtime, "context_evidence_checker")
    _add_agent_node(graph, runtime, "evidence_reviewer")

    def vul_assessment_gate(state: AnnotationState) -> dict[str, Any]:
        if "evidence_reviewer" not in state.get("agent_roles", []):
            return {}

        if _active_agent_errors(state):
            return _result_update(
                execution="error",
                decision=None,
                stop_node=_root_error_stop_node(state),
            )

        verifier_run = _latest_agent_run(state, "evidence_reviewer")
        if verifier_run is None:
            return _workflow_error_update(
                state,
                stop_node="evidence_reviewer",
                message="Evidence reviewer did not produce a result.",
            )
        verifier_response = verifier_run.get("structured_response") or {}
        decision = str(verifier_response.get("decision") or "").strip()
        if decision == "vulnerable":
            registry = copy.deepcopy(state.get("repair_state") or {})
            prepare_localization_requests(
                registry,
                requests=_verifier_reason_issues(verifier_response),
                kind=PRIMARY,
                baseline_variant_id="original_code",
            )
            return {"repair_state": registry}
        if decision in {"non_vulnerable", "insufficient_evidence"}:
            return _result_update(
                execution="completed",
                decision="rejected",
                stop_node="vul_assessment_gate",
            )
        if decision == "invalid_input":
            return _result_update(
                execution="completed",
                decision="excluded",
                stop_node="vul_assessment_gate",
            )
        if not decision:
            return _workflow_error_update(
                state,
                stop_node="evidence_reviewer",
                message="Evidence reviewer returned no decision.",
            )
        if decision != "need_review":
            return _workflow_error_update(
                state,
                stop_node="evidence_reviewer",
                message=f"Unsupported evidence_reviewer decision: {decision}.",
            )

        update = _result_update(
            execution="completed",
            decision="review",
            stop_node="vul_assessment_gate",
        )
        if state.get("debug_force_full_trace") and state.get("workflow_mode") == "full":
            requests = _verifier_reason_issues(verifier_response)
            if requests:
                registry = copy.deepcopy(state.get("repair_state") or {})
                prepare_localization_requests(
                    registry,
                    requests=requests,
                    kind=PRIMARY,
                    baseline_variant_id="original_code",
                )
                update["repair_state"] = registry
        return update

    graph.add_node("vul_assessment_gate", vul_assessment_gate)
    graph.add_edge(START, "code_evidence_checker")
    graph.add_edge(START, "context_evidence_checker")
    graph.add_edge(
        ["code_evidence_checker", "context_evidence_checker"],
        "evidence_reviewer",
    )
    graph.add_edge("evidence_reviewer", "vul_assessment_gate")
    graph.add_edge("vul_assessment_gate", END)
    return graph.compile(name="vul_assessment")
