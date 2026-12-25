"""Iterative Localization: bounded patch and residual-issue feedback loops."""
from __future__ import annotations

from typing import Any
from langgraph.graph import END, START, StateGraph
from diagvul.annotate.repair.flow import update_after_localizer, update_after_reviewer
from diagvul.annotate.schema import AnnotationState
from diagvul.annotate.subgraphs.runtime import _add_agent_node, _has_active_agent_error, _latest_agent_run


MAX_REPAIR_ROUNDS = 4


def build_issue_localization_subgraph(runtime: Any) -> Any:
    graph = StateGraph(AnnotationState)
    _add_agent_node(graph, runtime, "line_localizer")
    _add_agent_node(graph, runtime, "patch_generator")
    _add_agent_node(graph, runtime, "repair_reviewer")
    def issue_localization_gate(state: AnnotationState) -> dict[str, Any]:
        if _has_active_agent_error(state, "line_localizer"):
            return {}
        if _has_active_agent_error(state, "repair_reviewer"):
            return {}
        latest_run = None
        for run in reversed(list(state.get("agent_runs") or [])):
            role = str(run.get("agent_role") or "")
            if role in {"line_localizer", "repair_reviewer"}:
                latest_run = run
                break
        if latest_run is None:
            return {}
        role = str(latest_run.get("agent_role") or "")
        if role == "line_localizer":
            return update_after_localizer(state)
        if role == "repair_reviewer":
            return update_after_reviewer(state, max_rounds=MAX_REPAIR_ROUNDS)
        return {}

    graph.add_node("issue_localization_gate", issue_localization_gate)

    def after_patch_generator(state: AnnotationState) -> str:
        if "repair_reviewer" not in state.get("agent_roles", []):
            return "end"
        if _has_active_agent_error(state, "patch_generator"):
            return "end"
        patch_run = _latest_agent_run(state, "patch_generator")
        if patch_run is None:
            return "end"
        response = patch_run.get("structured_response") or {}
        if response.get("patched_regions"):
            return "repair_reviewer"
        return "end"

    def after_issue_localization_gate(state: AnnotationState) -> str:
        if (
            _has_active_agent_error(state, "line_localizer")
            or _has_active_agent_error(state, "patch_generator")
            or _has_active_agent_error(state, "repair_reviewer")
        ):
            return "end"
        latest_role = ""
        for run in reversed(list(state.get("agent_runs") or [])):
            role = str(run.get("agent_role") or "")
            if role in {"line_localizer", "repair_reviewer"}:
                latest_role = role
                break
        if latest_role == "line_localizer":
            if "patch_generator" not in state.get("agent_roles", []):
                return "end"
            if _has_active_agent_error(state, "line_localizer"):
                return "end"
            root_run = _latest_agent_run(state, "line_localizer")
            if root_run is None:
                return "end"
            response = root_run.get("structured_response") or {}
            if response.get("issues"):
                return "patch_generator"
            return "end"
        if latest_role == "repair_reviewer" and _has_active_agent_error(
            state, "repair_reviewer"
        ):
            return "end"
        next_node = str((state.get("repair_state") or {}).get("next_node") or "end")
        if next_node in {"line_localizer", "patch_generator"}:
            return next_node
        return "end"

    graph.add_edge(START, "line_localizer")
    graph.add_edge("line_localizer", "issue_localization_gate")
    graph.add_conditional_edges(
        "issue_localization_gate",
        after_issue_localization_gate,
        {
            "line_localizer": "line_localizer",
            "patch_generator": "patch_generator",
            "end": END,
        },
    )
    graph.add_conditional_edges(
        "patch_generator",
        after_patch_generator,
        {
            "repair_reviewer": "repair_reviewer",
            "end": END,
        },
    )
    graph.add_edge("repair_reviewer", "issue_localization_gate")
    return graph.compile(name="issue_localization")
