"""CWE retrieval, traversal and validation."""
from __future__ import annotations

from typing import Any
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph
from agent.result_protocol import (
    active_agent_errors as _active_agent_errors,
    result_update as _result_update,
    root_error_stop_node as _root_error_stop_node,
    workflow_error_update as _workflow_error_update,
)
from agent.schema import AnnotationState
from agent.subgraphs.runtime import _add_agent_node, _latest_agent_run, _node_timeout_policy


def _cwe_requires_review(cwe_response: dict[str, Any], cwe_trace: dict[str, Any]) -> bool:
    response_method = str(cwe_response.get("method") or "").strip()
    trace_method = str(cwe_trace.get("method") or "").strip()
    if response_method not in {"retrieval", "traversal"}:
        raise ValueError("CWE response method is missing or invalid.")
    if trace_method not in {"retrieval", "traversal"}:
        raise ValueError("CWE runtime trace method is missing or invalid.")
    if response_method != trace_method:
        raise ValueError(
            "CWE response/trace method mismatch: "
            f"response={response_method}, trace={trace_method}."
        )
    if str(cwe_response.get("decision") or "") != "stop":
        return True
    if response_method == "traversal":
        path_validation = cwe_trace.get("auto_path_validation") or {}
        return str(path_validation.get("status") or "") != "pass"
    gate_status = str(cwe_response.get("gate_status") or cwe_trace.get("gate_status") or "")
    return gate_status not in {"", "pass"}


def build_cwe_classification_subgraph(runtime: Any) -> Any:
    graph = StateGraph(AnnotationState)
    runtime_config = getattr(runtime, "config", None)
    cwe_config = getattr(runtime_config, "cwe", None)
    if cwe_config is None:
        raise ValueError("CWE config is required to build the classification subgraph.")

    def cwe_classification_gate(state: AnnotationState) -> dict[str, Any]:
        if _active_agent_errors(state) or state.get("errors"):
            return _result_update(
                execution="error",
                decision=None,
                stop_node=_root_error_stop_node(state) or "cwe_classification_gate",
            )
        cwe_run = _latest_agent_run(state, "cwe_candidate_validator")
        if cwe_run is None:
            return _workflow_error_update(
                state,
                stop_node="cwe_candidate_validator",
                message="CWE candidate validator did not produce a result.",
            )
        try:
            requires_review = _cwe_requires_review(
                cwe_run.get("structured_response") or {},
                state.get("cwe_classification") or {},
            )
        except ValueError as exc:
            return _workflow_error_update(
                state,
                stop_node="cwe_classification_gate",
                message=str(exc),
            )
        if not requires_review:
            return {}
        return _result_update(
            execution="completed",
            decision="review",
            stop_node="cwe_classification_gate",
        )

    graph.add_node("cwe_classification_gate", cwe_classification_gate)
    if cwe_config.method == "retrieval":
        def sync_stage(_state: AnnotationState) -> dict[str, Any]:
            raise RuntimeError("CWE retrieval subgraph requires async invocation.")

        def stage_node(stage: str) -> Any:
            async def async_stage(state: AnnotationState) -> dict[str, Any]:
                if "cwe_candidate_validator" not in state.get("agent_roles", []):
                    return {}
                return await runtime.run_cwe_retrieval_stage(state, stage)

            return RunnableLambda(sync_stage, afunc=async_stage, name=stage)

        stages = (
            "cwe_query_builder",
            "cwe_lexical_retriever",
            "cwe_semantic_retriever",
            "cwe_graph_expander",
            "cwe_reranker",
            "cwe_candidate_validator",
        )
        for stage in stages:
            timeout = _node_timeout_policy(runtime)
            kwargs: dict[str, Any] = {}
            if timeout is not None:
                kwargs["timeout"] = timeout
            graph.add_node(stage, stage_node(stage), **kwargs)
        graph.add_edge(START, "cwe_query_builder")
        graph.add_edge("cwe_query_builder", "cwe_lexical_retriever")
        graph.add_edge("cwe_query_builder", "cwe_semantic_retriever")
        graph.add_edge(
            ["cwe_lexical_retriever", "cwe_semantic_retriever"],
            "cwe_graph_expander",
        )
        graph.add_edge("cwe_graph_expander", "cwe_reranker")
        graph.add_edge("cwe_reranker", "cwe_candidate_validator")
        graph.add_edge("cwe_candidate_validator", "cwe_classification_gate")
        graph.add_edge("cwe_classification_gate", END)
        return graph.compile(name="cwe_classification")

    if cwe_config.method != "traversal":
        raise ValueError(f"Unsupported CWE method: {cwe_config.method!r}.")
    _add_agent_node(graph, runtime, "cwe_candidate_validator")
    graph.add_edge(START, "cwe_candidate_validator")
    graph.add_edge("cwe_candidate_validator", "cwe_classification_gate")
    graph.add_edge("cwe_classification_gate", END)
    return graph.compile(name="cwe_classification")
