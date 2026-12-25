"""Compose the four annotation subprocesses; keep public builders and node names stable."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from langgraph.graph import END, START, StateGraph
from diagvul.annotate.summarizer import ANNOTATION_SUMMARIZER_ROLE
from diagvul.annotate.summarizer import annotation_summarizer_update
from diagvul.annotate.modes import roles_for_annotation_workflow
from diagvul.annotate.repair.registry import create_repair_registry
from diagvul.annotate.result_protocol import active_agent_errors as _active_agent_errors, result_update as _result_update
from diagvul.annotate.schema import AnnotationState
from diagvul.annotate.inputs.contexts import build_contexts
from diagvul.annotate.inputs.evidence import build_evidence_profile
from diagvul.annotate.inputs.quality import definite_code_input_defect
from diagvul.annotate.subgraphs.runtime import _subgraph_delta_node
from diagvul.annotate.subgraphs.grounding import build_vul_assessment_subgraph
from diagvul.annotate.subgraphs.localization import MAX_REPAIR_ROUNDS, build_issue_localization_subgraph
from diagvul.annotate.subgraphs.classification import build_cwe_classification_subgraph
from diagvul.annotate.subgraphs.safety import build_nonvul_assessment_subgraph


def build_annotation_workflow_graph(
    *,
    runtime: Any,
    checkpointer: Any | None = None,
    cwe_index_path: Path | str | None = None,
) -> Any:
    graph = StateGraph(AnnotationState)
    nonvul_mode = getattr(
        getattr(getattr(runtime, "config", None), "runtime", None),
        "nonvul_assessment_mode",
        "gated",
    )
    nonvul_assessment_subgraph = build_nonvul_assessment_subgraph(
        runtime, mode=nonvul_mode,
    )
    vul_assessment_subgraph = build_vul_assessment_subgraph(runtime)
    issue_localization_subgraph = build_issue_localization_subgraph(runtime)
    cwe_classification_subgraph = build_cwe_classification_subgraph(runtime)

    def prepare_sample(state: AnnotationState) -> dict[str, Any]:
        workflow_mode = str(state.get("workflow_mode") or "vulnerability_review")
        evidence = build_evidence_profile(
            dict(state["sample"]),
            cwe_index_path=cwe_index_path,
        )
        contexts = build_contexts(
            evidence,
            cwe_method=runtime.config.cwe.method,
            cwe_retrieval_prompt_path=(
                Path(
                    str(
                        runtime.config.cwe.retrieval["validator"]["prompt_path"]
                    )
                )
                if runtime.config.cwe.method == "retrieval"
                else None
            ),
        )
        agent_roles = roles_for_annotation_workflow(contexts, workflow_mode=workflow_mode)
        code = str(state["sample"].get("code") or "")
        input_defect = definite_code_input_defect(code)
        update: dict[str, Any] = {
            "sample_id": evidence["sample_id"],
            "nonvul_assessment_mode": nonvul_mode,
            "label": bool(evidence["label"]),
            "route": contexts["route"],
            "workflow_mode": workflow_mode,
            "debug_force_full_trace": bool(state.get("debug_force_full_trace", False)),
            "agent_roles": agent_roles,
            "evidence_profile": evidence,
            "contexts": contexts,
            "agent_runs": [],
            "agent_errors": [],
            "errors": [],
        }
        if input_defect:
            update["input_validation"] = {
                "decision": "invalid_input",
                "reason": input_defect,
            }
            update.update(
                _result_update(
                    execution="completed",
                    decision="excluded",
                    stop_node="code_input_gate",
                )
            )
            return update
        update["repair_state"] = create_repair_registry(
            code,
            max_rounds=MAX_REPAIR_ROUNDS,
        )
        return update

    def route_after_prepare_sample(state: AnnotationState) -> str:
        if state.get("execution"):
            return ANNOTATION_SUMMARIZER_ROLE
        if state["route"] == "nonvul_assessment":
            return "nonvul_assessment"
        return "vul_assessment"

    def after_vul_assessment(state: AnnotationState) -> str:
        if (
            state.get("decision") == "review"
            and state.get("debug_force_full_trace")
            and state.get("workflow_mode") == "full"
        ):
            return "issue_localization"
        if state.get("execution"):
            return ANNOTATION_SUMMARIZER_ROLE
        if state["workflow_mode"] in {"code_only", "vulnerability_review"}:
            return ANNOTATION_SUMMARIZER_ROLE
        return "issue_localization"

    def after_issue_localization(state: AnnotationState) -> str:
        repair_state = state.get("repair_state") or {}
        if _active_agent_errors(state) or state.get("errors"):
            return ANNOTATION_SUMMARIZER_ROLE
        if (
            repair_state.get("next_node") == "end"
            and (repair_state.get("needs_review") or repair_state.get("exhausted"))
        ):
            return ANNOTATION_SUMMARIZER_ROLE
        if state["workflow_mode"] in {"repair_review", "full"}:
            has_patch_role = "repair_reviewer" in state.get("agent_roles", [])
            if has_patch_role and not repair_state.get("final_summary"):
                return ANNOTATION_SUMMARIZER_ROLE
        if state["workflow_mode"] in {"line_localization", "repair_review"}:
            return ANNOTATION_SUMMARIZER_ROLE
        return "cwe_classification"

    graph.add_node("prepare_sample", prepare_sample)
    graph.add_node("nonvul_assessment", _subgraph_delta_node(nonvul_assessment_subgraph))
    graph.add_node("vul_assessment", _subgraph_delta_node(vul_assessment_subgraph))
    graph.add_node("issue_localization", _subgraph_delta_node(issue_localization_subgraph))
    graph.add_node("cwe_classification", _subgraph_delta_node(cwe_classification_subgraph))
    graph.add_node(ANNOTATION_SUMMARIZER_ROLE, annotation_summarizer_update)

    graph.add_edge(START, "prepare_sample")
    graph.add_conditional_edges(
        "prepare_sample",
        route_after_prepare_sample,
        {
            ANNOTATION_SUMMARIZER_ROLE: ANNOTATION_SUMMARIZER_ROLE,
            "nonvul_assessment": "nonvul_assessment",
            "vul_assessment": "vul_assessment",
        },
    )
    graph.add_edge("nonvul_assessment", ANNOTATION_SUMMARIZER_ROLE)
    graph.add_conditional_edges(
        "vul_assessment",
        after_vul_assessment,
        {
            ANNOTATION_SUMMARIZER_ROLE: ANNOTATION_SUMMARIZER_ROLE,
            "issue_localization": "issue_localization",
        },
    )
    graph.add_conditional_edges(
        "issue_localization",
        after_issue_localization,
        {
            ANNOTATION_SUMMARIZER_ROLE: ANNOTATION_SUMMARIZER_ROLE,
            "cwe_classification": "cwe_classification",
        },
    )
    graph.add_edge("cwe_classification", ANNOTATION_SUMMARIZER_ROLE)
    graph.add_edge(ANNOTATION_SUMMARIZER_ROLE, END)
    return graph.compile(
        checkpointer=checkpointer,
        name="annotation_workflow",
    )
