"""Shared agent invocation, timeout/error handling, and subgraph state deltas."""
from __future__ import annotations

from typing import Any
from langchain_core.runnables import RunnableLambda
from langgraph.errors import NodeTimeoutError
from langgraph.types import TimeoutPolicy
from diagvul.annotate.modes import previous_agent_runs_for_role
from diagvul.annotate.repair.flow import materialize_patch_candidate
from diagvul.annotate.result_protocol import active_agent_errors as _active_agent_errors
from diagvul.annotate.schema import AnnotationState


def _agent_error_payload(
    *,
    state: AnnotationState,
    role: str,
    error: BaseException,
) -> dict[str, Any]:
    payload = {
        "schema_version": "flow4.annotation_workflow_agent_error.v1",
        "sample_id": str(state.get("sample_id", "")),
        "workflow_mode": str(state.get("workflow_mode", "")),
        "route": str(state.get("route", "")),
        "agent_role": role,
        "error_type": type(error).__name__,
        "message": str(error),
    }
    if isinstance(error, NodeTimeoutError):
        payload.update(
            {
                "error_category": "node_timeout",
                "timeout_kind": error.kind,
                "timeout_seconds": error.timeout,
                "elapsed_seconds": round(error.elapsed, 3),
            }
        )
    return payload


def _next_agent_attempt(state: AnnotationState, role: str) -> int:
    attempts = [
        int(item.get("agent_attempt") or 0)
        for key in ("agent_runs", "agent_errors")
        for item in state.get(key) or []
        if str(item.get("agent_role") or "") == role
    ]
    return max(attempts or [0]) + 1


def _node_timeout_policy(runtime: Any) -> TimeoutPolicy | None:
    runtime_config = getattr(getattr(runtime, "config", None), "runtime", None)
    timeout_seconds = getattr(runtime_config, "node_timeout_seconds", None)
    if timeout_seconds is None:
        return None
    return TimeoutPolicy(run_timeout=float(timeout_seconds))


def _add_agent_node(graph: Any, runtime: Any, role: str) -> None:
    timeout = _node_timeout_policy(runtime)
    kwargs: dict[str, Any] = {}
    if timeout is not None:
        kwargs["timeout"] = timeout
    graph.add_node(role, _agent_node(runtime, role), **kwargs)


def _agent_error_payload_from_run(
    *,
    state: AnnotationState,
    role: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    error = payload.get("error") or {}
    if not isinstance(error, dict):
        error = {}
    return {
        "schema_version": "flow4.annotation_workflow_agent_error.v1",
        "sample_id": str(state.get("sample_id", "")),
        "workflow_mode": str(state.get("workflow_mode", "")),
        "route": str(state.get("route", "")),
        "agent_role": role,
        "agent_attempt": int(payload.get("agent_attempt") or 0),
        "error_type": str(error.get("error_type") or "AgentReturnedErrorPayload"),
        "error_category": str(error.get("error_category") or "agent_error_payload"),
        "message": str(error.get("message") or "Agent returned status=error."),
    }


def _agent_node(runtime: Any, role: str) -> Any:
    def invalid_output_error(
        state: AnnotationState,
        message: str,
        *,
        attempt: int,
    ) -> dict[str, Any]:
        return {
            "agent_errors": [
                {
                    "schema_version": "flow4.annotation_workflow_agent_error.v1",
                    "sample_id": str(state.get("sample_id", "")),
                    "workflow_mode": str(state.get("workflow_mode", "")),
                    "route": str(state.get("route", "")),
                    "agent_role": role,
                    "agent_attempt": attempt,
                    "error_type": "InvalidAgentOutput",
                    "message": message,
                }
            ]
        }

    def validate_payload(
        state: AnnotationState,
        payload: dict[str, Any],
        *,
        attempt: int,
    ) -> dict[str, Any] | None:
        response = payload.get("structured_response") or {}
        if role == "line_localizer":
            issues = response.get("issues")
            if not isinstance(issues, list) or not issues:
                return invalid_output_error(
                    state,
                    "line_localizer returned no localized issues.",
                    attempt=attempt,
                )
        if role == "patch_generator":
            if not isinstance(response.get("patched_regions"), list) or not response.get(
                "patched_regions"
            ):
                return invalid_output_error(
                    state,
                    "patch_generator returned no patched_regions.",
                    attempt=attempt,
                )
            try:
                payload["patch_candidate"] = materialize_patch_candidate(
                    state.get("repair_state") or {},
                    response,
                )
            except (KeyError, ValueError) as exc:
                return invalid_output_error(
                    state,
                    f"patch_generator regions could not be materialized: {exc}",
                    attempt=attempt,
                )
        return None

    def node(state: AnnotationState) -> dict[str, Any]:
        if role not in state.get("agent_roles", []):
            return {}
        dependency_errors = _blocking_dependency_errors(state, role)
        if dependency_errors:
            return {
                "agent_errors": [
                    {
                        "schema_version": "flow4.annotation_workflow_agent_error.v1",
                        "sample_id": str(state.get("sample_id", "")),
                        "workflow_mode": str(state.get("workflow_mode", "")),
                        "route": str(state.get("route", "")),
                        "agent_role": role,
                        "error_type": "SkippedDueToDependencyError",
                        "message": (
                            f"Skipped `{role}` because previous agent(s) failed: "
                            f"{[item.get('agent_role') for item in dependency_errors]}"
                        ),
                        "dependency_errors": dependency_errors,
                    }
                ]
            }
        attempt = _next_agent_attempt(state, role)
        try:
            payload = runtime.invoke_agent_role(state, role)
        except Exception as exc:
            error = _agent_error_payload(state=state, role=role, error=exc)
            error["agent_attempt"] = attempt
            return {
                "agent_errors": [error]
            }
        payload["agent_attempt"] = attempt
        if payload.get("status") == "error":
            return {
                "agent_runs": [payload],
                "agent_errors": [
                    _agent_error_payload_from_run(
                        state=state,
                        role=role,
                        payload=payload,
                    )
                ],
            }
        invalid_update = validate_payload(state, payload, attempt=attempt)
        if invalid_update is not None:
            return invalid_update
        update: dict[str, Any] = {"agent_runs": [payload]}
        if role == "cwe_candidate_validator":
            update["cwe_classification"] = payload.get("cwe_tool_trace", {})
        return update

    async def anode(state: AnnotationState) -> dict[str, Any]:
        if role not in state.get("agent_roles", []):
            return {}
        dependency_errors = _blocking_dependency_errors(state, role)
        if dependency_errors:
            return {
                "agent_errors": [
                    {
                        "schema_version": "flow4.annotation_workflow_agent_error.v1",
                        "sample_id": str(state.get("sample_id", "")),
                        "workflow_mode": str(state.get("workflow_mode", "")),
                        "route": str(state.get("route", "")),
                        "agent_role": role,
                        "error_type": "SkippedDueToDependencyError",
                        "message": (
                            f"Skipped `{role}` because previous agent(s) failed: "
                            f"{[item.get('agent_role') for item in dependency_errors]}"
                        ),
                        "dependency_errors": dependency_errors,
                    }
                ]
            }
        attempt = _next_agent_attempt(state, role)
        try:
            if hasattr(runtime, "ainvoke_agent_role"):
                payload = await runtime.ainvoke_agent_role(state, role)
            else:
                payload = runtime.invoke_agent_role(state, role)
        except Exception as exc:
            error = _agent_error_payload(state=state, role=role, error=exc)
            error["agent_attempt"] = attempt
            return {
                "agent_errors": [error]
            }
        payload["agent_attempt"] = attempt
        if payload.get("status") == "error":
            return {
                "agent_runs": [payload],
                "agent_errors": [
                    _agent_error_payload_from_run(
                        state=state,
                        role=role,
                        payload=payload,
                    )
                ],
            }
        invalid_update = validate_payload(state, payload, attempt=attempt)
        if invalid_update is not None:
            return invalid_update
        update: dict[str, Any] = {"agent_runs": [payload]}
        if role == "cwe_candidate_validator":
            update["cwe_classification"] = payload.get("cwe_tool_trace", {})
        return update

    return RunnableLambda(node, afunc=anode, name=f"{role}_agent")


def _latest_agent_run(state: AnnotationState, role: str) -> dict[str, Any] | None:
    for run in reversed(list(state.get("agent_runs") or [])):
        if run.get("agent_role") == role:
            return run
    return None


def _has_active_agent_error(state: AnnotationState, role: str) -> bool:
    return any(str(error.get("agent_role") or "") == role for error in _active_agent_errors(state))


def _runs_for_role(state: AnnotationState, role: str) -> list[dict[str, Any]]:
    return [
        run
        for run in list(state.get("agent_runs") or [])
        if run.get("agent_role") == role
    ]


def _blocking_dependency_errors(state: AnnotationState, role: str) -> list[dict[str, Any]]:
    if role == "security_verifier":
        # This role only reads code. The non-vul graph controls whether it runs;
        # a profiler failure is not an input dependency in independent_full mode.
        return []
    agent_roles = list(state.get("agent_roles") or [])
    role_index = {role_name: index for index, role_name in enumerate(agent_roles)}
    current_index = role_index.get(role)
    if current_index is None:
        return []
    previous_runs = previous_agent_runs_for_role(
        role=role,
        agent_runs=list(state.get("agent_runs") or []),
        agent_roles=agent_roles,
    )
    previous_run_roles = {str(run.get("agent_role")) for run in previous_runs}
    return [
        error
        for error in _active_agent_errors(state)
        if role_index.get(str(error.get("agent_role")), len(agent_roles)) < current_index
        and str(error.get("agent_role")) not in previous_run_roles
    ]


def _subgraph_delta_node(subgraph: Any) -> Any:
    def node(state: AnnotationState) -> dict[str, Any]:
        before_runs = list(state.get("agent_runs") or [])
        before_errors = list(state.get("agent_errors") or [])
        result = subgraph.invoke(dict(state))
        result_runs = list(result.get("agent_runs") or [])
        result_errors = list(result.get("agent_errors") or [])
        update: dict[str, Any] = {}
        if len(result_runs) > len(before_runs):
            update["agent_runs"] = result_runs[len(before_runs) :]
        if len(result_errors) > len(before_errors):
            update["agent_errors"] = result_errors[len(before_errors) :]
        if "cwe_classification" in result and result.get("cwe_classification") != state.get("cwe_classification"):
            update["cwe_classification"] = result["cwe_classification"]
        if "repair_state" in result and result.get("repair_state") != state.get("repair_state"):
            update["repair_state"] = result["repair_state"]
        for key in ("execution", "decision", "stop_node", "errors"):
            if key in result and (key not in state or result.get(key) != state.get(key)):
                update[key] = result[key]
        result_review_queue = list(result.get("review_queue") or [])
        before_review_queue = list(state.get("review_queue") or [])
        if len(result_review_queue) > len(before_review_queue):
            update["review_queue"] = result_review_queue[len(before_review_queue) :]
        if "annotation_summary" in result and result.get(
            "annotation_summary"
        ) != state.get("annotation_summary"):
            update["annotation_summary"] = result["annotation_summary"]
        return update

    async def anode(state: AnnotationState) -> dict[str, Any]:
        before_runs = list(state.get("agent_runs") or [])
        before_errors = list(state.get("agent_errors") or [])
        try:
            result = await subgraph.ainvoke(dict(state))
        except NodeTimeoutError as exc:
            error = _agent_error_payload(
                state=state,
                role=exc.node,
                error=exc,
            )
            error["agent_attempt"] = _next_agent_attempt(state, exc.node)
            return {
                "agent_errors": [error]
            }
        result_runs = list(result.get("agent_runs") or [])
        result_errors = list(result.get("agent_errors") or [])
        update: dict[str, Any] = {}
        if len(result_runs) > len(before_runs):
            update["agent_runs"] = result_runs[len(before_runs) :]
        if len(result_errors) > len(before_errors):
            update["agent_errors"] = result_errors[len(before_errors) :]
        if "cwe_classification" in result and result.get("cwe_classification") != state.get("cwe_classification"):
            update["cwe_classification"] = result["cwe_classification"]
        if "repair_state" in result and result.get("repair_state") != state.get("repair_state"):
            update["repair_state"] = result["repair_state"]
        for key in ("execution", "decision", "stop_node", "errors"):
            if key in result and (key not in state or result.get(key) != state.get(key)):
                update[key] = result[key]
        result_review_queue = list(result.get("review_queue") or [])
        before_review_queue = list(state.get("review_queue") or [])
        if len(result_review_queue) > len(before_review_queue):
            update["review_queue"] = result_review_queue[len(before_review_queue) :]
        if "annotation_summary" in result and result.get(
            "annotation_summary"
        ) != state.get("annotation_summary"):
            update["annotation_summary"] = result["annotation_summary"]
        return update

    return RunnableLambda(node, afunc=anode, name=f"{subgraph.name}_delta")
