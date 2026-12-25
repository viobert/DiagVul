from __future__ import annotations

from typing import Any

from diagvul.annotate.repair.registry import (
    PRIMARY,
    issue_ids,
    primary_summary_lines,
    variant_code,
)
from diagvul.annotate.result_protocol import (
    active_agent_errors as _active_agent_errors,
    result_update as _result_update,
    root_error_stop_node as _root_error_stop_node,
    workflow_error_update as _workflow_error_update,
)
from diagvul.annotate.schema import (
    AnnotationSummary,
    RepairFinalSummary,
    SecurityVerifierDecision,
)


ANNOTATION_SUMMARIZER_ROLE = "annotation_summarizer"
DEFAULT_EXPORT_GATE_MODE = "rules"


def _line_list(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    result: list[int] = []
    for item in value:
        if isinstance(item, int) and item not in result:
            result.append(item)
    return result


def _latest_run(state: dict[str, Any], role: str) -> dict[str, Any] | None:
    for run in reversed(list(state.get("agent_runs") or [])):
        if run.get("agent_role") == role:
            return run
    return None


def _annotation_line_count(registry: dict[str, Any]) -> int:
    for ref_name in ("annotation", "current", "original"):
        try:
            return len(variant_code(registry, ref_name).splitlines())
        except KeyError:
            continue
    return 0


def _valid_lines(lines: list[int], *, line_count: int) -> bool:
    return bool(lines) and all(1 <= line <= line_count for line in lines)


def _review_response(
    reason: str,
    *,
    rejected_sources: list[str] | None = None,
) -> dict[str, Any]:
    return AnnotationSummary.model_validate(
        {
            "status": "needs_review",
            "final_lines": [],
            "final_cwe_id": [],
            "line_confidence": None,
            "cwe_confidence": None,
            "reason": reason,
            "trace_digest": {
                "accepted_sources": [],
                "rejected_sources": rejected_sources or ["annotation_summarizer.rules"],
                "final_line_basis": [],
                "final_cwe_basis": [],
                "unresolved_risks": [reason],
            },
        }
    ).model_dump(mode="json")


def _confidence(value: Any, *, default: str) -> str:
    text = str(value or "").strip()
    if text in {"high", "medium", "low"}:
        return text
    return default


def build_nonvul_annotation_summarizer_payload(
    state: dict[str, Any],
) -> dict[str, Any]:
    """Build the deterministic final summary for an accepted non-vul sample."""
    run = _latest_run(state, "security_verifier")
    if run is None:
        raise ValueError("Accepted non-vul sample has no security_verifier result.")
    response = SecurityVerifierDecision.model_validate(
        run.get("structured_response") or {}
    )
    if response.decision != "non_vul" or response.quality not in {"high", "medium"}:
        raise ValueError(
            "Accepted non-vul sample requires security_verifier decision=non_vul "
            "and quality in {high, medium}."
        )

    line_basis = [
        {"line": line, "reason": response.danger_point}
        for line in response.focus_lines
    ]
    line_basis.extend(
        {"line": line, "reason": response.safety_basis}
        for line in response.safety_lines
    )
    summary = {
        "status": "accept",
        "final_lines": list(response.focus_lines),
        "safety_lines": list(response.safety_lines),
        "final_cwe_id": [],
        "line_confidence": response.quality,
        "cwe_confidence": None,
        "risk_surface": response.risk_surface,
        "quality": response.quality,
        "danger_point": response.danger_point,
        "safety_basis": response.safety_basis,
        "reason": response.final_reason,
        "trace_digest": {
            "accepted_sources": [
                "security_verifier",
                "annotation_summarizer.rules",
            ],
            "rejected_sources": ["security_profiler.final_decision"],
            "final_line_basis": line_basis,
            "final_cwe_basis": [],
            "unresolved_risks": [],
        },
    }
    return {
        "schema_version": "flow4.annotation_workflow_agent_run.v1",
        "sample_id": str(state.get("sample_id", "")),
        "route": str(state.get("route", "")),
        "workflow_mode": str(state.get("workflow_mode", "")),
        "agent_role": ANNOTATION_SUMMARIZER_ROLE,
        "model": "rules",
        "model_profile": "rules",
        "api_profile": "local",
        "structured_response_transport": "DiagVul non-vul summarizer rules",
        "structured_response": summary,
        "message_count": 0,
        "status": "ok",
        "summarizer_mode": DEFAULT_EXPORT_GATE_MODE,
    }


def build_annotation_summarizer_payload(state: dict[str, Any]) -> dict[str, Any]:
    """Build a synthetic node payload that finalizes export-ready annotations.

    This intentionally checks only the final export contract. Earlier agent nodes
    are responsible for vulnerability truth, repair validity, and CWE selection.
    """

    registry = state.get("repair_state") or {}
    final_summary = registry.get("final_summary") or {}
    summary_items = [
        item for item in final_summary.get("issues") or [] if isinstance(item, dict)
    ]
    summary_contract_error = ""
    if summary_items:
        try:
            validated_summary = RepairFinalSummary.model_validate(final_summary)
            summary_items = [item.model_dump() for item in validated_summary.issues]
        except ValueError as exc:
            summary_contract_error = str(exc)
    primary_ids = set(issue_ids(registry, kind=PRIMARY))
    summary_ids = {
        str(item.get("issue_id"))
        for item in summary_items
        if str(item.get("issue_id") or "").strip()
    }
    if not primary_ids:
        response = _review_response("No primary issues are registered for export.")
    elif not summary_items:
        response = _review_response(
            "Repair validation did not provide final_summary issues."
        )
    elif summary_contract_error:
        response = _review_response(
            "Repair final_summary does not satisfy the export contract: "
            + summary_contract_error
        )
    elif summary_ids != primary_ids:
        response = _review_response(
            "final_summary issue ids do not match registered primary issues: "
            f"expected={sorted(primary_ids)}, actual={sorted(summary_ids)}."
        )
    else:
        line_count = _annotation_line_count(registry)
        line_errors: list[str] = []
        final_lines: list[int] = []
        line_basis: list[dict[str, Any]] = []
        for item in summary_items:
            issue_id = str(item.get("issue_id"))
            primary_lines = _line_list(item.get("primary_lines"))
            supporting_lines = _line_list(item.get("supporting_lines"))
            try:
                expected_primary, expected_supporting = primary_summary_lines(
                    registry, issue_id
                )
            except (KeyError, ValueError) as exc:
                line_errors.append(f"{issue_id}: {exc}")
            else:
                if (
                    primary_lines != expected_primary
                    or supporting_lines != expected_supporting
                ):
                    line_errors.append(
                        f"{issue_id}: summary lines disagree with localization roles; "
                        f"expected primary={expected_primary}, "
                        f"supporting={expected_supporting}; actual "
                        f"primary={primary_lines}, supporting={supporting_lines}"
                    )
            if not _valid_lines(primary_lines, line_count=line_count):
                line_errors.append(f"{issue_id}: invalid or empty primary_lines")
            invalid_support = [
                line for line in supporting_lines if line < 1 or line > line_count
            ]
            if invalid_support:
                line_errors.append(
                    f"{issue_id}: supporting_lines out of range {invalid_support}"
                )
            for line in primary_lines:
                if line not in final_lines:
                    final_lines.append(line)
                line_basis.append(
                    {
                        "line": line,
                        "reason": str(item.get("reason_summary") or issue_id),
                    }
                )

        cwe_run = _latest_run(state, "cwe_candidate_validator")
        cwe_response = (cwe_run or {}).get("structured_response") or {}
        cwe_items = [
            item
            for item in cwe_response.get("issue_cwes") or []
            if isinstance(item, dict)
        ]
        cwe_by_issue = {
            str(item.get("issue_id")): str(item.get("cwe_id") or "")
            for item in cwe_items
            if str(item.get("issue_id") or "").strip()
        }
        cwe_errors = [
            issue_id
            for issue_id in sorted(primary_ids)
            if not cwe_by_issue.get(issue_id)
        ]
        if line_errors:
            response = _review_response(
                "Final summary line fields are not export-ready: "
                + "; ".join(line_errors)
            )
        elif cwe_errors:
            response = _review_response(
                "Missing issue-level CWE assignments for primary issues: "
                f"{cwe_errors}."
            )
        else:
            final_cwes: list[str] = []
            cwe_basis: list[str] = []
            for issue_id in sorted(primary_ids):
                cwe_id = cwe_by_issue[issue_id]
                if cwe_id not in final_cwes:
                    final_cwes.append(cwe_id)
                cwe_basis.append(f"{issue_id}: {cwe_id}")
            response = AnnotationSummary.model_validate(
                {
                    "status": "accept",
                    "final_lines": final_lines,
                    "final_cwe_id": final_cwes,
                    "line_confidence": "high",
                    "cwe_confidence": _confidence(
                        cwe_response.get("confidence"), default="medium"
                    ),
                    "reason": (
                        "Final summary issues, primary issue registry, and "
                        "issue-level CWE assignments are export-ready."
                    ),
                    "trace_digest": {
                        "accepted_sources": [
                            "repair_reviewer.fixed_issue_summaries",
                            "repair_registry.canonical_line_roles",
                            "cwe_candidate_validator.issue_cwes",
                            "annotation_summarizer.rules",
                        ],
                        "rejected_sources": [],
                        "final_line_basis": line_basis,
                        "final_cwe_basis": cwe_basis,
                        "unresolved_risks": [],
                    },
                }
            ).model_dump(mode="json")

    return {
        "schema_version": "flow4.annotation_workflow_agent_run.v1",
        "sample_id": str(state.get("sample_id", "")),
        "route": str(state.get("route", "")),
        "workflow_mode": str(state.get("workflow_mode", "")),
        "agent_role": ANNOTATION_SUMMARIZER_ROLE,
        "model": "rules",
        "model_profile": "rules",
        "api_profile": "local",
        "structured_response_transport": "DiagVul annotation summarizer rules",
        "structured_response": response,
        "message_count": 0,
        "status": "ok",
        "summarizer_mode": DEFAULT_EXPORT_GATE_MODE,
    }


def annotation_summarizer_update(state: dict[str, Any]) -> dict[str, Any]:
    if state.get("route") == "nonvul_assessment":
        if not (
            state.get("execution") == "completed"
            and state.get("decision") == "accepted"
        ):
            return {}
        if state.get("annotation_summary"):
            return {}
        try:
            payload = build_nonvul_annotation_summarizer_payload(state)
        except (TypeError, ValueError) as exc:
            return _workflow_error_update(
                state,
                stop_node=ANNOTATION_SUMMARIZER_ROLE,
                message=f"Non-vul annotation summary is not export-ready: {exc}",
            )
        return {"annotation_summary": payload}

    if state.get("execution"):
        return {}
    if _active_agent_errors(state) or state.get("errors"):
        return _result_update(
            execution="error",
            decision=None,
            stop_node=_root_error_stop_node(state),
        )

    workflow_mode = str(state.get("workflow_mode") or "")
    if state.get("review_queue"):
        first_item = list(state.get("review_queue") or [])[0]
        return _result_update(
            execution="completed",
            decision="review",
            stop_node=str(first_item.get("gate") or "") or None,
        )

    repair_state = state.get("repair_state") or {}
    if (
        "repair_reviewer" in state.get("agent_roles", [])
        and not repair_state.get("final_summary")
    ):
        return _workflow_error_update(
            state,
            stop_node="issue_localization_gate",
            message="Issue localization ended without a final summary or review decision.",
        )

    if workflow_mode == "code_only":
        run = _latest_run(state, "code_evidence_checker")
        response = (run or {}).get("structured_response") or {}
        inspection_decision = str(response.get("decision") or "")
        mapped_decision = {
            "vulnerable": "accepted",
            "non_vulnerable": "rejected",
            "insufficient_evidence": "rejected",
            "need_review": "review",
            "invalid_input": "excluded",
        }.get(inspection_decision)
        if mapped_decision is not None:
            update = _result_update(
                execution="completed",
                decision=mapped_decision,
                stop_node="code_evidence_checker",
            )
            if mapped_decision == "review":
                update["review_queue"] = [
                    {
                        "schema_version": (
                            "flow4.annotation_workflow_review_queue_item.v1"
                        ),
                        "sample_id": str(state.get("sample_id", "")),
                        "workflow_mode": workflow_mode,
                        "route": str(state.get("route", "")),
                        "gate": "code_evidence_checker",
                        "verifier_decision": inspection_decision,
                        "reason": str(response.get("reason") or ""),
                        "findings": list(response.get("findings") or []),
                        "evidence_lines": [
                            dict(item)
                            for item in (response.get("evidence_lines") or [])
                        ],
                        "missing_context": list(
                            response.get("missing_context") or []
                        ),
                        "agent_roles": list(state.get("agent_roles") or []),
                    }
                ]
            return update
        return _workflow_error_update(
            state,
            stop_node="code_evidence_checker",
            message="Code evidence checker did not produce a supported decision.",
        )

    if workflow_mode == "vulnerability_review":
        return _result_update(
            execution="completed",
            decision="accepted",
            stop_node="evidence_reviewer",
        )
    if workflow_mode == "line_localization":
        return _result_update(
            execution="completed",
            decision="accepted",
            stop_node="line_localizer",
        )
    if workflow_mode == "repair_review":
        return _result_update(
            execution="completed",
            decision="accepted",
            stop_node="repair_reviewer",
        )

    payload = build_annotation_summarizer_payload(state)
    response = payload.get("structured_response") or {}
    status = str(response.get("status") or "")
    mapped_decision = {
        "accept": "accepted",
        "unsupported": "rejected",
        "needs_review": "review",
    }.get(status)
    if mapped_decision is None:
        return _workflow_error_update(
            state,
            stop_node=ANNOTATION_SUMMARIZER_ROLE,
            message="Annotation summarizer did not produce a supported status.",
        )
    update = {
        "agent_runs": [payload],
        "annotation_summary": payload,
        **_result_update(
            execution="completed",
            decision=mapped_decision,
            stop_node=ANNOTATION_SUMMARIZER_ROLE,
        ),
    }
    if mapped_decision == "review":
        update["review_queue"] = [
            {
                "schema_version": "flow4.annotation_workflow_review_queue_item.v1",
                "sample_id": str(state.get("sample_id", "")),
                "workflow_mode": workflow_mode,
                "route": str(state.get("route", "")),
                "gate": ANNOTATION_SUMMARIZER_ROLE,
                "verifier_decision": status,
                "reason": str(response.get("reason") or ""),
                "agent_roles": list(state.get("agent_roles") or []),
            }
        ]
    return update
