from __future__ import annotations

import copy
from typing import Any

from diagvul.annotate.repair.regions import apply_regions
from diagvul.annotate.repair.registry import (
    MINOR,
    PRIMARY,
    active_target_ids,
    all_issues_fixed,
    apply_primary_line_mapping,
    canonicalize_final_summary_lines,
    issue_ids,
    mark_issue_statuses,
    prepare_localization_requests,
    primary_summary_lines,
    register_code_variant,
    register_localizations,
    set_issue_localizations_for_variant,
    set_variant_ref,
    variant_code,
    variant_id,
)


def _latest_run(state: dict[str, Any], role: str) -> dict[str, Any] | None:
    for run in reversed(list(state.get("agent_runs") or [])):
        if run.get("agent_role") == role:
            return run
    return None


def _runs_for_role(state: dict[str, Any], role: str) -> list[dict[str, Any]]:
    return [
        run
        for run in state.get("agent_runs") or []
        if run.get("agent_role") == role
    ]


def materialize_patch_candidate(
    registry: dict[str, Any], patch: dict[str, Any]
) -> dict[str, Any]:
    active = registry.get("active_repair") or {}
    baseline_id = str(active.get("baseline_variant_id") or "")
    baseline_code = variant_code(registry, baseline_id)
    result = apply_regions(baseline_code, patch.get("patched_regions"))
    return {
        "baseline_variant_id": baseline_id,
        "candidate_code": result.code,
        "patch_diff": result.patch_diff,
        "changed_regions": result.changed_regions,
    }


def _issue_ids(items: list[Any]) -> set[str]:
    return {
        str(item.get("issue_id"))
        for item in items
        if isinstance(item, dict) and item.get("issue_id")
    }


def _queue_update(
    *,
    state: dict[str, Any],
    registry: dict[str, Any],
    validator: dict[str, Any] | None,
    reason: str,
    detail_key: str,
    detail: dict[str, Any],
    repair_exhausted: bool = False,
) -> dict[str, Any]:
    registry["next_node"] = "end"
    registry["needs_review"] = True
    if repair_exhausted:
        registry["exhausted"] = True
    registry[detail_key] = detail
    review_item = {
        "schema_version": "flow4.annotation_workflow_review_queue_item.v1",
        "sample_id": str(state.get("sample_id", "")),
        "workflow_mode": str(state.get("workflow_mode", "")),
        "route": str(state.get("route", "")),
        "gate": "issue_localization_gate",
        "agent_role": "repair_reviewer",
        "verifier_decision": (validator or {}).get("decision"),
        "reason": reason,
        "agent_roles": list(state.get("agent_roles") or []),
        "repair_rounds": int(registry.get("round") or 0),
        "repair_exhausted": repair_exhausted,
        detail_key: detail,
    }
    return {"repair_state": registry, "review_queue": [review_item]}


def update_after_localizer(state: dict[str, Any]) -> dict[str, Any]:
    run = _latest_run(state, "line_localizer")
    if run is None:
        return {}
    response = run.get("structured_response") or {}
    localized = [
        item for item in response.get("issues") or [] if isinstance(item, dict)
    ]
    registry = copy.deepcopy(state.get("repair_state") or {})
    try:
        register_localizations(registry, localized)
    except (KeyError, ValueError) as exc:
        return _queue_update(
            state=state,
            registry=registry,
            validator=None,
            reason="Causal localization did not match the pending issue requests.",
            detail_key="localization_inconsistency",
            detail={"message": str(exc)},
        )
    registry["next_node"] = "patch_generator"
    return {"repair_state": registry}


def _remember_fixed_issue_summaries(
    registry: dict[str, Any],
    *,
    validator: dict[str, Any],
    repair_mode: str,
    fixed_ids: set[str],
) -> dict[str, Any] | None:
    """Persist reviewer prose once, while line ownership stays in the registry."""

    items = [
        dict(item)
        for item in validator.get("fixed_issue_summaries") or []
        if isinstance(item, dict)
    ]
    actual_ids = _issue_ids(items)
    expected_ids = fixed_ids if repair_mode == "primary_validation" else set()
    if actual_ids != expected_ids:
        return {
            "message": (
                "fixed_issue_summaries must describe exactly the primary issues "
                "first verified in this round."
            ),
            "expected_issue_ids": sorted(expected_ids),
            "actual_issue_ids": sorted(actual_ids),
        }
    registered_primary_ids = set(issue_ids(registry, kind=PRIMARY))
    if not actual_ids.issubset(registered_primary_ids):
        return {
            "message": "fixed_issue_summaries contains a non-primary issue.",
            "registered_primary_issue_ids": sorted(registered_primary_ids),
            "actual_issue_ids": sorted(actual_ids),
        }

    memory = registry.setdefault("primary_issue_summaries", {})
    for item in items:
        issue_id = str(item["issue_id"])
        narrative = {
            "issue_id": issue_id,
            "reason_summary": str(item.get("reason_summary") or ""),
            "fix_reason_summary": str(item.get("fix_reason_summary") or ""),
            "keywords": list(item.get("keywords") or []),
        }
        existing = memory.get(issue_id)
        if isinstance(existing, dict) and existing != narrative:
            return {
                "message": "A verified primary issue summary changed across rounds.",
                "issue_id": issue_id,
            }
        memory[issue_id] = narrative
    return None


def _assemble_final_summary(
    registry: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Join persistent reviewer prose with authoritative localization lines."""

    expected_ids = issue_ids(registry, kind=PRIMARY)
    memory = registry.get("primary_issue_summaries") or {}
    actual_ids = {
        str(issue_id)
        for issue_id, item in memory.items()
        if isinstance(item, dict)
    }
    if actual_ids != set(expected_ids):
        raise ValueError(
            "Primary summary memory is incomplete: "
            f"expected={sorted(expected_ids)}, actual={sorted(actual_ids)}."
        )

    issues: list[dict[str, Any]] = []
    for issue_id in expected_ids:
        narrative = memory[issue_id]
        primary_lines, supporting_lines = primary_summary_lines(registry, issue_id)
        issues.append(
            {
                "issue_id": issue_id,
                "primary_lines": primary_lines,
                "supporting_lines": supporting_lines,
                "reason_summary": narrative["reason_summary"],
                "fix_reason_summary": narrative["fix_reason_summary"],
                "keywords": list(narrative["keywords"]),
            }
        )
    return canonicalize_final_summary_lines(registry, {"issues": issues})


def _register_candidate(
    registry: dict[str, Any],
    *,
    round_count: int,
    code: str,
    patch_artifact: dict[str, Any] | None = None,
) -> str:
    active = registry.get("active_repair") or {}
    mode = str(active.get("repair_mode") or "primary_validation")
    prefix = "minor_patch" if mode == "minor_validation" else "primary_patch"
    candidate_id = f"{prefix}_round_{round_count}"
    baseline_id = str(active.get("baseline_variant_id") or "")
    register_code_variant(
        registry,
        variant_id=candidate_id,
        code=code,
        parent_variant_ids=[baseline_id],
        origin=f"patch_generator.round_{round_count}",
    )
    if patch_artifact:
        variant = registry.setdefault("code_variants", {}).get(candidate_id) or {}
        variant["patch_artifact"] = dict(patch_artifact)
    return candidate_id


def _append_history(
    registry: dict[str, Any],
    *,
    candidate_id: str,
    validator: dict[str, Any],
    target_ids: set[str],
    fixed_ids: set[str],
    remaining_ids: set[str],
) -> None:
    active = registry.get("active_repair") or {}
    registry.setdefault("repair_history", []).append(
        {
            "round": registry.get("round"),
            "repair_mode": active.get("repair_mode"),
            "baseline_variant_id": active.get("baseline_variant_id"),
            "candidate_variant_id": candidate_id,
            "target_issue_ids": sorted(target_ids),
            "fixed_issue_ids": sorted(fixed_ids),
            "remaining_issue_ids": sorted(remaining_ids),
            "decision": validator.get("decision"),
            "feedback": validator.get("feedback"),
            "fixed_issue_summary_ids": sorted(
                _issue_ids(validator.get("fixed_issue_summaries") or [])
            ),
        }
    )


def update_after_reviewer(state: dict[str, Any], *, max_rounds: int) -> dict[str, Any]:
    reviewer_run = _latest_run(state, "repair_reviewer")
    patch_run = _latest_run(state, "patch_generator")
    if reviewer_run is None or patch_run is None:
        return {}
    if reviewer_run.get("status") == "error":
        registry = copy.deepcopy(state.get("repair_state") or {})
        registry["next_node"] = "end"
        return {"repair_state": registry}
    validator = reviewer_run.get("structured_response") or {}
    patch = patch_run.get("structured_response") or {}
    registry = copy.deepcopy(state.get("repair_state") or {})
    try:
        patch_candidate = dict(
            patch_run.get("patch_candidate")
            or materialize_patch_candidate(registry, patch)
        )
    except (KeyError, ValueError) as exc:
        return _queue_update(
            state=state,
            registry=registry,
            validator=validator,
            reason="Patch generator regions could not be materialized.",
            detail_key="patch_region_inconsistency",
            detail={"message": str(exc)},
        )
    round_count = len(_runs_for_role(state, "repair_reviewer"))
    registry["round"] = round_count
    registry.setdefault("max_rounds", max_rounds)
    active = registry.get("active_repair") or {}
    mode = str(active.get("repair_mode") or "primary_validation")
    decision = str(validator.get("decision") or "")
    target_ids = set(active_target_ids(registry))
    fixed_ids = {str(item) for item in validator.get("fixed_issue_ids") or []}
    remaining_items = [
        item for item in validator.get("remaining_issues") or [] if isinstance(item, dict)
    ]
    remaining_ids = _issue_ids(remaining_items)

    error: str | None = None
    if not target_ids:
        error = "repair_reviewer ran without active targets."
    elif not fixed_ids.issubset(target_ids) or not remaining_ids.issubset(target_ids):
        error = "reviewer returned non-target issue ids."
    elif decision in {"accept", "retry_localization"} and (
        fixed_ids != target_ids or remaining_ids
    ):
        error = "accept/retry_localization must fix every active target."
    elif decision == "retry_patch" and (
        fixed_ids.intersection(remaining_ids)
        or fixed_ids.union(remaining_ids) != target_ids
    ):
        error = "retry_patch must partition active targets into fixed and remaining."
    elif decision == "retry_patch" and mode == "minor_validation" and fixed_ids:
        error = "a rejected minor candidate cannot preserve partial fixes."
    elif decision == "need_review" and (fixed_ids or remaining_ids):
        error = "need_review cannot carry fixed or remaining issue ids."
    elif mode == "primary_validation" and validator.get("merge_regions"):
        error = "merge_regions is only allowed for minor acceptance."
    elif mode == "primary_validation" and validator.get("line_mapping"):
        error = "line_mapping is only allowed for minor acceptance."
    if error:
        return _queue_update(
            state=state,
            registry=registry,
            validator=validator,
            reason=error,
            detail_key="target_inconsistency",
            detail={
                "message": error,
                "target_issue_ids": sorted(target_ids),
                "fixed_issue_ids": sorted(fixed_ids),
                "remaining_issue_ids": sorted(remaining_ids),
            },
        )

    if decision == "need_review":
        feedback = str(validator.get("feedback") or "").strip()
        return _queue_update(
            state=state,
            registry=registry,
            validator=validator,
            reason=feedback,
            detail_key="reviewer_request",
            detail={"decision": "need_review", "feedback": feedback},
        )

    candidate_id = _register_candidate(
        registry,
        round_count=round_count,
        code=str(patch_candidate["candidate_code"]),
        patch_artifact={
            "patched_regions": patch.get("patched_regions") or [],
            "patch_diff": patch_candidate.get("patch_diff") or "",
            "changed_regions": patch_candidate.get("changed_regions") or [],
        },
    )
    mark_issue_statuses(
        registry,
        variant_id_value=candidate_id,
        fixed_issue_ids=fixed_ids,
        remaining_issue_ids=remaining_ids,
    )
    _append_history(
        registry,
        candidate_id=candidate_id,
        validator=validator,
        target_ids=target_ids,
        fixed_ids=fixed_ids,
        remaining_ids=remaining_ids,
    )

    summary_error = _remember_fixed_issue_summaries(
        registry,
        validator=validator,
        repair_mode=mode,
        fixed_ids=fixed_ids,
    )
    if summary_error:
        return _queue_update(
            state=state,
            registry=registry,
            validator=validator,
            reason=str(summary_error["message"]),
            detail_key="primary_summary_memory_inconsistency",
            detail=summary_error,
        )

    if mode == "primary_validation" and all_issues_fixed(
        registry, variant_id_value=candidate_id, kind=PRIMARY
    ):
        set_variant_ref(registry, "primary_fixed_candidate", candidate_id)

    if decision == "accept":
        if mode == "minor_validation":
            primary_fixed_id = variant_id(registry, "primary_fixed_candidate")
            if not primary_fixed_id:
                return _queue_update(
                    state=state,
                    registry=registry,
                    validator=validator,
                    reason="Minor acceptance is missing a primary fixed candidate.",
                    detail_key="primary_candidate_missing",
                    detail={"message": "primary_fixed_candidate ref is empty"},
                )
            merge_regions = [
                item
                for item in validator.get("merge_regions") or []
                if isinstance(item, dict)
            ]
            if not merge_regions:
                return _queue_update(
                    state=state,
                    registry=registry,
                    validator=validator,
                    reason="Minor acceptance is missing merge_regions.",
                    detail_key="merge_regions_missing",
                    detail={"message": "merge_regions is empty"},
                )
            mappings = [
                item for item in validator.get("line_mapping") or [] if isinstance(item, dict)
            ]
            mapping_error = apply_primary_line_mapping(
                registry,
                target_variant_id=candidate_id,
                mappings=mappings,
            )
            if mapping_error:
                return _queue_update(
                    state=state,
                    registry=registry,
                    validator=validator,
                    reason="Minor line mapping failed deterministic validation.",
                    detail_key="line_mapping_inconsistency",
                    detail=mapping_error,
                )
            merged_id = f"merged_fixed_round_{round_count}"
            try:
                merged_candidate = apply_regions(
                    variant_code(registry, primary_fixed_id),
                    merge_regions,
                )
            except ValueError as exc:
                return _queue_update(
                    state=state,
                    registry=registry,
                    validator=validator,
                    reason="Minor merge regions could not be materialized.",
                    detail_key="merge_region_inconsistency",
                    detail={"message": str(exc)},
                )
            register_code_variant(
                registry,
                variant_id=merged_id,
                code=merged_candidate.code,
                parent_variant_ids=[primary_fixed_id, candidate_id],
                origin="repair_reviewer.merge_regions",
            )
            registry["code_variants"][merged_id]["patch_artifact"] = {
                "merge_regions": merge_regions,
                "patch_diff": merged_candidate.patch_diff,
                "changed_regions": merged_candidate.changed_regions,
            }
            mark_issue_statuses(
                registry,
                variant_id_value=merged_id,
                fixed_issue_ids=set(issue_ids(registry)),
                remaining_issue_ids=set(),
            )
            set_variant_ref(registry, "annotation", candidate_id)
            set_variant_ref(registry, "current", candidate_id)
            set_variant_ref(registry, "minor_fixed", candidate_id)
            set_variant_ref(registry, "all_fixed", merged_id)
        else:
            set_variant_ref(registry, "annotation", "original_code")
            set_variant_ref(registry, "current", "original_code")
            set_variant_ref(registry, "all_fixed", candidate_id)
        try:
            final_summary, corrections = _assemble_final_summary(registry)
        except (KeyError, TypeError, ValueError) as exc:
            return _queue_update(
                state=state,
                registry=registry,
                validator=validator,
                reason=(
                    "Verified primary issue summaries could not be assembled with "
                    "the authoritative localization registry."
                ),
                detail_key="primary_summary_memory_inconsistency",
                detail={"message": str(exc)},
            )
        registry["final_summary"] = final_summary
        if corrections:
            registry["final_summary_line_corrections"] = corrections
        registry["next_node"] = "end"
        return {"repair_state": registry}

    if round_count >= int(registry.get("max_rounds") or max_rounds):
        configured_max_rounds = int(registry.get("max_rounds") or max_rounds)
        return _queue_update(
            state=state,
            registry=registry,
            validator=validator,
            reason="Repair validation exhausted the maximum rounds without acceptance.",
            detail_key="repair_exhaustion",
            detail={
                "max_rounds": configured_max_rounds,
                "last_decision": decision,
                "remaining_issue_ids": sorted(remaining_ids),
            },
            repair_exhausted=True,
        )

    if decision == "retry_patch":
        retry_reference_id = str(active.get("baseline_variant_id") or "")
        cumulative_fixed_ids = {
            str(issue_id)
            for issue_id in active.get("already_fixed_issue_ids") or []
            if str(issue_id).strip()
        }
        cumulative_fixed_ids.update(fixed_ids)
        if mode == "primary_validation":
            set_variant_ref(registry, "current", candidate_id)
            baseline_id = candidate_id
        else:
            baseline_id = str(active.get("baseline_variant_id") or "")
        set_issue_localizations_for_variant(
            registry,
            variant_id_value=baseline_id,
            issues=remaining_items,
        )
        active.update(
            {
                "baseline_variant_id": baseline_id,
                "target_issue_ids": sorted(remaining_ids),
                "retry_constraints": [str(validator.get("feedback") or "")],
                "retry_reference_variant_id": retry_reference_id,
                "already_fixed_issue_ids": (
                    sorted(cumulative_fixed_ids)
                    if mode == "primary_validation"
                    else []
                ),
                "pending_localization_requests": [],
            }
        )
        registry["next_node"] = "patch_generator"
        return {"repair_state": registry}

    if decision == "retry_localization":
        if mode == "minor_validation":
            set_variant_ref(registry, "annotation", candidate_id)
            set_variant_ref(registry, "current", candidate_id)
            set_variant_ref(registry, "minor_fixed", candidate_id)
            baseline_id = candidate_id
        else:
            baseline_id = str(variant_id(registry, "annotation") or "original_code")
            set_variant_ref(registry, "current", baseline_id)
        requests = [
            item
            for item in validator.get("localization_requests") or []
            if isinstance(item, dict)
        ]
        prepare_localization_requests(
            registry,
            requests=requests,
            kind=MINOR,
            baseline_variant_id=baseline_id,
        )
        registry["next_node"] = "line_localizer"
        return {"repair_state": registry}

    return _queue_update(
        state=state,
        registry=registry,
        validator=validator,
        reason=f"Unsupported repair reviewer decision: {decision!r}.",
        detail_key="reviewer_decision_inconsistency",
        detail={"decision": decision},
    )


def current_code(registry: dict[str, Any]) -> str:
    return variant_code(registry, "current")
