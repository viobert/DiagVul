from __future__ import annotations

from typing import Any

from diagvul.annotate.repair.registry import (
    active_targets,
    initial_primary_localizations,
    preserved_primary_issues,
    variant_code,
    variant_id,
)
from diagvul.annotate.inputs.evidence import numbered_code_text


def _model_localization(
    value: dict[str, Any],
    *,
    include_repair_goal: bool = True,
) -> dict[str, Any]:
    fields = {"issue_id", "summary", "line_roles"}
    if include_repair_goal:
        fields.add("repair_goal")
    return {key: item for key, item in value.items() if key in fields}


def _primary_issue_memory(registry: dict[str, Any]) -> dict[str, Any]:
    """Build the compact cross-round memory needed by the repair reviewer.

    This deliberately exposes neither variant ids nor the full registry.  It
    carries only immutable annotation evidence, already-recorded narratives,
    and prior verdicts that affect the next repair decision.
    """

    primary_issues: list[dict[str, Any]] = []
    for localization in initial_primary_localizations(registry):
        item = _model_localization(localization)
        source_id = str(localization.get("code_variant_id") or "original_code")
        source_lines = variant_code(registry, source_id).splitlines()
        relevant_lines = sorted(
            {
                int(role["line"])
                for role in localization.get("line_roles") or []
                if isinstance(role, dict) and isinstance(role.get("line"), int)
            }
        )
        item["annotation_source_lines"] = [
            f"{line}: {source_lines[line - 1]}"
            for line in relevant_lines
            if 1 <= line <= len(source_lines)
        ]
        primary_issues.append(item)

    prior_reviews = []
    for review in registry.get("repair_history") or []:
        if not isinstance(review, dict):
            continue
        prior_reviews.append(
            {
                key: review.get(key)
                for key in (
                    "round",
                    "repair_mode",
                    "target_issue_ids",
                    "fixed_issue_ids",
                    "remaining_issue_ids",
                    "decision",
                    "feedback",
                )
                if review.get(key) not in (None, [], "")
            }
        )
    return {
        "primary_issue_registry": primary_issues,
        "recorded_summary_issue_ids": sorted(
            str(issue_id)
            for issue_id in (registry.get("primary_issue_summaries") or {})
        ),
        "prior_reviews": prior_reviews,
    }


def build_localizer_projection(registry: dict[str, Any]) -> dict[str, Any]:
    active = registry.get("active_repair") or {}
    baseline_id = str(active.get("baseline_variant_id") or "")
    requests = [
        dict(item)
        for item in active.get("pending_localization_requests") or []
        if isinstance(item, dict)
    ]
    if not requests:
        raise ValueError("Localizer projection requires pending localization requests.")
    return {
        "numbered_code_text": numbered_code_text(variant_code(registry, baseline_id)),
        "issues_to_localize": requests,
    }


def build_patch_projection(registry: dict[str, Any]) -> dict[str, Any]:
    active = registry.get("active_repair") or {}
    baseline_id = str(active.get("baseline_variant_id") or "")
    raw_targets = active_targets(registry)
    if not raw_targets:
        raise ValueError("Patch projection requires active repair targets.")
    result: dict[str, Any] = {
        "numbered_code_text": numbered_code_text(variant_code(registry, baseline_id)),
        "repair_targets": [_model_localization(item) for item in raw_targets],
    }
    if active.get("repair_mode") == "minor_validation":
        result["preserved_primary_issues"] = [
            _model_localization(item, include_repair_goal=False)
            for item in preserved_primary_issues(registry)
        ]
    constraints = [
        str(item).strip()
        for item in active.get("retry_constraints") or []
        if str(item).strip()
    ]
    if constraints:
        result["retry_constraints"] = constraints
        reference_id = str(active.get("retry_reference_variant_id") or "")
        if not reference_id:
            raise ValueError(
                "Retry patch projection requires retry_reference_variant_id."
            )
        baseline_variant = (
            (registry.get("code_variants") or {}).get(baseline_id) or {}
        )
        patch_artifact = baseline_variant.get("patch_artifact") or {}
        result["retry_context"] = {
            "code_before_previous_attempt": numbered_code_text(
                variant_code(registry, reference_id)
            ),
            "previous_attempt_diff": str(patch_artifact.get("patch_diff") or ""),
        }
    fixed = [
        str(item)
        for item in active.get("already_fixed_issue_ids") or []
        if str(item).strip()
    ]
    if fixed:
        result["already_fixed_issue_ids"] = fixed
    return result


def build_reviewer_projection(registry: dict[str, Any]) -> dict[str, Any]:
    active = registry.get("active_repair") or {}
    baseline_id = str(active.get("baseline_variant_id") or "")
    mode = str(active.get("repair_mode") or "primary_validation")
    raw_targets = active_targets(registry)
    if not raw_targets:
        raise ValueError("Reviewer projection requires active repair targets.")
    result: dict[str, Any] = {
        "numbered_code_text": numbered_code_text(variant_code(registry, baseline_id)),
        "repair_mode": mode,
        "repair_context": {
            "mapping_source_line_count": len(
                variant_code(registry, "original").splitlines()
            ),
            "retry_baseline": (
                "current_code" if mode == "minor_validation" else "candidate_code"
            ),
        },
        "repair_targets": [_model_localization(item) for item in raw_targets],
    }
    if mode == "primary_validation":
        if (
            registry.get("repair_history")
            or active.get("retry_reference_variant_id")
            or active.get("already_fixed_issue_ids")
        ):
            result["repair_memory"] = _primary_issue_memory(registry)
    else:
        result["repair_memory"] = _primary_issue_memory(registry)
        result["preserved_primary_issues"] = [
            _model_localization(item, include_repair_goal=False)
            for item in preserved_primary_issues(registry)
        ]
        primary_id = variant_id(registry, "primary_fixed_candidate")
        if primary_id:
            result["assembly_context"] = {
                "primary_fixed_code_candidate": numbered_code_text(
                    variant_code(registry, primary_id)
                ),
            }
    return result
