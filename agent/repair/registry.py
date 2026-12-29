from __future__ import annotations

import copy
import re
from collections import Counter
from typing import Any, Iterable


PRIMARY = "primary"
MINOR = "minor"


def create_repair_registry(code: str, *, max_rounds: int) -> dict[str, Any]:
    registry: dict[str, Any] = {
        "round": 0,
        "max_rounds": max_rounds,
        "code_variants": {},
        "variant_refs": {
            "original": "original_code",
            "current": "original_code",
            "annotation": "original_code",
            "primary_fixed_candidate": None,
            "minor_fixed": None,
            "all_fixed": None,
        },
        "issues_by_id": {},
        "line_mappings": [],
        "active_repair": {
            "repair_mode": "primary_validation",
            "baseline_variant_id": "original_code",
            "target_issue_ids": [],
            "preserved_issue_ids": [],
            "pending_localization_requests": [],
            "retry_constraints": [],
            "retry_reference_variant_id": None,
            "already_fixed_issue_ids": [],
        },
        "repair_history": [],
        "primary_issue_summaries": {},
    }
    register_code_variant(
        registry,
        variant_id="original_code",
        code=code,
        parent_variant_ids=[],
        origin="sample.code",
    )
    return registry


def register_code_variant(
    registry: dict[str, Any],
    *,
    variant_id: str,
    code: str,
    parent_variant_ids: list[str],
    origin: str,
) -> None:
    if not variant_id.strip():
        raise ValueError("variant_id must be non-empty.")
    if not code.strip():
        raise ValueError(f"Code variant {variant_id!r} must be non-empty.")
    variants = registry.setdefault("code_variants", {})
    if variant_id in variants:
        if variants[variant_id].get("code") != code:
            raise ValueError(f"Code variant {variant_id!r} already has different code.")
        return
    for parent_id in parent_variant_ids:
        if parent_id not in variants:
            raise ValueError(
                f"Parent code variant {parent_id!r} is missing for {variant_id!r}."
            )
    variants[variant_id] = {
        "code": code,
        "parent_variant_ids": list(parent_variant_ids),
        "origin": origin,
        "line_count": len(code.splitlines()),
    }
    parent_id = parent_variant_ids[0] if parent_variant_ids else None
    for issue in registry.setdefault("issues_by_id", {}).values():
        statuses = issue.setdefault("repair_status_by_variant", {})
        if parent_id and parent_id in statuses:
            statuses[variant_id] = statuses[parent_id]


def variant_id(registry: dict[str, Any], ref_name: str) -> str | None:
    value = (registry.get("variant_refs") or {}).get(ref_name)
    return str(value) if isinstance(value, str) and value else None


def variant_code(registry: dict[str, Any], ref_or_variant: str) -> str:
    resolved = variant_id(registry, ref_or_variant) or ref_or_variant
    variant = (registry.get("code_variants") or {}).get(resolved)
    if not isinstance(variant, dict) or not str(variant.get("code") or "").strip():
        raise KeyError(f"Code variant {resolved!r} is missing.")
    return str(variant["code"])


def set_variant_ref(registry: dict[str, Any], ref_name: str, value: str | None) -> None:
    if value is not None and value not in (registry.get("code_variants") or {}):
        raise KeyError(f"Cannot point {ref_name!r} at missing variant {value!r}.")
    registry.setdefault("variant_refs", {})[ref_name] = value


def issue_ids(registry: dict[str, Any], *, kind: str | None = None) -> list[str]:
    issues = registry.get("issues_by_id") or {}
    return [
        str(issue_id)
        for issue_id, issue in issues.items()
        if kind is None or str((issue or {}).get("kind")) == kind
    ]


def _next_issue_number(registry: dict[str, Any]) -> int:
    numbers = []
    for issue_id in issue_ids(registry):
        match = re.fullmatch(r"VULN-(\d+)", issue_id)
        if match:
            numbers.append(int(match.group(1)))
    return max(numbers, default=0) + 1


def prepare_localization_requests(
    registry: dict[str, Any],
    *,
    requests: Iterable[dict[str, Any]],
    kind: str,
    baseline_variant_id: str,
) -> list[dict[str, Any]]:
    if kind not in {PRIMARY, MINOR}:
        raise ValueError(f"Unsupported issue kind: {kind!r}.")
    if baseline_variant_id not in (registry.get("code_variants") or {}):
        raise KeyError(f"Localization baseline {baseline_variant_id!r} is missing.")
    next_number = _next_issue_number(registry)
    prepared: list[dict[str, Any]] = []
    for offset, request in enumerate(requests):
        if not isinstance(request, dict):
            raise ValueError("Every localization request must be an object.")
        summary = str(request.get("summary") or "").strip()
        issue = str(request.get("issue") or "").strip()
        if not summary or not issue:
            raise ValueError("Localization requests require summary and issue.")
        prepared.append(
            {
                "issue_id": f"VULN-{next_number + offset:03d}",
                "summary": summary,
                "issue": issue,
            }
        )
    if not prepared:
        raise ValueError("At least one localization request is required.")
    active = registry.setdefault("active_repair", {})
    active.update(
        {
            "repair_mode": (
                "primary_validation" if kind == PRIMARY else "minor_validation"
            ),
            "baseline_variant_id": baseline_variant_id,
            "target_issue_ids": [],
            "preserved_issue_ids": (
                issue_ids(registry, kind=PRIMARY) if kind == MINOR else []
            ),
            "pending_localization_requests": prepared,
            "retry_constraints": [],
            "retry_reference_variant_id": None,
            "already_fixed_issue_ids": [],
            "pending_issue_kind": kind,
        }
    )
    set_variant_ref(registry, "current", baseline_variant_id)
    return prepared


def register_localizations(
    registry: dict[str, Any], issues: list[dict[str, Any]]
) -> None:
    active = registry.get("active_repair") or {}
    expected = {
        str(item.get("issue_id"))
        for item in active.get("pending_localization_requests") or []
        if isinstance(item, dict) and item.get("issue_id")
    }
    actual = {
        str(item.get("issue_id"))
        for item in issues
        if isinstance(item, dict) and item.get("issue_id")
    }
    if not expected or actual != expected:
        raise ValueError(
            "Localized issue ids must exactly match pending request ids: "
            f"expected={sorted(expected)}, actual={sorted(actual)}."
        )
    baseline_variant_id = str(active.get("baseline_variant_id") or "")
    kind = str(active.get("pending_issue_kind") or "")
    issues_by_id = registry.setdefault("issues_by_id", {})
    for raw_issue in issues:
        issue_id = str(raw_issue["issue_id"])
        localization = dict(raw_issue)
        localization["code_variant_id"] = baseline_variant_id
        issue = issues_by_id.setdefault(
            issue_id,
            {
                "kind": kind,
                "initial_localization_variant_id": baseline_variant_id,
                "localizations_by_variant": {},
                "repair_status_by_variant": {},
            },
        )
        if str(issue.get("kind")) != kind:
            raise ValueError(f"Issue {issue_id} changed kind across localizations.")
        localizations = issue.setdefault("localizations_by_variant", {})
        if baseline_variant_id in localizations:
            raise ValueError(
                f"Issue {issue_id} already has localization for {baseline_variant_id}."
            )
        localizations[baseline_variant_id] = localization
        issue["initial_localization"] = issue.get("initial_localization") or localization
        issue.setdefault("repair_status_by_variant", {})[baseline_variant_id] = "present"
    active["target_issue_ids"] = sorted(actual)
    active["pending_localization_requests"] = []
    active.pop("pending_issue_kind", None)


def set_issue_localizations_for_variant(
    registry: dict[str, Any],
    *,
    variant_id_value: str,
    issues: list[dict[str, Any]],
) -> None:
    for raw_issue in issues:
        issue_id = str(raw_issue.get("issue_id") or "")
        issue = (registry.get("issues_by_id") or {}).get(issue_id)
        if not isinstance(issue, dict):
            raise KeyError(f"Cannot update unknown issue {issue_id!r}.")
        localization = dict(raw_issue)
        localization["code_variant_id"] = variant_id_value
        issue.setdefault("localizations_by_variant", {})[variant_id_value] = localization
        issue.setdefault("repair_status_by_variant", {})[variant_id_value] = "present"


def active_target_ids(registry: dict[str, Any]) -> list[str]:
    return [str(item) for item in (registry.get("active_repair") or {}).get("target_issue_ids") or []]


def active_targets(registry: dict[str, Any]) -> list[dict[str, Any]]:
    active = registry.get("active_repair") or {}
    baseline = str(active.get("baseline_variant_id") or "")
    targets: list[dict[str, Any]] = []
    for issue_id in active_target_ids(registry):
        issue = (registry.get("issues_by_id") or {}).get(issue_id) or {}
        localization = (issue.get("localizations_by_variant") or {}).get(baseline)
        if not isinstance(localization, dict):
            raise KeyError(
                f"Active issue {issue_id} has no localization for {baseline!r}."
            )
        targets.append(dict(localization))
    return targets


def initial_primary_localizations(registry: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for issue_id in issue_ids(registry, kind=PRIMARY):
        issue = (registry.get("issues_by_id") or {}).get(issue_id) or {}
        localization = issue.get("initial_localization")
        if isinstance(localization, dict):
            result.append(dict(localization))
    return result


def preserved_primary_issues(registry: dict[str, Any]) -> list[dict[str, Any]]:
    preserved = []
    for localization in initial_primary_localizations(registry):
        preserved.append(
            {
                key: value
                for key, value in localization.items()
                if key in {"issue_id", "summary", "line_roles", "code_variant_id"}
            }
        )
    return preserved


def mark_issue_statuses(
    registry: dict[str, Any],
    *,
    variant_id_value: str,
    fixed_issue_ids: set[str],
    remaining_issue_ids: set[str],
) -> None:
    for issue_id, issue in (registry.get("issues_by_id") or {}).items():
        statuses = issue.setdefault("repair_status_by_variant", {})
        if issue_id in fixed_issue_ids:
            statuses[variant_id_value] = "fixed"
        elif issue_id in remaining_issue_ids:
            statuses[variant_id_value] = "present"


def all_issues_fixed(
    registry: dict[str, Any], *, variant_id_value: str, kind: str
) -> bool:
    ids = issue_ids(registry, kind=kind)
    return bool(ids) and all(
        ((registry.get("issues_by_id") or {}).get(issue_id) or {})
        .get("repair_status_by_variant", {})
        .get(variant_id_value)
        == "fixed"
        for issue_id in ids
    )


def apply_primary_line_mapping(
    registry: dict[str, Any],
    *,
    target_variant_id: str,
    mappings: list[dict[str, Any]],
) -> dict[str, Any] | None:
    initial = initial_primary_localizations(registry)
    expected_lines = {
        int(role["line"])
        for localization in initial
        for role in localization.get("line_roles") or []
        if isinstance(role, dict) and isinstance(role.get("line"), int)
    }
    source_counts = Counter(
        int(item["from_line"])
        for item in mappings
        if isinstance(item, dict) and isinstance(item.get("from_line"), int)
    )
    actual_lines = set(source_counts)
    errors: list[str] = []
    if actual_lines != expected_lines:
        errors.append(
            "line_mapping source coverage mismatch: "
            f"expected={sorted(expected_lines)}, actual={sorted(actual_lines)}"
        )
    duplicates = sorted(line for line, count in source_counts.items() if count != 1)
    if duplicates:
        errors.append(f"line_mapping source lines must appear once: {duplicates}")
    target_code = variant_code(registry, target_variant_id)
    target_lines = target_code.splitlines()
    mapping_by_source: dict[int, dict[str, Any]] = {}
    for item in mappings:
        if not isinstance(item, dict) or not isinstance(item.get("from_line"), int):
            errors.append("line_mapping contains an invalid from_line")
            continue
        source_line = int(item["from_line"])
        to_lines = item.get("to_lines") or []
        if not to_lines or any(not isinstance(line, int) for line in to_lines):
            errors.append(f"line_mapping {source_line} has invalid to_lines")
            continue
        if len(to_lines) != len(set(to_lines)):
            errors.append(f"line_mapping {source_line} has duplicate to_lines")
        invalid_targets = [line for line in to_lines if line < 1 or line > len(target_lines)]
        if invalid_targets:
            errors.append(
                f"line_mapping {source_line} targets out-of-range lines {invalid_targets}"
            )
        mapping_by_source[source_line] = item

    minor_overlap = {
        int(role["line"])
        for target in active_targets(registry)
        for role in target.get("line_roles") or []
        if isinstance(role, dict) and isinstance(role.get("line"), int)
    }
    for localization in initial:
        source_variant = str(localization.get("code_variant_id") or "")
        source_lines = variant_code(registry, source_variant).splitlines()
        for role in localization.get("line_roles") or []:
            if not isinstance(role, dict) or not isinstance(role.get("line"), int):
                continue
            source_line = int(role["line"])
            mapping = mapping_by_source.get(source_line)
            if mapping is None:
                continue
            if role.get("role") not in {"root_cause", "sink"}:
                continue
            if source_variant == str((registry.get("active_repair") or {}).get("baseline_variant_id")) and source_line in minor_overlap:
                continue
            to_lines = mapping.get("to_lines") or []
            if len(to_lines) != 1:
                errors.append(
                    f"protected causal line {source_line} must map to exactly one target"
                )
                continue
            target_line = int(to_lines[0])
            if 1 <= source_line <= len(source_lines) and 1 <= target_line <= len(target_lines):
                if source_lines[source_line - 1].strip() != target_lines[target_line - 1].strip():
                    errors.append(
                        "protected causal line text changed: "
                        f"{source_variant}:{source_line} -> {target_variant_id}:{target_line}"
                    )

    if errors:
        return {"message": "Invalid primary line mapping.", "errors": errors}

    stored_mapping = {
        "from_variant_id": (
            initial[0].get("code_variant_id") if initial else "original_code"
        ),
        "to_variant_id": target_variant_id,
        "items": [dict(item) for item in mappings],
    }
    registry.setdefault("line_mappings", []).append(stored_mapping)
    for localization in initial:
        issue_id = str(localization.get("issue_id") or "")
        mapped_roles: list[dict[str, Any]] = []
        for role in localization.get("line_roles") or []:
            source_line = int(role["line"])
            mapping = mapping_by_source[source_line]
            for target_line in mapping["to_lines"]:
                mapped_roles.append(
                    {
                        "line": int(target_line),
                        "role": role.get("role"),
                        # A line map proves identity/relocation only.  The
                        # localizer's reason remains the authoritative causal
                        # explanation consumed by CWE retrieval and export.
                        "reason": str(role.get("reason") or ""),
                    }
                )
        mapped = {
            "issue_id": issue_id,
            "summary": localization.get("summary"),
            "line_roles": mapped_roles,
            "repair_goal": localization.get("repair_goal"),
            "code_variant_id": target_variant_id,
            "mapped_from_variant_id": localization.get("code_variant_id"),
        }
        issue = (registry.get("issues_by_id") or {}).get(issue_id) or {}
        issue.setdefault("localizations_by_variant", {})[target_variant_id] = mapped
        issue["mapped_localization_variant_id"] = target_variant_id
    return None


def mapped_primary_localization(
    registry: dict[str, Any], issue_id: str
) -> dict[str, Any] | None:
    issue = (registry.get("issues_by_id") or {}).get(issue_id) or {}
    mapped_variant = issue.get("mapped_localization_variant_id")
    if mapped_variant:
        mapped = (issue.get("localizations_by_variant") or {}).get(mapped_variant)
        return dict(mapped) if isinstance(mapped, dict) else None
    initial = issue.get("initial_localization")
    return dict(initial) if isinstance(initial, dict) else None


def primary_summary_lines(
    registry: dict[str, Any], issue_id: str
) -> tuple[list[int], list[int]]:
    """Project authoritative localization roles into final-summary line fields.

    The localizer (or the validated minor line mapping) owns line roles.  The
    repair reviewer owns the prose that explains the defect and accepted fix;
    it must not independently reclassify context lines as causal lines while
    producing that prose.
    """

    localization = mapped_primary_localization(registry, issue_id)
    if not isinstance(localization, dict):
        raise KeyError(
            f"Primary issue {issue_id!r} has no localization for final summary."
        )

    primary_lines: list[int] = []
    supporting_lines: list[int] = []
    seen_lines: dict[int, str] = {}
    for item in localization.get("line_roles") or []:
        if not isinstance(item, dict) or not isinstance(item.get("line"), int):
            raise ValueError(
                f"Primary issue {issue_id!r} has an invalid localized line role."
            )
        line = int(item["line"])
        role = str(item.get("role") or "")
        if role not in {"root_cause", "sink", "context"}:
            raise ValueError(
                f"Primary issue {issue_id!r} has unsupported line role {role!r}."
            )
        if line in seen_lines:
            raise ValueError(
                f"Primary issue {issue_id!r} maps line {line} to both "
                f"{seen_lines[line]!r} and {role!r}."
            )
        seen_lines[line] = role
        if role in {"root_cause", "sink"}:
            primary_lines.append(line)
        else:
            supporting_lines.append(line)

    if not primary_lines:
        raise ValueError(
            f"Primary issue {issue_id!r} has no root_cause or sink summary line."
        )
    primary_lines.sort()
    supporting_lines.sort()
    return primary_lines, supporting_lines


def canonicalize_final_summary_lines(
    registry: dict[str, Any], summary: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Replace reviewer line classifications with authoritative role projections."""

    normalized = copy.deepcopy(summary)
    issues = normalized.get("issues")
    if not isinstance(issues, list) or not issues:
        raise ValueError("Final summary has no issues to canonicalize.")

    corrections: list[dict[str, Any]] = []
    for item in issues:
        if not isinstance(item, dict):
            raise ValueError("Final summary contains a non-object issue.")
        issue_id = str(item.get("issue_id") or "").strip()
        if not issue_id:
            raise ValueError("Final summary contains an empty issue_id.")
        primary_lines, supporting_lines = primary_summary_lines(registry, issue_id)
        reviewer_primary = list(item.get("primary_lines") or [])
        reviewer_supporting = list(item.get("supporting_lines") or [])
        if (
            reviewer_primary != primary_lines
            or reviewer_supporting != supporting_lines
        ):
            corrections.append(
                {
                    "issue_id": issue_id,
                    "reviewer_primary_lines": reviewer_primary,
                    "reviewer_supporting_lines": reviewer_supporting,
                    "canonical_primary_lines": primary_lines,
                    "canonical_supporting_lines": supporting_lines,
                }
            )
        item["primary_lines"] = primary_lines
        item["supporting_lines"] = supporting_lines
    return normalized, corrections
