from __future__ import annotations

from typing import Any


ANNOTATION_WORKFLOW_MODES = {
    "code_only",
    "vulnerability_review",
    "line_localization",
    "repair_review",
    "full",
}
LABEL_FILTERS = {"all", "vul", "nonvul"}

ROLES_REQUIRING_PREVIOUS_OUTPUTS = {
    "evidence_reviewer",
    "line_localizer",
    "patch_generator",
    "repair_reviewer",
    "cwe_candidate_validator",
}


def label_matches(row: dict[str, Any], label_filter: str) -> bool:
    if label_filter == "all":
        return True
    is_vul = bool(row.get("label"))
    if label_filter == "vul":
        return is_vul
    if label_filter == "nonvul":
        return not is_vul
    raise ValueError(f"Unsupported label_filter: {label_filter}")


def roles_for_annotation_workflow(contexts: dict[str, Any], *, workflow_mode: str) -> list[str]:
    if workflow_mode not in ANNOTATION_WORKFLOW_MODES:
        raise ValueError(f"Unsupported workflow_mode: {workflow_mode}")
    if contexts["route"] == "nonvul_assessment":
        return ["security_profiler", "security_verifier"]
    if workflow_mode == "code_only":
        return ["code_evidence_checker"]
    roles = ["code_evidence_checker"]
    if "context_evidence_checker" in contexts:
        roles.append("context_evidence_checker")
    roles.append("evidence_reviewer")
    if workflow_mode == "repair_review":
        return [
            *roles,
            "line_localizer",
            "patch_generator",
            "repair_reviewer",
        ]
    if workflow_mode == "full":
        return [
            *roles,
            "line_localizer",
            "patch_generator",
            "repair_reviewer",
            "cwe_candidate_validator",
            "annotation_summarizer",
        ]
    if workflow_mode == "line_localization":
        roles.append("line_localizer")
    return roles


def ordered_agent_runs(
    agent_runs: list[dict[str, Any]],
    agent_roles: list[str],
) -> list[dict[str, Any]]:
    role_index = {role: index for index, role in enumerate(agent_roles)}
    return [
        run
        for _index, run in sorted(
            enumerate(agent_runs),
            key=lambda item: (
                role_index.get(str(item[1].get("agent_role")), len(role_index)),
                item[0],
            ),
        )
    ]


def previous_agent_runs_for_role(
    *,
    role: str,
    agent_runs: list[dict[str, Any]],
    agent_roles: list[str],
) -> list[dict[str, Any]]:
    if role not in ROLES_REQUIRING_PREVIOUS_OUTPUTS:
        return []
    if role not in agent_roles:
        return []
    role_index = {role_name: index for index, role_name in enumerate(agent_roles)}
    current_index = role_index[role]
    previous_runs = [
        run
        for run in ordered_agent_runs(agent_runs, agent_roles)
        if role_index.get(str(run.get("agent_role")), len(role_index)) < current_index
    ]
    return previous_runs
