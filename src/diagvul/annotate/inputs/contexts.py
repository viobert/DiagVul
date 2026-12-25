from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from diagvul.annotate.llm import prompts


def has_metadata_for_context_review(evidence_profile: dict[str, Any]) -> bool:
    """Source metadata or a nonempty repair diff warrants contextual checking."""
    if (evidence_profile.get("diff_evidence") or {}).get("hunks"):
        return True
    metadata = evidence_profile.get("metadata_evidence") or {}
    if metadata.get("description") or metadata.get("dataset_labeled_lines"):
        return True
    if metadata.get("dataset_cwe_details"):
        return True
    for cwe_id in metadata.get("dataset_cwe_id") or []:
        cwe_text = str(cwe_id)
        if cwe_text.startswith("CWE-") and cwe_text.removeprefix("CWE-").isdigit():
            return True
    return False


def _base_payload(evidence_profile: dict[str, Any]) -> dict[str, Any]:
    return {
        "numbered_code_text": evidence_profile["numbered_code_text"],
    }


def _add_optional_evidence(
    payload: dict[str, Any],
    evidence_profile: dict[str, Any],
    *,
    include_metadata: bool = True,
    include_diff: bool = True,
) -> dict[str, Any]:
    if include_metadata:
        metadata = evidence_profile.get("metadata_evidence") or {}
        if metadata:
            payload["metadata_evidence"] = metadata
    if include_diff:
        diff_evidence = evidence_profile.get("diff_evidence") or {}
        if diff_evidence.get("hunks"):
            payload["diff_evidence"] = diff_evidence
    return payload


def build_vul_annotation_contexts(
    evidence_profile: dict[str, Any],
    *,
    cwe_method: Literal["retrieval", "traversal"],
    cwe_retrieval_prompt_path: Path | None,
) -> dict[str, Any]:
    if cwe_method == "retrieval":
        if cwe_retrieval_prompt_path is None:
            raise ValueError("Retrieval contexts require cwe_retrieval_prompt_path.")
        cwe_role_prompt = prompts.load_retrieval_candidate_validator_prompt(
            cwe_retrieval_prompt_path
        )
        cwe_payload: dict[str, Any] = {}
    elif cwe_method == "traversal":
        if cwe_retrieval_prompt_path is not None:
            raise ValueError(
                "Traversal contexts must not receive cwe_retrieval_prompt_path."
            )
        cwe_role_prompt = prompts.CWE_TRAVERSAL_CLASSIFIER_SYSTEM
        cwe_payload = None
    else:
        raise ValueError(f"Unsupported CWE method for contexts: {cwe_method!r}.")
    base = _base_payload(evidence_profile)
    contexts = {
        "route": "vul_annotation",
        "code_evidence_checker": {
            "system_prompt": prompts.ANNOTATION_AGENT_SYSTEM,
            "role_prompt": prompts.CODE_EVIDENCE_CHECKER_SYSTEM,
            "payload": base,
        },
    }
    if has_metadata_for_context_review(evidence_profile):
        contexts["context_evidence_checker"] = {
            "system_prompt": prompts.ANNOTATION_AGENT_SYSTEM,
            "role_prompt": prompts.CONTEXT_EVIDENCE_CHECKER_SYSTEM,
            "payload": _add_optional_evidence(dict(base), evidence_profile),
        }
    contexts.update(
        {
            "line_localizer": {
                "system_prompt": prompts.ANNOTATION_AGENT_SYSTEM,
                "role_prompt": prompts.LINE_LOCALIZER_SYSTEM,
                "payload": dict(base),
            },
            "cwe_candidate_validator": {
                "system_prompt": prompts.ANNOTATION_AGENT_SYSTEM,
                "role_prompt": cwe_role_prompt,
                "payload": cwe_payload if cwe_payload is not None else dict(base),
                "runtime_managed": cwe_method == "retrieval",
            },
            "evidence_reviewer": {
                "system_prompt": prompts.ANNOTATION_AGENT_SYSTEM,
                "role_prompt": prompts.EVIDENCE_REVIEWER_SYSTEM,
                "payload": dict(base),
            },
            "patch_generator": {
                "system_prompt": prompts.ANNOTATION_AGENT_SYSTEM,
                "role_prompt": prompts.PATCH_GENERATOR_SYSTEM,
                "payload": dict(base),
            },
            "repair_reviewer": {
                "system_prompt": prompts.ANNOTATION_AGENT_SYSTEM,
                "role_prompt": prompts.REPAIR_REVIEWER_SYSTEM,
                "payload": dict(base),
            },
        }
    )
    return contexts


def build_nonvul_assessment_context(evidence_profile: dict[str, Any]) -> dict[str, Any]:
    return {
        "route": "nonvul_assessment",
        "security_profiler": {
            "system_prompt": prompts.ANNOTATION_AGENT_SYSTEM,
            "role_prompt": prompts.SECURITY_PROFILER_SYSTEM,
            "payload": _base_payload(evidence_profile),
        },
        "security_verifier": {
            "system_prompt": prompts.ANNOTATION_AGENT_SYSTEM,
            "role_prompt": prompts.SECURITY_VERIFIER_SYSTEM,
            "payload": _base_payload(evidence_profile),
        },
    }


def build_contexts(
    evidence_profile: dict[str, Any],
    *,
    cwe_method: Literal["retrieval", "traversal"],
    cwe_retrieval_prompt_path: Path | None,
) -> dict[str, Any]:
    if bool(evidence_profile["label"]):
        return build_vul_annotation_contexts(
            evidence_profile,
            cwe_method=cwe_method,
            cwe_retrieval_prompt_path=cwe_retrieval_prompt_path,
        )
    return build_nonvul_assessment_context(evidence_profile)
