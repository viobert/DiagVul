from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from diagvul.common.resources import resource_path


PROMPT_DIR = resource_path("prompts/annotate")


def load_prompt(filename: str) -> str:
    path = PROMPT_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    prompt = path.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError(f"Prompt file is empty: {path}")
    return prompt


@lru_cache(maxsize=32)
def load_retrieval_candidate_validator_prompt(prompt_path: Path) -> str:
    """Load a retrieval-only prompt and reject traversal contract collisions."""
    if not prompt_path.is_file():
        raise FileNotFoundError(f"CWE validator prompt not found: {prompt_path}")
    prompt = prompt_path.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError(f"CWE validator prompt is empty: {prompt_path}")
    required_terms = (
        "{{code}}",
        "{{candidate_batch}}",
        "issue_decisions",
        "selected_token",
        "rejected_candidates",
    )
    missing = [term for term in required_terms if term not in prompt]
    if missing:
        raise ValueError(
            "CWE retrieval validator prompt is missing output-contract terms: "
            f"{missing}."
        )
    traversal_only_terms = (
        "list_active_roots",
        "expand_node",
        "get_sibling_cards",
        "preview_cwe_path",
        "preview_candidate_paths",
        "{{issue_report}}",
    )
    forbidden = [term for term in traversal_only_terms if term in prompt]
    if forbidden:
        raise ValueError(
            "CWE retrieval validator prompt contains traversal-only terms: "
            f"{forbidden}."
        )
    return prompt


ANNOTATION_AGENT_SYSTEM = load_prompt("annotation_system_prompt.md")
CODE_EVIDENCE_CHECKER_SYSTEM = load_prompt("code_evidence_checker.md")
CONTEXT_EVIDENCE_CHECKER_SYSTEM = load_prompt("context_evidence_checker.md")
LINE_LOCALIZER_SYSTEM = load_prompt("line_localizer.md")
SECURITY_PROFILER_SYSTEM = load_prompt("security_profiler.md")
SECURITY_VERIFIER_SYSTEM = load_prompt("security_verifier.md")
CWE_RETRIEVAL_CANDIDATE_VALIDATOR_PROMPT = load_retrieval_candidate_validator_prompt(
    PROMPT_DIR / "cwe_candidate_validator.md"
)
CWE_TRAVERSAL_CLASSIFIER_SYSTEM = load_prompt("cwe_traversal_classifier.md")
EVIDENCE_REVIEWER_SYSTEM = load_prompt("evidence_reviewer.md")
PATCH_GENERATOR_SYSTEM = load_prompt("patch_generator.md")
REPAIR_REVIEWER_SYSTEM = load_prompt("repair_reviewer.md")
