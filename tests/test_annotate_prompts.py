from __future__ import annotations

import json
import unittest
from typing import get_args

from pydantic import ValidationError

from diagvul.annotate.cwe.retrieval_runtime import CandidateValidationBatchDecision
from diagvul.annotate.llm import prompts
from diagvul.annotate.schema import (
    CodeEvidenceCheckDecision,
    ContextEvidenceCheckDecision,
    CweCandidateValidationDecision,
    EvidenceReviewDecision,
    LineLocalizationDecision,
    PatchGenerationDecision,
    RepairReviewDecision,
    SecurityProfileDecision,
    SecurityVerifierDecision,
)


ROLE_PROMPTS = {
    "code_evidence_checker": prompts.CODE_EVIDENCE_CHECKER_SYSTEM,
    "context_evidence_checker": prompts.CONTEXT_EVIDENCE_CHECKER_SYSTEM,
    "evidence_reviewer": prompts.EVIDENCE_REVIEWER_SYSTEM,
    "security_profiler": prompts.SECURITY_PROFILER_SYSTEM,
    "security_verifier": prompts.SECURITY_VERIFIER_SYSTEM,
    "line_localizer": prompts.LINE_LOCALIZER_SYSTEM,
    "patch_generator": prompts.PATCH_GENERATOR_SYSTEM,
    "repair_reviewer": prompts.REPAIR_REVIEWER_SYSTEM,
    "cwe_candidate_validator": prompts.CWE_RETRIEVAL_CANDIDATE_VALIDATOR_PROMPT,
    "cwe_traversal_classifier": prompts.CWE_TRAVERSAL_CLASSIFIER_SYSTEM,
}

SHAPE_CONTRACTS = {
    "code_evidence_checker": (
        CodeEvidenceCheckDecision,
        (
            "Vulnerable",
            "Non-vulnerable",
            "Insufficient-evidence",
            "Review",
            "Invalid-input",
        ),
    ),
    "context_evidence_checker": (
        ContextEvidenceCheckDecision,
        (
            "Supported shape",
            "Partially-supported shape",
            "Contradicted shape",
            "Unverifiable shape",
            "Invalid-metadata shape",
        ),
    ),
    "evidence_reviewer": (
        EvidenceReviewDecision,
        (
            "Vulnerable shape",
            "Non-vulnerable shape",
            "Insufficient-evidence shape",
            "Review-candidates shape",
            "Invalid-input shape",
        ),
    ),
    "security_profiler": (
        SecurityProfileDecision,
        (
            "Non-vulnerable shape",
            "No-risk shape",
            "Vulnerable shape",
            "Uncertain shape",
        ),
    ),
    "security_verifier": (
        SecurityVerifierDecision,
        (
            "Retained shape",
            "Low-value non-vulnerable shape",
            "Vulnerable shape",
            "Uncertain shape",
        ),
    ),
    "line_localizer": (LineLocalizationDecision, ("Output shape",)),
    "patch_generator": (PatchGenerationDecision, ("Output shape",)),
    "repair_reviewer": (
        RepairReviewDecision,
        (
            "Primary accept",
            "Retry-localization",
            "Need review",
        ),
    ),
    "cwe_candidate_validator": (
        CandidateValidationBatchDecision,
        ("Select shape", "Review shape"),
    ),
    "cwe_traversal_classifier": (
        CweCandidateValidationDecision,
        ("Stop shape", "Review shape"),
    ),
}


def _labeled_shapes(prompt: str) -> dict[str, str]:
    shapes: dict[str, str] = {}
    for line in prompt.splitlines():
        if ": {" not in line:
            continue
        label, json_text = line.split(": ", 1)
        if json_text.startswith('{"'):
            shapes[label] = json_text
    return shapes


class AnnotatePromptContractTests(unittest.TestCase):
    def test_traversal_prompt_keeps_runtime_tool_protocol(self) -> None:
        prompt = prompts.CWE_TRAVERSAL_CLASSIFIER_SYSTEM
        self.assertIn("list_active_roots", prompt)
        self.assertIn("submit exactly one final structured object", prompt)
        self.assertNotIn("selected_token", prompt)

    def test_labeled_output_shapes_cover_decisions_and_match_schemas(self) -> None:
        violations = []
        for role, (schema, expected_labels) in SHAPE_CONTRACTS.items():
            shapes = _labeled_shapes(ROLE_PROMPTS[role])
            missing = sorted(set(expected_labels) - set(shapes))
            unexpected = sorted(set(shapes) - set(expected_labels))
            if missing:
                violations.append(f"{role}: missing shapes {missing}")
            if unexpected:
                violations.append(f"{role}: unexpected shapes {unexpected}")

            for label in expected_labels:
                if label not in shapes:
                    continue
                try:
                    payload = json.loads(shapes[label])
                    schema.model_validate(payload)
                except (json.JSONDecodeError, ValidationError) as exc:
                    violations.append(f"{role}/{label}: {exc}")

        self.assertFalse(violations, "\n".join(violations))

    def test_graph1_shape_decisions_exactly_cover_schema_literals(self) -> None:
        for role in [
            "code_evidence_checker",
            "context_evidence_checker",
            "evidence_reviewer",
        ]:
            with self.subTest(role=role):
                schema, _labels = SHAPE_CONTRACTS[role]
                expected = set(get_args(schema.model_fields["decision"].annotation))
                actual = {
                    json.loads(payload)["decision"]
                    for payload in _labeled_shapes(ROLE_PROMPTS[role]).values()
                }
                self.assertEqual(actual, expected)

    def test_evidence_reviewer_does_not_require_whole_program_proof(self) -> None:
        prompt = prompts.EVIDENCE_REVIEWER_SYSTEM
        required_policy = (
            "Do not require the full caller chain, helper body, final sink, or exploit",
            "may supply a helper/lifetime contract",
            "balanced, retention-leaning threshold",
            "exact capacity, surrounding implementation, exploitability detail",
            "a missing fact can materially flip whether its local mechanism is unsafe",
        )
        for clause in required_policy:
            with self.subTest(clause=clause):
                self.assertIn(clause, prompt)

        self.assertNotIn(
            "current code itself shows its complete dangerous operation, trigger/state",
            prompt,
        )

    def test_context_checker_preserves_scope_and_decisive_contracts(self) -> None:
        prompt = prompts.CONTEXT_EVIDENCE_CHECKER_SYSTEM
        required_policy = (
            "Align each claim to its actual scope",
            "must not move that helper's validation, parsing, ownership, or cleanup",
            "who owns the action, what is required or forbidden, and when it occurs",
            "Preserve any decisive metadata-supplied owner/action/timing contract",
        )
        for clause in required_policy:
            with self.subTest(clause=clause):
                self.assertIn(clause, prompt)

    def test_retrieval_prompt_identifies_candidate_location(self) -> None:
        prompt = prompts.CWE_RETRIEVAL_CANDIDATE_VALIDATOR_PROMPT
        self.assertIn("## Annotation Code", prompt)
        self.assertIn("## Candidate Batch", prompt)
        self.assertNotIn("{{annotation_variant_id}}", prompt)
        self.assertIn("{{candidate_batch}}", prompt)
        self.assertIn("`issues[].candidates[]`", prompt)
        self.assertIn("`issues[].causal_evidence`", prompt)
        self.assertNotIn("You have no taxonomy-search or traversal tools", prompt)

    def test_prompts_do_not_expose_internal_runtime_metadata(self) -> None:
        forbidden_terms = (
            "annotation_variant_id",
            "code_variant_id",
            "current_code_variant_id",
            "primary_fixed_code_variant_id",
            "runtime_input_contract",
            "Source variant:",
        )
        violations = [
            f"{role}: exposes {term!r}"
            for role, prompt in ROLE_PROMPTS.items()
            for term in forbidden_terms
            if term in prompt
        ]

        self.assertFalse(violations, "\n".join(violations))


if __name__ == "__main__":
    unittest.main()
