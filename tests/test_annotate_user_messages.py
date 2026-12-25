from __future__ import annotations

import unittest

from diagvul.annotate.llm.messages import format_agent_user_content
from diagvul.annotate.llm.prompts import (
    CODE_EVIDENCE_CHECKER_SYSTEM,
    REPAIR_REVIEWER_SYSTEM,
)


class AnnotateUserMessageTests(unittest.TestCase):
    def test_code_evidence_prompt_renders_strict_five_field_json_contract(self) -> None:
        numbered_code = "1: int f(void) {\n2:   return 0;\n3: }"
        content = format_agent_user_content(
            role="code_evidence_checker",
            role_prompt=CODE_EVIDENCE_CHECKER_SYSTEM,
            context={"numbered_code_text": numbered_code},
        )

        self.assertIn(numbered_code, content)
        self.assertNotIn("{{code}}", content)
        self.assertNotIn("## Style", content)
        self.assertIn("### Strict JSON", content)
        self.assertIn("Return exactly one valid JSON object and nothing else", content)
        self.assertIn("Do not use Markdown fences or surrounding prose", content)
        self.assertIn("Do not use ranges or `null` line numbers", content)
        for key in [
            "decision",
            "findings",
            "evidence_lines",
            "missing_context",
            "reason",
        ]:
            with self.subTest(key=key):
                self.assertIn(f'"{key}"', content)

    def test_code_section_precedes_context_section(self) -> None:
        content = format_agent_user_content(
            role="evidence_reviewer",
            role_prompt=(
                "# Role\nverifier\n\n"
                "# Goal\nverify\n\n"
                "# Input\n## Code\n{{code}}\n\n"
                "## Context\n"
                "{{#first_stage_agent_summaries}}\n"
                "### first_stage_agent_summaries\n"
                "{{first_stage_agent_summaries}}\n"
                "{{/first_stage_agent_summaries}}\n\n"
                "# Constraints & Output\nbe precise"
            ),
            context={
                "numbered_code_text": "1: int f(void) { return 0; }",
                "first_stage_agent_summaries": [
                    {
                        "agent_role": "code_evidence_checker",
                        "structured_response": {"decision": "non_vulnerable"},
                    }
                ],
            },
        )

        self.assertLess(content.index("## Code"), content.index("## Context"))
        self.assertIn("### first_stage_agent_summaries", content)
        self.assertNotIn("Use the line numbers shown in ## Code exactly.", content)
        self.assertNotIn(
            "Do not include markdown fences or prose outside the structured response.",
            content,
        )

    def test_patch_retry_renders_only_normalized_contract_fields(self) -> None:
        content = format_agent_user_content(
            role="patch_generator",
            role_prompt=(
                "# Role\npatcher\n\n"
                "# Goal\npatch\n\n"
                "# Input\n## Code\n{{code}}\n\n"
                "## Context\n"
                "{{#repair_targets}}\n### repair_targets\n{{repair_targets}}\n"
                "{{/repair_targets}}\n\n"
                "{{#retry_constraints}}\n### retry_constraints\n"
                "{{retry_constraints}}\n{{/retry_constraints}}\n\n"
                "{{#already_fixed_issue_ids}}\n### already_fixed_issue_ids\n"
                "{{already_fixed_issue_ids}}\n{{/already_fixed_issue_ids}}\n\n"
                "# Constraints & Output\nreturn json"
            ),
            context={
                "numbered_code_text": "1: int f(void) { return 0; }",
                "repair_targets": [
                    {
                        "issue_id": "R1",
                        "summary": "unchecked offset",
                        "line_roles": [
                            {
                                "line": 1,
                                "role": "root_cause",
                                "reason": "offset is unchecked",
                            }
                        ],
                        "repair_goal": "check integer offset first",
                    }
                ],
                "retry_constraints": [
                    "avoid buffer + offset before integer checks"
                ],
                "already_fixed_issue_ids": ["V1"],
            },
        )

        self.assertIn("### repair_targets", content)
        self.assertIn("### retry_constraints", content)
        self.assertIn("### already_fixed_issue_ids", content)
        self.assertIn("avoid buffer + offset", content)

    def test_repair_reviewer_renders_only_model_relevant_context_and_diff(self) -> None:
        content = format_agent_user_content(
            role="repair_reviewer",
            role_prompt=REPAIR_REVIEWER_SYSTEM,
            context={
                "numbered_code_text": "1: int f(void) { return 0; }",
                "repair_mode": "primary_validation",
                "repair_context": {
                    "repair_mode": "primary_validation",
                    "retry_baseline": "candidate_code",
                    "candidate_code_line_count": 1,
                },
                "repair_targets": [{"issue_id": "V1"}],
                "patch_diff": (
                    "--- current_code\n"
                    "+++ candidate_code\n"
                    "@@ -1 +1 @@\n"
                    "-int f(void) { return 0; }\n"
                    "+int f(void) { return 1; }\n"
                ),
            },
        )

        self.assertIn("### repair_mode", content)
        self.assertIn("primary_validation", content)
        self.assertIn("### repair_targets", content)
        self.assertIn("### patch_diff", content)
        self.assertIn("+int f(void) { return 1; }", content)
        self.assertNotIn("### repair_context", content)
        self.assertNotIn("retry_baseline", content)
        self.assertNotIn("candidate_code_line_count", content)
        self.assertNotIn("### candidate_code", content)
        self.assertNotIn("generated_patch", content)

    def test_empty_context_values_are_compacted_from_rendered_prompt(self) -> None:
        content = format_agent_user_content(
            role="evidence_reviewer",
            role_prompt=(
                "# Role\nverifier\n\n"
                "# Input\n"
                "{{#previous_agent_outputs}}\n"
                "### previous_agent_outputs\n"
                "{{previous_agent_outputs}}\n"
                "{{/previous_agent_outputs}}\n"
            ),
            context={
                "previous_agent_outputs": [
                    {
                        "agent_role": "code_evidence_checker",
                        "structured_response": {
                            "decision": "vulnerable",
                            "findings": [],
                            "missing_context": [],
                            "reason": "",
                            "metadata": {},
                        },
                    }
                ],
            },
        )

        self.assertIn('"agent_role": "code_evidence_checker"', content)
        self.assertIn('"decision": "vulnerable"', content)
        self.assertNotIn('"findings"', content)
        self.assertNotIn('"missing_context"', content)
        self.assertNotIn('"reason"', content)
        self.assertNotIn("[]", content)


if __name__ == "__main__":
    unittest.main()
