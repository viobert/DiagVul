from __future__ import annotations

import unittest

from diagvul.annotate.repair.registry import (
    MINOR,
    PRIMARY,
    apply_primary_line_mapping,
    canonicalize_final_summary_lines,
    create_repair_registry,
    mapped_primary_localization,
    prepare_localization_requests,
    primary_summary_lines,
    register_code_variant,
    register_localizations,
    set_variant_ref,
)
from diagvul.annotate.summarizer import build_annotation_summarizer_payload


def _lines(count: int) -> list[str]:
    return [f"line_{line};" for line in range(1, count + 1)]


def _registry_427850() -> dict:
    original_lines = _lines(30)
    original_lines[18] = "fgets(name, sizeof(name), stdin);"
    original_lines[20] = 'snprintf(sql, sizeof(sql), "SELECT %s", name);'
    original_lines[22] = "sqlite3_prepare_v2(db, sql, -1, &stmt, NULL);"
    original = "\n".join(original_lines)
    registry = create_repair_registry(original, max_rounds=4)
    prepare_localization_requests(
        registry,
        requests=[{"summary": "SQL injection", "issue": "Unsafe SQL flow."}],
        kind=PRIMARY,
        baseline_variant_id="original_code",
    )
    register_localizations(
        registry,
        [
            {
                "issue_id": "VULN-001",
                "summary": "SQL injection",
                "line_roles": [
                    {"line": 19, "role": "context", "reason": "input source"},
                    {"line": 21, "role": "root_cause", "reason": "SQL composition"},
                    {"line": 23, "role": "sink", "reason": "SQL execution"},
                ],
                "repair_goal": "parameterize the query",
            }
        ],
    )
    register_code_variant(
        registry,
        variant_id="primary_patch_round_1",
        code="primary_fixed();",
        parent_variant_ids=["original_code"],
        origin="test.primary_patch",
    )
    set_variant_ref(registry, "primary_fixed_candidate", "primary_patch_round_1")
    prepare_localization_requests(
        registry,
        requests=[
            {
                "summary": "Unchecked fgets result",
                "issue": "The input failure is not checked.",
            }
        ],
        kind=MINOR,
        baseline_variant_id="original_code",
    )
    register_localizations(
        registry,
        [
            {
                "issue_id": "VULN-002",
                "summary": "unchecked fgets",
                "line_roles": [
                    {"line": 19, "role": "root_cause", "reason": "unchecked return"}
                ],
                "repair_goal": "check fgets return",
            }
        ],
    )
    candidate_lines = _lines(34)
    candidate_lines[18] = "if (fgets(name, sizeof(name), stdin) == NULL) return 1;"
    candidate_lines[24] = original_lines[20]
    candidate_lines[26] = original_lines[22]
    register_code_variant(
        registry,
        variant_id="minor_patch_round_2",
        code="\n".join(candidate_lines),
        parent_variant_ids=["original_code"],
        origin="test.minor_patch",
    )
    return registry


def _valid_mapping() -> list[dict]:
    return [
        {"from_line": 19, "to_lines": [19], "reason": "guard added at input"},
        {"from_line": 21, "to_lines": [25], "reason": "unchanged SQL line shifted"},
        {"from_line": 23, "to_lines": [27], "reason": "unchanged sink shifted"},
    ]


class RepairRegistryMappingTests(unittest.TestCase):
    def test_427850_mapping_builds_mapped_localization(self) -> None:
        registry = _registry_427850()
        error = apply_primary_line_mapping(
            registry,
            target_variant_id="minor_patch_round_2",
            mappings=_valid_mapping(),
        )
        self.assertIsNone(error)
        mapped = mapped_primary_localization(registry, "VULN-001")
        self.assertEqual(mapped["code_variant_id"], "minor_patch_round_2")
        self.assertEqual(
            [item["line"] for item in mapped["line_roles"]], [19, 25, 27]
        )
        self.assertEqual(
            [item["reason"] for item in mapped["line_roles"]],
            ["input source", "SQL composition", "SQL execution"],
        )
        self.assertNotIn(
            "unchanged SQL line shifted",
            [item["reason"] for item in mapped["line_roles"]],
        )
        self.assertEqual(
            registry["issues_by_id"]["VULN-001"]["initial_localization"][
                "code_variant_id"
            ],
            "original_code",
        )
        self.assertEqual(
            primary_summary_lines(registry, "VULN-001"),
            ([25, 27], [19]),
        )

    def test_final_summary_lines_are_projected_from_localization_roles(self) -> None:
        registry = _registry_427850()
        summary = {
            "issues": [
                {
                    "issue_id": "VULN-001",
                    "primary_lines": [19, 21, 23],
                    "supporting_lines": [],
                    "reason_summary": "Reviewer prose remains unchanged.",
                }
            ]
        }

        normalized, corrections = canonicalize_final_summary_lines(
            registry, summary
        )

        self.assertEqual(normalized["issues"][0]["primary_lines"], [21, 23])
        self.assertEqual(normalized["issues"][0]["supporting_lines"], [19])
        self.assertEqual(
            normalized["issues"][0]["reason_summary"],
            "Reviewer prose remains unchanged.",
        )
        self.assertEqual(
            corrections,
            [
                {
                    "issue_id": "VULN-001",
                    "reviewer_primary_lines": [19, 21, 23],
                    "reviewer_supporting_lines": [],
                    "canonical_primary_lines": [21, 23],
                    "canonical_supporting_lines": [19],
                }
            ],
        )
        self.assertEqual(summary["issues"][0]["primary_lines"], [19, 21, 23])

    def test_summarizer_rejects_uncanonicalized_summary_lines(self) -> None:
        registry = _registry_427850()
        registry["final_summary"] = {
            "issues": [
                {
                    "issue_id": "VULN-001",
                    "primary_lines": [19, 21, 23],
                    "supporting_lines": [],
                    "reason_summary": "Unsafe input reaches SQL execution.",
                    "fix_reason_summary": "The repair parameterizes the query.",
                    "keywords": [
                        "untrusted SQL input",
                        "dynamic query construction",
                        "SQL injection",
                    ],
                }
            ]
        }
        payload = build_annotation_summarizer_payload(
            {
                "sample_id": "sample-1",
                "route": "vul_annotation",
                "workflow_mode": "full",
                "repair_state": registry,
                "agent_runs": [
                    {
                        "agent_role": "cwe_candidate_validator",
                        "structured_response": {
                            "confidence": "high",
                            "issue_cwes": [
                                {
                                    "issue_id": "VULN-001",
                                    "cwe_id": "CWE-89",
                                }
                            ],
                        },
                    }
                ],
            }
        )

        response = payload["structured_response"]
        self.assertEqual(response["status"], "needs_review")
        self.assertIn("summary lines disagree", response["reason"])
        self.assertIn("expected primary=[21, 23]", response["reason"])

    def test_missing_duplicate_extra_and_out_of_range_mapping_fail(self) -> None:
        cases = {
            "missing": _valid_mapping()[:-1],
            "duplicate": _valid_mapping() + [_valid_mapping()[0]],
            "extra": _valid_mapping()
            + [{"from_line": 30, "to_lines": [30], "reason": "extra"}],
            "out_of_range": [
                *_valid_mapping()[:-1],
                {"from_line": 23, "to_lines": [99], "reason": "bad target"},
            ],
        }
        for name, mapping in cases.items():
            with self.subTest(name=name):
                error = apply_primary_line_mapping(
                    _registry_427850(),
                    target_variant_id="minor_patch_round_2",
                    mappings=mapping,
                )
                self.assertIsNotNone(error)

    def test_protected_causal_text_change_fails(self) -> None:
        registry = _registry_427850()
        registry["code_variants"]["minor_patch_round_2"]["code"] = registry[
            "code_variants"
        ]["minor_patch_round_2"]["code"].replace(
            'snprintf(sql, sizeof(sql), "SELECT %s", name);', "changed_sql();"
        )
        error = apply_primary_line_mapping(
            registry,
            target_variant_id="minor_patch_round_2",
            mappings=_valid_mapping(),
        )
        self.assertIn("protected causal line text changed", " ".join(error["errors"]))

    def test_context_minor_overlap_may_change(self) -> None:
        registry = _registry_427850()
        error = apply_primary_line_mapping(
            registry,
            target_variant_id="minor_patch_round_2",
            mappings=_valid_mapping(),
        )
        self.assertIsNone(error)


if __name__ == "__main__":
    unittest.main()
