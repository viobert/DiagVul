from __future__ import annotations

import unittest

from pydantic import ValidationError

from diagvul.annotate.schema import (
    AnnotationSummary,
    CodeEvidenceCheckDecision,
    SecurityProfileDecision,
    SecurityVerifierDecision,
    ContextEvidenceCheckDecision,
    CweCandidateValidationDecision,
    EvidenceReviewDecision,
    LineLocalizationDecision,
    PatchGenerationDecision,
    RepairIssueReport,
    RepairReviewDecision,
    response_schema_for_role,
)


class AgentResponseSchemaTests(unittest.TestCase):
    def test_role_schema_mapping(self) -> None:
        expected = {
            "code_evidence_checker": CodeEvidenceCheckDecision,
            "context_evidence_checker": ContextEvidenceCheckDecision,
            "line_localizer": LineLocalizationDecision,
            "security_profiler": SecurityProfileDecision,
            "security_verifier": SecurityVerifierDecision,
            "cwe_candidate_validator": CweCandidateValidationDecision,
            "evidence_reviewer": EvidenceReviewDecision,
            "patch_generator": PatchGenerationDecision,
            "repair_reviewer": RepairReviewDecision,
        }

        for role, schema in expected.items():
            with self.subTest(role=role):
                self.assertIs(response_schema_for_role(role), schema)

    def test_unknown_role_fails_fast(self) -> None:
        with self.assertRaises(KeyError):
            response_schema_for_role("unknown_agent")

    def test_code_evidence_schema_enforces_complete_decision_contract(self) -> None:
        valid_payloads = [
            {
                "decision": "vulnerable",
                "findings": ["Line 2 writes an unchecked length into a fixed buffer."],
                "evidence_lines": [
                    {"line": 2, "reason": "The copy length is not bounded."}
                ],
                "missing_context": [],
                "reason": "The visible unchecked copy supports a bounds issue.",
            },
            {
                "decision": "non_vulnerable",
                "findings": [],
                "evidence_lines": [],
                "missing_context": [],
                "reason": "The visible bound covers the only copy operation.",
            },
            {
                "decision": "insufficient_evidence",
                "findings": [],
                "evidence_lines": [
                    {"line": 2, "reason": "The destination write is visible."}
                ],
                "missing_context": ["The destination capacity is not visible."],
                "reason": "The missing capacity prevents a supported finding.",
            },
            {
                "decision": "need_review",
                "findings": [
                    "Line 2 has a bounded or unbounded copy under two visible interpretations."
                ],
                "evidence_lines": [
                    {"line": 2, "reason": "The two visible bounds disagree."}
                ],
                "missing_context": ["Which visible bound governs the copy."],
                "reason": "Both interpretations are grounded in the supplied code.",
            },
            {
                "decision": "invalid_input",
                "findings": [],
                "evidence_lines": [],
                "missing_context": ["The copy expression is truncated after `len +`."],
                "reason": "The supplied statement is syntactically incomplete.",
            },
        ]
        for payload in valid_payloads:
            with self.subTest(decision=payload["decision"]):
                CodeEvidenceCheckDecision.model_validate(payload)

        base = valid_payloads[1]
        invalid_payloads = [
            {key: value for key, value in base.items() if key != "evidence_lines"},
            {**base, "evidence_lines": [{"line": None, "reason": "missing line"}]},
            {**base, "evidence_lines": [{"line": "2", "reason": "string line"}]},
            {**base, "evidence_lines": [{"line": "2-3", "reason": "range"}]},
            {**valid_payloads[0], "findings": []},
            {**valid_payloads[0], "evidence_lines": []},
            {**valid_payloads[0], "missing_context": ["unexpected blocker"]},
            {**base, "findings": ["unexpected finding"]},
            {**base, "missing_context": ["unexpected blocker"]},
            {**valid_payloads[2], "findings": ["unsupported final finding"]},
            {**valid_payloads[2], "missing_context": []},
            {**valid_payloads[3], "findings": []},
            {**valid_payloads[3], "evidence_lines": []},
            {**valid_payloads[3], "missing_context": []},
            {**valid_payloads[4], "findings": ["invalid candidate"]},
            {
                **valid_payloads[4],
                "evidence_lines": [{"line": 2, "reason": "invalid evidence"}],
            },
            {**valid_payloads[4], "missing_context": []},
            {**base, "decision": "uncertain"},
            {**base, "reason": "   "},
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                CodeEvidenceCheckDecision.model_validate(payload)

    def test_security_verifier_schema_enforces_retention_contract(self) -> None:
        accepted = SecurityVerifierDecision.model_validate(
            {
                "decision": "non_vul",
                "quality": "medium",
                "risk_surface": "memory_bounds",
                "focus_lines": [3],
                "safety_lines": [2],
                "danger_point": "Line 3 performs a bounded copy.",
                "safety_basis": "Line 2 checks the copy length.",
                "final_reason": "The visible bound covers the copy.",
                "reject_reason": None,
            }
        )
        self.assertEqual(accepted.quality, "medium")

        invalid_payloads = [
            {**accepted.model_dump(), "risk_surface": "none"},
            {**accepted.model_dump(), "focus_lines": []},
            {**accepted.model_dump(), "safety_lines": [2, 2]},
            {**accepted.model_dump(), "reject_reason": "not retained"},
            {
                **accepted.model_dump(),
                "decision": "uncertain",
                "quality": "low",
                "reject_reason": "uncertain_missing_context",
            },
            {
                **accepted.model_dump(),
                "decision": "vul",
                "quality": "reject",
                "risk_surface": "none",
                "safety_lines": [],
                "safety_basis": "",
                "reject_reason": "vulnerable",
            },
            {
                **accepted.model_dump(),
                "decision": "vul",
                "quality": "reject",
                "danger_point": "",
                "safety_lines": [],
                "safety_basis": "",
                "reject_reason": "vulnerable",
            },
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                SecurityVerifierDecision.model_validate(payload)

    def test_context_evidence_schema_enforces_complete_decision_contract(self) -> None:
        supported = {
            "decision": "metadata_supported_by_code",
            "vulnerability_finding": "The unchecked copy matches the claim.",
            "evidence_lines": [
                {"line": 3, "reason": "The copy length is not bounded."}
            ],
            "supported_metadata": ["unchecked copy"],
            "unsupported_or_missing_metadata": [],
            "reason": "The current code directly shows the claimed copy pattern.",
        }
        ContextEvidenceCheckDecision.model_validate(supported)

        contradicted = {
            **supported,
            "decision": "metadata_contradicted_by_code",
            "vulnerability_finding": None,
            "supported_metadata": [],
            "unsupported_or_missing_metadata": ["The visible guard blocks the claim."],
        }
        unverifiable = {
            **supported,
            "decision": "metadata_unverifiable",
            "vulnerability_finding": None,
            "evidence_lines": [],
            "supported_metadata": [],
            "unsupported_or_missing_metadata": ["The helper implementation is absent."],
        }
        invalid = {
            **supported,
            "decision": "metadata_invalid",
            "vulnerability_finding": None,
            "evidence_lines": [],
            "supported_metadata": [],
            "unsupported_or_missing_metadata": ["The fixed-code diff is truncated."],
        }
        for payload in [contradicted, unverifiable, invalid]:
            ContextEvidenceCheckDecision.model_validate(payload)

        invalid_payloads = [
            {key: value for key, value in supported.items() if key != "evidence_lines"},
            {**supported, "evidence_lines": [{"line": "3", "reason": "bad type"}]},
            {**supported, "vulnerability_finding": None},
            {**supported, "supported_metadata": []},
            {
                **supported,
                "decision": "metadata_contradicted_by_code",
                "vulnerability_finding": None,
                "supported_metadata": [],
                "unsupported_or_missing_metadata": [],
            },
            {
                **supported,
                "decision": "metadata_unverifiable",
                "vulnerability_finding": None,
                "supported_metadata": [],
                "unsupported_or_missing_metadata": [],
            },
            {**invalid, "evidence_lines": supported["evidence_lines"]},
            {**invalid, "supported_metadata": ["unexpected support"]},
            {**invalid, "unsupported_or_missing_metadata": []},
            {**contradicted, "decision": "metadata_not_supported_by_code"},
            {**unverifiable, "decision": "uncertain"},
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                ContextEvidenceCheckDecision.model_validate(payload)

    def test_security_profiler_schema_rejects_empty_or_risk_free_blockers(self) -> None:
        invalid_payloads = [
            {
                "decision": "non_vul",
                "confidence": "high",
                "risk_surface": "none",
                "reason": "   ",
            },
            {
                "decision": "vul",
                "confidence": "high",
                "risk_surface": "none",
                "reason": "A concrete issue is visible.",
            },
            {
                "decision": "uncertain",
                "confidence": "low",
                "risk_surface": "none",
                "reason": "The destination capacity is missing.",
            },
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                SecurityProfileDecision.model_validate(payload)

    def test_schemas_reject_extra_fields(self) -> None:
        cases = [
            (
                CodeEvidenceCheckDecision,
                {
                    "decision": "non_vulnerable",
                    "findings": [],
                    "evidence_lines": [],
                    "missing_context": [],
                    "reason": "not enough evidence",
                    "unexpected": "nope",
                },
            ),
            (
                EvidenceReviewDecision,
                {
                    "decision": "need_review",
                    "reason": [
                        {
                            "summary": "grounded conflict",
                            "issue": (
                                "The visible code supports two mutually exclusive "
                                "interpretations; review must resolve which one applies."
                            ),
                        }
                    ],
                    "confidence": "high",
                },
            ),
        ]
        for schema, payload in cases:
            with self.subTest(schema=schema.__name__), self.assertRaises(
                ValidationError
            ):
                schema.model_validate(payload)

    def test_verifier_reason_contract(self) -> None:
        invalid_payloads = [
            {
                "decision": "vulnerable",
                "reason": "The current code supports a vulnerability.",
            },
            {
                "decision": "non_vulnerable",
                "reason": [
                    {
                        "summary": "candidate issue",
                        "issue": (
                            "Line 3 contains `sink(x)`, but this should not "
                            "accompany non_vulnerable."
                        ),
                    }
                ],
            },
            {"decision": "non_vulnerable"},
            {
                "decision": "need_review",
                "reason": "A missing helper contract blocks the decision.",
            },
            {
                "decision": "insufficient_evidence",
                "reason": [
                    {
                        "summary": "candidate issue",
                        "issue": "The missing type prevents a complete path.",
                    }
                ],
            },
            {
                "decision": "invalid_input",
                "reason": [
                    {
                        "summary": "truncated code",
                        "issue": "The expression is incomplete.",
                    }
                ],
            },
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                EvidenceReviewDecision.model_validate(payload)

        vulnerable = EvidenceReviewDecision.model_validate(
            {
                "decision": "vulnerable",
                "reason": [
                    {
                        "summary": "unchecked copy",
                        "issue": "Line 3 calls `strcpy(dst, src)` without a bound check.",
                    },
                    {
                        "summary": "integer truncation",
                        "issue": "Line 5 truncates `len`; line 6 uses it as a copy length.",
                    },
                ],
            }
        )
        non_vulnerable = EvidenceReviewDecision.model_validate(
            {
                "decision": "non_vulnerable",
                "reason": "The current code checks the length before copying.",
            }
        )
        insufficient = EvidenceReviewDecision.model_validate(
            {
                "decision": "insufficient_evidence",
                "reason": "The destination capacity is absent from the supplied code.",
            }
        )
        need_review = EvidenceReviewDecision.model_validate(
            {
                "decision": "need_review",
                "reason": [
                    {
                        "summary": "conflicting visible bounds",
                        "issue": "Lines 2 and 3 support incompatible governing bounds.",
                    }
                ],
            }
        )
        invalid_input = EvidenceReviewDecision.model_validate(
            {
                "decision": "invalid_input",
                "reason": "The statement ends at an incomplete `len +` expression.",
            }
        )
        self.assertEqual(len(vulnerable.reason), 2)
        self.assertEqual(
            non_vulnerable.reason,
            "The current code checks the length before copying.",
        )
        self.assertEqual(insufficient.decision, "insufficient_evidence")
        self.assertEqual(need_review.decision, "need_review")
        self.assertEqual(invalid_input.decision, "invalid_input")

    def test_second_stage_schemas_reject_removed_legacy_fields(self) -> None:
        with self.assertRaises(ValidationError):
            LineLocalizationDecision.model_validate(
                {
                    "target_lines": [3],
                    "issues": [
                        {
                            "issue_id": "issue_1",
                            "summary": "issue",
                            "line_roles": [
                                {
                                    "line": 3,
                                    "role": "root_cause",
                                    "reason": "candidate",
                                }
                            ],
                            "repair_goal": "repair",
                        }
                    ],
                }
            )
        with self.assertRaises(ValidationError):
            RepairReviewDecision.model_validate(
                {
                    "decision": "accept",
                    "fixed_issue_ids": ["issue_1"],
                    "remaining_issues": [],
                    "target_removed": True,
                    "fixed_issue_summaries": [
                        {
                            "issue_id": "issue_1",
                            "reason_summary": "Line 3 contains the source issue.",
                            "fix_reason_summary": "The patch removes the issue.",
                            "keywords": [
                                "unsafe operation",
                                "missing guard",
                                "security impact",
                            ],
                        }
                    ],
                    "feedback": None,
                    "reason": "target_removed is legacy",
                }
            )

    def test_second_stage_schema_decision_field_constraints(self) -> None:
        with self.assertRaises(ValidationError):
            LineLocalizationDecision.model_validate(
                {
                    "issues": [],
                }
            )
        with self.assertRaises(ValidationError):
            LineLocalizationDecision.model_validate(
                {
                    "issues": [
                        {
                            "issue_id": " issue_1 ",
                            "summary": "issue",
                            "line_roles": [
                                {
                                    "line": 3,
                                    "role": "root_cause",
                                    "reason": "candidate",
                                }
                            ],
                            "repair_goal": "repair",
                        }
                    ]
                }
            )
        with self.assertRaises(ValidationError):
            LineLocalizationDecision.model_validate(
                {
                    "issues": [],
                    "reason": "Verifier issue is not supported by the current code.",
                }
            )
        with self.assertRaises(ValidationError):
            LineLocalizationDecision.model_validate(
                {
                    "issues": [
                        {
                            "issue_id": "issue_1",
                            "summary": "issue",
                            "line_roles": [
                                {
                                    "line": 3,
                                    "role": "root_cause",
                                    "reason": "candidate",
                                }
                            ],
                            "repair_goal": "repair",
                        }
                    ],
                    "reason": "reason is no longer part of localizer output.",
                }
            )

    def test_line_numbers_are_one_based(self) -> None:
        with self.assertRaises(ValidationError):
            LineLocalizationDecision.model_validate(
                {
                    "issues": [
                        {
                            "issue_id": "issue_1",
                            "summary": "bad line",
                            "line_roles": [
                                {
                                    "line": 0,
                                    "role": "root_cause",
                                    "reason": "line zero must be rejected",
                                }
                            ],
                            "repair_goal": "use real source line",
                        }
                    ]
                }
            )
        with self.assertRaises(ValidationError):
            AnnotationSummary.model_validate(
                {
                    "status": "accept",
                    "final_lines": [0],
                    "final_cwe_id": ["CWE-787"],
                    "line_confidence": "high",
                    "cwe_confidence": "high",
                    "reason": "line zero must be rejected",
                }
            )

    def test_annotation_summary_accept_requires_final_annotation_fields(self) -> None:
        with self.assertRaises(ValidationError):
            AnnotationSummary.model_validate(
                {
                    "status": "accept",
                    "final_lines": [],
                    "final_cwe_id": ["CWE-787"],
                    "line_confidence": "high",
                    "cwe_confidence": "high",
                    "reason": "missing final lines",
                }
            )
        with self.assertRaises(ValidationError):
            PatchGenerationDecision.model_validate(
                {
                    "patched_regions": [],
                }
            )
        with self.assertRaises(ValidationError):
            RepairReviewDecision.model_validate(
                {
                    "decision": "retry_patch",
                    "fixed_issue_ids": [],
                    "remaining_issues": [],
                    "feedback": None,
                    "fixed_issue_summaries": [],
                }
            )

    def _valid_cwe_payload(self) -> dict:
        return {
            "decision": "stop",
            "cwe_id": "CWE-787",
            "confidence": "high",
            "method": "traversal",
            "gate_status": "not_checked",
            "issue_cwes": [
                {
                    "issue_id": "issue_1",
                    "cwe_id": "CWE-787",
                    "evidence_summary": (
                        "Line 3 writes past the destination buffer, matching "
                        "the CWE-787 out-of-bounds write mechanism."
                    ),
                    "rejected_alternatives": [
                        {
                            "cwe_id": "CWE-119",
                            "reason": "too broad for the direct write primitive",
                        }
                    ],
                }
            ],
        }

    def test_cwe_schema_accepts_compact_issue_level_reasoning(self) -> None:
        decision = CweCandidateValidationDecision.model_validate(self._valid_cwe_payload())

        self.assertEqual(decision.decision, "stop")
        self.assertEqual(decision.cwe_id, "CWE-787")
        self.assertEqual(decision.issue_cwes[0].issue_id, "issue_1")
        self.assertEqual(
            decision.issue_cwes[0].rejected_alternatives[0].cwe_id,
            "CWE-119",
        )

    def test_cwe_schema_rejects_removed_legacy_fields(self) -> None:
        for field, value in {
            "selected_nodes": ["CWE-787"],
            "current_best": "CWE-787",
            "path_validation": {"status": "pass"},
            "issues": [],
            "reason": "legacy outer reason",
            "reason_summary": "legacy outer summary",
        }.items():
            with self.subTest(field=field):
                payload = self._valid_cwe_payload()
                payload[field] = value
                with self.assertRaises(ValidationError):
                    CweCandidateValidationDecision.model_validate(payload)

    def test_cwe_schema_requires_resolved_stop_assignment(self) -> None:
        payload = self._valid_cwe_payload()
        payload["cwe_id"] = None
        with self.assertRaises(ValidationError):
            CweCandidateValidationDecision.model_validate(payload)

        payload = self._valid_cwe_payload()
        payload["issue_cwes"] = []
        with self.assertRaises(ValidationError):
            CweCandidateValidationDecision.model_validate(payload)

        payload = self._valid_cwe_payload()
        payload["cwe_id"] = "CWE-119"
        with self.assertRaises(ValidationError):
            CweCandidateValidationDecision.model_validate(payload)

    def test_cwe_schema_allows_need_review_without_assignment(self) -> None:
        decision = CweCandidateValidationDecision.model_validate(
            {
                "decision": "need_review",
                "cwe_id": None,
                "confidence": "low",
                "method": "traversal",
                "issue_cwes": [],
                "gate_status": "not_checked",
            }
        )

        self.assertEqual(decision.decision, "need_review")

    def test_cwe_schema_requires_explicit_method(self) -> None:
        payload = self._valid_cwe_payload()
        payload.pop("method")
        with self.assertRaises(ValidationError):
            CweCandidateValidationDecision.model_validate(payload)

    def test_retrieval_cwe_schema_requires_decision_matched_gate_status(self) -> None:
        payload = self._valid_cwe_payload()
        payload.update({"method": "retrieval", "gate_status": "not_checked"})
        with self.assertRaises(ValidationError):
            CweCandidateValidationDecision.model_validate(payload)

        payload["gate_status"] = "pass"
        decision = CweCandidateValidationDecision.model_validate(payload)
        self.assertEqual(decision.method, "retrieval")

    def test_second_stage_schema_accepts_repair_loop_shape(self) -> None:
        issue = {
            "issue_id": "issue_1",
            "summary": "unchecked copy",
            "line_roles": [
                {"line": 3, "role": "root_cause", "reason": "unchecked copy"},
                {"line": 4, "role": "sink", "reason": "copy sink"},
            ],
            "repair_goal": "bound the copy",
        }
        LineLocalizationDecision.model_validate(
            {
                "issues": [issue],
            }
        )
        patch = PatchGenerationDecision.model_validate(
            {
                "patched_regions": [
                    {
                        "replace_start_line": 3,
                        "replace_end_line": 3,
                        "code": ["fixed();"],
                    }
                ],
            }
        )
        self.assertEqual(patch.patched_regions[0].code, ["fixed();"])
        with self.assertRaises(ValidationError):
            PatchGenerationDecision.model_validate(
                {
                    "patched_regions": [
                        {
                            "replace_start_line": 3,
                            "replace_end_line": 3,
                            "code": ["fixed();\n"],
                        }
                    ],
                }
            )
        RepairReviewDecision.model_validate(
            {
                "decision": "accept",
                "fixed_issue_ids": ["issue_1"],
                "remaining_issues": [],
                "localization_requests": [],
                "merge_regions": [],
                "line_mapping": [],
                "fixed_issue_summaries": [
                    {
                        "issue_id": "issue_1",
                        "reason_summary": "Line 3 contains the source issue.",
                        "fix_reason_summary": "The patch removes the source issue.",
                        "keywords": [
                            "unsafe operation",
                            "missing guard",
                            "security impact",
                        ],
                    }
                ],
                "feedback": None,
            }
        )

    def test_final_summary_line_lists_are_unique_and_disjoint(self) -> None:
        base = {
            "issue_id": "issue_1",
            "primary_lines": [3],
            "supporting_lines": [4],
            "reason_summary": "Line 3 contains the source issue.",
            "fix_reason_summary": "The repair removes the source issue.",
            "keywords": ["unsafe operation", "missing guard", "security impact"],
        }
        RepairIssueReport.model_validate(base)

        invalid_line_lists = [
            {"primary_lines": [3, 3]},
            {"supporting_lines": [4, 4]},
            {"primary_lines": [3, 4], "supporting_lines": [4]},
        ]
        for override in invalid_line_lists:
            with self.subTest(override=override), self.assertRaises(ValidationError):
                RepairIssueReport.model_validate({**base, **override})

    def test_patch_and_reviewer_output_contracts_are_minimal_and_ordered(self) -> None:
        self.assertEqual(
            list(PatchGenerationDecision.model_json_schema()["properties"]),
            ["patched_regions"],
        )
        self.assertEqual(
            list(RepairReviewDecision.model_json_schema()["properties"]),
            [
                "decision",
                "fixed_issue_ids",
                "remaining_issues",
                "localization_requests",
                "merge_regions",
                "line_mapping",
                "feedback",
                "fixed_issue_summaries",
            ],
        )
        self.assertEqual(
            PatchGenerationDecision.model_json_schema()["required"],
            ["patched_regions"],
        )
        self.assertEqual(
            RepairReviewDecision.model_json_schema()["required"],
            [
                "decision",
                "fixed_issue_ids",
                "remaining_issues",
                "localization_requests",
                "merge_regions",
                "line_mapping",
                "feedback",
                "fixed_issue_summaries",
            ],
        )

    def test_region_contracts_reject_overlaps(self) -> None:
        with self.assertRaises(ValidationError):
            PatchGenerationDecision.model_validate(
                {
                    "patched_regions": [
                        {
                            "replace_start_line": 3,
                            "replace_end_line": 5,
                            "code": ["first();"],
                        },
                        {
                            "replace_start_line": 5,
                            "replace_end_line": 6,
                            "code": ["second();"],
                        },
                    ]
                }
            )

        with self.assertRaises(ValidationError):
            PatchGenerationDecision.model_validate(
                {
                    "patched_regions": [
                        {
                            "replace_start_line": 6,
                            "replace_end_line": 6,
                            "code": ["second();"],
                        },
                        {
                            "replace_start_line": 3,
                            "replace_end_line": 3,
                            "code": ["first();"],
                        },
                    ]
                }
            )
        with self.assertRaises(ValidationError):
            RepairReviewDecision.model_validate(
                {
                    "decision": "accept",
                    "fixed_issue_ids": ["issue_1"],
                    "remaining_issues": [],
                    "localization_requests": [],
                    "merge_regions": [
                        {
                            "replace_start_line": 3,
                            "replace_end_line": 5,
                            "code": ["first();"],
                        },
                        {
                            "replace_start_line": 4,
                            "replace_end_line": 6,
                            "code": ["second();"],
                        },
                    ],
                    "line_mapping": [],
                    "feedback": None,
                    "fixed_issue_summaries": [
                        {
                            "issue_id": "issue_1",
                            "reason_summary": "Line 3 remains annotatable.",
                            "fix_reason_summary": "The patch removes the issue.",
                            "keywords": [
                                "unsafe operation",
                                "missing guard",
                                "security impact",
                            ],
                        }
                    ],
                }
            )

    def test_repair_reviewer_retry_patch_partitions_active_issues(self) -> None:
        decision = RepairReviewDecision.model_validate(
            {
                "decision": "retry_patch",
                "fixed_issue_ids": ["issue_1"],
                "remaining_issues": [
                    {
                        "issue_id": "issue_2",
                        "summary": "residual issue",
                        "line_roles": [
                            {
                                "line": 4,
                                "role": "root_cause",
                                "reason": "residual issue line",
                            }
                        ],
                        "repair_goal": "repair issue_2 directly",
                    }
                ],
                "localization_requests": [],
                "merge_regions": [],
                "line_mapping": [],
                "fixed_issue_summaries": [
                    {
                        "issue_id": "issue_1",
                        "reason_summary": "Line 3 contains the source issue.",
                        "fix_reason_summary": "The accepted change removes it.",
                        "keywords": [
                            "unsafe operation",
                            "missing guard",
                            "security impact",
                        ],
                    }
                ],
                "feedback": "repair issue_2 directly",
            }
        )

        self.assertEqual(decision.decision, "retry_patch")
        self.assertEqual(decision.fixed_issue_ids, ["issue_1"])

    def test_repair_reviewer_rejects_decision_inconsistent_fields(self) -> None:
        need_review = {
            "decision": "need_review",
            "fixed_issue_ids": [],
            "remaining_issues": [],
            "localization_requests": [],
            "merge_regions": [],
            "line_mapping": [],
            "feedback": "The patch evidence is contradictory.",
            "fixed_issue_summaries": [],
        }
        RepairReviewDecision.model_validate(need_review)

        invalid_payloads = [
            {**need_review, "line_mapping": [{"from_line": 3, "to_lines": [3], "reason": "same line"}]},
            {
                **need_review,
                "localization_requests": [
                    {
                        "summary": "Unchecked copy length",
                        "issue": "A residual path may remain.",
                    }
                ],
            },
            {**need_review, "feedback": "   "},
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                RepairReviewDecision.model_validate(payload)

    def test_repair_reviewer_retry_localization_uses_issue_list_request(self) -> None:
        decision = RepairReviewDecision.model_validate(
            {
                "decision": "retry_localization",
                "fixed_issue_ids": ["issue_1"],
                "remaining_issues": [],
                "localization_requests": [
                    {
                        "summary": "Residual unchecked write",
                        "issue": "The fixed code still has a residual issue.",
                    }
                ],
                "merge_regions": [],
                "line_mapping": [],
                "fixed_issue_summaries": [
                    {
                        "issue_id": "issue_1",
                        "reason_summary": "Line 3 contains the source issue.",
                        "fix_reason_summary": "The accepted change removes it.",
                        "keywords": [
                            "unsafe operation",
                            "missing guard",
                            "security impact",
                        ],
                    }
                ],
                "feedback": "localize residual issue in the fixed code",
            }
        )

        self.assertEqual(decision.decision, "retry_localization")
        self.assertEqual(
            decision.localization_requests[0].summary,
            "Residual unchecked write",
        )


if __name__ == "__main__":
    unittest.main()
