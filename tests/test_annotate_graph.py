from __future__ import annotations

from diagvul.common.resources import resource_path

import asyncio
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from diagvul.annotate.graph import _active_agent_errors, build_annotation_workflow_graph


class FakeRuntime:
    config = SimpleNamespace(cwe=SimpleNamespace(method="traversal"))

    def invoke_agent_role(self, state: dict, role: str) -> dict:
        structured_response = {
            "role": role,
            "seen_agent_roles": [
                item["agent_role"] for item in state.get("agent_runs", [])
            ],
        }
        if role == "evidence_reviewer":
            structured_response.update(
                {
                    "decision": "vulnerable",
                    "reason": [
                        {
                            "summary": "fake supported issue",
                            "issue": (
                                "Line 1 contains `return 0`; this fake runtime treats "
                                "that exact code as the supported issue for graph tests."
                            ),
                        }
                    ],
                }
            )
        elif role == "line_localizer":
            structured_response.update(
                {
                    "issues": [
                        {
                            "issue_id": "VULN-001",
                            "summary": "fake supported issue",
                            "line_roles": [
                                {
                                    "line": 1,
                                    "role": "root_cause",
                                    "reason": "fake target",
                                }
                            ],
                            "repair_goal": "remove fake issue",
                        }
                    ],
                }
            )
        elif role == "patch_generator":
            structured_response.update(
                {
                    "patched_regions": [
                        {
                            "replace_start_line": 1,
                            "replace_end_line": 1,
                            "code": ["int f(void) { return 1; }"],
                        }
                    ],
                }
            )
        elif role == "repair_reviewer":
            structured_response.update(
                {
                    "decision": "accept",
                    "fixed_issue_ids": ["VULN-001"],
                    "remaining_issues": [],
                    "localization_requests": [],
                    "fixed_issue_summaries": [
                        {
                            "issue_id": "VULN-001",
                            "reason_summary": "Line 1 contains the fake source issue.",
                            "fix_reason_summary": (
                                "The accepted patch removes the fake issue."
                            ),
                            "keywords": [
                                "fake unsafe operation",
                                "missing fake guard",
                                "fake security impact",
                            ],
                        }
                    ],
                    "feedback": None,
                }
            )
        elif role == "cwe_candidate_validator":
            structured_response.update(
                {
                    "decision": "stop",
                    "cwe_id": "CWE-787",
                    "confidence": "high",
                    "method": "traversal",
                    "issue_cwes": [
                        {
                            "issue_id": "VULN-001",
                            "cwe_id": "CWE-787",
                            "evidence_summary": (
                                "Line 1 fake issue is classified as CWE-787 in "
                                "the fake runtime."
                            ),
                            "rejected_alternatives": [],
                        }
                    ],
                }
            )
        elif role == "security_profiler":
            structured_response.update(
                {
                    "decision": "non_vul",
                    "confidence": "high",
                    "risk_surface": "memory_bounds",
                    "reason": "fake non-vulnerable sample is safe",
                }
            )
        elif role == "security_verifier":
            structured_response = {
                "decision": "non_vul",
                "quality": "high",
                "risk_surface": "memory_bounds",
                "focus_lines": [1],
                "safety_lines": [1],
                "danger_point": "Line 1 is the fake risky-looking operation.",
                "safety_basis": "Line 1 also contains the fake visible protection.",
                "final_reason": "The fake visible protection covers the operation.",
                "reject_reason": None,
            }
        payload = {
            "schema_version": "flow4.annotation_workflow_agent_run.v1",
            "sample_id": state["sample_id"],
            "route": state["route"],
            "workflow_mode": state["workflow_mode"],
            "agent_role": role,
            "model": "fake-model",
            "structured_response": structured_response,
            "message_count": 1,
        }
        if role == "cwe_candidate_validator":
            payload["cwe_tool_trace"] = {
                "method": "traversal",
                "auto_path_validation": {
                    "status": "pass",
                    "selected_cwe": "CWE-787",
                    "decision_path": ["CWE-787"],
                    "path_source": "current_path",
                    "warnings": [],
                }
            }
        return payload


class GroundedConflictRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "evidence_reviewer":
            payload["structured_response"].update(
                {
                    "decision": "need_review",
                    "reason": [
                        {
                            "summary": "two visible interpretations conflict",
                            "issue": (
                                "The fake fixture treats line 1 as visibly supporting "
                                "both a bounded and an unbounded path. The exact review "
                                "question is which visible bound governs the operation."
                            ),
                        }
                    ],
                }
            )
        return payload


class NoIssueRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "evidence_reviewer":
            payload["structured_response"].update(
                {
                    "decision": "non_vulnerable",
                    "reason": "The fake verifier found no code-supported vulnerability.",
                }
            )
        return payload


class InsufficientEvidenceRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "evidence_reviewer":
            payload["structured_response"].update(
                {
                    "decision": "insufficient_evidence",
                    "reason": (
                        "The visible partial path depends on an unavailable "
                        "destination-capacity contract."
                    ),
                }
            )
        return payload


class InvalidVulInputRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "evidence_reviewer":
            payload["structured_response"].update(
                {
                    "decision": "invalid_input",
                    "reason": "The supplied expression is truncated after `len +`.",
                }
            )
        return payload


class AbstainingLineRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "line_localizer":
            payload["structured_response"].update(
                {
                    "decision": "abstain",
                    "issues": [],
                }
            )
        return payload


class RetryPatchRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "repair_reviewer":
            patch_round = len(
                [
                    run
                    for run in state.get("agent_runs", [])
                    if run.get("agent_role") == "repair_reviewer"
                ]
            ) + 1
            if patch_round == 1:
                payload["structured_response"].update(
                    {
                        "decision": "retry_patch",
                        "fixed_issue_ids": [],
                        "remaining_issues": [
                            {
                                "issue_id": "VULN-001",
                                "summary": "fake supported issue remains",
                                "line_roles": [
                                    {
                                        "line": 1,
                                        "role": "root_cause",
                                        "reason": "fake target remains",
                                    }
                                ],
                                "repair_goal": "remove fake issue",
                            }
                        ],
                        "fixed_issue_summaries": [],
                        "feedback": "fake patch missed VULN-001",
                    }
                )
        return payload


class RetryLocalizationRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "line_localizer":
            localizer_round = len(
                [
                    run
                    for run in state.get("agent_runs", [])
                    if run.get("agent_role") == "line_localizer"
                ]
            ) + 1
            if localizer_round == 2:
                payload["structured_response"].update(
                    {
                        "issues": [
                            {
                                "issue_id": "VULN-002",
                                "summary": "fake residual issue",
                                "line_roles": [
                                    {
                                        "line": 1,
                                        "role": "root_cause",
                                        "reason": "fake residual sink",
                                    }
                                ],
                                "repair_goal": "remove fake residual issue",
                            }
                        ],
                    }
                )
        if role == "repair_reviewer":
            patch_round = len(
                [
                    run
                    for run in state.get("agent_runs", [])
                    if run.get("agent_role") == "repair_reviewer"
                ]
            ) + 1
            if patch_round == 1:
                payload["structured_response"].update(
                    {
                        "decision": "retry_localization",
                        "fixed_issue_ids": ["VULN-001"],
                        "remaining_issues": [],
                        "localization_requests": [
                            {
                                "summary": "Fake residual issue",
                                "issue": "The fixed code still contains a fake residual issue.",
                            }
                        ],
                        "fixed_issue_summaries": [
                            {
                                "issue_id": "VULN-001",
                                "reason_summary": "Line 1 contains the fake source issue.",
                                "fix_reason_summary": (
                                    "The accepted primary patch removes the fake issue."
                                ),
                                "keywords": [
                                    "fake unsafe operation",
                                    "missing fake guard",
                                    "fake security impact",
                                ],
                            }
                        ],
                        "feedback": "fake fixed code still has VULN-002",
                    }
                )
            else:
                payload["structured_response"].update(
                    {
                        "decision": "accept",
                        "fixed_issue_ids": ["VULN-002"],
                        "remaining_issues": [],
                        "localization_requests": [],
                        "fixed_issue_summaries": [],
                        "feedback": None,
                    }
                )
        return payload


class RetryLocalizationSuccessRuntime(RetryLocalizationRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "repair_reviewer":
            patch_round = len(
                [
                    run
                    for run in state.get("agent_runs", [])
                    if run.get("agent_role") == "repair_reviewer"
                ]
            ) + 1
            if patch_round == 2:
                payload["structured_response"].update(
                    {
                        "decision": "accept",
                        "fixed_issue_ids": ["VULN-002"],
                        "remaining_issues": [],
                        "localization_requests": [],
                        "fixed_issue_summaries": [],
                        "merge_regions": [
                            {
                                "replace_start_line": 1,
                                "replace_end_line": 1,
                                "code": ["int f(void) { return 3; }"],
                            }
                        ],
                        "line_mapping": [
                            {
                                "from_line": 1,
                                "to_lines": [1],
                                "reason": "The fake minor repair keeps the line stable.",
                            }
                        ],
                        "feedback": None,
                    }
                )
        return payload


class InvalidMinorMappingRuntime(RetryLocalizationSuccessRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "repair_reviewer":
            review_round = len(
                [
                    run
                    for run in state.get("agent_runs", [])
                    if run.get("agent_role") == "repair_reviewer"
                ]
            ) + 1
            if review_round == 2:
                payload["structured_response"]["line_mapping"] = [
                    {
                        "from_line": 2,
                        "to_lines": [1],
                        "reason": "invalid source coverage",
                    }
                ]
        return payload


class MultiPrimaryRetryRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "evidence_reviewer":
            payload["structured_response"]["reason"].append(
                {
                    "summary": "second fake primary issue",
                    "issue": "Line 1 also contains the second fake primary issue.",
                }
            )
        if role == "line_localizer":
            issue_1 = payload["structured_response"]["issues"][0]
            payload["structured_response"]["issues"] = [
                issue_1,
                {
                    "issue_id": "VULN-002",
                    "summary": "second fake primary issue",
                    "line_roles": [
                        {
                            "line": 1,
                            "role": "root_cause",
                            "reason": "second fake target",
                        }
                    ],
                    "repair_goal": "remove second fake issue",
                },
            ]
        if role == "repair_reviewer":
            review_round = len(
                [
                    run
                    for run in state.get("agent_runs", [])
                    if run.get("agent_role") == "repair_reviewer"
                ]
            ) + 1
            if review_round == 1:
                payload["structured_response"].update(
                    {
                        "decision": "retry_patch",
                        "fixed_issue_ids": ["VULN-001"],
                        "remaining_issues": [
                            {
                                "issue_id": "VULN-002",
                                "summary": "second fake primary issue remains",
                                "line_roles": [
                                    {
                                        "line": 1,
                                        "role": "root_cause",
                                        "reason": "second fake target remains",
                                    }
                                ],
                                "repair_goal": "remove second fake issue",
                            }
                        ],
                        "localization_requests": [],
                        "fixed_issue_summaries": [
                            {
                                "issue_id": "VULN-001",
                                "reason_summary": "The first original issue.",
                                "fix_reason_summary": "The first repair removes it.",
                                "keywords": [
                                    "first unsafe operation",
                                    "first missing guard",
                                    "first security impact",
                                ],
                            }
                        ],
                        "feedback": "repair VULN-002",
                    }
                )
            else:
                payload["structured_response"].update(
                    {
                        "decision": "accept",
                        "fixed_issue_ids": ["VULN-002"],
                        "remaining_issues": [],
                        "localization_requests": [],
                        "fixed_issue_summaries": [
                            {
                                "issue_id": "VULN-002",
                                "reason_summary": "The second original issue.",
                                "fix_reason_summary": "The second repair removes it.",
                                "keywords": [
                                    "second unsafe operation",
                                    "second missing guard",
                                    "second security impact",
                                ],
                            }
                        ],
                        "feedback": None,
                    }
                )
        return payload


class ThreePrimaryRetryRuntime(MultiPrimaryRetryRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        response = payload["structured_response"]
        if role == "evidence_reviewer":
            response["reason"].append(
                {
                    "summary": "third fake primary issue",
                    "issue": "Line 1 also contains the third fake primary issue.",
                }
            )
        elif role == "line_localizer":
            response["issues"].append(
                {
                    "issue_id": "VULN-003",
                    "summary": "third fake primary issue",
                    "line_roles": [
                        {
                            "line": 1,
                            "role": "root_cause",
                            "reason": "third fake target",
                        }
                    ],
                    "repair_goal": "remove third fake issue",
                }
            )
        elif role == "patch_generator":
            response["seen_already_fixed_issue_ids"] = list(
                (state.get("repair_state", {}).get("active_repair") or {}).get(
                    "already_fixed_issue_ids"
                )
                or []
            )
        elif role == "repair_reviewer":
            review_round = len(
                [
                    run
                    for run in state.get("agent_runs", [])
                    if run.get("agent_role") == "repair_reviewer"
                ]
            ) + 1
            if review_round == 1:
                response.update(
                    {
                        "decision": "retry_patch",
                        "fixed_issue_ids": ["VULN-001"],
                        "remaining_issues": [
                            {
                                "issue_id": issue_id,
                                "summary": f"{issue_id} remains",
                                "line_roles": [
                                    {
                                        "line": 1,
                                        "role": "root_cause",
                                        "reason": f"{issue_id} still unsafe",
                                    }
                                ],
                                "repair_goal": f"repair {issue_id}",
                            }
                            for issue_id in ("VULN-002", "VULN-003")
                        ],
                        "localization_requests": [],
                        "fixed_issue_summaries": [
                            {
                                "issue_id": "VULN-001",
                                "reason_summary": "The first original issue.",
                                "fix_reason_summary": "The first repair removes it.",
                                "keywords": [
                                    "first unsafe operation",
                                    "first missing guard",
                                    "first security impact",
                                ],
                            }
                        ],
                        "feedback": "repair VULN-002 and VULN-003",
                    }
                )
            elif review_round == 2:
                response.update(
                    {
                        "decision": "retry_patch",
                        "fixed_issue_ids": ["VULN-002"],
                        "remaining_issues": [
                            {
                                "issue_id": "VULN-003",
                                "summary": "VULN-003 remains",
                                "line_roles": [
                                    {
                                        "line": 1,
                                        "role": "root_cause",
                                        "reason": "VULN-003 still unsafe",
                                    }
                                ],
                                "repair_goal": "repair VULN-003",
                            }
                        ],
                        "localization_requests": [],
                        "fixed_issue_summaries": [
                            {
                                "issue_id": "VULN-002",
                                "reason_summary": "The second original issue.",
                                "fix_reason_summary": "The second repair removes it.",
                                "keywords": [
                                    "second unsafe operation",
                                    "second missing guard",
                                    "second security impact",
                                ],
                            }
                        ],
                        "feedback": "repair VULN-003",
                    }
                )
            else:
                response.update(
                    {
                        "decision": "accept",
                        "fixed_issue_ids": ["VULN-003"],
                        "remaining_issues": [],
                        "localization_requests": [],
                        "fixed_issue_summaries": [
                            {
                                "issue_id": "VULN-003",
                                "reason_summary": "The third original issue.",
                                "fix_reason_summary": "The third repair removes it.",
                                "keywords": [
                                    "third unsafe operation",
                                    "third missing guard",
                                    "third security impact",
                                ],
                            }
                        ],
                        "feedback": None,
                    }
                )
        return payload


class NonTargetRetryRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "repair_reviewer":
            payload["structured_response"].update(
                {
                    "decision": "retry_patch",
                    "fixed_issue_ids": [],
                    "remaining_issues": [
                        {
                            "issue_id": "unexpected_issue",
                            "summary": "unexpected issue",
                            "line_roles": [
                                {
                                    "line": 1,
                                    "role": "root_cause",
                                    "reason": "not an active target",
                                }
                            ],
                            "repair_goal": "do not silently accept this output",
                        }
                    ],
                    "localization_requests": [],
                    "fixed_issue_summaries": [],
                    "feedback": "invalid non-target retry",
                }
            )
        return payload


class RepairNeedReviewRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "repair_reviewer":
            payload["structured_response"].update(
                {
                    "decision": "need_review",
                    "fixed_issue_ids": [],
                    "remaining_issues": [],
                    "localization_requests": [],
                    "merge_regions": [],
                    "line_mapping": [],
                    "feedback": "The helper contract is unavailable in the input.",
                    "fixed_issue_summaries": [],
                }
            )
        return payload


class FourRoundAcceptRuntime(RetryPatchRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "repair_reviewer":
            review_round = len(
                [
                    run
                    for run in state.get("agent_runs", [])
                    if run.get("agent_role") == "repair_reviewer"
                ]
            ) + 1
            if review_round < 4:
                payload["structured_response"].update(
                    {
                        "decision": "retry_patch",
                        "fixed_issue_ids": [],
                        "remaining_issues": [
                            {
                                "issue_id": "VULN-001",
                                "summary": "fake supported issue remains",
                                "line_roles": [
                                    {
                                        "line": 1,
                                        "role": "root_cause",
                                        "reason": "fake target remains",
                                    }
                                ],
                                "repair_goal": "remove fake issue",
                            }
                        ],
                        "localization_requests": [],
                        "fixed_issue_summaries": [],
                        "feedback": "retry until round four",
                    }
                )
        return payload


class FourRoundRetryRuntime(FourRoundAcceptRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "repair_reviewer":
            payload["structured_response"].update(
                {
                    "decision": "retry_patch",
                    "fixed_issue_ids": [],
                    "remaining_issues": [
                        {
                            "issue_id": "VULN-001",
                            "summary": "fake supported issue remains",
                            "line_roles": [
                                {
                                    "line": 1,
                                    "role": "root_cause",
                                    "reason": "fake target remains",
                                }
                            ],
                            "repair_goal": "remove fake issue",
                        }
                    ],
                    "localization_requests": [],
                    "fixed_issue_summaries": [],
                    "feedback": "retry budget is exhausted",
                }
            )
        return payload


class MinorRetryDiscardRuntime(RetryLocalizationRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "patch_generator":
            payload["structured_response"]["seen_current_variant"] = (
                state.get("repair_state", {}).get("variant_refs", {}).get("current")
            )
        if role == "repair_reviewer":
            review_round = len(
                [
                    run
                    for run in state.get("agent_runs", [])
                    if run.get("agent_role") == "repair_reviewer"
                ]
            ) + 1
            if review_round == 2:
                payload["structured_response"].update(
                    {
                        "decision": "retry_patch",
                        "fixed_issue_ids": [],
                        "remaining_issues": [
                            {
                                "issue_id": "VULN-002",
                                "summary": "minor issue remains",
                                "line_roles": [
                                    {
                                        "line": 1,
                                        "role": "root_cause",
                                        "reason": "minor baseline still needs repair",
                                    }
                                ],
                                "repair_goal": "repair VULN-002 while preserving VULN-001",
                            }
                        ],
                        "localization_requests": [],
                        "fixed_issue_summaries": [],
                        "line_mapping": [],
                        "feedback": "discard this minor candidate and retry",
                    }
                )
            elif review_round == 3:
                payload["structured_response"].update(
                    {
                        "decision": "accept",
                        "fixed_issue_ids": ["VULN-002"],
                        "remaining_issues": [],
                        "localization_requests": [],
                        "fixed_issue_summaries": [],
                        "merge_regions": [
                            {
                                "replace_start_line": 1,
                                "replace_end_line": 1,
                                "code": ["int f(void) { return 3; }"],
                            }
                        ],
                        "line_mapping": [
                            {
                                "from_line": 1,
                                "to_lines": [1],
                                "reason": "The primary issue remains on line 1.",
                            }
                        ],
                        "feedback": None,
                    }
                )
        return payload


class FailingCodeInspectorRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        if role == "code_evidence_checker":
            raise TimeoutError("fake provider timeout")
        return super().invoke_agent_role(state, role)


class RetryPatchAfterTransientReviewerFailureRuntime(RetryPatchRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        review_round = len(
            [
                run
                for run in state.get("agent_runs", [])
                if run.get("agent_role") == "repair_reviewer"
            ]
        ) + 1
        if role == "repair_reviewer" and review_round == 1:
            raise TimeoutError("fake transient reviewer failure")
        return super().invoke_agent_role(state, role)


class RetryPatchThenReviewerFailureRuntime(RetryPatchRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        review_round = len(
            [
                run
                for run in state.get("agent_runs", [])
                if run.get("agent_role") == "repair_reviewer"
            ]
        ) + 1
        if role == "repair_reviewer" and review_round == 2:
            raise TimeoutError("fake second-round reviewer failure")
        return super().invoke_agent_role(state, role)


class ErrorPayloadRepairReviewerRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "repair_reviewer":
            payload.update(
                {
                    "status": "error",
                    "error": {
                        "error_type": "DirectStructuredValidationError",
                        "message": "fake reviewer schema failure",
                    },
                }
            )
        return payload


class CweNeedReviewRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "cwe_candidate_validator":
            payload["structured_response"].update(
                {
                    "decision": "need_review",
                    "cwe_id": "CWE-680",
                    "confidence": "low",
                    "issue_cwes": [],
                }
            )
            payload["cwe_tool_trace"] = {
                "method": "traversal",
                "auto_path_validation": {
                    "status": "fail",
                    "selected_cwe": None,
                    "decision_path": ["CWE-682", "CWE-680"],
                    "path_source": "current_path",
                    "warnings": ["broken_edge:CWE-682->CWE-680"],
                }
            }
        return payload


class CweMethodMismatchRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "cwe_candidate_validator":
            payload["cwe_tool_trace"]["method"] = "retrieval"
        return payload


class CweRetrievalGraphRuntime(FakeRuntime):
    config = SimpleNamespace(
        cwe=SimpleNamespace(
            method="retrieval",
            retrieval={
                "validator": {
                    "prompt_path": str(resource_path("prompts/annotate/cwe_candidate_validator.md"))
                }
            },
        )
    )

    async def run_cwe_retrieval_stage(self, state: dict, stage: str) -> dict:
        return {}


class SlowAsyncRuntime(FakeRuntime):
    config = SimpleNamespace(
        cwe=SimpleNamespace(method="traversal"),
        runtime=SimpleNamespace(node_timeout_seconds=0.01),
    )

    async def ainvoke_agent_role(self, state: dict, role: str) -> dict:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


class CweStopWithoutIssueAssignmentsRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "cwe_candidate_validator":
            payload["structured_response"].update(
                {
                    "decision": "stop",
                    "cwe_id": "CWE-787",
                    "confidence": "high",
                    "method": "traversal",
                    "issue_cwes": [],
                }
            )
        return payload


class ObviousNonvulVulnerabilityRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "security_profiler":
            payload["structured_response"].update(
                {
                    "decision": "vul",
                    "confidence": "high",
                    "risk_surface": "memory_bounds",
                    "reason": "fake obvious vulnerability",
                }
            )
        return payload


class NoRiskSurfaceRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "security_profiler":
            payload["structured_response"].update({"risk_surface": "none"})
        return payload


class MediumQualityNonvulRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "security_verifier":
            payload["structured_response"]["quality"] = "medium"
        return payload


class LowQualityNonvulRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "security_verifier":
            payload["structured_response"].update(
                {"quality": "low", "reject_reason": "weak_annotation_value"}
            )
        return payload


class RejectQualityNonvulRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "security_verifier":
            payload["structured_response"].update(
                {"quality": "reject", "reject_reason": "safety_not_visible"}
            )
        return payload


class UncertainNonvulRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "security_verifier":
            payload["structured_response"].update(
                {
                    "decision": "uncertain",
                    "quality": "reject",
                    "final_reason": "A required caller invariant is not visible.",
                    "reject_reason": "uncertain_missing_context",
                }
            )
        return payload


class InsufficientEvidenceCodeOnlyRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "code_evidence_checker":
            payload["structured_response"] = {
                "decision": "insufficient_evidence",
                "findings": [],
                "evidence_lines": [
                    {"line": 1, "reason": "The visible call receives the pointer."}
                ],
                "missing_context": ["The helper ownership contract is not visible."],
                "reason": "The helper contract prevents a supported finding.",
            }
        return payload


class NeedReviewCodeOnlyRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "code_evidence_checker":
            payload["structured_response"] = {
                "decision": "need_review",
                "findings": ["Two visible bounds may govern the line 1 access."],
                "evidence_lines": [
                    {"line": 1, "reason": "The visible bounds disagree."}
                ],
                "missing_context": ["Which visible bound governs the access."],
                "reason": "Both interpretations are grounded in line 1.",
            }
        return payload


class InvalidInputCodeOnlyRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "code_evidence_checker":
            payload["structured_response"] = {
                "decision": "invalid_input",
                "findings": [],
                "evidence_lines": [],
                "missing_context": ["The line 1 expression is truncated."],
                "reason": "The supplied code cannot be interpreted reliably.",
            }
        return payload


class VulnerableCodeOnlyRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "code_evidence_checker":
            payload["structured_response"] = {
                "decision": "vulnerable",
                "findings": ["Line 1 contains the complete fake dangerous path."],
                "evidence_lines": [
                    {"line": 1, "reason": "The fake dangerous operation is visible."}
                ],
                "missing_context": [],
                "reason": "The fake fixture contains a complete code-supported issue.",
            }
        return payload


class NonVulnerableCodeOnlyRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "code_evidence_checker":
            payload["structured_response"] = {
                "decision": "non_vulnerable",
                "findings": [],
                "evidence_lines": [],
                "missing_context": [],
                "reason": "No complete code-supported issue remains in the fake fixture.",
            }
        return payload


class LegacyUncertainCodeOnlyRuntime(FakeRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "code_evidence_checker":
            payload["structured_response"] = {
                "decision": "uncertain",
                "findings": [],
                "evidence_lines": [],
                "missing_context": ["legacy blocker"],
                "reason": "This obsolete decision must fail closed.",
            }
        return payload


class FirstStageNeedReviewResolvedRuntime(NeedReviewCodeOnlyRuntime):
    def invoke_agent_role(self, state: dict, role: str) -> dict:
        payload = super().invoke_agent_role(state, role)
        if role == "evidence_reviewer":
            payload["structured_response"] = {
                "decision": "non_vulnerable",
                "reason": (
                    "The reviewer resolves the apparent conflict from the visible code "
                    "and rejects the candidate."
                ),
            }
        return payload


def _sample(*, label: bool = True, metadata: bool = True) -> dict:
    sample = {
        "id": "sample-v" if label else "sample-n",
        "label": label,
        "code": "int f(void) { return 0; }",
        "fixed_code": "",
    }
    if metadata:
        sample.update(
            {
                "cwe_id": ["CWE-120"],
                "lines": [1],
                "description": "buffer copy",
            }
        )
    return sample


class AnnotateGraphTests(unittest.TestCase):
    def setUp(self) -> None:
        # Graph routing tests use synthetic metadata; no downloaded CWE index.
        index = {"CWE-120": {"name": "Fixture CWE", "description": "Fixture buffer issue."}}
        patcher = patch("diagvul.annotate.inputs.evidence._load_cwe_index", return_value=index)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_definitely_truncated_code_is_excluded_before_graph1_models(self) -> None:
        app = build_annotation_workflow_graph(runtime=FakeRuntime())
        sample = _sample(label=True)
        sample["code"] = 'int length;\n"Length:%9u",\n'

        state = app.invoke({"sample": sample, "workflow_mode": "full"})

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "excluded", "code_input_gate"),
        )
        self.assertEqual(state["input_validation"]["decision"], "invalid_input")
        self.assertIn("terminal token ','", state["input_validation"]["reason"])
        self.assertFalse(state.get("agent_runs"))

    def test_code_only_need_review_adds_matching_review_queue_item(self) -> None:
        app = build_annotation_workflow_graph(runtime=NeedReviewCodeOnlyRuntime())

        state = app.invoke(
            {"sample": _sample(label=True), "workflow_mode": "code_only"}
        )

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "review", "code_evidence_checker"),
        )
        self.assertEqual(len(state["review_queue"]), 1)
        review_item = state["review_queue"][0]
        self.assertEqual(review_item["sample_id"], "sample-v")
        self.assertEqual(review_item["gate"], "code_evidence_checker")
        self.assertEqual(review_item["verifier_decision"], "need_review")
        self.assertEqual(
            review_item["missing_context"],
            ["Which visible bound governs the access."],
        )
        self.assertEqual(
            review_item["findings"],
            ["Two visible bounds may govern the line 1 access."],
        )
        self.assertEqual(review_item["evidence_lines"][0]["line"], 1)
        self.assertIn("Both interpretations", review_item["reason"])

    def test_code_only_vulnerable_is_accepted_without_review(self) -> None:
        app = build_annotation_workflow_graph(runtime=VulnerableCodeOnlyRuntime())

        state = app.invoke(
            {"sample": _sample(label=True), "workflow_mode": "code_only"}
        )

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "accepted", "code_evidence_checker"),
        )
        self.assertFalse(state.get("review_queue"))
        self.assertEqual(
            [run["agent_role"] for run in state["agent_runs"]],
            ["code_evidence_checker"],
        )

    def test_code_only_non_vulnerable_is_rejected_without_review(self) -> None:
        app = build_annotation_workflow_graph(runtime=NonVulnerableCodeOnlyRuntime())

        state = app.invoke(
            {"sample": _sample(label=True), "workflow_mode": "code_only"}
        )

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "rejected", "code_evidence_checker"),
        )
        self.assertFalse(state.get("review_queue"))

    def test_code_only_legacy_uncertain_fails_closed(self) -> None:
        app = build_annotation_workflow_graph(runtime=LegacyUncertainCodeOnlyRuntime())

        state = app.invoke(
            {"sample": _sample(label=True), "workflow_mode": "code_only"}
        )

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("error", None, "code_evidence_checker"),
        )
        self.assertIn("supported decision", state["errors"][0]["message"])

    def test_code_only_insufficient_evidence_rejects_without_review(self) -> None:
        app = build_annotation_workflow_graph(
            runtime=InsufficientEvidenceCodeOnlyRuntime()
        )

        state = app.invoke(
            {"sample": _sample(label=True), "workflow_mode": "code_only"}
        )

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "rejected", "code_evidence_checker"),
        )
        self.assertFalse(state.get("review_queue"))

    def test_code_only_invalid_input_is_excluded_without_review(self) -> None:
        app = build_annotation_workflow_graph(runtime=InvalidInputCodeOnlyRuntime())

        state = app.invoke(
            {"sample": _sample(label=True), "workflow_mode": "code_only"}
        )

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "excluded", "code_evidence_checker"),
        )
        self.assertFalse(state.get("review_queue"))

    def test_agent_node_timeout_becomes_structured_workflow_error(self) -> None:
        app = build_annotation_workflow_graph(runtime=SlowAsyncRuntime())

        state = asyncio.run(
            app.ainvoke({"sample": _sample(label=True), "workflow_mode": "code_only"})
        )

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("error", None, "code_evidence_checker"),
        )
        self.assertEqual(state["agent_errors"][0]["error_type"], "NodeTimeoutError")
        self.assertEqual(state["agent_errors"][0]["error_category"], "node_timeout")
        self.assertEqual(state["agent_errors"][0]["timeout_seconds"], 0.01)

    def test_causal_lite_vul_routes_through_first_two_subgraphs_only(self) -> None:
        app = build_annotation_workflow_graph(runtime=FakeRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "repair_review"})

        self.assertEqual(
            [run["agent_role"] for run in state["agent_runs"]],
            [
                "code_evidence_checker",
                "context_evidence_checker",
                "evidence_reviewer",
                "line_localizer",
                "patch_generator",
                "repair_reviewer",
            ],
        )
        self.assertEqual(state["agent_roles"], [run["agent_role"] for run in state["agent_runs"]])
        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "accepted", "repair_reviewer"),
        )

    def test_full_lite_vul_routes_through_all_subgraphs_once(self) -> None:
        app = build_annotation_workflow_graph(runtime=FakeRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        self.assertEqual(
            [run["agent_role"] for run in state["agent_runs"]],
            [
                "code_evidence_checker",
                "context_evidence_checker",
                "evidence_reviewer",
                "line_localizer",
                "patch_generator",
                "repair_reviewer",
                "cwe_candidate_validator",
                "annotation_summarizer",
            ],
        )
        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "accepted", "annotation_summarizer"),
        )

    def test_cwe_need_review_stops_before_summarizer(self) -> None:
        app = build_annotation_workflow_graph(runtime=CweNeedReviewRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "review", "cwe_classification_gate"),
        )
        self.assertEqual(state["review_queue"][0]["gate"], "cwe_classification_gate")
        self.assertIn("decision=need_review", state["review_queue"][0]["reason"])
        self.assertNotIn(
            "annotation_summarizer",
            [run["agent_role"] for run in state["agent_runs"]],
        )

    def test_cwe_method_mismatch_fails_closed(self) -> None:
        app = build_annotation_workflow_graph(runtime=CweMethodMismatchRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("error", None, "cwe_classification_gate"),
        )
        self.assertIn("method mismatch", state["errors"][0]["message"])

    def test_retrieval_cwe_graph_runs_lexical_and_semantic_in_parallel(self) -> None:
        app = build_annotation_workflow_graph(runtime=CweRetrievalGraphRuntime())

        edges = {
            (str(edge.source), str(edge.target))
            for edge in app.get_graph(xray=True).edges
        }

        self.assertIn(
            (
                "cwe_classification:cwe_query_builder",
                "cwe_classification:cwe_lexical_retriever",
            ),
            edges,
        )
        self.assertIn(
            (
                "cwe_classification:cwe_query_builder",
                "cwe_classification:cwe_semantic_retriever",
            ),
            edges,
        )
        self.assertIn(
            (
                "cwe_classification:cwe_lexical_retriever",
                "cwe_classification:cwe_graph_expander",
            ),
            edges,
        )
        self.assertIn(
            (
                "cwe_classification:cwe_semantic_retriever",
                "cwe_classification:cwe_graph_expander",
            ),
            edges,
        )
        self.assertNotIn(
            (
                "cwe_classification:cwe_lexical_retriever",
                "cwe_classification:cwe_semantic_retriever",
            ),
            edges,
        )

    def test_issue_localization_agent_errors_when_localizer_returns_no_issues(self) -> None:
        app = build_annotation_workflow_graph(runtime=AbstainingLineRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        self.assertEqual(
            [run["agent_role"] for run in state["agent_runs"]],
            [
                "code_evidence_checker",
                "context_evidence_checker",
                "evidence_reviewer",
            ],
        )
        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("error", None, "line_localizer"),
        )
        self.assertEqual(state["agent_errors"][0]["agent_role"], "line_localizer")
        self.assertEqual(state["agent_errors"][0]["error_type"], "InvalidAgentOutput")

    def test_patch_retry_loops_back_to_patch_generator_once(self) -> None:
        app = build_annotation_workflow_graph(runtime=RetryPatchRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        self.assertEqual(
            [run["agent_role"] for run in state["agent_runs"]],
            [
                "code_evidence_checker",
                "context_evidence_checker",
                "evidence_reviewer",
                "line_localizer",
                "patch_generator",
                "repair_reviewer",
                "patch_generator",
                "repair_reviewer",
                "cwe_candidate_validator",
                "annotation_summarizer",
            ],
        )
        self.assertEqual(state["repair_state"]["round"], 2)
        self.assertEqual(
            state["repair_state"]["final_summary"]["issues"][0]["issue_id"],
            "VULN-001",
        )

    def test_repair_reviewer_error_stops_without_recursion(self) -> None:
        app = build_annotation_workflow_graph(
            runtime=RetryPatchAfterTransientReviewerFailureRuntime()
        )

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "repair_review"})

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("error", None, "repair_reviewer"),
        )
        self.assertEqual(state["agent_errors"][0]["agent_role"], "repair_reviewer")
        self.assertEqual(
            [run["agent_role"] for run in state["agent_runs"]],
            [
                "code_evidence_checker",
                "context_evidence_checker",
                "evidence_reviewer",
                "line_localizer",
                "patch_generator",
            ],
        )

    def test_later_repair_reviewer_error_is_not_masked_by_prior_success(self) -> None:
        app = build_annotation_workflow_graph(
            runtime=RetryPatchThenReviewerFailureRuntime()
        )

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "repair_review"})

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("error", None, "repair_reviewer"),
        )
        self.assertEqual(
            [run["agent_role"] for run in state["agent_runs"]],
            [
                "code_evidence_checker",
                "context_evidence_checker",
                "evidence_reviewer",
                "line_localizer",
                "patch_generator",
                "repair_reviewer",
                "patch_generator",
            ],
        )
        self.assertEqual(
            [error["agent_role"] for error in _active_agent_errors(state)],
            ["repair_reviewer"],
        )

    def test_repair_reviewer_error_payload_does_not_register_candidate_twice(self) -> None:
        app = build_annotation_workflow_graph(runtime=ErrorPayloadRepairReviewerRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "repair_review"})

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("error", None, "repair_reviewer"),
        )
        self.assertEqual(state["agent_errors"][0]["agent_role"], "repair_reviewer")

    def test_multi_primary_retry_saves_cumulative_primary_candidate(self) -> None:
        app = build_annotation_workflow_graph(runtime=MultiPrimaryRetryRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        repair_state = state["repair_state"]
        self.assertEqual(
            repair_state["variant_refs"]["primary_fixed_candidate"],
            "primary_patch_round_2",
        )
        self.assertEqual(
            repair_state["code_variants"]["primary_patch_round_2"]["code"],
            "int f(void) { return 1; }",
        )
        self.assertEqual(len(repair_state["final_summary"]["issues"]), 2)
        self.assertEqual(
            sorted(repair_state["primary_issue_summaries"]),
            ["VULN-001", "VULN-002"],
        )
        self.assertEqual(
            [
                item["fixed_issue_summary_ids"]
                for item in repair_state["repair_history"]
            ],
            [["VULN-001"], ["VULN-002"]],
        )

    def test_three_round_retry_preserves_all_previously_fixed_issue_ids(self) -> None:
        app = build_annotation_workflow_graph(runtime=ThreePrimaryRetryRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        patch_runs = [
            run
            for run in state["agent_runs"]
            if run["agent_role"] == "patch_generator"
        ]
        self.assertEqual(
            patch_runs[2]["structured_response"]["seen_already_fixed_issue_ids"],
            ["VULN-001", "VULN-002"],
        )
        self.assertEqual(
            sorted(state["repair_state"]["primary_issue_summaries"]),
            ["VULN-001", "VULN-002", "VULN-003"],
        )
        self.assertEqual(len(state["repair_state"]["final_summary"]["issues"]), 3)

    def test_non_target_retry_output_queues_instead_of_silent_accept(self) -> None:
        app = build_annotation_workflow_graph(runtime=NonTargetRetryRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "review", "issue_localization_gate"),
        )
        self.assertEqual(
            state["repair_state"]["target_inconsistency"]["remaining_issue_ids"],
            ["unexpected_issue"],
        )
        self.assertIn("non-target", state["review_queue"][0]["reason"])

    def test_repair_need_review_creates_final_review_queue_item(self) -> None:
        app = build_annotation_workflow_graph(runtime=RepairNeedReviewRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "review", "issue_localization_gate"),
        )
        self.assertTrue(state["repair_state"]["needs_review"])
        self.assertEqual(
            state["repair_state"]["reviewer_request"],
            {
                "decision": "need_review",
                "feedback": "The helper contract is unavailable in the input.",
            },
        )
        self.assertEqual(len(state["review_queue"]), 1)
        self.assertEqual(
            state["review_queue"][0]["verifier_decision"], "need_review"
        )
        self.assertNotIn(
            "cwe_candidate_validator",
            [run["agent_role"] for run in state["agent_runs"]],
        )

    def test_fourth_repair_round_can_accept(self) -> None:
        app = build_annotation_workflow_graph(runtime=FourRoundAcceptRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        self.assertEqual(state["repair_state"]["round"], 4)
        self.assertFalse(state["repair_state"].get("exhausted", False))
        self.assertEqual(len(state["repair_state"]["final_summary"]["issues"]), 1)

    def test_fourth_retry_queues_exhausted_repair_for_review(self) -> None:
        app = build_annotation_workflow_graph(runtime=FourRoundRetryRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        self.assertEqual(state["repair_state"]["round"], 4)
        self.assertTrue(state["repair_state"]["exhausted"])
        self.assertTrue(state["repair_state"]["needs_review"])
        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "review", "issue_localization_gate"),
        )
        review_item = state["review_queue"][0]
        self.assertTrue(review_item["repair_exhausted"])
        self.assertEqual(review_item["repair_rounds"], 4)
        self.assertEqual(
            review_item["repair_exhaustion"],
            {
                "max_rounds": 4,
                "last_decision": "retry_patch",
                "remaining_issue_ids": ["VULN-001"],
            },
        )
        self.assertNotIn(
            "cwe_candidate_validator",
            [run["agent_role"] for run in state["agent_runs"]],
        )

    def test_minor_accept_uses_primary_memory_but_still_requires_merge_regions(self) -> None:
        app = build_annotation_workflow_graph(runtime=RetryLocalizationRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        self.assertEqual(
            [run["agent_role"] for run in state["agent_runs"]],
            [
                "code_evidence_checker",
                "context_evidence_checker",
                "evidence_reviewer",
                "line_localizer",
                "patch_generator",
                "repair_reviewer",
                "line_localizer",
                "patch_generator",
                "repair_reviewer",
            ],
        )
        self.assertEqual(state["repair_state"]["round"], 2)
        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "review", "issue_localization_gate"),
        )
        self.assertEqual(len(state["repair_state"]["repair_history"]), 2)
        self.assertEqual(
            state["repair_state"]["repair_history"][0]["decision"],
            "retry_localization",
        )
        self.assertEqual(
            sorted(state["repair_state"]["primary_issue_summaries"]),
            ["VULN-001"],
        )
        self.assertIn("merge_regions_missing", state["repair_state"])
        self.assertNotIn("primary_summary_memory_inconsistency", state["repair_state"])
        self.assertEqual(state["review_queue"][0]["gate"], "issue_localization_gate")
        self.assertIn("merge_regions", state["review_queue"][0]["reason"])

    def test_validator_retry_localization_accepts_minor_repair_with_merged_code(self) -> None:
        app = build_annotation_workflow_graph(runtime=RetryLocalizationSuccessRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "accepted", "annotation_summarizer"),
        )
        self.assertEqual(
            state["repair_state"]["variant_refs"]["annotation"],
            "minor_patch_round_2",
        )
        self.assertEqual(
            state["repair_state"]["variant_refs"]["all_fixed"],
            "merged_fixed_round_2",
        )
        self.assertEqual(
            state["repair_state"]["issues_by_id"]["VULN-002"]["kind"],
            "minor",
        )
        self.assertEqual(
            state["repair_state"]["line_mappings"][0]["items"][0]["to_lines"],
            [1],
        )
        self.assertEqual(
            state["repair_state"]["final_summary"]["issues"][0]["reason_summary"],
            "Line 1 contains the fake source issue.",
        )
        variants = state["repair_state"]["code_variants"]
        self.assertEqual(
            variants["primary_patch_round_1"]["parent_variant_ids"],
            ["original_code"],
        )
        self.assertEqual(
            variants["minor_patch_round_2"]["parent_variant_ids"],
            ["original_code"],
        )
        self.assertEqual(
            variants["merged_fixed_round_2"]["parent_variant_ids"],
            ["primary_patch_round_1", "minor_patch_round_2"],
        )

    def test_invalid_minor_mapping_enters_review_queue(self) -> None:
        app = build_annotation_workflow_graph(runtime=InvalidMinorMappingRuntime())
        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})
        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "review", "issue_localization_gate"),
        )
        self.assertIn("line_mapping_inconsistency", state["repair_state"])
        self.assertIn("mapping", state["review_queue"][0]["reason"].lower())

    def test_rejected_minor_candidate_retries_from_valid_annotation_baseline(self) -> None:
        app = build_annotation_workflow_graph(runtime=MinorRetryDiscardRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        patch_runs = [
            run
            for run in state["agent_runs"]
            if run["agent_role"] == "patch_generator"
        ]
        self.assertEqual(len(patch_runs), 3)
        self.assertEqual(
            patch_runs[2]["structured_response"]["seen_current_variant"],
            "original_code",
        )
        self.assertEqual(state["repair_state"]["round"], 3)
        self.assertEqual(len(state["repair_state"]["final_summary"]["issues"]), 1)

    def test_vul_assessment_parallel_branches_join_before_verifier(self) -> None:
        app = build_annotation_workflow_graph(runtime=FakeRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})
        verifier_run = next(
            run
            for run in state["agent_runs"]
            if run["agent_role"] == "evidence_reviewer"
        )

        self.assertEqual(
            sorted(verifier_run["structured_response"]["seen_agent_roles"]),
            ["code_evidence_checker", "context_evidence_checker"],
        )

    def test_parallel_agent_failure_preserves_successful_branch(self) -> None:
        app = build_annotation_workflow_graph(runtime=FailingCodeInspectorRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "vulnerability_review"})

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("error", None, "code_evidence_checker"),
        )
        self.assertEqual(
            [run["agent_role"] for run in state["agent_runs"]],
            ["context_evidence_checker"],
        )
        self.assertEqual(state["agent_errors"][0]["agent_role"], "code_evidence_checker")
        self.assertIn("fake provider timeout", state["agent_errors"][0]["message"])

    def test_repair_diff_alone_enables_context_without_leaking_into_code_checker(self) -> None:
        for fixed_code, has_context in (
            ("int f(void) { return 1; }", True),
            ("int f(void) { return 0; }", False),
        ):
            with self.subTest(has_context=has_context):
                sample = _sample(label=True, metadata=False)
                sample["fixed_code"] = fixed_code
                state = build_annotation_workflow_graph(runtime=FakeRuntime()).invoke(
                    {"sample": sample, "workflow_mode": "vulnerability_review"}
                )
                roles = [run["agent_role"] for run in state["agent_runs"]]
                self.assertEqual("context_evidence_checker" in roles, has_context)
                self.assertEqual(
                    set(state["contexts"]["code_evidence_checker"]["payload"]),
                    {"numbered_code_text"},
                )
                if has_context:
                    context = state["contexts"]["context_evidence_checker"]["payload"]
                    self.assertTrue(context["diff_evidence"]["hunks"])
                    self.assertEqual(roles[-1], "evidence_reviewer")

    def test_vul_assessment_skips_context_evidence_checker_without_metadata(self) -> None:
        app = build_annotation_workflow_graph(runtime=FakeRuntime())

        state = app.invoke(
            {"sample": _sample(label=True, metadata=False), "workflow_mode": "full"}
        )
        verifier_run = next(
            run
            for run in state["agent_runs"]
            if run["agent_role"] == "evidence_reviewer"
        )

        self.assertNotIn("context_evidence_checker", state["agent_roles"])
        self.assertEqual(
            verifier_run["structured_response"]["seen_agent_roles"],
            ["code_evidence_checker"],
        )

    def test_verifier_need_review_queues_manual_review(self) -> None:
        app = build_annotation_workflow_graph(runtime=GroundedConflictRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "review", "vul_assessment_gate"),
        )
        self.assertEqual(state["review_queue"][0]["sample_id"], "sample-v")
        self.assertNotIn(
            "line_localizer",
            [run["agent_role"] for run in state["agent_runs"]],
        )

    def test_verifier_non_vulnerable_rejects_and_stops(self) -> None:
        app = build_annotation_workflow_graph(runtime=NoIssueRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "rejected", "vul_assessment_gate"),
        )
        self.assertFalse(state.get("review_queue"))
        self.assertEqual(
            [run["agent_role"] for run in state["agent_runs"]],
            [
                "code_evidence_checker",
                "context_evidence_checker",
                "evidence_reviewer",
            ],
        )

    def test_debug_force_full_trace_continues_after_verifier_review(self) -> None:
        app = build_annotation_workflow_graph(runtime=GroundedConflictRuntime())

        state = app.invoke(
            {
                "sample": _sample(label=True),
                "workflow_mode": "full",
                "debug_force_full_trace": True,
            }
        )

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "review", "vul_assessment_gate"),
        )
        self.assertTrue(state["review_queue"][0]["debug_force_full_trace"])
        self.assertEqual(
            [run["agent_role"] for run in state["agent_runs"]],
            [
                "code_evidence_checker",
                "context_evidence_checker",
                "evidence_reviewer",
                "line_localizer",
                "patch_generator",
                "repair_reviewer",
                "cwe_candidate_validator",
            ],
        )

    def test_verifier_insufficient_evidence_rejects_without_review(self) -> None:
        app = build_annotation_workflow_graph(runtime=InsufficientEvidenceRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "rejected", "vul_assessment_gate"),
        )
        self.assertFalse(state.get("review_queue"))

    def test_first_stage_need_review_is_always_resolved_by_reviewer_in_full_mode(
        self,
    ) -> None:
        app = build_annotation_workflow_graph(
            runtime=FirstStageNeedReviewResolvedRuntime()
        )

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "rejected", "vul_assessment_gate"),
        )
        self.assertEqual(
            next(
                run
                for run in state["agent_runs"]
                if run["agent_role"] == "code_evidence_checker"
            )["structured_response"]["decision"],
            "need_review",
        )
        self.assertEqual(
            [run["agent_role"] for run in state["agent_runs"]],
            [
                "code_evidence_checker",
                "context_evidence_checker",
                "evidence_reviewer",
            ],
        )
        self.assertFalse(state.get("review_queue"))

    def test_verifier_invalid_input_is_excluded_without_review(self) -> None:
        app = build_annotation_workflow_graph(runtime=InvalidVulInputRuntime())

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "excluded", "vul_assessment_gate"),
        )
        self.assertFalse(state.get("review_queue"))

    def test_nonvul_profiler_release_runs_verifier_and_builds_summary(self) -> None:
        app = build_annotation_workflow_graph(runtime=FakeRuntime())

        state = app.invoke({"sample": _sample(label=False), "workflow_mode": "full"})

        self.assertEqual(
            [run["agent_role"] for run in state["agent_runs"]],
            ["security_profiler", "security_verifier"],
        )
        self.assertEqual(state["agent_roles"], ["security_profiler", "security_verifier"])
        self.assertEqual(state["route"], "nonvul_assessment")
        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "accepted", "verifier_gate"),
        )
        self.assertEqual(
            state["annotation_summary"]["structured_response"]["risk_surface"],
            "memory_bounds",
        )
        self.assertEqual(
            set(state["contexts"]["security_verifier"]["payload"]),
            {"numbered_code_text"},
        )

    def test_nonvul_independent_full_covers_both_passes_before_intersection(self) -> None:
        for profiler_decision, risk_surface, expected in (
            ("non_vul", "memory_bounds", "accepted"),
            ("non_vul", "none", "rejected"),
            ("vul", "memory_bounds", "rejected"),
            ("uncertain", "memory_bounds", "review"),
        ):
            with self.subTest(profiler_decision=profiler_decision, risk=risk_surface):
                class IndependentRuntime(FakeRuntime):
                    config = SimpleNamespace(
                        cwe=SimpleNamespace(method="traversal"),
                        runtime=SimpleNamespace(nonvul_assessment_mode="independent_full"),
                    )

                    def invoke_agent_role(self, state: dict, role: str) -> dict:
                        payload = super().invoke_agent_role(state, role)
                        if role == "security_profiler":
                            payload["structured_response"].update(
                                decision=profiler_decision, risk_surface=risk_surface
                            )
                        return payload

                state = build_annotation_workflow_graph(runtime=IndependentRuntime()).invoke(
                    {"sample": _sample(label=False), "workflow_mode": "full"}
                )
                self.assertEqual(
                    [r["agent_role"] for r in state["agent_runs"]],
                    ["security_profiler", "security_verifier"],
                )
                self.assertEqual((state["execution"], state["decision"]), ("completed", expected))
                self.assertEqual(
                    set(state["contexts"]["security_verifier"]["payload"]),
                    {"numbered_code_text"},
                )

    def test_nonvul_independent_full_preserves_errors_and_runs_other_pass_async(self) -> None:
        for failed_role in ("security_profiler", "security_verifier"):
            with self.subTest(failed_role=failed_role):
                calls = []

                class FailingIndependentRuntime(NoRiskSurfaceRuntime):
                    config = SimpleNamespace(
                        cwe=SimpleNamespace(method="traversal"),
                        runtime=SimpleNamespace(nonvul_assessment_mode="independent_full"),
                    )

                    def invoke_agent_role(self, state: dict, role: str) -> dict:
                        calls.append(role)
                        if role == failed_role:
                            raise RuntimeError("test independent pass failure")
                        return super().invoke_agent_role(state, role)

                app = build_annotation_workflow_graph(runtime=FailingIndependentRuntime())
                state = asyncio.run(app.ainvoke(
                    {"sample": _sample(label=False), "workflow_mode": "full"}
                ))
                self.assertEqual(calls, ["security_profiler", "security_verifier"])
                self.assertEqual(
                    (state["execution"], state["decision"], state["stop_node"]),
                    ("error", None, failed_role),
                )
                self.assertEqual(len(_active_agent_errors(state)), 1)

    def test_nonvul_independent_full_requires_verifier_to_pass(self) -> None:
        runtime = LowQualityNonvulRuntime()
        runtime.config = SimpleNamespace(
            cwe=SimpleNamespace(method="traversal"),
            runtime=SimpleNamespace(nonvul_assessment_mode="independent_full"),
        )
        state = build_annotation_workflow_graph(runtime=runtime).invoke(
            {"sample": _sample(label=False), "workflow_mode": "full"}
        )
        self.assertEqual((state["execution"], state["decision"]), ("completed", "rejected"))

    def test_nonvul_profiler_without_risk_rejects_before_verifier(self) -> None:
        app = build_annotation_workflow_graph(runtime=NoRiskSurfaceRuntime())

        state = app.invoke({"sample": _sample(label=False), "workflow_mode": "full"})

        self.assertEqual(
            [run["agent_role"] for run in state["agent_runs"]],
            ["security_profiler"],
        )
        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "rejected", "profile_gate"),
        )

    def test_nonvul_verifier_high_and_medium_are_accepted(self) -> None:
        for runtime in (FakeRuntime(), MediumQualityNonvulRuntime()):
            with self.subTest(runtime=type(runtime).__name__):
                state = build_annotation_workflow_graph(runtime=runtime).invoke(
                    {"sample": _sample(label=False), "workflow_mode": "full"}
                )
                self.assertEqual(state["decision"], "accepted")
                self.assertEqual(state["stop_node"], "verifier_gate")

    def test_nonvul_verifier_low_and_reject_are_rejected(self) -> None:
        for runtime in (LowQualityNonvulRuntime(), RejectQualityNonvulRuntime()):
            with self.subTest(runtime=type(runtime).__name__):
                state = build_annotation_workflow_graph(runtime=runtime).invoke(
                    {"sample": _sample(label=False), "workflow_mode": "full"}
                )
                self.assertEqual(state["decision"], "rejected")
                self.assertEqual(state["stop_node"], "verifier_gate")

    def test_nonvul_verifier_uncertain_enters_review(self) -> None:
        state = build_annotation_workflow_graph(
            runtime=UncertainNonvulRuntime()
        ).invoke({"sample": _sample(label=False), "workflow_mode": "full"})

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "review", "verifier_gate"),
        )
        self.assertEqual(state["review_queue"][0]["gate"], "verifier_gate")
        self.assertEqual(
            state["review_queue"][0]["reason"],
            "A required caller invariant is not visible.",
        )

    def test_nonvul_vulnerability_rejects_original_label(self) -> None:
        app = build_annotation_workflow_graph(runtime=ObviousNonvulVulnerabilityRuntime())

        state = app.invoke({"sample": _sample(label=False), "workflow_mode": "full"})

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "rejected", "profile_gate"),
        )
        self.assertFalse(state.get("review_queue"))

    def test_annotation_summarizer_reviews_missing_issue_level_cwe(self) -> None:
        app = build_annotation_workflow_graph(
            runtime=CweStopWithoutIssueAssignmentsRuntime()
        )

        state = app.invoke({"sample": _sample(label=True), "workflow_mode": "full"})

        self.assertEqual(
            (state["execution"], state["decision"], state["stop_node"]),
            ("completed", "review", "annotation_summarizer"),
        )
        self.assertEqual(state["review_queue"][0]["gate"], "annotation_summarizer")
        self.assertIn("Missing issue-level CWE", state["review_queue"][0]["reason"])


if __name__ == "__main__":
    unittest.main()
