from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from diagvul.annotate.config import ModelProfile, StructuredOutputConfig
from diagvul.annotate.llm import prompts
from diagvul.annotate.llm.messages import format_agent_user_content
from diagvul.annotate.llm.structured_output import (
    DirectStructuredChatInvoker,
    DirectStructuredValidationError,
    RetryableStructuredSemanticError,
)
from diagvul.annotate.repair.regions import apply_regions
from diagvul.annotate.repair.registry import (
    MINOR,
    PRIMARY,
    create_repair_registry,
    prepare_localization_requests,
    register_code_variant,
    register_localizations,
    set_issue_localizations_for_variant,
    set_variant_ref,
)
from diagvul.annotate.llm.runtime import AgentInvocationError, AnnotationWorkflowRuntime
from diagvul.annotate.llm.transport_trace import instrument_async_httpx_client


CODE = "int f(void) {\n  work();\n  return 0;\n}"


def _run(role: str, response: dict) -> dict:
    return {"agent_role": role, "structured_response": response}


def _localization(issue_id: str = "VULN-001", line: int = 3) -> dict:
    return {
        "issue_id": issue_id,
        "summary": f"verified issue {issue_id}",
        "line_roles": [
            {"line": line, "role": "root_cause", "reason": "candidate line"}
        ],
        "repair_goal": "repair issue",
    }


def _pending_registry() -> dict:
    registry = create_repair_registry(CODE, max_rounds=3)
    prepare_localization_requests(
        registry,
        requests=[{"summary": "verified issue", "issue": "Line 3 is unsafe."}],
        kind=PRIMARY,
        baseline_variant_id="original_code",
    )
    return registry


def _localized_registry(*, two_issues: bool = False) -> dict:
    registry = create_repair_registry(CODE, max_rounds=3)
    requests = [{"summary": "verified issue", "issue": "Line 3 is unsafe."}]
    if two_issues:
        requests.append(
            {"summary": "second issue", "issue": "Line 2 is also unsafe."}
        )
    prepare_localization_requests(
        registry,
        requests=requests,
        kind=PRIMARY,
        baseline_variant_id="original_code",
    )
    issues = [_localization()]
    if two_issues:
        issues.append(_localization("VULN-002", 2))
    register_localizations(registry, issues)
    return registry


def _state(registry: dict | None = None) -> dict:
    return {
        "agent_runs": [
            _run("code_evidence_checker", {"decision": "vulnerable", "findings": ["issue"]}),
            _run(
                "context_evidence_checker",
                {
                    "decision": "metadata_supported_by_code",
                    "vulnerability_finding": "metadata matches code",
                },
            ),
            _run(
                "evidence_reviewer",
                {
                    "decision": "vulnerable",
                    "reason": [
                        {
                            "summary": "verified issue",
                            "issue": "Line 3 is the verified candidate.",
                        }
                    ],
                },
            ),
            _run("line_localizer", {"issues": [_localization()]}),
            _run(
                "patch_generator",
                {
                    "patched_regions": [
                        {
                            "replace_start_line": 3,
                            "replace_end_line": 3,
                            "code": ["  return 1;"],
                        }
                    ]
                },
            ),
            _run(
                "cwe_candidate_validator",
                {
                    "decision": "stop",
                    "cwe_id": "CWE-787",
                    "confidence": "high",
                    "issue_cwes": [
                        {
                            "issue_id": "VULN-001",
                            "cwe_id": "CWE-787",
                            "evidence_summary": "Line 3 is classified as CWE-787.",
                            "rejected_alternatives": [],
                        }
                    ],
                },
            ),
        ],
        "repair_state": registry or _localized_registry(),
    }


class RegionApplyTests(unittest.TestCase):
    def test_single_region_generates_candidate_and_diff(self) -> None:
        result = apply_regions(
            "a();\nbad();\nc();\n",
            [
                {
                    "replace_start_line": 2,
                    "replace_end_line": 2,
                    "code": ["good();"],
                }
            ],
        )

        self.assertEqual(result.code, "a();\ngood();\nc();\n")
        self.assertIn("-bad();", result.patch_diff)
        self.assertIn("+good();", result.patch_diff)
        self.assertEqual(result.changed_regions[0]["old_start_line"], 2)

    def test_multiple_regions_use_final_candidate_line_numbers(self) -> None:
        result = apply_regions(
            "a();\nb();\nc();\nd();",
            [
                {
                    "replace_start_line": 1,
                    "replace_end_line": 1,
                    "code": ["a1();", "a2();"],
                },
                {
                    "replace_start_line": 4,
                    "replace_end_line": 4,
                    "code": ["d1();"],
                },
            ],
        )

        self.assertEqual(result.code, "a1();\na2();\nb();\nc();\nd1();")
        self.assertEqual(result.changed_regions[0]["new_start_line"], 1)
        self.assertEqual(result.changed_regions[1]["new_start_line"], 5)

    def test_delete_region_is_allowed_when_candidate_remains_non_empty(self) -> None:
        result = apply_regions(
            "a();\nb();\nc();",
            [
                {
                    "replace_start_line": 2,
                    "replace_end_line": 2,
                    "code": [],
                }
            ],
        )

        self.assertEqual(result.code, "a();\nc();")

    def test_invalid_regions_fail_fast(self) -> None:
        with self.assertRaises(ValueError):
            apply_regions(
                "a();\nb();",
                [
                    {
                        "replace_start_line": 1,
                        "replace_end_line": 2,
                        "code": ["x();"],
                    },
                    {
                        "replace_start_line": 2,
                        "replace_end_line": 2,
                        "code": ["y();"],
                    },
                ],
            )
        with self.assertRaises(ValueError):
            apply_regions(
                "only();",
                [
                    {
                        "replace_start_line": 1,
                        "replace_end_line": 1,
                        "code": [],
                    }
                ],
            )
        with self.assertRaises(ValueError):
            apply_regions(
                "a();\nb();",
                [
                    {
                        "replace_start_line": 1,
                        "replace_end_line": 1,
                        "code": ["a();\nextra();"],
                    }
                ],
            )


class RuntimeContextInjectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runtime = object.__new__(AnnotationWorkflowRuntime)

    def _payload_for(self, role: str, registry: dict | None = None) -> dict:
        node = {"payload": {"numbered_code_text": "1: placeholder();"}}
        self.runtime._inject_previous_outputs(
            role=role, node=node, state=_state(registry)
        )
        return node["payload"]

    def test_verifier_receives_only_first_stage_summaries(self) -> None:
        payload = self._payload_for("evidence_reviewer")
        self.assertIn("first_stage_agent_summaries", payload)
        self.assertNotIn("previous_agent_outputs", payload)
        self.assertEqual(
            [item["agent_role"] for item in payload["first_stage_agent_summaries"]],
            ["code_evidence_checker", "context_evidence_checker"],
        )

    def test_localizer_receives_only_pending_projection(self) -> None:
        payload = self._payload_for("line_localizer", _pending_registry())
        self.assertEqual(payload["issues_to_localize"][0]["issue_id"], "VULN-001")
        self.assertEqual(payload["issues_to_localize"][0]["summary"], "verified issue")
        self.assertNotIn("keywords", payload["issues_to_localize"][0])
        self.assertEqual(
            set(payload),
            {"numbered_code_text", "issues_to_localize"},
        )

    def test_patch_receives_only_active_projection(self) -> None:
        payload = self._payload_for("patch_generator")
        self.assertEqual(payload["repair_targets"][0]["issue_id"], "VULN-001")
        self.assertNotIn("code_variant_id", payload["repair_targets"][0])
        self.assertEqual(
            set(payload),
            {"numbered_code_text", "repair_targets"},
        )

    def test_retry_patch_projection_contains_one_feedback_copy(self) -> None:
        registry = _localized_registry(two_issues=True)
        register_code_variant(
            registry,
            variant_id="primary_patch_round_1",
            code=CODE.replace("return 0", "return 1"),
            parent_variant_ids=["original_code"],
            origin="test",
        )
        registry["code_variants"]["primary_patch_round_1"]["patch_artifact"] = {
            "patch_diff": "@@ -1 +1 @@\n-  return 0;\n+  return 1;\n"
        }
        set_variant_ref(registry, "current", "primary_patch_round_1")
        set_issue_localizations_for_variant(
            registry,
            variant_id_value="primary_patch_round_1",
            issues=[_localization("VULN-002", 2)],
        )
        registry["active_repair"].update(
            {
                "baseline_variant_id": "primary_patch_round_1",
                "target_issue_ids": ["VULN-002"],
                "retry_constraints": ["repair VULN-002 directly"],
                "retry_reference_variant_id": "original_code",
                "already_fixed_issue_ids": ["VULN-001"],
            }
        )
        payload = self._payload_for("patch_generator", registry)
        self.assertIn("return 1", payload["numbered_code_text"])
        self.assertEqual(payload["retry_constraints"], ["repair VULN-002 directly"])
        self.assertEqual(payload["already_fixed_issue_ids"], ["VULN-001"])
        self.assertIn(
            "return 0", payload["retry_context"]["code_before_previous_attempt"]
        )
        self.assertIn(
            "+  return 1;", payload["retry_context"]["previous_attempt_diff"]
        )
        self.assertEqual(
            set(payload),
            {
                "numbered_code_text",
                "repair_targets",
                "retry_constraints",
                "retry_context",
                "already_fixed_issue_ids",
            },
        )

        registry["primary_issue_summaries"]["VULN-001"] = {
            "issue_id": "VULN-001",
            "reason_summary": "The original operation is unsafe.",
            "fix_reason_summary": "The first accepted change repairs it.",
            "keywords": ["unsafe operation", "missing guard", "security impact"],
        }
        registry["repair_history"].append(
            {
                "round": 1,
                "repair_mode": "primary_validation",
                "target_issue_ids": ["VULN-001", "VULN-002"],
                "fixed_issue_ids": ["VULN-001"],
                "remaining_issue_ids": ["VULN-002"],
                "decision": "retry_patch",
                "feedback": "repair VULN-002 directly",
            }
        )
        reviewer = self._payload_for("repair_reviewer", registry)
        self.assertNotIn("code_variant_id", reviewer["repair_targets"][0])
        memory_issue = reviewer["repair_memory"]["primary_issue_registry"][0]
        self.assertNotIn("code_variant_id", memory_issue)
        self.assertIn("annotation_source_lines", memory_issue)
        self.assertEqual(
            reviewer["repair_memory"]["recorded_summary_issue_ids"],
            ["VULN-001"],
        )
        self.assertEqual(
            reviewer["repair_memory"]["prior_reviews"][0]["decision"],
            "retry_patch",
        )

    def test_reviewer_receives_diff_and_no_duplicate_primary_reference(self) -> None:
        payload = self._payload_for("repair_reviewer")
        self.assertEqual(payload["repair_targets"][0]["issue_id"], "VULN-001")
        self.assertIn("patch_diff", payload)
        self.assertIn("+  return 1;", payload["patch_diff"])
        self.assertEqual(payload["repair_context"]["candidate_code_line_count"], 4)
        self.assertNotIn("preserved_primary_issues", payload)

    def test_rendered_repair_prompts_hide_internal_variant_metadata(self) -> None:
        cases = (
            (
                "line_localizer",
                prompts.LINE_LOCALIZER_SYSTEM,
                self._payload_for("line_localizer", _pending_registry()),
            ),
            (
                "patch_generator",
                prompts.PATCH_GENERATOR_SYSTEM,
                self._payload_for("patch_generator"),
            ),
            (
                "repair_reviewer",
                prompts.REPAIR_REVIEWER_SYSTEM,
                self._payload_for("repair_reviewer"),
            ),
        )
        forbidden_terms = (
            "localization_context",
            "patch_context",
            "repair_context",
            "code_variant_id",
            "current_code_variant_id",
            "annotation_code_variant_id",
            "primary_fixed_code_variant_id",
            "runtime_input_contract",
        )

        rendered: dict[str, str] = {}
        for role, role_prompt, payload in cases:
            content = format_agent_user_content(
                role=role,
                role_prompt=role_prompt,
                context=payload,
            )
            rendered[role] = content
            with self.subTest(role=role):
                self.assertNotIn("{{", content)
                for term in forbidden_terms:
                    self.assertNotIn(term, content)
        self.assertIn(
            "### repair_mode\nprimary_validation",
            rendered["repair_reviewer"],
        )

    def test_minor_projection_preserves_primary_without_repair_goal(self) -> None:
        registry = _localized_registry()
        register_code_variant(
            registry,
            variant_id="primary_patch_round_1",
            code=CODE.replace("work();", "safe_work();"),
            parent_variant_ids=["original_code"],
            origin="test",
        )
        set_variant_ref(registry, "primary_fixed_candidate", "primary_patch_round_1")
        prepare_localization_requests(
            registry,
            requests=[
                {
                    "summary": "Missing guard",
                    "issue": "Line 2 needs a guard.",
                }
            ],
            kind=MINOR,
            baseline_variant_id="original_code",
        )
        register_localizations(registry, [_localization("VULN-002", 2)])
        payload = self._payload_for("repair_reviewer", registry)
        preserved = payload["preserved_primary_issues"][0]
        self.assertNotIn("repair_goal", preserved)
        self.assertEqual(preserved["issue_id"], "VULN-001")
        self.assertIn("primary_fixed_code_candidate", payload["assembly_context"])

    def test_repair_reviewer_line_validation_uses_variants(self) -> None:
        payload = {
            "numbered_code_text": "1: current_a();\n2: current_b();",
            "repair_mode": "minor_validation",
            "repair_context": {
                "retry_baseline": "current_code",
                "mapping_source_line_count": 2,
                "candidate_code_line_count": 4,
            },
            "assembly_context": {
                "primary_fixed_code_candidate": (
                    "1: primary_a();\n2: primary_b();\n"
                    "3: primary_c();\n4: primary_d();"
                )
            },
        }
        self.runtime._validate_structured_response_lines(
            role="repair_reviewer",
            structured_response={
                "line_mapping": [
                    {"from_line": 2, "to_lines": [4], "reason": "shifted"}
                ],
                "merge_regions": [
                    {
                        "replace_start_line": 4,
                        "replace_end_line": 4,
                        "code": ["primary_fixed_d();"],
                    }
                ],
            },
            payload=payload,
            sample_id="sample-variants",
        )
        with self.assertRaises(ValueError):
            self.runtime._validate_structured_response_lines(
                role="repair_reviewer",
                structured_response={
                    "line_mapping": [
                        {"from_line": 3, "to_lines": [4], "reason": "bad source"}
                    ]
                },
                payload=payload,
                sample_id="sample-variants",
            )

    def test_line_validation_rejects_out_of_range_localizer_output(self) -> None:
        with self.assertRaises(RetryableStructuredSemanticError):
            self.runtime._validate_structured_response_lines(
                role="line_localizer",
                structured_response={"issues": [_localization(line=3)]},
                payload={"numbered_code_text": "1: a();\n2: b();"},
                sample_id="sample-1",
            )

    def test_line_validation_rejects_out_of_range_security_verifier_output(self) -> None:
        with self.assertRaises(ValueError):
            self.runtime._validate_structured_response_lines(
                role="security_verifier",
                structured_response={"focus_lines": [3], "safety_lines": [1]},
                payload={"numbered_code_text": "1: a();\n2: b();"},
                sample_id="sample-nonvul",
            )

    def test_cwe_receives_final_registry_evidence(self) -> None:
        registry = _localized_registry()
        register_code_variant(
            registry,
            variant_id="minor_patch_round_2",
            code=CODE.replace("work();", "minor_fixed_work();"),
            parent_variant_ids=["original_code"],
            origin="test",
        )
        register_code_variant(
            registry,
            variant_id="merged_fixed_round_2",
            code=CODE.replace("work();", "fully_fixed_work();"),
            parent_variant_ids=["minor_patch_round_2"],
            origin="test",
        )
        set_variant_ref(registry, "annotation", "minor_patch_round_2")
        set_variant_ref(registry, "current", "merged_fixed_round_2")
        set_variant_ref(registry, "all_fixed", "merged_fixed_round_2")
        registry["final_summary"] = {
            "issues": [
                {
                    "issue_id": "VULN-001",
                    "primary_lines": [3],
                    "supporting_lines": [],
                    "reason_summary": "Line 3 contains the source issue.",
                    "fix_reason_summary": "The accepted patch repairs line 3.",
                    "keywords": [
                        "unsafe operation",
                        "missing guard",
                        "security impact",
                    ],
                }
            ]
        }
        cwe = self._payload_for("cwe_candidate_validator", registry)
        self.assertIn("issue_report", cwe)
        self.assertNotIn("fixed_code", cwe["issue_report"]["structured_response"])
        self.assertNotIn("annotation_variant_id", cwe)
        self.assertIn("minor_fixed_work", cwe["numbered_code_text"])
        self.assertNotIn("fully_fixed_work", cwe["numbered_code_text"])

    def test_get_agent_does_not_pass_optional_agent_name(self) -> None:
        profile = _profile(strategy="tool_strategy")
        providers = SimpleNamespace(
            profile_for_role=lambda _role: profile,
            build_for_role=lambda _role, **_kwargs: object(),
        )
        runtime = AnnotationWorkflowRuntime(
            config=SimpleNamespace(
                cwe=SimpleNamespace(method="traversal", max_tool_calls=1),
                model_profiles={profile.name: profile},
            ),
            providers=providers,
            cwe_graph=None,
            capture_model_io=False,
        )
        with patch("diagvul.annotate.llm.runtime.create_structured_agent") as factory:
            factory.return_value = object()
            runtime._get_agent("patch_generator", "system", response_schema=dict)
        self.assertNotIn("name", factory.call_args.kwargs)
        self.assertEqual(factory.call_args.kwargs["max_model_calls"], 1)

    def test_prompt_json_profile_builds_direct_invoker_with_attempt_budget(self) -> None:
        profile = _profile(strategy="prompt_json", max_attempts=3)
        runtime = AnnotationWorkflowRuntime(
            config=SimpleNamespace(
                cwe=SimpleNamespace(method="traversal", max_tool_calls=1),
                model_profiles={profile.name: profile},
            ),
            providers=SimpleNamespace(
                profile_for_role=lambda _role: profile,
                build_for_role=lambda _role, **_kwargs: object(),
            ),
            cwe_graph=None,
            capture_model_io=False,
        )

        agent = runtime._get_agent(
            "code_evidence_checker",
            "system",
            response_schema=dict,
        )

        self.assertIsInstance(agent, DirectStructuredChatInvoker)
        self.assertEqual(agent.strategy, "prompt_json")
        self.assertEqual(agent.max_attempts, 3)

    def test_prompt_json_without_capture_keeps_usage_not_raw_body(self) -> None:
        class DirectAgent:
            def invoke(self, *_args, **_kwargs):
                request = {
                    "model": "fake-model",
                    "messages": [{"role": "user", "content": "large code"}],
                }
                response = {
                    "usage": {
                        "prompt_tokens": 11,
                        "completion_tokens": 7,
                        "total_tokens": 18,
                    }
                }
                return {
                    "structured_response": {
                        "decision": "non_vulnerable",
                        "findings": [],
                        "evidence_lines": [],
                        "missing_context": [],
                        "reason": "No concrete security issue is visible.",
                    },
                    "messages": [],
                    "raw_provider_request": request,
                    "raw_provider_requests": [request],
                    "raw_provider_response": response,
                    "raw_provider_responses": [response],
                }

        profile = _profile(strategy="prompt_json", max_attempts=3)
        runtime = AnnotationWorkflowRuntime(
            config=SimpleNamespace(
                cwe=SimpleNamespace(method="traversal", max_tool_calls=1),
                model_profiles={profile.name: profile},
            ),
            providers=SimpleNamespace(profile_for_role=lambda _role: profile),
            cwe_graph=None,
            capture_model_io=False,
        )
        runtime._get_agent = lambda *_args, **_kwargs: DirectAgent()
        payload = runtime.invoke_agent_role(
            {
                "sample_id": "sample-1",
                "route": "vul_annotation",
                "workflow_mode": "vulnerability_review",
                "agent_roles": ["code_evidence_checker"],
                "contexts": {
                    "code_evidence_checker": {
                        "system_prompt": "system",
                        "role_prompt": "role",
                        "payload": {
                            "numbered_code_text": "1: int f(void) { return 0; }"
                        },
                    }
                },
            },
            "code_evidence_checker",
        )

        self.assertNotIn("raw_provider_request", payload)
        self.assertNotIn("raw_provider_response", payload)
        self.assertNotIn("raw_model_io", payload)
        self.assertEqual(payload["token_usage"]["model_calls"], 1)
        self.assertEqual(payload["token_usage"]["total_tokens"], 18)

    def test_prompt_json_profile_uses_tool_strategy_for_runtime_tools(self) -> None:
        profile = _profile(strategy="prompt_json", max_attempts=3)
        runtime = AnnotationWorkflowRuntime(
            config=SimpleNamespace(
                cwe=SimpleNamespace(method="traversal", max_tool_calls=5),
                model_profiles={profile.name: profile},
            ),
            providers=SimpleNamespace(
                profile_for_role=lambda _role: profile,
                build_for_role=lambda _role, **_kwargs: object(),
            ),
            cwe_graph=None,
            capture_model_io=False,
        )

        with patch("diagvul.annotate.llm.runtime.create_structured_agent") as factory:
            factory.return_value = object()
            agent = runtime._get_agent(
                "cwe_candidate_validator",
                "system",
                response_schema=dict,
                runtime_tools=[object()],
            )

        self.assertIs(agent, factory.return_value)
        self.assertEqual(factory.call_args.kwargs["strategy"], "tool_strategy")
        self.assertEqual(factory.call_args.kwargs["max_model_calls"], 8)

    def test_runtime_tools_require_model_tool_calling(self) -> None:
        profile = replace(
            _profile(strategy="prompt_json", max_attempts=3),
            tool_calling=False,
        )
        runtime = AnnotationWorkflowRuntime(
            config=SimpleNamespace(
                cwe=SimpleNamespace(method="traversal", max_tool_calls=5),
                model_profiles={profile.name: profile},
            ),
            providers=SimpleNamespace(profile_for_role=lambda _role: profile),
            cwe_graph=None,
            capture_model_io=False,
        )

        with self.assertRaisesRegex(ValueError, "tool_calling=false"):
            runtime._get_agent(
                "cwe_candidate_validator",
                "system",
                response_schema=dict,
                runtime_tools=[object()],
            )

    def test_failure_payload_does_not_label_reconstructed_input_as_raw_request(self) -> None:
        profile = _profile(strategy="tool_strategy")
        runtime = AnnotationWorkflowRuntime(
            config=SimpleNamespace(
                cwe=SimpleNamespace(method="traversal", max_tool_calls=1),
                model_profiles={profile.name: profile},
            ),
            providers=SimpleNamespace(profile_for_role=lambda _role: profile),
            cwe_graph=None,
            capture_model_io=True,
        )
        captured: list[dict] = []
        runtime.set_agent_run_observer(captured.append)
        recorder = SimpleNamespace(
            calls=[
                {
                    "input_messages": [
                        [
                            {"type": "system", "content": "actual system"},
                            {"type": "human", "content": "actual user"},
                        ]
                    ],
                    "error": {"error_type": "ValueError", "message": "boom"},
                }
            ]
        )

        runtime._emit_failure_payload(
            state={
                "sample_id": "sample-1",
                "route": "vul_annotation",
                "workflow_mode": "full",
            },
            role="code_evidence_checker",
            profile=profile,
            agent_started_at="2026-07-11T00:00:00+00:00",
            agent_started_monotonic=0.0,
            model_wait_ms=0.0,
            recorder=recorder,
            usage_recorder=SimpleNamespace(model_calls=[]),
            error=ValueError("boom"),
        )

        self.assertEqual(len(captured), 1)
        self.assertNotIn("raw_provider_request", captured[0])
        self.assertEqual(captured[0]["raw_model_io"], recorder.calls)

    def test_post_validation_failure_preserves_actual_model_io(self) -> None:
        class MissingStructuredResponseAgent:
            def invoke(self, *_args, **_kwargs):
                return {
                    "messages": [],
                    "raw_provider_request": {
                        "model": "fake-model",
                        "messages": [
                            {"role": "system", "content": "actual system"},
                            {"role": "user", "content": "actual user"},
                        ],
                    },
                    "raw_provider_response": {
                        "id": "response-1",
                        "model": "fake-model",
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "not structured",
                                }
                            }
                        ],
                    },
                }

        profile = _profile(strategy="json_schema")
        runtime = AnnotationWorkflowRuntime(
            config=SimpleNamespace(
                cwe=SimpleNamespace(method="traversal", max_tool_calls=1),
                model_profiles={profile.name: profile},
            ),
            providers=SimpleNamespace(profile_for_role=lambda _role: profile),
            cwe_graph=None,
            capture_model_io=True,
        )
        runtime._get_agent = lambda *_args, **_kwargs: MissingStructuredResponseAgent()
        captured: list[dict] = []
        runtime.set_agent_run_observer(captured.append)
        state = {
            "sample_id": "sample-1",
            "route": "vul_annotation",
            "workflow_mode": "vulnerability_review",
            "agent_roles": ["code_evidence_checker"],
            "contexts": {
                "code_evidence_checker": {
                    "system_prompt": "system",
                    "role_prompt": "role",
                    "payload": {
                        "numbered_code_text": "1: int f(void) { return 0; }"
                    },
                }
            },
        }

        with self.assertRaises(AgentInvocationError):
            runtime.invoke_agent_role(state, "code_evidence_checker")

        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["status"], "error")
        self.assertEqual(captured[0]["error"]["error_type"], "ValueError")
        self.assertEqual(
            captured[0]["raw_provider_request"]["messages"][0]["content"],
            "actual system",
        )
        self.assertIn("raw_model_io", captured[0])

    def test_non_mapping_agent_result_preserves_original_type_error(self) -> None:
        class NonMappingAgent:
            def invoke(self, *_args, **_kwargs):
                return ["unexpected"]

        profile = _profile(strategy="tool_strategy")
        runtime = AnnotationWorkflowRuntime(
            config=SimpleNamespace(
                cwe=SimpleNamespace(method="traversal", max_tool_calls=1),
                model_profiles={profile.name: profile},
            ),
            providers=SimpleNamespace(profile_for_role=lambda _role: profile),
            cwe_graph=None,
            capture_model_io=True,
        )
        runtime._get_agent = lambda *_args, **_kwargs: NonMappingAgent()
        captured: list[dict] = []
        runtime.set_agent_run_observer(captured.append)
        state = {
            "sample_id": "sample-1",
            "route": "vul_annotation",
            "workflow_mode": "vulnerability_review",
            "agent_roles": ["code_evidence_checker"],
            "contexts": {
                "code_evidence_checker": {
                    "system_prompt": "system",
                    "role_prompt": "role",
                    "payload": {
                        "numbered_code_text": "1: int f(void) { return 0; }"
                    },
                }
            },
        }

        with self.assertRaisesRegex(AgentInvocationError, "expected a mapping"):
            runtime.invoke_agent_role(state, "code_evidence_checker")

        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["error"]["error_type"], "TypeError")


def _profile(
    *,
    strategy: str = "json_schema",
    max_attempts: int = 1,
) -> ModelProfile:
    return ModelProfile(
        name="fake-model-profile",
        api_profile="fake-api",
        provider_kind="openai_compatible",
        model="fake-model",
        base_url="https://example.invalid/v1",
        api_key_value="fake-key",
        api_key_source="local_file",
        temperature=0.0,
        request_timeout_seconds=30,
        transport_retries=0,
        max_concurrency=1,
        max_tokens=100,
        tool_calling=True,
        structured_output=StructuredOutputConfig(
            strategy=strategy,
            max_attempts=max_attempts,
        ),
        extra_body={},
        profile_path=Path("model.yaml"),
        api_profile_path=Path("api.yaml"),
    )


class RuntimeAsyncConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_agent_persists_physical_transport_attempt(self) -> None:
        request_started = asyncio.Event()
        never_finishes = asyncio.Event()

        async def handler(_request: httpx.Request) -> httpx.Response:
            request_started.set()
            await never_finishes.wait()
            return httpx.Response(200)

        client = instrument_async_httpx_client(
            httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )

        class CancelledAgent:
            async def ainvoke(self, *_args, **_kwargs):
                await client.get("https://example.invalid/v1/chat/completions")

        profile = _profile()
        runtime = AnnotationWorkflowRuntime(
            config=SimpleNamespace(
                cwe=SimpleNamespace(method="traversal", max_tool_calls=1),
                model_profiles={profile.name: profile},
            ),
            providers=SimpleNamespace(profile_for_role=lambda _role: profile),
            cwe_graph=None,
            capture_model_io=True,
        )
        runtime._get_agent = lambda *_args, **_kwargs: CancelledAgent()
        captured_runs: list[dict] = []
        events: list[dict] = []
        runtime.set_agent_run_observer(captured_runs.append)
        runtime.set_runtime_event_observer(events.append)
        state = {
            "sample_id": "sample-1",
            "route": "vul_annotation",
            "workflow_mode": "vulnerability_review",
            "agent_roles": ["code_evidence_checker"],
            "contexts": {
                "code_evidence_checker": {
                    "system_prompt": "system",
                    "role_prompt": "role",
                    "payload": {
                        "numbered_code_text": "1: int f(void) { return 0; }"
                    },
                }
            },
        }

        task = asyncio.create_task(
            runtime.ainvoke_agent_role(state, "code_evidence_checker")
        )
        await request_started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await client.aclose()

        self.assertEqual(len(captured_runs), 1)
        payload = captured_runs[0]
        self.assertEqual(payload["status"], "error")
        self.assertEqual(payload["error"]["error_type"], "CancelledError")
        self.assertEqual(payload["transport_metrics"]["physical_attempts"], 1)
        self.assertEqual(payload["transport_metrics"]["failed_attempts"], 1)
        self.assertEqual(payload["transport_attempts"][0]["status"], "transport_error")
        self.assertEqual(
            payload["transport_attempts"][0]["error_type"],
            "CancelledError",
        )
        finished = [item for item in events if item["event"] == "node_finished"]
        self.assertEqual(finished[-1]["transport_metrics"]["physical_attempts"], 1)

    async def test_async_direct_failure_event_uses_raw_usage_without_retaining_body(
        self,
    ) -> None:
        class FailingDirectAgent:
            async def ainvoke(self, *_args, **_kwargs):
                raise DirectStructuredValidationError(
                    "invalid JSON twice",
                    raw_provider_requests=[
                        {"model": "fake-model", "messages": []},
                        {"model": "fake-model", "messages": []},
                    ],
                    raw_provider_responses=[
                        {
                            "usage": {
                                "prompt_tokens": 10,
                                "completion_tokens": 5,
                                "total_tokens": 15,
                            }
                        }
                    ],
                )

        profile = _profile(strategy="prompt_json", max_attempts=2)
        runtime = AnnotationWorkflowRuntime(
            config=SimpleNamespace(
                cwe=SimpleNamespace(method="traversal", max_tool_calls=1),
                model_profiles={profile.name: profile},
            ),
            providers=SimpleNamespace(profile_for_role=lambda _role: profile),
            cwe_graph=None,
            capture_model_io=False,
        )
        runtime._get_agent = lambda *_args, **_kwargs: FailingDirectAgent()
        captured_runs: list[dict] = []
        events: list[dict] = []
        runtime.set_agent_run_observer(captured_runs.append)
        runtime.set_runtime_event_observer(events.append)
        state = {
            "sample_id": "sample-1",
            "route": "vul_annotation",
            "workflow_mode": "vulnerability_review",
            "agent_roles": ["code_evidence_checker"],
            "contexts": {
                "code_evidence_checker": {
                    "system_prompt": "system",
                    "role_prompt": "role",
                    "payload": {
                        "numbered_code_text": "1: int f(void) { return 0; }"
                    },
                }
            },
        }

        with self.assertRaises(AgentInvocationError):
            await runtime.ainvoke_agent_role(state, "code_evidence_checker")

        self.assertEqual(len(captured_runs), 1)
        self.assertNotIn("raw_provider_requests", captured_runs[0])
        self.assertNotIn("raw_provider_responses", captured_runs[0])
        self.assertEqual(captured_runs[0]["token_usage"]["model_calls"], 2)
        self.assertEqual(captured_runs[0]["token_usage"]["status"], "partial")
        finished = [item for item in events if item["event"] == "node_finished"]
        self.assertEqual(len(finished), 1)
        self.assertEqual(finished[0]["token_usage"], captured_runs[0]["token_usage"])

    async def test_async_agent_invocation_uses_model_profile_semaphore(self) -> None:
        active = 0
        max_active = 0

        class FakeAgent:
            async def ainvoke(self, *_args, **_kwargs):
                nonlocal active, max_active
                active += 1
                max_active = max(max_active, active)
                await asyncio.sleep(0.02)
                active -= 1
                return {
                    "structured_response": {
                        "decision": "vulnerable",
                        "findings": [],
                        "reason": "fake",
                    },
                    "messages": [],
                }

        profile = _profile()
        runtime = AnnotationWorkflowRuntime(
            config=SimpleNamespace(
                cwe=SimpleNamespace(method="traversal", max_tool_calls=1),
                model_profiles={profile.name: profile},
            ),
            providers=SimpleNamespace(
                profile_for_role=lambda _role: profile,
                build_for_role=lambda _role, **_kwargs: object(),
            ),
            cwe_graph=None,
            capture_model_io=False,
        )
        runtime._get_agent = lambda *_args, **_kwargs: FakeAgent()
        state = {
            "sample_id": "sample-1",
            "route": "vul_annotation",
            "workflow_mode": "vulnerability_review",
            "label": True,
            "agent_roles": ["code_evidence_checker"],
            "contexts": {
                "code_evidence_checker": {
                    "system_prompt": "system",
                    "role_prompt": "role",
                    "payload": {"numbered_code_text": "1: int f(void) { return 0; }"},
                }
            },
            "agent_runs": [],
        }
        await asyncio.gather(
            runtime.ainvoke_agent_role(dict(state), "code_evidence_checker"),
            runtime.ainvoke_agent_role(dict(state), "code_evidence_checker"),
        )
        self.assertEqual(max_active, 1)


if __name__ == "__main__":
    unittest.main()
