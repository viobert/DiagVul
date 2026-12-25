from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from diagvul.annotate.cwe.traversal_runtime import CweGraph, CweNode
from diagvul.annotate.trace.artifacts import write_annotation_workflow_debug_artifacts


def _sample_context() -> dict:
    return {
        "schema_version": "flow4.annotation_workflow_sample_context.v2",
        "sample_id": "s1",
        "label": True,
        "route": "vul_annotation",
        "workflow_mode": "vulnerability_review",
        "execution": "completed",
        "decision": "accepted",
        "stop_node": "evidence_reviewer",
        "review_queue": [],
        "agent_roles": [
            "code_evidence_checker",
            "context_evidence_checker",
            "evidence_reviewer",
        ],
        "evidence_profile": {
            "sample_id": "s1",
            "numbered_code_text": "1: int f(void) { return 0; }",
        },
        "contexts": {
            "code_evidence_checker": {
                "system_prompt": "code system",
                "role_prompt": (
                    "# Role\ncode role\n\n# Goal\ninspect code\n\n"
                    "# Constraints & Output\nuse code only"
                ),
                "payload": {
                    "numbered_code_text": "1: int f(void) { return 0; }",
                },
            },
            "context_evidence_checker": {
                "system_prompt": "context system",
                "role_prompt": (
                    "# Role\ncontext role\n\n# Goal\nreview metadata\n\n"
                    "# Constraints & Output\ncompare metadata"
                ),
                "payload": {
                    "numbered_code_text": "1: int f(void) { return 0; }",
                    "metadata_evidence": {"description": "test"},
                },
            },
            "evidence_reviewer": {
                "system_prompt": "verify system",
                "role_prompt": (
                    "# Role\nverify role\n\n# Goal\nverify hypotheses\n\n"
                    "# Constraints & Output\ncontinue only when supported"
                ),
                "payload": {
                    "numbered_code_text": "1: int f(void) { return 0; }",
                    "previous_agent_outputs": [],
                },
            },
        },
    }


def _provider_payload(role: str, content: str) -> tuple[dict, dict]:
    request = {
        "model": "kimi-k2.6",
        "messages": [
            {"role": "system", "content": f"{role} system"},
            {"role": "user", "content": f"{role} user"},
        ],
        "max_tokens": 4000,
        "response_format": {"type": "json_object"},
    }
    response = {
        "id": f"{role}-response",
        "model": "kimi-k2.6",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": content,
                    "reasoning_content": f"{role} thinking",
                    "tool_calls": None,
                    "refusal": None,
                },
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        },
    }
    return request, response


def _raw_model_io_payload(role: str, content: str) -> list[dict]:
    return [
        {
            "input_messages": [
                [
                    {"type": "system", "content": f"{role} system"},
                    {"type": "human", "content": f"{role} user"},
                ]
            ],
            "output": {
                "generations": [
                    [
                        {
                            "message": {
                                "type": "ai",
                                "content": content,
                            }
                        }
                    ]
                ],
                "llm_output": {
                    "token_usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                    }
                },
            },
        }
    ]


def _raw_model_io_tool_rounds_payload() -> list[dict]:
    first_tool = {
        "type": "tool",
        "name": "list_activate_root",
        "tool_call_id": "call-root",
        "content": "root list",
    }
    second_tool = {
        "type": "tool",
        "name": "get_node",
        "tool_call_id": "call-node",
        "content": "node detail",
    }
    return [
        {
            "input_messages": [
                [
                    {"type": "system", "content": "cwe system"},
                    {"type": "human", "content": "cwe user"},
                ]
            ],
            "output": {
                "generations": [
                    [
                        {
                            "message": {
                                "type": "ai",
                                "content": '{"decision":"expand"}',
                            }
                        }
                    ]
                ],
            },
        },
        {
            "input_messages": [
                [
                    {"type": "system", "content": "cwe system"},
                    {"type": "human", "content": "cwe user"},
                    first_tool,
                ]
            ],
            "output": {
                "generations": [
                    [
                        {
                            "message": {
                                "type": "ai",
                                "content": '{"decision":"expand"}',
                            }
                        }
                    ]
                ],
            },
        },
        {
            "input_messages": [
                [
                    {"type": "system", "content": "cwe system"},
                    {"type": "human", "content": "cwe user"},
                    first_tool,
                    second_tool,
                ]
            ],
            "output": {
                "generations": [
                    [
                        {
                            "message": {
                                "type": "ai",
                                "content": '{"decision":"stop"}',
                            }
                        }
                    ]
                ],
            },
        },
    ]


def _agent_runs() -> list[dict]:
    runs: list[dict] = []
    payloads = {
        "code_evidence_checker": {
            "decision": "non_vulnerable",
            "findings": [],
            "evidence_lines": [],
        },
        "context_evidence_checker": {
            "decision": "metadata_unverifiable",
            "vulnerability_finding": None,
            "reason": "metadata is unclear",
        },
        "evidence_reviewer": {
            "decision": "vulnerable",
            "reason": [
                {
                    "summary": "Fake supported issue",
                    "issue": (
                        "Line 1 contains `return 0`; this fake transcript treats "
                        "that exact code as the supported issue."
                    ),
                }
            ],
        },
    }
    for role, structured_response in payloads.items():
        request, response = _provider_payload(
            role,
            json.dumps(structured_response, ensure_ascii=False),
        )
        runs.append(
            {
                "sample_id": "s1",
                "route": "vul_annotation",
                "workflow_mode": "vulnerability_review",
                "agent_role": role,
                "model": "kimi-k2.6",
                "message_count": 3,
                "structured_response_transport": (
                    "Direct ChatOpenAI(response_format=json_object)+Pydantic validation"
                ),
                "raw_provider_request": request,
                "raw_provider_response": response,
                "token_usage": {
                    "status": "available",
                    "model_calls": 1,
                    "usage_available_calls": 1,
                    "usage_missing_calls": 0,
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                },
                "structured_response": structured_response,
            }
        )
    return runs


def _toy_cwe_graph() -> CweGraph:
    nodes = {
        "CWE-682": CweNode(
            cwe_id="CWE-682",
            name="Incorrect Calculation",
            description="calculation root",
            abstraction="Pillar",
            parents=(),
            children=("CWE-190", "CWE-191"),
        ),
        "CWE-190": CweNode(
            cwe_id="CWE-190",
            name="Integer Overflow or Wraparound",
            description="overflow",
            abstraction="Base",
            parents=("CWE-682",),
            children=("CWE-680",),
        ),
        "CWE-191": CweNode(
            cwe_id="CWE-191",
            name="Integer Underflow",
            description="underflow",
            abstraction="Base",
            parents=("CWE-682",),
            children=(),
        ),
        "CWE-680": CweNode(
            cwe_id="CWE-680",
            name="Integer Overflow to Buffer Overflow",
            description="compound overflow",
            abstraction="Compound",
            parents=("CWE-190",),
            children=("CWE-9999",),
        ),
        "CWE-9999": CweNode(
            cwe_id="CWE-9999",
            name="Toy Deep Descendant",
            description="deep descendant",
            abstraction="Variant",
            parents=("CWE-680",),
            children=(),
        ),
    }
    return CweGraph(nodes=nodes, version="toy", view_id="1000")


class AnnotateTestTranscriptTests(unittest.TestCase):
    def test_transport_attempts_are_written_to_pretty_and_raw_trace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            runs = _agent_runs()
            runs[0]["transport_metrics"] = {
                "logical_requests": 1,
                "physical_attempts": 2,
                "transport_retries": 1,
                "failed_attempts": 1,
                "retry_wait_ms": 25.0,
            }
            runs[0]["transport_attempts"] = [
                {
                    "physical_attempt": 1,
                    "logical_request": 1,
                    "transport_attempt": 1,
                    "endpoint": "/v1/chat/completions",
                    "status": "http_error",
                    "http_status": 502,
                },
                {
                    "physical_attempt": 2,
                    "logical_request": 1,
                    "transport_attempt": 2,
                    "endpoint": "/v1/chat/completions",
                    "status": "ok",
                    "http_status": 200,
                    "retry_wait_ms": 25.0,
                },
            ]
            report_path = write_annotation_workflow_debug_artifacts(
                sample_context=_sample_context(),
                agent_runs=runs,
                output_dir=Path(tmp_dir) / "transport_trace",
                agent_io_mode="all",
            )

            pretty = (
                report_path.parent
                / "agent_io"
                / "pretty"
                / "01_code_evidence_checker.md"
            ).read_text(encoding="utf-8")
            self.assertIn("## Physical Transport Attempts", pretty)
            self.assertIn('"http_status": 502', pretty)

            raw = json.loads(
                (
                    report_path.parent
                    / "agent_io"
                    / "raw"
                    / "01_code_evidence_checker.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(raw["transport_metrics"]["transport_retries"], 1)
            self.assertEqual(raw["transport_attempts"][0]["http_status"], 502)

    def test_write_debug_artifacts_creates_node_pretty_and_raw_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            report_path = write_annotation_workflow_debug_artifacts(
                sample_context=_sample_context(),
                agent_runs=_agent_runs(),
                output_dir=root / "debug_trace_vulnerability_review",
                agent_io_mode="all",
                graph_png_path=root / "annotation_workflow_graph_expanded_agent_nodes.png",
            )

            self.assertEqual(report_path.name, "workflow_report.md")
            self.assertEqual(report_path.parent.name, "sample_s1")
            self.assertTrue(report_path.exists())

            report = report_path.read_text(encoding="utf-8")
            self.assertIn("workflow_mode: vulnerability_review", report)
            self.assertIn("execution: completed", report)
            self.assertIn("decision: accepted", report)
            self.assertIn("stop_node: evidence_reviewer", report)
            self.assertIn("START -> code_evidence_checker", report)
            self.assertIn("code_evidence_checker + context_evidence_checker -> evidence_reviewer", report)
            self.assertIn("agent_io/pretty/01_code_evidence_checker.md", report)
            self.assertIn("agent_io/raw/03_evidence_reviewer.json", report)
            self.assertNotIn("# Supplied Structured Output Schema", report)

            pretty = (
                report_path.parent
                / "agent_io"
                / "pretty"
                / "01_code_evidence_checker.md"
            ).read_text(encoding="utf-8")
            self.assertIn("# Node: code_evidence_checker", pretty)
            self.assertIn("request_source: raw_provider_request", pretty)
            self.assertIn("response_source: raw_provider_response", pretty)
            self.assertIn("System Message", pretty)
            self.assertIn("Human Message", pretty)
            self.assertIn("Ai Message", pretty)
            self.assertNotIn("Name:", pretty)
            self.assertNotIn("## Request", pretty)
            self.assertNotIn("## Response", pretty)
            self.assertNotIn("Provider Metadata", pretty)
            self.assertNotIn("Reasoning / Thinking", pretty)
            self.assertNotIn("Structured Output", pretty)

            raw_path = report_path.parent / "agent_io" / "raw" / "01_code_evidence_checker.json"
            raw = json.loads(raw_path.read_text(encoding="utf-8"))
            self.assertEqual(sorted(raw), ["meta", "request", "response", "structured_response"])
            self.assertEqual(raw["meta"]["agent_role"], "code_evidence_checker")
            self.assertEqual(raw["meta"]["node_index"], "01")
            self.assertEqual(raw["meta"]["model"], "kimi-k2.6")
            self.assertEqual(raw["meta"]["request_source"], "raw_provider_request")
            self.assertEqual(raw["meta"]["response_source"], "raw_provider_response")
            self.assertEqual(raw["request"]["max_tokens"], 4000)
            self.assertIn("request", raw)
            self.assertIn("response", raw)
            self.assertEqual(raw["structured_response"]["decision"], "non_vulnerable")
            self.assertNotIn("schema", raw)
            self.assertNotIn("structured_output", raw["request"])

    def test_agent_io_mode_controls_written_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for mode in ["none", "pretty", "raw", "all"]:
                with self.subTest(mode=mode):
                    report_path = write_annotation_workflow_debug_artifacts(
                        sample_context=_sample_context(),
                        agent_runs=_agent_runs(),
                        output_dir=root / mode,
                        agent_io_mode=mode,
                    )
                    sample_dir = report_path.parent
                    pretty_path = sample_dir / "agent_io" / "pretty" / "01_code_evidence_checker.md"
                    raw_path = sample_dir / "agent_io" / "raw" / "01_code_evidence_checker.json"
                    stage_summary = json.loads(
                        (sample_dir / "stage_summary.json").read_text(encoding="utf-8")
                    )
                    first_stage = stage_summary["stages"]["vul_assessment"][0]
                    report = report_path.read_text(encoding="utf-8")

                    self.assertIn(f"agent_io_mode: {mode}", report)
                    self.assertEqual(stage_summary["agent_io_mode"], mode)
                    self.assertEqual(pretty_path.exists(), mode in {"pretty", "all"})
                    self.assertEqual(raw_path.exists(), mode in {"raw", "all"})
                    expected_pretty = (
                        str(Path("agent_io") / "pretty" / "01_code_evidence_checker.md")
                        if mode in {"pretty", "all"}
                        else None
                    )
                    expected_raw = (
                        str(Path("agent_io") / "raw" / "01_code_evidence_checker.json")
                        if mode in {"raw", "all"}
                        else None
                    )
                    self.assertEqual(first_stage["pretty"], expected_pretty)
                    self.assertEqual(first_stage["raw"], expected_raw)
                    self.assertEqual(first_stage["token_usage"]["total_tokens"], 15)
                    if mode == "none":
                        self.assertFalse((sample_dir / "agent_io").exists())
                        self.assertIn("| code_evidence_checker | not_written | not_written |", report)
                    if mode == "pretty":
                        self.assertIn("raw: not_written", pretty_path.read_text(encoding="utf-8"))

    def test_pretty_output_hides_optional_provider_message_name(self) -> None:
        agent_runs = _agent_runs()
        agent_runs[0]["raw_provider_request"]["messages"][0]["name"] = "MiniMax AI"

        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = write_annotation_workflow_debug_artifacts(
                sample_context=_sample_context(),
                agent_runs=agent_runs,
                output_dir=Path(tmp_dir),
                agent_io_mode="all",
            )
            pretty = (
                report_path.parent
                / "agent_io"
                / "pretty"
                / "01_code_evidence_checker.md"
            ).read_text(encoding="utf-8")
            raw = json.loads(
                (report_path.parent / "agent_io" / "raw" / "01_code_evidence_checker.json").read_text(
                    encoding="utf-8"
                )
            )

        self.assertNotIn("Name: MiniMax AI", pretty)
        self.assertEqual(raw["request"]["messages"][0]["name"], "MiniMax AI")

    def test_missing_provider_message_uses_raw_model_io(self) -> None:
        cases = [
            ("raw_provider_request", {"model": "kimi-k2.6"}, "request_source"),
            (
                "raw_provider_response",
                {"id": "missing-message", "choices": [{"finish_reason": "stop"}]},
                "response_source",
            ),
        ]
        for field, replacement, source_key in cases:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp_dir:
                agent_runs = _agent_runs()
                agent_runs[0][field] = replacement
                content = json.dumps(
                    agent_runs[0]["structured_response"], ensure_ascii=False
                )
                agent_runs[0]["raw_model_io"] = _raw_model_io_payload(
                    "code_evidence_checker", content
                )
                report_path = write_annotation_workflow_debug_artifacts(
                    sample_context=_sample_context(),
                    agent_runs=agent_runs,
                    output_dir=Path(tmp_dir),
                    agent_io_mode="all",
                )

                pretty_path = (
                    report_path.parent
                    / "agent_io"
                    / "pretty"
                    / "01_code_evidence_checker.md"
                )
                self.assertIn(
                    f"{source_key}: raw_model_io",
                    pretty_path.read_text(encoding="utf-8"),
                )
                raw_path = (
                    report_path.parent
                    / "agent_io"
                    / "raw"
                    / "01_code_evidence_checker.json"
                )
                raw = json.loads(raw_path.read_text(encoding="utf-8"))
                self.assertEqual(raw["meta"][source_key], "raw_model_io")
                self.assertIn("raw_model_io", raw)

    def test_pretty_trace_keeps_agent_error_when_raw_model_io_exists(self) -> None:
        agent_runs = _agent_runs()
        run = agent_runs[0]
        run["raw_provider_request"] = {"model": "kimi-k2.6"}
        run["raw_provider_response"] = {"id": "missing-message"}
        run["raw_model_io"] = _raw_model_io_payload(
            "code_evidence_checker",
            '{"decision":"invalid"}',
        )
        run["status"] = "error"
        run["error"] = {
            "error_type": "DirectStructuredValidationError",
            "message": "validator response did not match its schema",
        }
        run["structured_response"] = None

        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = write_annotation_workflow_debug_artifacts(
                sample_context=_sample_context(),
                agent_runs=agent_runs,
                output_dir=Path(tmp_dir),
                agent_io_mode="all",
            )
            pretty = (
                report_path.parent
                / "agent_io"
                / "pretty"
                / "01_code_evidence_checker.md"
            ).read_text(encoding="utf-8")

        self.assertIn("## Raw Model IO Trace", pretty)
        self.assertIn("## Agent Error", pretty)
        self.assertIn("DirectStructuredValidationError", pretty)
        self.assertIn("not_available_due_to_agent_error", pretty)

    def test_pretty_mode_allows_missing_raw_messages(self) -> None:
        agent_runs = _agent_runs()
        agent_runs[0]["raw_provider_request"] = {"model": "kimi-k2.6"}
        agent_runs[0]["raw_provider_response"] = {"id": "missing-message"}

        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = write_annotation_workflow_debug_artifacts(
                sample_context=_sample_context(),
                agent_runs=agent_runs,
                output_dir=Path(tmp_dir),
                agent_io_mode="pretty",
            )
            pretty = (
                report_path.parent
                / "agent_io"
                / "pretty"
                / "01_code_evidence_checker.md"
            ).read_text(encoding="utf-8")

        self.assertIn("request_source: missing", pretty)
        self.assertIn("response_source: missing", pretty)
        self.assertIn("not_captured", pretty)
        self.assertIn("## Final Structured Response", pretty)

    def test_raw_model_io_trace_shows_only_new_tool_messages_per_round(self) -> None:
        agent_runs = _agent_runs()
        agent_runs[0]["raw_provider_request"] = {"model": "kimi-k2.6"}
        agent_runs[0]["raw_provider_response"] = {
            "id": "missing-message",
            "choices": [{"finish_reason": "stop"}],
        }
        agent_runs[0]["raw_model_io"] = _raw_model_io_tool_rounds_payload()

        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = write_annotation_workflow_debug_artifacts(
                sample_context=_sample_context(),
                agent_runs=agent_runs,
                output_dir=Path(tmp_dir),
                agent_io_mode="all",
            )
            pretty = (
                report_path.parent
                / "agent_io"
                / "pretty"
                / "01_code_evidence_checker.md"
            ).read_text(encoding="utf-8")

        self.assertEqual(
            pretty.count("New tool messages before this model call:"),
            2,
        )
        self.assertEqual(pretty.count("root list"), 1)
        self.assertEqual(pretty.count("node detail"), 1)
        self.assertNotIn("Tool messages available before this model call:", pretty)

    def test_missing_provider_message_in_all_sources_fails(self) -> None:
        cases = [
            (
                "raw_provider_request",
                {"model": "kimi-k2.6"},
                "missing=raw_provider_request.messages or raw_model_io.input_messages",
            ),
            (
                "raw_provider_response",
                {"id": "missing-message", "choices": [{"finish_reason": "stop"}]},
                (
                    r"missing=raw_provider_response\.choices\[0\]\.message "
                    r"or raw_model_io\.output"
                ),
            ),
        ]
        for field, replacement, error in cases:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp_dir:
                agent_runs = _agent_runs()
                agent_runs[0][field] = replacement
                with self.assertRaisesRegex(ValueError, error):
                    write_annotation_workflow_debug_artifacts(
                        sample_context=_sample_context(),
                        agent_runs=agent_runs,
                        output_dir=Path(tmp_dir),
                        agent_io_mode="all",
                    )

    def test_direct_layout_writes_trace_files_directly_under_output_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "sample_s1" / "round1"
            report_path = write_annotation_workflow_debug_artifacts(
                sample_context=_sample_context(),
                agent_runs=_agent_runs(),
                output_dir=output_dir,
                agent_io_mode="all",
                sample_dir_layout="direct",
            )

            self.assertEqual(report_path.parent, output_dir)
            self.assertTrue((output_dir / "workflow_report.md").exists())
            self.assertTrue((output_dir / "stage_summary.json").exists())
            self.assertTrue((output_dir / "agent_io" / "pretty" / "01_code_evidence_checker.md").exists())
            self.assertFalse((output_dir / "sample_s1").exists())

            stage_summary = json.loads(
                (output_dir / "stage_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(stage_summary["sample_id"], "s1")
            self.assertEqual(
                [item["role"] for item in stage_summary["stages"]["vul_assessment"]],
                ["code_evidence_checker", "context_evidence_checker", "evidence_reviewer"],
            )
            self.assertIn(
                "evidence_lines",
                stage_summary["stages"]["vul_assessment"][0],
            )
            self.assertEqual(
                stage_summary["stages"]["vul_assessment"][0]["decision"],
                "non_vulnerable",
            )
            self.assertIsNone(
                stage_summary["stages"]["vul_assessment"][1][
                    "vulnerability_finding"
                ]
            )

    def test_line_lite_report_does_not_show_patch_nodes(self) -> None:
        sample_context = _sample_context()
        sample_context["workflow_mode"] = "line_localization"
        sample_context["stop_node"] = "line_localizer"
        sample_context["agent_roles"] = [
            "code_evidence_checker",
            "context_evidence_checker",
            "evidence_reviewer",
            "line_localizer",
        ]
        sample_context["contexts"]["line_localizer"] = {
            "system_prompt": "causal system",
            "role_prompt": "# Role\ncausal\n\n# Goal\nlocalize\n\n# Constraints & Output\nok",
            "payload": {"numbered_code_text": "1: int f(void) { return 0; }"},
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = write_annotation_workflow_debug_artifacts(
                sample_context=sample_context,
                agent_runs=_agent_runs(),
                output_dir=Path(tmp_dir),
            )
            report = report_path.read_text(encoding="utf-8")

        self.assertIn("evidence_reviewer -> line_localizer", report)
        self.assertNotIn("patch_generator", report)
        self.assertNotIn("repair_reviewer", report)

    def test_rejected_report_stops_after_evidence_reviewer(self) -> None:
        sample_context = _sample_context()
        sample_context["workflow_mode"] = "full"
        sample_context["decision"] = "rejected"
        sample_context["stop_node"] = "vul_assessment_gate"
        sample_context["agent_roles"] = [
            "code_evidence_checker",
            "context_evidence_checker",
            "evidence_reviewer",
            "line_localizer",
            "patch_generator",
            "repair_reviewer",
            "cwe_candidate_validator",
            "annotation_summarizer",
        ]
        for role in sample_context["agent_roles"][3:]:
            sample_context["contexts"][role] = {
                "system_prompt": f"{role} system",
                "role_prompt": f"# Role\n{role}\n\n# Goal\nrun\n\n# Constraints & Output\nok",
                "payload": {"numbered_code_text": "1: int f(void) { return 0; }"},
            }

        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = write_annotation_workflow_debug_artifacts(
                sample_context=sample_context,
                agent_runs=_agent_runs(),
                output_dir=Path(tmp_dir),
            )
            report = report_path.read_text(encoding="utf-8")

        self.assertIn(
            "evidence_reviewer -> vul_assessment_gate -> annotation_summarizer",
            report,
        )
        self.assertNotIn("### issue_localization", report)
        self.assertNotIn("### cwe_classification", report)

    def test_debug_artifacts_can_render_cwe_branch_map_png(self) -> None:
        sample_context = _sample_context()
        sample_context["workflow_mode"] = "full"
        sample_context["agent_roles"] = [
            "code_evidence_checker",
            "context_evidence_checker",
            "evidence_reviewer",
            "cwe_candidate_validator",
            "annotation_summarizer",
        ]
        sample_context["evidence_profile"]["metadata_evidence"] = {
            "dataset_cwe_id": ["CWE-189"],
            "dataset_cwe_details": [
                {
                    "cwe_id": "CWE-189",
                    "cwe_name": "Numeric Errors",
                    "cwe_description": "legacy numeric category",
                }
            ],
        }
        for role in sample_context["agent_roles"]:
            sample_context["contexts"].setdefault(
                role,
                {
                    "system_prompt": f"{role} system",
                    "role_prompt": f"# Role\n{role}\n\n# Goal\nrun\n\n# Constraints & Output\nok",
                    "payload": {"numbered_code_text": "1: int f(void) { return 0; }"},
                },
            )
        agent_runs = _agent_runs()
        for role, structured_response in {
            "cwe_candidate_validator": {
                "decision": "stop",
                "cwe_id": "CWE-190",
                "confidence": "high",
                "issue_cwes": [
                    {
                        "issue_id": "issue_1",
                        "cwe_id": "CWE-190",
                        "evidence_summary": "Line 1 overflows in this transcript fixture.",
                        "rejected_alternatives": [],
                    }
                ],
            },
            "annotation_summarizer": {
                "status": "accept",
                "final_lines": [1],
                "final_cwe_id": ["CWE-190"],
                "line_confidence": "high",
                "cwe_confidence": "high",
                "reason": "accept",
            },
        }.items():
            request, response = _provider_payload(
                role,
                json.dumps(structured_response, ensure_ascii=False),
            )
            agent_runs.append(
                {
                    "sample_id": "s1",
                    "route": "vul_annotation",
                    "workflow_mode": "full",
                    "agent_role": role,
                    "model": "kimi-k2.6",
                    "message_count": 3,
                    "structured_response_transport": "test",
                    "raw_provider_request": request,
                    "raw_provider_response": response,
                    "structured_response": structured_response,
                }
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = write_annotation_workflow_debug_artifacts(
                sample_context=sample_context,
                agent_runs=agent_runs,
                output_dir=Path(tmp_dir),
                cwe_graph=_toy_cwe_graph(),
            )
            report = report_path.read_text(encoding="utf-8")
            cwe_map_path = report_path.parent / "cwe_branch_map.png"
            self.assertTrue(cwe_map_path.exists())
            self.assertGreater(cwe_map_path.stat().st_size, 0)

        self.assertIn("cwe_branch_map: cwe_branch_map.png", report)

if __name__ == "__main__":
    unittest.main()
