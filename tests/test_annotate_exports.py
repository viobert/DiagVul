from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from datasets import List, load_from_disk

from diagvul.annotate.runs.exports import (
    build_annotated_dataset_record,
    build_failed_annotated_dataset_record,
    build_sample_result_jsonl_record,
    info_nonvul_feature,
    info_vul_feature,
    prepare_annotated_dataset_export_records,
    write_annotated_dataset,
    write_sample_result_jsonl,
)
from diagvul.annotate.repair.registry import (
    MINOR,
    PRIMARY,
    apply_primary_line_mapping,
    create_repair_registry,
    prepare_localization_requests,
    register_code_variant,
    register_localizations,
    set_variant_ref,
)


def _sample() -> dict:
    return {
        "id": 427850,
        "source_id": "BigVul/example#1",
        "split": "all",
        "project": "example",
        "cwe_id": ["CWE-89"],
        "code": "original();",
        "fixed_code": "",
        "lines": [21, 23, 19],
        "description": "example",
        "label": True,
    }


def _numbered_lines(count: int) -> list[str]:
    return [f"line_{line};" for line in range(1, count + 1)]


def _accepted_registry_427850() -> dict:
    original_lines = _numbered_lines(30)
    original_lines[18] = "fgets(name, sizeof(name), stdin);"
    original_lines[20] = 'snprintf(sql, sizeof(sql), "SELECT %s", name);'
    original_lines[22] = "sqlite3_prepare_v2(db, sql, -1, &stmt, NULL);"
    original = "\n".join(original_lines)
    registry = create_repair_registry(original, max_rounds=4)
    prepare_localization_requests(
        registry,
        requests=[{"summary": "SQL injection", "issue": "unsafe SQL flow"}],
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
                    {"line": 19, "role": "context", "reason": "input"},
                    {"line": 21, "role": "root_cause", "reason": "composition"},
                    {"line": 23, "role": "sink", "reason": "prepare"},
                ],
                "repair_goal": "parameterize SQL",
            }
        ],
    )
    primary_fixed = original.replace("SELECT %s", "SELECT ?")
    register_code_variant(
        registry,
        variant_id="primary_patch_round_1",
        code=primary_fixed,
        parent_variant_ids=["original_code"],
        origin="patch_generator.round_1",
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
                    {"line": 19, "role": "root_cause", "reason": "unchecked"}
                ],
                "repair_goal": "check fgets",
            }
        ],
    )
    candidate_lines = _numbered_lines(34)
    candidate_lines[18] = "if (fgets(name, sizeof(name), stdin) == NULL) return 1;"
    candidate_lines[24] = original_lines[20]
    candidate_lines[26] = original_lines[22]
    candidate = "\n".join(candidate_lines)
    register_code_variant(
        registry,
        variant_id="minor_patch_round_2",
        code=candidate,
        parent_variant_ids=["original_code"],
        origin="patch_generator.round_2",
    )
    error = apply_primary_line_mapping(
        registry,
        target_variant_id="minor_patch_round_2",
        mappings=[
            {"from_line": 19, "to_lines": [19], "reason": "guard added"},
            {"from_line": 21, "to_lines": [25], "reason": "line shifted"},
            {"from_line": 23, "to_lines": [27], "reason": "line shifted"},
        ],
    )
    if error:
        raise AssertionError(error)
    merged = primary_fixed.replace(
        "fgets(name, sizeof(name), stdin);",
        "if (fgets(name, sizeof(name), stdin) == NULL) return 1;",
    )
    register_code_variant(
        registry,
        variant_id="merged_fixed_round_2",
        code=merged,
        parent_variant_ids=["primary_patch_round_1", "minor_patch_round_2"],
        origin="repair_reviewer.merge_regions",
    )
    set_variant_ref(registry, "annotation", "minor_patch_round_2")
    set_variant_ref(registry, "minor_fixed", "minor_patch_round_2")
    set_variant_ref(registry, "all_fixed", "merged_fixed_round_2")
    registry["final_summary"] = {
        "issues": [
            {
                "issue_id": "VULN-001",
                "primary_lines": [25, 27],
                "supporting_lines": [19],
                "reason_summary": "Unsafe input reaches SQL construction and prepare.",
                "fix_reason_summary": (
                    "The parameterized query prevents input from changing SQL syntax."
                ),
                "keywords": [
                    "untrusted SQL input",
                    "dynamic query construction",
                    "SQL injection",
                ],
            }
        ]
    }
    return registry


def _state(*, registry: dict | None = None, error: bool = False) -> dict:
    return {
        "sample_id": 427850,
        "route": "vul_annotation",
        "execution": "error" if error else "completed",
        "decision": None if error else "accepted",
        "stop_node": "cwe_candidate_validator" if error else "annotation_summarizer",
        "agent_errors": [{"agent_role": "cwe_candidate_validator"}] if error else [],
        "errors": [],
        "repair_state": registry or _accepted_registry_427850(),
        "annotation_summary": {
            "structured_response": {
                "status": "accept",
                "final_lines": [25, 27],
                "final_cwe_id": ["CWE-89"],
                "line_confidence": "high",
                "cwe_confidence": "medium",
                "reason": "accepted final issue",
            }
        },
    }


def _nonvul_state() -> dict:
    return {
        "sample_id": 427850,
        "route": "nonvul_assessment",
        "execution": "completed",
        "decision": "accepted",
        "stop_node": "verifier_gate",
        "agent_errors": [],
        "errors": [],
        "repair_state": {},
        "annotation_summary": {
            "structured_response": {
                "status": "accept",
                "final_lines": [1],
                "safety_lines": [1],
                "final_cwe_id": [],
                "line_confidence": "high",
                "cwe_confidence": None,
                "risk_surface": "memory_bounds",
                "quality": "high",
                "reason": "The visible length check covers the copy.",
            }
        },
    }


def _nonvul_agent_runs() -> list[dict]:
    return [
        {
            "agent_role": "security_profiler",
            "structured_response": {
                "decision": "non_vul",
                "confidence": "high",
                "risk_surface": "memory_bounds",
                "reason": "A visible bound covers the copy.",
            },
        },
        {
            "agent_role": "security_verifier",
            "structured_response": {
                "decision": "non_vul",
                "quality": "high",
                "risk_surface": "memory_bounds",
                "focus_lines": [1],
                "safety_lines": [1],
                "danger_point": "Line 1 performs a caller-sized copy.",
                "safety_basis": "Line 1 checks the size before copying.",
                "final_reason": "The visible length check covers the copy.",
                "reject_reason": None,
            },
        },
    ]


def _multi_primary_registry() -> dict:
    registry = _accepted_registry_427850()
    initial = {
        "issue_id": "VULN-003",
        "summary": "second primary issue",
        "line_roles": [
            {"line": 24, "role": "root_cause", "reason": "second issue"}
        ],
        "repair_goal": "repair second issue",
        "code_variant_id": "original_code",
    }
    mapped = {
        **initial,
        "line_roles": [
            {"line": 28, "role": "root_cause", "reason": "shifted second issue"}
        ],
        "code_variant_id": "minor_patch_round_2",
        "mapped_from_variant_id": "original_code",
    }
    registry["issues_by_id"]["VULN-003"] = {
        "kind": PRIMARY,
        "initial_localization_variant_id": "original_code",
        "mapped_localization_variant_id": "minor_patch_round_2",
        "initial_localization": initial,
        "localizations_by_variant": {
            "original_code": initial,
            "minor_patch_round_2": mapped,
        },
        "repair_status_by_variant": {"merged_fixed_round_2": "fixed"},
    }
    registry["final_summary"]["issues"].append(
        {
            "issue_id": "VULN-003",
            "primary_lines": [28],
            "supporting_lines": [],
            "reason_summary": "Second independent issue.",
            "fix_reason_summary": "The second issue is repaired by its accepted guard.",
            "keywords": [
                "unchecked array index",
                "missing upper bound",
                "out-of-bounds read",
            ],
        }
    )
    return registry


def _agent_runs(*, second_primary: bool = False) -> list[dict]:
    assignments = [
        {
            "issue_id": "VULN-001",
            "cwe_id": "CWE-89",
            "evidence_summary": "Untrusted text changes the constructed SQL query.",
            "rejected_alternatives": [
                {
                    "cwe_id": "CWE-20",
                    "reason": "Input validation is broader than the direct SQL injection.",
                }
            ],
        }
    ]
    if second_primary:
        assignments.append(
            {
                "issue_id": "VULN-003",
                "cwe_id": "CWE-125",
                "evidence_summary": "out-of-bounds read",
                "rejected_alternatives": [],
            }
        )
    return [
        {
            "agent_role": "repair_reviewer",
            "structured_response": {
                "decision": "accept",
                "fixed_issue_ids": ["VULN-002"],
                "remaining_issues": [],
                "localization_requests": [],
                "merge_regions": [
                    {
                        "replace_start_line": 19,
                        "replace_end_line": 19,
                        "code": [
                            "if (fgets(name, sizeof(name), stdin) == NULL) return 1;"
                        ],
                    }
                ],
                "line_mapping": [],
                "feedback": None,
                "fixed_issue_summaries": [],
            },
        },
        {
            "agent_role": "cwe_candidate_validator",
            "structured_response": {
                "decision": "stop",
                "cwe_id": "CWE-89",
                "confidence": "high",
                "issue_cwes": assignments,
            },
        },
    ]


class AnnotateExportTests(unittest.TestCase):
    def test_failed_dataset_record_preserves_stop_node(self) -> None:
        sample = _sample()
        sample["fixed_code"] = "source-provided fix must not leak"
        record = build_failed_annotated_dataset_record(
            sample=sample,
            error={"stop_node": "patch_generator"},
        )

        self.assertFalse(any(key.startswith("annotate_") for key in record))
        self.assertEqual(record["fixed_code"], "")
        self.assertNotIn("description", record)

    def test_result_jsonl_keeps_ordered_model_outputs_without_removed_fields(self) -> None:
        agent_runs = _agent_runs()
        agent_runs[0]["token_usage"] = {
            "status": "available",
            "model_calls": 1,
            "usage_available_calls": 1,
            "usage_missing_calls": 0,
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
        }
        record = build_sample_result_jsonl_record(
            state=_state(), agent_runs=agent_runs
        )
        self.assertEqual(
            [item["agent"] for item in record["workflow"]],
            ["repair_reviewer", "cwe_candidate_validator"],
        )
        reviewer = record["workflow"][0]["output"]
        self.assertEqual(reviewer["fixed_issue_ids"], ["VULN-002"])
        self.assertEqual(record["workflow"][0]["token_usage"]["total_tokens"], 15)
        self.assertEqual(record["node_metrics"][0]["token_usage"]["total_tokens"], 15)
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "sample_results.jsonl"
            write_sample_result_jsonl(path=path, records=[record])
            self.assertEqual(json.loads(path.read_text().splitlines()[0])["id"], 427850)

    def test_result_jsonl_preserves_deterministic_input_rejection_reason(self) -> None:
        state = _state()
        state["execution"] = "completed"
        state["decision"] = "rejected"
        state["stop_node"] = "code_input_gate"
        state["input_validation"] = {
            "decision": "invalid_input",
            "reason": "The code ends with terminal token ','.",
        }

        record = build_sample_result_jsonl_record(state=state, agent_runs=[])

        self.assertEqual(record["input_validation"], state["input_validation"])

    def test_427850_exports_c_d_and_vulnerability_info(self) -> None:
        sample = _sample()
        sample["extra_column"] = "must not leak"
        state = _state()
        record = build_annotated_dataset_record(
            sample=sample, state=state, agent_runs=_agent_runs()
        )
        registry = state["repair_state"]
        self.assertEqual(
            record["code"], registry["code_variants"]["minor_patch_round_2"]["code"]
        )
        self.assertEqual(
            record["fixed_code"],
            registry["code_variants"]["merged_fixed_round_2"]["code"],
        )
        self.assertNotIn("lines", record)
        self.assertNotIn("cwe_id", record)
        self.assertNotIn("description", record)
        self.assertNotIn("extra_column", record)
        self.assertEqual(len(record["info_vul"]), 1)
        self.assertEqual(record["info_nonvul"], [])
        issue = record["info_vul"][0]
        self.assertEqual(issue["issue_id"], "VULN-001")
        self.assertEqual(issue["primary_lines"], [25, 27])
        self.assertEqual(issue["supporting_lines"], [19])
        self.assertEqual(issue["cwe_id"], ["CWE-89"])
        self.assertIn("constructed SQL", issue["cwe_evidence_summary"])
        self.assertEqual(
            issue["cwe_rejected_alternatives"][0]["cwe_id"], "CWE-20"
        )
        self.assertEqual(
            [role["line"] for role in issue["line_localization"]],
            [19, 25, 27],
        )
        self.assertNotIn("localization", issue)
        self.assertEqual(issue["keywords"][2], "SQL injection")

    def test_accepted_nonvul_exports_security_info(self) -> None:
        sample = _sample()
        sample["label"] = False
        sample["cwe_id"] = []
        sample["lines"] = []

        record = build_annotated_dataset_record(
            sample=sample,
            state=_nonvul_state(),
            agent_runs=_nonvul_agent_runs(),
        )

        self.assertEqual(record["info_vul"], [])
        self.assertEqual(len(record["info_nonvul"]), 1)
        security = record["info_nonvul"][0]
        self.assertEqual(security["operation_lines"], [1])
        self.assertEqual(security["protection_lines"], [1])
        self.assertEqual(security["risk_surface"], "memory_bounds")
        self.assertNotIn("quality", security)
        self.assertEqual(security["danger_point"], "Line 1 performs a caller-sized copy.")
        self.assertEqual(
            security["safety_basis"], "Line 1 checks the size before copying."
        )
        self.assertEqual(
            security["reason_summary"], "The visible length check covers the copy."
        )

    def test_dataset_round_trip_uses_arrow_list_of_struct(self) -> None:
        accepted = build_annotated_dataset_record(
            sample=_sample(), state=_state(), agent_runs=_agent_runs()
        )
        multi = build_annotated_dataset_record(
            sample=_sample(),
            state=_state(registry=_multi_primary_registry()),
            agent_runs=_agent_runs(second_primary=True),
        )
        failed = build_failed_annotated_dataset_record(
            sample=_sample(),
            error={"stop_node": "workflow"},
        )
        nonvul_sample = _sample()
        nonvul_sample["label"] = False
        nonvul_sample["cwe_id"] = []
        nonvul_sample["lines"] = []
        nonvul = build_annotated_dataset_record(
            sample=nonvul_sample,
            state=_nonvul_state(),
            agent_runs=_nonvul_agent_runs(),
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            output = Path(tmp_dir) / "dataset"
            write_annotated_dataset(output_path=output, records=[accepted, multi, failed, nonvul])
            dataset = load_from_disk(str(output))
            self.assertEqual(dataset.num_rows, 4)
            self.assertIsInstance(dataset.features["info_vul"], List)
            self.assertEqual(dataset.features["info_vul"], info_vul_feature())
            self.assertEqual(
                dataset.features["info_nonvul"], info_nonvul_feature()
            )
            self.assertEqual(dataset[0]["info_vul"][0]["issue_id"], "VULN-001")
            self.assertEqual(len(dataset[1]["info_vul"]), 2)
            self.assertEqual(dataset[2]["info_vul"], [])
            self.assertNotIn("quality", dataset[3]["info_nonvul"][0])
            self.assertNotIn("lines", dataset.column_names)
            self.assertNotIn("cwe_id", dataset.column_names)
            self.assertNotIn("description", dataset.column_names)

    def test_agent_error_exports_empty_issue_list(self) -> None:
        record = build_annotated_dataset_record(
            sample=_sample(), state=_state(error=True), agent_runs=_agent_runs()
        )
        self.assertFalse(any(key.startswith("annotate_") for key in record))
        self.assertEqual(record["fixed_code"], "")
        self.assertEqual(record["info_vul"], [])
        self.assertEqual(record["info_nonvul"], [])

    def test_accepted_only_export_removes_internal_annotation_fields(self) -> None:
        record = build_annotated_dataset_record(
            sample=_sample(), state=_state(), agent_runs=_agent_runs()
        )

        exported = prepare_annotated_dataset_export_records(
            [record],
            policy="accepted-only",
            result_records=[
                {"id": record["id"], "execution": "completed", "decision": "accepted"}
            ],
        )[0]

        self.assertEqual(
            list(exported),
            [
                "id",
                "source_id",
                "split",
                "project",
                "code",
                "fixed_code",
                "label",
                "info_vul",
                "info_nonvul",
            ],
        )

    def test_legacy_issues_schema_is_rejected(self) -> None:
        record = build_annotated_dataset_record(
            sample=_sample(), state=_state(), agent_runs=_agent_runs()
        )
        record["issues"] = []

        with self.assertRaisesRegex(ValueError, "Legacy issues schema"):
            prepare_annotated_dataset_export_records(
                [record],
                policy="accepted-only",
                result_records=[
                    {"id": record["id"], "execution": "completed", "decision": "accepted"}
                ],
            )

    def test_legacy_execution_fields_are_rejected(self) -> None:
        record = build_annotated_dataset_record(
            sample=_sample(), state=_state(), agent_runs=_agent_runs()
        )
        record["annotate_execution"] = "completed"

        with self.assertRaisesRegex(ValueError, "Legacy execution fields"):
            prepare_annotated_dataset_export_records(
                [record],
                policy="accepted-only",
                result_records=[
                    {"id": record["id"], "execution": "completed", "decision": "accepted"}
                ],
            )

if __name__ == "__main__":
    unittest.main()
