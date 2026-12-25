from __future__ import annotations

import unittest
from pathlib import Path

from diagvul.annotate.config import TraversalCweConfig
from diagvul.annotate.cwe.traversal_runtime import (
    CweGraph,
    CweNode,
    CweToolRuntime,
    make_langchain_cwe_tools,
)


def toy_config() -> TraversalCweConfig:
    return TraversalCweConfig(
        method="traversal",
        artifacts_dir=Path("/tmp/cwe"),
        view_id="1000",
        version="toy",
        index_path=Path("/tmp/cwe_index_toy.json"),
        max_tool_calls=8,
        max_depth=5,
        max_backtrack=1,
        max_branch_distance=1,
        invalid_tool_call_retries=1,
    )


def toy_graph() -> CweGraph:
    nodes = {
        "CWE-682": CweNode(
            cwe_id="CWE-682",
            name="Incorrect Calculation",
            description="calculation",
            abstraction="Pillar",
            parents=(),
            children=("CWE-131", "CWE-190"),
        ),
        "CWE-131": CweNode(
            cwe_id="CWE-131",
            name="Incorrect Calculation of Buffer Size",
            description="size",
            abstraction="Base",
            parents=("CWE-682",),
            children=("CWE-467",),
        ),
        "CWE-190": CweNode(
            cwe_id="CWE-190",
            name="Integer Overflow or Wraparound",
            description="overflow",
            abstraction="Base",
            parents=("CWE-682",),
            children=("CWE-680",),
        ),
        "CWE-467": CweNode(
            cwe_id="CWE-467",
            name="Use of sizeof() on a Pointer Type",
            description="sizeof pointer",
            abstraction="Variant",
            parents=("CWE-131",),
            children=(),
        ),
        "CWE-680": CweNode(
            cwe_id="CWE-680",
            name="Integer Overflow to Buffer Overflow",
            description="overflow to buffer overflow",
            abstraction="Compound",
            parents=("CWE-190",),
            children=(),
        ),
        "CWE-664": CweNode(
            cwe_id="CWE-664",
            name="Resource Lifetime",
            description="root",
            abstraction="Pillar",
            parents=(),
            children=("CWE-118",),
        ),
        "CWE-118": CweNode(
            cwe_id="CWE-118",
            name="Range Error",
            description="range",
            abstraction="Class",
            parents=("CWE-664",),
            children=("CWE-119",),
        ),
        "CWE-119": CweNode(
            cwe_id="CWE-119",
            name="Memory Bounds",
            description="bounds",
            abstraction="Class",
            parents=("CWE-118",),
            children=("CWE-787",),
        ),
        "CWE-787": CweNode(
            cwe_id="CWE-787",
            name="Out-of-bounds Write",
            description="write",
            abstraction="Base",
            parents=("CWE-119",),
            children=(),
        ),
        "CWE-71": CweNode(
            cwe_id="CWE-71",
            name="DEPRECATED: old",
            description="deprecated",
            abstraction="Variant",
            parents=(),
            children=(),
        ),
        "CWE-691": CweNode(
            cwe_id="CWE-691",
            name="Insufficient Control Flow Management",
            description="control flow",
            abstraction="Pillar",
            parents=(),
            children=("CWE-834",),
        ),
        "CWE-834": CweNode(
            cwe_id="CWE-834",
            name="Excessive Iteration",
            description="too many iterations",
            abstraction="Class",
            parents=("CWE-691",),
            children=("CWE-674",),
        ),
        "CWE-674": CweNode(
            cwe_id="CWE-674",
            name="Uncontrolled Recursion",
            description="recursion is not bounded",
            abstraction="Class",
            parents=("CWE-834",),
            children=(),
        ),
        "CWE-697": CweNode(
            cwe_id="CWE-697",
            name="Incorrect Comparison",
            description="wrong comparison",
            abstraction="Pillar",
            parents=(),
            children=(),
        ),
    }
    return CweGraph(nodes=nodes, version="toy", view_id="1000")


class CweToolTests(unittest.TestCase):
    def test_progressive_expand_and_graph_verify_path(self) -> None:
        runtime = CweToolRuntime(toy_graph(), toy_config())
        roots = runtime.list_active_roots()
        self.assertNotIn("ok", roots)
        self.assertNotIn("version", roots)
        self.assertNotIn("view_id", roots)
        self.assertIn("CWE-664", {item["cwe_id"] for item in roots["roots"]})
        root_card = roots["roots"][0]
        self.assertEqual(
            set(root_card),
            {"cwe_id", "name", "abstraction", "children_count", "description"},
        )

        first_expand = runtime.expand_node("CWE-664")
        self.assertNotIn("ok", first_expand)
        self.assertEqual(first_expand["current_node"]["cwe_id"], "CWE-664")
        self.assertEqual(
            set(first_expand["children"][0]),
            {"cwe_id", "name", "abstraction", "children_count", "description"},
        )
        self.assertNotIn("parents", first_expand["current_node"])
        self.assertNotIn("children", first_expand["current_node"])

        runtime.expand_node("CWE-118")
        runtime.expand_node("CWE-119")
        runtime.expand_node("CWE-787")
        verified = runtime.graph.verify_path(runtime.state.path)

        self.assertEqual(verified["status"], "pass")
        self.assertEqual(verified["selected_cwe"], "CWE-787")

    def test_auto_validate_decision_uses_current_path(self) -> None:
        runtime = CweToolRuntime(toy_graph(), toy_config())
        runtime.list_active_roots()
        runtime.expand_node("CWE-664")
        runtime.expand_node("CWE-118")
        runtime.expand_node("CWE-119")
        runtime.expand_node("CWE-787")

        decision = runtime.auto_validate_decision(
            {
                "decision": "stop",
                "cwe_id": "CWE-787",
                "confidence": "high",
                "issue_cwes": [
                    {
                        "issue_id": "VULN-001",
                        "cwe_id": "CWE-787",
                        "evidence_summary": "write crosses the buffer boundary",
                    }
                ],
            }
        )

        self.assertEqual(decision["decision"], "stop")
        self.assertNotIn("path_validation", decision)
        validation = runtime.state.auto_path_validation
        self.assertEqual(validation["status"], "pass")
        self.assertEqual(validation["path_source"], "current_path")
        self.assertEqual(
            validation["decision_path"],
            ["CWE-664", "CWE-118", "CWE-119", "CWE-787"],
        )
        self.assertEqual(
            runtime.state.traces[-1].tool_name,
            "auto_verify_selected_path",
        )

    def test_sibling_branch_expansion_replaces_current_path(self) -> None:
        runtime = CweToolRuntime(toy_graph(), toy_config())
        runtime.list_active_roots()
        runtime.expand_node("CWE-682")
        runtime.expand_node("CWE-131")

        sibling_expand = runtime.expand_node("CWE-190")
        leaf_expand = runtime.expand_node("CWE-680")
        verified = runtime.graph.verify_path(runtime.state.path)

        self.assertNotIn("ok", sibling_expand)
        self.assertEqual(
            sibling_expand["current_path"],
            ["CWE-682", "CWE-190"],
        )
        self.assertEqual(
            leaf_expand["current_path"],
            ["CWE-682", "CWE-190", "CWE-680"],
        )
        self.assertEqual(verified["status"], "pass")

    def test_auto_validate_decision_checks_each_issue_cwe(self) -> None:
        runtime = CweToolRuntime(toy_graph(), toy_config())
        runtime.list_active_roots()
        runtime.expand_node("CWE-682")
        runtime.expand_node("CWE-131")
        runtime.expand_node("CWE-190")
        runtime.expand_node("CWE-680")
        runtime.preview_cwe_path("CWE-787")

        decision = runtime.auto_validate_decision(
            {
                "decision": "stop",
                "cwe_id": "CWE-680",
                "confidence": "high",
                "issue_cwes": [
                    {"issue_id": "VULN-001", "cwe_id": "CWE-680"},
                    {"issue_id": "VULN-002", "cwe_id": "CWE-787"},
                ],
            },
            expected_issue_ids=["VULN-001", "VULN-002"],
        )

        self.assertEqual(decision["decision"], "stop")
        validation = runtime.state.auto_path_validation
        self.assertEqual(validation["status"], "pass")
        self.assertEqual(
            set(validation["validated_cwes"]),
            {"CWE-680", "CWE-787"},
        )
        self.assertEqual(
            validation["validated_cwes"]["CWE-680"]["decision_path"],
            ["CWE-682", "CWE-190", "CWE-680"],
        )
        self.assertEqual(
            validation["validated_cwes"]["CWE-787"]["path_source"],
            "preview_cwe_path",
        )
        self.assertEqual(
            set(validation["issue_cwe_validations"]),
            {"VULN-001", "VULN-002"},
        )
        self.assertEqual(validation["issue_set_validation"]["status"], "pass")

    def test_auto_validate_decision_rejects_incomplete_issue_set(self) -> None:
        runtime = CweToolRuntime(toy_graph(), toy_config())
        runtime.list_active_roots()
        runtime.expand_node("CWE-682")
        runtime.expand_node("CWE-190")
        runtime.expand_node("CWE-680")

        decision = runtime.auto_validate_decision(
            {
                "decision": "stop",
                "cwe_id": "CWE-680",
                "confidence": "high",
                "issue_cwes": [
                    {"issue_id": "VULN-001", "cwe_id": "CWE-680"},
                ],
            },
            expected_issue_ids=["VULN-001", "VULN-002"],
        )

        self.assertEqual(decision["decision"], "need_review")
        self.assertEqual(decision["confidence"], "low")
        self.assertIsNone(decision["cwe_id"])
        self.assertEqual(decision["issue_cwes"], [])
        validation = runtime.state.auto_path_validation
        self.assertEqual(validation["status"], "fail")
        self.assertIn(
            "missing_issue_ids:['VULN-002']",
            validation["warnings"],
        )

    def test_rejects_node_outside_frontier(self) -> None:
        runtime = CweToolRuntime(toy_graph(), toy_config())
        runtime.list_active_roots()
        response = runtime.expand_node("CWE-787")

        self.assertFalse(response["ok"])
        self.assertEqual(response["error"], "node_outside_allowed_frontier")

    def test_preview_cwe_path_exposes_candidate_path_without_selecting_it(self) -> None:
        runtime = CweToolRuntime(toy_graph(), toy_config())
        runtime.list_active_roots()

        response = runtime.preview_cwe_path("CWE-787")

        self.assertEqual(
            response["path"],
            ["CWE-664", "CWE-118", "CWE-119", "CWE-787"],
        )
        self.assertEqual(response["cards"][-1]["name"], "Out-of-bounds Write")
        self.assertEqual(response["target_children"], [])
        self.assertEqual(runtime.state.path, [])
        self.assertEqual(
            runtime.state.current_frontier,
            {"CWE-284", "CWE-435", "CWE-664", "CWE-682", "CWE-691", "CWE-693", "CWE-697", "CWE-703", "CWE-707", "CWE-710"} & set(toy_graph().nodes),
        )
        verified = runtime.graph.verify_path(response["path"])
        self.assertEqual(verified["status"], "pass")

        decision = runtime.auto_validate_decision(
            {
                "decision": "stop",
                "cwe_id": "CWE-787",
                "confidence": "high",
                "issue_cwes": [{"issue_id": "VULN-001", "cwe_id": "CWE-787"}],
            }
        )
        self.assertEqual(runtime.state.auto_path_validation["status"], "pass")
        self.assertEqual(
            runtime.state.auto_path_validation["path_source"],
            "preview_cwe_path",
        )

    def test_preview_candidate_paths_compares_paths_without_selecting_one(self) -> None:
        runtime = CweToolRuntime(toy_graph(), toy_config())
        runtime.list_active_roots()

        response = runtime.preview_candidate_paths(["CWE-674", "CWE-697", "not-a-cwe"])

        self.assertEqual([item["candidate_cwe"] for item in response["candidates"]], ["CWE-674", "CWE-697"])
        self.assertEqual(
            response["candidates"][0]["path"],
            ["CWE-691", "CWE-834", "CWE-674"],
        )
        self.assertEqual(response["candidates"][1]["path"], ["CWE-697"])
        self.assertEqual(response["errors"], [])
        self.assertEqual(runtime.state.path, [])
        self.assertEqual(
            runtime.state.preview_paths["CWE-674"],
            ["CWE-691", "CWE-834", "CWE-674"],
        )

        decision = runtime.auto_validate_decision(
            {
                "decision": "stop",
                "cwe_id": "CWE-674",
                "confidence": "high",
                "issue_cwes": [{"issue_id": "VULN-001", "cwe_id": "CWE-674"}],
            }
        )
        self.assertEqual(runtime.state.auto_path_validation["status"], "pass")
        self.assertEqual(runtime.state.auto_path_validation["path_source"], "preview_cwe_path")

    def test_invalid_tool_call_does_not_lock_later_valid_preview(self) -> None:
        runtime = CweToolRuntime(toy_graph(), toy_config())
        runtime.list_active_roots()
        runtime.expand_node("CWE-682")
        runtime.expand_node("CWE-664")
        invalid = runtime.expand_node("CWE-697")

        self.assertFalse(invalid["ok"])
        self.assertEqual(invalid["error"], "max_backtrack_exceeded")

        response = runtime.preview_candidate_paths(["CWE-674"])

        self.assertEqual(response["candidates"][0]["candidate_cwe"], "CWE-674")
        self.assertEqual(runtime.state.invalid_tool_calls, 1)

    def test_string_null_cwe_id_is_ignored_during_validation(self) -> None:
        runtime = CweToolRuntime(toy_graph(), toy_config())
        runtime.list_active_roots()
        runtime.preview_candidate_paths(["CWE-674", "CWE-697"])

        decision = runtime.auto_validate_decision(
            {
                "decision": "need_review",
                "cwe_id": "null",
                "confidence": "low",
                "issue_cwes": [{"issue_id": "VULN-001", "cwe_id": "CWE-674"}],
            }
        )

        self.assertEqual(runtime.state.auto_path_validation["status"], "pass")
        self.assertNotIn("null", runtime.state.auto_path_validation["validated_cwes"])

    def test_preview_cwe_path_requires_root_listing_first(self) -> None:
        runtime = CweToolRuntime(toy_graph(), toy_config())

        response = runtime.preview_cwe_path("CWE-787")

        self.assertFalse(response["ok"])
        self.assertEqual(response["error"], "must_list_active_roots_first")

    def test_auto_validate_decision_downgrades_unseen_stop(self) -> None:
        runtime = CweToolRuntime(toy_graph(), toy_config())
        runtime.list_active_roots()

        decision = runtime.auto_validate_decision(
            {
                "decision": "stop",
                "cwe_id": "CWE-787",
                "confidence": "high",
                "issue_cwes": [{"issue_id": "VULN-001", "cwe_id": "CWE-787"}],
            }
        )

        self.assertEqual(decision["decision"], "need_review")
        self.assertEqual(decision["confidence"], "low")
        validation = runtime.state.auto_path_validation
        self.assertEqual(validation["status"], "fail")
        self.assertEqual(
            validation["warnings"],
            ["selected_cwe_was_not_returned_by_tools"],
        )

    def test_builds_langchain_tools_bound_to_runtime(self) -> None:
        runtime = CweToolRuntime(toy_graph(), toy_config())
        tools = make_langchain_cwe_tools(runtime)

        names = {tool.name for tool in tools}

        self.assertEqual(
            names,
            {
                "list_active_roots",
                "expand_node",
                "get_sibling_cards",
                "preview_cwe_path",
                "preview_candidate_paths",
            },
        )


if __name__ == "__main__":
    unittest.main()
