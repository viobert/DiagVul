from __future__ import annotations

from diagvul.common.resources import resource_path

import asyncio
import httpx
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pydantic import ValidationError

from diagvul.annotate.cwe.catalog import (
    BM25_DIRNAME,
    BM25_FILENAME,
    EMBEDDING_FILENAME,
    GRAPH_FILENAME,
    META_FILENAME,
    SUMMARY_FILENAME,
    TEXT_FILENAME,
    _parse_catalog,
    _write_bm25,
    check_cwe_index,
)
from diagvul.annotate.cwe.models import CweDocument
from diagvul.annotate.cwe.retrieval import Bm25Index, expand_graph
from diagvul.annotate.cwe.retrieval_runtime import (
    CandidateValidationBatchDecision,
    CweRetrievalRuntime,
    CweValidatorInvocationError,
    RetrievalIssueQuery,
    _format_embedding_query,
    build_retrieval_queries_from_state,
)
from diagvul.annotate.cwe.traversal import (
    INDEX_FILENAME as TRAVERSAL_INDEX_FILENAME,
    build_traversal_artifacts,
    check_traversal_artifacts,
)
from diagvul.annotate.cwe.vllm import AsyncVllmClient, VllmClientConfig
from diagvul.annotate.cwe.traversal_runtime import CweGraph
from diagvul.annotate.inputs.contexts import build_vul_annotation_contexts
from diagvul.annotate.llm import prompts
from diagvul.annotate.llm.transport_trace import instrument_async_httpx_client
from diagvul.annotate.repair.registry import (
    create_repair_registry,
    register_code_variant,
    set_variant_ref,
)


FIXTURE_XML = """<?xml version="1.0"?>
<Weakness_Catalog Version="4.20" xmlns="http://cwe.mitre.org/cwe-7">
  <Weaknesses>
    <Weakness ID="1" Name="Allowed Node" Abstraction="Base" Status="Draft">
      <Description>Semantic description.</Description>
      <Extended_Description>Extended semantic text.</Extended_Description>
      <Alternate_Terms><Alternate_Term><Term>Lexical alias</Term><Description>Alias semantic description.</Description></Alternate_Term></Alternate_Terms>
      <Functional_Areas><Functional_Area>Memory Management</Functional_Area></Functional_Areas>
      <Affected_Resources><Affected_Resource>Memory</Affected_Resource></Affected_Resources>
      <Mapping_Notes><Usage>Allowed</Usage></Mapping_Notes>
      <Related_Weaknesses><Related_Weakness Nature="ChildOf" CWE_ID="2" View_ID="1000"/></Related_Weaknesses>
    </Weakness>
    <Weakness ID="2" Name="Discouraged Node" Abstraction="Class" Status="Draft">
      <Description>Not a label.</Description><Mapping_Notes><Usage>Discouraged</Usage></Mapping_Notes>
    </Weakness>
    <Weakness ID="3" Name="Deprecated Node" Abstraction="Base" Status="Deprecated">
      <Description>Old.</Description><Mapping_Notes><Usage>Allowed</Usage></Mapping_Notes>
    </Weakness>
  </Weaknesses>
  <Categories><Category ID="10" Name="Category" Status="Draft"><Summary>Category summary.</Summary></Category></Categories>
  <Views><View ID="1000" Name="Research Concepts" Type="Graph" Status="Draft"/></Views>
</Weakness_Catalog>
"""


class CweCatalogTests(unittest.TestCase):
    def test_embedding_instruction_formats_only_the_query_side(self) -> None:
        self.assertEqual(
            _format_embedding_query(
                instruction="Retrieve CWE weakness definitions.",
                query="Unchecked write past a fixed buffer.",
            ),
            "Instruct: Retrieve CWE weakness definitions.\n"
            "Query: Unchecked write past a fixed buffer.",
        )
        with self.assertRaisesRegex(ValueError, "must be one line"):
            _format_embedding_query(
                instruction="Retrieve CWE\nweakness definitions.",
                query="Unchecked write.",
            )

    def test_catalog_filters_and_separates_text_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            xml_path = Path(temp) / "fixture.xml"
            xml_path.write_text(FIXTURE_XML, encoding="utf-8")
            documents, metadata, graph, _ = _parse_catalog(xml_path)

        self.assertEqual([item.cwe_id for item in documents], ["CWE-1"])
        self.assertIn("Lexical alias", documents[0].lexical_text)
        self.assertNotIn("Alias semantic description", documents[0].lexical_text)
        self.assertIn("Alias semantic description", documents[0].semantic_text)
        self.assertFalse(metadata["nodes"]["CWE-2"]["usable_for_label"])
        self.assertFalse(metadata["nodes"]["CWE-3"]["usable_for_label"])
        self.assertFalse(metadata["nodes"]["CWE-10"]["usable_for_label"])
        self.assertEqual(graph["CWE-1"]["parents"], ["CWE-2"])

    def test_graph_expansion_filters_unusable_nodes(self) -> None:
        ranking, _ = expand_graph(
            [("CWE-1", 1.0)],
            graph={"CWE-1": {"parents": ["CWE-2"], "children": ["CWE-3"]}},
            usable_ids={"CWE-1", "CWE-3"},
            source_k=1,
        )
        self.assertEqual([item[0] for item in ranking], ["CWE-1", "CWE-3"])

    def test_index_check_rejects_unusable_document(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            document = CweDocument("CWE-2", "Bad", "Bad", "Bad")
            (root / TEXT_FILENAME).write_text(json.dumps(document.to_dict()) + "\n")
            (root / META_FILENAME).write_text(json.dumps({"nodes": {"CWE-2": {"usable_for_label": False}}}))
            (root / GRAPH_FILENAME).write_text(json.dumps({"CWE-2": {"parents": [], "children": []}}))
            (root / SUMMARY_FILENAME).write_text("{}")
            _write_bm25([document], root)
            np.savez_compressed(root / EMBEDDING_FILENAME, ids=np.array(["CWE-2"]), vectors=np.ones((1, 2)))
            with self.assertRaisesRegex(ValueError, "Unusable CWE"):
                check_cwe_index(root)

    def test_bm25_does_not_fill_top_k_with_zero_score_documents(self) -> None:
        index = Bm25Index(
            {
                "ids": ["CWE-1", "CWE-2"],
                "documents": [["buffer"], ["recursion"]],
                "idf": {"buffer": 1.0, "recursion": 1.0},
                "average_document_length": 1.0,
                "k1": 1.5,
                "b": 0.75,
            }
        )
        self.assertEqual(index.search("buffer", top_k=10), [("CWE-1", 1.0)])
        self.assertEqual(
            index.search("buffer buffer", top_k=10),
            index.search("buffer", top_k=10),
        )

    def test_query_builder_uses_registry_primary_evidence_after_minor_localizer(self) -> None:
        state = {
            "repair_state": {
                "final_summary": {
                    "issues": [
                        {
                            "issue_id": "VULN-001",
                            "primary_lines": [19, 22],
                            "supporting_lines": [15],
                            "reason_summary": (
                                "The annotation code still permits a DNS compression "
                                "pointer to recurse without progress."
                            ),
                            "fix_reason_summary": (
                                "The repair rejects non-progress pointer targets."
                            ),
                            "keywords": [
                                "self-referential pointer",
                                "uncontrolled recursion",
                                "stack exhaustion",
                            ],
                        }
                    ]
                },
                "issues_by_id": {
                    "VULN-001": {
                        "kind": "primary",
                        "initial_localization": {
                            "issue_id": "VULN-001",
                            "summary": "Self-referential DNS pointer recursion.",
                            "line_roles": [
                                {
                                    "line": 13,
                                    "role": "root_cause",
                                    "reason": "The strict greater-than check allows equality.",
                                },
                                {
                                    "line": 16,
                                    "role": "sink",
                                    "reason": "The recursive call can re-enter without progress.",
                                },
                            ],
                            "repair_goal": "Reject non-progress pointer targets.",
                            "code_variant_id": "original_code",
                        },
                        "localizations_by_variant": {
                            "minor_patch_round_2": {
                                "issue_id": "VULN-001",
                                "summary": "Self-referential DNS pointer recursion.",
                                "line_roles": [
                                    {
                                        "line": 19,
                                        "role": "root_cause",
                                        "reason": "The mapped guard still preserves the primary issue.",
                                    },
                                    {
                                        "line": 22,
                                        "role": "sink",
                                        "reason": "The mapped recursive call remains the sink.",
                                    },
                                ],
                                "repair_goal": "Reject non-progress pointer targets.",
                                "code_variant_id": "minor_patch_round_2",
                                "mapped_from_variant_id": "original_code",
                            }
                        },
                        "mapped_localization_variant_id": "minor_patch_round_2",
                    },
                    "VULN-002": {
                        "kind": "minor",
                        "initial_localization": {
                            "issue_id": "VULN-002",
                            "summary": "Reader bounds are checked too late.",
                            "line_roles": [
                                {
                                    "line": 11,
                                    "role": "root_cause",
                                    "reason": "The reader is dereferenced before bounds checks.",
                                }
                            ],
                            "repair_goal": "Check reader before dereference.",
                            "code_variant_id": "original_code",
                        },
                    },
                },
            },
            "agent_runs": [
                {
                    "agent_role": "line_localizer",
                    "structured_response": {
                        "issues": [
                            {
                                "issue_id": "VULN-002",
                                "summary": "Reader bounds are checked too late.",
                                "line_roles": [
                                    {
                                        "line": 11,
                                        "role": "root_cause",
                                        "reason": "Latest localization is a minor issue.",
                                    }
                                ],
                            }
                        ]
                    },
                }
            ],
        }

        queries = build_retrieval_queries_from_state(
            state,
            max_issues_per_sample=8,
        )

        self.assertEqual(len(queries), 1)
        self.assertEqual(queries[0].issue_id, "VULN-001")
        self.assertIn("Self-referential DNS pointer recursion.", queries[0].lexical_query)
        self.assertIn("uncontrolled recursion", queries[0].lexical_query)
        self.assertIn("strict greater-than", queries[0].semantic_query)
        self.assertIn("mapped recursive call", queries[0].semantic_query)
        self.assertNotIn("repair rejects", queries[0].semantic_query)
        self.assertEqual(
            queries[0].evidence["initial_localization"]["issue_id"],
            "VULN-001",
        )
        self.assertEqual(
            queries[0].evidence["mapped_localization"]["code_variant_id"],
            "minor_patch_round_2",
        )
        self.assertEqual(
            queries[0].evidence["repair_issue"]["issue_id"],
            "VULN-001",
        )

    def test_query_builder_rejects_minor_issue_in_final_summary(self) -> None:
        state = {
            "repair_state": {
                "final_summary": {
                    "issues": [
                        {
                            "issue_id": "VULN-002",
                            "primary_lines": [11],
                            "supporting_lines": [],
                            "reason_summary": "Minor repair-only issue.",
                            "fix_reason_summary": "The repair removes the minor issue.",
                            "keywords": [
                                "reader bounds",
                                "unchecked dereference",
                                "out-of-bounds access",
                            ],
                        }
                    ]
                },
                "issues_by_id": {
                    "VULN-002": {
                        "kind": "minor",
                        "initial_localization": {
                            "issue_id": "VULN-002",
                            "summary": "Reader bounds are checked too late.",
                            "line_roles": [
                                {
                                    "line": 11,
                                    "role": "root_cause",
                                    "reason": "The reader is dereferenced before bounds checks.",
                                }
                            ],
                            "repair_goal": "Check reader before dereference.",
                            "code_variant_id": "original_code",
                        },
                    }
                },
            }
        }

        with self.assertRaisesRegex(ValueError, "non-primary issue VULN-002"):
            build_retrieval_queries_from_state(state, max_issues_per_sample=8)

    def test_traversal_build_and_check_use_all_weaknesses(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            xml_path = root / "fixture.xml"
            output_dir = root / "traversal"
            xml_path.write_text(FIXTURE_XML, encoding="utf-8")

            summary = build_traversal_artifacts(
                xml_path=xml_path,
                output_dir=output_dir,
            )
            report = check_traversal_artifacts(output_dir)
            index = json.loads(
                (output_dir / TRAVERSAL_INDEX_FILENAME).read_text(encoding="utf-8")
            )
            graph = CweGraph.load(
                output_dir,
                view_id="1000",
                expected_version="4.20",
            )
            with self.assertRaisesRegex(ValueError, "version mismatch"):
                CweGraph.load(
                    output_dir,
                    view_id="1000",
                    expected_version="unexpected-version",
                )

        self.assertEqual(summary["cwe_version"], "4.20")
        self.assertEqual(report["weaknesses"], 3)
        self.assertEqual(report["categories"], 1)
        self.assertEqual(report["index_entries"], 4)
        self.assertEqual(report["edges"], 1)
        self.assertEqual(len(graph.nodes), 3)
        self.assertEqual(set(index), {"CWE-1", "CWE-2", "CWE-3", "CWE-10"})


class CweRetrievalValidatorContractTests(unittest.TestCase):
    def runtime(self) -> CweRetrievalRuntime:
        runtime = object.__new__(CweRetrievalRuntime)
        runtime.retrieval = {
            "validator": {
                "top_k": 2,
                "max_rejected_alternatives": 3,
                "prompt_path": str(resource_path("prompts/annotate/cwe_candidate_validator.md")),
            }
        }
        runtime.meta = {
            "nodes": {
                "CWE-1": {
                    "name": "Parent weakness",
                    "abstraction": "Class",
                    "status": "Stable",
                    "mapping_usage": "Allowed",
                },
                "CWE-2": {
                    "name": "Specific weakness",
                    "abstraction": "Base",
                    "status": "Draft",
                    "mapping_usage": "Allowed-with-Review",
                },
                "CWE-3": {
                    "name": "Alternative weakness",
                    "abstraction": "Base",
                    "status": "Draft",
                    "mapping_usage": "Allowed",
                },
            }
        }
        runtime.graph = {
            "CWE-1": {"parents": [], "children": ["CWE-2"]},
            "CWE-2": {"parents": ["CWE-1"], "children": []},
            "CWE-3": {"parents": [], "children": []},
        }
        return runtime

    @staticmethod
    def traces() -> list[dict]:
        def candidate(cwe_id: str, rank: int, name: str) -> dict:
            return {
                "cwe_id": cwe_id,
                "name": name,
                "semantic_text": f"{name} definition for {cwe_id}.",
                "ranks": {"rerank": rank},
            }

        return [
            {
                "issue_id": "VULN-001",
                "lexical_query": "CWE-1 summary for an unchecked boundary.",
                "semantic_query": "The unchecked boundary permits an unsafe operation.",
                "evidence": {
                    "localized_issue": {
                        "summary": "Unchecked boundary operation."
                    }
                },
                "candidates": [
                    candidate("CWE-2", 1, "Specific weakness"),
                    candidate("CWE-1", 2, "Parent weakness"),
                ],
            },
            {
                "issue_id": "VULN-002",
                "lexical_query": "Second issue summary.",
                "semantic_query": "A different direct mechanism.",
                "evidence": {
                    "localized_issue": {"summary": "Second issue summary."}
                },
                "candidates": [
                    candidate("CWE-3", 1, "Alternative weakness"),
                ],
            },
        ]

    def test_retrieval_and_traversal_prompts_are_isolated(self) -> None:
        retrieval_prompt = prompts.CWE_RETRIEVAL_CANDIDATE_VALIDATOR_PROMPT
        traversal_prompt = prompts.CWE_TRAVERSAL_CLASSIFIER_SYSTEM
        for term in (
            "list_active_roots",
            "expand_node",
            "preview_candidate_paths",
            "{{issue_report}}",
        ):
            self.assertNotIn(term, retrieval_prompt)
        self.assertIn("{{code}}", retrieval_prompt)
        self.assertNotIn("{{annotation_variant_id}}", retrieval_prompt)
        self.assertIn("{{candidate_batch}}", retrieval_prompt)
        for term in ("issue_decisions", "selected_token", "rejected_candidates"):
            self.assertIn(term, retrieval_prompt)
        self.assertIn("list_active_roots", traversal_prompt)
        self.assertIn("{{code}}", traversal_prompt)
        self.assertNotIn("selected_token", traversal_prompt)

        evidence = {
            "label": True,
            "numbered_code_text": "1: int f(void) { return 0; }",
        }
        retrieval_contexts = build_vul_annotation_contexts(
            evidence,
            cwe_method="retrieval",
            cwe_retrieval_prompt_path=(
                resource_path("prompts/annotate/cwe_candidate_validator.md")
            ),
        )
        traversal_contexts = build_vul_annotation_contexts(
            evidence,
            cwe_method="traversal",
            cwe_retrieval_prompt_path=None,
        )
        self.assertEqual(
            retrieval_contexts["cwe_candidate_validator"]["system_prompt"],
            prompts.ANNOTATION_AGENT_SYSTEM,
        )
        self.assertEqual(
            retrieval_contexts["cwe_candidate_validator"]["role_prompt"],
            retrieval_prompt,
        )
        self.assertTrue(
            retrieval_contexts["cwe_candidate_validator"]["runtime_managed"]
        )
        self.assertEqual(retrieval_contexts["cwe_candidate_validator"]["payload"], {})
        self.assertEqual(
            traversal_contexts["cwe_candidate_validator"]["role_prompt"],
            traversal_prompt,
        )

    def test_prompt_payload_uses_issue_local_tokens_and_hides_cwe_ids(self) -> None:
        runtime = self.runtime()
        traces = self.traces()
        payload = runtime._validator_prompt_payload(
            issue_traces=traces,
        )

        self.assertEqual(
            [item["token"] for item in payload["issues"][0]["candidates"]],
            ["I01-C01", "I01-C02"],
        )
        self.assertEqual(
            [item["token"] for item in payload["issues"][1]["candidates"]],
            ["I02-C01"],
        )
        self.assertNotRegex(json.dumps(payload), r"\bCWE-\d+\b")
        self.assertNotIn("sample_id", payload)
        self.assertEqual(
            payload["issues"][0]["summary"], "Unchecked boundary operation."
        )
        self.assertIn("causal_evidence", payload["issues"][0])
        self.assertNotIn("causal_and_repair_evidence", payload["issues"][0])
        self.assertEqual(traces[0]["candidate_tokens"]["I01-C01"], "CWE-2")
        self.assertEqual(
            payload["issues"][0]["candidates"][0]["mapping_notes"],
            "Allowed-with-Review requires explicit mechanism evidence.",
        )

    def test_validator_user_prompt_uses_minor_fixed_annotation_variant(self) -> None:
        runtime = self.runtime()
        registry = create_repair_registry(
            "int primary_vuln(void) { return minor_bug(); }",
            max_rounds=4,
        )
        register_code_variant(
            registry,
            variant_id="minor_patch_round_2",
            code="int primary_vuln(void) { return minor_fixed(); }",
            parent_variant_ids=["original_code"],
            origin="patch_generator",
        )
        register_code_variant(
            registry,
            variant_id="merged_fixed_round_2",
            code="int primary_fixed(void) { return minor_fixed(); }",
            parent_variant_ids=["minor_patch_round_2"],
            origin="repair_reviewer.merge_regions",
        )
        set_variant_ref(registry, "annotation", "minor_patch_round_2")
        set_variant_ref(registry, "all_fixed", "merged_fixed_round_2")
        candidate_batch = {
            "sample_id": "sample-1",
            "issues": [
                {
                    "issue_id": "VULN-001",
                    "summary": "Primary issue remains visible.",
                    "causal_evidence": "Direct mechanism evidence.",
                    "candidates": [{"token": "I01-C01", "name": "Boundary issue"}],
                }
            ],
        }

        user_content = runtime._validator_user_content(
            state={"repair_state": registry},
            candidate_batch=candidate_batch,
        )

        self.assertNotIn("Source variant", user_content)
        self.assertNotIn("minor_patch_round_2", user_content)
        self.assertNotIn('"sample_id"', user_content)
        self.assertIn("1: int primary_vuln(void) { return minor_fixed(); }", user_content)
        self.assertNotIn("minor_bug", user_content)
        self.assertNotIn("primary_fixed", user_content)
        self.assertIn('"token": "I01-C01"', user_content)
        self.assertNotIn("{{", user_content)

    def test_validator_user_prompt_requires_annotation_variant(self) -> None:
        runtime = self.runtime()
        registry = create_repair_registry("int f(void) { return 0; }", max_rounds=4)
        set_variant_ref(registry, "annotation", None)

        with self.assertRaisesRegex(ValueError, "variant_refs.annotation"):
            runtime._validator_user_content(
                state={"repair_state": registry},
                candidate_batch={"sample_id": "sample-1", "issues": []},
            )

    def test_internal_schema_rejects_contract_violations(self) -> None:
        with self.assertRaises(ValidationError):
            CandidateValidationBatchDecision(
                issue_decisions=[
                    {
                        "issue_id": "VULN-001",
                        "decision": "select",
                        "selected_token": "I01-C01",
                        "confidence": "low",
                        "reason": "Direct match.",
                    }
                ]
            )
        with self.assertRaises(ValidationError):
            CandidateValidationBatchDecision(
                issue_decisions=[
                    {
                        "issue_id": "VULN-001",
                        "decision": "need_review",
                        "selected_token": None,
                        "confidence": "medium",
                        "reason": "Ambiguous.",
                    }
                ]
            )
        with self.assertRaises(ValidationError):
            CandidateValidationBatchDecision(
                issue_decisions=[
                    {
                        "issue_id": "VULN-001",
                        "decision": "select",
                        "selected_token": "I01-C01",
                        "confidence": "high",
                        "reason": "This is CWE-787.",
                    }
                ]
            )

    def test_validator_output_is_verified_and_mapped_in_issue_order(self) -> None:
        runtime = self.runtime()
        traces = self.traces()
        runtime._validator_prompt_payload(
            issue_traces=traces,
        )
        validation = {
            "issue_decisions": [
                {
                    "issue_id": "VULN-001",
                    "decision": "select",
                    "selected_token": "I01-C01",
                    "confidence": "high",
                    "reason": "The specific boundary mechanism is explicit.",
                    "rejected_candidates": [
                        {
                            "token": "I01-C02",
                            "reason": "The parent is less specific.",
                        }
                    ],
                },
                {
                    "issue_id": "VULN-002",
                    "decision": "select",
                    "selected_token": "I02-C01",
                    "confidence": "medium",
                    "reason": "The candidate directly matches the second mechanism.",
                    "rejected_candidates": [],
                },
            ]
        }
        runtime._verify_validator_output(
            issue_traces=traces,
            response=validation,
        )
        result = runtime._classification_from_validation(
            queries=[
                RetrievalIssueQuery("VULN-001", "one", "one", {}),
                RetrievalIssueQuery("VULN-002", "two", "two", {}),
            ],
            issue_traces=traces,
            validation=validation,
        )

        self.assertEqual(result["decision"], "stop")
        self.assertEqual(result["gate_status"], "pass")
        self.assertEqual(result["confidence"], "medium")
        self.assertEqual(
            [item["issue_id"] for item in result["issue_cwes"]],
            ["VULN-001", "VULN-002"],
        )
        self.assertEqual(result["issue_cwes"][0]["cwe_id"], "CWE-2")
        self.assertEqual(
            result["issue_cwes"][0]["rejected_alternatives"][0]["cwe_id"],
            "CWE-1",
        )

        reversed_validation = {
            "issue_decisions": list(reversed(validation["issue_decisions"]))
        }
        with self.assertRaisesRegex(ValueError, "issue order mismatch"):
            runtime._verify_validator_output(
                issue_traces=traces,
                response=reversed_validation,
            )

        invalid = json.loads(json.dumps(validation))
        invalid["issue_decisions"][1]["selected_token"] = "I01-C01"
        with self.assertRaisesRegex(ValueError, "unknown token"):
            runtime._verify_validator_output(
                issue_traces=traces,
                response=invalid,
            )

    def test_any_need_review_holds_the_retrieval_gate(self) -> None:
        runtime = self.runtime()
        traces = self.traces()
        runtime._validator_prompt_payload(
            issue_traces=traces,
        )
        validation = {
            "issue_decisions": [
                {
                    "issue_id": "VULN-001",
                    "decision": "select",
                    "selected_token": "I01-C01",
                    "confidence": "high",
                    "reason": "Direct match.",
                    "rejected_candidates": [],
                },
                {
                    "issue_id": "VULN-002",
                    "decision": "need_review",
                    "selected_token": None,
                    "confidence": "low",
                    "reason": "The supplied candidates remain ambiguous.",
                    "rejected_candidates": [],
                },
            ]
        }
        result = runtime._classification_from_validation(
            queries=[
                RetrievalIssueQuery("VULN-001", "one", "one", {}),
                RetrievalIssueQuery("VULN-002", "two", "two", {}),
            ],
            issue_traces=traces,
            validation=validation,
        )
        self.assertEqual(result["decision"], "need_review")
        self.assertEqual(result["gate_status"], "need_review")
        self.assertEqual(result["confidence"], "low")


class CweRetrievalFailureArtifactTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_validator_persists_physical_transport_attempt(self) -> None:
        runtime = object.__new__(CweRetrievalRuntime)
        runtime.capture_model_io = True
        runtime.validator_semaphore = None
        runtime.artifacts_dir = Path("fake-cwe-artifacts")
        runtime._validator_prompt_payload = lambda **_kwargs: {"issues": []}
        runtime._validator_user_content = lambda **_kwargs: "rendered prompt"
        runtime._verify_validator_output = lambda **_kwargs: None
        profile = SimpleNamespace(
            api_profile="fake-api",
            name="fake-profile",
            model="fake-model",
            structured_output=SimpleNamespace(strategy="prompt_json"),
        )
        runtime.providers = SimpleNamespace(profile_for_role=lambda _role: profile)
        captured_runs: list[dict] = []
        runtime.agent_run_observer = captured_runs.append

        request_started = asyncio.Event()
        never_finishes = asyncio.Event()

        async def handler(_request: httpx.Request) -> httpx.Response:
            request_started.set()
            await never_finishes.wait()
            return httpx.Response(200)

        client = instrument_async_httpx_client(
            httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )

        class CancelledValidator:
            async def ainvoke(self, *_args, **_kwargs):
                await client.get("https://example.invalid/v1/chat/completions")

        async def validator():
            return CancelledValidator()

        runtime._validator = validator
        state = {
            "sample_id": "sample-1",
            "route": "vul_annotation",
            "workflow_mode": "vulnerability_review",
            "cwe_retrieval_started_at": "2026-07-16T00:00:00+00:00",
            "cwe_retrieval_started_monotonic": 0.0,
            "cwe_retrieval_metrics": [],
        }
        issue_traces = [
            {"issue_id": "VULN-001", "candidate_tokens": {"I01-C01": "CWE-1"}}
        ]

        task = asyncio.create_task(
            runtime._invoke_validator(state=state, issue_traces=issue_traces)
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

    async def test_validator_uses_shared_system_and_keeps_role_prompt_for_user(self) -> None:
        runtime = object.__new__(CweRetrievalRuntime)
        runtime._validator_lock = asyncio.Lock()
        runtime._validator_agent = None
        runtime.retrieval = {
            "validator": {
                "prompt_path": str(resource_path("prompts/annotate/cwe_candidate_validator.md"))
            }
        }
        runtime.providers = SimpleNamespace(
            profile_for_role=lambda _role: SimpleNamespace(
                structured_output=SimpleNamespace(
                    strategy="prompt_json",
                    max_attempts=3,
                )
            ),
            build_for_role=lambda _role, **_kwargs: object(),
        )

        validator = await runtime._validator()

        self.assertEqual(validator.system_prompt, prompts.ANNOTATION_AGENT_SYSTEM)
        self.assertNotIn("cwe_candidate_validator", validator.system_prompt)
        self.assertIn("cwe_candidate_validator", runtime._validator_role_prompt())

    async def test_direct_validator_uses_raw_provider_token_usage(self) -> None:
        runtime = object.__new__(CweRetrievalRuntime)
        runtime.capture_model_io = False
        runtime.validator_semaphore = None
        runtime._validator_prompt_payload = lambda **_kwargs: {"issues": []}
        runtime._validator_user_content = lambda **_kwargs: "rendered prompt"
        runtime._verify_validator_output = lambda **_kwargs: None

        class DirectValidator:
            async def ainvoke(self, *_args, **_kwargs):
                response = {
                    "usage": {
                        "prompt_tokens": 11,
                        "completion_tokens": 7,
                        "total_tokens": 18,
                    }
                }
                return {
                    "structured_response": {"issue_decisions": []},
                    "raw_provider_response": response,
                    "raw_provider_responses": [response],
                }

        async def validator():
            return DirectValidator()

        runtime._validator = validator
        execution = await runtime._invoke_validator(
            state={"sample_id": "sample-1"},
            issue_traces=[],
        )

        self.assertEqual(
            execution["token_usage"],
            {
                "status": "available",
                "model_calls": 1,
                "usage_available_calls": 1,
                "usage_missing_calls": 0,
                "input_tokens": 11,
                "output_tokens": 7,
                "total_tokens": 18,
            },
        )
        self.assertEqual(
            execution["raw_result"],
            {
                "transport_metrics": {
                    "logical_requests": 0,
                    "physical_attempts": 0,
                    "transport_retries": 0,
                    "failed_attempts": 0,
                    "retry_wait_ms": 0,
                }
            },
        )

    async def test_validator_failure_preserves_issue_trace_and_raw_model_io(self) -> None:
        runtime = object.__new__(CweRetrievalRuntime)
        runtime.capture_model_io = True
        runtime.providers = SimpleNamespace(
            profile_for_role=lambda _role: SimpleNamespace(
                api_profile="fake-api",
                name="fake-profile",
                model="fake-model",
            )
        )
        runtime.artifacts_dir = Path("fake-cwe-artifacts")

        issue_traces = [{"issue_id": "VULN-001", "candidate_tokens": {"I01-C01": "CWE-1"}}]
        raw_model_io = [{"input_messages": [[{"type": "human", "content": "request"}]]}]
        token_usage = {
            "status": "unavailable",
            "model_calls": 1,
            "usage_available_calls": 0,
            "usage_missing_calls": 1,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
        }

        async def fail(_state: dict) -> tuple[dict, dict]:
            raise CweValidatorInvocationError(
                ValueError("validator failed"),
                issue_traces=issue_traces,
                raw_result={"raw_model_io": raw_model_io},
                token_usage=token_usage,
                queue_wait_ms=2.0,
                provider_ms=3.0,
            )

        runtime._stage_cwe_candidate_validator = fail
        update = await runtime.run_stage(
            {
                "sample_id": "sample-1",
                "route": "vul_annotation",
                "workflow_mode": "full",
                "cwe_retrieval_metrics": [],
            },
            "cwe_candidate_validator",
        )

        run = update["agent_runs"][0]
        self.assertEqual(run["error"]["error_type"], "ValueError")
        self.assertEqual(run["cwe_tool_trace"]["issue_traces"], issue_traces)
        self.assertEqual(run["raw_model_io"], raw_model_io)
        self.assertEqual(update["cwe_retrieval_metrics"][0]["request_count"], 1)

    async def test_validator_failure_omits_raw_model_io_without_capture(self) -> None:
        runtime = object.__new__(CweRetrievalRuntime)
        runtime.capture_model_io = False
        runtime.providers = SimpleNamespace(
            profile_for_role=lambda _role: SimpleNamespace(
                api_profile="fake-api",
                name="fake-profile",
                model="fake-model",
            )
        )
        runtime.artifacts_dir = Path("fake-cwe-artifacts")
        raw_model_io = [{"input_messages": [[{"type": "human", "content": "request"}]]}]
        token_usage = {
            "status": "unavailable",
            "model_calls": 1,
            "usage_available_calls": 0,
            "usage_missing_calls": 1,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
        }

        async def fail(_state: dict) -> tuple[dict, dict]:
            raise CweValidatorInvocationError(
                ValueError("validator failed"),
                issue_traces=[],
                raw_result={"raw_model_io": raw_model_io},
                token_usage=token_usage,
                queue_wait_ms=2.0,
                provider_ms=3.0,
            )

        runtime._stage_cwe_candidate_validator = fail
        update = await runtime.run_stage(
            {
                "sample_id": "sample-1",
                "route": "vul_annotation",
                "workflow_mode": "full",
                "cwe_retrieval_metrics": [],
            },
            "cwe_candidate_validator",
        )

        run = update["agent_runs"][0]
        self.assertNotIn("raw_model_io", run)
        self.assertEqual(run["token_usage"], token_usage)


class CweVllmClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_rerank_request_sends_single_line_instruction(self) -> None:
        requests: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(json.loads(request.content))
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 0, "relevance_score": 0.9},
                        {"index": 1, "relevance_score": 0.1},
                    ]
                },
            )

        client = AsyncVllmClient(
            VllmClientConfig(
                base_url="http://test",
                model="reranker",
                timeout=1,
                max_retries=0,
                retry_backoff_seconds=0,
            )
        )
        await client._client.aclose()
        client._client = httpx.AsyncClient(
            base_url="http://test",
            transport=httpx.MockTransport(handler),
        )
        try:
            scores = await client.rerank(
                instruction="Determine whether the document matches the CWE evidence.",
                query="Unchecked write.",
                documents=["Buffer overflow.", "Authentication policy."],
            )
        finally:
            await client.aclose()

        self.assertEqual(scores, [0.9, 0.1])
        self.assertEqual(
            requests[0]["instruction"],
            "Determine whether the document matches the CWE evidence.",
        )
        self.assertNotIn("\n", requests[0]["instruction"])


if __name__ == "__main__":
    unittest.main()
