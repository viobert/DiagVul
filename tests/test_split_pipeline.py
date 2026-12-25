from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from datasets import Dataset, DatasetDict

from diagvul.cli import build_parser
from diagvul.split.pipeline import (
    SPLITS,
    AtomicComponent,
    ConstraintEdge,
    LineageIndex,
    SampleMeta,
    _build_assignments,
    _build_atomic_components,
    _cwe_quotas,
    _exact_ratio_counts,
    _load_fixed_code_exact_edges,
    _load_type3_near_clone_edges,
    _transport_counts,
)


def _meta(
    sample_id: int,
    *,
    label: bool,
    issue_class: str,
    cwe_id: str = "",
    risk_surface: str = "",
) -> SampleMeta:
    return SampleMeta(
        sample_id=sample_id,
        source_id=f"Synthetic/records.jsonl#{sample_id}",
        source="Synthetic",
        project="synthetic-project",
        project_key="synthetic-project",
        label=label,
        issue_class=issue_class,
        cwe_id=cwe_id,
        risk_surface=risk_surface,
    )


class RatioTests(unittest.TestCase):
    def test_release_counts_use_exact_80_10_10_largest_remainder(self) -> None:
        self.assertEqual(
            _exact_ratio_counts(139_185),
            {"train": 111_348, "valid": 13_918, "test": 13_919},
        )
        self.assertEqual(
            _exact_ratio_counts(14_485),
            {"train": 11_588, "valid": 1_448, "test": 1_449},
        )
        self.assertEqual(
            _exact_ratio_counts(124_700),
            {"train": 99_760, "valid": 12_470, "test": 12_470},
        )

    def test_ratio_counts_reject_negative_total(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-negative"):
            _exact_ratio_counts(-1)


class TransportationTests(unittest.TestCase):
    def test_transport_counts_closes_feasible_margins_and_capacities(self) -> None:
        result = _transport_counts(
            row_counts={"a": 2, "b": 1},
            column_counts={"train": 2, "valid": 1, "test": 0},
            capacities={
                "a": {"train": 1, "valid": 1, "test": 0},
                "b": {"train": 1, "valid": 0, "test": 0},
            },
            row_order=["a", "b"],
        )

        self.assertEqual(result["a"], {"train": 1, "valid": 1, "test": 0})
        self.assertEqual(result["b"], {"train": 1, "valid": 0, "test": 0})
        for split in SPLITS:
            self.assertEqual(
                sum(result[row][split] for row in result),
                {"train": 2, "valid": 1, "test": 0}[split],
            )

    def test_transport_counts_rejects_infeasible_capacities(self) -> None:
        with self.assertRaisesRegex(ValueError, "Infeasible transportation constraints"):
            _transport_counts(
                row_counts={"a": 2, "b": 1},
                column_counts={"train": 1, "valid": 2, "test": 0},
                capacities={
                    "a": {"train": 1, "valid": 1, "test": 0},
                    "b": {"train": 1, "valid": 0, "test": 0},
                },
            )


class CweQuotaTests(unittest.TestCase):
    def test_coverage_first_quota_keeps_train_and_balances_rare_cwes(self) -> None:
        counts = {
            "CWE-1": 1,
            "CWE-2": 2,
            "CWE-3": 2,
            "CWE-4": 3,
        }
        totals = {"train": 4, "valid": 2, "test": 2}
        quotas = _cwe_quotas(counts, totals, seed=20260807)

        self.assertEqual(quotas["CWE-1"], {"train": 1, "valid": 0, "test": 0})
        for cwe in ("CWE-2", "CWE-3"):
            self.assertEqual(quotas[cwe]["train"], 1)
            self.assertEqual(quotas[cwe]["valid"] + quotas[cwe]["test"], 1)
        self.assertEqual(
            {
                split
                for cwe in ("CWE-2", "CWE-3")
                for split in ("valid", "test")
                if quotas[cwe][split]
            },
            {"valid", "test"},
        )
        self.assertEqual(quotas["CWE-4"], {"train": 1, "valid": 1, "test": 1})
        for split in SPLITS:
            self.assertEqual(sum(quotas[cwe][split] for cwe in counts), totals[split])

    def test_fixed_train_minimum_can_exhaust_rare_cwe(self) -> None:
        quotas = _cwe_quotas(
            {"CWE-10": 2, "CWE-20": 3},
            {"train": 3, "valid": 1, "test": 1},
            seed=7,
            minimum={
                "CWE-10": {"train": 2, "valid": 0, "test": 0},
            },
        )

        self.assertEqual(quotas["CWE-10"], {"train": 2, "valid": 0, "test": 0})
        self.assertEqual(quotas["CWE-20"], {"train": 1, "valid": 1, "test": 1})


class AtomicComponentTests(unittest.TestCase):
    def test_edges_are_merged_into_transitive_atomic_components(self) -> None:
        metadata = {
            sample_id: _meta(
                sample_id,
                label=sample_id % 2 == 1,
                issue_class="single" if sample_id % 2 == 1 else "nonvul",
                cwe_id="CWE-79" if sample_id % 2 == 1 else "",
                risk_surface="memory_bounds" if sample_id % 2 == 0 else "",
            )
            for sample_id in range(1, 6)
        }
        edges = [
            ConstraintEdge("edge-1", "explicit_pair", 1, 2),
            ConstraintEdge("edge-2", "near_clone", 2, 3),
            ConstraintEdge("edge-3", "explicit_pair", 4, 5),
        ]

        components = _build_atomic_components(edges, metadata)
        by_ids = {component.sample_ids: component for component in components}

        self.assertEqual(set(by_ids), {(1, 2, 3), (4, 5)})
        self.assertEqual(by_ids[(1, 2, 3)].edge_ids, ("edge-1", "edge-2"))
        self.assertEqual(
            by_ids[(1, 2, 3)].constraint_types,
            ("explicit_pair", "near_clone"),
        )

    def test_fixed_code_exact_groups_are_atomic_without_quadratic_edges(self) -> None:
        dataset = DatasetDict(
            {
                "vul": Dataset.from_dict(
                    {
                        "id": [1, 2, 3, 4],
                        "fixed_code": [
                            "int safe(void) { return 0; }",
                            "int safe(void) { return 0; }",
                            "different",
                            "   \n",
                        ],
                    }
                ),
                "nonvul": Dataset.from_dict(
                    {
                        "id": [10, 11],
                        "code": ["int safe(void) { return 0; }", "int safe(void) { return 0; }"],
                    }
                ),
            }
        )

        edges, diagnostics = _load_fixed_code_exact_edges(dataset)
        metadata = {
            **{value: _meta(value, label=True, issue_class="single", cwe_id="CWE-1") for value in (1, 2, 3, 4)},
            **{value: _meta(value, label=False, issue_class="nonvul", risk_surface="other") for value in (10, 11)},
        }
        components = _build_atomic_components(edges, metadata)

        self.assertEqual(diagnostics["raw_pair_relationships"], 4)
        self.assertEqual(diagnostics["unique_release_edges"], 3)
        self.assertEqual(diagnostics["blank_fixed_code_rows"], 1)
        self.assertEqual(len(edges), 3)
        self.assertIn((1, 2, 10, 11), {item.sample_ids for item in components})

    def test_type3_lineage_recovers_edges_and_prefers_direct_evidence(self) -> None:
        metadata = {
            1: _meta(1, label=True, issue_class="single", cwe_id="CWE-1"),
            2: _meta(2, label=False, issue_class="nonvul", risk_surface="other"),
            3: _meta(3, label=True, issue_class="single", cwe_id="CWE-2"),
            4: _meta(4, label=False, issue_class="nonvul", risk_surface="other"),
        }
        metadata[1] = SampleMeta(**{**metadata[1].__dict__, "source_id": "S/keep-a"})
        metadata[2] = SampleMeta(**{**metadata[2].__dict__, "source_id": "S/keep-b"})
        metadata[3] = SampleMeta(**{**metadata[3].__dict__, "source_id": "S/keep-c"})
        metadata[4] = SampleMeta(**{**metadata[4].__dict__, "source_id": "S/keep-d"})
        lineage = LineageIndex(
            mapping={"S/drop-a": "S/keep-a", "S/drop-c": "S/keep-c"},
            stage_by_source={"S/drop-a": "type3_same_label", "S/drop-c": "type3_same_label"},
        )
        records = [
            {
                "source_id_a": "S/keep-a",
                "source_id_b": "S/keep-b",
                "label_a": "vul",
                "label_b": "nonvul",
                "approx_minhash_jaccard": 0.96,
                "length_ratio": 0.95,
                "tier": "high_confidence",
            },
            {
                "source_id_a": "S/drop-a",
                "source_id_b": "S/keep-b",
                "label_a": "vul",
                "label_b": "nonvul",
                "approx_minhash_jaccard": 0.99,
                "length_ratio": 0.99,
                "tier": "high_confidence",
            },
            {
                "source_id_a": "S/drop-c",
                "source_id_b": "S/keep-d",
                "label_a": "vul",
                "label_b": "nonvul",
                "approx_minhash_jaccard": 0.98,
                "length_ratio": 0.97,
                "tier": "high_confidence",
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "type3.jsonl"
            path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            edges, diagnostics = _load_type3_near_clone_edges(
                path,
                metadata,
                lineage,
            )

        by_endpoints = {
            tuple(sorted((edge.left_id, edge.right_id))): edge for edge in edges
        }
        self.assertEqual(set(by_endpoints), {(1, 2), (3, 4)})
        self.assertFalse(by_endpoints[(1, 2)].lineage_representative)
        self.assertTrue(by_endpoints[(3, 4)].lineage_representative)
        self.assertEqual(diagnostics["collapsed_representative_duplicates"], 1)
        self.assertEqual(diagnostics["unique_direct_edges"], 1)
        self.assertEqual(diagnostics["unique_lineage_only_edges"], 1)


class AssignmentTests(unittest.TestCase):
    @staticmethod
    def _fixture() -> tuple[dict[int, SampleMeta], list[AtomicComponent]]:
        metadata: dict[int, SampleMeta] = {}
        for sample_id in range(1, 17):
            metadata[sample_id] = _meta(
                sample_id,
                label=True,
                issue_class="single",
                cwe_id="CWE-79",
            )
        for sample_id in range(17, 21):
            metadata[sample_id] = _meta(
                sample_id,
                label=True,
                issue_class="multi",
            )
        for sample_id in range(101, 121):
            metadata[sample_id] = _meta(
                sample_id,
                label=False,
                issue_class="nonvul",
                risk_surface="memory_bounds",
            )
        components = [
            AtomicComponent(
                component_id=f"pair-{index}",
                sample_ids=(index, 100 + index),
                edge_ids=(f"edge-{index}",),
                constraint_types=("explicit_pair",),
            )
            for index in range(1, 11)
        ]
        return metadata, components

    def test_build_assignments_is_exact_atomic_and_deterministic(self) -> None:
        metadata, components = self._fixture()

        assignments, diagnostics = _build_assignments(
            metadata,
            components,
            seed=1234,
            multi_eval_fraction=0.5,
        )
        repeated, repeated_diagnostics = _build_assignments(
            dict(reversed(list(metadata.items()))),
            list(reversed(components)),
            seed=1234,
            multi_eval_fraction=0.5,
        )

        self.assertEqual(assignments, repeated)
        self.assertEqual(diagnostics, repeated_diagnostics)
        self.assertEqual(set(assignments), set(metadata))

        total_counts = Counter(assignments.values())
        vul_counts = Counter(
            assignments[sample_id]
            for sample_id, meta in metadata.items()
            if meta.label
        )
        nonvul_counts = Counter(
            assignments[sample_id]
            for sample_id, meta in metadata.items()
            if not meta.label
        )
        multi_counts = Counter(
            assignments[sample_id]
            for sample_id, meta in metadata.items()
            if meta.issue_class == "multi"
        )
        self.assertEqual(total_counts, Counter({"train": 32, "valid": 4, "test": 4}))
        self.assertEqual(vul_counts, Counter({"train": 16, "valid": 2, "test": 2}))
        self.assertEqual(nonvul_counts, Counter({"train": 16, "valid": 2, "test": 2}))
        self.assertEqual(multi_counts, Counter({"train": 2, "valid": 1, "test": 1}))

        for component in components:
            self.assertEqual(
                len({assignments[sample_id] for sample_id in component.sample_ids}),
                1,
            )
        pair_counts = Counter(assignments[component.sample_ids[0]] for component in components)
        self.assertEqual(pair_counts, Counter({"train": 8, "valid": 1, "test": 1}))
        self.assertEqual(
            diagnostics["targets"]["simple_atomic_components"],
            {"train": 8, "valid": 1, "test": 1},
        )


class SplitCliTests(unittest.TestCase):
    def test_split_release_key_parameters_parse(self) -> None:
        args = build_parser().parse_args(
            [
                "split-release",
                "--input",
                "release-v1",
                "--output",
                "release-v1-split",
                "--secvuleval-raw",
                "raw/secvuleval",
                "--crossvul-raw",
                "raw/crossvul",
                "--type3-pairs",
                "type3.jsonl",
                "--lineage",
                "hash/dropped.jsonl",
                "--lineage",
                "type2/dropped.jsonl",
                "--seed",
                "42",
                "--multi-eval-fraction",
                "0.14",
                "--rare-project-threshold",
                "7",
                "--max-shard-size",
                "64MB",
                "--overview-output",
                "res/post_split",
            ]
        )

        self.assertEqual(args.command, "split-release")
        self.assertEqual(args.input, "release-v1")
        self.assertEqual(args.output, "release-v1-split")
        self.assertEqual(args.secvuleval_raw, "raw/secvuleval")
        self.assertEqual(args.crossvul_raw, "raw/crossvul")
        self.assertEqual(args.type3_pairs, "type3.jsonl")
        self.assertEqual(args.lineage, ["hash/dropped.jsonl", "type2/dropped.jsonl"])
        self.assertEqual(args.seed, 42)
        self.assertAlmostEqual(args.multi_eval_fraction, 0.14)
        self.assertEqual(args.rare_project_threshold, 7)
        self.assertEqual(args.max_shard_size, "64MB")
        self.assertEqual(args.overview_output, "res/post_split")


if __name__ == "__main__":
    unittest.main()
