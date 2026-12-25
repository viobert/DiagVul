from __future__ import annotations

import math
import unittest

from diagvul.modeling.eval.metrics.structured_vulnerability import (
    CweHierarchy,
    GroundTruthIssue,
    aggregate_structured_scores,
    score_line_localization,
    score_ranked_cwes,
    score_structured_sample,
)


class StructuredMetricTests(unittest.TestCase):
    def setUp(self) -> None:
        self.hierarchy = CweHierarchy(
            nodes=frozenset(
                {
                    "CWE-100",
                    "CWE-110",
                    "CWE-120",
                    "CWE-111",
                    "CWE-112",
                    "CWE-113",
                    "CWE-130",
                }
            ),
            parent_to_child=frozenset(
                {
                    ("CWE-100", "CWE-110"),
                    ("CWE-100", "CWE-120"),
                    ("CWE-110", "CWE-111"),
                    ("CWE-110", "CWE-112"),
                    ("CWE-111", "CWE-113"),
                }
            ),
        )
        self.issue = GroundTruthIssue(
            cwe_id="CWE-111",
            root_cause_lines=(10, 20),
            sink_lines=(20,),
            context_lines=(30, 40),
        )

    def test_role_mass_is_normalized_and_same_line_mass_is_added(self):
        weights = self.issue.normalized_line_weights()

        self.assertEqual(tuple(weights), (10, 20, 30, 40))
        self.assertAlmostEqual(weights[10], 0.2)
        self.assertAlmostEqual(weights[20], 0.6)
        self.assertAlmostEqual(weights[30], 0.1)
        self.assertAlmostEqual(weights[40], 0.1)
        self.assertAlmostEqual(math.fsum(weights.values()), 1.0)

    def test_only_present_roles_participate_in_normalization(self):
        root_only = GroundTruthIssue(
            cwe_id="CWE-111",
            root_cause_lines=(3, 4),
        )
        root_and_context = GroundTruthIssue(
            cwe_id="CWE-111",
            root_cause_lines=(3,),
            context_lines=(4,),
        )

        self.assertEqual(dict(root_only.normalized_line_weights()), {3: 0.5, 4: 0.5})
        weights = root_and_context.normalized_line_weights()
        self.assertAlmostEqual(weights[3], 2.0 / 3.0)
        self.assertAlmostEqual(weights[4], 1.0 / 3.0)

    def test_annotation_adapter_maps_context_and_rejects_duplicate_role_lines(self):
        issue = GroundTruthIssue.from_line_localization(
            cwe_id="CWE-111",
            annotations=(
                {"line": 7, "role": "root_cause", "reason": "root"},
                {"line": 9, "role": "context", "reason": "support"},
            ),
        )
        self.assertEqual(issue.root_cause_lines, (7,))
        self.assertEqual(issue.context_lines, (9,))

        with self.assertRaisesRegex(ValueError, "unique"):
            GroundTruthIssue.from_line_localization(
                cwe_id="CWE-111",
                annotations=(
                    {"line": 7, "role": "root_cause"},
                    {"line": 7, "role": "root_cause"},
                ),
            )

    def test_line_score_matches_hand_calculation(self):
        score = score_line_localization(self.issue, (20, 99, 30))

        self.assertEqual(score.matched_lines, (20, 30))
        self.assertAlmostEqual(score.precision, 2.0 / 3.0)
        self.assertAlmostEqual(score.recall, 0.7)
        self.assertAlmostEqual(score.f1, 28.0 / 41.0)
        self.assertEqual(score.hits_at_5, 2)
        self.assertEqual(score.hits_at_10, 2)

    def test_line_hits_use_ranked_prefix_and_empty_prediction_is_zero(self):
        issue = GroundTruthIssue(
            cwe_id="CWE-111",
            root_cause_lines=tuple(range(1, 13)),
        )
        ranked = score_line_localization(
            issue,
            (1, 20, 2, 21, 3, 4, 22, 5, 6, 7),
        )
        empty = score_line_localization(issue, ())

        self.assertEqual(ranked.hits_at_5, 3)
        self.assertEqual(ranked.hits_at_10, 7)
        self.assertEqual(
            (empty.precision, empty.recall, empty.f1),
            (0.0, 0.0, 0.0),
        )
        self.assertEqual((empty.hits_at_5, empty.hits_at_10), (0, 0))

    def test_line_input_validation_preserves_unique_ranked_predictions(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            score_line_localization(self.issue, (20, 20))
        with self.assertRaisesRegex(TypeError, "positive integer"):
            score_line_localization(self.issue, (True,))
        with self.assertRaisesRegex(ValueError, "at most 10"):
            score_line_localization(self.issue, tuple(range(1, 12)))

    def test_cwe_relatedness_uses_frozen_relation_levels_symmetrically(self):
        relatedness = self.hierarchy.relatedness

        self.assertEqual(relatedness("CWE-111", "CWE-111"), 1.0)
        self.assertEqual(relatedness("CWE-110", "CWE-111"), 0.7)
        self.assertEqual(relatedness("CWE-111", "CWE-110"), 0.7)
        self.assertEqual(relatedness("CWE-100", "CWE-111"), 0.4)
        self.assertEqual(relatedness("CWE-111", "CWE-100"), 0.4)
        self.assertEqual(relatedness("CWE-111", "CWE-112"), 0.1)
        self.assertEqual(relatedness("CWE-120", "CWE-113"), 0.0)
        self.assertEqual(relatedness("CWE-999", "CWE-111"), 0.0)

    def test_ranked_cwe_score_takes_best_discounted_relation(self):
        score = score_ranked_cwes(
            "CWE-111",
            ("CWE-112", "CWE-110", "CWE-111"),
            self.hierarchy,
        )
        unknown = score_ranked_cwes(
            "CWE-111",
            ("CWE-999",),
            self.hierarchy,
        )

        self.assertEqual(score.hierarchical, 0.5)
        self.assertEqual(score.exact_at_1, 0)
        self.assertEqual(score.exact_at_3, 1)
        self.assertEqual(
            (unknown.hierarchical, unknown.exact_at_1, unknown.exact_at_3),
            (0.0, 0, 0),
        )

    def test_cwe_inputs_and_graph_fail_fast(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            score_ranked_cwes(
                "CWE-111",
                ("CWE-110", "CWE-110"),
                self.hierarchy,
            )
        with self.assertRaisesRegex(ValueError, "must match"):
            score_ranked_cwes("CWE-111", ("111",), self.hierarchy)
        with self.assertRaisesRegex(ValueError, "absent"):
            score_ranked_cwes("CWE-999", (), self.hierarchy)
        with self.assertRaisesRegex(ValueError, "acyclic"):
            CweHierarchy(
                nodes=frozenset({"CWE-1", "CWE-2"}),
                parent_to_child=frozenset(
                    {("CWE-1", "CWE-2"), ("CWE-2", "CWE-1")}
                ),
            )

    def test_structured_score_applies_valid_vul_gate(self):
        perfect = score_structured_sample(
            self.issue,
            self.hierarchy,
            final_valid=True,
            predicted_vulnerability="VUL",
            predicted_lines=(10, 20, 30, 40),
            predicted_cwes=("CWE-111", "CWE-110", "CWE-100"),
        )
        invalid = score_structured_sample(
            self.issue,
            self.hierarchy,
            final_valid=False,
            predicted_vulnerability=None,
            predicted_lines=(True,),
            predicted_cwes=("not-a-cwe",),
        )
        novul = score_structured_sample(
            self.issue,
            self.hierarchy,
            final_valid=True,
            predicted_vulnerability="NOVUL",
        )

        self.assertEqual(perfect.structured_score, 1.0)
        self.assertTrue(perfect.valid_vul)
        for gated in (invalid, novul):
            self.assertFalse(gated.valid_vul)
            self.assertEqual(gated.structured_score, 0.0)
            self.assertEqual(gated.line.f1, 0.0)
            self.assertEqual(gated.cwe.hierarchical, 0.0)

    def test_partial_and_empty_valid_vul_scores_are_deterministic(self):
        partial = score_structured_sample(
            self.issue,
            self.hierarchy,
            final_valid=True,
            predicted_vulnerability="VUL",
            predicted_lines=(20, 99, 30),
            predicted_cwes=("CWE-112", "CWE-110", "CWE-111"),
        )
        empty = score_structured_sample(
            self.issue,
            self.hierarchy,
            final_valid=True,
            predicted_vulnerability="VUL",
        )

        self.assertAlmostEqual(
            partial.structured_score,
            (2.0 * (28.0 / 41.0) + 0.5) / 3.0,
        )
        self.assertEqual(empty.line.f1, 0.0)
        self.assertEqual(empty.cwe.hierarchical, 0.0)
        self.assertEqual(empty.structured_score, 0.0)

        line_only = score_structured_sample(
            self.issue,
            self.hierarchy,
            final_valid=True,
            predicted_vulnerability="VUL",
            predicted_lines=(10, 20, 30, 40),
            predicted_cwes=("CWE-130",),
        )
        cwe_only = score_structured_sample(
            self.issue,
            self.hierarchy,
            final_valid=True,
            predicted_vulnerability="VUL",
            predicted_cwes=("CWE-111",),
        )
        self.assertAlmostEqual(line_only.structured_score, 2.0 / 3.0)
        self.assertAlmostEqual(cwe_only.structured_score, 1.0 / 3.0)

    def test_aggregate_reports_end_to_end_and_conditional_means(self):
        perfect = score_structured_sample(
            self.issue,
            self.hierarchy,
            final_valid=True,
            predicted_vulnerability="VUL",
            predicted_lines=(10, 20, 30, 40),
            predicted_cwes=("CWE-111",),
        )
        invalid = score_structured_sample(
            self.issue,
            self.hierarchy,
            final_valid=False,
            predicted_vulnerability=None,
        )
        novul = score_structured_sample(
            self.issue,
            self.hierarchy,
            final_valid=True,
            predicted_vulnerability="NOVUL",
        )

        aggregate = aggregate_structured_scores((perfect, invalid, novul))

        self.assertEqual(aggregate.sample_count, 3)
        self.assertEqual(aggregate.final_valid_count, 2)
        self.assertEqual(aggregate.valid_vul_count, 1)
        self.assertAlmostEqual(aggregate.final_valid_rate, 2.0 / 3.0)
        self.assertAlmostEqual(aggregate.valid_vul_rate, 1.0 / 3.0)
        self.assertAlmostEqual(aggregate.end_to_end.line_f1, 1.0 / 3.0)
        self.assertAlmostEqual(aggregate.end_to_end.hierarchical_cwe, 1.0 / 3.0)
        self.assertAlmostEqual(aggregate.end_to_end.structured_score, 1.0 / 3.0)
        self.assertIsNotNone(aggregate.conditional_valid_vul)
        assert aggregate.conditional_valid_vul is not None
        self.assertEqual(aggregate.conditional_valid_vul.line_f1, 1.0)
        self.assertEqual(aggregate.conditional_valid_vul.hierarchical_cwe, 1.0)
        self.assertEqual(aggregate.conditional_average_predicted_lines, 4.0)

    def test_empty_conditional_subset_uses_none_not_nan(self):
        aggregate = aggregate_structured_scores(
            (
                score_structured_sample(
                    self.issue,
                    self.hierarchy,
                    final_valid=False,
                    predicted_vulnerability=None,
                ),
                score_structured_sample(
                    self.issue,
                    self.hierarchy,
                    final_valid=True,
                    predicted_vulnerability="NOVUL",
                ),
            )
        )

        self.assertEqual(aggregate.valid_vul_count, 0)
        self.assertIsNone(aggregate.conditional_valid_vul)
        self.assertIsNone(aggregate.conditional_average_predicted_lines)
        self.assertEqual(aggregate.end_to_end.structured_score, 0.0)

    def test_nonempty_aggregate_and_valid_decision_are_required(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            aggregate_structured_scores(())
        with self.assertRaisesRegex(ValueError, "vulnerability decision"):
            score_structured_sample(
                self.issue,
                self.hierarchy,
                final_valid=True,
                predicted_vulnerability=None,
            )
        with self.assertRaisesRegex(ValueError, "final-invalid"):
            score_structured_sample(
                self.issue,
                self.hierarchy,
                final_valid=False,
                predicted_vulnerability="VUL",
            )


if __name__ == "__main__":
    unittest.main()
