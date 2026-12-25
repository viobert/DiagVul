from __future__ import annotations

import json
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from diagvul.modeling.eval.binary_metrics import (
    BINARY_PREDICTION_SCHEMA,
    compute_metrics,
    generation_scoring_diagnostics,
    index_sequence_sha256,
    load_and_validate_metadata,
    load_audit,
    load_predictions,
    stable_sigmoid,
    validate_predictions_against_metadata,
    write_json_atomic,
)
from diagvul.modeling.eval.contracts import load_evaluation_contract
from diagvul.modeling.eval.metrics.binary import equal_frequency_ece


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = (
    PROJECT_ROOT / "configs/modeling/eval/contracts/binary_vulnerability_ab_label.toml"
)


def prediction_row(
    position: int,
    *,
    dataset_label: bool,
    log_odds: float,
    generated_class: str | None = None,
) -> dict:
    scored_class = "vulnerable" if log_odds >= 0.0 else "not_vulnerable"
    generated_class = generated_class or scored_class
    labels = {"vulnerable": "A", "not_vulnerable": "B"}
    logp_negative = -2.0
    logp_positive = logp_negative + log_odds
    return {
        "schema_version": BINARY_PREDICTION_SCHEMA,
        "experiment_version": "unit-v1",
        "run_id": "unit-run",
        "id": f"sample-{position}",
        "source_id": f"source-{position}",
        "split": "test",
        "dataset_index": position,
        "selection_position": position,
        "dataset_label": dataset_label,
        "status": "ok",
        "classes": {
            "positive": "vulnerable",
            "negative": "not_vulnerable",
        },
        "output_labels": {"positive": "A", "negative": "B"},
        "generated_class": generated_class,
        "scored_class": scored_class,
        "generated_label": labels[generated_class],
        "scored_label": labels[scored_class],
        "generated_scored_class_agreement": generated_class == scored_class,
        "raw_generated_text": labels[generated_class],
        "logp_positive": logp_positive,
        "logp_negative": logp_negative,
        "log_odds_vulnerable": log_odds,
        "probability_vulnerable": stable_sigmoid(log_odds),
        "threshold": 0.5,
        "candidate_token_ids": {
            "vulnerable": [11],
            "not_vulnerable": [12],
        },
        "candidate_decoded_continuations": {
            "vulnerable": "A",
            "not_vulnerable": "B",
        },
        "candidate_first_token_ids": {
            "vulnerable": [11],
            "not_vulnerable": [12],
        },
        "candidate_first_token_decoded_tokens": {"11": "A", "12": "B"},
        "candidate_tokenization_sha256": "1" * 64,
        "model_id": "unit-model",
        "model_revision": "model-revision",
        "tokenizer_revision": "tokenizer-revision",
        "model_manifest_sha256": "2" * 64,
        "model_manifest_canonical_sha256": "3" * 64,
        "server_environment_sha256": "4" * 64,
        "server_environment_canonical_sha256": "5" * 64,
        "client_environment_canonical_sha256": "6" * 64,
        "server_tokenization_canary_sha256": "7" * 64,
        "expected_prompt_tokens": 3,
        "prompt_tokens": 3,
        "completion_tokens": 1,
        "total_tokens": 4,
        "system_fingerprint": "vllm-test",
    }


def write_predictions(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )


def inference_metadata(indices: list[int]) -> dict:
    contract = load_evaluation_contract(CONTRACT_PATH, PROJECT_ROOT)
    return {
        "schema_version": BINARY_PREDICTION_SCHEMA,
        "artifact_mode": "formal_inference",
        "experiment_version": "unit-v1",
        "run_id": "unit-run",
        "task_config": {
            "name": contract.task.name,
            "schema_version": contract.task.schema_version,
            "sha256": contract.task.sha256,
            "strategy_id": contract.strategy.strategy_id,
        },
        "dataset": {
            "fingerprint": contract.dataset.fingerprint,
            "expected_fingerprint": contract.dataset.fingerprint,
            "split": contract.dataset.split,
            "split_rows": contract.dataset.rows,
            "expected_split_rows": contract.dataset.rows,
        },
        "selection": {
            "mode": "explicit_indices",
            "selected_rows": len(indices),
            "dataset_indices": indices,
            "dataset_indices_sha256": index_sequence_sha256(indices),
        },
        "classes": {
            "positive": "vulnerable",
            "negative": "not_vulnerable",
        },
        "output_labels": {
            "positive": "A",
            "negative": "B",
            "by_class": {"vulnerable": "A", "not_vulnerable": "B"},
            "threshold": 0.5,
            "tokenization": {
                "canonical_token_ids": {
                    "vulnerable": [11],
                    "not_vulnerable": [12],
                },
                "decoded_continuations": {
                    "vulnerable": "A",
                    "not_vulnerable": "B",
                },
                "first_token_ids": {
                    "vulnerable": [11],
                    "not_vulnerable": [12],
                },
                "first_token_decoded_tokens": {"11": "A", "12": "B"},
                "sha256": "1" * 64,
            },
        },
        "model": {
            "served_model_name": "unit-model",
            "revision": "model-revision",
            "manifest_sha256": "2" * 64,
            "manifest_canonical_sha256": "3" * 64,
        },
        "tokenizer": {
            "revision": "tokenizer-revision",
            "server_tokenization_canary": {"token_ids_sha256": "7" * 64},
        },
        "server_environment": {
            "sha256": "4" * 64,
            "manifest_canonical_sha256": "5" * 64,
        },
        "client_environment": {"manifest_canonical_sha256": "6" * 64},
        "sample_io": {
            "enabled": True,
            "selection_position": 0,
            "path": "/run/sample_io.json",
            "schema_version": "diagvul.model-io-sample.v1",
        },
    }


class BinaryMetricTests(unittest.TestCase):
    def test_ece_keeps_ties_and_weights_bins_by_sample_count(self):
        result = equal_frequency_ece([0, 1, 1, 0, 1], [0.1, 0.1, 0.1, 0.9, 0.9], 15)
        self.assertEqual(result["requested_bins"], 15)
        self.assertEqual(result["actual_bins"], 2)
        self.assertEqual([item["count"] for item in result["bins"]], [3, 2])
        # (3 * |2/3 - 0.1| + 2 * |1/2 - 0.9|) / 5 = 0.5.
        self.assertAlmostEqual(result["value"], 0.5)
        self.assertAlmostEqual(result["bins"][0]["positive_rate"], 2 / 3)
        self.assertAlmostEqual(result["bins"][1]["positive_rate"], 0.5)

    def test_loads_only_self_describing_semantic_rows(self):
        rows = [
            prediction_row(0, dataset_label=True, log_odds=2.0),
            prediction_row(1, dataset_label=False, log_odds=-2.0),
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "predictions.jsonl"
            write_predictions(path, rows)
            data = load_predictions(path, expected_sample_count=2)

        self.assertEqual(data.ids, ("sample-0", "sample-1"))
        self.assertEqual(data.dataset_indices, (0, 1))
        self.assertEqual(data.selection_positions, (0, 1))
        self.assertEqual(data.deltas.tolist(), [2.0, -2.0])
        self.assertAlmostEqual(data.scores[0], stable_sigmoid(2.0))

    def test_rejects_old_fields_and_inconsistent_semantics(self):
        base = prediction_row(0, dataset_label=True, log_odds=1.0)
        mutations = (
            ({**base, "schema_version": "diagvul.prediction.v10"}, "schema_version"),
            ({**base, "generated_choice": "A"}, "obsolete binary fields"),
            ({**base, "log_odds_vulnerable": 2.0}, "log_odds_vulnerable"),
            ({**base, "probability_vulnerable": 0.5}, "probability_vulnerable"),
            ({**base, "scored_class": "not_vulnerable", "scored_label": "B"}, "score"),
            ({**base, "generated_label": "B"}, "generated_label"),
        )
        negative = prediction_row(1, dataset_label=False, log_odds=-1.0)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "predictions.jsonl"
            for row, message in mutations:
                with self.subTest(message=message):
                    write_predictions(path, [row, negative])
                    with self.assertRaisesRegex(ValueError, message):
                        load_predictions(path)

    def test_metadata_and_rows_are_bound_to_the_same_contract(self):
        rows = [
            prediction_row(0, dataset_label=True, log_odds=2.0),
            prediction_row(1, dataset_label=False, log_odds=-2.0),
        ]
        metadata = inference_metadata([0, 1])
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            predictions_path = root / "predictions.jsonl"
            metadata_path = root / "predictions.jsonl.meta.json"
            write_predictions(predictions_path, rows)
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            data = load_predictions(predictions_path, expected_sample_count=2)
            loaded, _, gate = load_and_validate_metadata(
                metadata_path,
                expected_sample_count=2,
                prediction_count=2,
            )
            binding = validate_predictions_against_metadata(
                data,
                loaded,
                expected_sample_count=2,
            )
            self.assertEqual(gate["status"], "passed")
            self.assertEqual(binding["status"], "passed")

            drifted = deepcopy(metadata)
            drifted["output_labels"]["positive"] = "B"
            metadata_path.write_text(json.dumps(drifted), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "positive output label"):
                load_and_validate_metadata(
                    metadata_path,
                    expected_sample_count=2,
                    prediction_count=2,
                )

    def test_metrics_use_probability_for_decision_and_log_odds_for_ranking(self):
        rows = [
            prediction_row(0, dataset_label=True, log_odds=3.0),
            prediction_row(1, dataset_label=True, log_odds=1.0),
            prediction_row(2, dataset_label=False, log_odds=-1.0),
            prediction_row(3, dataset_label=False, log_odds=-3.0),
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "predictions.jsonl"
            write_predictions(path, rows)
            metrics = compute_metrics(load_predictions(path))

        self.assertEqual(
            metrics["score_definition"]["decision_and_calibration_score"],
            "probability_vulnerable",
        )
        self.assertEqual(
            metrics["score_definition"]["ranking_score"],
            "log_odds_vulnerable",
        )
        self.assertEqual(metrics["primary"]["average_precision"], 1.0)
        self.assertEqual(metrics["decision_at_0_5"]["mcc"], 1.0)
        self.assertEqual(
            metrics["decision_at_0_5"]["confusion_matrix"],
            {"tp": 2, "tn": 2, "fp": 0, "fn": 0},
        )

    def test_generation_scoring_diagnostic_uses_semantic_classes(self):
        rows = [
            prediction_row(
                0,
                dataset_label=True,
                log_odds=-1.0,
                generated_class="vulnerable",
            ),
            prediction_row(1, dataset_label=False, log_odds=-2.0),
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "predictions.jsonl"
            write_predictions(path, rows)
            diagnostic = generation_scoring_diagnostics(load_predictions(path))
        self.assertEqual(
            diagnostic["generated_vs_scored_agreement"],
            {"count": 1, "rate": 0.5, "disagreement_count": 1},
        )
        self.assertEqual(
            diagnostic["cross_tab_generated_class_by_scored_class"]["vulnerable"][
                "not_vulnerable"
            ],
            1,
        )

    def test_audit_and_atomic_json_helpers_remain_strict(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            audit_path = root / "audit.jsonl"
            audit_path.write_text(
                json.dumps(
                    {"id": "sample-0", "revealed_label": False, "disposition": "Q"}
                )
                + "\n",
                encoding="utf-8",
            )
            audit = load_audit(audit_path)
            self.assertEqual(audit[(str, "sample-0")].disposition, "Q")

            output = root / "nested" / "metrics.json"
            write_json_atomic({"score": math.pi}, output)
            self.assertEqual(json.loads(output.read_text())["score"], math.pi)


if __name__ == "__main__":
    unittest.main()
