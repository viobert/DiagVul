from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from diagvul.annotate.result_protocol import (
    active_agent_errors,
    count_result_outcomes,
    result_update,
    valid_result_record,
)
from diagvul.annotate.runs.artifact_io import (
    read_json_object,
    read_jsonl_objects,
    write_json,
    write_jsonl,
)
from diagvul.annotate.runs.manifest import assert_resume_config_compatible
from diagvul.annotate.runs.context_check import run_context_check_batch
from diagvul.annotate.runs.selection import chunks, iter_dataset_rows


class _Dataset:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.num_rows = len(rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


class AnnotateRunSupportTests(unittest.TestCase):
    def test_artifact_io_round_trip_and_object_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            json_path = root / "state.json"
            jsonl_path = root / "rows.jsonl"
            write_json(json_path, {"path": root})
            write_jsonl(jsonl_path, [{"id": "1"}, {"id": "2"}])

            self.assertEqual(read_json_object(json_path)["path"], str(root))
            self.assertEqual(
                [row["id"] for row in read_jsonl_objects(jsonl_path)],
                ["1", "2"],
            )

            json_path.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_json_object(json_path)
            jsonl_path.write_text(json.dumps([1, 2]) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_jsonl_objects(jsonl_path)

    def test_result_protocol_supersedes_recovered_agent_error(self) -> None:
        state = {
            "agent_runs": [
                {"agent_role": "repair_reviewer", "status": "error"},
                {"agent_role": "repair_reviewer", "status": "ok"},
            ],
            "agent_errors": [
                {"agent_role": "repair_reviewer", "error_type": "old"},
                {"agent_role": "line_localizer", "error_type": "active"},
            ],
        }
        self.assertEqual(
            [item["error_type"] for item in active_agent_errors(state)],
            ["active"],
        )
        with self.assertRaises(ValueError):
            result_update(execution="completed", decision=None, stop_node="x")
        self.assertTrue(
            valid_result_record(
                {
                    "execution": "completed",
                    "decision": "accepted",
                    "stop_node": "annotation_summarizer",
                }
            )
        )
        self.assertTrue(
            valid_result_record(
                {
                    "execution": "completed",
                    "decision": "excluded",
                    "stop_node": "code_input_gate",
                }
            )
        )
        self.assertFalse(
            valid_result_record(
                {"execution": "error", "decision": "review", "stop_node": "x"}
            )
        )
        decisions, outcomes = count_result_outcomes(
            [
                {
                    "execution": "completed",
                    "decision": "excluded",
                    "stop_node": "code_input_gate",
                },
                {"execution": "error", "decision": None, "stop_node": "model"},
            ]
        )
        self.assertEqual(
            decisions,
            {"accepted": 0, "rejected": 0, "review": 0, "excluded": 1},
        )
        self.assertEqual(
            outcomes,
            {
                "accepted": 0,
                "rejected": 0,
                "review": 0,
                "excluded": 1,
                "error": 1,
            },
        )

    def test_selection_and_chunking_fail_fast(self) -> None:
        dataset = _Dataset(
            [
                {"id": "1", "label": False},
                {"id": "2", "label": True},
                {"id": "3", "label": True},
            ]
        )
        selected = list(
            iter_dataset_rows(dataset, start=0, limit=1, label_filter="vul")
        )
        self.assertEqual([row["id"] for row in selected], ["2"])
        self.assertEqual(list(chunks([1, 2, 3], 2)), [[1, 2], [3]])
        with self.assertRaises(ValueError):
            list(chunks([1], 0))

    def test_resume_allows_worker_change_but_rejects_shard_change(self) -> None:
        existing = {
            "dataset": "/data",
            "workflow_mode": "full",
            "label_filter": "vul",
            "start": 0,
            "limit": 1000,
            "shard_size": 500,
            "max_shards": None,
            "max_workers": 80,
            "agent_io_mode": "none",
            "config_fingerprint": "sha256:config",
            "annotation_contract_fingerprint": "sha256:contract",
            "cwe_artifact_fingerprint": "sha256:cwe",
        }
        current = {**existing, "max_workers": 96}
        assert_resume_config_compatible(existing=existing, current=current)
        with self.assertRaises(ValueError):
            assert_resume_config_compatible(
                existing=existing,
                current={**current, "shard_size": 5000},
            )
        with self.assertRaisesRegex(ValueError, "annotation contract"):
            assert_resume_config_compatible(
                existing=existing,
                current={
                    **current,
                    "annotation_contract_fingerprint": "sha256:changed",
                },
            )

    def test_context_check_writes_checkpoint_and_summary_after_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset = _Dataset(
                [{"id": "1", "label": True}, {"id": "2", "label": False}]
            )
            config = SimpleNamespace(
                input_path=root / "dataset",
                output_root=root / "output",
                runtime=SimpleNamespace(max_workers=2, shard_size=1),
                cwe=SimpleNamespace(method="retrieval"),
                agent_models={"code_evidence_checker": "model"},
            )

            def build_state(*, sample: dict, config: object, cwe_graph: object) -> dict:
                del config, cwe_graph
                return {
                    "sample_id": sample["id"],
                    "label": sample["label"],
                    "route": "vul_annotation" if sample["label"] else "nonvul_review",
                    "evidence_profile": {"sample_id": sample["id"]},
                    "contexts": {"route": "test"},
                    "cwe_classification": {},
                    "status": "context_check_built",
                    "errors": [],
                }

            with patch(
                "diagvul.annotate.runs.context_check.load_from_disk",
                return_value=dataset,
            ), patch(
                "diagvul.annotate.runs.context_check._build_state",
                side_effect=build_state,
            ):
                summary = run_context_check_batch(config=config, limit=2)

            self.assertTrue(summary["ok"])
            self.assertEqual(summary["processed"], 2)
            self.assertEqual(
                json.loads(
                    (root / "output/context_check/checkpoint.json").read_text(
                        encoding="utf-8"
                    )
                )["processed"],
                2,
            )
            self.assertTrue((root / "output/context_check/summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
