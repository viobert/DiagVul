from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from diagvul.annotate.runs.pipeline import (
    run_annotate_run,
    run_annotate_workflow,
    run_annotate_context_check,
)


class AnnotatePipelineTests(unittest.TestCase):
    def test_annotation_workflow_preflight_failure_does_not_load_api_config(self) -> None:
        with patch(
            "diagvul.annotate.runs.pipeline.check_annotate_config",
            return_value={"ok": False, "errors": ["api_key_missing:model:local_file"]},
        ), patch("diagvul.annotate.runs.pipeline.load_annotate_config") as load_config:
            report = run_annotate_workflow(annotate_config_path=Path("annotate.yaml"))

        self.assertFalse(report["ok"])
        self.assertEqual(report["reason"], "api_preflight_failed")
        load_config.assert_not_called()

    def test_context_check_does_not_require_api_preflight(self) -> None:
        config = Mock()
        with patch(
            "diagvul.annotate.runs.pipeline.check_annotate_config",
            side_effect=AssertionError("context-check should not check API keys"),
        ), patch(
            "diagvul.annotate.runs.pipeline.load_annotate_config",
            return_value=config,
        ) as load_config, patch(
            "diagvul.annotate.runs.pipeline.run_context_check_batch",
            return_value={"ok": True},
        ) as context_check:
            report = run_annotate_context_check(annotate_config_path=Path("annotate.yaml"))

        self.assertTrue(report["ok"])
        load_config.assert_called_once()
        context_check.assert_called_once()

    def test_annotation_workflow_forwards_export_paths(self) -> None:
        config = Mock()
        with patch(
            "diagvul.annotate.runs.pipeline.check_annotate_config",
            return_value={"ok": True},
        ), patch(
            "diagvul.annotate.runs.pipeline.load_annotate_config",
            return_value=config,
        ), patch(
            "diagvul.annotate.runs.pipeline.run_annotation_workflow_batch",
            return_value={"ok": True},
        ) as workflow_batch:
            report = run_annotate_workflow(
                annotate_config_path=Path("annotate.yaml"),
                trace_output=Path("out/traces"),
                agent_io_mode="pretty",
                dataset_output=Path("out/hf_dataset_annotated"),
                result_jsonl=Path("out/results.jsonl"),
            )

        self.assertTrue(report["ok"])
        _, kwargs = workflow_batch.call_args
        self.assertEqual(kwargs["trace_output"], Path("out/traces"))
        self.assertEqual(kwargs["agent_io_mode"], "pretty")
        self.assertEqual(
            kwargs["dataset_output"],
            Path("out/hf_dataset_annotated"),
        )
        self.assertEqual(kwargs["result_jsonl"], Path("out/results.jsonl"))

    def test_annotation_run_preflight_failure_does_not_load_api_config(self) -> None:
        with patch(
            "diagvul.annotate.runs.pipeline.check_annotate_config",
            return_value={"ok": False, "errors": ["api_key_missing:model:local_file"]},
        ), patch("diagvul.annotate.runs.pipeline.load_annotate_config") as load_config:
            report = run_annotate_run(annotate_config_path=Path("annotate.yaml"))

        self.assertFalse(report["ok"])
        self.assertEqual(report["reason"], "api_preflight_failed")
        load_config.assert_not_called()

    def test_annotation_run_forwards_run_settings(self) -> None:
        config = Mock()
        with patch(
            "diagvul.annotate.runs.pipeline.check_annotate_config",
            return_value={"ok": True},
        ), patch(
            "diagvul.annotate.runs.pipeline.load_annotate_config",
            return_value=config,
        ), patch(
            "diagvul.annotate.runs.pipeline.run_annotation_run",
            return_value={"ok": True},
        ) as annotation_run:
            report = run_annotate_run(
                annotate_config_path=Path("annotate.yaml"),
                run_root=Path("out/runs"),
                run_id="smoke",
                limit=10,
                shard_size=5,
                resume=True,
                max_workers=4,
                agent_io_mode="pretty",
            )

        self.assertTrue(report["ok"])
        _, kwargs = annotation_run.call_args
        self.assertEqual(kwargs["config"], config)
        self.assertEqual(kwargs["run_root"], Path("out/runs"))
        self.assertEqual(kwargs["run_id"], "smoke")
        self.assertEqual(kwargs["limit"], 10)
        self.assertEqual(kwargs["shard_size"], 5)
        self.assertTrue(kwargs["resume"])
        self.assertEqual(kwargs["max_workers"], 4)
        self.assertEqual(kwargs["agent_io_mode"], "pretty")


if __name__ == "__main__":
    unittest.main()
