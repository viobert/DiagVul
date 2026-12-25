from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from diagvul.annotate.config import (
    ObservabilityConfig,
    ObservabilityFilesConfig,
    ObservabilityTerminalConfig,
)
from diagvul.annotate.runs.monitor import (
    AnnotationMonitorError,
    AnnotationRunMonitor,
    reconcile_stale_annotation_run,
)
from diagvul.annotate.runs.logging import classify_error, sanitize_error_message


def _config(root: Path) -> ObservabilityConfig:
    return ObservabilityConfig(
        enabled=True,
        log_dir=root,
        log_progress_seconds=0.04,
        status_update_seconds=0.02,
        rate_window_seconds=0.08,
        eta_min_completed_samples=1,
        error_message_max_chars=80,
        terminal=ObservabilityTerminalConfig(
            enabled=False,
            mode="auto",
            refresh_per_second=4,
            bar_width=12,
        ),
        files=ObservabilityFilesConfig(
            text_log_enabled=True,
            status_json_enabled=True,
            static_progress_bar_enabled=True,
        ),
    )


class AnnotationMonitorTests(unittest.TestCase):
    def test_rolling_dispatch_status_reports_execution_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            monitor = AnnotationRunMonitor(
                config=_config(root),
                run_id="rolling-monitor",
                total_samples=4,
                total_shards=2,
                run_state_path=root / "run_state.json",
            )
            monitor.start()
            for shard_number in (1, 2):
                monitor.emit(
                    "shard_queued",
                    shard_id=shard_number - 1,
                    shard_number=shard_number,
                    samples=2,
                    reused=0,
                    retry=2,
                    records=[],
                )
            monitor.emit(
                "rolling_dispatch_started",
                first_shard=1,
                last_shard=2,
                physical_shards=2,
                samples=4,
                reused=0,
                retry=4,
                workers=2,
            )
            for sample_id in ("1", "2", "3", "4"):
                monitor.emit("sample_started", sample_id=sample_id)
                monitor.emit(
                    "sample_finished",
                    sample_id=sample_id,
                    execution="completed",
                    decision="accepted",
                    stop_node="annotation_summarizer",
                )
            monitor.finish(
                status="completed",
                reason="all_selected_samples_processed",
            )

            status = json.loads(monitor.status_path.read_text(encoding="utf-8"))
            log_text = monitor.log_path.read_text(encoding="utf-8")
            self.assertEqual(status["dispatch"]["mode"], "rolling")
            self.assertEqual(status["dispatch"]["workers"], 2)
            self.assertEqual(status["current_shard"]["completed"], 4)
            self.assertIn("event=rolling_dispatch_started", log_text)
            self.assertIn("rolling=1-2/2", log_text)

    def test_reconciles_stale_running_pid_before_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            log_path = root / "stale.log"
            status_path = root / "stale.status.json"
            run_state_path = root / "run_state.json"
            log_path.write_text(
                "2026-01-01T00:00:00Z INFO event=run_started attempt=4\n",
                encoding="utf-8",
            )
            status_path.write_text(
                json.dumps(
                    {
                        "run_id": "stale",
                        "pid": 999999,
                        "attempt": 4,
                        "status": "running",
                        "terminal": False,
                        "overall": {"completed": 7, "total": 10, "active": 3},
                        "outcomes": {
                            "accepted": 2,
                            "rejected": 3,
                            "review": 1,
                            "excluded": 0,
                            "error": 1,
                        },
                        "active_by_node": {"patch_generator": 3},
                        "oldest_active_node": {"sample_id": "x"},
                    }
                ),
                encoding="utf-8",
            )
            run_state_path.write_text(
                json.dumps({"status": "running", "ok": False}),
                encoding="utf-8",
            )

            with patch(
                "diagvul.annotate.runs.monitor._pid_is_alive", return_value=False
            ):
                changed = reconcile_stale_annotation_run(
                    log_path=log_path,
                    status_path=status_path,
                    run_state_path=run_state_path,
                )

            self.assertTrue(changed)
            status = json.loads(status_path.read_text(encoding="utf-8"))
            run_state = json.loads(run_state_path.read_text(encoding="utf-8"))
            log_text = log_path.read_text(encoding="utf-8")
            self.assertEqual(status["status"], "interrupted")
            self.assertTrue(status["terminal"])
            self.assertEqual(status["overall"]["active"], 0)
            self.assertEqual(status["active_by_node"], {})
            self.assertEqual(run_state["status"], "interrupted")
            self.assertIn("event=run_finished status=interrupted", log_text)
            self.assertIn("stale_running_pid_detected", log_text)

    def test_error_classification_and_redaction(self) -> None:
        self.assertEqual(
            classify_error(error_type="RateLimitError", message="HTTP 429"),
            "rate_limited",
        )
        self.assertEqual(
            classify_error(
                error_type="AgentInvocationError",
                message=(
                    "sample_id=429245, error_type=APIConnectionError, "
                    "message=Connection error."
                ),
            ),
            "provider",
        )
        self.assertEqual(
            classify_error(
                error_type="AgentInvocationError",
                message="sample_id=429, error_type=APIConnectionError",
            ),
            "provider",
        )
        self.assertEqual(
            classify_error(
                error_type="APIStatusError",
                message="Error code: 429 - Too Many Requests",
            ),
            "rate_limited",
        )
        self.assertEqual(
            classify_error(
                error_type="ConnectionError",
                message="vllm unavailable",
                node="cwe_reranker",
            ),
            "cwe_local_service",
        )
        self.assertEqual(
            classify_error(
                error_type="ModelCallLimitExceededError",
                message="Model call limits exceeded: run limit (3/3)",
            ),
            "structured_output",
        )
        self.assertEqual(
            classify_error(
                error_type="AgentInvocationError",
                message=(
                    "request_timeout_seconds=120.0, "
                    "error_type=ModelCallLimitExceededError, "
                    "message=Model call limits exceeded: run limit (3/3)"
                ),
            ),
            "structured_output",
        )
        self.assertEqual(
            classify_error(
                error_type="AgentInvocationError",
                message=(
                    "request_timeout_seconds=120.0, "
                    "error_type=APIConnectionError, message=Connection error."
                ),
            ),
            "provider",
        )
        redacted = sanitize_error_message(
            "api_key=secret Bearer abcdef more details " * 4,
            max_chars=80,
        )
        self.assertNotIn("secret", redacted)
        self.assertNotIn("abcdef", redacted)
        self.assertLessEqual(len(redacted), 80)
        payload_redacted = sanitize_error_message(
            "schema failed raw_provider_response={'content': 'private model output'}",
            max_chars=200,
        )
        self.assertNotIn("private model output", payload_redacted)
        self.assertIn("raw_provider_response=<omitted>", payload_redacted)

    def test_log_status_progress_tokens_and_aggregated_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            monitor = AnnotationRunMonitor(
                config=_config(root),
                run_id="monitor",
                total_samples=2,
                total_shards=1,
                run_state_path=root / "run_state.json",
            )
            monitor.start()
            monitor.emit(
                "shard_started",
                shard_id=0,
                shard_number=1,
                samples=2,
                result_jsonl=str(root / "results.jsonl"),
            )
            monitor.emit("sample_started", sample_id="1")
            monitor.emit(
                "node_started",
                sample_id="1",
                node="repair_reviewer",
                model="gpt-test",
            )
            monitor.emit(
                "node_finished",
                sample_id="1",
                node="repair_reviewer",
                model="gpt-test",
                status="ok",
                token_usage={
                    "model_calls": 1,
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "total_tokens": 120,
                },
            )
            monitor.emit(
                "sample_finished",
                sample_id="1",
                execution="completed",
                decision="accepted",
                stop_node="annotation_summarizer",
            )
            monitor.emit("sample_started", sample_id="2")
            monitor.emit(
                "sample_finished",
                sample_id="2",
                execution="error",
                decision=None,
                node="context_evidence_checker",
                error_type="NodeTimeoutError",
                message="api_key=do-not-log request timed out",
            )
            monitor.emit(
                "shard_completed",
                shard_id=0,
                shard_number=1,
                processed=2,
                errors=1,
            )
            monitor.finish(
                status="completed",
                reason="all_selected_samples_processed",
            )

            log_text = monitor.log_path.read_text(encoding="utf-8")
            status = json.loads(monitor.status_path.read_text(encoding="utf-8"))
            self.assertIn("event=progress", log_text)
            self.assertNotIn("event=slow_node", log_text)
            self.assertNotIn("event=sample_error", log_text)
            self.assertNotIn("do-not-log", log_text)
            self.assertNotIn("\x1b", log_text)
            self.assertEqual(log_text.count("event=run_finished"), 1)
            self.assertTrue(
                log_text.rstrip().endswith("outcomes=A:1,R:0,V:0,Ex:0,Error:1")
            )
            self.assertEqual(status["status"], "completed")
            self.assertTrue(status["terminal"])
            self.assertEqual(status["overall"]["completed"], 2)
            self.assertEqual(status["decisions"]["accepted"], 1)
            self.assertEqual(status["error_count"], 1)
            self.assertEqual(status["outcomes"]["error"], 1)
            self.assertEqual(status["models"]["gpt-test"]["total_tokens"], 120)
            self.assertEqual(status["active_by_node"], {})

    def test_new_run_collision_and_resume_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            kwargs = {
                "config": _config(root),
                "run_id": "resume",
                "total_samples": 1,
                "total_shards": 1,
                "run_state_path": root / "run_state.json",
            }
            first = AnnotationRunMonitor(**kwargs)
            first.start()
            first.finish(status="interrupted", reason="KeyboardInterrupt")

            collision = AnnotationRunMonitor(**kwargs)
            with self.assertRaises(FileExistsError):
                collision.start()

            resumed = AnnotationRunMonitor(**kwargs, resume=True)
            resumed.start()
            resumed.finish(status="completed", reason="all_selected_samples_processed")
            status = json.loads(resumed.status_path.read_text(encoding="utf-8"))
            log_text = resumed.log_path.read_text(encoding="utf-8")
            self.assertEqual(status["attempt"], 2)
            self.assertIn("event=run_resumed attempt=2", log_text)

    def test_resume_rejects_incomplete_log_pair(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            root.mkdir(parents=True, exist_ok=True)
            (root / "broken.log").write_text("partial\n", encoding="utf-8")
            monitor = AnnotationRunMonitor(
                config=_config(root),
                run_id="broken",
                total_samples=1,
                total_shards=1,
                run_state_path=root / "run_state.json",
                resume=True,
            )
            with self.assertRaises(FileNotFoundError):
                monitor.start()

    def test_status_write_failure_becomes_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            monitor = AnnotationRunMonitor(
                config=_config(root),
                run_id="failure",
                total_samples=1,
                total_shards=1,
                run_state_path=root / "run_state.json",
            )
            monitor.start()
            with patch(
                "diagvul.annotate.runs.monitor.os.replace",
                side_effect=OSError("disk full"),
            ):
                time.sleep(0.05)
                with self.assertRaises(AnnotationMonitorError):
                    monitor.raise_if_failed()
            monitor.finish(
                status="failed",
                reason="monitor_status_write_failed",
                raise_on_failure=False,
            )


if __name__ == "__main__":
    unittest.main()
