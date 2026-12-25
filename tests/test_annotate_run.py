from __future__ import annotations

import csv
import json
import signal
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from datasets import load_from_disk

from diagvul.annotate.config import (
    CircuitBreakerConfig,
    ObservabilityConfig,
    ObservabilityFilesConfig,
    ObservabilityTerminalConfig,
    RuntimeConfig,
)
from diagvul.annotate.runs.checkpoints import partial_shard_resume_records
from diagvul.annotate.runs.run import (
    AnnotationRunTermination,
    _finalizable_termination_signals,
    export_annotation_run_dataset,
    run_annotation_run,
)


def _row(sample_id: int, *, label: bool) -> dict:
    return {
        "id": sample_id,
        "source_id": f"fake/{sample_id}",
        "split": "all",
        "project": "fake",
        "cwe_id": ["CWE-787"] if label else [],
        "code": "int f(void) { return 0; }",
        "fixed_code": "",
        "lines": [1] if label else [],
        "description": "fake",
        "label": label,
    }


class FakeDataset:
    def __init__(self) -> None:
        self.rows = [
            _row(1, label=True),
            _row(2, label=False),
            _row(3, label=True),
            _row(4, label=True),
        ]
        self.num_rows = len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


def _fake_config(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        input_path=Path("fake_dataset"),
        output_root=tmp_path / "unused",
        runtime=RuntimeConfig(
            shard_size=2,
            max_workers=2,
            node_timeout_seconds=300,
            circuit_breaker=CircuitBreakerConfig(
                min_processed=500,
                consecutive_errors=500,
                signature_errors=30,
                signature_error_rate=0.25,
                total_error_rate=0.30,
            ),
        ),
        observability=ObservabilityConfig(
            enabled=True,
            log_dir=tmp_path / "logs",
            log_progress_seconds=60,
            status_update_seconds=15,
            rate_window_seconds=300,
            eta_min_completed_samples=1,
            error_message_max_chars=300,
            terminal=ObservabilityTerminalConfig(
                enabled=False,
                mode="auto",
                refresh_per_second=4,
                bar_width=24,
            ),
            files=ObservabilityFilesConfig(
                text_log_enabled=True,
                status_json_enabled=True,
                static_progress_bar_enabled=True,
            ),
        ),
    )


def _jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _export_record(row: dict, *, execution: str = "completed", decision: str = "accepted") -> dict:
    record = {
        key: row[key]
        for key in ("id", "source_id", "split", "project", "code", "fixed_code", "label")
    }
    accepted = execution == "completed" and decision == "accepted"
    if accepted and bool(row["label"]):
        record["fixed_code"] = "int f(void) { return 1; }"
        record["info_vul"] = [
            {
                "issue_id": "VULN-001",
                "primary_lines": [1],
                "supporting_lines": [],
                "cwe_id": ["CWE-787"],
                "cwe_evidence_summary": "The fake write matches the selected CWE.",
                "cwe_rejected_alternatives": [],
                "line_localization": [
                    {"line": 1, "role": "root_cause", "reason": "fake"}
                ],
                "reason_summary": "The fake operation is unsafe.",
                "fix_reason_summary": "The replacement returns safely.",
                "keywords": [
                    "fake unsafe operation",
                    "missing fake guard",
                    "fake security impact",
                ],
            }
        ]
        record["info_nonvul"] = []
    elif accepted:
        record["fixed_code"] = ""
        record["info_vul"] = []
        record["info_nonvul"] = [
            {
                "operation_lines": [1],
                "protection_lines": [1],
                "risk_surface": "memory_bounds",
                "danger_point": "fake operation",
                "safety_basis": "fake protection",
                "reason_summary": "fake safe code",
            }
        ]
    else:
        record["fixed_code"] = ""
        record["info_vul"] = []
        record["info_nonvul"] = []
    return record


def _write_export_records(path: Path, rows: list[dict], *, decisions: dict[str, str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            sample_id = str(row["id"])
            decision = (decisions or {}).get(sample_id, "accepted")
            handle.write(json.dumps(_export_record(row, decision=decision)))
            handle.write("\n")


def _rolling_fake(group_batch):
    def run(**kwargs):
        group_summaries: dict[str, dict] = {}
        aborted = False
        processed = 0
        error_count = 0
        for group in kwargs["checkpoint_groups"]:
            if aborted:
                summary = {
                    "status": "aborted_circuit_breaker",
                    "ok": False,
                    "processed": 0,
                    "error_count": 0,
                    "decision_counts": {},
                    "outcome_counts": {},
                    "review_queue": [],
                    "errors": [],
                    "timing": [],
                }
            else:
                summary = group_batch(
                    config=kwargs["config"],
                    rows=group.rows,
                    result_jsonl=group.result_jsonl,
                    dataset_records_jsonl=group.dataset_records_jsonl,
                    resume_result_records=group.resume_result_records,
                    resume_dataset_records=group.resume_dataset_records,
                )
                aborted = (
                    str(summary.get("status") or "") == "aborted_circuit_breaker"
                )
            summary.setdefault(
                "outputs",
                {
                    "result_jsonl": str(group.result_jsonl),
                    "dataset_records_jsonl": str(group.dataset_records_jsonl),
                },
            )
            group_summaries[str(group.group_id)] = summary
            processed += int(summary.get("processed") or 0)
            error_count += int(summary.get("error_count") or 0)
        return {
            "status": "aborted_circuit_breaker" if aborted else "completed",
            "ok": not aborted and error_count == 0,
            "processed": processed,
            "error_count": error_count,
            "checkpoint_group_summaries": group_summaries,
        }

    return run


class AnnotateRunTests(unittest.TestCase):
    def test_partial_resume_salvages_only_safe_legacy_decisions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            result_path = root / "results.jsonl"
            dataset_path = root / "dataset_records.jsonl"
            state_path = root / "partial_state.json"
            contract = {
                "schema_version": "flow4.annotation_partial_shard_state.v1",
                "run_id": "partial",
                "shard_id": 0,
                "workflow_mode": "full",
                "config_fingerprint": "config",
                "annotation_contract_fingerprint": "contract",
                "cwe_artifact_fingerprint": "cwe",
                "sample_ids_fingerprint": "ids",
                "sample_count": 4,
            }
            rows = [_row(index, label=True) for index in range(1, 5)]
            records = [
                {
                    "id": "1",
                    "execution": "completed",
                    "decision": "rejected",
                    "stop_node": "vul_assessment_gate",
                    "workflow": [],
                },
                {
                    "id": "2",
                    "execution": "completed",
                    "decision": "excluded",
                    "stop_node": "vul_assessment_gate",
                    "workflow": [],
                },
                {
                    "id": "3",
                    "execution": "completed",
                    "decision": "accepted",
                    "stop_node": "annotation_summarizer",
                    "workflow": [],
                },
                {
                    "id": "4",
                    "execution": "completed",
                    "decision": "review",
                    "stop_node": "issue_localization_gate",
                    "workflow": [],
                },
            ]
            result_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            state_path.write_text(json.dumps(contract), encoding="utf-8")

            resumed_results, resumed_datasets = partial_shard_resume_records(
                result_jsonl=result_path,
                dataset_records_jsonl=dataset_path,
                partial_state_path=state_path,
                rows=rows,
                expected_sample_ids=["1", "2", "3", "4"],
                expected_contract=contract,
            )

            self.assertEqual(
                [record["id"] for record in resumed_results],
                ["1", "2"],
            )
            self.assertEqual(
                [str(record["id"]) for record in resumed_datasets],
                ["1", "2"],
            )
            self.assertTrue(
                all(not record["fixed_code"] for record in resumed_datasets)
            )
            self.assertTrue(
                all(not record["info_vul"] for record in resumed_datasets)
            )

    @unittest.skipUnless(hasattr(signal, "SIGHUP"), "SIGHUP is not available")
    def test_sighup_uses_normal_interrupted_run_finalization(self) -> None:
        with self.assertRaisesRegex(AnnotationRunTermination, "received SIGHUP"):
            with _finalizable_termination_signals():
                signal.raise_signal(signal.SIGHUP)

    def test_keyboard_interrupt_marks_run_and_monitor_interrupted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            with (
                patch("diagvul.annotate.runs.run.load_from_disk", return_value=FakeDataset()),
                patch(
                    "diagvul.annotate.runs.run.run_annotation_workflow_rolling",
                    side_effect=KeyboardInterrupt(),
                ),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    run_annotation_run(
                        config=_fake_config(tmp_path),
                        run_root=tmp_path / "runs",
                        run_id="interrupted-run",
                        limit=1,
                    )

            run_state = json.loads(
                (tmp_path / "runs/interrupted-run/run_state.json").read_text(
                    encoding="utf-8"
                )
            )
            status = json.loads(
                (tmp_path / "logs/interrupted-run.status.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(run_state["status"], "interrupted")
            self.assertEqual(run_state["shard_size"], 2)
            self.assertEqual(run_state["max_workers"], 2)
            self.assertEqual(status["status"], "interrupted")
            self.assertEqual(status["overall"]["active"], 0)

    def test_run_failure_replaces_running_state_with_failed_terminal_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            with (
                patch("diagvul.annotate.runs.run.load_from_disk", return_value=FakeDataset()),
                patch(
                    "diagvul.annotate.runs.run.run_annotation_workflow_rolling",
                    side_effect=RuntimeError("provider preflight failed"),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "provider preflight failed"):
                    run_annotation_run(
                        config=_fake_config(tmp_path),
                        run_root=tmp_path / "runs",
                        run_id="failed-run",
                        limit=1,
                        shard_size=1,
                    )

            run_state = json.loads(
                (tmp_path / "runs" / "failed-run" / "run_state.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(run_state["status"], "failed")
            self.assertFalse(run_state["ok"])
            self.assertEqual(run_state["terminal_error"]["error_type"], "RuntimeError")
            self.assertEqual(
                run_state["terminal_error"]["message"],
                "provider preflight failed",
            )
            status = json.loads(
                (tmp_path / "logs" / "failed-run.status.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(status["status"], "failed")

    def test_manifest_shards_and_merges_results_in_manifest_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            calls: list[dict] = []

            def fake_batch(**kwargs):
                rows = kwargs["rows"]
                result_jsonl = kwargs["result_jsonl"]
                dataset_records_jsonl = kwargs["dataset_records_jsonl"]
                calls.append(
                    {
                        "output_root": kwargs["config"].output_root,
                        "sample_ids": [str(row["id"]) for row in rows],
                    }
                )
                result_jsonl.parent.mkdir(parents=True, exist_ok=True)
                with result_jsonl.open("w", encoding="utf-8") as handle:
                    for row in reversed(rows):
                        handle.write(
                            json.dumps(
                                {
                                    "id": str(row["id"]),
                                    "execution": "completed",
                                    "decision": "review" if str(row["id"]) == "3" else "accepted",
                                    "stop_node": "fake",
                                    "workflow": [{"step": 1, "agent": "fake", "output": {}}],
                                }
                            )
                        )
                        handle.write("\n")
                _write_export_records(
                    dataset_records_jsonl,
                    rows,
                    decisions={"3": "review"},
                )
                return {
                    "ok": True,
                    "processed": len(rows),
                    "error_count": 0,
                    "review_queue": [
                        {
                            "sample_id": "3",
                            "gate": "fake",
                            "decision": "review",
                            "reason": "needs manual review",
                        }
                    ]
                    if any(str(row["id"]) == "3" for row in rows)
                    else [],
                    "timing": [
                        {
                            "agent": "fake",
                            "model": "fake-model",
                            "calls": len(rows),
                            "total_ms": 100.0 * len(rows),
                            "avg_ms": 100.0,
                            "model_calls": len(rows) * 2,
                            "usage_status": "available",
                            "usage_available_calls": len(rows) * 2,
                            "usage_missing_calls": 0,
                            "input_tokens": 80 * len(rows),
                            "output_tokens": 20 * len(rows),
                            "total_tokens": 100 * len(rows),
                            "avg_total_tokens": 100.0,
                        }
                    ],
                }

            with (
                patch("diagvul.annotate.runs.run.load_from_disk", return_value=FakeDataset()),
                patch(
                    "diagvul.annotate.runs.run.run_annotation_workflow_rolling",
                    side_effect=_rolling_fake(fake_batch),
                ),
            ):
                summary = run_annotation_run(
                    config=_fake_config(tmp_path),
                    run_root=tmp_path / "runs",
                    run_id="smoke",
                    label_filter="vul",
                    shard_size=2,
                    max_workers=3,
                )

            run_dir = tmp_path / "runs" / "smoke"
            run_state = json.loads((run_dir / "run_state.json").read_text(encoding="utf-8"))
            manifest = run_state["manifest"]
            all_results = _jsonl(run_dir / "all_results.jsonl")
            review = _csv_rows(run_dir / "review.csv")
            timing = _csv_rows(run_dir / "timing.csv")
            stats_summary = json.loads(
                (run_dir / "stats" / "summary.json").read_text(encoding="utf-8")
            )

            self.assertTrue(summary["ok"])
            self.assertEqual(summary["selected_samples"], 3)
            self.assertEqual(summary["shards"], 2)
            self.assertEqual(summary["executed_shards"], 2)
            self.assertEqual([item["row_index"] for item in manifest], [0, 2, 3])
            self.assertEqual([item["shard_id"] for item in manifest], [0, 0, 1])
            self.assertEqual([record["id"] for record in all_results], ["1", "3", "4"])
            self.assertEqual([record["sample_id"] for record in review], ["3"])
            self.assertEqual(timing[0]["agent"], "fake")
            self.assertEqual(timing[0]["model_calls"], "6")
            self.assertEqual(timing[0]["total_tokens"], "300")
            self.assertEqual(timing[0]["avg_total_tokens"], "100.0")
            self.assertEqual(calls[0]["sample_ids"], ["1", "3"])
            self.assertTrue(str(calls[0]["output_root"]).endswith("smoke"))
            self.assertEqual(
                stats_summary["decision_by_label"]["vul"],
                {"accepted": 2, "rejected": 0, "review": 1, "excluded": 0},
            )
            self.assertEqual(
                stats_summary["decision_by_label"]["nonvul"],
                {"accepted": 0, "rejected": 0, "review": 0, "excluded": 0},
            )
            self.assertEqual(
                stats_summary["arvex_error_counts"],
                {"A": 2, "R": 0, "V": 1, "Ex": 0, "Error": 0},
            )
            self.assertEqual(stats_summary["error_count"], 0)
            self.assertEqual(
                stats_summary["token_usage_by_agent"][0]["total_tokens"], 300
            )
            self.assertTrue((run_dir / "stats" / "outcome_overview.png").stat().st_size > 0)
            self.assertTrue((run_dir / "stats" / "workflow_health.png").stat().st_size > 0)
            self.assertIn("stats_summary", summary["outputs"])
            self.assertIn("outcome_overview_png", summary["outputs"])
            self.assertIn("workflow_health_png", summary["outputs"])
            self.assertIn("dataset_records_jsonl", summary["outputs"])
            self.assertTrue((run_dir / "error_summary.csv").is_file())
            self.assertIn("error_summary_csv", summary["outputs"])
            self.assertIn("run_log", summary["outputs"])
            self.assertIn("live_status", summary["outputs"])
            live_status = json.loads(
                Path(summary["outputs"]["live_status"]).read_text(encoding="utf-8")
            )
            run_log = Path(summary["outputs"]["run_log"]).read_text(encoding="utf-8")
            self.assertEqual(live_status["status"], "completed")
            self.assertEqual(live_status["overall"]["completed"], 3)
            self.assertIn("event=rolling_dispatch_started", run_log)
            self.assertIn("event=shard_completed", run_log)
            self.assertIn(
                "event=run_finished status=completed "
                "reason=all_selected_samples_processed",
                run_log,
            )
            self.assertTrue(
                run_log.rstrip().endswith("outcomes=A:2,R:0,V:1,Ex:0,Error:0")
            )

            export_summary = export_annotation_run_dataset(
                run_dir=run_dir,
                output_path=tmp_path / "hf_dataset_accepted",
                policy="accepted-only",
            )
            exported = load_from_disk(str(tmp_path / "hf_dataset_accepted"))
            self.assertTrue(export_summary["ok"])
            self.assertEqual(export_summary["input_records"], 3)
            self.assertEqual(export_summary["exported_records"], 2)
            self.assertEqual(exported.num_rows, 2)
            self.assertEqual([str(value) for value in exported["id"]], ["1", "4"])

    def test_resume_skips_complete_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            def fake_batch(**kwargs):
                rows = kwargs["rows"]
                result_jsonl = kwargs["result_jsonl"]
                dataset_records_jsonl = kwargs["dataset_records_jsonl"]
                result_jsonl.parent.mkdir(parents=True, exist_ok=True)
                with result_jsonl.open("w", encoding="utf-8") as handle:
                    for row in rows:
                        handle.write(
                            json.dumps(
                                {
                                    "id": str(row["id"]),
                                    "execution": "completed",
                                    "decision": "accepted",
                                    "stop_node": "fake",
                                    "workflow": [{"step": 1, "agent": "fake", "output": {}}],
                                }
                            )
                        )
                        handle.write("\n")
                _write_export_records(dataset_records_jsonl, rows)
                return {"ok": True, "processed": len(rows), "error_count": 0}

            with (
                patch("diagvul.annotate.runs.run.load_from_disk", return_value=FakeDataset()),
                patch(
                    "diagvul.annotate.runs.run.run_annotation_workflow_rolling",
                    side_effect=_rolling_fake(fake_batch),
                ),
            ):
                first = run_annotation_run(
                    config=_fake_config(tmp_path),
                    run_root=tmp_path / "runs",
                    run_id="resume",
                    limit=3,
                    shard_size=2,
                )

            self.assertEqual(first["executed_shards"], 2)

            with (
                patch("diagvul.annotate.runs.run.load_from_disk", return_value=FakeDataset()),
                patch(
                    "diagvul.annotate.runs.run.run_annotation_workflow_rolling",
                    side_effect=AssertionError("complete shards should be skipped"),
                ),
            ):
                resumed = run_annotation_run(
                    config=_fake_config(tmp_path),
                    run_root=tmp_path / "runs",
                    run_id="resume",
                    limit=3,
                    shard_size=2,
                    resume=True,
                )

            self.assertTrue(resumed["ok"])
            self.assertEqual(resumed["executed_shards"], 0)
            self.assertEqual(resumed["skipped_shards"], 2)
            resumed_status = json.loads(
                (tmp_path / "logs" / "resume.status.json").read_text(encoding="utf-8")
            )
            self.assertEqual(resumed_status["attempt"], 2)
            self.assertEqual(resumed_status["overall"]["completed"], 3)

    def test_repeated_resume_keeps_completed_shard_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            first_calls = 0

            def first_attempt(**kwargs):
                nonlocal first_calls
                first_calls += 1
                if first_calls == 2:
                    raise KeyboardInterrupt()
                rows = kwargs["rows"]
                result_jsonl = kwargs["result_jsonl"]
                result_jsonl.parent.mkdir(parents=True, exist_ok=True)
                with result_jsonl.open("w", encoding="utf-8") as handle:
                    for row in rows:
                        handle.write(
                            json.dumps(
                                {
                                    "id": str(row["id"]),
                                    "execution": "completed",
                                    "decision": "accepted",
                                    "stop_node": "fake",
                                    "workflow": [],
                                }
                            )
                            + "\n"
                        )
                _write_export_records(kwargs["dataset_records_jsonl"], rows)
                return {
                    "ok": True,
                    "processed": len(rows),
                    "error_count": 0,
                    "timing": [
                        {
                            "agent": "fake",
                            "model": "fake-model",
                            "calls": len(rows),
                            "total_ms": 246.0,
                            "avg_ms": 123.0,
                        }
                    ],
                }

            with (
                patch(
                    "diagvul.annotate.runs.run.load_from_disk",
                    return_value=FakeDataset(),
                ),
                patch(
                    "diagvul.annotate.runs.run.run_annotation_workflow_rolling",
                    side_effect=_rolling_fake(first_attempt),
                ),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    run_annotation_run(
                        config=_fake_config(tmp_path),
                        run_root=tmp_path / "runs",
                        run_id="repeat-resume",
                        limit=4,
                        shard_size=2,
                        progress_enabled=False,
                        run_log_enabled=False,
                    )

            state_path = tmp_path / "runs" / "repeat-resume" / "run_state.json"
            first_state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(len(first_state["shard_states"]), 0)

            with (
                patch(
                    "diagvul.annotate.runs.run.load_from_disk",
                    return_value=FakeDataset(),
                ),
                patch(
                    "diagvul.annotate.runs.run.run_annotation_workflow_rolling",
                    side_effect=KeyboardInterrupt(),
                ),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    run_annotation_run(
                        config=_fake_config(tmp_path),
                        run_root=tmp_path / "runs",
                        run_id="repeat-resume",
                        limit=4,
                        shard_size=2,
                        resume=True,
                        progress_enabled=False,
                        run_log_enabled=False,
                    )

            second_state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(len(second_state["shard_states"]), 1)
            self.assertEqual(second_state["shard_states"][0]["shard_id"], 0)
            self.assertEqual(second_state["shard_states"][0]["status"], "skipped_complete")

    def test_circuit_breaker_aborts_later_shards_and_keeps_partial_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            calls: list[list[str]] = []

            def fake_batch(**kwargs):
                rows = kwargs["rows"]
                result_jsonl = kwargs["result_jsonl"]
                dataset_records_jsonl = kwargs["dataset_records_jsonl"]
                calls.append([str(row["id"]) for row in rows])
                result_jsonl.parent.mkdir(parents=True, exist_ok=True)
                with result_jsonl.open("w", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "id": str(rows[0]["id"]),
                                "execution": "completed",
                                "decision": "accepted",
                                "stop_node": "fake",
                                "workflow": [{"step": 1, "agent": "fake", "output": {}}],
                            }
                        )
                    )
                    handle.write("\n")
                _write_export_records(dataset_records_jsonl, [rows[0]])
                return {
                    "status": "aborted_circuit_breaker",
                    "ok": False,
                    "processed": 1,
                    "error_count": 1,
                    "decision_counts": {"accepted": 1},
                    "errors": [
                        {
                            "sample_id": str(rows[1]["id"]),
                            "agent_role": "fake",
                            "error_type": "InvalidAgentOutput",
                            "message": "missing field",
                        }
                    ],
                    "circuit_breaker": {
                        "enabled": True,
                        "tripped": True,
                        "reason": "signature_error_density",
                        "processed_at_trip": 1,
                        "error_count_at_trip": 1,
                        "unprocessed_count": len(rows) - 1,
                    },
                }

            with (
                patch("diagvul.annotate.runs.run.load_from_disk", return_value=FakeDataset()),
                patch(
                    "diagvul.annotate.runs.run.run_annotation_workflow_rolling",
                    side_effect=_rolling_fake(fake_batch),
                ),
            ):
                summary = run_annotation_run(
                    config=_fake_config(tmp_path),
                    run_root=tmp_path / "runs",
                    run_id="abort",
                    shard_size=2,
                )

            run_dir = tmp_path / "runs" / "abort"
            run_state = json.loads((run_dir / "run_state.json").read_text(encoding="utf-8"))
            all_results = _jsonl(run_dir / "all_results.jsonl")

            self.assertFalse(summary["ok"])
            self.assertEqual(summary["status"], "aborted_circuit_breaker")
            self.assertEqual(summary["executed_shards"], 2)
            self.assertEqual(summary["processed_samples"], 1)
            self.assertEqual(summary["unprocessed_samples"], 3)
            self.assertEqual(summary["aborted_shard_id"], 0)
            self.assertEqual(calls, [["1", "2"]])
            self.assertEqual([record["id"] for record in all_results], ["1"])
            self.assertEqual(run_state["status"], "aborted_circuit_breaker")
            self.assertEqual(run_state["shard_states"][0]["status"], "aborted_circuit_breaker")
            self.assertEqual(run_state["circuit_breaker"]["reason"], "signature_error_density")
            abort_status = json.loads(
                (tmp_path / "logs" / "abort.status.json").read_text(encoding="utf-8")
            )
            self.assertEqual(abort_status["status"], "aborted_circuit_breaker")

    def test_observability_can_be_disabled_for_a_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            def fake_batch(**kwargs):
                row = kwargs["rows"][0]
                result_jsonl = kwargs["result_jsonl"]
                result_jsonl.parent.mkdir(parents=True, exist_ok=True)
                result_jsonl.write_text(
                    json.dumps(
                        {
                            "id": str(row["id"]),
                            "execution": "completed",
                            "decision": "accepted",
                            "stop_node": "fake",
                            "workflow": [],
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                _write_export_records(kwargs["dataset_records_jsonl"], [row])
                return {"ok": True, "processed": 1, "error_count": 0}

            with (
                patch("diagvul.annotate.runs.run.load_from_disk", return_value=FakeDataset()),
                patch(
                    "diagvul.annotate.runs.run.run_annotation_workflow_rolling",
                    side_effect=_rolling_fake(fake_batch),
                ),
            ):
                summary = run_annotation_run(
                    config=_fake_config(tmp_path),
                    run_root=tmp_path / "runs",
                    run_id="no-observability",
                    limit=1,
                    shard_size=1,
                    progress_enabled=False,
                    run_log_enabled=False,
                )

            self.assertTrue(summary["ok"])
            self.assertNotIn("run_log", summary["outputs"])
            self.assertNotIn("live_status", summary["outputs"])
            self.assertFalse((tmp_path / "logs").exists())


if __name__ == "__main__":
    unittest.main()
