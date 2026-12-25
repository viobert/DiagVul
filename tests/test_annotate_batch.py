from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from diagvul.annotate.runs.batch import (
    AnnotationCheckpointGroup,
    CwePreflightTimeoutError,
    _await_with_wall_clock_timeout,
    run_annotation_workflow_batch,
    run_annotation_workflow_rolling,
    run_annotation_workflow_rows,
)
from diagvul.annotate.config import CircuitBreakerConfig
from diagvul.annotate.runs.circuit_breaker import ShardCircuitBreaker


def _circuit_breaker_config() -> CircuitBreakerConfig:
    return CircuitBreakerConfig(
        min_processed=500,
        consecutive_errors=500,
        signature_errors=30,
        signature_error_rate=0.25,
        total_error_rate=0.30,
    )


def _sample(sample_id: int) -> dict:
    return {
        "id": sample_id,
        "source_id": f"fake/{sample_id}",
        "split": "all",
        "project": "fake",
        "cwe_id": ["CWE-787"],
        "code": "int f(void) { return 0; }",
        "fixed_code": "",
        "lines": [1],
        "description": "fake",
        "label": True,
    }


class FakeDataset:
    def __init__(self) -> None:
        self.rows = [_sample(1), _sample(2)]
        self.num_rows = len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


class ShardCircuitBreakerThresholdTests(unittest.TestCase):
    def test_consecutive_errors_trip_at_500_not_before(self) -> None:
        breaker = ShardCircuitBreaker(_circuit_breaker_config())
        failure = {
            "ok": False,
            "errors": [
                {
                    "sample_id": "probe",
                    "agent_role": "probe_agent",
                    "error_type": "InvalidAgentOutput",
                    "message": "invalid structured output",
                }
            ],
        }

        for _ in range(499):
            breaker.observe(failure)
        self.assertFalse(breaker.tripped)

        breaker.observe(failure)
        self.assertTrue(breaker.tripped)
        self.assertEqual(breaker.trip["reason"], "consecutive_errors")
        self.assertEqual(breaker.trip["processed_at_trip"], 500)
        self.assertEqual(breaker.trip["consecutive_error_count_at_trip"], 500)

    def test_structured_output_text_cannot_masquerade_as_fatal_model_error(self) -> None:
        breaker = ShardCircuitBreaker(_circuit_breaker_config())
        breaker.observe(
            {
                "ok": False,
                "error": {
                    "sample_id": "129762",
                    "agent_role": "patch_generator",
                    "error_type": "AgentInvocationError",
                    "message": (
                        "Agent invocation failed: model=Kimi-K2.7-Code, "
                        "error_type=DirectStructuredValidationError, "
                        "message=raw code says target may not exist yet"
                    ),
                },
            }
        )
        self.assertFalse(breaker.tripped)

    def test_wrapped_authentication_error_remains_fatal(self) -> None:
        breaker = ShardCircuitBreaker(_circuit_breaker_config())
        breaker.observe(
            {
                "ok": False,
                "error": {
                    "sample_id": "probe",
                    "agent_role": "probe_agent",
                    "error_type": "AgentInvocationError",
                    "message": (
                        "Agent invocation failed: model=test, "
                        "error_type=AuthenticationError, message=invalid api key"
                    ),
                },
            }
        )
        self.assertTrue(breaker.tripped)
        self.assertEqual(breaker.trip["reason"], "fatal_error")


class FakeManyDataset:
    def __init__(self, count: int) -> None:
        self.rows = [_sample(index) for index in range(1, count + 1)]
        self.num_rows = len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


class FakeApp:
    def __init__(self, runtime: object | None = None) -> None:
        self.runtime = runtime
        self.invoked_ids: list[str] = []

    def invoke(self, payload: dict, config: dict) -> dict:
        sample = payload["sample"]
        sample_id = str(sample["id"])
        if sample_id == "1":
            raise AssertionError("batch workflow should use async graph invocation")
        return self._state(payload)

    async def ainvoke(self, payload: dict, config: dict) -> dict:
        sample = payload["sample"]
        sample_id = str(sample["id"])
        self.invoked_ids.append(sample_id)
        if sample_id == "1":
            await asyncio.sleep(0.05)
        return self._state(payload)

    def _state(self, payload: dict) -> dict:
        sample = payload["sample"]
        sample_id = str(sample["id"])
        run = {
            "schema_version": "flow4.annotation_workflow_agent_run.v1",
            "sample_id": sample_id,
            "route": "vul_annotation",
            "workflow_mode": payload["workflow_mode"],
            "agent_role": "annotation_summarizer",
            "model": "fake",
            "api_profile": "fake",
            "started_at": "2026-06-22T00:00:00+00:00",
            "finished_at": "2026-06-22T00:00:01+00:00",
            "duration_ms": 1000.0,
            "provider_wait_ms": 0.0,
            "token_usage": {
                "status": "available",
                "model_calls": 2,
                "usage_available_calls": 2,
                "usage_missing_calls": 0,
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 120,
            },
            "transport_metrics": {
                "logical_requests": 2,
                "physical_attempts": 3,
                "transport_retries": 1,
                "failed_attempts": 1,
                "retry_wait_ms": 2.5,
            },
            "structured_response": {
                "status": "accept",
                "final_lines": [1],
                "final_cwe_id": ["CWE-787"],
                "line_confidence": "high",
                "cwe_confidence": "high",
                "reason": "fake accepted issue",
            },
        }
        observer = getattr(self.runtime, "observer", None)
        if observer is not None:
            observer(run)
        return {
            "sample": sample,
            "sample_id": sample_id,
            "label": True,
            "route": "vul_annotation",
            "workflow_mode": payload["workflow_mode"],
            "agent_roles": ["annotation_summarizer"],
            "evidence_profile": {"sample_id": sample_id},
            "contexts": {},
            "agent_runs": [run],
            "review_queue": [],
            "agent_errors": [],
            "errors": [],
            "annotation_summary": {"structured_response": run["structured_response"]},
            "execution": "completed",
            "decision": "accepted",
            "stop_node": "annotation_summarizer",
        }


class FakeRuntime:
    def __init__(self) -> None:
        self._observer = ContextVar("fake_agent_run_observer", default=None)

    @property
    def observer(self):
        return self._observer.get()

    def set_agent_run_observer(self, observer) -> None:
        self._observer.set(observer)


def _fake_annotated_record(*, sample: dict, **_kwargs) -> dict:
    return {
        "id": sample["id"],
        "source_id": sample["source_id"],
        "split": sample["split"],
        "project": sample["project"],
        "code": sample["code"],
        "fixed_code": "int f(void) { return 1; }",
        "label": True,
        "info_vul": [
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
        ],
        "info_nonvul": [],
    }


class FailingApp:
    async def ainvoke(self, payload: dict, config: dict) -> dict:
        await asyncio.sleep(0.01)
        raise RuntimeError("invalid api key")


class AnnotateBatchTests(unittest.TestCase):
    def test_rolling_dispatch_fills_workers_across_physical_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            config = SimpleNamespace(
                input_path=Path("fake_dataset"),
                output_root=tmp_path / "out",
                cwe=SimpleNamespace(
                    method="traversal",
                    artifacts_dir=tmp_path,
                    view_id="1000",
                    version="4.20",
                    index_path=tmp_path,
                    metadata_path=tmp_path,
                ),
                api_profiles={},
                runtime=SimpleNamespace(
                    node_timeout_seconds=1,
                    circuit_breaker=_circuit_breaker_config(),
                ),
                model_profile_max_concurrency=lambda: {},
            )
            fake_runtime = FakeRuntime()
            events: list[tuple[str, str]] = []

            class LongTailApp(FakeApp):
                async def ainvoke(self, payload: dict, config: dict) -> dict:
                    sample_id = str(payload["sample"]["id"])
                    events.append(("start", sample_id))
                    await asyncio.sleep(0.08 if sample_id == "1" else 0.005)
                    events.append(("finish", sample_id))
                    return self._state(payload)

            groups = [
                AnnotationCheckpointGroup(
                    group_id=0,
                    rows=[_sample(1), _sample(2)],
                    result_jsonl=tmp_path / "shard_00000" / "results.jsonl",
                    dataset_records_jsonl=(
                        tmp_path / "shard_00000" / "dataset_records.jsonl"
                    ),
                    resume_result_records=[],
                    resume_dataset_records=[],
                ),
                AnnotationCheckpointGroup(
                    group_id=1,
                    rows=[_sample(3), _sample(4)],
                    result_jsonl=tmp_path / "shard_00001" / "results.jsonl",
                    dataset_records_jsonl=(
                        tmp_path / "shard_00001" / "dataset_records.jsonl"
                    ),
                    resume_result_records=[],
                    resume_dataset_records=[],
                ),
            ]
            with (
                patch("diagvul.annotate.runs.batch.ProviderRegistry", return_value=object()),
                patch(
                    "diagvul.annotate.runs.batch.AnnotationWorkflowRuntime",
                    return_value=fake_runtime,
                ),
                patch(
                    "diagvul.annotate.runs.batch.build_annotation_workflow_graph",
                    return_value=LongTailApp(fake_runtime),
                ),
                patch("diagvul.annotate.runs.batch.CweGraph.load", return_value=object()),
                patch(
                    "diagvul.annotate.runs.batch.build_annotated_dataset_record",
                    side_effect=_fake_annotated_record,
                ),
            ):
                summary = run_annotation_workflow_rolling(
                    config=config,
                    checkpoint_groups=groups,
                    workflow_mode="full",
                    max_workers=2,
                )

            self.assertLess(
                events.index(("start", "3")),
                events.index(("finish", "1")),
            )
            self.assertEqual(
                [
                    json.loads(line)["id"]
                    for line in groups[0].result_jsonl.read_text().splitlines()
                ],
                ["2", "1"],
            )
            self.assertEqual(
                {
                    json.loads(line)["id"]
                    for line in groups[1].result_jsonl.read_text().splitlines()
                },
                {"3", "4"},
            )
            self.assertEqual(summary["processed"], 4)
            self.assertEqual(
                set(summary["checkpoint_group_summaries"]),
                {"0", "1"},
            )

    def test_wall_clock_wrapper_preserves_inner_timeout_type(self) -> None:
        async def fail_inside() -> None:
            raise TimeoutError("inner node timeout")

        async def invoke() -> None:
            await _await_with_wall_clock_timeout(
                fail_inside(),
                timeout_seconds=1,
                timeout_error=CwePreflightTimeoutError(
                    timeout_seconds=1,
                ),
            )

        with self.assertRaisesRegex(TimeoutError, "inner node timeout") as raised:
            asyncio.run(invoke())
        self.assertIs(type(raised.exception), TimeoutError)

    def test_sample_outputs_stream_as_futures_complete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            result_jsonl = tmp_path / "results.jsonl"
            dataset_output = tmp_path / "hf_dataset_annotated"
            trace_root = tmp_path / "traces"
            config = SimpleNamespace(
                input_path=Path("fake_dataset"),
                output_root=tmp_path / "out",
                cwe=SimpleNamespace(
                    method="traversal",
                    artifacts_dir=tmp_path,
                    view_id="1000",
                    version="4.20",
                    index_path=tmp_path,
                    metadata_path=tmp_path,
                ),
                api_profiles={},
                runtime=SimpleNamespace(
                    node_timeout_seconds=1,
                    nonvul_assessment_mode="gated",
                    circuit_breaker=_circuit_breaker_config(),
                ),
                model_profile_max_concurrency=lambda: {},
            )
            fake_runtime = FakeRuntime()
            second_sample_written = asyncio.Event()

            class CompletionControlledApp(FakeApp):
                async def ainvoke(self, payload: dict, config: dict) -> dict:
                    if str(payload["sample"]["id"]) == "1":
                        # The first sample cannot finish until the second result
                        # is visibly on disk, regardless of scheduler speed.
                        await asyncio.wait_for(second_sample_written.wait(), timeout=2)
                    return self._state(payload)

            def trace_report(sample_context: dict, **_kwargs) -> Path:
                if sample_context["sample_id"] == "2":
                    checkpoint = [json.loads(line) for line in result_jsonl.read_text().splitlines()]
                    self.assertEqual([record["id"] for record in checkpoint], ["2"])
                    second_sample_written.set()
                return trace_root / f"sample_{sample_context['sample_id']}" / "workflow_report.md"

            with (
                patch("diagvul.annotate.runs.batch.load_from_disk", return_value=FakeDataset()),
                patch("diagvul.annotate.runs.batch.ProviderRegistry", return_value=object()),
                patch("diagvul.annotate.runs.batch.AnnotationWorkflowRuntime", return_value=fake_runtime),
                patch(
                    "diagvul.annotate.runs.batch.build_annotation_workflow_graph",
                    return_value=CompletionControlledApp(fake_runtime),
                ),
                patch("diagvul.annotate.runs.batch.CweGraph.load", return_value=object()),
                patch(
                    "diagvul.annotate.runs.batch.build_evidence_profile",
                    side_effect=lambda sample, **_: {
                        "sample_id": str(sample["id"]),
                        "label": True,
                    },
                ),
                patch(
                    "diagvul.annotate.runs.batch.build_contexts",
                    return_value={
                        "route": "vul_annotation",
                        "agent_roles": ["annotation_summarizer"],
                        "annotation_summarizer": {},
                    },
                ),
                patch("diagvul.annotate.runs.batch.write_incremental_agent_debug_artifact"),
                patch("diagvul.annotate.runs.batch.write_annotation_workflow_debug_artifacts") as write_trace,
                patch(
                    "diagvul.annotate.runs.batch.build_annotated_dataset_record",
                    side_effect=_fake_annotated_record,
                ),
                patch("diagvul.annotate.runs.batch.write_annotated_dataset") as write_dataset,
            ):
                write_trace.side_effect = trace_report
                write_dataset.return_value = {"rows": 2}

                summary = run_annotation_workflow_batch(
                    config=config,
                    start=0,
                    limit=2,
                    workflow_mode="full",
                    max_workers=2,
                    trace_output=trace_root,
                    agent_io_mode="pretty",
                    dataset_output=dataset_output,
                    result_jsonl=result_jsonl,
                )

            lines = [json.loads(line) for line in result_jsonl.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(summary["outcome_counts"]["error"], 0)
            self.assertEqual([line["id"] for line in lines], ["2", "1"])
            self.assertEqual(write_trace.call_count, 2)
            self.assertEqual(
                write_trace.call_args.kwargs["agent_io_mode"],
                "pretty",
            )
            records = write_dataset.call_args.kwargs["records"]
            self.assertEqual([record["id"] for record in records], [1, 2])
            self.assertEqual(summary["outputs"]["result_jsonl"], str(result_jsonl))
            self.assertEqual(
                summary["decision_counts"],
                {"accepted": 2, "rejected": 0, "review": 0, "excluded": 0},
            )
            self.assertEqual(
                summary["outcome_counts"],
                {
                    "accepted": 2,
                    "rejected": 0,
                    "review": 0,
                    "excluded": 0,
                    "error": 0,
                },
            )
            self.assertEqual(summary["timing"][0]["calls"], 2)
            self.assertEqual(summary["timing"][0]["model_calls"], 4)
            self.assertEqual(summary["timing"][0]["physical_attempts"], 6)
            self.assertEqual(summary["timing"][0]["transport_retries"], 2)
            self.assertEqual(
                summary["timing"][0]["transport_failed_attempts"],
                2,
            )
            self.assertEqual(summary["timing"][0]["transport_retry_wait_ms"], 5.0)
            self.assertEqual(summary["timing"][0]["total_tokens"], 240)
            self.assertEqual(summary["timing"][0]["avg_total_tokens"], 120.0)
            self.assertEqual(len(summary["outputs"]["trace_reports"]), 2)
            self.assertEqual(summary["outputs"]["agent_io_mode"], "pretty")

    def test_partial_resume_reuses_paired_result_and_dataset_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            result_jsonl = tmp_path / "results.jsonl"
            dataset_jsonl = tmp_path / "dataset_records.jsonl"
            config = SimpleNamespace(
                input_path=Path("fake_dataset"),
                output_root=tmp_path / "out",
                cwe=SimpleNamespace(
                    method="traversal",
                    artifacts_dir=tmp_path,
                    view_id="1000",
                    version="4.20",
                    index_path=tmp_path,
                    metadata_path=tmp_path,
                ),
                api_profiles={},
                runtime=SimpleNamespace(
                    node_timeout_seconds=1,
                    circuit_breaker=_circuit_breaker_config(),
                ),
                model_profile_max_concurrency=lambda: {},
            )
            usage = {
                "status": "available",
                "model_calls": 2,
                "usage_available_calls": 2,
                "usage_missing_calls": 0,
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 120,
            }
            transport = {
                "logical_requests": 2,
                "physical_attempts": 3,
                "transport_retries": 1,
                "failed_attempts": 1,
                "retry_wait_ms": 2.5,
            }
            resumed_result = {
                "id": "1",
                "execution": "completed",
                "decision": "accepted",
                "stop_node": "annotation_summarizer",
                "workflow": [
                    {
                        "step": 1,
                        "agent": "annotation_summarizer",
                        "token_usage": usage,
                        "output": {"status": "accept"},
                    }
                ],
                "node_metrics": [
                    {
                        "step": 1,
                        "agent": "annotation_summarizer",
                        "status": "ok",
                        "model": "fake",
                        "duration_ms": 1000.0,
                        "token_usage": usage,
                        "transport_metrics": transport,
                    }
                ],
                "substage_metrics": [],
            }
            resumed_dataset = _fake_annotated_record(sample=_sample(1))
            fake_runtime = FakeRuntime()
            fake_app = FakeApp(fake_runtime)

            with (
                patch("diagvul.annotate.runs.batch.ProviderRegistry", return_value=object()),
                patch(
                    "diagvul.annotate.runs.batch.AnnotationWorkflowRuntime",
                    return_value=fake_runtime,
                ),
                patch(
                    "diagvul.annotate.runs.batch.build_annotation_workflow_graph",
                    return_value=fake_app,
                ),
                patch("diagvul.annotate.runs.batch.CweGraph.load", return_value=object()),
                patch(
                    "diagvul.annotate.runs.batch.build_annotated_dataset_record",
                    side_effect=_fake_annotated_record,
                ),
            ):
                summary = run_annotation_workflow_rows(
                    config=config,
                    rows=[_sample(1), _sample(2)],
                    workflow_mode="full",
                    max_workers=2,
                    dataset_records_jsonl=dataset_jsonl,
                    result_jsonl=result_jsonl,
                    resume_result_records=[resumed_result],
                    resume_dataset_records=[resumed_dataset],
                )

            result_rows = [
                json.loads(line)
                for line in result_jsonl.read_text(encoding="utf-8").splitlines()
            ]
            dataset_rows = [
                json.loads(line)
                for line in dataset_jsonl.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(fake_app.invoked_ids, ["2"])
            self.assertEqual([row["id"] for row in result_rows], ["1", "2"])
            self.assertEqual([str(row["id"]) for row in dataset_rows], ["1", "2"])
            self.assertEqual(summary["processed"], 2)
            self.assertEqual(summary["resumed_samples"], 1)
            self.assertEqual(summary["executed_samples"], 1)
            self.assertEqual(summary["decision_counts"]["accepted"], 2)
            self.assertEqual(summary["timing"][0]["calls"], 2)
            self.assertEqual(summary["timing"][0]["total_tokens"], 240)

    def test_fatal_error_trips_shard_circuit_breaker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            result_jsonl = tmp_path / "results.jsonl"
            config = SimpleNamespace(
                input_path=Path("fake_dataset"),
                output_root=tmp_path / "out",
                cwe=SimpleNamespace(
                    method="traversal",
                    artifacts_dir=tmp_path,
                    view_id="1000",
                    version="4.20",
                    index_path=tmp_path,
                    metadata_path=tmp_path,
                ),
                api_profiles={},
                runtime=SimpleNamespace(
                    node_timeout_seconds=1,
                    circuit_breaker=_circuit_breaker_config(),
                ),
                model_profile_max_concurrency=lambda: {},
            )
            fake_runtime = FakeRuntime()

            with (
                patch("diagvul.annotate.runs.batch.load_from_disk", return_value=FakeManyDataset(25)),
                patch("diagvul.annotate.runs.batch.ProviderRegistry", return_value=object()),
                patch("diagvul.annotate.runs.batch.AnnotationWorkflowRuntime", return_value=fake_runtime),
                patch(
                    "diagvul.annotate.runs.batch.build_annotation_workflow_graph",
                    return_value=FailingApp(),
                ),
            ):
                summary = run_annotation_workflow_batch(
                    config=config,
                    start=0,
                    limit=25,
                    workflow_mode="vulnerability_review",
                    max_workers=4,
                    result_jsonl=result_jsonl,
                )

            lines = [
                json.loads(line)
                for line in result_jsonl.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertFalse(summary["ok"])
            self.assertEqual(summary["status"], "aborted_circuit_breaker")
            self.assertTrue(summary["circuit_breaker"]["tripped"])
            self.assertEqual(summary["circuit_breaker"]["reason"], "fatal_error")
            self.assertLess(summary["processed"], 25)
            self.assertEqual(len(lines), summary["processed"])
            self.assertGreater(summary["circuit_breaker"]["unprocessed_count"], 0)

if __name__ == "__main__":
    unittest.main()
