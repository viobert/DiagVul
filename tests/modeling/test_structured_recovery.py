from __future__ import annotations

import asyncio
import io
import json
import logging
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from diagvul.modeling.infer.bindings.structured_vulnerability import (
    StructuredLiveMetrics,
    StructuredVulnerabilityArtifactAdapter,
)
from diagvul.modeling.infer.config import load_task_config
from diagvul.modeling.infer.online_label import (
    cached_preflight_selected_rows,
    execute_sample,
    failure_audit_path,
    load_task_prompt,
    model_io_sample_path,
    preflight_selected_rows,
    writer,
)
from diagvul.modeling.infer.recovery import SingleCorrectionPolicy
from diagvul.modeling.infer.strategies import (
    ChatPreparationContext,
    StrategyResponse,
    get_scoring_strategy,
)
from diagvul.modeling.infer.transport import (
    PlanExecution,
    RequestExecutionAudit,
    TransportExecutionError,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASK_PATH = (
    PROJECT_ROOT / "configs/modeling/infer/tasks/structured_vulnerability_single_issue.toml"
)
VALID_OUTPUT = {
    "vulnerability": "VUL",
    "issues": [
        {
            "lines": [1, 2],
            "cwe": ["CWE-787", "CWE-119", "CWE-120"],
        }
    ],
}
INVALID_OUTPUT = {
    "vulnerability": "VUL",
    "issues": [
        {
            "lines": [4],
            "cwe": ["CWE-787", "CWE-119", "CWE-120"],
        }
    ],
}
SECOND_INVALID_OUTPUT = {
    "vulnerability": "VUL",
    "issues": [
        {
            "lines": [5],
            "cwe": ["CWE-787", "CWE-119", "CWE-120"],
        }
    ],
}


def compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class CountingTokenizer:
    """Deterministic chat tokenizer exposing the number of protocol messages."""

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize,
        add_generation_prompt,
        continue_final_message=False,
        **kwargs,
    ):
        del continue_final_message, kwargs
        if not tokenize or not add_generation_prompt:
            raise AssertionError("test tokenizer expects a generation prompt")
        return list(range(len(messages) * 10))


class NoMetrics:
    display = ("noop",)

    def add(self, record):
        raise AssertionError(
            f"infrastructure failure must not update metrics: {record!r}"
        )

    def snapshot(self):
        return {"noop": None}


def response_payload(
    raw_text: str,
    *,
    prompt_tokens: int,
    capture_prompt: bool = False,
    response_id: str = "chatcmpl-test",
) -> dict:
    payload = {
        "id": response_id,
        "model": "structured-model",
        "system_fingerprint": "vllm-structured-test",
        "choices": [
            {
                "message": {"content": raw_text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 5,
            "total_tokens": prompt_tokens + 5,
        },
    }
    if capture_prompt:
        payload["prompt_text"] = f"rendered-prompt-{prompt_tokens}"
        payload["prompt_token_ids"] = list(range(prompt_tokens))
    return payload


def execution(
    raw_text: str,
    *,
    prompt_tokens: int,
    attempts: int = 1,
    capture_prompt: bool = False,
    response_id: str = "chatcmpl-test",
) -> PlanExecution:
    return PlanExecution(
        responses=(
            StrategyResponse(
                "generate",
                response_payload(
                    raw_text,
                    prompt_tokens=prompt_tokens,
                    capture_prompt=capture_prompt,
                    response_id=response_id,
                ),
            ),
        ),
        request_audits=(
            RequestExecutionAudit(
                request_key="generate",
                attempts=attempts,
                request_id=f"client-{response_id}",
                response_header_request_id=f"server-{response_id}",
                http_status=200,
            ),
        ),
    )


class StructuredExecutionFixture:
    def setUp(self):
        self.task = load_task_config(TASK_PATH, PROJECT_ROOT)
        self.initial_messages = self.task.prompt.lock.render(
            {"code": "int f(int *p) {\n    return p[4];\n}"}
        ).as_chat_messages()
        self.tokenizer = CountingTokenizer()
        strategy = get_scoring_strategy(self.task.strategy_id)
        self.prepared = strategy.prepare(
            tokenizer=self.tokenizer,
            task=self.task,
            chat_context=ChatPreparationContext(
                candidate_messages=tuple(self.initial_messages),
                chat_template_kwargs={"enable_thinking": False},
                effective_protocol_kind="official_chat_template",
            ),
        )
        self.temp = tempfile.TemporaryDirectory()
        output_path = Path(self.temp.name) / "run" / "predictions.jsonl"
        output_path.parent.mkdir(parents=True)
        self.config = SimpleNamespace(
            task=self.task,
            experiment_version="structured-test-v1",
            run_id="structured-recovery-test",
            served_model_name="structured-model",
            model_revision="model-revision",
            tokenizer_revision="tokenizer-revision",
            model_manifest_sha256="a" * 64,
            seed=0,
            base_url="http://127.0.0.1:8000",
            data_parallel_size=1,
            retries=3,
            retryable_status_codes=frozenset({429, 500, 503}),
            retry_base_seconds=0.0,
            output_path=output_path,
        )
        self.adapter = StructuredVulnerabilityArtifactAdapter(
            config=self.config,
            strategy_id=self.prepared.strategy_id,
            protocol_id=self.prepared.output_protocol.protocol_id,
        )
        self.policy = SingleCorrectionPolicy(
            correction_prompt=self.task.correction_prompt.lock,
            tokenizer=self.tokenizer,
            chat_template_kwargs={"enable_thinking": False},
            generation_max_tokens=self.task.generation.max_tokens,
            max_model_len=10_000,
            max_issues=1,
            max_lines_per_issue=10,
            cwe_count=3,
        )

    def tearDown(self):
        self.temp.cleanup()

    def row(self, *, selection_position: int = 1) -> dict:
        return {
            "id": "sample-1",
            "source_id": "source-1",
            "split": "test",
            "dataset_index": 7,
            "selection_position": selection_position,
            "expected_prompt_tokens": 20,
            "model_manifest_canonical_sha256": "b" * 64,
            "effective_chat_protocol_sha256": "c" * 64,
            "server_environment_sha256": "d" * 64,
            "server_environment_canonical_sha256": "e" * 64,
            "client_environment_canonical_sha256": "f" * 64,
            "server_tokenization_canary_sha256": "1" * 64,
            "hf_overrides_sha256": "2" * 64,
        }

    def execute(self, side_effect, *, selection_position: int = 1):
        with patch(
            "diagvul.modeling.infer.online_label.execute_request_plan",
            new_callable=AsyncMock,
        ) as mocked:
            mocked.side_effect = side_effect
            output = asyncio.run(
                execute_sample(
                    object(),
                    config=self.config,
                    row=self.row(selection_position=selection_position),
                    messages=self.initial_messages,
                    prepared_strategy=self.prepared,
                    artifact_adapter=self.adapter,
                    sample_context={
                        "line_count": 3,
                        "expected_prompt_tokens": 20,
                    },
                    recovery_policy=self.policy,
                )
            )
        return output, mocked

    def persist(
        self,
        outputs,
        *,
        expected_total: int,
        resume: bool,
        live_metrics,
    ):
        async def exercise():
            queue = asyncio.Queue()
            for output in outputs:
                await queue.put(output)
            await queue.put(None)
            logger = logging.getLogger("test.structured_recovery.writer")
            logger.handlers.clear()
            logger.addHandler(logging.NullHandler())
            return await writer(
                queue,
                self.config.output_path,
                worker_count=1,
                resume=resume,
                flush_every=1,
                progress_every=1,
                expected_total=expected_total,
                initial_completed=0,
                initial_system_fingerprint=None,
                logger=logger,
                live_metrics=live_metrics,
                progress_stream=io.StringIO(),
            )

        return asyncio.run(exercise())


class StructuredRecoveryTests(StructuredExecutionFixture, unittest.TestCase):
    def test_valid_first_pass_executes_exactly_one_protocol_round(self):
        output, mocked = self.execute(
            [execution(compact(VALID_OUTPUT), prompt_tokens=20)]
        )

        self.assertEqual(mocked.await_count, 1)
        self.assertTrue(output.writable)
        self.assertEqual(output.outcome_status, "valid_prediction")
        row = output.artifact_row
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["protocol_round_count"], 1)
        self.assertEqual(row["transport_attempts"], 1)
        self.assertFalse(row["correction_attempted"])
        self.assertFalse(row["correction_succeeded"])
        self.assertEqual(
            [attempt["round"] for attempt in row["protocol_attempts"]],
            ["initial"],
        )

    def test_invalid_then_valid_executes_two_rounds_and_keeps_http_attempts_separate(self):
        output, mocked = self.execute(
            [
                execution(
                    compact(INVALID_OUTPUT),
                    prompt_tokens=20,
                    attempts=2,
                    response_id="initial",
                ),
                execution(
                    compact(VALID_OUTPUT),
                    prompt_tokens=40,
                    attempts=3,
                    response_id="corrected",
                ),
            ]
        )

        self.assertEqual(mocked.await_count, 2)
        row = output.artifact_row
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["protocol_round_count"], 2)
        self.assertEqual(row["transport_attempts"], 5)
        self.assertFalse(row["first_pass_valid"])
        self.assertTrue(row["final_valid"])
        self.assertTrue(row["correction_attempted"])
        self.assertTrue(row["correction_succeeded"])
        self.assertEqual(
            [attempt["transport"]["attempts"] for attempt in row["protocol_attempts"]],
            [2, 3],
        )
        second_plan = mocked.await_args_list[1].kwargs["plan"]
        second_messages = second_plan.requests[0].body["messages"]
        self.assertEqual([message["role"] for message in second_messages], [
            "system",
            "user",
            "assistant",
            "user",
        ])
        self.assertEqual(second_messages[2]["content"], compact(INVALID_OUTPUT))
        self.assertIn("line_out_of_range", second_messages[3]["content"])
        self.assertNotIn("int f", second_messages[3]["content"])

    def test_invalid_then_invalid_is_a_durable_final_observation(self):
        output, mocked = self.execute(
            [
                execution(compact(INVALID_OUTPUT), prompt_tokens=20),
                execution(compact(SECOND_INVALID_OUTPUT), prompt_tokens=40),
            ]
        )

        self.assertEqual(mocked.await_count, 2)
        self.assertTrue(output.writable)
        self.assertEqual(output.outcome_status, "invalid_prediction")
        row = output.artifact_row
        self.assertEqual(row["status"], "invalid_prediction")
        self.assertFalse(row["final_valid"])
        self.assertIsNone(row["prediction"])
        self.assertEqual(row["protocol_round_count"], 2)
        self.assertTrue(row["correction_attempted"])
        self.assertFalse(row["correction_succeeded"])
        self.assertEqual(
            [attempt["raw_output"] for attempt in row["protocol_attempts"]],
            [compact(INVALID_OUTPUT), compact(SECOND_INVALID_OUTPUT)],
        )

    def test_invalid_json_is_corrected_as_a_protocol_observation(self):
        output, mocked = self.execute(
            [
                execution("not-json", prompt_tokens=20),
                execution(compact(VALID_OUTPUT), prompt_tokens=40),
            ]
        )

        self.assertEqual(mocked.await_count, 2)
        self.assertTrue(output.writable)
        self.assertEqual(output.outcome_status, "valid_prediction")
        row = output.artifact_row
        self.assertEqual(row["status"], "ok")
        self.assertTrue(row["correction_attempted"])
        self.assertTrue(row["correction_succeeded"])
        self.assertEqual(row["protocol_round_count"], 2)
        self.assertEqual(
            row["protocol_attempts"][0]["validation_errors"][0]["code"],
            "invalid_json",
        )

    def test_correction_transport_failure_keeps_completed_raw_but_is_not_writable(self):
        correction_failure = TransportExecutionError(
            "retry_exhausted",
            "ReadTimeout: correction timed out",
            body=None,
            http_status=None,
            request_id="correction-attempt-3",
            response_header_request_id=None,
            attempts=3,
            request_key="generate",
        )
        output, mocked = self.execute(
            [
                execution(
                    compact(INVALID_OUTPUT),
                    prompt_tokens=20,
                    attempts=2,
                ),
                correction_failure,
            ],
            selection_position=0,
        )

        self.assertEqual(mocked.await_count, 2)
        self.assertFalse(output.writable)
        self.assertEqual(output.outcome_status, "infrastructure_error")
        row = output.artifact_row
        self.assertEqual(row["status"], "error")
        self.assertEqual(row["failed_round"], "corrective_retry")
        self.assertTrue(row["correction_attempted"])
        self.assertEqual(row["protocol_round_count"], 1)
        self.assertEqual(row["transport_attempts"], 5)
        self.assertEqual(
            row["protocol_attempts"][0]["raw_output"],
            compact(INVALID_OUTPUT),
        )
        self.assertEqual(
            row["failure"]["transport"]["attempts"],
            3,
        )

        async def persist_failure():
            queue = asyncio.Queue()
            await queue.put(output)
            await queue.put(None)
            logger = logging.getLogger("test.structured_recovery.failure_audit")
            logger.handlers.clear()
            logger.addHandler(logging.NullHandler())
            with self.assertRaisesRegex(
                RuntimeError,
                "stopped on the first unsuccessful response",
            ):
                await writer(
                    queue,
                    self.config.output_path,
                    worker_count=1,
                    resume=False,
                    flush_every=1,
                    progress_every=1,
                    expected_total=1,
                    initial_completed=0,
                    initial_system_fingerprint=None,
                    logger=logger,
                    live_metrics=NoMetrics(),
                    progress_stream=io.StringIO(),
                )

        asyncio.run(persist_failure())
        self.assertEqual(
            self.config.output_path.read_text(encoding="utf-8"),
            "",
        )
        audit_rows = [
            json.loads(line)
            for line in failure_audit_path(self.config.output_path)
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(len(audit_rows), 1)
        self.assertEqual(
            audit_rows[0]["failed_round"],
            "corrective_retry",
        )
        self.assertEqual(
            audit_rows[0]["protocol_attempts"][0]["raw_output"],
            compact(INVALID_OUTPUT),
        )

    def test_preflight_cache_misses_when_correction_prompt_identity_drifts(self):
        cache_config = SimpleNamespace(
            expected_dataset_fingerprint="structured-dataset-fingerprint",
            split="test",
            tokenizer_revision="structured-tokenizer-revision",
            chat_template_kwargs={"enable_thinking": False},
            thinking_enabled=False,
            max_model_len=10_000,
            tmp_root=Path(self.temp.name) / "cache",
            task=self.task,
        )
        dataset = [
            {
                "id": "cache-sample",
                "source_id": "cache/source",
                "split": "test",
                "code": "int f(int *p) {\n    return p[4];\n}",
                "label": True,
                "info_vul": [{}],
            }
        ]
        prompts = load_task_prompt(self.task)
        logger = logging.getLogger("test.structured_recovery.preflight_cache")
        logger.handlers.clear()
        logger.addHandler(logging.NullHandler())
        cache_binding = {
            "model_manifest_sha256": "a" * 64,
            "effective_chat_protocol_sha256": "b" * 64,
        }

        initial = cached_preflight_selected_rows(
            dataset,
            cache_config,
            (0,),
            prompts,
            self.tokenizer,
            logger,
            self.policy,
            **cache_binding,
            rebuild=False,
        )
        drifted_lock = replace(
            self.policy.correction_prompt,
            source_sha256="0" * 64,
        )
        drifted_policy = replace(
            self.policy,
            correction_prompt=drifted_lock,
        )
        with patch(
            "diagvul.modeling.infer.online_label.preflight_selected_rows",
            wraps=preflight_selected_rows,
        ) as recalculated:
            drifted = cached_preflight_selected_rows(
                dataset,
                cache_config,
                (0,),
                prompts,
                self.tokenizer,
                logger,
                drifted_policy,
                **cache_binding,
                rebuild=False,
            )

        self.assertEqual(drifted, initial)
        self.assertEqual(recalculated.call_count, 1)
        cache_paths = list(
            (cache_config.tmp_root / "infer" / "token-preflight-cache").glob(
                "*.json"
            )
        )
        self.assertEqual(len(cache_paths), 2)

    def test_two_round_model_io_captures_both_real_requests_without_extra_calls(self):
        output, mocked = self.execute(
            [
                execution(
                    compact(INVALID_OUTPUT),
                    prompt_tokens=20,
                    capture_prompt=True,
                    response_id="initial-io",
                ),
                execution(
                    compact(VALID_OUTPUT),
                    prompt_tokens=40,
                    capture_prompt=True,
                    response_id="corrected-io",
                ),
            ],
            selection_position=0,
        )

        self.assertTrue(output.writable)
        self.assertEqual(mocked.await_count, 2)
        for call in mocked.await_args_list:
            body = call.kwargs["plan"].requests[0].body
            self.assertIs(body["return_prompt_text"], True)
            self.assertIs(body["return_token_ids"], True)
        path = model_io_sample_path(self.config.output_path)
        self.assertFalse(path.exists())
        payload = output.model_io_sample
        self.assertIsNotNone(payload)

        counts = self.persist(
            [output],
            expected_total=1,
            resume=False,
            live_metrics=StructuredLiveMetrics(),
        )

        self.assertEqual(counts["ok"], 1)
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["capture"]["additional_model_calls"], 0)
        self.assertEqual(payload["capture"]["protocol_round_count"], 2)
        self.assertEqual(
            [exchange["protocol_round"] for exchange in payload["exchanges"]],
            ["initial", "corrective_retry"],
        )
        self.assertEqual(
            [exchange["model_input"]["prompt_tokens"] for exchange in payload["exchanges"]],
            [20, 40],
        )
        self.assertEqual(payload["normalized_prediction"], output.artifact_row)

    def test_concurrent_failure_cannot_orphan_sample_io_and_same_run_resumes(self):
        position_zero, _ = self.execute(
            [
                execution(
                    compact(VALID_OUTPUT),
                    prompt_tokens=20,
                    capture_prompt=True,
                    response_id="position-zero",
                )
            ],
            selection_position=0,
        )
        failure = TransportExecutionError(
            "retry_exhausted",
            "ReadTimeout: concurrent request timed out",
            body=None,
            http_status=None,
            request_id="position-one-failed",
            response_header_request_id=None,
            attempts=3,
            request_key="generate",
        )
        position_one_failure, _ = self.execute(
            [failure],
            selection_position=1,
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "stopped on the first unsuccessful response",
        ):
            self.persist(
                [position_one_failure, position_zero],
                expected_total=2,
                resume=False,
                live_metrics=NoMetrics(),
            )

        sample_path = model_io_sample_path(self.config.output_path)
        self.assertFalse(sample_path.exists())
        self.assertEqual(
            self.config.output_path.read_text(encoding="utf-8"),
            "",
        )

        position_one_success, _ = self.execute(
            [
                execution(
                    compact(VALID_OUTPUT),
                    prompt_tokens=20,
                    response_id="position-one-resumed",
                )
            ],
            selection_position=1,
        )
        counts = self.persist(
            [position_one_success, position_zero],
            expected_total=2,
            resume=True,
            live_metrics=StructuredLiveMetrics(),
        )

        self.assertEqual(counts["ok"], 2)
        rows = [
            json.loads(line)
            for line in self.config.output_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(
            [row["selection_position"] for row in rows],
            [0, 1],
        )
        captured = json.loads(sample_path.read_text(encoding="utf-8"))
        self.assertEqual(captured["normalized_prediction"], rows[0])


if __name__ == "__main__":
    unittest.main()
