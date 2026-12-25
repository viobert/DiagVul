from __future__ import annotations

import asyncio
import json
import math
import unittest

import httpx

from diagvul.modeling.infer.strategies import RequestPlan, StrategyRequest
from diagvul.modeling.infer.transport import (
    RequestExecutionAudit,
    TransportExecutionError,
    execute_request_plan,
)


class FakeResponse:
    def __init__(
        self,
        status_code: int,
        payload: object = None,
        *,
        text: str = "",
        request_id: str | None = "server-request",
        json_error: Exception | None = None,
    ) -> None:
        self.status_code = status_code
        self.payload = payload
        self.text = text
        self.headers = {} if request_id is None else {"x-request-id": request_id}
        self.json_error = json_error

    def json(self):
        if self.json_error is not None:
            raise self.json_error
        return self.payload


class SequencedClient:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, object]] = []

    async def post(self, endpoint, *, json, headers):
        self.calls.append({"endpoint": endpoint, "json": json, "headers": headers})
        if not self.outcomes:
            raise AssertionError("unexpected request")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def request_plan(*keys: str) -> RequestPlan:
    return RequestPlan(
        strategy_id="test.strategy.v1",
        requests=tuple(
            StrategyRequest(request_key=key, body={"branch": key}) for key in keys
        ),
        parse_context={},
    )


class RequestPlanTransportTest(unittest.TestCase):
    @staticmethod
    def execute(client, plan, **overrides):
        arguments = {
            "endpoint": "http://127.0.0.1:9000/v1/chat/completions",
            "plan": plan,
            "request_id_prefix": "run-test-7",
            "data_parallel_rank": 3,
            "retries": 3,
            "retryable_status_codes": frozenset({429, 503}),
            "retry_base_seconds": 0.5,
            "jitter": lambda low, high: low,
        }
        arguments.update(overrides)
        return asyncio.run(execute_request_plan(client, **arguments))

    def test_single_request_preserves_legacy_request_id_and_dp_header(self):
        client = SequencedClient(
            [FakeResponse(200, {"choices": []}, request_id="server-1")]
        )

        execution = self.execute(client, request_plan("score"))

        self.assertEqual(execution.attempts, 1)
        self.assertEqual(execution.request_id, "run-test-7-attempt-1")
        self.assertEqual(execution.response_header_request_id, "server-1")
        self.assertEqual(execution.http_status, 200)
        self.assertEqual(
            [
                (response.request_key, response.payload)
                for response in execution.responses
            ],
            [("score", {"choices": []})],
        )
        self.assertEqual(
            client.calls,
            [
                {
                    "endpoint": "http://127.0.0.1:9000/v1/chat/completions",
                    "json": {"branch": "score"},
                    "headers": {
                        "X-Request-Id": "run-test-7-attempt-1",
                        "X-data-parallel-rank": "3",
                    },
                }
            ],
        )

    def test_multi_request_retries_each_member_independently(self):
        timeout_request = httpx.Request("POST", "http://127.0.0.1:9000")
        client = SequencedClient(
            [
                FakeResponse(503, text="busy", request_id="retry-1"),
                FakeResponse(200, {"branch": "positive"}, request_id="ok-1"),
                httpx.ReadTimeout("slow", request=timeout_request),
                FakeResponse(200, {"branch": "negative"}, request_id="ok-2"),
            ]
        )
        sleeps: list[float] = []

        async def capture_sleep(delay: float) -> None:
            sleeps.append(delay)

        execution = self.execute(
            client,
            request_plan("positive", "negative"),
            sleep=capture_sleep,
        )

        self.assertEqual(execution.attempts, 4)
        self.assertEqual(sleeps, [0.5, 0.5])
        self.assertEqual(
            [call["headers"]["X-Request-Id"] for call in client.calls],
            [
                "run-test-7-request-positive-attempt-1",
                "run-test-7-request-positive-attempt-2",
                "run-test-7-request-negative-attempt-1",
                "run-test-7-request-negative-attempt-2",
            ],
        )
        self.assertEqual(
            [response.request_key for response in execution.responses],
            ["positive", "negative"],
        )
        self.assertEqual(execution.request_id, "run-test-7-request-negative-attempt-2")
        self.assertEqual(execution.response_header_request_id, "ok-2")
        self.assertEqual(
            execution.request_audits,
            (
                RequestExecutionAudit(
                    request_key="positive",
                    attempts=2,
                    request_id="run-test-7-request-positive-attempt-2",
                    response_header_request_id="ok-1",
                    http_status=200,
                ),
                RequestExecutionAudit(
                    request_key="negative",
                    attempts=2,
                    request_id="run-test-7-request-negative-attempt-2",
                    response_header_request_id="ok-2",
                    http_status=200,
                ),
            ),
        )

    def test_non_retryable_http_failure_preserves_response_facts(self):
        client = SequencedClient(
            [FakeResponse(400, text="context too long", request_id="bad-input")]
        )

        with self.assertRaises(TransportExecutionError) as caught:
            self.execute(client, request_plan("score"))

        error = caught.exception
        self.assertEqual(error.kind, "http_error")
        self.assertEqual(error.body, "context too long")
        self.assertEqual(error.http_status, 400)
        self.assertEqual(error.request_id, "run-test-7-attempt-1")
        self.assertEqual(error.response_header_request_id, "bad-input")
        self.assertEqual(error.attempts, 1)
        self.assertEqual(error.request_key, "score")
        self.assertEqual(len(client.calls), 1)

    def test_malformed_2xx_json_is_not_retried(self):
        decode_error = json.JSONDecodeError("invalid", "not-json", 0)
        client = SequencedClient(
            [
                FakeResponse(
                    200,
                    text="not-json",
                    request_id="bad-json",
                    json_error=decode_error,
                )
            ]
        )

        with self.assertRaises(TransportExecutionError) as caught:
            self.execute(client, request_plan("generate"))

        error = caught.exception
        self.assertEqual(error.kind, "invalid_json")
        self.assertEqual(error.body, "not-json")
        self.assertEqual(error.http_status, 200)
        self.assertEqual(error.response_header_request_id, "bad-json")
        self.assertEqual(error.attempts, 1)
        self.assertEqual(len(client.calls), 1)

    def test_retry_exhaustion_preserves_final_retryable_http_response(self):
        client = SequencedClient(
            [
                FakeResponse(429, text="first", request_id="rate-1"),
                FakeResponse(429, text="last", request_id="rate-2"),
            ]
        )
        sleeps: list[float] = []

        async def capture_sleep(delay: float) -> None:
            sleeps.append(delay)

        with self.assertRaises(TransportExecutionError) as caught:
            self.execute(
                client,
                request_plan("score"),
                retries=2,
                sleep=capture_sleep,
            )

        error = caught.exception
        self.assertEqual(error.kind, "retry_exhausted")
        self.assertEqual(error.body, "last")
        self.assertEqual(error.http_status, 429)
        self.assertEqual(error.request_id, "run-test-7-attempt-2")
        self.assertEqual(error.response_header_request_id, "rate-2")
        self.assertEqual(error.attempts, 2)
        self.assertEqual(sleeps, [0.5])

    def test_later_failure_preserves_completed_request_audits(self):
        client = SequencedClient(
            [
                FakeResponse(200, {"branch": "positive"}, request_id="ok-positive"),
                FakeResponse(400, text="bad negative", request_id="bad-negative"),
            ]
        )

        with self.assertRaises(TransportExecutionError) as caught:
            self.execute(client, request_plan("positive", "negative"))

        error = caught.exception
        self.assertEqual(error.kind, "http_error")
        self.assertEqual(error.request_key, "negative")
        self.assertEqual(error.attempts, 2)
        self.assertEqual(
            error.completed_request_audits,
            (
                RequestExecutionAudit(
                    request_key="positive",
                    attempts=1,
                    request_id="run-test-7-request-positive-attempt-1",
                    response_header_request_id="ok-positive",
                    http_status=200,
                ),
            ),
        )

    def test_success_payload_must_be_a_strict_json_object(self):
        invalid_payloads = (
            ["not", "an", "object"],
            {"score": math.nan},
            {1: "non-string-key"},
        )
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                client = SequencedClient(
                    [FakeResponse(200, payload, text="invalid-object")]
                )
                with self.assertRaises(TransportExecutionError) as caught:
                    self.execute(client, request_plan("score"))
                self.assertEqual(caught.exception.kind, "invalid_json")
                self.assertEqual(caught.exception.attempts, 1)


if __name__ == "__main__":
    unittest.main()
