from __future__ import annotations

import asyncio
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from diagvul.annotate.config import ModelProfile, StructuredOutputConfig
from diagvul.annotate.llm.providers import build_chat_model
from diagvul.annotate.llm.transport_trace import (
    TracedHttpxClient,
    TracedAsyncHttpxClient,
    TransportAttemptRecorder,
    capture_transport_attempts,
    instrument_async_httpx_client,
    instrument_httpx_client,
)


class AnnotateProvidersTests(unittest.TestCase):
    def test_injected_plain_clients_are_instrumented(self) -> None:
        sync_client = instrument_httpx_client(
            httpx.Client(
                transport=httpx.MockTransport(lambda _request: httpx.Response(200))
            )
        )
        async_client = instrument_async_httpx_client(
            httpx.AsyncClient(
                transport=httpx.MockTransport(lambda _request: httpx.Response(200))
            )
        )
        sync_recorder = TransportAttemptRecorder()
        async_recorder = TransportAttemptRecorder()

        async def invoke_async() -> None:
            with capture_transport_attempts(async_recorder):
                await async_client.get("https://example.invalid/v1/models")
            await async_client.aclose()

        try:
            with capture_transport_attempts(sync_recorder):
                sync_client.get("https://example.invalid/v1/models")
            asyncio.run(invoke_async())
        finally:
            sync_client.close()

        self.assertEqual(sync_recorder.summary()["physical_attempts"], 1)
        self.assertEqual(async_recorder.summary()["physical_attempts"], 1)

    def test_transport_trace_distinguishes_physical_retry(self) -> None:
        responses = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal responses
            responses += 1
            if responses == 1:
                return httpx.Response(
                    502,
                    headers={"retry-after-ms": "1"},
                    json={"error": {"message": "temporary upstream failure"}},
                )
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "test-model",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "{}"},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                },
            )

        profile = ModelProfile(
            name="test",
            api_profile="test-api",
            provider_kind="openai_compatible",
            model="test-model",
            base_url="https://example.invalid/v1",
            api_key_value="test-api-key",
            api_key_source="test",
            temperature=None,
            request_timeout_seconds=30,
            transport_retries=1,
            max_concurrency=1,
            max_tokens=123,
            tool_calling=True,
            structured_output=StructuredOutputConfig(
                strategy="json_object",
                max_attempts=1,
            ),
            extra_body={},
            profile_path=Path("test.local.yaml"),
            api_profile_path=Path("api.local.yaml"),
        )
        http_client = TracedHttpxClient(transport=httpx.MockTransport(handler))
        http_async_client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _request: httpx.Response(200)),
        )
        model = build_chat_model(
            profile,
            http_client=http_client,
            http_async_client=http_async_client,
        )
        recorder = TransportAttemptRecorder()
        try:
            with capture_transport_attempts(recorder):
                model.root_client.chat.completions.create(
                    model="test-model",
                    messages=[{"role": "user", "content": "secret prompt"}],
                )
        finally:
            model.root_client.close()
            asyncio.run(model.root_async_client.close())

        self.assertEqual(responses, 2)
        summary = recorder.summary()
        self.assertEqual(summary["logical_requests"], 1)
        self.assertEqual(summary["physical_attempts"], 2)
        self.assertEqual(summary["transport_retries"], 1)
        self.assertEqual(summary["failed_attempts"], 1)
        self.assertGreaterEqual(summary["retry_wait_ms"], 0.0)
        self.assertEqual(recorder.attempts[0]["http_status"], 502)
        self.assertEqual(recorder.attempts[0]["status"], "http_error")
        self.assertEqual(recorder.attempts[1]["http_status"], 200)
        self.assertEqual(recorder.attempts[1]["transport_attempt"], 2)
        self.assertIsNotNone(recorder.attempts[1]["retry_wait_ms"])
        self.assertNotIn("secret prompt", str(recorder.attempts))

    def test_transport_trace_records_request_exception(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("read timed out", request=request)

        client = TracedHttpxClient(transport=httpx.MockTransport(handler))
        recorder = TransportAttemptRecorder()
        try:
            with self.assertRaises(httpx.ReadTimeout):
                with capture_transport_attempts(recorder):
                    client.get("https://example.invalid/v1/chat/completions")
        finally:
            client.close()

        self.assertEqual(recorder.summary()["physical_attempts"], 1)
        self.assertEqual(recorder.summary()["failed_attempts"], 1)
        self.assertEqual(recorder.attempts[0]["status"], "transport_error")
        self.assertEqual(recorder.attempts[0]["error_type"], "ReadTimeout")

    def test_requests_without_retry_header_are_distinct_logical_calls(self) -> None:
        client = TracedHttpxClient(
            transport=httpx.MockTransport(lambda _request: httpx.Response(200))
        )
        recorder = TransportAttemptRecorder()
        try:
            with capture_transport_attempts(recorder):
                client.get("https://example.invalid/v1/models")
                client.get("https://example.invalid/v1/models")
        finally:
            client.close()

        self.assertEqual(recorder.summary()["logical_requests"], 2)
        self.assertEqual(recorder.summary()["physical_attempts"], 2)
        self.assertEqual(recorder.summary()["transport_retries"], 0)

    def test_build_chat_model_omits_authorization_for_no_auth_provider(self) -> None:
        sync_headers: dict[str, str] = {}
        async_headers: dict[str, str] = {}

        def sync_handler(request: httpx.Request) -> httpx.Response:
            sync_headers.update(request.headers)
            return httpx.Response(200, json={"object": "list", "data": []})

        async def async_handler(request: httpx.Request) -> httpx.Response:
            async_headers.update(request.headers)
            return httpx.Response(200, json={"object": "list", "data": []})

        profile = ModelProfile(
            name="test",
            api_profile="test-api",
            provider_kind="openai_compatible",
            model="test-model",
            base_url="https://example.invalid/v1",
            api_key_value=None,
            api_key_source="none",
            temperature=None,
            request_timeout_seconds=30,
            transport_retries=0,
            max_concurrency=1,
            max_tokens=123,
            tool_calling=True,
            structured_output=StructuredOutputConfig(
                strategy="json_object",
                max_attempts=1,
            ),
            extra_body={},
            profile_path=Path("test.local.yaml"),
            api_profile_path=Path("api.local.yaml"),
        )
        http_client = httpx.Client(transport=httpx.MockTransport(sync_handler))
        http_async_client = httpx.AsyncClient(
            transport=httpx.MockTransport(async_handler),
        )

        model = build_chat_model(
            profile,
            require_api_key=True,
            http_client=http_client,
            http_async_client=http_async_client,
        )

        async def call_and_close_async_client() -> None:
            await model.root_async_client.models.list()
            await model.root_async_client.close()

        recorder = TransportAttemptRecorder()
        try:
            with capture_transport_attempts(recorder):
                model.root_client.models.list()
                asyncio.run(call_and_close_async_client())
        finally:
            model.root_client.close()

        self.assertNotIn("authorization", sync_headers)
        self.assertNotIn("authorization", async_headers)
        self.assertEqual(recorder.summary()["physical_attempts"], 2)

    def test_build_chat_model_omits_unset_temperature(self) -> None:
        profile = ModelProfile(
            name="test",
            api_profile="test-api",
            provider_kind="openai_compatible",
            model="test-model",
            base_url="https://example.invalid/v1",
            api_key_value="test-api-key",
            api_key_source="test",
            temperature=None,
            request_timeout_seconds=30,
            transport_retries=0,
            max_concurrency=1,
            max_tokens=123,
            tool_calling=True,
            structured_output=StructuredOutputConfig(
                strategy="json_object",
                max_attempts=1,
            ),
            extra_body={},
            profile_path=Path("test.local.yaml"),
            api_profile_path=Path("api.local.yaml"),
        )

        with patch("langchain_openai.ChatOpenAI") as chat_model:
            build_chat_model(profile, require_api_key=True)

        self.assertNotIn("temperature", chat_model.call_args.kwargs)

    def test_build_chat_model_passes_max_tokens_as_model_kwargs(self) -> None:
        profile = ModelProfile(
            name="test",
            api_profile="test-api",
            provider_kind="openai_compatible",
            model="test-model",
            base_url="https://example.invalid/v1",
            api_key_value="test-api-key",
            api_key_source="test",
            temperature=0.0,
            request_timeout_seconds=30,
            transport_retries=0,
            max_concurrency=1,
            max_tokens=123,
            tool_calling=True,
            structured_output=StructuredOutputConfig(
                strategy="json_object",
                max_attempts=1,
            ),
            extra_body={},
            profile_path=Path("test.local.yaml"),
            api_profile_path=Path("api.local.yaml"),
        )

        model = build_chat_model(profile, require_api_key=True)

        self.assertEqual(model.max_tokens, 123)


if __name__ == "__main__":
    unittest.main()
