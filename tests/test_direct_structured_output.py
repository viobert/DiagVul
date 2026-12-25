from __future__ import annotations

import json
import unittest

from langchain_core.messages import AIMessage

from diagvul.annotate.schema import CodeEvidenceCheckDecision
from diagvul.annotate.llm.structured_output import (
    DirectStructuredChatInvoker,
    DirectStructuredValidationError,
    RetryableStructuredSemanticError,
    StrictJsonObjectError,
    extract_json_object,
    parse_strict_json_object,
)


VALID_NON_VULNERABLE_JSON = (
    '{"decision":"non_vulnerable","findings":[],"evidence_lines":[],'
    '"missing_context":[],"reason":"No concrete issue is supported by the code."}'
)


class FakeJsonModel:
    def __init__(self, *, reject_json_object: bool = False) -> None:
        self.reject_json_object = reject_json_object
        self.calls: list[dict] = []

    def invoke(self, messages, config=None, **kwargs):
        self.calls.append({"messages": messages, "kwargs": kwargs, "config": config})
        if kwargs.get("response_format") and self.reject_json_object:
            raise ValueError("This response_format type is unavailable now")
        return AIMessage(content=VALID_NON_VULNERABLE_JSON)


class FakeRawResponse:
    def __init__(self, content: str | None = None) -> None:
        self.content = content or VALID_NON_VULNERABLE_JSON

    def model_dump(self, mode: str = "json"):
        return {
            "id": "chatcmpl-test",
            "model": "fake-direct-model",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": self.content,
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 8,
                "completion_tokens": 6,
                "total_tokens": 14,
            },
        }


class FakeDirectClient:
    def __init__(self, responses: list[str] | None = None) -> None:
        self.requests: list[dict] = []
        self.responses = list(responses or [])

    def create(self, **kwargs):
        self.requests.append(kwargs)
        content = self.responses.pop(0) if self.responses else None
        return FakeRawResponse(content)


class FakeDirectModel:
    def __init__(self, responses: list[str] | None = None) -> None:
        self.client = FakeDirectClient(responses)
        self.model_name = "fake-direct-model"
        self.temperature = 0.6
        self.max_tokens = 4000
        self.extra_body = {"thinking": {"type": "disabled"}}
        self.model_kwargs = {}


class LengthThenValidClient(FakeDirectClient):
    def create(self, **kwargs):
        self.requests.append(kwargs)
        if len(self.requests) == 1:
            response = FakeRawResponse()
            payload = response.model_dump()
            payload["choices"][0]["finish_reason"] = "length"
            payload["choices"][0]["message"]["content"] = None

            class LengthResponse:
                def model_dump(self, mode: str = "json"):
                    return payload

            return LengthResponse()
        return FakeRawResponse()


class LengthThenValidModel(FakeDirectModel):
    def __init__(self) -> None:
        super().__init__()
        self.client = LengthThenValidClient()


class FailingAsyncClient:
    async def create(self, **_kwargs):
        raise TimeoutError("provider returned no response")


class FailingAsyncDirectModel(FakeDirectModel):
    def __init__(self) -> None:
        super().__init__()
        self.async_client = FailingAsyncClient()


class FakeAsyncDirectClient:
    def __init__(self, responses: list[str] | None = None) -> None:
        self.requests: list[dict] = []
        self.responses = list(responses or [])

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        content = self.responses.pop(0) if self.responses else None
        return FakeRawResponse(content)


class FakeAsyncDirectModel(FakeDirectModel):
    def __init__(self, responses: list[str] | None = None) -> None:
        super().__init__(responses)
        self.async_client = FakeAsyncDirectClient(responses)


class InvalidThenTimeoutClient(FakeDirectClient):
    def create(self, **kwargs):
        self.requests.append(kwargs)
        if len(self.requests) == 1:
            return FakeRawResponse('{"decision":"invalid"}')
        raise TimeoutError("provider returned no second response")


class InvalidThenTimeoutAsyncClient:
    def __init__(self) -> None:
        self.requests: list[dict] = []

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        if len(self.requests) == 1:
            return FakeRawResponse('{"decision":"invalid"}')
        raise TimeoutError("provider returned no second response")


class InvalidThenTimeoutDirectModel(FakeDirectModel):
    def __init__(self) -> None:
        super().__init__()
        self.client = InvalidThenTimeoutClient()
        self.async_client = InvalidThenTimeoutAsyncClient()


class DirectStructuredOutputTests(unittest.TestCase):
    def test_extract_json_object_accepts_fenced_json(self) -> None:
        parsed = extract_json_object('```json\n{"ok": true}\n```')

        self.assertEqual(parsed, {"ok": True})

    def test_strict_json_object_accepts_only_one_standard_object(self) -> None:
        self.assertEqual(
            parse_strict_json_object('  {"ok": true}  '),
            {"ok": True},
        )

        invalid_values = [
            '```json\n{"ok": true}\n```',
            'answer: {"ok": true}',
            '{"ok": true} trailing',
            '[{"ok": true}]',
            '{"ok": true, "ok": false}',
            '{"value": NaN}',
        ]
        for value in invalid_values:
            with self.subTest(value=value), self.assertRaises(
                (json.JSONDecodeError, StrictJsonObjectError)
            ):
                parse_strict_json_object(value)

    def test_prompt_json_invoker_retries_fenced_output_without_response_format(self) -> None:
        model = FakeDirectModel(
            responses=[
                f"```json\n{VALID_NON_VULNERABLE_JSON}\n```",
                VALID_NON_VULNERABLE_JSON,
            ]
        )
        invoker = DirectStructuredChatInvoker(
            model=model,
            system_prompt="system",
            response_schema=CodeEvidenceCheckDecision,
            strategy="prompt_json",
            max_attempts=2,
        )

        result = invoker.invoke({"messages": [{"role": "user", "content": "inspect"}]})

        self.assertEqual(result["structured_response"].decision, "non_vulnerable")
        self.assertEqual(len(model.client.requests), 2)
        self.assertNotIn("response_format", model.client.requests[0])
        self.assertIn("Output Contract", model.client.requests[1]["messages"][-1]["content"])
        self.assertIn("prompt-json", result["structured_response_transport"])

    def test_json_object_invoker_validates_pydantic_response(self) -> None:
        model = FakeJsonModel()
        invoker = DirectStructuredChatInvoker(
            model=model,
            system_prompt="system",
            response_schema=CodeEvidenceCheckDecision,
            strategy="json_object",
        )

        result = invoker.invoke({"messages": [{"role": "user", "content": "inspect"}]})

        self.assertEqual(result["structured_response"].decision, "non_vulnerable")
        self.assertEqual(model.calls[0]["kwargs"]["response_format"], {"type": "json_object"})

    def test_json_schema_invoker_sends_json_schema_response_format(self) -> None:
        model = FakeJsonModel()
        invoker = DirectStructuredChatInvoker(
            model=model,
            system_prompt="system",
            response_schema=CodeEvidenceCheckDecision,
            strategy="json_schema",
        )

        result = invoker.invoke({"messages": [{"role": "user", "content": "inspect"}]})

        response_format = model.calls[0]["kwargs"]["response_format"]
        self.assertEqual(result["structured_response"].decision, "non_vulnerable")
        self.assertIn("json_schema strict", result["structured_response_transport"])
        self.assertEqual(response_format["type"], "json_schema")
        self.assertTrue(response_format["json_schema"]["strict"])
        schema = response_format["json_schema"]["schema"]
        self.assertFalse(schema["additionalProperties"])
        self.assertNotIn("schema_version", schema["properties"])
        self.assertIn("decision", schema["required"])
        self.assertNotIn(
            "# Supplied Structured Output Schema",
            model.calls[0]["messages"][-1].content,
        )

    def test_json_object_invoker_fails_when_provider_rejects_response_format(self) -> None:
        model = FakeJsonModel(reject_json_object=True)
        invoker = DirectStructuredChatInvoker(
            model=model,
            system_prompt="system",
            response_schema=CodeEvidenceCheckDecision,
            strategy="json_object",
        )

        with self.assertRaisesRegex(ValueError, "response_format=json_object"):
            invoker.invoke({"messages": [{"role": "user", "content": "inspect"}]})

        self.assertEqual(model.calls[0]["kwargs"]["response_format"], {"type": "json_object"})

    def test_direct_provider_request_includes_max_tokens(self) -> None:
        model = FakeDirectModel()
        invoker = DirectStructuredChatInvoker(
            model=model,
            system_prompt="system",
            response_schema=CodeEvidenceCheckDecision,
            strategy="json_object",
        )

        result = invoker.invoke({"messages": [{"role": "user", "content": "inspect"}]})

        self.assertEqual(result["structured_response"].decision, "non_vulnerable")
        self.assertEqual(len(result["raw_provider_responses"]), 1)
        self.assertEqual(result["raw_provider_responses"][0]["usage"]["total_tokens"], 14)
        self.assertEqual(model.client.requests[0]["temperature"], 0.6)
        self.assertEqual(model.client.requests[0]["max_tokens"], 4000)
        self.assertEqual(
            model.client.requests[0]["extra_body"],
            {"thinking": {"type": "disabled"}},
        )

    def test_direct_validation_retry_preserves_usage_for_every_attempt(self) -> None:
        model = FakeDirectModel(
            responses=[
                '{"decision":"invalid"}',
                VALID_NON_VULNERABLE_JSON,
            ]
        )
        invoker = DirectStructuredChatInvoker(
            model=model,
            system_prompt="system",
            response_schema=CodeEvidenceCheckDecision,
            strategy="json_object",
            max_attempts=2,
        )

        result = invoker.invoke({"messages": [{"role": "user", "content": "inspect"}]})

        self.assertEqual(result["structured_response"].decision, "non_vulnerable")
        self.assertEqual(len(result["raw_provider_requests"]), 2)
        self.assertEqual(len(result["raw_provider_responses"]), 2)
        self.assertIn(
            "Previous validation error",
            result["raw_provider_requests"][1]["messages"][-1]["content"],
        )
        self.assertEqual(
            [item["role"] for item in result["raw_provider_requests"][1]["messages"]],
            ["system", "user", "assistant", "user"],
        )
        self.assertEqual(
            result["raw_provider_requests"][1]["messages"][-2]["content"],
            '{"decision":"invalid"}',
        )
        self.assertEqual(
            sum(item["usage"]["total_tokens"] for item in result["raw_provider_responses"]),
            28,
        )

    def test_retryable_semantic_error_uses_existing_structured_attempt_budget(self) -> None:
        model = FakeDirectModel()
        invoker = DirectStructuredChatInvoker(
            model=model,
            system_prompt="system",
            response_schema=CodeEvidenceCheckDecision,
            strategy="prompt_json",
            max_attempts=2,
        )
        validation_calls = 0

        def validate(_value) -> None:
            nonlocal validation_calls
            validation_calls += 1
            if validation_calls == 1:
                raise RetryableStructuredSemanticError(
                    "Line number out of range: line=99, valid_range=1..3."
                )

        result = invoker.invoke(
            {"messages": [{"role": "user", "content": "inspect"}]},
            semantic_validator=validate,
        )

        self.assertEqual(result["structured_response"].decision, "non_vulnerable")
        self.assertEqual(validation_calls, 2)
        self.assertEqual(len(model.client.requests), 2)
        self.assertIn(
            "valid_range=1..3",
            model.client.requests[1]["messages"][-1]["content"],
        )
        self.assertNotIn("semantic_validator", model.client.requests[0])

    def test_output_limit_retry_starts_over_without_replaying_null_content(self) -> None:
        model = LengthThenValidModel()
        invoker = DirectStructuredChatInvoker(
            model=model,
            system_prompt="system",
            response_schema=CodeEvidenceCheckDecision,
            strategy="prompt_json",
            max_attempts=2,
        )

        result = invoker.invoke({"messages": [{"role": "user", "content": "inspect"}]})

        self.assertEqual(result["structured_response"].decision, "non_vulnerable")
        retry_messages = model.client.requests[1]["messages"]
        self.assertEqual(
            [item["role"] for item in retry_messages], ["system", "user", "user"]
        )
        self.assertIn("reached the output limit", retry_messages[-1]["content"])

    def test_direct_validation_exhaustion_preserves_every_request_and_response(self) -> None:
        model = FakeDirectModel(
            responses=[
                '{"decision":"invalid-one"}',
                '{"decision":"invalid-two"}',
            ]
        )
        invoker = DirectStructuredChatInvoker(
            model=model,
            system_prompt="system",
            response_schema=CodeEvidenceCheckDecision,
            strategy="json_object",
            max_attempts=2,
        )

        with self.assertRaises(DirectStructuredValidationError) as raised:
            invoker.invoke({"messages": [{"role": "user", "content": "inspect"}]})

        error = raised.exception
        self.assertEqual(len(error.raw_provider_requests), 2)
        self.assertEqual(len(error.raw_provider_responses), 2)
        self.assertEqual(error.raw_provider_requests[0]["messages"][0]["role"], "system")
        self.assertEqual(error.raw_provider_requests[0]["messages"][1]["content"], "inspect")
        self.assertIn("Previous validation error", error.raw_provider_requests[1]["messages"][-1]["content"])
        self.assertEqual(error.raw_provider_responses[-1]["usage"]["total_tokens"], 14)

    def test_transport_failure_after_invalid_response_preserves_prior_sync_history(
        self,
    ) -> None:
        invoker = DirectStructuredChatInvoker(
            model=InvalidThenTimeoutDirectModel(),
            system_prompt="system",
            response_schema=CodeEvidenceCheckDecision,
            strategy="prompt_json",
            max_attempts=2,
        )

        with self.assertRaises(TimeoutError) as raised:
            invoker.invoke({"messages": [{"role": "user", "content": "inspect"}]})

        error = raised.exception
        self.assertEqual(len(error.raw_provider_requests), 2)
        self.assertEqual(len(error.raw_provider_responses), 1)
        self.assertIn(
            "Previous validation error",
            error.raw_provider_requests[-1]["messages"][-1]["content"],
        )
        self.assertEqual(error.raw_provider_responses[0]["usage"]["total_tokens"], 14)


class DirectStructuredOutputAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_retryable_semantic_error_is_retried_async(self) -> None:
        model = FakeAsyncDirectModel()
        invoker = DirectStructuredChatInvoker(
            model=model,
            system_prompt="system",
            response_schema=CodeEvidenceCheckDecision,
            strategy="prompt_json",
            max_attempts=2,
        )
        validation_calls = 0

        def validate(_value) -> None:
            nonlocal validation_calls
            validation_calls += 1
            if validation_calls == 1:
                raise RetryableStructuredSemanticError(
                    "Line number out of range: line=99, valid_range=1..3."
                )

        result = await invoker.ainvoke(
            {"messages": [{"role": "user", "content": "inspect"}]},
            semantic_validator=validate,
        )

        self.assertEqual(result["structured_response"].decision, "non_vulnerable")
        self.assertEqual(validation_calls, 2)
        self.assertEqual(len(model.async_client.requests), 2)
        self.assertIn(
            "valid_range=1..3",
            model.async_client.requests[1]["messages"][-1]["content"],
        )

    async def test_transport_failure_preserves_raw_provider_request(self) -> None:
        invoker = DirectStructuredChatInvoker(
            model=FailingAsyncDirectModel(),
            system_prompt="system",
            response_schema=CodeEvidenceCheckDecision,
            strategy="prompt_json",
            max_attempts=2,
        )

        with self.assertRaises(TimeoutError) as raised:
            await invoker.ainvoke(
                {"messages": [{"role": "user", "content": "inspect"}]}
            )

        requests = raised.exception.raw_provider_requests
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["messages"][0]["role"], "system")
        self.assertEqual(requests[0]["messages"][1]["content"], "inspect")

    async def test_transport_failure_after_invalid_response_preserves_prior_history(
        self,
    ) -> None:
        invoker = DirectStructuredChatInvoker(
            model=InvalidThenTimeoutDirectModel(),
            system_prompt="system",
            response_schema=CodeEvidenceCheckDecision,
            strategy="prompt_json",
            max_attempts=2,
        )

        with self.assertRaises(TimeoutError) as raised:
            await invoker.ainvoke(
                {"messages": [{"role": "user", "content": "inspect"}]}
            )

        error = raised.exception
        self.assertEqual(len(error.raw_provider_requests), 2)
        self.assertEqual(len(error.raw_provider_responses), 1)
        self.assertIn(
            "Previous validation error",
            error.raw_provider_requests[-1]["messages"][-1]["content"],
        )
        self.assertEqual(error.raw_provider_responses[0]["usage"]["total_tokens"], 14)


if __name__ == "__main__":
    unittest.main()
