from __future__ import annotations

import unittest

from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel

from diagvul.annotate.llm.agents import create_structured_agent
from diagvul.annotate.llm.structured_output import (
    INVALID_TOOL_CALL_RECOVERY_MARKER,
    MISSING_STRUCTURED_OUTPUT_RECOVERY_MARKER,
)


class FakeDecision(BaseModel):
    value: str


class ToolCapableFakeModel(GenericFakeChatModel):
    def bind_tools(self, _tools, **_kwargs):
        return self


def invalid_call(call_id: str, *, error: str = "Extra data") -> AIMessage:
    return AIMessage(
        content="",
        invalid_tool_calls=[
            {
                "id": call_id,
                "name": "FakeDecision",
                "args": '{"value":"bad"}}',
                "error": error,
            }
        ],
    )


def valid_call(call_id: str = "call-valid") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "id": call_id,
                "name": "FakeDecision",
                "args": {"value": "ok"},
                "type": "tool_call",
            }
        ],
    )


class StructuredOutputRecoveryTests(unittest.TestCase):
    def build_agent(
        self,
        messages: list[AIMessage],
        *,
        max_model_calls: int = 3,
        runtime_tools: list | None = None,
    ):
        return create_structured_agent(
            model=ToolCapableFakeModel(messages=iter(messages)),
            system_prompt="Return the requested structured response.",
            response_schema=FakeDecision,
            max_model_calls=max_model_calls,
            runtime_tools=runtime_tools,
        )

    def test_recovers_invalid_json_with_paired_error_tool_message(self) -> None:
        malformed = AIMessage(
            content="",
            invalid_tool_calls=[
                invalid_call("call-a", error="bad a").invalid_tool_calls[0],
                invalid_call("call-b", error="bad b").invalid_tool_calls[0],
            ],
        )
        result = self.build_agent([malformed, valid_call()]).invoke(
            {"messages": [{"role": "user", "content": "respond"}]}
        )

        self.assertEqual(result["structured_response"].value, "ok")
        recovery_messages = [
            message
            for message in result["messages"]
            if isinstance(message, ToolMessage)
            and message.additional_kwargs.get(INVALID_TOOL_CALL_RECOVERY_MARKER)
        ]
        self.assertEqual(
            {message.tool_call_id for message in recovery_messages},
            {"call-a", "call-b"},
        )
        self.assertTrue(all(message.status == "error" for message in recovery_messages))
        self.assertIn("bad a", recovery_messages[0].content)

    def test_model_call_limit_caps_malformed_output_recovery(self) -> None:
        agent = self.build_agent(
            [invalid_call("call-1"), invalid_call("call-2"), valid_call()],
            max_model_calls=2,
        )

        with self.assertRaisesRegex(ModelCallLimitExceededError, r"run limit \(2/2\)"):
            agent.invoke({"messages": [{"role": "user", "content": "respond"}]})

    def test_missing_tool_call_id_fails_without_retrying(self) -> None:
        malformed = AIMessage(
            content="",
            invalid_tool_calls=[
                {
                    "id": None,
                    "name": "FakeDecision",
                    "args": "{bad",
                    "error": "invalid JSON",
                }
            ],
        )
        agent = self.build_agent([malformed, valid_call()])

        with self.assertRaisesRegex(ValueError, "without tool_call_id"):
            agent.invoke({"messages": [{"role": "user", "content": "respond"}]})

    def test_schema_valid_plain_json_finishes_without_retry(self) -> None:
        result = self.build_agent(
            [AIMessage(content='{"value":"ok"}')],
        ).invoke({"messages": [{"role": "user", "content": "respond"}]})

        self.assertEqual(result["structured_response"].value, "ok")
        self.assertEqual(
            len(
                [
                    message
                    for message in result["messages"]
                    if isinstance(message, AIMessage)
                ]
            ),
            1,
        )

    def test_non_json_plain_text_gets_explicit_tool_call_instruction(self) -> None:
        result = self.build_agent(
            [AIMessage(content="not structured JSON"), valid_call()],
        ).invoke({"messages": [{"role": "user", "content": "respond"}]})

        self.assertEqual(result["structured_response"].value, "ok")
        reminders = [
            message
            for message in result["messages"]
            if isinstance(message, HumanMessage)
            and message.additional_kwargs.get(
                MISSING_STRUCTURED_OUTPUT_RECOVERY_MARKER
            )
        ]
        self.assertEqual(len(reminders), 1)
        self.assertIn("do not return plain text", reminders[0].content)

    def test_model_call_limit_caps_schema_validation_retries(self) -> None:
        schema_invalid = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call-invalid-schema",
                    "name": "FakeDecision",
                    "args": {"wrong_field": "value"},
                    "type": "tool_call",
                }
            ],
        )
        agent = self.build_agent(
            [schema_invalid, schema_invalid, valid_call()],
            max_model_calls=2,
        )

        with self.assertRaisesRegex(ModelCallLimitExceededError, r"run limit \(2/2\)"):
            agent.invoke({"messages": [{"role": "user", "content": "respond"}]})

    def test_valid_tool_strategy_output_does_not_add_recovery_message(self) -> None:
        result = self.build_agent([valid_call()]).invoke(
            {"messages": [{"role": "user", "content": "respond"}]}
        )

        self.assertEqual(result["structured_response"].value, "ok")
        self.assertFalse(
            any(
                isinstance(message, ToolMessage)
                and message.additional_kwargs.get(INVALID_TOOL_CALL_RECOVERY_MARKER)
                for message in result["messages"]
            )
        )

    def test_unknown_tool_call_is_paired_before_structured_retry(self) -> None:
        unknown = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call-unknown",
                    "name": "list_active_roots",
                    "args": {},
                    "type": "tool_call",
                }
            ],
        )
        result = self.build_agent([unknown, valid_call()]).invoke(
            {"messages": [{"role": "user", "content": "respond"}]}
        )

        recovery = [
            message
            for message in result["messages"]
            if isinstance(message, ToolMessage)
            and message.tool_call_id == "call-unknown"
        ]
        self.assertEqual(len(recovery), 1)
        self.assertEqual(recovery[0].status, "error")
        self.assertIn("not available", recovery[0].content)

    def test_mixed_valid_and_invalid_calls_receive_all_tool_replies(self) -> None:
        mixed = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call-schema-invalid",
                    "name": "FakeDecision",
                    "args": {"wrong_field": "value"},
                    "type": "tool_call",
                }
            ],
            invalid_tool_calls=[
                {
                    "id": "call-json-invalid",
                    "name": "FakeDecision",
                    "args": '{"value":',
                    "error": "invalid JSON",
                }
            ],
        )
        result = self.build_agent([mixed, valid_call()]).invoke(
            {"messages": [{"role": "user", "content": "respond"}]}
        )

        replied_ids = {
            message.tool_call_id
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        }
        self.assertIn("call-schema-invalid", replied_ids)
        self.assertIn("call-json-invalid", replied_ids)

    def test_valid_structured_call_can_finish_after_pairing_invalid_sibling(self) -> None:
        mixed = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call-valid",
                    "name": "FakeDecision",
                    "args": {"value": "ok"},
                    "type": "tool_call",
                }
            ],
            invalid_tool_calls=[
                {
                    "id": "call-invalid-sibling",
                    "name": "FakeDecision",
                    "args": '{"value":',
                    "error": "invalid JSON",
                }
            ],
        )
        result = self.build_agent([mixed]).invoke(
            {"messages": [{"role": "user", "content": "respond"}]}
        )

        self.assertEqual(result["structured_response"].value, "ok")
        self.assertTrue(
            any(
                isinstance(message, ToolMessage)
                and message.tool_call_id == "call-invalid-sibling"
                for message in result["messages"]
            )
        )

    def test_mixed_runtime_and_invalid_calls_execute_runtime_tool(self) -> None:
        @tool
        def echo(value: str) -> str:
            """Return the provided value."""
            return value

        mixed = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call-runtime",
                    "name": "echo",
                    "args": {"value": "ok"},
                    "type": "tool_call",
                }
            ],
            invalid_tool_calls=[
                {
                    "id": "call-invalid",
                    "name": "FakeDecision",
                    "args": '{"value":',
                    "error": "invalid JSON",
                }
            ],
        )
        result = self.build_agent(
            [mixed, valid_call()],
            runtime_tools=[echo],
        ).invoke({"messages": [{"role": "user", "content": "respond"}]})

        replies = {
            message.tool_call_id: message
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        }
        self.assertEqual(replies["call-runtime"].content, "ok")
        self.assertEqual(replies["call-invalid"].status, "error")


if __name__ == "__main__":
    unittest.main()
