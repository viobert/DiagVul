from __future__ import annotations

from diagvul.inference.protocols import (
    GPT_REASONING_CONTENT_STRATEGY,
    RAW_ASSISTANT_CONTENT_STRATEGY,
    extract_assistant_content,
)


def _choice(content: object, *, reasoning_content: object = None) -> dict:
    message = {"role": "assistant", "content": content}
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    return {"index": 0, "message": message, "finish_reason": "stop"}


def test_gpt_splits_one_complete_leading_think_block() -> None:
    raw = '<think>inspect bounds</think>\n\n{"vulnerability":"NOVUL","issues":[]}'

    result = extract_assistant_content(
        _choice(raw),
        model_id="gpt-5.6-sol",
        wire_protocol="openai_chat_completions",
    )

    assert result == {
        "strategy": GPT_REASONING_CONTENT_STRATEGY,
        "normalization_status": "split_inline_think_prefix",
        "normalization_applied": True,
        "raw_content": raw,
        "answer_content": '{"vulnerability":"NOVUL","issues":[]}',
        "reasoning_sources": ["inline_think_prefix"],
        "message_reasoning_content": None,
        "inline_reasoning_content": "inspect bounds",
    }


def test_gpt_preserves_separate_reasoning_and_clean_answer() -> None:
    answer = '{"vulnerability":"NOVUL","issues":[]}'

    result = extract_assistant_content(
        _choice(answer, reasoning_content="inspect bounds"),
        model_id="gpt-5.6-sol",
        wire_protocol="openai_chat_completions",
    )

    assert result["strategy"] == GPT_REASONING_CONTENT_STRATEGY
    assert result["normalization_applied"] is False
    assert result["raw_content"] == answer
    assert result["answer_content"] == answer
    assert result["reasoning_sources"] == ["message.reasoning_content"]
    assert result["message_reasoning_content"] == "inspect bounds"
    assert result["inline_reasoning_content"] is None


def test_gpt_does_not_guess_when_inline_think_block_is_incomplete() -> None:
    raw = '<think>inspect bounds\n{"vulnerability":"NOVUL","issues":[]}'

    result = extract_assistant_content(
        _choice(raw),
        model_id="gpt-5.6-sol",
        wire_protocol="openai_chat_completions",
    )

    assert result["normalization_status"] == "unmatched_inline_think_prefix"
    assert result["normalization_applied"] is False
    assert result["answer_content"] == raw


def test_non_gpt_model_never_uses_gpt_inline_strategy() -> None:
    raw = '<think>inspect bounds</think>\n\n{"vulnerability":"NOVUL","issues":[]}'

    result = extract_assistant_content(
        _choice(raw),
        model_id="grok-4.5",
        wire_protocol="openai_chat_completions",
    )

    assert result["strategy"] == RAW_ASSISTANT_CONTENT_STRATEGY
    assert result["normalization_applied"] is False
    assert result["answer_content"] == raw


def test_native_protocol_never_uses_gpt_inline_strategy() -> None:
    raw = '<think>inspect bounds</think>\n\n{"vulnerability":"NOVUL","issues":[]}'

    result = extract_assistant_content(
        _choice(raw),
        model_id="gpt-5.6-sol",
        wire_protocol="anthropic_messages",
    )

    assert result["strategy"] == RAW_ASSISTANT_CONTENT_STRATEGY
    assert result["normalization_applied"] is False
    assert result["answer_content"] == raw
