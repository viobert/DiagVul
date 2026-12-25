from __future__ import annotations

from typing import Any

from langchain_core.callbacks import BaseCallbackHandler


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        dumped = value.model_dump(mode="json")
        return dumped if isinstance(dumped, dict) else {}
    return {}


def _token_count(value: Any, *, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Token usage field `{field}` must be numeric, got {value!r}.")
    count = int(value)
    if count != value or count < 0:
        raise ValueError(
            f"Token usage field `{field}` must be a non-negative integer, got {value!r}."
        )
    return count


def normalize_token_usage(value: Any) -> dict[str, int | None] | None:
    """Normalize OpenAI/provider and LangChain token field names."""
    usage = _mapping(value)
    if not usage:
        return None
    input_value = usage.get("input_tokens")
    input_field = "input_tokens"
    if input_value is None:
        input_value = usage.get("prompt_tokens")
        input_field = "prompt_tokens"
    output_value = usage.get("output_tokens")
    output_field = "output_tokens"
    if output_value is None:
        output_value = usage.get("completion_tokens")
        output_field = "completion_tokens"
    total_value = usage.get("total_tokens")

    input_tokens = _token_count(input_value, field=input_field)
    output_tokens = _token_count(output_value, field=output_field)
    total_tokens = _token_count(total_value, field="total_tokens")
    if input_tokens is None and output_tokens is None and total_tokens is None:
        return None
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def _usage_from_generation_message(message: Any) -> dict[str, int | None] | None:
    raw_message = _mapping(message)
    usage = getattr(message, "usage_metadata", None) or raw_message.get("usage_metadata")
    normalized = normalize_token_usage(usage)
    if normalized is not None:
        return normalized
    response_metadata = (
        getattr(message, "response_metadata", None)
        or raw_message.get("response_metadata")
        or {}
    )
    return normalize_token_usage(
        _mapping(response_metadata).get("token_usage")
        or _mapping(response_metadata).get("usage")
    )


def token_usage_from_model_response(response: Any) -> dict[str, int | None] | None:
    llm_output = _mapping(getattr(response, "llm_output", None))
    normalized = normalize_token_usage(
        llm_output.get("token_usage") or llm_output.get("usage")
    )
    if normalized is not None:
        return normalized

    for generation_batch in getattr(response, "generations", []) or []:
        for generation in generation_batch or []:
            normalized = _usage_from_generation_message(
                getattr(generation, "message", None)
            )
            if normalized is not None:
                return normalized
    return None


def summarize_token_usages(
    usages: list[dict[str, int | None]],
    *,
    model_calls: int,
) -> dict[str, Any]:
    if model_calls < len(usages):
        raise ValueError(
            "Token usage has more observed usage records than model calls: "
            f"{len(usages)} > {model_calls}."
        )
    available_calls = len(usages)
    missing_calls = model_calls - available_calls
    if available_calls == 0:
        status = "unavailable"
    elif missing_calls:
        status = "partial"
    else:
        status = "available"

    def summed(field: str) -> int | None:
        values = [usage.get(field) for usage in usages]
        return sum(int(value) for value in values if value is not None) if any(
            value is not None for value in values
        ) else None

    return {
        "status": status,
        "model_calls": model_calls,
        "usage_available_calls": available_calls,
        "usage_missing_calls": missing_calls,
        "input_tokens": summed("input_tokens"),
        "output_tokens": summed("output_tokens"),
        "total_tokens": summed("total_tokens"),
    }


def _usage_from_raw_model_call(call: dict[str, Any]) -> dict[str, int | None] | None:
    output = _mapping(call.get("output"))
    llm_output = _mapping(output.get("llm_output"))
    normalized = normalize_token_usage(
        llm_output.get("token_usage") or llm_output.get("usage")
    )
    if normalized is not None:
        return normalized
    for generation_batch in output.get("generations") or []:
        for generation in generation_batch or []:
            message = _mapping(generation).get("message")
            normalized = _usage_from_generation_message(message)
            if normalized is not None:
                return normalized
    return None


def token_usage_from_agent_payload(
    payload: dict[str, Any],
    *,
    default_model_calls: int = 1,
) -> dict[str, Any]:
    raw_requests = payload.get("raw_provider_requests") or []
    request_count = len(raw_requests)
    if request_count == 0 and _mapping(payload.get("raw_provider_request")):
        request_count = 1
    raw_responses = payload.get("raw_provider_responses") or []
    if raw_responses:
        usages = [
            usage
            for response in raw_responses
            if isinstance(response, dict)
            if (usage := normalize_token_usage(response.get("usage"))) is not None
        ]
        return summarize_token_usages(
            usages,
            model_calls=max(len(raw_responses), request_count),
        )

    raw_calls = payload.get("raw_model_io") or []
    if raw_calls:
        usages = [
            usage
            for call in raw_calls
            if isinstance(call, dict)
            if (usage := _usage_from_raw_model_call(call)) is not None
        ]
        return summarize_token_usages(usages, model_calls=len(raw_calls))

    raw_response = _mapping(payload.get("raw_provider_response"))
    if raw_response:
        usage = normalize_token_usage(raw_response.get("usage"))
        return summarize_token_usages(
            [usage] if usage is not None else [],
            model_calls=max(1, request_count),
        )
    return summarize_token_usages(
        [],
        model_calls=max(default_model_calls, request_count),
    )


class TokenUsageRecorder(BaseCallbackHandler):
    """Collect token counts without retaining prompts or model responses."""

    raise_error = True

    def __init__(self) -> None:
        self.model_calls = 0
        self.usages: list[dict[str, int | None]] = []

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        **kwargs: Any,
    ) -> None:
        self.model_calls += 1

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        usage = token_usage_from_model_response(response)
        if usage is not None:
            self.usages.append(usage)

    def summary(self) -> dict[str, Any]:
        return summarize_token_usages(self.usages, model_calls=self.model_calls)
