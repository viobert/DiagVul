from __future__ import annotations

import json
import re
from copy import deepcopy
from typing import Any, Callable

from langchain.agents.middleware import AgentState, after_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.messages.tool import ToolMessage
from langgraph.runtime import Runtime
from pydantic import BaseModel, ValidationError


DIRECT_JSON_STRATEGIES = {"json_schema", "json_object", "prompt_json"}
MAX_STRUCTURED_RETRY_RESPONSE_CHARS = 24_000
INVALID_TOOL_CALL_RECOVERY_MARKER = "diagvul_invalid_tool_call_recovery"
MISSING_STRUCTURED_OUTPUT_RECOVERY_MARKER = (
    "diagvul_missing_structured_output_recovery"
)


class DirectStructuredValidationError(ValueError):
    """Preserve provider requests and billed responses after validation exhaustion."""

    def __init__(
        self,
        message: str,
        *,
        raw_provider_requests: list[dict[str, Any]],
        raw_provider_responses: list[dict[str, Any]],
    ) -> None:
        super().__init__(message)
        self.raw_provider_requests = raw_provider_requests
        self.raw_provider_responses = raw_provider_responses


class StrictJsonObjectError(ValueError):
    """The model response is not exactly one standard JSON object."""


class RetryableStructuredSemanticError(ValueError):
    """A schema-valid response failed a retryable local semantic check."""


def _attach_raw_provider_request(
    error: BaseException,
    request_payload: dict[str, Any],
) -> None:
    """Keep the auditable request when the provider returns no response."""
    requests = list(getattr(error, "raw_provider_requests", None) or [])
    requests.append(request_payload)
    try:
        setattr(error, "raw_provider_request", request_payload)
        setattr(error, "raw_provider_requests", requests)
    except (AttributeError, TypeError):
        return


def _merge_raw_provider_history(
    error: BaseException,
    *,
    prior_requests: list[dict[str, Any]],
    prior_responses: list[dict[str, Any]],
) -> None:
    """Attach completed structured attempts before re-raising a transport error."""

    def merged(prior: list[dict[str, Any]], current: Any) -> list[dict[str, Any]]:
        current_items = list(current or [])
        if current_items[: len(prior)] == prior:
            return current_items
        return [*prior, *current_items]

    requests = merged(prior_requests, getattr(error, "raw_provider_requests", None))
    responses = merged(prior_responses, getattr(error, "raw_provider_responses", None))
    try:
        if requests:
            setattr(error, "raw_provider_request", requests[-1])
            setattr(error, "raw_provider_requests", requests)
        if responses:
            setattr(error, "raw_provider_response", responses[-1])
            setattr(error, "raw_provider_responses", responses)
    except (AttributeError, TypeError):
        return


def _latest_ai_message_and_tool_replies(
    messages: list[Any],
) -> tuple[AIMessage | None, list[ToolMessage]]:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, AIMessage):
            return message, [
                item
                for item in messages[index + 1 :]
                if isinstance(item, ToolMessage)
            ]
    return None, []


def structured_output_recovery_middleware(
    *,
    response_schema: type[BaseModel],
    runtime_tool_names: set[str] | None = None,
) -> Any:
    """Repair tool protocol and accept schema-valid plain JSON responses."""
    known_runtime_tools = frozenset(runtime_tool_names or set())

    @after_model(can_jump_to=["model"], name="StructuredOutputRecoveryMiddleware")
    def recover_invalid_tool_calls(
        state: AgentState,
        _runtime: Runtime[Any],
    ) -> dict[str, Any] | None:
        messages = list(state.get("messages") or [])
        ai_message, tool_replies = _latest_ai_message_and_tool_replies(messages)
        if ai_message is None:
            return None

        replied_ids = {
            str(message.tool_call_id)
            for message in tool_replies
            if str(message.tool_call_id or "").strip()
        }
        invalid_calls = [
            call
            for call in ai_message.invalid_tool_calls or []
            if str(call.get("id") or "").strip() not in replied_ids
        ]
        pending_valid_calls = [
            call
            for call in ai_message.tool_calls or []
            if str(call.get("id") or "").strip() not in replied_ids
        ]
        pending_runtime_calls = [
            call
            for call in pending_valid_calls
            if str(call.get("name") or "").strip() in known_runtime_tools
        ]
        unknown_calls = [
            call
            for call in pending_valid_calls
            if str(call.get("name") or "").strip() not in known_runtime_tools
        ]
        if not invalid_calls and not unknown_calls:
            if (
                not ai_message.tool_calls
                and "structured_response" not in state
            ):
                try:
                    raw_content = _content_text(ai_message.content).strip()
                    if raw_content.startswith("```"):
                        raw_content = re.sub(r"^```(?:json)?\s*", "", raw_content)
                        raw_content = re.sub(r"\s*```$", "", raw_content)
                    parsed = json.loads(raw_content)
                    if not isinstance(parsed, dict):
                        raise TypeError(
                            "Plain structured output must be a JSON object."
                        )
                    validated = response_schema.model_validate(parsed)
                except (json.JSONDecodeError, TypeError, ValidationError):
                    pass
                else:
                    return {"structured_response": validated}
                return {
                    "messages": [
                        HumanMessage(
                            content=(
                                "Your response did not call the required structured-output "
                                "tool. Call exactly one advertised output tool now with one "
                                "JSON object matching its schema; do not return plain text or "
                                "a fenced JSON block."
                            ),
                            additional_kwargs={
                                MISSING_STRUCTURED_OUTPUT_RECOVERY_MARKER: True,
                            },
                        )
                    ],
                    "jump_to": "model",
                }
            return None

        tool_messages: list[ToolMessage] = []
        for invalid_call in invalid_calls:
            tool_call_id = str(invalid_call.get("id") or "").strip()
            if not tool_call_id:
                raise ValueError(
                    "Cannot recover malformed tool call without tool_call_id."
                )
            tool_name = str(invalid_call.get("name") or "structured_output").strip()
            parse_error = str(invalid_call.get("error") or "invalid argument JSON").strip()
            tool_messages.append(
                ToolMessage(
                    content=(
                        f"Structured output arguments were invalid JSON: {parse_error}. "
                        "Retry the same tool with exactly one valid "
                        "JSON object matching its schema."
                    ),
                    tool_call_id=tool_call_id,
                    name=tool_name,
                    status="error",
                    additional_kwargs={
                        INVALID_TOOL_CALL_RECOVERY_MARKER: True,
                    },
                )
            )
        for unknown_call in unknown_calls:
            tool_call_id = str(unknown_call.get("id") or "").strip()
            if not tool_call_id:
                raise ValueError(
                    "Cannot recover unknown tool call without tool_call_id."
                )
            tool_name = str(unknown_call.get("name") or "unknown_tool").strip()
            tool_messages.append(
                ToolMessage(
                    content=(
                        f"Tool `{tool_name}` is not available in this task. "
                        "Use only the advertised runtime tools, or return exactly one "
                        "structured response matching the output schema."
                    ),
                    tool_call_id=tool_call_id,
                    name=tool_name,
                    status="error",
                    additional_kwargs={
                        INVALID_TOOL_CALL_RECOVERY_MARKER: True,
                    },
                )
            )
        update: dict[str, Any] = {"messages": tool_messages}
        if not pending_runtime_calls and "structured_response" not in state:
            update["jump_to"] = "model"
        return update

    return recover_invalid_tool_calls


def _strict_json_schema_fallback(schema: dict[str, Any]) -> dict[str, Any]:
    strict_schema = deepcopy(schema)

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            properties = value.get("properties")
            if isinstance(properties, dict):
                value["additionalProperties"] = False
                value["required"] = list(properties)
                for child in properties.values():
                    visit(child)
            for key in ("$defs", "definitions"):
                defs = value.get(key)
                if isinstance(defs, dict):
                    for child in defs.values():
                        visit(child)
            for key in ("items", "anyOf", "oneOf", "allOf"):
                child = value.get(key)
                visit(child)
            value.pop("default", None)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(strict_schema)
    return strict_schema


def strict_json_schema(response_schema: type[BaseModel]) -> dict[str, Any]:
    try:
        from openai.lib._pydantic import to_strict_json_schema
    except Exception:
        return _strict_json_schema_fallback(response_schema.model_json_schema())
    try:
        return to_strict_json_schema(response_schema)
    except Exception:
        return _strict_json_schema_fallback(response_schema.model_json_schema())


def _schema_response_name(response_schema: type[BaseModel]) -> str:
    name = re.sub(r"(?<!^)(?=[A-Z])", "_", response_schema.__name__).lower()
    name = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_")
    return (name or "structured_response")[:64]


def json_schema_response_format(response_schema: type[BaseModel]) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": _schema_response_name(response_schema),
            "strict": True,
            "schema": strict_json_schema(response_schema),
        },
    }


def _message_from_dict(message: dict[str, Any]) -> Any:
    role = str(message.get("role") or "").lower()
    content = str(message.get("content") or "")
    if role == "system":
        return SystemMessage(content=content)
    if role in {"user", "human"}:
        return HumanMessage(content=content)
    if role in {"assistant", "ai"}:
        return AIMessage(content=content)
    raise ValueError(f"Unsupported chat message role: {role!r}")


def _normalize_messages(messages: list[Any]) -> list[Any]:
    normalized: list[Any] = []
    for message in messages:
        if isinstance(message, dict):
            normalized.append(_message_from_dict(message))
        else:
            normalized.append(message)
    return normalized


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                chunks.append(item["text"])
            else:
                chunks.append(json.dumps(item, ensure_ascii=False, default=str))
        return "\n".join(chunks)
    return json.dumps(content, ensure_ascii=False, default=str)


def _openai_message_dict(message: Any) -> dict[str, Any]:
    content = getattr(message, "content", "")
    if isinstance(message, SystemMessage):
        return {"role": "system", "content": content}
    if isinstance(message, HumanMessage):
        return {"role": "user", "content": content}
    if isinstance(message, AIMessage):
        payload: dict[str, Any] = {"role": "assistant", "content": content}
        for key in ["tool_calls", "function_call", "reasoning_content"]:
            value = message.additional_kwargs.get(key)
            if value not in (None, [], {}):
                payload[key] = value
        return payload
    raise TypeError(f"Unsupported message type for direct provider call: {type(message)!r}")


def _provider_response_message(raw_response: dict[str, Any]) -> dict[str, Any]:
    choices = raw_response.get("choices") or []
    if not choices:
        raise ValueError("Provider response did not contain choices.")
    message = choices[0].get("message") or {}
    if not isinstance(message, dict):
        raise TypeError(f"Provider response message must be a dict, got {type(message)!r}.")
    return message


def extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for index, char in enumerate(stripped):
            if char != "{":
                continue
            try:
                value, _ = decoder.raw_decode(stripped[index:])
                break
            except json.JSONDecodeError:
                continue
        else:
            raise
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object, got {type(value)!r}.")
    return value


def parse_strict_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if not stripped:
        raise StrictJsonObjectError("Response is empty.")

    def reject_constant(value: str) -> Any:
        raise StrictJsonObjectError(
            f"Non-standard JSON constant is not allowed: {value}."
        )

    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise StrictJsonObjectError(f"Duplicate JSON key: {key!r}.")
            result[key] = value
        return result

    value = json.loads(
        stripped,
        parse_constant=reject_constant,
        object_pairs_hook=reject_duplicate_keys,
    )
    if not isinstance(value, dict):
        raise StrictJsonObjectError(
            f"Expected one JSON object, got {type(value).__name__}."
        )
    return value


def _parse_json_object(text: str, *, strategy: str) -> dict[str, Any]:
    if strategy == "prompt_json":
        return parse_strict_json_object(text)
    return extract_json_object(text)


def _short_error(value: Any, *, limit: int = 1200) -> str:
    text = str(value).replace("\n", "\\n")
    if len(text) <= limit:
        return text
    return text[:limit] + "...<truncated>"


def _structured_retry_messages(
    base_messages: list[Any],
    *,
    validation_error: str,
    previous_content: str,
    previous_finish_reason: str | None,
) -> list[Any]:
    """Build one correction turn without losing a usable prior response."""
    messages = list(base_messages)
    normalized_content = previous_content.strip()
    can_repair_in_place = (
        bool(normalized_content)
        and normalized_content != "null"
        and previous_finish_reason != "length"
        and len(previous_content) <= MAX_STRUCTURED_RETRY_RESPONSE_CHARS
    )
    if can_repair_in_place:
        messages.append(AIMessage(content=previous_content))
        retry_context = (
            "Correct the immediately preceding assistant response. Preserve its "
            "supported content, but fix the reported JSON, schema, or semantic "
            "validation error."
        )
    elif previous_finish_reason == "length":
        retry_context = (
            "The previous response reached the output limit. Start over and return "
            "a concise JSON object; do not include analysis or repeat the long response."
        )
    elif normalized_content == "null" or not normalized_content:
        retry_context = (
            "The previous response contained no usable JSON content. Start over and "
            "return a concise JSON object without analysis."
        )
    else:
        retry_context = (
            "The previous invalid response was too large to resend safely. Start over "
            "and return a concise JSON object without analysis."
        )
    messages.append(
        HumanMessage(
            content=(
                f"{retry_context} Return only JSON matching the Output Contract. "
                f"Previous validation error: {validation_error}"
            )
        )
    )
    return messages


def _looks_like_response_format_error(error: Exception) -> bool:
    message = str(error).lower()
    return (
        "response_format" in message
        and any(
            token in message
            for token in [
                "unavailable",
                "unsupported",
                "not support",
                "invalid",
                "unknown parameter",
            ]
        )
    )


class DirectStructuredChatInvoker:
    """Invoke a chat model directly and validate final JSON locally."""

    def __init__(
        self,
        *,
        model: Any,
        system_prompt: str,
        response_schema: type[BaseModel],
        strategy: str,
        max_attempts: int = 2,
        name: str | None = None,
    ) -> None:
        if strategy not in DIRECT_JSON_STRATEGIES:
            raise ValueError(
                "`strategy` must be one of "
                f"{sorted(DIRECT_JSON_STRATEGIES)}, got {strategy!r}."
            )
        self.model = model
        self.system_prompt = system_prompt
        self.response_schema = response_schema
        self.strategy = strategy
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts}.")
        self.max_attempts = max_attempts
        self.name = name

    def invoke(self, input: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        config = kwargs.pop("config", None)
        semantic_validator: Callable[[Any], None] | None = kwargs.pop(
            "semantic_validator",
            None,
        )
        messages = [
            SystemMessage(content=self.system_prompt),
            *_normalize_messages(list(input.get("messages") or [])),
        ]
        transport = self.strategy
        errors: list[str] = []
        raw_provider_requests: list[dict[str, Any]] = []
        raw_provider_responses: list[dict[str, Any]] = []
        previous_content = ""
        previous_finish_reason: str | None = None
        for attempt in range(self.max_attempts):
            attempt_messages = list(messages)
            if attempt > 0:
                attempt_messages = _structured_retry_messages(
                    messages,
                    validation_error=errors[-1],
                    previous_content=previous_content,
                    previous_finish_reason=previous_finish_reason,
                )
            invoke_kwargs = dict(kwargs)
            if transport == "json_object":
                invoke_kwargs["response_format"] = {"type": "json_object"}
            if transport == "json_schema":
                invoke_kwargs["response_format"] = json_schema_response_format(
                    self.response_schema
                )
            try:
                response, raw_provider_request, raw_provider_response = (
                    self._invoke_provider_with_raw_response(
                        attempt_messages,
                        config=config,
                        **invoke_kwargs,
                    )
                )
                if raw_provider_request:
                    raw_provider_requests.append(raw_provider_request)
                if raw_provider_response:
                    raw_provider_responses.append(raw_provider_response)
            except Exception as exc:
                _merge_raw_provider_history(
                    exc,
                    prior_requests=raw_provider_requests,
                    prior_responses=raw_provider_responses,
                )
                if (
                    transport in {"json_object", "json_schema"}
                    and _looks_like_response_format_error(exc)
                ):
                    raise ValueError(
                        f"Provider rejected response_format={transport}. "
                        "Choose another explicit structured_output strategy for "
                        "this model profile."
                    ) from exc
                raise

            raw_content = _content_text(getattr(response, "content", ""))
            previous_content = raw_content
            previous_finish_reason = str(
                (getattr(response, "response_metadata", None) or {}).get(
                    "finish_reason"
                )
                or ""
            ) or None
            try:
                parsed = _parse_json_object(raw_content, strategy=transport)
                validated = self.response_schema.model_validate(
                    parsed,
                    strict=transport == "prompt_json",
                )
                if semantic_validator is not None:
                    semantic_validator(validated)
                return {
                    "messages": [*attempt_messages, response],
                    "structured_response": validated,
                    "structured_response_transport": self._transport_label(transport),
                    "raw_provider_request": raw_provider_request,
                    "raw_provider_requests": raw_provider_requests,
                    "raw_provider_response": raw_provider_response,
                    "raw_provider_responses": raw_provider_responses,
                }
            except (
                json.JSONDecodeError,
                StrictJsonObjectError,
                RetryableStructuredSemanticError,
                TypeError,
                ValidationError,
            ) as exc:
                errors.append(
                    f"{type(exc).__name__}: {_short_error(exc)}; "
                    f"raw={_short_error(raw_content)}"
                )

        raise DirectStructuredValidationError(
            "Model did not return a valid structured JSON response after "
            f"{len(errors)} failed attempt(s): {errors[-3:]}",
            raw_provider_requests=raw_provider_requests,
            raw_provider_responses=raw_provider_responses,
        )

    async def ainvoke(self, input: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        config = kwargs.pop("config", None)
        semantic_validator: Callable[[Any], None] | None = kwargs.pop(
            "semantic_validator",
            None,
        )
        messages = [
            SystemMessage(content=self.system_prompt),
            *_normalize_messages(list(input.get("messages") or [])),
        ]
        transport = self.strategy
        errors: list[str] = []
        raw_provider_requests: list[dict[str, Any]] = []
        raw_provider_responses: list[dict[str, Any]] = []
        previous_content = ""
        previous_finish_reason: str | None = None
        for attempt in range(self.max_attempts):
            attempt_messages = list(messages)
            if attempt > 0:
                attempt_messages = _structured_retry_messages(
                    messages,
                    validation_error=errors[-1],
                    previous_content=previous_content,
                    previous_finish_reason=previous_finish_reason,
                )
            invoke_kwargs = dict(kwargs)
            if transport == "json_object":
                invoke_kwargs["response_format"] = {"type": "json_object"}
            if transport == "json_schema":
                invoke_kwargs["response_format"] = json_schema_response_format(
                    self.response_schema
                )
            try:
                response, raw_provider_request, raw_provider_response = (
                    await self._ainvoke_provider_with_raw_response(
                        attempt_messages,
                        config=config,
                        **invoke_kwargs,
                    )
                )
                if raw_provider_request:
                    raw_provider_requests.append(raw_provider_request)
                if raw_provider_response:
                    raw_provider_responses.append(raw_provider_response)
            except Exception as exc:
                _merge_raw_provider_history(
                    exc,
                    prior_requests=raw_provider_requests,
                    prior_responses=raw_provider_responses,
                )
                if (
                    transport in {"json_object", "json_schema"}
                    and _looks_like_response_format_error(exc)
                ):
                    raise ValueError(
                        f"Provider rejected response_format={transport}. "
                        "Choose another explicit structured_output strategy for "
                        "this model profile."
                    ) from exc
                raise

            raw_content = _content_text(getattr(response, "content", ""))
            previous_content = raw_content
            previous_finish_reason = str(
                (getattr(response, "response_metadata", None) or {}).get(
                    "finish_reason"
                )
                or ""
            ) or None
            try:
                parsed = _parse_json_object(raw_content, strategy=transport)
                validated = self.response_schema.model_validate(
                    parsed,
                    strict=transport == "prompt_json",
                )
                if semantic_validator is not None:
                    semantic_validator(validated)
                return {
                    "messages": [*attempt_messages, response],
                    "structured_response": validated,
                    "structured_response_transport": self._transport_label(transport),
                    "raw_provider_request": raw_provider_request,
                    "raw_provider_requests": raw_provider_requests,
                    "raw_provider_response": raw_provider_response,
                    "raw_provider_responses": raw_provider_responses,
                }
            except (
                json.JSONDecodeError,
                StrictJsonObjectError,
                RetryableStructuredSemanticError,
                TypeError,
                ValidationError,
            ) as exc:
                errors.append(
                    f"{type(exc).__name__}: {_short_error(exc)}; "
                    f"raw={_short_error(raw_content)}"
                )

        raise DirectStructuredValidationError(
            "Model did not return a valid structured JSON response after "
            f"{len(errors)} failed attempt(s): {errors[-3:]}",
            raw_provider_requests=raw_provider_requests,
            raw_provider_responses=raw_provider_responses,
        )

    @staticmethod
    def _transport_label(transport: str) -> str:
        if transport == "json_schema":
            return "Direct ChatOpenAI(response_format=json_schema strict)+Pydantic validation"
        if transport == "json_object":
            return "Direct ChatOpenAI(response_format=json_object)+Pydantic validation"
        return "Direct ChatOpenAI(prompt-json)+Pydantic validation"

    def _invoke_provider_with_raw_response(
        self,
        messages: list[Any],
        *,
        config: dict[str, Any] | None = None,
        **invoke_kwargs: Any,
    ) -> tuple[AIMessage, dict[str, Any], dict[str, Any]]:
        if not hasattr(self.model, "client"):
            response = self.model.invoke(messages, config=config, **invoke_kwargs)
            return response, {}, {}

        request_payload: dict[str, Any] = {
            "model": self.model.model_name,
            "messages": [_openai_message_dict(message) for message in messages],
        }
        temperature = getattr(self.model, "temperature", None)
        if temperature is not None:
            request_payload["temperature"] = temperature
        max_tokens = getattr(self.model, "max_tokens", None)
        if max_tokens is not None:
            request_payload["max_tokens"] = max_tokens
        extra_body = getattr(self.model, "extra_body", None)
        if extra_body:
            request_payload["extra_body"] = extra_body
        model_kwargs = getattr(self.model, "model_kwargs", None)
        if model_kwargs:
            request_payload.update(model_kwargs)
        request_payload.update(invoke_kwargs)

        try:
            raw_response_model = self.model.client.create(**request_payload)
        except Exception as exc:
            _attach_raw_provider_request(exc, request_payload)
            raise
        raw_provider_response = raw_response_model.model_dump(mode="json")
        provider_message = _provider_response_message(raw_provider_response)
        raw_content = _content_text(provider_message.get("content", ""))
        additional_kwargs = {
            key: value
            for key, value in provider_message.items()
            if key not in {"role", "content"} and value not in (None, [], {})
        }
        response_metadata = {
            "token_usage": raw_provider_response.get("usage"),
            "model_name": raw_provider_response.get("model"),
            "id": raw_provider_response.get("id"),
            "finish_reason": (raw_provider_response.get("choices") or [{}])[0].get(
                "finish_reason"
            ),
        }
        response = AIMessage(
            content=raw_content,
            additional_kwargs=additional_kwargs,
            response_metadata=response_metadata,
        )
        return response, request_payload, raw_provider_response

    async def _ainvoke_provider_with_raw_response(
        self,
        messages: list[Any],
        *,
        config: dict[str, Any] | None = None,
        **invoke_kwargs: Any,
    ) -> tuple[AIMessage, dict[str, Any], dict[str, Any]]:
        if not hasattr(self.model, "async_client"):
            response = await self.model.ainvoke(messages, config=config, **invoke_kwargs)
            return response, {}, {}

        request_payload: dict[str, Any] = {
            "model": self.model.model_name,
            "messages": [_openai_message_dict(message) for message in messages],
        }
        temperature = getattr(self.model, "temperature", None)
        if temperature is not None:
            request_payload["temperature"] = temperature
        max_tokens = getattr(self.model, "max_tokens", None)
        if max_tokens is not None:
            request_payload["max_tokens"] = max_tokens
        extra_body = getattr(self.model, "extra_body", None)
        if extra_body:
            request_payload["extra_body"] = extra_body
        model_kwargs = getattr(self.model, "model_kwargs", None)
        if model_kwargs:
            request_payload.update(model_kwargs)
        request_payload.update(invoke_kwargs)

        try:
            raw_response_model = await self.model.async_client.create(**request_payload)
        except Exception as exc:
            _attach_raw_provider_request(exc, request_payload)
            raise
        raw_provider_response = raw_response_model.model_dump(mode="json")
        provider_message = _provider_response_message(raw_provider_response)
        raw_content = _content_text(provider_message.get("content", ""))
        additional_kwargs = {
            key: value
            for key, value in provider_message.items()
            if key not in {"role", "content"} and value not in (None, [], {})
        }
        response_metadata = {
            "token_usage": raw_provider_response.get("usage"),
            "model_name": raw_provider_response.get("model"),
            "id": raw_provider_response.get("id"),
            "finish_reason": (raw_provider_response.get("choices") or [{}])[0].get(
                "finish_reason"
            ),
        }
        response = AIMessage(
            content=raw_content,
            additional_kwargs=additional_kwargs,
            response_metadata=response_metadata,
        )
        return response, request_payload, raw_provider_response
