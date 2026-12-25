from __future__ import annotations

import json
import os
import re
import shutil
import textwrap
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage


SENSITIVE_KEY_PARTS = ("api_key", "authorization", "password", "secret", "token")
NON_SENSITIVE_TOKEN_KEYS = {
    "max_tokens",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "tokens",
    "token_usage",
    "completion_tokens_details",
    "prompt_tokens_details",
}
PROVIDER_REASONING_KEYS = (
    "reasoning_content",
    "reasoning",
    "reasoning_details",
    "reasoning_summary",
    "thinking",
    "thinking_content",
)

ROLE_DEBUG_LAYOUT = {
    "security_profiler": ("01", "nonvul_assessment"),
    "security_verifier": ("02", "nonvul_assessment"),
    "code_evidence_checker": ("01", "vul_assessment"),
    "context_evidence_checker": ("02", "vul_assessment"),
    "evidence_reviewer": ("03", "vul_assessment"),
    "line_localizer": ("11", "issue_localization"),
    "patch_generator": ("12", "issue_localization"),
    "repair_reviewer": ("13", "issue_localization"),
    "cwe_candidate_validator": ("21", "cwe_classification"),
    "annotation_summarizer": ("31", "annotation_summarization"),
}
AGENT_IO_MODES = ("none", "pretty", "raw", "all")


def normalize_agent_io_mode(agent_io_mode: str) -> str:
    mode = str(agent_io_mode or "none").strip().lower()
    if mode not in AGENT_IO_MODES:
        raise ValueError(
            "agent_io_mode must be one of "
            f"{', '.join(AGENT_IO_MODES)}, got {agent_io_mode!r}."
        )
    return mode


def _writes_pretty(agent_io_mode: str) -> bool:
    return agent_io_mode in {"pretty", "all"}


def _writes_raw(agent_io_mode: str) -> bool:
    return agent_io_mode in {"raw", "all"}


def _sync_agent_io_dirs(
    sample_dir: Path,
    agent_io_mode: str,
    *,
    reset: bool = False,
) -> None:
    agent_io_dir = sample_dir / "agent_io"
    if reset:
        shutil.rmtree(agent_io_dir, ignore_errors=True)
    if agent_io_mode == "none":
        shutil.rmtree(agent_io_dir, ignore_errors=True)
        return
    if not _writes_pretty(agent_io_mode):
        shutil.rmtree(agent_io_dir / "pretty", ignore_errors=True)
    if not _writes_raw(agent_io_mode):
        shutil.rmtree(agent_io_dir / "raw", ignore_errors=True)
    if _writes_pretty(agent_io_mode):
        (agent_io_dir / "pretty").mkdir(parents=True, exist_ok=True)
    if _writes_raw(agent_io_mode):
        (agent_io_dir / "raw").mkdir(parents=True, exist_ok=True)


def _agent_file_refs(
    *,
    role: str,
    role_index: int,
    occurrence: int,
    agent_io_mode: str,
) -> dict[str, str | None]:
    stem, occurrence_node_index = _agent_file_stem_for_occurrence(
        role,
        role_index,
        occurrence,
    )
    _node_index, stage = _role_layout(role, role_index)
    return {
        "role": role,
        "stage": stage,
        "node_index": occurrence_node_index,
        "pretty": str(Path("agent_io") / "pretty" / f"{stem}.md")
        if _writes_pretty(agent_io_mode)
        else None,
        "raw": str(Path("agent_io") / "raw" / f"{stem}.json")
        if _writes_raw(agent_io_mode)
        else None,
    }


def _json_block(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_json_block(value) + "\n", encoding="utf-8")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _redact_provider_debug(value: Any) -> Any:
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if key_text.lower() in NON_SENSITIVE_TOKEN_KEYS:
                redacted[key_text] = _redact_provider_debug(item)
            elif any(part in key_text.lower() for part in SENSITIVE_KEY_PARTS):
                redacted[key_text] = "<redacted>"
            else:
                redacted[key_text] = _redact_provider_debug(item)
        return redacted
    if isinstance(value, list):
        return [_redact_provider_debug(item) for item in value]
    return value


def write_annotation_workflow_graph_png(
    *,
    app: Any,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    graph = app.get_graph(xray=True)
    try:
        png_bytes = graph.draw_mermaid_png(
            output_file_path=str(output_path),
            background_color="white",
            max_retries=5,
            retry_delay=2.0,
        )
        if not output_path.exists() and png_bytes:
            output_path.write_bytes(png_bytes)
    except Exception as exc:
        output_path.with_suffix(".render_error.txt").write_text(
            f"{type(exc).__name__}: {exc}\n",
            encoding="utf-8",
        )
        _write_local_graph_png(graph, output_path)
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise ValueError(f"Failed to render LangGraph PNG: {output_path}")
    return output_path


def _write_local_graph_png(graph: Any, output_path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    nodes = list(getattr(graph, "nodes", {}).keys())
    edges = list(getattr(graph, "edges", []) or [])
    if not nodes:
        raise ValueError("Cannot render graph PNG fallback without nodes.")

    node_set = set(nodes)
    incoming: dict[str, int] = {node: 0 for node in nodes}
    outgoing: dict[str, list[str]] = {node: [] for node in nodes}
    for edge in edges:
        source = str(getattr(edge, "source", ""))
        target = str(getattr(edge, "target", ""))
        if source in node_set and target in node_set:
            outgoing[source].append(target)
            incoming[target] += 1

    queue = [node for node in nodes if incoming[node] == 0]
    levels: dict[str, int] = {node: 0 for node in nodes}
    visited: list[str] = []
    while queue:
        node = queue.pop(0)
        visited.append(node)
        for target in outgoing[node]:
            levels[target] = max(levels[target], levels[node] + 1)
            incoming[target] -= 1
            if incoming[target] == 0:
                queue.append(target)
    for node in nodes:
        if node not in visited:
            levels[node] = max(levels.values(), default=0) + 1

    by_level: dict[int, list[str]] = {}
    for node in nodes:
        by_level.setdefault(levels[node], []).append(node)

    box_w = 250
    box_h = 66
    x_gap = 90
    y_gap = 34
    margin = 40
    max_level = max(by_level)
    max_rows = max(len(items) for items in by_level.values())
    width = max(900, margin * 2 + (max_level + 1) * box_w + max_level * x_gap)
    height = max(520, margin * 2 + max_rows * box_h + (max_rows - 1) * y_gap)

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    title_font = ImageFont.load_default()
    positions: dict[str, tuple[int, int, int, int]] = {}

    for level, items in sorted(by_level.items()):
        column_height = len(items) * box_h + (len(items) - 1) * y_gap
        start_y = margin + max((height - margin * 2 - column_height) // 2, 0)
        x1 = margin + level * (box_w + x_gap)
        for row_index, node_id in enumerate(items):
            y1 = start_y + row_index * (box_h + y_gap)
            positions[node_id] = (x1, y1, x1 + box_w, y1 + box_h)

    for edge in edges:
        source = str(getattr(edge, "source", ""))
        target = str(getattr(edge, "target", ""))
        if source not in positions or target not in positions:
            continue
        sx1, sy1, sx2, sy2 = positions[source]
        tx1, ty1, _tx2, ty2 = positions[target]
        start = (sx2, (sy1 + sy2) // 2)
        end = (tx1, (ty1 + ty2) // 2)
        conditional = bool(getattr(edge, "conditional", False))
        color = "#b7791f" if conditional else "#64748b"
        draw.line([start, end], fill=color, width=2)
        arrow = [(end[0], end[1]), (end[0] - 8, end[1] - 5), (end[0] - 8, end[1] + 5)]
        draw.polygon(arrow, fill=color)

    for node_id, (x1, y1, x2, y2) in positions.items():
        fill = "#eef6ff"
        outline = "#2563eb"
        if node_id in {"__start__", "__end__"} or node_id.endswith(":__start__"):
            fill = "#f1f5f9"
            outline = "#475569"
        if "gate" in node_id:
            fill = "#fff7ed"
            outline = "#c2410c"
        if "cwe_" in node_id or "cwe_classification" in node_id:
            fill = "#f0fdf4"
            outline = "#15803d"
        draw.rounded_rectangle((x1, y1, x2, y2), radius=8, fill=fill, outline=outline, width=2)
        label = node_id.replace(":", " / ")
        lines = textwrap.wrap(label, width=28, break_long_words=False)[:3]
        if not lines:
            lines = [label[:28]]
        total_text_h = len(lines) * 12
        text_y = y1 + max((box_h - total_text_h) // 2, 5)
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font)
            text_w = bbox[2] - bbox[0]
            draw.text((x1 + max((box_w - text_w) // 2, 6), text_y), line, fill="#0f172a", font=font)
            text_y += 12

    draw.text(
        (margin, 12),
        "DiagVul annotation workflow graph (local fallback)",
        fill="#334155",
        font=title_font,
    )
    image.save(output_path)


def _message_dict(message: Any) -> dict[str, Any]:
    if hasattr(message, "model_dump"):
        raw = message.model_dump(mode="json")
    else:
        raw = {
            "type": type(message).__name__,
            "content": getattr(message, "content", None),
            "additional_kwargs": getattr(message, "additional_kwargs", {}),
        }
    keep_keys = [
        "type",
        "content",
        "name",
        "id",
        "tool_call_id",
        "tool_calls",
        "invalid_tool_calls",
        "additional_kwargs",
        "response_metadata",
        "usage_metadata",
        *PROVIDER_REASONING_KEYS,
    ]
    return {key: raw[key] for key in keep_keys if key in raw and raw[key] not in (None, [], {})}


def _generation_dict(generation: Any) -> dict[str, Any]:
    message = getattr(generation, "message", None)
    payload: dict[str, Any] = {}
    if message is not None:
        payload["message"] = _message_dict(message)
    text = getattr(generation, "text", None)
    if text:
        payload["text"] = text
    generation_info = getattr(generation, "generation_info", None)
    if generation_info:
        payload["generation_info"] = generation_info
    return payload


class RawModelIORecorder(BaseCallbackHandler):
    """Capture real chat model messages for test-only transcripts."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        **kwargs: Any,
    ) -> None:
        self.calls.append(
            {
                "started_at": _utc_now_iso(),
                "_started_monotonic": time.perf_counter(),
                "input_messages": [
                    [_message_dict(message) for message in message_batch]
                    for message_batch in messages
                ],
                "invocation_params": kwargs.get("invocation_params", {}),
                "model_name": (serialized or {}).get("name"),
            }
        )

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        output = {
            "generations": [
                [_generation_dict(generation) for generation in generation_batch]
                for generation_batch in getattr(response, "generations", [])
            ],
            "llm_output": getattr(response, "llm_output", None),
        }
        for call in reversed(self.calls):
            if "output" not in call:
                call["output"] = output
                call["finished_at"] = _utc_now_iso()
                started = call.pop("_started_monotonic", None)
                if isinstance(started, float):
                    call["duration_ms"] = round((time.perf_counter() - started) * 1000, 3)
                return
        self.calls.append({"finished_at": _utc_now_iso(), "output": output})

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        error_payload = {
            "error_type": type(error).__name__,
            "message": str(error),
        }
        for call in reversed(self.calls):
            if "output" not in call and "error" not in call:
                call["error"] = error_payload
                call["finished_at"] = _utc_now_iso()
                started = call.pop("_started_monotonic", None)
                if isinstance(started, float):
                    call["duration_ms"] = round((time.perf_counter() - started) * 1000, 3)
                return
        self.calls.append({"finished_at": _utc_now_iso(), "error": error_payload})


def _langchain_message_from_dict(message: dict[str, Any]) -> Any | None:
    message_type = str(message.get("type") or "").lower()
    if not message_type:
        provider_role = str(message.get("role") or "").lower()
        message_type = {
            "assistant": "ai",
            "user": "human",
        }.get(provider_role, provider_role)
    content = message.get("content") or ""
    if not isinstance(content, str):
        content = _json_block(content)
    common: dict[str, Any] = {"content": content}

    if message_type == "system":
        return SystemMessage(**common)
    if message_type == "human":
        return HumanMessage(**common)
    if message_type == "tool":
        return ToolMessage(
            **common,
            tool_call_id=str(message.get("tool_call_id") or "unknown_tool_call"),
        )
    if message_type == "ai":
        kwargs: dict[str, Any] = dict(common)
        additional_kwargs = {
            key: value
            for key, value in message.items()
            if key
            not in {
                "role",
                "type",
                "content",
                "name",
                "id",
                "tool_calls",
                "invalid_tool_calls",
                "response_metadata",
            }
            and value not in (None, [], {})
        }
        if additional_kwargs:
            kwargs["additional_kwargs"] = additional_kwargs
        for key in [
            "id",
            "tool_calls",
            "invalid_tool_calls",
            "response_metadata",
        ]:
            if key in message and message[key] not in (None, [], {}):
                kwargs[key] = message[key]
        return AIMessage(**kwargs)
    return None


def _pretty_message_repr(message: dict[str, Any]) -> str:
    try:
        langchain_message = _langchain_message_from_dict(message)
        if langchain_message is None:
            return _json_block(message)
        return langchain_message.pretty_repr()
    except Exception:
        return _json_block(message)


def _provider_choice_message(response: dict[str, Any]) -> dict[str, Any]:
    choices = response.get("choices") or []
    choice = choices[0] if choices else {}
    message = choice.get("message") or {}
    return message if isinstance(message, dict) else {}


def _raw_provider_request_messages(run: dict[str, Any]) -> list[dict[str, Any]]:
    request = run.get("raw_provider_request") or {}
    raw_messages = request.get("messages") or []
    if not isinstance(raw_messages, list):
        return []
    return [message for message in raw_messages if isinstance(message, dict)]


def _raw_model_io_request_messages(run: dict[str, Any]) -> list[dict[str, Any]]:
    for call in run.get("raw_model_io") or []:
        if not isinstance(call, dict):
            continue
        for batch in call.get("input_messages") or []:
            if not isinstance(batch, list):
                continue
            messages = [message for message in batch if isinstance(message, dict)]
            if messages:
                return messages
    return []


def _raw_model_io_response_message(run: dict[str, Any]) -> dict[str, Any]:
    for call in run.get("raw_model_io") or []:
        if not isinstance(call, dict):
            continue
        output = call.get("output") or {}
        if not isinstance(output, dict):
            continue
        for batch in output.get("generations") or []:
            if not isinstance(batch, list):
                continue
            for generation in batch:
                if not isinstance(generation, dict):
                    continue
                message = generation.get("message")
                if isinstance(message, dict) and message:
                    return message
                text = generation.get("text")
                if text:
                    return {"type": "ai", "content": str(text)}
    return {}


def _raw_model_io_output_messages(call: dict[str, Any]) -> list[dict[str, Any]]:
    output = call.get("output") or {}
    if not isinstance(output, dict):
        return []
    messages: list[dict[str, Any]] = []
    for batch in output.get("generations") or []:
        if not isinstance(batch, list):
            continue
        for generation in batch:
            if not isinstance(generation, dict):
                continue
            message = generation.get("message")
            if isinstance(message, dict) and message:
                messages.append(message)
                continue
            text = generation.get("text")
            if text:
                messages.append({"type": "ai", "content": str(text)})
    return messages


def _raw_model_io_input_tool_messages(call: dict[str, Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for batch in call.get("input_messages") or []:
        if not isinstance(batch, list):
            continue
        for message in batch:
            if not isinstance(message, dict):
                continue
            message_type = str(message.get("type") or message.get("role") or "").lower()
            if message_type == "tool":
                messages.append(message)
    return messages


def _tool_message_key(message: dict[str, Any]) -> str:
    tool_call_id = str(message.get("tool_call_id") or "").strip()
    if tool_call_id:
        return f"id:{tool_call_id}"
    return json.dumps(
        {
            "name": message.get("name"),
            "content": message.get("content"),
        },
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )


def _request_source(run: dict[str, Any]) -> str:
    if _raw_provider_request_messages(run):
        return "raw_provider_request"
    if _raw_model_io_request_messages(run):
        return "raw_model_io"
    return "missing"


def _response_source(run: dict[str, Any]) -> str:
    if _provider_choice_message(run.get("raw_provider_response") or {}):
        return "raw_provider_response"
    if _raw_model_io_response_message(run):
        return "raw_model_io"
    return "missing"


def _role_layout(role: str, fallback_index: int) -> tuple[str, str]:
    return ROLE_DEBUG_LAYOUT.get(role, (f"{fallback_index:02d}", "unknown"))


def _agent_file_stem(role: str, fallback_index: int) -> str:
    node_index, _stage = _role_layout(role, fallback_index)
    return f"{node_index}_{role}"


def _agent_file_stem_for_occurrence(
    role: str,
    fallback_index: int,
    occurrence: int,
) -> tuple[str, str]:
    node_index, _stage = _role_layout(role, fallback_index)
    if occurrence <= 1:
        return f"{node_index}_{role}", node_index
    suffix = chr(ord("a") + occurrence - 1) if occurrence <= 26 else f"x{occurrence}"
    occurrence_index = f"{node_index}{suffix}"
    return f"{occurrence_index}_{role}", occurrence_index


def _strict_request_messages_from_run(
    *,
    sample_id: str,
    role: str,
    run: dict[str, Any],
) -> list[dict[str, Any]]:
    messages = _raw_provider_request_messages(run)
    if messages:
        return messages
    messages = _raw_model_io_request_messages(run)
    if messages:
        return messages
    raise ValueError(
        "Debug trace requires captured raw provider request messages; "
        f"sample_id={sample_id}, agent_role={role}, "
        "missing=raw_provider_request.messages or raw_model_io.input_messages."
    )


def _strict_response_message_from_run(
    *,
    sample_id: str,
    role: str,
    run: dict[str, Any],
) -> dict[str, Any]:
    response = run.get("raw_provider_response") or {}
    message = _provider_choice_message(response)
    if message:
        return message
    message = _raw_model_io_response_message(run)
    if message:
        return message
    raise ValueError(
        "Debug trace requires captured raw provider response message; "
        f"sample_id={sample_id}, agent_role={role}, "
        "missing=raw_provider_response.choices[0].message or raw_model_io.output."
    )


def _optional_request_messages_from_run(run: dict[str, Any]) -> list[dict[str, Any]]:
    messages = _raw_provider_request_messages(run)
    if messages:
        return messages
    return _raw_model_io_request_messages(run)


def _optional_response_message_from_run(run: dict[str, Any]) -> dict[str, Any]:
    response = run.get("raw_provider_response") or {}
    message = _provider_choice_message(response)
    if message:
        return message
    return _raw_model_io_response_message(run)


def _render_raw_model_io_trace(run: dict[str, Any]) -> list[str]:
    lines = ["## Raw Model IO Trace", ""]
    seen_tool_messages: set[str] = set()
    for index, call in enumerate(run.get("raw_model_io") or [], start=1):
        if not isinstance(call, dict):
            continue
        lines.extend([f"### Round {index}", ""])
        tool_messages = []
        for message in _raw_model_io_input_tool_messages(call):
            key = _tool_message_key(message)
            if key in seen_tool_messages:
                continue
            seen_tool_messages.add(key)
            tool_messages.append(message)
        if tool_messages:
            lines.extend(["New tool messages before this model call:", ""])
            for message in tool_messages:
                lines.append(_pretty_message_repr(message).rstrip())
                lines.append("")
        output_messages = _raw_model_io_output_messages(call)
        if output_messages:
            lines.extend(["Model output:", ""])
            for message in output_messages:
                lines.append(_pretty_message_repr(message).rstrip())
                lines.append("")
        error = call.get("error")
        if error:
            lines.extend(
                [
                    "Model error:",
                    "",
                    "```json",
                    _json_block(error),
                    "```",
                    "",
                ]
            )
    return lines


def _render_agent_pretty(
    *,
    sample_id: str,
    role: str,
    run: dict[str, Any],
    raw_relative_path: str | None,
) -> list[str]:
    lines = [
        f"# Node: {role}",
        "",
        f"model: {run.get('model')}",
        f"raw: {raw_relative_path or 'not_written'}",
        f"request_source: {_request_source(run)}",
        f"response_source: {_response_source(run)}",
        f"started_at: {run.get('started_at') or ''}",
        f"finished_at: {run.get('finished_at') or ''}",
        f"duration_ms: {run.get('duration_ms') if run.get('duration_ms') is not None else ''}",
        f"model_wait_ms: {run.get('model_wait_ms') if run.get('model_wait_ms') is not None else ''}",
        f"provider_wait_ms: {run.get('provider_wait_ms') if run.get('provider_wait_ms') is not None else ''}",
        f"transport_metrics: {_json_block(run.get('transport_metrics') or {})}",
        f"model_profile: {run.get('model_profile') or ''}",
        f"api_profile: {run.get('api_profile') or ''}",
        "",
        "",
        "",
        "",
    ]
    request_messages = _optional_request_messages_from_run(run)
    if request_messages:
        for message in request_messages:
            lines.append(_pretty_message_repr(message).rstrip())
            lines.append("")
    else:
        lines.extend(["## Request", "", "not_captured", ""])
    lines.extend(["", "", ""])
    if run.get("raw_model_io"):
        lines.extend(_render_raw_model_io_trace(run))
    elif not run.get("error"):
        response_message = _optional_response_message_from_run(run)
        if response_message:
            lines.append(_pretty_message_repr(response_message).rstrip())
            lines.append("")
        else:
            lines.extend(["## Response", "", "not_captured", ""])
    error = run.get("error")
    if error:
        lines.extend(
            [
                "## Agent Error",
                "",
                "```json",
                _json_block(error),
                "```",
                "",
            ]
        )
    if run.get("structured_response") is not None:
        lines.extend(
            [
                "## Final Structured Response",
                "",
                "```json",
                _json_block(run.get("structured_response") or {}),
                "```",
            ]
        )
    elif run.get("error"):
        lines.extend(
            [
                "## Final Structured Response",
                "",
                "not_available_due_to_agent_error",
            ]
        )
    if run.get("transport_attempts"):
        lines.extend(
            [
                "",
                "## Physical Transport Attempts",
                "",
                "```json",
                _json_block(run["transport_attempts"]),
                "```",
            ]
        )
    lines.append("")
    return lines


def _raw_agent_payload(
    *,
    role: str,
    node_index: str,
    run: dict[str, Any],
) -> dict[str, Any]:
    payload = {
        "meta": {
            "agent_role": role,
            "node_index": node_index,
            "model": run.get("model"),
            "structured_response_transport": run.get("structured_response_transport"),
            "request_source": _request_source(run),
            "response_source": _response_source(run),
        },
        "request": _redact_provider_debug(run.get("raw_provider_request") or {}),
        "response": _redact_provider_debug(run.get("raw_provider_response") or {}),
        "structured_response": run.get("structured_response"),
    }
    if run.get("status"):
        payload["status"] = run.get("status")
    if run.get("error"):
        payload["error"] = _redact_provider_debug(run["error"])
    timing = {
        "started_at": run.get("started_at"),
        "finished_at": run.get("finished_at"),
        "duration_ms": run.get("duration_ms"),
        "model_wait_ms": run.get("model_wait_ms"),
        "provider_wait_ms": run.get("provider_wait_ms"),
        "model_profile": run.get("model_profile"),
        "api_profile": run.get("api_profile"),
    }
    if any(value is not None for value in timing.values()):
        payload["timing"] = timing
    if run.get("raw_model_io"):
        payload["raw_model_io"] = _redact_provider_debug(run["raw_model_io"])
    if run.get("raw_provider_requests"):
        payload["raw_provider_requests"] = _redact_provider_debug(
            run["raw_provider_requests"]
        )
    if run.get("raw_provider_responses"):
        payload["raw_provider_responses"] = _redact_provider_debug(
            run["raw_provider_responses"]
        )
    if run.get("transport_metrics") is not None:
        payload["transport_metrics"] = _redact_provider_debug(
            run["transport_metrics"]
        )
    if run.get("transport_attempts"):
        payload["transport_attempts"] = _redact_provider_debug(
            run["transport_attempts"]
        )
    return payload


def _write_agent_debug_files(
    *,
    sample_dir: Path,
    sample_id: str,
    role: str,
    role_index: int,
    run: dict[str, Any],
    occurrence: int = 1,
    agent_io_mode: str = "none",
) -> dict[str, str | None]:
    agent_io_mode = normalize_agent_io_mode(agent_io_mode)
    stem, occurrence_node_index = _agent_file_stem_for_occurrence(
        role,
        role_index,
        occurrence,
    )
    agent_file = _agent_file_refs(
        role=role,
        role_index=role_index,
        occurrence=occurrence,
        agent_io_mode=agent_io_mode,
    )
    if agent_io_mode == "none":
        return agent_file

    pretty_rel = Path("agent_io") / "pretty" / f"{stem}.md"
    raw_rel = Path("agent_io") / "raw" / f"{stem}.json"
    pretty_path = sample_dir / pretty_rel
    raw_path = sample_dir / raw_rel

    if _writes_raw(agent_io_mode):
        _strict_request_messages_from_run(sample_id=sample_id, role=role, run=run)
        if not run.get("error"):
            _strict_response_message_from_run(sample_id=sample_id, role=role, run=run)
    if _writes_pretty(agent_io_mode):
        pretty_path.parent.mkdir(parents=True, exist_ok=True)
        pretty_lines = _render_agent_pretty(
            sample_id=sample_id,
            role=role,
            run=run,
            raw_relative_path=f"../raw/{stem}.json"
            if _writes_raw(agent_io_mode)
            else None,
        )
        pretty_path.write_text("\n".join(pretty_lines).rstrip() + "\n", encoding="utf-8")
    if _writes_raw(agent_io_mode):
        _write_json(
            raw_path,
            _raw_agent_payload(
                role=role,
                node_index=occurrence_node_index,
                run=run,
            ),
        )
    return agent_file


def _normalize_cwe_debug_id(value: Any) -> str | None:
    text = str(value or "").strip().upper()
    if not text:
        return None
    match = re.search(r"CWE[-_ ]?(\d+)", text)
    if not match:
        return None
    return f"CWE-{match.group(1)}"


def _coerce_cwe_debug_ids(value: Any) -> list[str]:
    raw_items = value if isinstance(value, list) else [value]
    cwe_ids: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        cwe_id = _normalize_cwe_debug_id(item)
        if cwe_id is None or cwe_id in seen:
            continue
        cwe_ids.append(cwe_id)
        seen.add(cwe_id)
    return cwe_ids


def _cwe_debug_sort_key(cwe_id: str) -> tuple[int, str]:
    try:
        return (int(cwe_id.split("-", 1)[1]), cwe_id)
    except (IndexError, ValueError):
        return (10**9, cwe_id)


def _dataset_cwe_debug_names(sample_context: dict[str, Any]) -> dict[str, str]:
    metadata = (
        sample_context.get("evidence_profile", {}).get("metadata_evidence") or {}
    )
    names: dict[str, str] = {}
    for item in metadata.get("dataset_cwe_details") or []:
        if not isinstance(item, dict):
            continue
        cwe_id = _normalize_cwe_debug_id(item.get("cwe_id"))
        if cwe_id:
            names[cwe_id] = str(item.get("cwe_name") or "").strip()
    return names


def _dataset_cwe_debug_ids(sample_context: dict[str, Any]) -> list[str]:
    metadata = (
        sample_context.get("evidence_profile", {}).get("metadata_evidence") or {}
    )
    return _coerce_cwe_debug_ids(metadata.get("dataset_cwe_id") or [])


def _model_cwe_debug_ids(agent_runs: list[dict[str, Any]]) -> list[str]:
    by_role = {
        str(run.get("agent_role")): run.get("structured_response") or {}
        for run in agent_runs
    }
    ordered_values: list[Any] = []
    summary = by_role.get("annotation_summarizer") or {}
    cwe_response = by_role.get("cwe_candidate_validator") or {}
    ordered_values.extend(summary.get("final_cwe_id") or [])
    ordered_values.append(cwe_response.get("cwe_id"))
    ordered_values.append(cwe_response.get("current_best"))
    ordered_values.extend(cwe_response.get("selected_nodes") or [])
    for issue in cwe_response.get("issue_cwes") or cwe_response.get("issues") or []:
        if isinstance(issue, dict):
            ordered_values.append(issue.get("cwe_id"))

    cwe_ids: list[str] = []
    seen: set[str] = set()
    for cwe_id in _coerce_cwe_debug_ids(ordered_values):
        if cwe_id in seen:
            continue
        cwe_ids.append(cwe_id)
        seen.add(cwe_id)
    return cwe_ids


def _cwe_node_debug_name(
    *,
    cwe_graph: Any,
    cwe_id: str,
    fallback_names: dict[str, str],
) -> str:
    if cwe_id in getattr(cwe_graph, "nodes", {}):
        return str(cwe_graph.nodes[cwe_id].name)
    return fallback_names.get(cwe_id, "not in local CWE graph")


def _cwe_node_debug_abstraction(cwe_graph: Any, cwe_id: str) -> str:
    if cwe_id in getattr(cwe_graph, "nodes", {}):
        abstraction = str(getattr(cwe_graph.nodes[cwe_id], "abstraction", "") or "").strip()
        return abstraction or "unknown"
    return "missing"


def _cwe_png_label(
    *,
    cwe_graph: Any,
    cwe_id: str,
    fallback_names: dict[str, str],
) -> str:
    name = _cwe_node_debug_name(
        cwe_graph=cwe_graph,
        cwe_id=cwe_id,
        fallback_names=fallback_names,
    )
    wrapped_name = textwrap.wrap(name, width=22, max_lines=3, placeholder="...") or [""]
    return "\n".join([cwe_id, *wrapped_name])


def _cwe_branch_title(
    *,
    component: dict[str, Any],
    cwe_graph: Any,
) -> str:
    branch_name = (
        "Model CWE branch"
        if component.get("branch_type") == "model"
        else "Dataset CWE branch"
        if component.get("branch_type") == "dataset"
        else "CWE branch"
    )
    focal_cwe_id = str(component.get("focal_cwe_id") or "unknown")
    abstraction = _cwe_node_debug_abstraction(cwe_graph, focal_cwe_id)
    return f"{branch_name}: {focal_cwe_id} / {abstraction}"


def _spread_cwe_png_positions(
    cwe_ids: list[str],
    *,
    center: float = 0.0,
    spacing: float = 1.08,
) -> dict[str, float]:
    return {
        cwe_id: center + ((len(cwe_ids) - 1) / 2 - index) * spacing
        for index, cwe_id in enumerate(cwe_ids)
    }


def _focus_centered_cwe_png_positions(
    cwe_ids: list[str],
    *,
    focus_cwe_id: str,
    spacing: float = 1.08,
) -> dict[str, float]:
    if focus_cwe_id not in cwe_ids:
        return _spread_cwe_png_positions(cwe_ids, spacing=spacing)
    focus_index = cwe_ids.index(focus_cwe_id)
    before = list(reversed(cwe_ids[:focus_index]))
    after = cwe_ids[focus_index + 1 :]
    positions = {focus_cwe_id: 0.0}
    for index, cwe_id in enumerate(before, start=1):
        positions[cwe_id] = index * spacing
    for index, cwe_id in enumerate(after, start=1):
        positions[cwe_id] = -index * spacing
    return positions


def _add_cwe_png_node(
    *,
    nodes: dict[str, dict[str, Any]],
    cwe_id: str,
    x: int,
    y: float,
    present: bool,
    role: str,
) -> None:
    existing = nodes.get(cwe_id)
    if existing is None:
        nodes[cwe_id] = {
            "cwe_id": cwe_id,
            "x": x,
            "y": y,
            "present": present,
            "role": role,
        }
        return
    if existing["role"] in {"focus", "missing"}:
        return
    if role in {"focus", "missing"}:
        existing.update({"x": x, "y": y, "present": present, "role": role})


def _assign_cwe_descendant_png_positions(
    *,
    cwe_graph: Any,
    cwe_id: str,
    x: int,
    cursor: list[float],
    nodes: dict[str, dict[str, Any]],
    edges: list[tuple[str, str]],
    branch_nodes: set[str],
    visited: set[str],
) -> float:
    children = sorted(cwe_graph.children(cwe_id), key=_cwe_debug_sort_key)
    if not children:
        return float(nodes[cwe_id]["y"])

    child_y_values: list[float] = []
    for child in children:
        if child in nodes:
            edges.append((cwe_id, child))
            child_y_values.append(float(nodes[child]["y"]))
            continue
        visited.add(child)
        y = cursor[0]
        cursor[0] -= 1.08
        _add_cwe_png_node(
            nodes=nodes,
            cwe_id=child,
            x=x,
            y=y,
            present=True,
            role="descendant",
        )
        edges.append((cwe_id, child))
        branch_nodes.add(child)
        child_y_values.append(
            _assign_cwe_descendant_png_positions(
                cwe_graph=cwe_graph,
                cwe_id=child,
                x=x + 1,
                cursor=cursor,
                nodes=nodes,
                edges=edges,
                branch_nodes=branch_nodes,
                visited=visited,
            )
        )

    focus_y = sum(child_y_values) / len(child_y_values)
    if nodes[cwe_id]["role"] == "descendant":
        nodes[cwe_id]["y"] = focus_y
    return focus_y


def _cwe_branch_component(cwe_graph: Any, focal_cwe_id: str) -> dict[str, Any]:
    present = focal_cwe_id in getattr(cwe_graph, "nodes", {})
    branch_type = "cwe"
    if focal_cwe_id not in getattr(cwe_graph, "nodes", {}):
        return {
            "focal_cwe_id": focal_cwe_id,
            "present": False,
            "branch_type": branch_type,
            "nodes": {
                focal_cwe_id: {
                    "cwe_id": focal_cwe_id,
                    "x": 0,
                    "y": 0.0,
                    "present": False,
                    "role": "missing",
                }
            },
            "edges": [],
            "branch_nodes": {focal_cwe_id},
        }

    nodes: dict[str, dict[str, Any]] = {}
    edges: list[tuple[str, str]] = []
    branch_nodes = {focal_cwe_id}
    parents = sorted(cwe_graph.parents(focal_cwe_id), key=_cwe_debug_sort_key)

    if not parents:
        _add_cwe_png_node(
            nodes=nodes,
            cwe_id=focal_cwe_id,
            x=0,
            y=0.0,
            present=True,
            role="focus",
        )
        _assign_cwe_descendant_png_positions(
            cwe_graph=cwe_graph,
            cwe_id=focal_cwe_id,
            x=1,
            cursor=[0.0],
            nodes=nodes,
            edges=edges,
            branch_nodes=branch_nodes,
            visited={focal_cwe_id},
        )
        return {
            "focal_cwe_id": focal_cwe_id,
            "present": present,
            "branch_type": branch_type,
            "nodes": nodes,
            "edges": edges,
            "branch_nodes": branch_nodes,
        }

    sibling_set: set[str] = set()
    for parent in parents:
        sibling_set.update(cwe_graph.children(parent))
    siblings = sorted(sibling_set, key=_cwe_debug_sort_key)
    sibling_y = _focus_centered_cwe_png_positions(
        siblings,
        focus_cwe_id=focal_cwe_id,
    )
    parent_y = _spread_cwe_png_positions(parents)
    branch_nodes.update(parents)
    branch_nodes.update(siblings)

    for parent in parents:
        _add_cwe_png_node(
            nodes=nodes,
            cwe_id=parent,
            x=0,
            y=parent_y[parent],
            present=True,
            role="parent",
        )
    for sibling in siblings:
        _add_cwe_png_node(
            nodes=nodes,
            cwe_id=sibling,
            x=1,
            y=sibling_y[sibling],
            present=True,
            role="focus" if sibling == focal_cwe_id else "sibling",
        )
    for parent in parents:
        for sibling in cwe_graph.children(parent):
            if sibling in sibling_y:
                edges.append((parent, sibling))
    _assign_cwe_descendant_png_positions(
        cwe_graph=cwe_graph,
        cwe_id=focal_cwe_id,
        x=2,
        cursor=[0.0],
        nodes=nodes,
        edges=edges,
        branch_nodes=branch_nodes,
        visited={focal_cwe_id},
    )

    return {
        "focal_cwe_id": focal_cwe_id,
        "present": present,
        "branch_type": branch_type,
        "nodes": nodes,
        "edges": edges,
        "branch_nodes": branch_nodes,
    }


def _cwe_png_node_style(
    *,
    cwe_id: str,
    node: dict[str, Any],
    dataset_cwe_ids: set[str],
    model_cwe_ids: set[str],
) -> dict[str, Any]:
    is_dataset = cwe_id in dataset_cwe_ids
    is_model = cwe_id in model_cwe_ids
    if is_dataset and is_model:
        return {
            "facecolor": "#FFF7D6",
            "edgecolor": "#D92D20",
            "linewidth": 2.2,
            "linestyle": "-",
        }
    if is_dataset:
        return {
            "facecolor": "#FFF8F7",
            "edgecolor": "#D92D20",
            "linewidth": 2.0,
            "linestyle": "--" if not node["present"] else "-",
        }
    if is_model:
        return {
            "facecolor": "#F5FFF8",
            "edgecolor": "#16A34A",
            "linewidth": 2.0,
            "linestyle": "--" if not node["present"] else "-",
        }
    if node["role"] == "parent":
        return {
            "facecolor": "#FFFFFF",
            "edgecolor": "#4773A8",
            "linewidth": 1.0,
            "linestyle": "-",
        }
    return {
        "facecolor": "#FFFFFF",
        "edgecolor": "#D7DCE5",
        "linewidth": 0.7,
        "linestyle": "-",
    }


def _render_cwe_branch_map_png(
    *,
    output_path: Path,
    components: list[dict[str, Any]],
    cwe_graph: Any,
    fallback_names: dict[str, str],
    dataset_cwe_ids: set[str],
    model_cwe_ids: set[str],
) -> Path:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "CWE branch PNG generation requires matplotlib. "
            "Install matplotlib or disable debug trace output."
        ) from exc

    x_gap = 3.75
    row_gap = 2.0
    all_nodes: list[dict[str, Any]] = []
    all_edges: list[tuple[dict[str, Any], dict[str, Any]]] = []
    all_titles: list[dict[str, Any]] = []
    cursor_y = 0.0
    max_x = 0.0
    min_y = 0.0
    max_y = 0.0
    component_bounds: list[tuple[float, float]] = []

    for component_index, component in enumerate(components):
        component_nodes = list(component["nodes"].values())
        if not component_nodes:
            continue
        local_min_y = min(float(node["y"]) for node in component_nodes)
        local_max_y = max(float(node["y"]) for node in component_nodes)
        offset_y = cursor_y - local_max_y
        component_top = local_max_y + offset_y
        component_bottom = local_min_y + offset_y
        all_titles.append(
            {
                "text": _cwe_branch_title(component=component, cwe_graph=cwe_graph),
                "x": 0.0,
                "y": component_top + 0.62,
            }
        )
        component_bounds.append((component_bottom, component_top))
        global_nodes: dict[str, dict[str, Any]] = {}
        for node in component_nodes:
            global_node = dict(node)
            global_node["plot_x"] = float(node["x"]) * x_gap
            global_node["plot_y"] = float(node["y"]) + offset_y
            global_nodes[node["cwe_id"]] = global_node
            all_nodes.append(global_node)
            max_x = max(max_x, global_node["plot_x"])
            min_y = min(min_y, global_node["plot_y"])
            max_y = max(max_y, global_node["plot_y"])
        for source, target in component["edges"]:
            if source in global_nodes and target in global_nodes:
                all_edges.append((global_nodes[source], global_nodes[target]))
        cursor_y = component_bottom - row_gap
        if component_index == 0:
            max_y = max(max_y, component_top + 0.72)

    if not all_nodes:
        raise ValueError("Cannot render CWE branch map without nodes.")

    x_padding = 1.08
    y_padding = 1.0
    x_min = -x_padding
    x_max = max_x + x_padding
    y_min = min_y - y_padding
    y_max = max_y + y_padding
    figure_width = max(6.6, min(28.0, (x_max - x_min) * 0.9))
    figure_height = max(2.8, min(24.0, (y_max - y_min) * 0.48))
    fig, ax = plt.subplots(figsize=(figure_width, figure_height), dpi=200)
    fig.patch.set_facecolor("#F8F9FB")
    ax.set_facecolor("#F8F9FB")
    ax.set_axis_off()
    title_x = x_min + 0.18

    for index in range(1, len(component_bounds)):
        previous_bottom = component_bounds[index - 1][0]
        current_top = component_bounds[index][1]
        ax.axhline(
            y=(previous_bottom + current_top) / 2,
            xmin=0.02,
            xmax=0.98,
            color="#E4E7EC",
            linewidth=0.8,
            zorder=0,
        )

    for source, target in all_edges:
        ax.annotate(
            "",
            xy=(target["plot_x"] - 0.56, target["plot_y"]),
            xytext=(source["plot_x"] + 0.56, source["plot_y"]),
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#B7C0CC",
                "linewidth": 0.78,
                "alpha": 0.82,
                "shrinkA": 1,
                "shrinkB": 1,
                "connectionstyle": "arc3,rad=0.0",
            },
            zorder=1,
        )

    for title in all_titles:
        ax.text(
            title_x,
            title["y"],
            title["text"],
            ha="left",
            va="center",
            fontsize=10.4,
            fontweight="bold",
            color="#4B5563",
            zorder=2,
        )

    for node in all_nodes:
        style = _cwe_png_node_style(
            cwe_id=node["cwe_id"],
            node=node,
            dataset_cwe_ids=dataset_cwe_ids,
            model_cwe_ids=model_cwe_ids,
        )
        ax.text(
            node["plot_x"],
            node["plot_y"],
            _cwe_png_label(
                cwe_graph=cwe_graph,
                cwe_id=node["cwe_id"],
                fallback_names=fallback_names,
            ),
            ha="center",
            va="center",
            fontsize=6.9,
            linespacing=1.12,
            bbox={
                "boxstyle": "round,pad=0.24,rounding_size=0.035",
                "alpha": 0.96,
                **style,
            },
            zorder=3,
        )

    ax.text(
        0.01,
        0.985,
        "parent layer -> sibling/current layer -> selected CWE descendant layers",
        transform=ax.transAxes,
        fontsize=6.9,
        color="#697386",
        va="top",
    )
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.15)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.08, facecolor="#F8F9FB")
    plt.close(fig)
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise ValueError(f"Failed to render CWE branch PNG: {output_path}")
    return output_path


def _write_cwe_branch_map(
    *,
    sample_dir: Path,
    sample_context: dict[str, Any],
    agent_runs: list[dict[str, Any]],
    cwe_graph: Any | None,
) -> Path | None:
    if cwe_graph is None:
        return None

    dataset_cwe_ids = _dataset_cwe_debug_ids(sample_context)
    model_cwe_ids = _model_cwe_debug_ids(agent_runs)
    if not dataset_cwe_ids and not model_cwe_ids:
        return None

    fallback_names = _dataset_cwe_debug_names(sample_context)
    components: list[dict[str, Any]] = []
    model_branch_nodes: set[str] = set()
    rendered_model_cwe_ids: set[str] = set()
    for model_cwe_id in model_cwe_ids:
        if model_cwe_id in rendered_model_cwe_ids:
            continue
        component = _cwe_branch_component(cwe_graph, model_cwe_id)
        component["branch_type"] = "model"
        components.append(component)
        model_branch_nodes.update(component["branch_nodes"])
        rendered_model_cwe_ids.add(model_cwe_id)

    rendered_dataset_cwe_ids: set[str] = set()
    for dataset_cwe_id in dataset_cwe_ids:
        if dataset_cwe_id in model_branch_nodes:
            rendered_dataset_cwe_ids.add(dataset_cwe_id)
            continue
        if dataset_cwe_id in rendered_dataset_cwe_ids:
            continue
        component = _cwe_branch_component(cwe_graph, dataset_cwe_id)
        component["branch_type"] = "dataset"
        components.append(component)
        rendered_dataset_cwe_ids.add(dataset_cwe_id)

    map_path = sample_dir / "cwe_branch_map.png"
    return _render_cwe_branch_map_png(
        output_path=map_path,
        components=components,
        cwe_graph=cwe_graph,
        fallback_names=fallback_names,
        dataset_cwe_ids=set(dataset_cwe_ids),
        model_cwe_ids=set(model_cwe_ids),
    )


def _graph_lines_for_report(sample_context: dict[str, Any]) -> list[str]:
    route = sample_context.get("route")
    stop_node = str(sample_context.get("stop_node") or "")
    roles = set(sample_context.get("agent_roles") or [])
    lines = ["## Graph Nodes", ""]

    if route == "nonvul_assessment":
        independent = sample_context.get("nonvul_assessment_mode") == "independent_full"
        lines.extend(
            [
                "### nonvul_assessment",
                (
                    "START -> security_profiler -> security_verifier -> profile_gate -> "
                    "verifier_gate | END; verifier_gate -> annotation_summarizer"
                    if independent else
                    "START -> security_profiler -> profile_gate -> "
                    "security_verifier | END; security_verifier -> "
                    "verifier_gate -> annotation_summarizer"
                ),
                "",
            ]
        )
        return lines

    if roles.intersection({"code_evidence_checker", "context_evidence_checker", "evidence_reviewer"}):
        lines.extend(["### vul_assessment"])
        if "code_evidence_checker" in roles:
            lines.append("START -> code_evidence_checker")
        if "context_evidence_checker" in roles:
            lines.append("START -> context_evidence_checker")
        if "evidence_reviewer" in roles:
            predecessor = "code_evidence_checker + context_evidence_checker" if "context_evidence_checker" in roles else "code_evidence_checker"
            lines.append(f"{predecessor} -> evidence_reviewer")
        lines.append("")

    if stop_node in {
        "code_evidence_checker",
        "context_evidence_checker",
        "evidence_reviewer",
        "vul_assessment_gate",
    }:
        lines.extend(["### vul_assessment_gate", "evidence_reviewer -> vul_assessment_gate -> annotation_summarizer", ""])
        return lines

    if "line_localizer" in roles:
        causal_path = "evidence_reviewer -> line_localizer"
        if "patch_generator" in roles and "repair_reviewer" in roles:
            causal_path += " -> patch_generator -> repair_reviewer"
        lines.extend(
            [
                "### issue_localization",
                causal_path,
                "",
            ]
        )
    if "cwe_candidate_validator" in roles:
        cwe_path = (
            "repair_reviewer -> cwe_candidate_validator"
            if "repair_reviewer" in roles
            else "cwe_candidate_validator"
        )
        lines.extend(["### cwe_classification", cwe_path, ""])
    if "annotation_summarizer" in roles:
        summarizer_path = (
            "cwe_candidate_validator -> annotation_summarizer"
            if "cwe_candidate_validator" in roles
            else "annotation_summarizer"
        )
        lines.extend(
            [
                "### annotation_summarization",
                summarizer_path,
                "",
            ]
        )

    lines.extend(["### annotation_summarization", "stage gates -> annotation_summarizer", ""])
    return lines


def _stage_summary_from_agent_runs(
    *,
    sample_context: dict[str, Any],
    agent_files: list[dict[str, str | None]],
    agent_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    stages: dict[str, list[dict[str, Any]]] = {}
    summary_fields = [
        "status",
        "decision",
        "findings",
        "vulnerability_finding",
        "evidence_lines",
        "supported_metadata",
        "unsupported_or_missing_metadata",
        "issues",
        "patched_regions",
        "control",
        "fixed_issue_ids",
        "remaining_issues",
        "localization_requests",
        "merge_regions",
        "line_mapping",
        "fixed_issue_summaries",
        "feedback",
        "cwe_id",
        "issue_cwes",
        "selected_nodes",
        "current_best",
        "path_validation",
        "confidence",
        "final_lines",
        "final_cwe_id",
        "line_confidence",
        "cwe_confidence",
        "trace_digest",
        "missing_context",
        "reason",
    ]
    for index, run in enumerate(agent_runs):
        role = str(run.get("agent_role") or "")
        file_item = agent_files[index] if index < len(agent_files) else None
        node_index, stage = _role_layout(str(role), index + 1)
        if file_item:
            node_index = str(file_item.get("node_index") or node_index)
            stage = str(file_item.get("stage") or stage)
        response = (run or {}).get("structured_response") or {}
        item = {
            "role": role,
            "node_index": node_index,
            "ran": run is not None,
            "status": (run or {}).get("status"),
            "model": (run or {}).get("model"),
            "api_profile": (run or {}).get("api_profile"),
            "started_at": (run or {}).get("started_at"),
            "finished_at": (run or {}).get("finished_at"),
            "duration_ms": (run or {}).get("duration_ms"),
            "model_wait_ms": (run or {}).get("model_wait_ms"),
            "provider_wait_ms": (run or {}).get("provider_wait_ms"),
            "model_profile": (run or {}).get("model_profile"),
            "token_usage": (run or {}).get("token_usage"),
            "transport_metrics": (run or {}).get("transport_metrics"),
            "pretty": file_item.get("pretty") if file_item else None,
            "raw": file_item.get("raw") if file_item else None,
        }
        if (run or {}).get("error"):
            item["error"] = (run or {}).get("error")
        item.update({field: response.get(field) for field in summary_fields if field in response})
        stages.setdefault(stage, []).append(item)
    return {
        "schema_version": "flow4.annotation_workflow_stage_summary.v2",
        "sample_id": str(sample_context["sample_id"]),
        "workflow_mode": sample_context.get("workflow_mode"),
        "nonvul_assessment_mode": sample_context.get("nonvul_assessment_mode", "gated"),
        "agent_io_mode": sample_context.get("agent_io_mode", "none"),
        "debug_force_full_trace": bool(sample_context.get("debug_force_full_trace", False)),
        "route": sample_context.get("route"),
        "execution": sample_context.get("execution"),
        "decision": sample_context.get("decision"),
        "stop_node": sample_context.get("stop_node"),
        "review_queue_count": len(sample_context.get("review_queue") or []),
        "agent_error_count": len(sample_context.get("agent_errors") or []),
        "stages": stages,
    }


def _write_stage_summary(
    *,
    sample_dir: Path,
    sample_context: dict[str, Any],
    agent_files: list[dict[str, str | None]],
    agent_runs: list[dict[str, Any]],
) -> Path:
    stage_summary_path = sample_dir / "stage_summary.json"
    _write_json(
        stage_summary_path,
        _stage_summary_from_agent_runs(
            sample_context=sample_context,
            agent_files=agent_files,
            agent_runs=agent_runs,
        ),
    )
    return stage_summary_path


def write_incremental_agent_debug_artifact(
    *,
    sample_context: dict[str, Any],
    agent_runs: list[dict[str, Any]],
    output_dir: Path,
    run: dict[str, Any],
    sample_dir_layout: str = "nested",
    agent_io_mode: str = "none",
) -> Path:
    agent_io_mode = normalize_agent_io_mode(agent_io_mode)
    if sample_dir_layout not in {"nested", "direct"}:
        raise ValueError(
            "sample_dir_layout must be either 'nested' or 'direct', "
            f"got {sample_dir_layout!r}."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_context = {**sample_context, "agent_io_mode": agent_io_mode}
    sample_id = str(sample_context["sample_id"])
    sample_dir = output_dir if sample_dir_layout == "direct" else output_dir / f"sample_{sample_id}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    _sync_agent_io_dirs(sample_dir, agent_io_mode)

    role = str(run.get("agent_role") or "")
    role_occurrence = sum(1 for item in agent_runs if item.get("agent_role") == role)
    role_index = len(agent_runs)
    agent_file = _write_agent_debug_files(
        sample_dir=sample_dir,
        sample_id=sample_id,
        role=role,
        role_index=role_index,
        run=run,
        occurrence=role_occurrence,
        agent_io_mode=agent_io_mode,
    )
    agent_files: list[dict[str, str | None]] = []
    for index, item in enumerate(agent_runs):
        item_role = str(item.get("agent_role") or "")
        occurrence = sum(
            1
            for previous in agent_runs[: index + 1]
            if previous.get("agent_role") == item_role
        )
        agent_files.append(
            _agent_file_refs(
                role=item_role,
                role_index=index + 1,
                occurrence=occurrence,
                agent_io_mode=agent_io_mode,
            )
        )
    if agent_files:
        agent_files[-1] = agent_file
    partial_path = sample_dir / "partial_stage_summary.json"
    _write_json(
        partial_path,
        _stage_summary_from_agent_runs(
            sample_context=sample_context,
            agent_files=agent_files,
            agent_runs=agent_runs,
        ),
    )
    return partial_path


def _write_workflow_report(
    *,
    sample_dir: Path,
    sample_context: dict[str, Any],
    agent_files: list[dict[str, str | None]],
    graph_png_path: Path | None,
    cwe_branch_map_path: Path | None,
) -> Path:
    report_path = sample_dir / "workflow_report.md"
    graph_value = "not_rendered"
    if graph_png_path is not None:
        graph_value = os.path.relpath(graph_png_path, start=sample_dir)
    cwe_branch_map_value = "not_rendered"
    if cwe_branch_map_path is not None:
        cwe_branch_map_value = os.path.relpath(cwe_branch_map_path, start=sample_dir)

    lines = [
        f"# sample_{sample_context['sample_id']} annotation workflow trace",
        "",
        f"graph: {graph_value}",
        f"cwe_branch_map: {cwe_branch_map_value}",
        "",
        f"workflow_mode: {sample_context.get('workflow_mode')}",
        f"nonvul_assessment_mode: {sample_context.get('nonvul_assessment_mode', 'gated')}",
        f"agent_io_mode: {sample_context.get('agent_io_mode', 'none')}",
        f"debug_force_full_trace: {bool(sample_context.get('debug_force_full_trace', False))}",
        f"execution: {sample_context.get('execution')}",
        f"decision: {sample_context.get('decision')}",
        f"stop_node: {sample_context.get('stop_node')}",
        "stage_summary: stage_summary.json",
        "",
        *_graph_lines_for_report(sample_context),
        "## Node Files",
        "",
        "| node | pretty | raw |",
        "|---|---|---|",
    ]
    for item in agent_files:
        lines.append(
            f"| {item['role']} | {item.get('pretty') or 'not_written'} | "
            f"{item.get('raw') or 'not_written'} |"
        )

    review_queue = sample_context.get("review_queue") or []
    if review_queue:
        lines.extend(["", "## Review Queue", "", _json_block(review_queue[:5])])
    agent_errors = sample_context.get("agent_errors") or []
    if agent_errors:
        lines.extend(["", "## Agent Errors", "", _json_block(agent_errors[:5])])
    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return report_path


def write_annotation_workflow_debug_artifacts(
    *,
    sample_context: dict[str, Any],
    agent_runs: list[dict[str, Any]],
    output_dir: Path,
    summary: dict[str, Any] | None = None,
    graph_png_path: Path | None = None,
    sample_dir_layout: str = "nested",
    cwe_graph: Any | None = None,
    agent_io_mode: str = "none",
) -> Path:
    del summary
    agent_io_mode = normalize_agent_io_mode(agent_io_mode)
    if sample_dir_layout not in {"nested", "direct"}:
        raise ValueError(
            "sample_dir_layout must be either 'nested' or 'direct', "
            f"got {sample_dir_layout!r}."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_context = {**sample_context, "agent_io_mode": agent_io_mode}
    sample_id = str(sample_context["sample_id"])
    sample_dir = output_dir if sample_dir_layout == "direct" else output_dir / f"sample_{sample_id}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    (sample_dir / "workflow_report.md").unlink(missing_ok=True)
    (sample_dir / "stage_summary.json").unlink(missing_ok=True)
    (sample_dir / "cwe_branch_map.md").unlink(missing_ok=True)
    (sample_dir / "cwe_branch_map.png").unlink(missing_ok=True)
    (sample_dir / "cwe_retrieval.json").unlink(missing_ok=True)
    _sync_agent_io_dirs(sample_dir, agent_io_mode, reset=True)

    agent_files: list[dict[str, str | None]] = []
    role_index = 0
    role_occurrences: dict[str, int] = {}
    planned_roles = set(sample_context["agent_roles"])
    for run in agent_runs:
        role = str(run.get("agent_role") or "")
        if role not in planned_roles:
            continue
        role_index += 1
        role_occurrences[role] = role_occurrences.get(role, 0) + 1
        agent_files.append(
            _write_agent_debug_files(
                sample_dir=sample_dir,
                sample_id=sample_id,
                role=role,
                role_index=role_index,
                run=run,
                occurrence=role_occurrences[role],
                agent_io_mode=agent_io_mode,
            )
        )

    _write_stage_summary(
        sample_dir=sample_dir,
        sample_context=sample_context,
        agent_files=agent_files,
        agent_runs=agent_runs,
    )
    retrieval_runs = [
        run
        for run in agent_runs
        if run.get("agent_role") == "cwe_candidate_validator"
        and (run.get("cwe_tool_trace") or {}).get("method") == "retrieval"
    ]
    if retrieval_runs:
        _write_json(sample_dir / "cwe_retrieval.json", retrieval_runs[-1]["cwe_tool_trace"])
    cwe_branch_map_path = _write_cwe_branch_map(
        sample_dir=sample_dir,
        sample_context=sample_context,
        agent_runs=agent_runs,
        cwe_graph=cwe_graph,
    )
    return _write_workflow_report(
        sample_dir=sample_dir,
        sample_context=sample_context,
        agent_files=agent_files,
        graph_png_path=graph_png_path,
        cwe_branch_map_path=cwe_branch_map_path,
    )
