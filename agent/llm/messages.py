from __future__ import annotations

import json
import re
from typing import Any


_CONDITIONAL_BLOCK_RE = re.compile(
    r"\{\{#\s*([a-zA-Z0-9_]+)\s*\}\}(.*?)\{\{/\s*\1\s*\}\}",
    re.DOTALL,
)
_PLACEHOLDER_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")


def _json_block(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def _has_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, dict):
        return any(_has_value(item) for item in value.values())
    if isinstance(value, (list, tuple, set)):
        return any(_has_value(item) for item in value)
    return True


def _compact_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _compact_value(item)
            for key, item in value.items()
            if _has_value(item)
        }
    if isinstance(value, (list, tuple, set)):
        return [_compact_value(item) for item in value if _has_value(item)]
    return value


def _format_value(key: str, value: Any) -> str:
    if key == "numbered_code_text":
        return str(value).rstrip()
    if isinstance(value, str):
        return value.rstrip()
    return _json_block(_compact_value(value))


def _render_conditional_blocks(prompt: str, context: dict[str, Any]) -> str:
    rendered = prompt
    while True:
        changed = False

        def replace(match: re.Match[str]) -> str:
            nonlocal changed
            changed = True
            key = match.group(1).strip()
            body = match.group(2)
            return body if _has_value(context.get(key)) else ""

        rendered = _CONDITIONAL_BLOCK_RE.sub(replace, rendered)
        if not changed:
            return rendered


def _render_placeholders(prompt: str, context: dict[str, Any]) -> str:
    def replace(match: re.Match[str]) -> str:
        key = match.group(1).strip()
        if key == "code":
            return _format_value("numbered_code_text", context.get("numbered_code_text", ""))
        if key not in context:
            return ""
        return _format_value(key, context[key])

    return _PLACEHOLDER_RE.sub(replace, prompt)


def format_agent_user_content(
    *,
    role: str,
    role_prompt: str = "",
    context: dict[str, Any],
) -> str:
    del role
    rendered = _render_conditional_blocks(role_prompt.strip(), context)
    rendered = _render_placeholders(rendered, context)
    return re.sub(r"\n{3,}", "\n\n", rendered).rstrip() + "\n"
