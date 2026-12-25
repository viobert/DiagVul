from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.structured_output import ToolStrategy

from diagvul.annotate.llm.structured_output import structured_output_recovery_middleware


def create_structured_agent(
    *,
    model: Any,
    system_prompt: str,
    response_schema: type[Any],
    runtime_tools: Sequence[Any] | None = None,
    strategy: str = "tool_strategy",
    max_model_calls: int = 3,
    name: str | None = None,
) -> Any:
    runtime_tool_list = list(runtime_tools or [])
    if strategy == "tool_strategy":
        response_format = ToolStrategy(response_schema, handle_errors=True)
    else:
        raise ValueError(
            "`strategy` must be one of "
            "['tool_strategy'] for LangChain structured agents, "
            f"got {strategy!r}."
        )
    return create_agent(
        model=model,
        tools=runtime_tool_list,
        system_prompt=system_prompt,
        response_format=response_format,
        middleware=[
            structured_output_recovery_middleware(
                response_schema=response_schema,
                runtime_tool_names={
                    name
                    for tool in runtime_tool_list
                    if (name := str(getattr(tool, "name", "") or "").strip())
                },
            ),
            ModelCallLimitMiddleware(
                run_limit=max_model_calls,
                exit_behavior="error",
            ),
        ],
        name=name,
    )
