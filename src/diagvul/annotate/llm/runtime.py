from __future__ import annotations

import asyncio
import copy
import inspect
import time
from contextvars import ContextVar
from datetime import datetime, timezone
from threading import Lock, Semaphore
from typing import Any, Callable

from langchain_core.messages import AIMessage

from diagvul.annotate.llm.agents import create_structured_agent
from diagvul.annotate.config import AnnotateConfig
from diagvul.annotate.llm.providers import ProviderRegistry
from diagvul.annotate.repair.projections import (
    build_localizer_projection,
    build_patch_projection,
    build_reviewer_projection,
)
from diagvul.annotate.repair.flow import materialize_patch_candidate
from diagvul.annotate.repair.registry import variant_code, variant_id
from diagvul.annotate.cwe.retrieval_runtime import CweRetrievalRuntime
from diagvul.annotate.schema import response_schema_for_role
from diagvul.annotate.cwe.traversal_runtime import (
    CweGraph,
    CweToolRuntime,
    make_langchain_cwe_tools,
)
from diagvul.annotate.inputs.evidence import numbered_code_text
from diagvul.annotate.llm.structured_output import (
    DIRECT_JSON_STRATEGIES,
    DirectStructuredChatInvoker,
    RetryableStructuredSemanticError,
)
from diagvul.annotate.trace.artifacts import RawModelIORecorder
from diagvul.annotate.llm.token_usage import TokenUsageRecorder, token_usage_from_agent_payload
from diagvul.annotate.llm.transport_trace import (
    TransportAttemptRecorder,
    capture_transport_attempts,
)
from diagvul.annotate.llm.messages import format_agent_user_content


DIRECT_RAW_MODEL_IO_TRANSPORTS = {
    "Direct ChatOpenAI(response_format=json_schema strict)+Pydantic validation",
    "Direct ChatOpenAI(response_format=json_object)+Pydantic validation",
    "Direct ChatOpenAI(prompt-json)+Pydantic validation",
}
RUNTIME_TOOLS_STRUCTURED_TRANSPORT = (
    "LangChain runtime tools + ToolStrategy(final structured response via tool calling)"
)


def structured_response_payload(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return value
    raise TypeError(f"Unexpected structured response type: {type(value)!r}")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AgentInvocationError(RuntimeError):
    """Wrap provider/model failures with workflow agent context."""


def _direct_raw_model_io_call(
    *,
    raw_provider_request: dict[str, Any],
    raw_provider_response: dict[str, Any],
    duration_ms: float | None,
) -> dict[str, Any]:
    messages = raw_provider_request.get("messages") or []
    input_messages = [messages] if isinstance(messages, list) else []
    output = {
        "generations": [],
        "llm_output": None,
    }
    if raw_provider_response:
        message = ((raw_provider_response.get("choices") or [{}])[0] or {}).get("message")
        if isinstance(message, dict):
            output["generations"] = [[{"message": message}]]
        output["llm_output"] = {
            "token_usage": raw_provider_response.get("usage"),
            "model_name": raw_provider_response.get("model"),
            "id": raw_provider_response.get("id"),
        }
    call: dict[str, Any] = {
        "input_messages": input_messages,
        "invocation_params": {
            key: value
            for key, value in raw_provider_request.items()
            if key != "messages"
        },
        "model_name": raw_provider_request.get("model"),
        "output": output,
    }
    if duration_ms is not None:
        call["duration_ms"] = duration_ms
    return call


class AnnotationWorkflowRuntime:
    def __init__(
        self,
        *,
        config: AnnotateConfig,
        providers: ProviderRegistry,
        cwe_graph: CweGraph | None,
        capture_model_io: bool = False,
        enable_cwe_retrieval: bool = True,
    ) -> None:
        self.config = config
        self.providers = providers
        self.cwe_graph = cwe_graph
        self.capture_model_io = capture_model_io
        self.agent_cache: dict[str, Any] = {}
        self.agent_cache_lock = Lock()
        self.cwe_retrieval_runtime: CweRetrievalRuntime | None = None
        self._agent_run_observer: ContextVar[
            Callable[[dict[str, Any]], Any] | None
        ] = ContextVar("agent_run_observer", default=None)
        self._runtime_event_observer: ContextVar[
            Callable[[dict[str, Any]], Any] | None
        ] = ContextVar("runtime_event_observer", default=None)
        self.model_semaphores = {
            profile_name: Semaphore(profile.max_concurrency)
            for profile_name, profile in config.model_profiles.items()
        }
        self.async_model_semaphores = {
            profile_name: asyncio.Semaphore(profile.max_concurrency)
            for profile_name, profile in config.model_profiles.items()
        }
        if enable_cwe_retrieval and config.cwe.method == "retrieval":
            cwe_profile_name = config.agent_models.get("cwe_candidate_validator")
            self.cwe_retrieval_runtime = CweRetrievalRuntime(
                config=config,
                providers=providers,
                validator_semaphore=(
                    self.async_model_semaphores.get(cwe_profile_name)
                    if cwe_profile_name
                    else None
                ),
                capture_model_io=capture_model_io,
                agent_run_observer=self._observe_external_agent_run,
            )

    def set_agent_run_observer(
        self,
        observer: Callable[[dict[str, Any]], Any] | None,
    ) -> None:
        self._agent_run_observer.set(observer)

    def set_runtime_event_observer(
        self,
        observer: Callable[[dict[str, Any]], Any] | None,
    ) -> None:
        self._runtime_event_observer.set(observer)

    async def _observe_external_agent_run(self, payload: dict[str, Any]) -> None:
        observer = self._agent_run_observer.get()
        if observer is None:
            return
        result = observer(payload)
        if inspect.isawaitable(result):
            await result

    async def _emit_runtime_event(self, payload: dict[str, Any]) -> None:
        observer = self._runtime_event_observer.get()
        if observer is None:
            return
        result = observer(payload)
        if inspect.isawaitable(result):
            await result

    def _cwe_stage_model(self, stage: str) -> str:
        if self.config.cwe.method != "retrieval":
            return ""
        if stage == "cwe_candidate_validator":
            profile = self.providers.profile_for_role("cwe_candidate_validator")
            return str(profile.model)
        section_name = {
            "cwe_semantic_retriever": "embedding",
            "cwe_reranker": "reranker",
        }.get(stage)
        if section_name is None:
            return ""
        section = self.config.cwe.retrieval.get(section_name) or {}
        return str(section.get("model") or section.get("profile") or "")

    async def aclose(self) -> None:
        if self.cwe_retrieval_runtime is not None:
            await self.cwe_retrieval_runtime.aclose()

    async def run_cwe_retrieval_stage(
        self,
        state: dict[str, Any],
        stage: str,
    ) -> dict[str, Any]:
        if self.cwe_retrieval_runtime is None:
            raise ValueError("CWE retrieval runtime was not initialized.")
        sample_id = str(state.get("sample_id") or "")
        model = self._cwe_stage_model(stage)
        await self._emit_runtime_event(
            {
                "event": "node_started",
                "sample_id": sample_id,
                "node": stage,
                "model": model,
                "kind": "cwe_retrieval",
            }
        )
        try:
            update = await self.cwe_retrieval_runtime.run_stage(state, stage)
        except asyncio.CancelledError:
            await self._emit_runtime_event(
                {
                    "event": "node_finished",
                    "sample_id": sample_id,
                    "node": stage,
                    "model": model,
                    "kind": "cwe_retrieval",
                    "status": "error",
                    "error_type": "CancelledError",
                    "message": "CWE retrieval stage was cancelled or timed out.",
                }
            )
            raise
        except Exception as exc:
            await self._emit_runtime_event(
                {
                    "event": "node_finished",
                    "sample_id": sample_id,
                    "node": stage,
                    "model": model,
                    "kind": "cwe_retrieval",
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            )
            raise
        metrics = list(update.get("cwe_retrieval_metrics") or [])
        metric = metrics[-1] if metrics else {}
        await self._emit_runtime_event(
            {
                "event": "node_finished",
                "sample_id": sample_id,
                "node": stage,
                "model": model,
                "kind": "cwe_retrieval",
                "status": str(metric.get("status") or "ok"),
                "request_count": int(metric.get("request_count") or 0),
                "token_usage": metric.get("token_usage") or {},
            }
        )
        if stage == "cwe_candidate_validator":
            observer = self._agent_run_observer.get()
            if observer is not None:
                for payload in update.get("agent_runs") or []:
                    observer_result = observer(payload)
                    if inspect.isawaitable(observer_result):
                        await observer_result
        return update

    def invoke_agent_role(self, state: dict[str, Any], role: str) -> dict[str, Any]:
        if role == "cwe_candidate_validator" and self.config.cwe.method == "retrieval":
            raise ValueError("CWE retrieval classification requires async workflow invocation.")
        agent_started_at = _utc_now_iso()
        agent_started_monotonic = time.perf_counter()
        if role not in state.get("agent_roles", []):
            raise ValueError(f"Agent role `{role}` is not planned for this sample.")
        contexts = state["contexts"]
        if role not in contexts:
            raise KeyError(f"Context for agent role `{role}` is missing.")
        node = copy.deepcopy(contexts[role])
        self._inject_previous_outputs(role=role, node=node, state=state)

        cwe_runtime: CweToolRuntime | None = None
        runtime_tools = None
        response_schema: type[Any] = response_schema_for_role(role)
        if role == "cwe_candidate_validator":
            if self.cwe_graph is None:
                raise ValueError(
                    "CWE graph was not loaded for full workflow mode."
                )
            cwe_runtime = CweToolRuntime(self.cwe_graph, self.config.cwe)
            runtime_tools = make_langchain_cwe_tools(cwe_runtime)

        agent = self._get_agent(
            role,
            node["system_prompt"],
            response_schema=response_schema,
            runtime_tools=runtime_tools,
        )
        recorder = RawModelIORecorder() if self.capture_model_io else None
        transport_recorder = TransportAttemptRecorder()
        usage_recorder = TokenUsageRecorder()
        profile = self.providers.profile_for_role(role)
        semaphore_wait_started = time.perf_counter()
        model_wait_ms = 0.0
        user_content = format_agent_user_content(
            role=role,
            role_prompt=str(node.get("role_prompt") or ""),
            context=node["payload"],
        )
        result: dict[str, Any] | None = None
        try:
            with self.model_semaphores[profile.name]:
                model_wait_ms = (time.perf_counter() - semaphore_wait_started) * 1000
                invoke_kwargs: dict[str, Any] = {}
                agent_config: dict[str, Any] = {"callbacks": [usage_recorder]}
                if recorder is not None:
                    agent_config["callbacks"].append(recorder)
                if role == "cwe_candidate_validator":
                    agent_config["recursion_limit"] = (
                        self.config.cwe.max_tool_calls * 2 + 8
                    )
                if agent_config:
                    invoke_kwargs["config"] = agent_config
                if isinstance(agent, DirectStructuredChatInvoker):
                    invoke_kwargs["semantic_validator"] = (
                        self._line_semantic_validator(
                            role=role,
                            payload=node["payload"],
                            sample_id=state.get("sample_id"),
                        )
                    )
                with capture_transport_attempts(transport_recorder):
                    result = agent.invoke(
                        {"messages": [{"role": "user", "content": user_content}]},
                        **invoke_kwargs,
                    )
            if not isinstance(result, dict):
                raise TypeError(
                    f"Agent `{role}` returned {type(result).__name__}, expected a mapping."
                )
            if runtime_tools:
                result.setdefault(
                    "structured_response_transport",
                    RUNTIME_TOOLS_STRUCTURED_TRANSPORT,
                )
            if "structured_response" not in result:
                raise ValueError(f"Agent `{role}` did not return `structured_response`.")
            structured_response_transport = self._result_structured_response_transport(
                role=role,
                result=result,
            )
            structured_response = structured_response_payload(
                result["structured_response"]
            )
            if cwe_runtime is not None:
                structured_response = cwe_runtime.auto_validate_decision(
                    structured_response,
                    expected_issue_ids=self._expected_cwe_issue_ids(node["payload"]),
                )
            self._validate_structured_response_lines(
                role=role,
                structured_response=structured_response,
                payload=node["payload"],
                sample_id=state.get("sample_id"),
            )
        except Exception as exc:
            self._emit_failure_payload(
                state=state,
                role=role,
                profile=profile,
                agent_started_at=agent_started_at,
                agent_started_monotonic=agent_started_monotonic,
                model_wait_ms=model_wait_ms,
                recorder=recorder,
                transport_recorder=transport_recorder,
                usage_recorder=usage_recorder,
                error=exc,
                result=result,
                structured_response_transport=(
                    RUNTIME_TOOLS_STRUCTURED_TRANSPORT if runtime_tools else None
                ),
            )
            raise AgentInvocationError(
                "Agent invocation failed: "
                f"sample_id={state.get('sample_id')}, "
                f"agent_role={role}, "
                f"profile={profile.name}, "
                f"model={profile.model}, "
                f"request_timeout_seconds={profile.request_timeout_seconds}, "
                f"transport_retries={profile.transport_retries}, "
                f"max_tokens={profile.max_tokens}, "
                f"error_type={type(exc).__name__}, "
                f"message={exc}"
            ) from exc
        payload = self._base_agent_payload(
            state=state,
            role=role,
            profile=profile,
            agent_started_at=agent_started_at,
            agent_started_monotonic=agent_started_monotonic,
            model_wait_ms=model_wait_ms,
            structured_response_transport=structured_response_transport,
        )
        payload.update(
            {
                "status": "ok",
                "structured_response": structured_response,
                "message_count": len(result.get("messages", [])),
            }
        )
        if cwe_runtime is not None:
            payload["cwe_tool_trace"] = cwe_runtime.to_trace()
        self._attach_raw_io(
            payload=payload,
            result=result,
            recorder=recorder,
        )
        self._attach_token_usage(
            payload=payload,
            usage_recorder=usage_recorder,
            result=result,
        )
        self._attach_transport_observability(
            payload=payload,
            recorder=transport_recorder,
        )
        observer = self._agent_run_observer.get()
        if observer is not None:
            observer(payload)
        return payload

    async def ainvoke_agent_role(self, state: dict[str, Any], role: str) -> dict[str, Any]:
        if role == "cwe_candidate_validator" and self.config.cwe.method == "retrieval":
            raise ValueError(
                "CWE retrieval classification must run through the staged "
                "cwe_classification graph."
            )
        agent_started_at = _utc_now_iso()
        agent_started_monotonic = time.perf_counter()
        if role not in state.get("agent_roles", []):
            raise ValueError(f"Agent role `{role}` is not planned for this sample.")
        contexts = state["contexts"]
        if role not in contexts:
            raise KeyError(f"Context for agent role `{role}` is missing.")
        node = copy.deepcopy(contexts[role])
        self._inject_previous_outputs(role=role, node=node, state=state)

        cwe_runtime: CweToolRuntime | None = None
        runtime_tools = None
        response_schema: type[Any] = response_schema_for_role(role)
        if role == "cwe_candidate_validator":
            if self.cwe_graph is None:
                raise ValueError(
                    "CWE graph was not loaded for full workflow mode."
                )
            cwe_runtime = CweToolRuntime(self.cwe_graph, self.config.cwe)
            runtime_tools = make_langchain_cwe_tools(cwe_runtime)

        agent = self._get_agent(
            role,
            node["system_prompt"],
            response_schema=response_schema,
            runtime_tools=runtime_tools,
        )
        recorder = RawModelIORecorder() if self.capture_model_io else None
        transport_recorder = TransportAttemptRecorder()
        usage_recorder = TokenUsageRecorder()
        profile = self.providers.profile_for_role(role)
        await self._emit_runtime_event(
            {
                "event": "node_started",
                "sample_id": str(state.get("sample_id") or ""),
                "node": role,
                "model": str(profile.model),
                "kind": "agent",
            }
        )
        semaphore_wait_started = time.perf_counter()
        model_wait_ms = 0.0
        user_content = format_agent_user_content(
            role=role,
            role_prompt=str(node.get("role_prompt") or ""),
            context=node["payload"],
        )
        result: dict[str, Any] | None = None
        try:
            async with self.async_model_semaphores[profile.name]:
                model_wait_ms = (time.perf_counter() - semaphore_wait_started) * 1000
                invoke_kwargs: dict[str, Any] = {}
                agent_config: dict[str, Any] = {"callbacks": [usage_recorder]}
                if recorder is not None:
                    agent_config["callbacks"].append(recorder)
                if role == "cwe_candidate_validator":
                    agent_config["recursion_limit"] = (
                        self.config.cwe.max_tool_calls * 2 + 8
                    )
                if agent_config:
                    invoke_kwargs["config"] = agent_config
                if isinstance(agent, DirectStructuredChatInvoker):
                    invoke_kwargs["semantic_validator"] = (
                        self._line_semantic_validator(
                            role=role,
                            payload=node["payload"],
                            sample_id=state.get("sample_id"),
                        )
                    )
                with capture_transport_attempts(transport_recorder):
                    result = await agent.ainvoke(
                        {"messages": [{"role": "user", "content": user_content}]},
                        **invoke_kwargs,
                    )
            if not isinstance(result, dict):
                raise TypeError(
                    f"Agent `{role}` returned {type(result).__name__}, expected a mapping."
                )
            if runtime_tools:
                result.setdefault(
                    "structured_response_transport",
                    RUNTIME_TOOLS_STRUCTURED_TRANSPORT,
                )
            if "structured_response" not in result:
                raise ValueError(f"Agent `{role}` did not return `structured_response`.")
            structured_response_transport = self._result_structured_response_transport(
                role=role,
                result=result,
            )
            structured_response = structured_response_payload(
                result["structured_response"]
            )
            if cwe_runtime is not None:
                structured_response = cwe_runtime.auto_validate_decision(
                    structured_response,
                    expected_issue_ids=self._expected_cwe_issue_ids(node["payload"]),
                )
            self._validate_structured_response_lines(
                role=role,
                structured_response=structured_response,
                payload=node["payload"],
                sample_id=state.get("sample_id"),
            )
        except asyncio.CancelledError as exc:
            failure_token_usage = self._invocation_token_usage(
                usage_recorder=usage_recorder,
                result=result,
                error=exc,
            )
            observer_result = self._emit_failure_payload(
                state=state,
                role=role,
                profile=profile,
                agent_started_at=agent_started_at,
                agent_started_monotonic=agent_started_monotonic,
                model_wait_ms=model_wait_ms,
                recorder=recorder,
                transport_recorder=transport_recorder,
                usage_recorder=usage_recorder,
                error=exc,
                result=result,
                structured_response_transport=(
                    RUNTIME_TOOLS_STRUCTURED_TRANSPORT if runtime_tools else None
                ),
            )
            if inspect.isawaitable(observer_result):
                await observer_result
            await self._emit_runtime_event(
                {
                    "event": "node_finished",
                    "sample_id": str(state.get("sample_id") or ""),
                    "node": role,
                    "model": str(profile.model),
                    "kind": "agent",
                    "status": "error",
                    "error_type": "CancelledError",
                    "message": "Agent node was cancelled or timed out.",
                    "token_usage": failure_token_usage,
                    "transport_metrics": transport_recorder.summary(),
                }
            )
            raise
        except Exception as exc:
            failure_token_usage = self._invocation_token_usage(
                usage_recorder=usage_recorder,
                result=result,
                error=exc,
            )
            observer_result = self._emit_failure_payload(
                state=state,
                role=role,
                profile=profile,
                agent_started_at=agent_started_at,
                agent_started_monotonic=agent_started_monotonic,
                model_wait_ms=model_wait_ms,
                recorder=recorder,
                transport_recorder=transport_recorder,
                usage_recorder=usage_recorder,
                error=exc,
                result=result,
                structured_response_transport=(
                    RUNTIME_TOOLS_STRUCTURED_TRANSPORT if runtime_tools else None
                ),
            )
            if inspect.isawaitable(observer_result):
                await observer_result
            await self._emit_runtime_event(
                {
                    "event": "node_finished",
                    "sample_id": str(state.get("sample_id") or ""),
                    "node": role,
                    "model": str(profile.model),
                    "kind": "agent",
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                    "token_usage": failure_token_usage,
                    "transport_metrics": transport_recorder.summary(),
                }
            )
            raise AgentInvocationError(
                "Agent invocation failed: "
                f"sample_id={state.get('sample_id')}, "
                f"agent_role={role}, "
                f"profile={profile.name}, "
                f"model={profile.model}, "
                f"request_timeout_seconds={profile.request_timeout_seconds}, "
                f"transport_retries={profile.transport_retries}, "
                f"max_tokens={profile.max_tokens}, "
                f"error_type={type(exc).__name__}, "
                f"message={exc}"
            ) from exc
        payload = self._base_agent_payload(
            state=state,
            role=role,
            profile=profile,
            agent_started_at=agent_started_at,
            agent_started_monotonic=agent_started_monotonic,
            model_wait_ms=model_wait_ms,
            structured_response_transport=structured_response_transport,
        )
        payload.update(
            {
                "status": "ok",
                "structured_response": structured_response,
                "message_count": len(result.get("messages", [])),
            }
        )
        if cwe_runtime is not None:
            payload["cwe_tool_trace"] = cwe_runtime.to_trace()
        self._attach_raw_io(
            payload=payload,
            result=result,
            recorder=recorder,
        )
        self._attach_token_usage(
            payload=payload,
            usage_recorder=usage_recorder,
            result=result,
        )
        self._attach_transport_observability(
            payload=payload,
            recorder=transport_recorder,
        )
        observer = self._agent_run_observer.get()
        if observer is not None:
            observer_result = observer(payload)
            if inspect.isawaitable(observer_result):
                await observer_result
        await self._emit_runtime_event(
            {
                "event": "node_finished",
                "sample_id": str(state.get("sample_id") or ""),
                "node": role,
                "model": str(profile.model),
                "kind": "agent",
                "status": "ok",
                "token_usage": payload.get("token_usage") or {},
                "transport_metrics": payload.get("transport_metrics") or {},
            }
        )
        return payload

    def _get_agent(
        self,
        role: str,
        system_prompt: str,
        *,
        response_schema: type[Any],
        runtime_tools: list[Any] | None = None,
    ) -> Any:
        if runtime_tools:
            profile = self.providers.profile_for_role(role)
            if not profile.tool_calling:
                raise ValueError(
                    f"Agent role `{role}` requires runtime tools, but model profile "
                    f"`{profile.name}` has tool_calling=false."
                )
            model = self.providers.build_for_role(role, require_api_key=True)
            return create_structured_agent(
                model=model,
                system_prompt=system_prompt,
                response_schema=response_schema,
                runtime_tools=runtime_tools,
                strategy="tool_strategy",
                max_model_calls=(
                    int(getattr(self.config.cwe, "max_tool_calls", 0))
                    + profile.structured_output.max_attempts
                ),
            )
        with self.agent_cache_lock:
            if role not in self.agent_cache:
                profile = self.providers.profile_for_role(role)
                strategy = profile.structured_output.strategy
                model = self.providers.build_for_role(role, require_api_key=True)
                if strategy in DIRECT_JSON_STRATEGIES:
                    self.agent_cache[role] = DirectStructuredChatInvoker(
                        model=model,
                        system_prompt=system_prompt,
                        response_schema=response_schema,
                        strategy=strategy,
                        max_attempts=profile.structured_output.max_attempts,
                    )
                else:
                    self.agent_cache[role] = create_structured_agent(
                        model=model,
                        system_prompt=system_prompt,
                        response_schema=response_schema,
                        strategy=strategy,
                        max_model_calls=profile.structured_output.max_attempts,
                    )
            return self.agent_cache[role]

    def _base_agent_payload(
        self,
        *,
        state: dict[str, Any],
        role: str,
        profile: Any,
        agent_started_at: str,
        agent_started_monotonic: float,
        model_wait_ms: float,
        structured_response_transport: str,
    ) -> dict[str, Any]:
        return {
            "schema_version": "flow4.annotation_workflow_agent_run.v1",
            "sample_id": state["sample_id"],
            "route": state["route"],
            "workflow_mode": state["workflow_mode"],
            "agent_role": role,
            "started_at": agent_started_at,
            "finished_at": _utc_now_iso(),
            "duration_ms": round((time.perf_counter() - agent_started_monotonic) * 1000, 3),
            "model_wait_ms": round(model_wait_ms, 3),
            "api_profile": profile.api_profile,
            "model_profile": profile.name,
            "model": profile.model,
            "structured_response_transport": structured_response_transport,
        }

    def _attach_raw_io(
        self,
        *,
        payload: dict[str, Any],
        result: dict[str, Any],
        recorder: RawModelIORecorder | None,
    ) -> None:
        if not self.capture_model_io:
            return
        if result.get("raw_provider_request"):
            payload["raw_provider_request"] = result["raw_provider_request"]
        if result.get("raw_provider_requests"):
            payload["raw_provider_requests"] = result["raw_provider_requests"]
        if result.get("raw_provider_response"):
            payload["raw_provider_response"] = result["raw_provider_response"]
        if result.get("raw_provider_responses"):
            payload["raw_provider_responses"] = result["raw_provider_responses"]
        recorder_calls = list(recorder.calls) if recorder is not None else []
        if recorder_calls:
            payload["raw_model_io"] = recorder_calls
            return
        if (
            payload.get("structured_response_transport") in DIRECT_RAW_MODEL_IO_TRANSPORTS
            and result.get("raw_provider_request")
        ):
            payload["raw_model_io"] = [
                _direct_raw_model_io_call(
                    raw_provider_request=result.get("raw_provider_request") or {},
                    raw_provider_response=result.get("raw_provider_response") or {},
                    duration_ms=payload.get("duration_ms"),
                )
            ]

    def _emit_failure_payload(
        self,
        *,
        state: dict[str, Any],
        role: str,
        profile: Any,
        agent_started_at: str,
        agent_started_monotonic: float,
        model_wait_ms: float,
        recorder: RawModelIORecorder | None,
        transport_recorder: TransportAttemptRecorder | None = None,
        usage_recorder: TokenUsageRecorder,
        error: BaseException,
        result: Any | None = None,
        structured_response_transport: str | None = None,
    ) -> Any:
        payload = self._base_agent_payload(
            state=state,
            role=role,
            profile=profile,
            agent_started_at=agent_started_at,
            agent_started_monotonic=agent_started_monotonic,
            model_wait_ms=model_wait_ms,
            structured_response_transport=(
                structured_response_transport
                or self._structured_response_transport(role=role)
            ),
        )
        payload.update(
            {
                "status": "error",
                "message_count": 0,
                "error": {
                    "error_type": type(error).__name__,
                    "message": str(error),
                },
            }
        )
        self._attach_raw_io(
            payload=payload,
            result=result if isinstance(result, dict) else {},
            recorder=recorder,
        )
        if self.capture_model_io:
            raw_provider_responses = getattr(error, "raw_provider_responses", None)
            if raw_provider_responses:
                payload["raw_provider_responses"] = raw_provider_responses
                payload["raw_provider_response"] = raw_provider_responses[-1]
            raw_provider_requests = getattr(error, "raw_provider_requests", None)
            if raw_provider_requests:
                payload["raw_provider_requests"] = raw_provider_requests
                payload["raw_provider_request"] = raw_provider_requests[-1]
        self._attach_token_usage(
            payload=payload,
            usage_recorder=usage_recorder,
            result=result if isinstance(result, dict) else None,
            error=error,
        )
        if transport_recorder is not None:
            self._attach_transport_observability(
                payload=payload,
                recorder=transport_recorder,
            )
        observer = self._agent_run_observer.get()
        if observer is None:
            return None
        return observer(payload)

    def _attach_transport_observability(
        self,
        *,
        payload: dict[str, Any],
        recorder: TransportAttemptRecorder,
    ) -> None:
        payload["transport_metrics"] = recorder.summary()
        if self.capture_model_io and recorder.attempts:
            payload["transport_attempts"] = recorder.attempts

    def _attach_token_usage(
        self,
        *,
        payload: dict[str, Any],
        usage_recorder: TokenUsageRecorder,
        result: dict[str, Any] | None = None,
        error: BaseException | None = None,
    ) -> None:
        payload["token_usage"] = self._invocation_token_usage(
            usage_recorder=usage_recorder,
            result=result,
            error=error,
        )

    def _invocation_token_usage(
        self,
        *,
        usage_recorder: TokenUsageRecorder,
        result: dict[str, Any] | None = None,
        error: BaseException | None = None,
    ) -> dict[str, Any]:
        if usage_recorder.model_calls:
            return usage_recorder.summary()
        usage_source: dict[str, Any] = {}
        for key in (
            "raw_provider_request",
            "raw_provider_requests",
            "raw_provider_response",
            "raw_provider_responses",
            "raw_model_io",
        ):
            if result is not None and key in result:
                usage_source[key] = result[key]
        if error is not None:
            for key in (
                "raw_provider_request",
                "raw_provider_requests",
                "raw_provider_response",
                "raw_provider_responses",
            ):
                value = getattr(error, key, None)
                if value:
                    usage_source[key] = value
        request_count = len(usage_source.get("raw_provider_requests") or [])
        if request_count == 0 and usage_source.get("raw_provider_request"):
            request_count = 1
        return token_usage_from_agent_payload(
            usage_source,
            default_model_calls=request_count or 1,
        )

    def _structured_response_transport(
        self,
        *,
        role: str,
    ) -> str:
        profile = self.providers.profile_for_role(role)
        strategy = profile.structured_output.strategy
        if strategy == "json_schema":
            return "Direct ChatOpenAI(response_format=json_schema strict)+Pydantic validation"
        if strategy == "tool_strategy":
            return "LangChain ToolStrategy(final structured response via tool calling)"
        if strategy == "json_object":
            return "Direct ChatOpenAI(response_format=json_object)+Pydantic validation"
        if strategy == "prompt_json":
            return "Direct ChatOpenAI(prompt-json)+Pydantic validation"
        raise ValueError(
            f"Unsupported structured output strategy for `{profile.name}`: {strategy!r}."
        )

    def _result_structured_response_transport(
        self,
        *,
        role: str,
        result: dict[str, Any],
    ) -> str:
        explicit = result.get("structured_response_transport")
        if explicit:
            return str(explicit)
        profile = self.providers.profile_for_role(role)
        if profile.structured_output.strategy == "tool_strategy":
            for message in reversed(list(result.get("messages") or [])):
                if not isinstance(message, AIMessage):
                    continue
                if not message.tool_calls and bool(message.content):
                    return (
                        "LangChain ToolStrategy(plain JSON fallback)"
                        "+Pydantic validation"
                    )
                break
        return self._structured_response_transport(role=role)

    def _inject_previous_outputs(
        self,
        *,
        role: str,
        node: dict[str, Any],
        state: dict[str, Any],
    ) -> None:
        payload = node["payload"]
        if role == "evidence_reviewer":
            summaries = [
                item
                for item in [
                    self._summary_for_role(state, "code_evidence_checker"),
                    self._summary_for_role(state, "context_evidence_checker"),
                ]
                if item is not None
            ]
            if summaries:
                payload["first_stage_agent_summaries"] = summaries
            return
        if role == "line_localizer":
            repair_state = state.get("repair_state") or {}
            payload.update(build_localizer_projection(repair_state))
            return
        if role == "patch_generator":
            repair_state = state.get("repair_state") or {}
            payload.update(build_patch_projection(repair_state))
            return
        if role == "repair_reviewer":
            repair_state = state.get("repair_state") or {}
            payload.update(build_reviewer_projection(repair_state))
            patch_run = self._run_by_role(state, "patch_generator")
            if patch_run is not None:
                structured = patch_run.get("structured_response") or {}
                candidate = dict(
                    patch_run.get("patch_candidate")
                    or materialize_patch_candidate(repair_state, structured)
                )
                payload["patch_diff"] = str(candidate.get("patch_diff") or "")
                repair_context = payload.setdefault("repair_context", {})
                if isinstance(repair_context, dict):
                    repair_context["candidate_code_line_count"] = len(
                        str(candidate.get("candidate_code") or "").splitlines()
                    )
            return
        if role == "cwe_candidate_validator":
            summary = self._repair_issue_report(state)
            if summary is not None:
                payload["issue_report"] = summary
            self._inject_annotation_code(payload, state)
            return
    def _run_by_role(self, state: dict[str, Any], role: str) -> dict[str, Any] | None:
        for run in reversed(list(state.get("agent_runs") or [])):
            if run.get("agent_role") == role:
                return run
        return None

    def _summary_for_role(self, state: dict[str, Any], role: str) -> dict[str, Any] | None:
        run = self._run_by_role(state, role)
        if run is None:
            return None
        return {
            "agent_role": role,
            "structured_response": run.get("structured_response") or {},
        }

    def _inject_annotation_code(
        self,
        payload: dict[str, Any],
        state: dict[str, Any],
    ) -> None:
        repair_state = state.get("repair_state") or {}
        annotation_variant_id = variant_id(repair_state, "annotation")
        if annotation_variant_id is None:
            raise ValueError(
                "CWE traversal input is missing variant_refs.annotation."
            )
        try:
            annotation_code = variant_code(repair_state, annotation_variant_id)
        except KeyError as exc:
            raise ValueError(
                "CWE traversal annotation variant is missing: "
                f"{annotation_variant_id}."
            ) from exc
        payload["numbered_code_text"] = numbered_code_text(annotation_code)

    def _repair_issue_report(self, state: dict[str, Any]) -> dict[str, Any] | None:
        repair_state = state.get("repair_state") or {}
        final_summary = repair_state.get("final_summary")
        if final_summary:
            return {
                "agent_role": "issue_report",
                "structured_response": {
                    "issues": final_summary.get("issues") or [],
                },
            }
        return None

    @staticmethod
    def _expected_cwe_issue_ids(payload: dict[str, Any]) -> list[str]:
        issue_report = payload.get("issue_report")
        if not isinstance(issue_report, dict):
            raise ValueError("CWE traversal input is missing issue_report.")
        structured = issue_report.get("structured_response")
        if not isinstance(structured, dict):
            raise ValueError(
                "CWE traversal issue_report is missing structured_response."
            )
        issues = structured.get("issues")
        if not isinstance(issues, list) or not issues:
            raise ValueError("CWE traversal issue_report must contain issues.")
        issue_ids: list[str] = []
        for issue in issues:
            if not isinstance(issue, dict):
                raise ValueError("CWE traversal issue_report contains a non-object issue.")
            issue_id = str(issue.get("issue_id") or "").strip()
            if not issue_id:
                raise ValueError("CWE traversal issue_report contains an empty issue_id.")
            issue_ids.append(issue_id)
        if len(issue_ids) != len(set(issue_ids)):
            raise ValueError("CWE traversal issue_report contains duplicate issue_id values.")
        return issue_ids

    @staticmethod
    def _payload_code_line_count(payload: dict[str, Any]) -> int:
        numbered_code = str(payload.get("numbered_code_text") or "")
        if not numbered_code.strip():
            return 0
        return len(numbered_code.splitlines())

    @staticmethod
    def _payload_candidate_line_count(payload: dict[str, Any]) -> int:
        repair_context = payload.get("repair_context") or {}
        if isinstance(repair_context, dict):
            value = repair_context.get("candidate_code_line_count")
            if isinstance(value, int) and value > 0:
                return value
        return 0

    @staticmethod
    def _payload_primary_fixed_line_count(payload: dict[str, Any]) -> int:
        assembly_context = payload.get("assembly_context") or {}
        if not isinstance(assembly_context, dict):
            return 0
        numbered_code = str(
            assembly_context.get("primary_fixed_code_candidate") or ""
        )
        if not numbered_code.strip():
            return 0
        return len(numbered_code.splitlines())

    @staticmethod
    def _plain_code_line_count(code: Any) -> int:
        if not isinstance(code, str) or not code.strip():
            return 0
        return len(code.splitlines())

    def _line_semantic_validator(
        self,
        *,
        role: str,
        payload: dict[str, Any],
        sample_id: Any,
    ) -> Callable[[Any], None]:
        def validate(value: Any) -> None:
            self._validate_structured_response_lines(
                role=role,
                structured_response=structured_response_payload(value),
                payload=payload,
                sample_id=sample_id,
            )

        return validate

    def _validate_structured_response_lines(
        self,
        *,
        role: str,
        structured_response: dict[str, Any],
        payload: dict[str, Any],
        sample_id: Any,
    ) -> None:
        code_line_count = self._payload_code_line_count(payload)
        if code_line_count < 1:
            raise ValueError(
                f"Cannot validate line numbers for sample id={sample_id!r}, "
                f"agent_role={role}: code line count is {code_line_count}."
            )

        def validate_line(value: Any, path: str) -> None:
            if value is None:
                return
            if not isinstance(value, int):
                raise RetryableStructuredSemanticError(
                    f"Invalid line number type for sample id={sample_id!r}, "
                    f"agent_role={role}, field={path}: {type(value)!r}."
                )
            valid_line_count = code_line_count_for_path(path)
            if value < 1 or value > valid_line_count:
                raise RetryableStructuredSemanticError(
                    f"Line number out of range for sample id={sample_id!r}, "
                    f"agent_role={role}, field={path}: line={value}, "
                    f"valid_range=1..{valid_line_count}."
                )

        def code_line_count_for_path(path: str) -> int:
            if role != "repair_reviewer":
                return code_line_count
            repair_context = payload.get("repair_context") or {}
            candidate_line_count = self._payload_candidate_line_count(payload)

            if path.startswith("remaining_issues"):
                if repair_context.get("retry_baseline") == "candidate_code":
                    if candidate_line_count < 1:
                        raise ValueError(
                            "Cannot validate repair_reviewer retry line numbers "
                            f"for sample id={sample_id!r}: candidate line count is missing."
                        )
                    return candidate_line_count
                return code_line_count
            if path.startswith("merge_regions"):
                primary_fixed_line_count = self._payload_primary_fixed_line_count(
                    payload
                )
                if primary_fixed_line_count < 1:
                    raise ValueError(
                        "Cannot validate repair_reviewer merge region lines "
                        f"for sample id={sample_id!r}: primary fixed candidate "
                        "line count is missing."
                    )
                return primary_fixed_line_count
            if path.startswith("line_mapping") and ".to_lines" in path:
                if candidate_line_count < 1:
                    raise ValueError(
                        "Cannot validate repair_reviewer line mapping "
                        f"for sample id={sample_id!r}: candidate line count is missing."
                    )
                return candidate_line_count
            if path.startswith("line_mapping") and ".from_line" in path:
                original_line_count = repair_context.get("mapping_source_line_count")
                if isinstance(original_line_count, int) and original_line_count > 0:
                    return original_line_count
                return code_line_count
            return code_line_count

        def walk(value: Any, path: str) -> None:
            if isinstance(value, dict):
                for key, child in value.items():
                    child_path = f"{path}.{key}" if path else str(key)
                    if key in {
                        "line",
                        "from_line",
                        "replace_start_line",
                        "replace_end_line",
                    }:
                        validate_line(child, child_path)
                    elif key in {
                        "primary_lines",
                        "supporting_lines",
                        "focus_lines",
                        "safety_lines",
                        "final_lines",
                        "to_lines",
                    }:
                        if not isinstance(child, list):
                            raise RetryableStructuredSemanticError(
                                f"Expected a line list for sample id={sample_id!r}, "
                                f"agent_role={role}, field={child_path}."
                            )
                        for index, line in enumerate(child):
                            validate_line(line, f"{child_path}[{index}]")
                    else:
                        walk(child, child_path)
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    walk(item, f"{path}[{index}]")

        walk(structured_response, "")
