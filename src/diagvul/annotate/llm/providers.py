from __future__ import annotations

from dataclasses import asdict
from typing import Any

import httpx

from diagvul.annotate.config import AnnotateConfig, ModelProfile
from diagvul.annotate.llm.transport_trace import (
    TracedAsyncHttpxClient,
    TracedHttpxClient,
    instrument_async_httpx_client,
    instrument_httpx_client,
)


# OpenAI-compatible clients require a non-empty value during construction. This
# placeholder is removed from every outgoing no-auth request by the hooks below.
_NO_AUTH_API_KEY_PLACEHOLDER = "unused-no-auth-provider"


def _strip_authorization_header(request: httpx.Request) -> None:
    request.headers.pop("authorization", None)


async def _strip_authorization_header_async(request: httpx.Request) -> None:
    _strip_authorization_header(request)


def _no_auth_http_client(client: httpx.Client | None = None) -> httpx.Client:
    resolved = client or httpx.Client()
    request_hooks = resolved.event_hooks.setdefault("request", [])
    if _strip_authorization_header not in request_hooks:
        request_hooks.append(_strip_authorization_header)
    return resolved


def _no_auth_async_http_client(
    client: httpx.AsyncClient | None = None,
) -> httpx.AsyncClient:
    resolved = client or httpx.AsyncClient()
    request_hooks = resolved.event_hooks.setdefault("request", [])
    if _strip_authorization_header_async not in request_hooks:
        request_hooks.append(_strip_authorization_header_async)
    return resolved


def profile_public_dict(profile: ModelProfile) -> dict[str, Any]:
    payload = asdict(profile)
    payload["profile_path"] = str(profile.profile_path)
    payload["api_profile_path"] = str(profile.api_profile_path)
    payload["api_key_source"] = profile.api_key_source
    payload["api_key_present"] = bool(profile.api_key_value)
    payload["base_url_present"] = bool(profile.base_url)
    payload.pop("base_url", None)
    payload.pop("api_key_value", None)
    return payload


def build_chat_model(
    profile: ModelProfile,
    *,
    require_api_key: bool = True,
    http_client: httpx.Client | None = None,
    http_async_client: httpx.AsyncClient | None = None,
) -> Any:
    if profile.provider_kind != "openai_compatible":
        raise ValueError(f"Unsupported provider_kind: {profile.provider_kind}")
    api_key = profile.api_key_value
    authentication = "none" if profile.api_key_source == "none" else "bearer"
    if require_api_key and authentication == "bearer" and not api_key:
        raise EnvironmentError(f"API key is required for `{profile.name}`.")

    from langchain_openai import ChatOpenAI

    resolved_http_client = (
        instrument_httpx_client(http_client)
        if http_client is not None
        else TracedHttpxClient()
    )
    resolved_http_async_client = (
        instrument_async_httpx_client(http_async_client)
        if http_async_client is not None
        else TracedAsyncHttpxClient()
    )
    kwargs = {
        "model": profile.model,
        "base_url": profile.base_url,
        "api_key": api_key or _NO_AUTH_API_KEY_PLACEHOLDER,
        "timeout": profile.request_timeout_seconds,
        "max_retries": profile.transport_retries,
        "http_client": resolved_http_client,
        "http_async_client": resolved_http_async_client,
    }
    if profile.temperature is not None:
        kwargs["temperature"] = profile.temperature
    if profile.max_tokens is not None:
        kwargs["max_tokens"] = profile.max_tokens
    if profile.extra_body:
        kwargs["extra_body"] = profile.extra_body
    if authentication == "none":
        kwargs["http_client"] = _no_auth_http_client(resolved_http_client)
        kwargs["http_async_client"] = _no_auth_async_http_client(
            resolved_http_async_client
        )
    return ChatOpenAI(**kwargs)


class ProviderRegistry:
    def __init__(self, config: AnnotateConfig) -> None:
        self.config = config

    def profile_for_role(self, role: str) -> ModelProfile:
        return self.config.profile_for_role(role)

    def build_for_role(
        self,
        role: str,
        *,
        require_api_key: bool = True,
        http_client: httpx.Client | None = None,
        http_async_client: httpx.AsyncClient | None = None,
    ) -> Any:
        return build_chat_model(
            self.profile_for_role(role),
            require_api_key=require_api_key,
            http_client=http_client,
            http_async_client=http_async_client,
        )

    def describe(self) -> dict[str, Any]:
        return {
            role: profile_public_dict(self.profile_for_role(role))
            for role in sorted(self.config.agent_models)
        }
