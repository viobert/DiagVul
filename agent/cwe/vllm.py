from __future__ import annotations

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np


class CweVllmError(RuntimeError):
    def __init__(self, category: str, message: str) -> None:
        super().__init__(message)
        self.category = category


@dataclass(frozen=True)
class VllmClientConfig:
    base_url: str
    model: str
    timeout: float
    max_retries: int
    retry_backoff_seconds: float


def _retryable_status(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code <= 599


def _error_category_for_status(status_code: int) -> str:
    if status_code == 429:
        return "rate_limited"
    if 500 <= status_code <= 599:
        return "server_error"
    return "client_error"


class AsyncVllmClient:
    def __init__(self, config: VllmClientConfig) -> None:
        self.config = config
        self._client = httpx.AsyncClient(
            base_url=config.base_url.rstrip("/"),
            timeout=httpx.Timeout(config.timeout),
        )
        self._request_attempts: ContextVar[int] = ContextVar(
            f"cwe_vllm_request_attempts_{id(self)}",
            default=0,
        )

    def reset_request_attempts(self) -> None:
        self._request_attempts.set(0)

    def request_attempts(self) -> int:
        return self._request_attempts.get()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def health(self) -> dict[str, Any]:
        response = await self._request("GET", "/health")
        return {"status_code": response.status_code, "ok": True}

    async def models(self) -> list[str]:
        response = await self._request("GET", "/v1/models")
        payload = response.json()
        data = payload.get("data")
        if not isinstance(data, list):
            raise CweVllmError("schema_error", "/v1/models response missing data list.")
        models = [str(item.get("id") or "") for item in data if isinstance(item, dict)]
        if not models:
            raise CweVllmError("schema_error", "/v1/models returned no model ids.")
        return models

    async def embeddings(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise ValueError("embeddings requires at least one text.")
        response = await self._request(
            "POST",
            "/v1/embeddings",
            json={"model": self.config.model, "input": texts},
        )
        payload = response.json()
        data = payload.get("data")
        if not isinstance(data, list):
            raise CweVllmError("schema_error", "Embedding response missing data list.")
        ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
        vectors: list[list[float]] = []
        for item in ordered:
            if not isinstance(item, dict) or not isinstance(item.get("embedding"), list):
                raise CweVllmError("schema_error", "Embedding item missing embedding list.")
            vectors.append([float(value) for value in item["embedding"]])
        if len(vectors) != len(texts):
            raise CweVllmError(
                "schema_error",
                f"Embedding response returned {len(vectors)} vectors for {len(texts)} inputs.",
            )
        array = np.asarray(vectors, dtype=np.float32)
        if array.ndim != 2:
            raise CweVllmError("schema_error", f"Embedding shape is invalid: {array.shape}.")
        return array

    async def rerank(
        self,
        *,
        instruction: str,
        query: str,
        documents: list[str],
    ) -> list[float]:
        instruction = instruction.strip()
        if not instruction:
            raise ValueError("rerank requires a non-empty instruction.")
        if "\n" in instruction or "\r" in instruction:
            raise ValueError("rerank instruction must be one line.")
        if not documents:
            raise ValueError("rerank requires at least one document.")
        common = {"model": self.config.model, "instruction": instruction}
        request_options = [
            ("/rerank", {**common, "query": query, "documents": documents}),
            ("/rerank", {**common, "query": query, "texts": documents}),
            (
                "/score",
                {
                    **common,
                    "text_1": [query] * len(documents),
                    "text_2": documents,
                },
            ),
            (
                "/v1/score",
                {
                    **common,
                    "text_1": [query] * len(documents),
                    "text_2": documents,
                },
            ),
        ]
        last_error: CweVllmError | None = None
        for path, payload in request_options:
            try:
                response = await self._request("POST", path, json=payload)
                return _parse_rerank_response(response.json(), expected=len(documents))
            except CweVllmError as exc:
                last_error = exc
                if exc.category != "client_error":
                    raise
        if last_error is not None:
            raise last_error
        raise CweVllmError("schema_error", "Rerank request failed without an error.")

    async def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        attempts = self.config.max_retries + 1
        for attempt in range(attempts):
            self._request_attempts.set(self._request_attempts.get() + 1)
            try:
                response = await self._client.request(method, path, **kwargs)
            except httpx.TimeoutException as exc:
                if attempt < attempts - 1:
                    await asyncio.sleep(self.config.retry_backoff_seconds * (attempt + 1))
                    continue
                raise CweVllmError("timeout", f"{method} {path} timed out: {exc}") from exc
            except httpx.ConnectError as exc:
                if attempt < attempts - 1:
                    await asyncio.sleep(self.config.retry_backoff_seconds * (attempt + 1))
                    continue
                raise CweVllmError("connection_error", f"{method} {path} failed: {exc}") from exc
            except httpx.HTTPError as exc:
                raise CweVllmError("transport_error", f"{method} {path} failed: {exc}") from exc
            if response.status_code < 400:
                return response
            category = _error_category_for_status(response.status_code)
            if _retryable_status(response.status_code) and attempt < attempts - 1:
                await asyncio.sleep(self.config.retry_backoff_seconds * (attempt + 1))
                continue
            body = response.text[:1000]
            raise CweVllmError(
                category,
                f"{method} {path} returned HTTP {response.status_code}: {body}",
            )
        raise CweVllmError("unknown_error", f"{method} {path} failed after retries.")


def _parse_rerank_response(payload: dict[str, Any], *, expected: int) -> list[float]:
    raw_results = payload.get("results", payload.get("data"))
    if not isinstance(raw_results, list):
        raise CweVllmError("schema_error", "Rerank response missing results/data list.")
    scores_by_index: dict[int, float] = {}
    positional_scores: list[float] = []
    for position, item in enumerate(raw_results):
        if isinstance(item, dict):
            raw_score = (
                item.get("relevance_score")
                if "relevance_score" in item
                else item.get("score")
            )
            if raw_score is None:
                raw_score = item.get("logit")
            if raw_score is None:
                raise CweVllmError("schema_error", "Rerank item missing score.")
            index = item.get("index")
            if index is None:
                positional_scores.append(float(raw_score))
            else:
                scores_by_index[int(index)] = float(raw_score)
            continue
        positional_scores.append(float(item))
    if scores_by_index:
        missing = sorted(set(range(expected)) - set(scores_by_index))
        if missing:
            raise CweVllmError("schema_error", f"Rerank response missing indexes: {missing}")
        return [scores_by_index[index] for index in range(expected)]
    if len(positional_scores) != expected:
        raise CweVllmError(
            "schema_error",
            f"Rerank returned {len(positional_scores)} scores for {expected} documents.",
        )
    return positional_scores
