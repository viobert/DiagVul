from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from diagvul.annotate.llm.agents import create_structured_agent
from diagvul.annotate.config import (
    CWE_RETRIEVAL_VALIDATOR_MAX_REJECTED_ALTERNATIVES,
    AnnotateConfig,
    RetrievalCweConfig,
)
from diagvul.annotate.inputs.evidence import numbered_code_text
from diagvul.annotate.llm.messages import format_agent_user_content
from diagvul.annotate.llm.providers import ProviderRegistry
from diagvul.annotate.llm.prompts import (
    ANNOTATION_AGENT_SYSTEM,
    load_retrieval_candidate_validator_prompt,
)
from diagvul.annotate.repair.registry import (
    PRIMARY,
    mapped_primary_localization,
    variant_code,
    variant_id,
)
from diagvul.annotate.schema import CweCandidateValidationDecision, RepairIssueReport
from diagvul.annotate.llm.structured_output import (
    DIRECT_JSON_STRATEGIES,
    DirectStructuredChatInvoker,
)
from diagvul.annotate.llm.token_usage import (
    TokenUsageRecorder,
    token_usage_from_agent_payload,
)
from diagvul.annotate.llm.transport_trace import (
    TransportAttemptRecorder,
    capture_transport_attempts,
)
from diagvul.annotate.trace.artifacts import RawModelIORecorder

from .catalog import (
    BM25_DIRNAME,
    BM25_FILENAME,
    EMBEDDING_FILENAME,
    GRAPH_FILENAME,
    META_FILENAME,
    SUMMARY_FILENAME,
    TEXT_FILENAME,
    check_cwe_index,
)
from .models import CweDocument, RetrievalCandidate
from .retrieval import Bm25Index, expand_graph, reciprocal_rank_fusion
from .vllm import AsyncVllmClient, CweVllmError, VllmClientConfig


OPAQUE_CANDIDATE_TOKEN_RE = re.compile(r"^I\d+-C\d+$")
CWE_ID_RE = re.compile(r"\bCWE-\d+\b", re.IGNORECASE)


def _require_validator_text(value: Any, *, field_name: str) -> str:
    text = str(value or "")
    if not text.strip():
        raise ValueError(f"{field_name} must not be empty.")
    if CWE_ID_RE.search(text):
        raise ValueError(
            f"{field_name} must not contain a real CWE id; use opaque candidate tokens."
        )
    return text


class CandidateRejection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    token: str = Field(
        description="Opaque token of one rejected candidate from the same issue."
    )
    reason: str = Field(
        description="Concise evidence-based reason this candidate is a worse match."
    )

    @model_validator(mode="after")
    def _fields_are_valid(self) -> "CandidateRejection":
        if not OPAQUE_CANDIDATE_TOKEN_RE.fullmatch(self.token):
            raise ValueError("token must be an opaque candidate token such as I01-C03.")
        _require_validator_text(self.reason, field_name="rejected candidate reason")
        return self


class IssueCandidateValidationDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    issue_id: str = Field(description="Input issue_id, preserved exactly.")
    decision: Literal["select", "need_review"] = Field(
        description="Select one supplied token, or defer when no reliable match exists."
    )
    selected_token: str | None = Field(
        description="One opaque token from this issue, or null for need_review.",
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="High/medium for select; low for need_review."
    )
    reason: str = Field(
        description="Concise match or ambiguity explanation without a real CWE id."
    )
    rejected_candidates: list[CandidateRejection] = Field(
        max_length=CWE_RETRIEVAL_VALIDATOR_MAX_REJECTED_ALTERNATIVES,
        description="Up to three close supplied alternatives and their mismatches.",
    )

    @model_validator(mode="after")
    def _selected_token_matches_decision(self) -> "IssueCandidateValidationDecision":
        if not self.issue_id.strip():
            raise ValueError("issue_id must not be empty.")
        _require_validator_text(self.reason, field_name="decision reason")
        if self.decision == "select":
            if not str(self.selected_token or "").strip():
                raise ValueError("selected_token is required when decision=select.")
            if not OPAQUE_CANDIDATE_TOKEN_RE.fullmatch(str(self.selected_token)):
                raise ValueError(
                    "selected_token must be an opaque candidate token such as I01-C03."
                )
            if self.confidence == "low":
                raise ValueError("decision=select requires high or medium confidence.")
        else:
            if self.selected_token is not None:
                raise ValueError("selected_token must be null when decision=need_review.")
            if self.confidence != "low":
                raise ValueError("decision=need_review requires low confidence.")
        rejected_tokens = [item.token for item in self.rejected_candidates]
        if len(rejected_tokens) != len(set(rejected_tokens)):
            raise ValueError("rejected_candidates must not contain duplicate tokens.")
        if self.selected_token in rejected_tokens:
            raise ValueError("selected_token cannot also be rejected.")
        return self


class CandidateValidationBatchDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    issue_decisions: list[IssueCandidateValidationDecision] = Field(
        description="Exactly one decision for every input issue, in input order."
    )

    @model_validator(mode="after")
    def _issue_decisions_present(self) -> "CandidateValidationBatchDecision":
        if not self.issue_decisions:
            raise ValueError("issue_decisions is required.")
        issue_ids = [item.issue_id for item in self.issue_decisions]
        if len(issue_ids) != len(set(issue_ids)):
            raise ValueError("issue_decisions contains duplicate issue_id values.")
        return self


class CweValidatorInvocationError(RuntimeError):
    """Preserve validator inputs and model IO when an invocation fails."""

    def __init__(
        self,
        cause: BaseException,
        *,
        issue_traces: list[dict[str, Any]],
        raw_result: dict[str, Any],
        token_usage: dict[str, Any],
        queue_wait_ms: float,
        provider_ms: float,
    ) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.issue_traces = issue_traces
        self.raw_result = raw_result
        self.token_usage = token_usage
        self.queue_wait_ms = queue_wait_ms
        self.provider_ms = provider_ms


@dataclass(frozen=True)
class RetrievalIssueQuery:
    issue_id: str
    lexical_query: str
    semantic_query: str
    evidence: dict[str, Any]

    @property
    def query_id(self) -> str:
        return self.issue_id


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _structured_response_payload(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return value
    raise TypeError(f"Unexpected structured response type: {type(value)!r}")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _without_cwe_ids(value: Any) -> str:
    return CWE_ID_RE.sub("related weakness", str(value or ""))


def _read_documents(path: Path) -> list[CweDocument]:
    documents: list[CweDocument] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(raw, dict):
                raise ValueError(f"Expected object at {path}:{line_number}.")
            documents.append(CweDocument(**raw))
    return documents


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Embedding service returned a zero vector.")
    return vectors / norms


def _format_embedding_query(*, instruction: str, query: str) -> str:
    instruction = instruction.strip()
    query = query.strip()
    if not instruction:
        raise ValueError("Embedding query instruction must not be empty.")
    if "\n" in instruction or "\r" in instruction:
        raise ValueError("Embedding query instruction must be one line.")
    if not query:
        raise ValueError("Embedding query must not be empty.")
    return f"Instruct: {instruction}\nQuery: {query}"


def _rank_map(ranking: list[tuple[str, float]]) -> dict[str, int]:
    return {cwe_id: rank for rank, (cwe_id, _) in enumerate(ranking, start=1)}


def _candidate_payloads(
    *,
    stage_rankings: dict[str, list[tuple[str, float]]],
    documents: dict[str, CweDocument],
    graph_sources: dict[str, list[str]],
) -> list[dict[str, Any]]:
    candidate_ids: list[str] = []
    for stage in ("rerank", "graph", "rrf", "semantic", "lexical"):
        for cwe_id, _score in stage_rankings.get(stage, []):
            if cwe_id not in candidate_ids:
                candidate_ids.append(cwe_id)
    score_maps = {stage: dict(ranking) for stage, ranking in stage_rankings.items()}
    rank_maps = {stage: _rank_map(ranking) for stage, ranking in stage_rankings.items()}
    payloads: list[dict[str, Any]] = []
    for cwe_id in candidate_ids:
        document = documents[cwe_id]
        payloads.append(
            RetrievalCandidate(
                cwe_id=cwe_id,
                name=document.name,
                semantic_text=document.semantic_text,
                scores={
                    stage: scores[cwe_id]
                    for stage, scores in score_maps.items()
                    if cwe_id in scores
                },
                ranks={
                    stage: ranks[cwe_id]
                    for stage, ranks in rank_maps.items()
                    if cwe_id in ranks
                },
                graph_sources=graph_sources.get(cwe_id, []),
            ).to_dict()
        )
    return payloads


def _localized_issues(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    issues: dict[str, dict[str, Any]] = {}
    for run in state.get("agent_runs") or []:
        if not isinstance(run, dict) or run.get("agent_role") != "line_localizer":
            continue
        response = run.get("structured_response") or {}
        for issue in response.get("issues") or []:
            if not isinstance(issue, dict):
                continue
            issue_id = str(issue.get("issue_id") or "").strip()
            if issue_id:
                issues[issue_id] = issue
    return issues


def _repair_final_issues(state: dict[str, Any]) -> list[dict[str, Any]]:
    repair_state = state.get("repair_state") or {}
    final_summary = repair_state.get("final_summary") or {}
    issues = final_summary.get("issues") or []
    return [issue for issue in issues if isinstance(issue, dict)]


def _annotation_code_from_state(state: dict[str, Any]) -> tuple[str, str]:
    registry = state.get("repair_state")
    if not isinstance(registry, dict):
        raise ValueError("CWE input is missing repair_state.")
    annotation_variant_id = variant_id(registry, "annotation")
    if annotation_variant_id is None:
        raise ValueError("CWE input is missing variant_refs.annotation.")
    try:
        code = variant_code(registry, annotation_variant_id)
    except KeyError as exc:
        raise ValueError(
            f"CWE annotation variant is missing: {annotation_variant_id}."
        ) from exc
    return annotation_variant_id, code


def _registry_issue_evidence(
    state: dict[str, Any],
    issue_id: str,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    registry = state.get("repair_state") or {}
    issue = (registry.get("issues_by_id") or {}).get(issue_id)
    if not isinstance(issue, dict):
        return None, {}
    if str(issue.get("kind") or "") != PRIMARY:
        raise ValueError(
            f"repair registry final_summary references non-primary issue {issue_id}."
        )
    initial = issue.get("initial_localization")
    mapped = mapped_primary_localization(registry, issue_id)
    localized = initial if isinstance(initial, dict) else mapped
    evidence = {
        "localized_issue": copy.deepcopy(localized) if localized else {},
        "initial_localization": (
            copy.deepcopy(initial) if isinstance(initial, dict) else {}
        ),
        "mapped_localization": copy.deepcopy(mapped) if isinstance(mapped, dict) else {},
    }
    return localized if isinstance(localized, dict) else None, evidence


def _fallback_issue_evidence(
    state: dict[str, Any],
    issue_id: str,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    localized = _localized_issues(state).get(issue_id)
    evidence = {
        "localized_issue": copy.deepcopy(localized) if localized else {},
        "initial_localization": {},
        "mapped_localization": {},
    }
    return localized, evidence


def _role_reasons(
    localization: dict[str, Any] | None,
    roles: set[str],
) -> list[str]:
    if not isinstance(localization, dict):
        return []
    return [
        str(line.get("reason") or "").strip()
        for line in localization.get("line_roles") or []
        if isinstance(line, dict)
        and line.get("role") in roles
        and str(line.get("reason") or "").strip()
    ]


def build_retrieval_queries_from_state(
    state: dict[str, Any],
    *,
    max_issues_per_sample: int,
    root_role_fallback: str = "sink",
) -> list[RetrievalIssueQuery]:
    final_issues = _repair_final_issues(state)
    if not final_issues:
        raise ValueError("CWE retrieval requires repair registry final_summary.issues.")
    if len(final_issues) > max_issues_per_sample:
        raise ValueError(
            f"CWE retrieval got {len(final_issues)} issues, exceeding "
            f"query.max_issues_per_sample={max_issues_per_sample}."
        )
    queries: list[RetrievalIssueQuery] = []
    for final_issue in final_issues:
        report = RepairIssueReport.model_validate(final_issue)
        issue_id = report.issue_id
        localized, evidence = _registry_issue_evidence(state, issue_id)
        if localized is None:
            localized, evidence = _fallback_issue_evidence(state, issue_id)
        if localized is None:
            raise ValueError(
                f"repair registry final_summary references unknown localized issue {issue_id}."
            )
        summary = str(localized.get("summary") or "").strip()
        if not summary:
            raise ValueError(
                f"CWE retrieval requires a localized summary for {issue_id}."
            )
        root_reasons = _role_reasons(localized, {"root_cause"})
        if not root_reasons and root_role_fallback == "sink":
            root_reasons = _role_reasons(localized, {"sink"})
        if not root_reasons:
            raise ValueError(f"CWE retrieval has no root_cause/sink reason for {issue_id}.")
        mapped_reasons = _role_reasons(
            evidence.get("mapped_localization"),
            {"root_cause", "sink"},
        )
        semantic_parts = [*root_reasons]
        for reason in mapped_reasons:
            if reason not in semantic_parts:
                semantic_parts.append(reason)
        if report.reason_summary not in semantic_parts:
            semantic_parts.append(report.reason_summary)
        evidence["repair_issue"] = copy.deepcopy(final_issue)
        queries.append(
            RetrievalIssueQuery(
                issue_id=issue_id,
                lexical_query="\n".join([summary, *report.keywords]),
                semantic_query="\n\n".join(semantic_parts),
                evidence=evidence,
            )
        )
    return queries


class CweRetrievalRuntime:
    def __init__(
        self,
        *,
        config: AnnotateConfig,
        providers: ProviderRegistry,
        validator_semaphore: asyncio.Semaphore | None = None,
        capture_model_io: bool = False,
        agent_run_observer: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        if not isinstance(config.cwe, RetrievalCweConfig):
            raise TypeError("CweRetrievalRuntime requires RetrievalCweConfig.")
        self.config = config
        self.providers = providers
        retrieval = config.cwe.retrieval
        if not retrieval:
            raise ValueError("CWE retrieval config is empty.")
        self.retrieval = retrieval
        artifacts_dir = Path(str(config.cwe.artifacts_dir))
        check_cwe_index(artifacts_dir)
        self.artifacts_dir = artifacts_dir
        self.documents_list = _read_documents(artifacts_dir / TEXT_FILENAME)
        self.documents = {document.cwe_id: document for document in self.documents_list}
        self.bm25 = Bm25Index(_read_json(artifacts_dir / BM25_DIRNAME / BM25_FILENAME))
        self.graph = _read_json(artifacts_dir / GRAPH_FILENAME)
        self.meta = _read_json(artifacts_dir / META_FILENAME)
        self.summary = _read_json(artifacts_dir / SUMMARY_FILENAME)
        with np.load(artifacts_dir / EMBEDDING_FILENAME, allow_pickle=False) as data:
            self.embedding_ids = data["ids"].astype(str).tolist()
            self.embedding_vectors = np.asarray(data["vectors"], dtype=np.float32)
        expected_ids = [document.cwe_id for document in self.documents_list]
        if self.embedding_ids != expected_ids:
            raise ValueError("CWE retrieval embedding ids do not match cwe_text.jsonl.")
        embedding_config = retrieval["embedding"]
        if bool(embedding_config["normalize"]):
            self.embedding_vectors = _normalize_rows(self.embedding_vectors)
        expected_dimensions = int(embedding_config["dimensions"])
        if self.embedding_vectors.shape[1] != expected_dimensions:
            raise ValueError(
                "CWE retrieval embedding dimension mismatch: "
                f"artifact={self.embedding_vectors.shape[1]}, "
                f"config={expected_dimensions}."
            )
        self._validate_artifact_contract()
        self.artifact_fingerprint = self._artifact_fingerprint()
        self.embedding_client = AsyncVllmClient(
            VllmClientConfig(
                base_url=str(embedding_config["base_url"]),
                model=str(embedding_config["model"]),
                timeout=float(embedding_config["timeout"]),
                max_retries=int(embedding_config["max_retries"]),
                retry_backoff_seconds=float(
                    embedding_config.get("retry_backoff_seconds") or 0.5
                ),
            )
        )
        reranker_config = retrieval["reranker"]
        self.reranker_client = AsyncVllmClient(
            VllmClientConfig(
                base_url=str(reranker_config["base_url"]),
                model=str(reranker_config["model"]),
                timeout=float(reranker_config["timeout"]),
                max_retries=int(reranker_config["max_retries"]),
                retry_backoff_seconds=float(
                    reranker_config.get("retry_backoff_seconds") or 0.5
                ),
            )
        )
        self.embedding_semaphore = asyncio.Semaphore(int(embedding_config["max_in_flight"]))
        self.reranker_semaphore = asyncio.Semaphore(int(reranker_config["max_in_flight"]))
        self.validator_semaphore = validator_semaphore
        self.capture_model_io = capture_model_io
        self.agent_run_observer = agent_run_observer
        self._validator_agent: Any | None = None
        self._validator_lock = asyncio.Lock()

    async def aclose(self) -> None:
        await self.embedding_client.aclose()
        await self.reranker_client.aclose()

    def _validate_artifact_contract(self) -> None:
        expected_version = str(self.config.cwe.version)
        if str(self.summary.get("cwe_version") or "") != expected_version:
            raise ValueError(
                "CWE retrieval artifact version mismatch: "
                f"artifact={self.summary.get('cwe_version')!r}, config={expected_version!r}."
            )
        if int(self.summary.get("usable_documents") or 0) != len(self.documents_list):
            raise ValueError("CWE retrieval artifact document count is inconsistent.")
        semantic = self.summary.get("semantic_embeddings") or {}
        configured = self.retrieval["embedding"]
        checks = {
            "model": (str(semantic.get("model") or ""), str(configured["model"])),
            "dimensions": (int(semantic.get("dimensions") or 0), int(configured["dimensions"])),
            "normalized": (bool(semantic.get("normalized")), bool(configured["normalize"])),
        }
        mismatches = {
            key: {"artifact": values[0], "config": values[1]}
            for key, values in checks.items()
            if values[0] != values[1]
        }
        if mismatches:
            raise ValueError(f"CWE retrieval artifact/config mismatch: {mismatches}.")

    def _artifact_fingerprint(self) -> str:
        digest = hashlib.sha256()
        for relative in (
            TEXT_FILENAME,
            META_FILENAME,
            GRAPH_FILENAME,
            EMBEDDING_FILENAME,
            SUMMARY_FILENAME,
            f"{BM25_DIRNAME}/{BM25_FILENAME}",
        ):
            path = self.artifacts_dir / relative
            digest.update(relative.encode("utf-8"))
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
        return f"sha256:{digest.hexdigest()}"

    async def check_services(self) -> dict[str, Any]:
        embedding_health, reranker_health = await asyncio.gather(
            self.embedding_client.health(),
            self.reranker_client.health(),
        )
        embedding_models = await self.embedding_client.models()
        reranker_models = await self.reranker_client.models()
        embedding_model = str(self.retrieval["embedding"]["model"])
        reranker_model = str(self.retrieval["reranker"]["model"])
        if embedding_model not in embedding_models:
            raise ValueError(
                f"Embedding service model mismatch: expected {embedding_model}, "
                f"available={embedding_models}."
            )
        if reranker_model not in reranker_models:
            raise ValueError(
                f"Reranker service model mismatch: expected {reranker_model}, "
                f"available={reranker_models}."
            )
        sample_vector = await self._embed_queries(["CWE retrieval health check"])
        dimensions = int(self.retrieval["embedding"]["dimensions"])
        if sample_vector.shape != (1, dimensions):
            raise ValueError(
                f"Embedding health check returned shape {sample_vector.shape}, "
                f"expected (1, {dimensions})."
            )
        smoke_scores = await self._rerank(
            query="buffer overflow write",
            documents=["write past fixed stack buffer", "authentication policy"],
        )
        if len(smoke_scores) != 2:
            raise ValueError("Reranker health check returned an invalid score count.")
        if smoke_scores[0] - smoke_scores[1] < 0.1:
            raise ValueError(
                "Reranker health check failed ranking smoke test: "
                "expected relevant score margin >= 0.1 over irrelevant score, "
                f"got {smoke_scores}. Check the configured score/chat template."
            )
        return {
            "embedding_health": embedding_health,
            "reranker_health": reranker_health,
            "embedding_models": embedding_models,
            "reranker_models": reranker_models,
            "embedding_dimensions": dimensions,
            "reranker_smoke_scores": smoke_scores,
            "artifact_fingerprint": self.artifact_fingerprint,
        }

    async def run_stage(self, state: dict[str, Any], stage: str) -> dict[str, Any]:
        handlers = {
            "cwe_query_builder": self._stage_cwe_query_builder,
            "cwe_lexical_retriever": self._stage_cwe_lexical_retriever,
            "cwe_semantic_retriever": self._stage_cwe_semantic_retriever,
            "cwe_graph_expander": self._stage_cwe_graph_expander,
            "cwe_reranker": self._stage_reranker,
            "cwe_candidate_validator": self._stage_cwe_candidate_validator,
        }
        if stage not in handlers:
            raise ValueError(f"Unknown CWE retrieval stage: {stage}")
        if state.get("cwe_retrieval_errors") and stage != "cwe_candidate_validator":
            now = _utc_now_iso()
            return {
                "cwe_retrieval_metrics": [self._stage_metric(
                    stage=stage,
                    status="skipped",
                    started_at=now,
                    finished_at=now,
                    duration_ms=0.0,
                    error_category="dependency_error",
                )]
            }
        started_at = _utc_now_iso()
        started = time.perf_counter()
        try:
            update, details = await handlers[stage](state)
            stage_status = str(details.pop("_status", "ok"))
            metric = self._stage_metric(
                stage=stage,
                status=stage_status,
                started_at=started_at,
                finished_at=_utc_now_iso(),
                duration_ms=(time.perf_counter() - started) * 1000,
                **details,
            )
            update.setdefault("cwe_retrieval_metrics", []).append(metric)
            if stage == "cwe_candidate_validator" and update.get("agent_runs"):
                payload = update["agent_runs"][-1]
                payload.setdefault("substage_metrics", []).append(metric)
                payload.setdefault("cwe_tool_trace", {}).setdefault(
                    "substage_metrics", []
                ).append(metric)
            return update
        except Exception as exc:
            invocation_error = (
                exc if isinstance(exc, CweValidatorInvocationError) else None
            )
            root_error = invocation_error.cause if invocation_error else exc
            error = {
                "stage": stage,
                "error_type": type(root_error).__name__,
                "error_category": getattr(
                    root_error,
                    "category",
                    "cwe_retrieval_error",
                ),
                "message": str(root_error),
            }
            metric = self._stage_metric(
                stage=stage,
                status="error",
                started_at=started_at,
                finished_at=_utc_now_iso(),
                duration_ms=(time.perf_counter() - started) * 1000,
                queue_wait_ms=(
                    invocation_error.queue_wait_ms if invocation_error else 0.0
                ),
                provider_ms=(
                    invocation_error.provider_ms if invocation_error else 0.0
                ),
                request_count=(
                    int(invocation_error.token_usage.get("model_calls") or 0)
                    if invocation_error
                    else 0
                ),
                attempts=(
                    int(
                        invocation_error.raw_result.get("transport_metrics", {}).get(
                            "physical_attempts"
                        )
                        or 0
                    )
                    if invocation_error
                    else 1
                ),
                input_items=(
                    len(invocation_error.issue_traces) if invocation_error else 0
                ),
                error_category=error["error_category"],
                token_usage=(
                    invocation_error.token_usage if invocation_error else None
                ),
                transport_metrics=(
                    invocation_error.raw_result.get("transport_metrics") or {}
                    if invocation_error
                    else None
                ),
            )
            if stage == "cwe_candidate_validator":
                payload = self._aggregate_payload(
                    state=state,
                    structured_response={},
                    issue_traces=(
                        invocation_error.issue_traces if invocation_error else []
                    ),
                    validator={},
                    token_usage=(
                        invocation_error.token_usage
                        if invocation_error
                        else self._empty_token_usage()
                    ),
                    error=error,
                    raw_result=(
                        invocation_error.raw_result if invocation_error else None
                    ),
                    final_metric=metric,
                )
                return {
                    "agent_runs": [payload],
                    "agent_errors": [cwe_error_payload(state=state, error=error)],
                    "cwe_retrieval_metrics": [metric],
                    "cwe_retrieval_errors": [error],
                }
            return {
                "cwe_retrieval_metrics": [metric],
                "cwe_retrieval_errors": [error],
            }

    @staticmethod
    def _stage_metric(
        *,
        stage: str,
        status: str,
        started_at: str,
        finished_at: str,
        duration_ms: float,
        queue_wait_ms: float = 0.0,
        provider_ms: float = 0.0,
        request_count: int = 0,
        attempts: int = 1,
        input_items: int = 0,
        output_items: int = 0,
        error_category: str | None = None,
        token_usage: dict[str, Any] | None = None,
        transport_metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "stage": stage,
            "status": status,
            "started_at": started_at,
            "finished_at": finished_at,
            "duration_ms": round(duration_ms, 3),
            "queue_wait_ms": round(queue_wait_ms, 3),
            "provider_ms": round(provider_ms, 3),
            "request_count": request_count,
            "attempts": attempts,
            "input_items": input_items,
            "output_items": output_items,
            "error_category": error_category,
            "token_usage": token_usage or CweRetrievalRuntime._empty_token_usage(),
            "transport_metrics": transport_metrics or {},
        }

    @staticmethod
    def _empty_token_usage() -> dict[str, Any]:
        return {
            "status": "unavailable",
            "model_calls": 0,
            "usage_available_calls": 0,
            "usage_missing_calls": 0,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
        }

    @staticmethod
    def _queries_from_state(state: dict[str, Any]) -> list[RetrievalIssueQuery]:
        return [
            RetrievalIssueQuery(**item)
            for item in state.get("cwe_retrieval_queries") or []
        ]

    async def _stage_cwe_query_builder(
        self, state: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if state.get("cwe_retrieval_queries"):
            return {}, {"_status": "skipped", "input_items": 0, "output_items": 0}
        return await self._prepare_cwe_retrieval_queries(state)

    async def _prepare_cwe_retrieval_queries(
        self, state: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        queries = build_retrieval_queries_from_state(
            state,
            max_issues_per_sample=int(self.retrieval["query"]["max_issues_per_sample"]),
            root_role_fallback=str(self.retrieval["query"]["root_role_fallback"]),
        )
        if bool(self.retrieval["query"]["include_code_snippet"]):
            _annotation_variant_id, snippet = _annotation_code_from_state(state)
            queries = [
                RetrievalIssueQuery(
                    issue_id=item.issue_id,
                    lexical_query=item.lexical_query,
                    semantic_query=f"{item.semantic_query}\n\nCode snippet:\n{snippet}",
                    evidence=item.evidence,
                )
                for item in queries
            ]
        return {
            "cwe_retrieval_started_at": _utc_now_iso(),
            "cwe_retrieval_started_monotonic": time.perf_counter(),
            "cwe_retrieval_queries": [item.__dict__ for item in queries],
        }, {"input_items": len(queries), "output_items": len(queries)}

    async def _run_cwe_lexical_retrieval(
        self, state: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        queries = self._queries_from_state(state)
        results = {
            item.issue_id: self.bm25.search(
                item.lexical_query,
                top_k=int(self.retrieval["lexical"]["top_k"]),
            )
            for item in queries
        }
        return {"cwe_lexical_results": results}, {
            "input_items": len(queries),
            "output_items": sum(len(items) for items in results.values()),
        }

    async def _stage_cwe_lexical_retriever(
        self, state: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        working = dict(state)
        update: dict[str, Any] = {}
        query_input_items = 0
        if not working.get("cwe_retrieval_queries"):
            query_update, query_details = await self._prepare_cwe_retrieval_queries(working)
            working.update(query_update)
            update.update(query_update)
            query_input_items = int(query_details.get("output_items") or 0)
        lexical_update, lexical_details = await self._run_cwe_lexical_retrieval(working)
        update.update(lexical_update)
        lexical_details["input_items"] = int(lexical_details.get("input_items") or 0) + query_input_items
        return update, lexical_details

    async def _acquire(self, semaphore: asyncio.Semaphore) -> float:
        started = time.perf_counter()
        timeout = float(self.retrieval["runtime"]["queue_timeout"])
        try:
            await asyncio.wait_for(semaphore.acquire(), timeout=timeout)
        except TimeoutError as exc:
            raise CweVllmError(
                "queue_timeout",
                f"CWE service queue wait exceeded {timeout}s.",
            ) from exc
        return (time.perf_counter() - started) * 1000

    async def _stage_cwe_semantic_retriever(
        self, state: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        queries = self._queries_from_state(state)
        batch_size = int(self.retrieval["embedding"]["batch_size"])
        vectors: list[np.ndarray] = []
        queue_wait_ms = 0.0
        provider_ms = 0.0
        request_count = 0
        self.embedding_client.reset_request_attempts()
        texts = [
            _format_embedding_query(
                instruction=str(self.retrieval["embedding"]["query_instruction"]),
                query=item.semantic_query,
            )
            for item in queries
        ]
        for offset in range(0, len(texts), batch_size):
            batch = texts[offset : offset + batch_size]
            queue_wait_ms += await self._acquire(self.embedding_semaphore)
            provider_started = time.perf_counter()
            try:
                result = await self.embedding_client.embeddings(batch)
            finally:
                provider_ms += (time.perf_counter() - provider_started) * 1000
                self.embedding_semaphore.release()
            request_count += 1
            vectors.extend(result)
        vector_array = np.asarray(vectors, dtype=np.float32)
        if bool(self.retrieval["embedding"]["normalize"]):
            vector_array = _normalize_rows(vector_array)
        results: dict[str, list[tuple[str, float]]] = {}
        top_k = int(self.retrieval["embedding"]["top_k"])
        for query, vector in zip(queries, vector_array, strict=True):
            scores = self.embedding_vectors @ vector
            order = np.argsort(-scores, kind="stable")[:top_k]
            results[query.issue_id] = [
                (self.embedding_ids[index], float(scores[index])) for index in order
            ]
        return {"cwe_semantic_results": results}, {
            "queue_wait_ms": queue_wait_ms,
            "provider_ms": provider_ms,
            "request_count": request_count,
            "attempts": self.embedding_client.request_attempts(),
            "input_items": len(queries),
            "output_items": sum(len(items) for items in results.values()),
        }

    async def _stage_cwe_graph_expander(
        self, state: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        queries = self._queries_from_state(state)
        lexical = state.get("cwe_lexical_results") or {}
        semantic = state.get("cwe_semantic_results") or {}
        results: dict[str, dict[str, Any]] = {}
        graph_config = self.retrieval["graph"]
        for query in queries:
            issue_id = query.issue_id
            rrf = reciprocal_rank_fusion(
                [lexical[issue_id], semantic[issue_id]],
                rrf_k=int(self.retrieval["rrf"]["k"]),
            )[: int(self.retrieval["rrf"]["candidate_limit"])]
            ranking, sources = expand_graph(
                rrf,
                graph=self.graph,
                usable_ids=set(self.documents),
                source_k=int(graph_config["source_top_k"]),
                directions=tuple(str(item) for item in graph_config["directions"]),
                hops=int(graph_config["hops"]),
                decay=float(graph_config["decay"]),
            )
            results[issue_id] = {
                "rrf": rrf,
                "graph": ranking[: int(graph_config["candidate_limit"])],
                "graph_sources": sources,
            }
        return {"cwe_graph_results": results}, {
            "input_items": sum(
                len(lexical[item.issue_id]) + len(semantic[item.issue_id])
                for item in queries
            ),
            "output_items": sum(len(item["graph"]) for item in results.values()),
        }

    async def _stage_reranker(
        self, state: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        queries = self._queries_from_state(state)
        graph_results = state.get("cwe_graph_results") or {}
        config = self.retrieval["reranker"]
        batch_size = int(config["batch_size"])
        results: dict[str, list[tuple[str, float]]] = {}
        queue_wait_ms = 0.0
        provider_ms = 0.0
        request_count = 0
        self.reranker_client.reset_request_attempts()
        for query in queries:
            pool = graph_results[query.issue_id]["graph"][: int(config["pool_k"])]
            scores: list[float] = []
            for offset in range(0, len(pool), batch_size):
                batch = pool[offset : offset + batch_size]
                queue_wait_ms += await self._acquire(self.reranker_semaphore)
                provider_started = time.perf_counter()
                try:
                    batch_scores = await self.reranker_client.rerank(
                        instruction=str(config["instruction"]),
                        query=query.semantic_query,
                        documents=[self.documents[cwe_id].semantic_text for cwe_id, _ in batch],
                    )
                finally:
                    provider_ms += (time.perf_counter() - provider_started) * 1000
                    self.reranker_semaphore.release()
                request_count += 1
                scores.extend(batch_scores)
            reranked = [
                (cwe_id, float(score))
                for (cwe_id, _), score in zip(pool, scores, strict=True)
            ]
            reranked.sort(key=lambda item: (-item[1], item[0]))
            results[query.issue_id] = reranked[: int(config["top_k"])]
        return {"cwe_rerank_results": results}, {
            "queue_wait_ms": queue_wait_ms,
            "provider_ms": provider_ms,
            "request_count": request_count,
            "attempts": self.reranker_client.request_attempts(),
            "input_items": sum(
                len(graph_results[item.issue_id]["graph"][: int(config["pool_k"])])
                for item in queries
            ),
            "output_items": sum(len(items) for items in results.values()),
        }

    def _issue_traces_from_state(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        lexical = state.get("cwe_lexical_results") or {}
        semantic = state.get("cwe_semantic_results") or {}
        graph_results = state.get("cwe_graph_results") or {}
        reranked = state.get("cwe_rerank_results") or {}
        traces: list[dict[str, Any]] = []
        for query in self._queries_from_state(state):
            graph_item = graph_results[query.issue_id]
            rankings = {
                "lexical": lexical[query.issue_id],
                "semantic": semantic[query.issue_id],
                "rrf": graph_item["rrf"],
                "graph": graph_item["graph"],
                "rerank": reranked[query.issue_id],
            }
            traces.append(
                {
                    "query_id": query.query_id,
                    "issue_id": query.issue_id,
                    "lexical_query": query.lexical_query,
                    "semantic_query": query.semantic_query,
                    "stage_rankings": rankings,
                    "candidates": _candidate_payloads(
                        stage_rankings=rankings,
                        documents=self.documents,
                        graph_sources=graph_item["graph_sources"],
                    ),
                    "evidence": query.evidence,
                }
            )
        return traces

    async def _stage_cwe_candidate_validator(
        self, state: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        prior_errors = list(state.get("cwe_retrieval_errors") or [])
        if prior_errors:
            error = prior_errors[0]
            payload = self._aggregate_payload(
                state=state,
                structured_response={},
                issue_traces=[],
                validator={},
                token_usage=self._empty_token_usage(),
                error=error,
            )
            return {
                "agent_runs": [payload],
                "agent_errors": [cwe_error_payload(state=state, error=error)],
                "cwe_classification": payload["cwe_tool_trace"],
            }, {"error_category": "dependency_error", "_status": "skipped"}

        queries = self._queries_from_state(state)
        issue_traces = self._issue_traces_from_state(state)
        execution = await self._invoke_validator(state=state, issue_traces=issue_traces)
        validation = execution["response"]
        structured_response = self._classification_from_validation(
            queries=queries,
            issue_traces=issue_traces,
            validation=validation,
        )
        details = {
            "queue_wait_ms": execution["queue_wait_ms"],
            "provider_ms": execution["provider_ms"],
            "request_count": execution["token_usage"]["model_calls"],
            "attempts": int(
                execution["transport_metrics"].get("physical_attempts") or 0
            ),
            "input_items": len(issue_traces),
            "output_items": len(validation.get("issue_decisions") or []),
            "token_usage": execution["token_usage"],
            "transport_metrics": execution["transport_metrics"],
        }
        payload = self._aggregate_payload(
            state=state,
            structured_response=structured_response,
            issue_traces=issue_traces,
            validator=validation,
            token_usage=execution["token_usage"],
            raw_result=execution["raw_result"],
        )
        return {
            "agent_runs": [payload],
            "cwe_classification": payload["cwe_tool_trace"],
        }, details

    def _aggregate_payload(
        self,
        *,
        state: dict[str, Any],
        structured_response: dict[str, Any],
        issue_traces: list[dict[str, Any]],
        validator: dict[str, Any],
        token_usage: dict[str, Any],
        error: dict[str, Any] | None = None,
        raw_result: dict[str, Any] | None = None,
        final_metric: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        profile = self.providers.profile_for_role("cwe_candidate_validator")
        started = float(state.get("cwe_retrieval_started_monotonic") or time.perf_counter())
        metrics = list(state.get("cwe_retrieval_metrics") or [])
        if final_metric is not None:
            metrics.append(final_metric)
        validator_transport = str(
            (raw_result or {}).get("structured_response_transport")
            or getattr(
                getattr(profile, "structured_output", None),
                "strategy",
                "candidate validator",
            )
        )
        payload: dict[str, Any] = {
            "schema_version": "flow4.annotation_workflow_agent_run.v1",
            "sample_id": state["sample_id"],
            "route": state["route"],
            "workflow_mode": state["workflow_mode"],
            "agent_role": "cwe_candidate_validator",
            "started_at": state.get("cwe_retrieval_started_at") or _utc_now_iso(),
            "finished_at": _utc_now_iso(),
            "duration_ms": round((time.perf_counter() - started) * 1000, 3),
            "model_wait_ms": round(
                sum(float(item.get("queue_wait_ms") or 0.0) for item in metrics),
                3,
            ),
            "api_profile": profile.api_profile,
            "model_profile": profile.name,
            "model": profile.model,
            "structured_response_transport": (
                "DiagVul CWE retrieval subgraph + " + validator_transport
            ),
            "status": "error" if error else "ok",
            "message_count": 2 if validator else 0,
            "structured_response": structured_response,
            "substage_metrics": list(metrics),
            "cwe_tool_trace": {
                "schema_version": "diagvul.cwe_retrieval_trace.v2",
                "method": "retrieval",
                "gate_status": (
                    "pass" if structured_response.get("decision") == "stop" else "need_review"
                ),
                "artifacts_dir": str(self.artifacts_dir),
                "issue_traces": issue_traces,
                "validator": validator,
                "substage_metrics": list(metrics),
            },
            "token_usage": token_usage,
            "transport_metrics": (raw_result or {}).get("transport_metrics") or {},
        }
        if self.capture_model_io and (raw_result or {}).get("transport_attempts"):
            payload["transport_attempts"] = raw_result["transport_attempts"]
        if self.capture_model_io and raw_result:
            for key in (
                "raw_provider_request",
                "raw_provider_requests",
                "raw_provider_response",
                "raw_provider_responses",
                "raw_model_io",
            ):
                if key in raw_result:
                    payload[key] = raw_result[key]
        if error:
            payload["error"] = error
        return payload

    async def _embed_queries(self, texts: list[str]) -> np.ndarray:
        formatted = [
            _format_embedding_query(
                instruction=str(self.retrieval["embedding"]["query_instruction"]),
                query=text,
            )
            for text in texts
        ]
        async with self.embedding_semaphore:
            vectors = await self.embedding_client.embeddings(formatted)
        if bool(self.retrieval["embedding"]["normalize"]):
            vectors = _normalize_rows(vectors)
        return vectors

    async def _rerank(self, *, query: str, documents: list[str]) -> list[float]:
        async with self.reranker_semaphore:
            return await self.reranker_client.rerank(
                instruction=str(self.retrieval["reranker"]["instruction"]),
                query=query,
                documents=documents,
            )

    async def _validator(self) -> Any:
        async with self._validator_lock:
            if self._validator_agent is not None:
                return self._validator_agent
            profile = self.providers.profile_for_role("cwe_candidate_validator")
            model = self.providers.build_for_role("cwe_candidate_validator", require_api_key=True)
            strategy = profile.structured_output.strategy
            if strategy in DIRECT_JSON_STRATEGIES:
                self._validator_agent = DirectStructuredChatInvoker(
                    model=model,
                    system_prompt=ANNOTATION_AGENT_SYSTEM,
                    response_schema=CandidateValidationBatchDecision,
                    strategy=strategy,
                    max_attempts=profile.structured_output.max_attempts,
                )
            else:
                self._validator_agent = create_structured_agent(
                    model=model,
                    system_prompt=ANNOTATION_AGENT_SYSTEM,
                    response_schema=CandidateValidationBatchDecision,
                    strategy=strategy,
                    max_model_calls=profile.structured_output.max_attempts,
                )
            return self._validator_agent

    def _validator_role_prompt(self) -> str:
        prompt_path = Path(str(self.retrieval["validator"]["prompt_path"]))
        return load_retrieval_candidate_validator_prompt(prompt_path)

    def _validator_user_content(
        self,
        *,
        state: dict[str, Any],
        candidate_batch: dict[str, Any],
    ) -> str:
        _, annotation_code = _annotation_code_from_state(state)
        issues = candidate_batch.get("issues")
        if not isinstance(issues, list):
            raise ValueError("CWE validator candidate batch must contain an issues list.")
        model_batch = {"issues": issues}
        return format_agent_user_content(
            role="cwe_candidate_validator",
            role_prompt=self._validator_role_prompt(),
            context={
                "numbered_code_text": numbered_code_text(annotation_code),
                "candidate_batch": json.dumps(
                    model_batch,
                    ensure_ascii=False,
                    indent=2,
                ),
            },
        )

    def _validator_prompt_payload(
        self,
        *,
        issue_traces: list[dict[str, Any]],
    ) -> dict[str, Any]:
        top_k = int(self.retrieval["validator"]["top_k"])
        metadata_nodes = self.meta.get("nodes") or {}

        def relation_names(cwe_ids: list[str]) -> list[str]:
            return [
                name
                for cwe_id in cwe_ids
                if (name := str((metadata_nodes.get(cwe_id) or {}).get("name") or "").strip())
            ]

        issues: list[dict[str, Any]] = []
        for trace in issue_traces:
            token_map: dict[str, str] = {}
            candidate_cards: list[dict[str, Any]] = []
            reranked = sorted(
                (
                    candidate
                    for candidate in trace.get("candidates") or []
                    if "rerank" in (candidate.get("ranks") or {})
                ),
                key=lambda item: item["ranks"]["rerank"],
            )[:top_k]
            if not reranked:
                raise ValueError(f"No reranked candidates for issue {trace.get('issue_id')}.")
            for index, candidate in enumerate(reranked, start=1):
                token = f"I{len(issues) + 1:02d}-C{index:02d}"
                cwe_id = str(candidate.get("cwe_id") or "")
                if not cwe_id:
                    raise ValueError(f"Candidate without cwe_id for {trace.get('issue_id')}.")
                token_map[token] = cwe_id
                metadata = metadata_nodes.get(cwe_id) or {}
                relations = self.graph.get(cwe_id) or {}
                candidate_cards.append(
                    {
                        "token": token,
                        "name": str(candidate.get("name") or ""),
                        "description": _without_cwe_ids(
                            candidate.get("semantic_text")
                        )[:1600],
                        "abstraction": str(metadata.get("abstraction") or ""),
                        "status": str(metadata.get("status") or ""),
                        "mapping_usage": str(metadata.get("mapping_usage") or ""),
                        "mapping_notes": (
                            "Allowed-with-Review requires explicit mechanism evidence."
                            if metadata.get("mapping_usage") == "Allowed-with-Review"
                            else ""
                        ),
                        "relations": {
                            "parent_names": relation_names(relations.get("parents") or []),
                            "child_names": relation_names(relations.get("children") or []),
                        },
                    }
                )
            trace["candidate_tokens"] = token_map
            localized_issue = (trace.get("evidence") or {}).get("localized_issue")
            summary = (
                str(localized_issue.get("summary") or "").strip()
                if isinstance(localized_issue, dict)
                else ""
            )
            if not summary:
                raise ValueError(
                    f"Missing localized issue summary for {trace.get('issue_id')}."
                )
            issues.append(
                {
                    "issue_id": trace["issue_id"],
                    "summary": _without_cwe_ids(summary),
                    "causal_evidence": _without_cwe_ids(trace["semantic_query"]),
                    "candidates": candidate_cards,
                }
            )
        return {
            "issues": issues,
        }

    async def _invoke_validator(
        self,
        *,
        state: dict[str, Any],
        issue_traces: list[dict[str, Any]],
    ) -> dict[str, Any]:
        prompt_payload = self._validator_prompt_payload(
            issue_traces=issue_traces,
        )
        recorder = RawModelIORecorder() if self.capture_model_io else None
        transport_recorder = TransportAttemptRecorder()
        usage_recorder = TokenUsageRecorder()
        request = {
            "messages": [
                {
                    "role": "user",
                    "content": self._validator_user_content(
                        state=state,
                        candidate_batch=prompt_payload,
                    ),
                }
            ]
        }
        callbacks: list[Any] = [usage_recorder]
        if recorder is not None:
            callbacks.append(recorder)

        def token_usage(raw_result: dict[str, Any]) -> dict[str, Any]:
            recorded = usage_recorder.summary()
            if int(recorded.get("model_calls") or 0) > 0:
                return recorded
            request_count = len(raw_result.get("raw_provider_requests") or [])
            if request_count == 0 and raw_result.get("raw_provider_request"):
                request_count = 1
            return token_usage_from_agent_payload(
                raw_result,
                default_model_calls=request_count,
            )

        def retained_result(raw_result: dict[str, Any]) -> dict[str, Any]:
            if self.capture_model_io:
                return raw_result
            transport = raw_result.get("structured_response_transport")
            retained = {
                "transport_metrics": raw_result.get("transport_metrics") or {},
            }
            if transport:
                retained["structured_response_transport"] = transport
            return retained

        def failure_raw_result(error: BaseException) -> dict[str, Any]:
            raw_result: dict[str, Any] = {
                "transport_metrics": transport_recorder.summary(),
            }
            if self.capture_model_io and transport_recorder.attempts:
                raw_result["transport_attempts"] = transport_recorder.attempts
            if recorder is not None and recorder.calls:
                raw_result["raw_model_io"] = recorder.calls
            raw_provider_requests = getattr(error, "raw_provider_requests", None)
            if raw_provider_requests:
                raw_result["raw_provider_requests"] = raw_provider_requests
                raw_result["raw_provider_request"] = raw_provider_requests[-1]
            raw_provider_responses = getattr(error, "raw_provider_responses", None)
            if raw_provider_responses:
                raw_result["raw_provider_responses"] = raw_provider_responses
                raw_result["raw_provider_response"] = raw_provider_responses[-1]
            return raw_result

        queue_wait_ms = 0.0
        provider_started = time.perf_counter()
        validator_started_at = _utc_now_iso()
        try:
            validator = await self._validator()
            if self.validator_semaphore is None:
                with capture_transport_attempts(transport_recorder):
                    result = await validator.ainvoke(
                        request,
                        config={"callbacks": callbacks},
                    )
            else:
                queue_wait_ms = await self._acquire(self.validator_semaphore)
                provider_started = time.perf_counter()
                try:
                    with capture_transport_attempts(transport_recorder):
                        result = await validator.ainvoke(
                            request,
                            config={"callbacks": callbacks},
                        )
                finally:
                    self.validator_semaphore.release()
        except asyncio.CancelledError as exc:
            provider_ms = (time.perf_counter() - provider_started) * 1000
            raw_result = failure_raw_result(exc)
            usage = token_usage(raw_result)
            transport_metrics = raw_result["transport_metrics"]
            error = {
                "stage": "cwe_candidate_validator",
                "error_type": "CancelledError",
                "error_category": "node_timeout",
                "message": "CWE candidate validator was cancelled or timed out.",
            }
            metric = self._stage_metric(
                stage="cwe_candidate_validator",
                status="error",
                started_at=validator_started_at,
                finished_at=_utc_now_iso(),
                duration_ms=provider_ms + queue_wait_ms,
                queue_wait_ms=queue_wait_ms,
                provider_ms=provider_ms,
                request_count=int(usage.get("model_calls") or 0),
                attempts=int(transport_metrics.get("physical_attempts") or 0),
                input_items=len(issue_traces),
                error_category="node_timeout",
                token_usage=usage,
                transport_metrics=transport_metrics,
            )
            if self.agent_run_observer is not None:
                payload = self._aggregate_payload(
                    state=state,
                    structured_response={},
                    issue_traces=issue_traces,
                    validator={},
                    token_usage=usage,
                    error=error,
                    raw_result=retained_result(raw_result),
                    final_metric=metric,
                )
                observer_result = self.agent_run_observer(payload)
                if inspect.isawaitable(observer_result):
                    await observer_result
            raise
        except Exception as exc:
            provider_ms = (time.perf_counter() - provider_started) * 1000
            raw_result = failure_raw_result(exc)
            raise CweValidatorInvocationError(
                exc,
                issue_traces=issue_traces,
                raw_result=retained_result(raw_result),
                token_usage=token_usage(raw_result),
                queue_wait_ms=queue_wait_ms,
                provider_ms=provider_ms,
            ) from exc
        provider_ms = (time.perf_counter() - provider_started) * 1000
        raw_result = dict(result)
        raw_result["transport_metrics"] = transport_recorder.summary()
        if self.capture_model_io and transport_recorder.attempts:
            raw_result["transport_attempts"] = transport_recorder.attempts
        if recorder is not None and recorder.calls:
            raw_result["raw_model_io"] = recorder.calls
        try:
            response = _structured_response_payload(result["structured_response"])
            self._verify_validator_output(
                issue_traces=issue_traces,
                response=response,
            )
        except Exception as exc:
            raise CweValidatorInvocationError(
                exc,
                issue_traces=issue_traces,
                raw_result=retained_result(raw_result),
                token_usage=token_usage(raw_result),
                queue_wait_ms=queue_wait_ms,
                provider_ms=provider_ms,
            ) from exc
        return {
            "response": response,
            "token_usage": token_usage(raw_result),
            "queue_wait_ms": queue_wait_ms,
            "provider_ms": provider_ms,
            "transport_metrics": transport_recorder.summary(),
            "raw_result": retained_result(raw_result),
        }

    async def _validate_candidates(
        self,
        *,
        state: dict[str, Any],
        issue_traces: list[dict[str, Any]],
    ) -> dict[str, Any]:
        execution = await self._invoke_validator(state=state, issue_traces=issue_traces)
        return execution["response"]

    def _verify_validator_output(
        self,
        *,
        issue_traces: list[dict[str, Any]],
        response: dict[str, Any],
    ) -> None:
        issue_tokens = {
            str(trace["issue_id"]): dict(trace.get("candidate_tokens") or {})
            for trace in issue_traces
        }
        decisions = response.get("issue_decisions")
        if not isinstance(decisions, list):
            raise ValueError("Validator response missing issue_decisions list.")
        seen_issue_ids: set[str] = set()
        for decision in decisions:
            issue_id = str(decision.get("issue_id") or "").strip()
            if issue_id not in issue_tokens:
                raise ValueError(f"Validator returned unknown issue_id {issue_id!r}.")
            if issue_id in seen_issue_ids:
                raise ValueError(f"Validator returned duplicate issue_id {issue_id!r}.")
            seen_issue_ids.add(issue_id)
            token_map = issue_tokens[issue_id]
            selected = decision.get("selected_token")
            if selected is not None and selected not in token_map:
                raise ValueError(
                    f"Validator selected unknown token {selected!r} for issue {issue_id}."
                )
            rejected_tokens = [
                str(item.get("token") or "")
                for item in decision.get("rejected_candidates") or []
                if isinstance(item, dict)
            ]
            unknown = sorted(set(rejected_tokens) - set(token_map))
            if unknown:
                raise ValueError(
                    f"Validator rejected unknown token(s) for issue {issue_id}: {unknown}."
                )
            if selected in rejected_tokens:
                raise ValueError(f"Validator selected and rejected {selected!r}.")
        expected = set(issue_tokens)
        if seen_issue_ids != expected:
            raise ValueError(
                f"Validator issue set mismatch: expected={sorted(expected)}, "
                f"got={sorted(seen_issue_ids)}."
            )
        expected_order = list(issue_tokens)
        actual_order = [
            str(item.get("issue_id") or "").strip()
            for item in decisions
            if isinstance(item, dict)
        ]
        if actual_order != expected_order:
            raise ValueError(
                "Validator issue order mismatch: "
                f"expected={expected_order}, got={actual_order}."
            )

    def _classification_from_validation(
        self,
        *,
        queries: list[RetrievalIssueQuery],
        issue_traces: list[dict[str, Any]],
        validation: dict[str, Any],
    ) -> dict[str, Any]:
        traces_by_issue = {str(trace["issue_id"]): trace for trace in issue_traces}
        query_order = [query.issue_id for query in queries]
        decisions = {
            str(item["issue_id"]): item
            for item in validation.get("issue_decisions") or []
            if isinstance(item, dict)
        }
        issue_cwes: list[dict[str, Any]] = []
        confidences: list[str] = []
        needs_review: list[str] = []
        for issue_id in query_order:
            decision = decisions[issue_id]
            if decision.get("decision") != "select":
                needs_review.append(issue_id)
                confidences.append(str(decision.get("confidence") or "low"))
                continue
            trace = traces_by_issue[issue_id]
            selected_token = str(decision.get("selected_token") or "")
            selected_cwe = (trace.get("candidate_tokens") or {}).get(selected_token)
            if not selected_cwe:
                raise ValueError(f"No CWE id mapped for selected token {selected_token}.")
            rejected = []
            max_rejected = int(self.retrieval["validator"]["max_rejected_alternatives"])
            for item in decision.get("rejected_candidates") or []:
                token = str(item.get("token") or "")
                cwe_id = (trace.get("candidate_tokens") or {}).get(token)
                if not cwe_id:
                    continue
                rejected.append(
                    {
                        "cwe_id": cwe_id,
                        "reason": str(item.get("reason") or ""),
                    }
                )
                if len(rejected) >= max_rejected:
                    break
            issue_cwes.append(
                {
                    "issue_id": issue_id,
                    "cwe_id": selected_cwe,
                    "evidence_summary": str(decision.get("reason") or ""),
                    "rejected_alternatives": rejected,
                }
            )
            confidences.append(str(decision.get("confidence") or "medium"))
        if needs_review:
            response = {
                "decision": "need_review",
                "cwe_id": issue_cwes[0]["cwe_id"] if issue_cwes else None,
                "confidence": "low",
                "issue_cwes": issue_cwes,
                "method": "retrieval",
                "gate_status": "need_review",
            }
        else:
            response = {
                "decision": "stop",
                "cwe_id": issue_cwes[0]["cwe_id"],
                "confidence": _combined_confidence(confidences),
                "issue_cwes": issue_cwes,
                "method": "retrieval",
                "gate_status": "pass",
            }
        return CweCandidateValidationDecision(**response).model_dump()


def _combined_confidence(confidences: list[str]) -> str:
    if any(value == "low" for value in confidences):
        return "low"
    if any(value == "medium" for value in confidences):
        return "medium"
    return "high"


def cwe_error_payload(
    *,
    state: dict[str, Any],
    error: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": "flow4.annotation_workflow_agent_error.v1",
        "sample_id": str(state.get("sample_id", "")),
        "workflow_mode": str(state.get("workflow_mode", "")),
        "route": str(state.get("route", "")),
        "agent_role": "cwe_candidate_validator",
        "error_type": str(error.get("error_type") or "CweRetrievalError"),
        "error_category": str(error.get("error_category") or "cwe_retrieval_error"),
        "message": str(error.get("message") or ""),
    }
