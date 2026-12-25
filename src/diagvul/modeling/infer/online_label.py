from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import platform
import random
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from importlib.metadata import distribution, version
from pathlib import Path
from typing import Any, TextIO, cast

import httpx
from datasets import DatasetDict, load_from_disk
from transformers import AutoTokenizer

from diagvul.modeling.eval.live import LiveBinaryProvider
from diagvul.modeling.eval.profiles import load_evaluation_profile
from diagvul.modeling.infer.bindings import (
    StructuredVulnerabilityRuntimeBinding,
)
from diagvul.modeling.infer.config import RuntimeConfig, load_runtime_config
from diagvul.modeling.infer.lora import validate_peft_adapter
from diagvul.modeling.infer.pipeline import (
    ArtifactAdapter,
    InfrastructureFailure,
    RequestAudit,
    RequestMemberAudit,
    SampleWorkItem,
    WorkerOutput,
    adapt_binary_result,
)
from diagvul.modeling.infer.prompts import PromptLock
from diagvul.modeling.infer.recovery import (
    ExecutionTrace,
    NoRecoveryPolicy,
    ProtocolAttemptTrace,
    RecoveryPolicy,
    _template_token_ids,
)
from diagvul.modeling.infer.runtime_binding import (
    DatasetArtifactContext,
    ExperimentRuntimeBinding,
    LiveMetricsProvider,
    MetadataBuildContext,
)
from diagvul.modeling.infer.server_requirements import (
    requirements_for_task,
    structured_outputs_config_json,
    validate_server_settings,
)
from diagvul.modeling.infer.strategies import (
    ChatPreparationContext,
    InfrastructureResponseError,
    PreparedStrategy,
    RequestPlan,
    StrategyRequest,
    StrategyResult,
    get_scoring_strategy,
)
from diagvul.modeling.infer.strategies.binary import PreparedBinaryStrategy
from diagvul.modeling.infer.strategy_ids import (
    SCORE_AUTHORITATIVE_SINGLE_TOKEN_LOGPROB_STRATEGY_ID,
    SINGLE_TOKEN_LOGPROB_STRATEGY_ID,
    STRUCTURED_VULNERABILITY_MULTI_JSON_GENERATION_STRATEGY_ID,
    STRUCTURED_VULNERABILITY_SINGLE_JSON_GENERATION_STRATEGY_ID,
    TERMINAL_BRANCH_CLASS_MASS_STRATEGY_ID,
)
from diagvul.modeling.infer.transport import PlanExecution, TransportExecutionError, execute_request_plan

BINARY_PREDICTION_SCHEMA_VERSION = "diagvul.binary-prediction.v1"
MODEL_IO_SAMPLE_SCHEMA_VERSION = "diagvul.model-io-sample.v1"
CLASS_MASS_LOGSUMEXP_TOLERANCE = 1e-5
PREFLIGHT_METADATA_SCHEMA_VERSION = "diagvul.token-preflight-run.v1"
SERVER_ENVIRONMENT_SCHEMA_VERSION = "diagvul.server-environment.v1"
EFFECTIVE_CHAT_PROTOCOL_SCHEMA_VERSION = "diagvul.effective-chat-protocol.v1"
CHAT_PROTOCOL_CANARY_MESSAGES = (
    {"role": "system", "content": "Chat protocol identity canary."},
    {
        "role": "user",
        "content": "Classify this code as A or B:\nint f(void) { return 0; }",
    },
)
INPUT_TOO_LONG_MARKERS = (
    "maximum input length",
    "maximum context length",
    "context length is only",
)


def result_schema_version(task: Any) -> str:
    if getattr(task, "schema_version", None) != "diagvul.binary-task.v1":
        raise ValueError("binary artifacts require diagvul.binary-task.v1")
    classes = getattr(task, "classes", None)
    if (
        getattr(classes, "positive", None) != "vulnerable"
        or getattr(classes, "negative", None) != "not_vulnerable"
    ):
        raise ValueError("binary artifacts require the canonical semantic classes")
    output_labels = getattr(task, "output_labels", None)
    labels = (
        getattr(output_labels, "positive", None),
        getattr(output_labels, "negative", None),
    )
    if any(not isinstance(label, str) or not label for label in labels):
        raise ValueError("binary artifacts require two output labels")
    if labels[0] == labels[1]:
        raise ValueError("binary output labels must be distinct")
    return BINARY_PREDICTION_SCHEMA_VERSION


@dataclass(frozen=True)
class PromptTemplates:
    system: str
    user: str
    placeholder: str
    system_path: Path
    user_path: Path
    system_sha256: str
    user_sha256: str
    lock: PromptLock | None = None


@dataclass(frozen=True)
class ParsedScore:
    logp_positive: float
    logp_negative: float
    class_mass_logsumexp: float
    delta: float
    probability: float
    generated_class: str
    scored_class: str
    generated_scored_class_agreement: bool
    raw_generated_text: str
    generated_token_ids: tuple[int, ...]
    generated_label_token_ids: tuple[int, ...]
    generated_terminal_token_ids: tuple[int, ...]
    generated_token_texts: tuple[str, ...]
    first_token_logprobs: tuple[tuple[str, int, str, float], ...]
    usage: dict[str, int]
    response_id: str
    response_model: str
    system_fingerprint: str
    finish_reason: str
    thinking_enabled: bool = False
    probability_conditioning: str = "P(label | prompt)"
    reasoning: str | None = None
    reasoning_sha256: str | None = None
    reasoning_token_count: int = 0
    think_end_token_ids: tuple[int, ...] = ()
    think_end_start: int | None = None
    separator_token_ids: tuple[int, ...] = ()
    label_token_position: int = 0
    final_content: str = ""
    final_content_sha256: str = ""


def parsed_score_from_strategy_result(
    result: StrategyResult,
    *,
    expected_strategy_id: str,
    expected_protocol_id: str,
) -> ParsedScore:
    """Validate and adapt one canonical semantic strategy result."""

    if not isinstance(result, StrategyResult):
        raise TypeError("prepared strategy must return a StrategyResult")
    if result.strategy_id != expected_strategy_id:
        raise ValueError(
            "strategy result identity mismatch: "
            f"expected={expected_strategy_id!r}, actual={result.strategy_id!r}"
        )
    outcome = result.outcome
    if outcome.protocol_id != expected_protocol_id:
        raise ValueError(
            "output protocol identity mismatch: "
            f"expected={expected_protocol_id!r}, actual={outcome.protocol_id!r}"
        )
    if not outcome.valid:
        raise ValueError(
            "the binary probability runner cannot serialize an invalid prediction"
        )
    canonical = outcome.canonical_output
    parsed_output = outcome.parsed_output
    if canonical is None or parsed_output is None:
        raise ValueError("valid strategy outcome is missing canonical data")
    expected_canonical_keys = {
        "generated_class",
        "scored_class",
        "generated_scored_class_agreement",
    }
    if set(canonical) != expected_canonical_keys:
        raise ValueError(
            "binary canonical output fields changed: "
            f"expected={sorted(expected_canonical_keys)!r}, "
            f"actual={sorted(canonical)!r}"
        )
    if set(parsed_output) != {"text"} or parsed_output["text"] != outcome.raw_text:
        raise ValueError("binary parsed text must exactly preserve the raw output")
    generated_class = canonical["generated_class"]
    scored_class = canonical["scored_class"]
    agreement = canonical["generated_scored_class_agreement"]
    if not isinstance(generated_class, str) or not generated_class:
        raise TypeError("binary canonical classes must be non-empty strings")
    if not isinstance(scored_class, str) or not scored_class:
        raise TypeError("binary canonical classes must be non-empty strings")
    if type(agreement) is not bool or agreement != (generated_class == scored_class):
        raise ValueError("generated/scored agreement is inconsistent")

    expected_score_keys = {
        "logp_positive",
        "logp_negative",
        "class_mass_logsumexp",
        "delta",
        "positive_probability",
    }
    if set(result.scores) != expected_score_keys:
        raise ValueError(
            "binary strategy score fields changed: "
            f"expected={sorted(expected_score_keys)!r}, "
            f"actual={sorted(result.scores)!r}"
        )
    numeric_scores: dict[str, float] = {}
    for name in expected_score_keys:
        value = result.scores[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"strategy score {name} must be numeric")
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError(f"strategy score {name} must be finite")
        numeric_scores[name] = parsed
    probability = numeric_scores["positive_probability"]
    if not 0.0 <= probability <= 1.0:
        raise ValueError("strategy probability must be in [0, 1]")

    expected_audit_keys = {
        "request_count",
        "response_id",
        "response_model",
        "system_fingerprint",
        "finish_reason",
        "usage",
        "generated_token_ids",
        "generated_label_token_ids",
        "generated_terminal_token_ids",
        "generated_token_texts",
        "first_token_logprobs",
    }
    terminal_audit_keys = {
        "thinking_enabled",
        "probability_conditioning",
        "reasoning",
        "reasoning_sha256",
        "reasoning_token_count",
        "think_end_token_ids",
        "think_end_start",
        "separator_token_ids",
        "label_token_position",
        "final_content",
        "final_content_sha256",
    }
    is_terminal = expected_strategy_id == TERMINAL_BRANCH_CLASS_MASS_STRATEGY_ID
    if is_terminal:
        expected_audit_keys |= terminal_audit_keys
    if set(result.audit) != expected_audit_keys:
        raise ValueError(
            "binary strategy audit fields changed: "
            f"expected={sorted(expected_audit_keys)!r}, "
            f"actual={sorted(result.audit)!r}"
        )
    request_count = result.audit["request_count"]
    if (
        isinstance(request_count, bool)
        or not isinstance(request_count, int)
        or request_count < 1
    ):
        raise TypeError("strategy audit request_count must be a positive integer")

    identity: dict[str, str] = {}
    for name in ("response_id", "response_model", "system_fingerprint"):
        value = result.audit[name]
        if not isinstance(value, str) or not value:
            raise TypeError(f"strategy audit {name} must be a non-empty string")
        identity[name] = value
    finish_reason_value = result.audit["finish_reason"]
    if finish_reason_value is not None and not isinstance(finish_reason_value, str):
        raise TypeError("strategy audit finish_reason must be a string or null")

    raw_usage = result.audit["usage"]
    if not isinstance(raw_usage, Mapping) or set(raw_usage) != {
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
    }:
        raise ValueError("strategy audit usage fields changed")
    usage: dict[str, int] = {}
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = raw_usage[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise TypeError(
                f"strategy audit usage.{name} must be a non-negative integer"
            )
        usage[name] = value

    def integer_tuple(name: str) -> tuple[int, ...]:
        value = result.audit[name]
        if not isinstance(value, list):
            raise TypeError(f"strategy audit {name} must be an integer list")
        parsed_token_ids: list[int] = []
        for token_id in value:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError(f"strategy audit {name} must be an integer list")
            parsed_token_ids.append(token_id)
        return tuple(parsed_token_ids)

    generated_token_ids = integer_tuple("generated_token_ids")
    generated_label_token_ids = integer_tuple("generated_label_token_ids")
    generated_terminal_token_ids = integer_tuple("generated_terminal_token_ids")
    raw_token_texts = result.audit["generated_token_texts"]
    if not isinstance(raw_token_texts, list):
        raise TypeError("strategy audit generated_token_texts must be a string list")
    parsed_token_texts: list[str] = []
    for token_text in raw_token_texts:
        if not isinstance(token_text, str) or not token_text:
            raise TypeError(
                "strategy audit generated_token_texts must be a string list"
            )
        parsed_token_texts.append(token_text)
    generated_token_texts = tuple(parsed_token_texts)
    if len(generated_token_ids) != len(generated_token_texts):
        raise ValueError("strategy token IDs and token texts have different lengths")

    raw_first_logprobs = result.audit["first_token_logprobs"]
    if not isinstance(raw_first_logprobs, list):
        raise TypeError("strategy audit first_token_logprobs must be a list")
    first_token_logprobs: list[tuple[str, int, str, float]] = []
    for index, item in enumerate(raw_first_logprobs):
        if not isinstance(item, Mapping) or set(item) != {
            "class",
            "token_id",
            "decoded_token",
            "logprob",
        }:
            raise ValueError(
                f"strategy audit first_token_logprobs[{index}] fields changed"
            )
        class_key = item["class"]
        token_id = item["token_id"]
        decoded_token = item["decoded_token"]
        logprob = item["logprob"]
        if not isinstance(class_key, str) or not class_key:
            raise TypeError("strategy candidate class must be a non-empty string")
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError("strategy candidate token_id must be an integer")
        if not isinstance(decoded_token, str) or not decoded_token:
            raise TypeError("strategy candidate decoded_token must be non-empty")
        if isinstance(logprob, bool) or not isinstance(logprob, (int, float)):
            raise TypeError("strategy candidate logprob must be numeric")
        parsed_logprob = float(logprob)
        if not math.isfinite(parsed_logprob):
            raise ValueError("strategy candidate logprob must be finite")
        first_token_logprobs.append(
            (class_key, token_id, decoded_token, parsed_logprob)
        )

    thinking_enabled = False
    probability_conditioning = "P(label | prompt)"
    reasoning: str | None = None
    reasoning_sha256: str | None = None
    reasoning_token_count = 0
    think_end_token_ids: tuple[int, ...] = ()
    think_end_start: int | None = None
    separator_token_ids: tuple[int, ...] = ()
    label_token_position = 0
    final_content = outcome.raw_text
    final_content_sha256 = hashlib.sha256(final_content.encode("utf-8")).hexdigest()
    if is_terminal:
        raw_thinking = result.audit["thinking_enabled"]
        if type(raw_thinking) is not bool:
            raise TypeError("terminal strategy thinking_enabled must be a boolean")
        thinking_enabled = raw_thinking
        expected_conditioning = (
            "P(label | prompt, sampled reasoning)"
            if thinking_enabled
            else "P(label | prompt)"
        )
        if result.audit["probability_conditioning"] != expected_conditioning:
            raise ValueError("terminal strategy probability conditioning changed")
        probability_conditioning = expected_conditioning
        raw_reasoning = result.audit["reasoning"]
        raw_reasoning_sha256 = result.audit["reasoning_sha256"]
        if thinking_enabled:
            if not isinstance(raw_reasoning, str) or not raw_reasoning.strip():
                raise TypeError("thinking strategy reasoning must be non-empty")
            expected_reasoning_sha256 = hashlib.sha256(
                raw_reasoning.encode("utf-8")
            ).hexdigest()
            if raw_reasoning_sha256 != expected_reasoning_sha256:
                raise ValueError("thinking strategy reasoning SHA-256 mismatch")
            reasoning = raw_reasoning
            reasoning_sha256 = expected_reasoning_sha256
        elif raw_reasoning is not None or raw_reasoning_sha256 is not None:
            raise ValueError("no-think strategy must not record reasoning")
        raw_reasoning_count = result.audit["reasoning_token_count"]
        if (
            isinstance(raw_reasoning_count, bool)
            or not isinstance(raw_reasoning_count, int)
            or raw_reasoning_count < 0
        ):
            raise TypeError("reasoning_token_count must be a non-negative integer")
        reasoning_token_count = raw_reasoning_count
        think_end_token_ids = integer_tuple("think_end_token_ids")
        separator_token_ids = integer_tuple("separator_token_ids")
        raw_think_end_start = result.audit["think_end_start"]
        if raw_think_end_start is not None and (
            isinstance(raw_think_end_start, bool)
            or not isinstance(raw_think_end_start, int)
            or raw_think_end_start < 0
        ):
            raise TypeError("think_end_start must be null or non-negative integer")
        think_end_start = raw_think_end_start
        raw_label_position = result.audit["label_token_position"]
        if (
            isinstance(raw_label_position, bool)
            or not isinstance(raw_label_position, int)
            or raw_label_position < 0
        ):
            raise TypeError("label_token_position must be a non-negative integer")
        label_token_position = raw_label_position
        raw_final_content = result.audit["final_content"]
        if raw_final_content != outcome.raw_text:
            raise ValueError("terminal final content must equal canonical raw output")
        final_content = outcome.raw_text
        final_content_sha256 = hashlib.sha256(
            final_content.encode("utf-8")
        ).hexdigest()
        if result.audit["final_content_sha256"] != final_content_sha256:
            raise ValueError("terminal final content SHA-256 mismatch")
        if thinking_enabled:
            if not think_end_token_ids or think_end_start != reasoning_token_count:
                raise ValueError("thinking boundary evidence is inconsistent")
            if label_token_position <= (
                think_end_start + len(think_end_token_ids) - 1
            ):
                raise ValueError("final label does not follow the thinking boundary")
        elif (
            reasoning_token_count != 0
            or think_end_token_ids
            or think_end_start is not None
            or separator_token_ids
            or label_token_position != 0
        ):
            raise ValueError("no-think boundary evidence is inconsistent")

    return ParsedScore(
        logp_positive=numeric_scores["logp_positive"],
        logp_negative=numeric_scores["logp_negative"],
        class_mass_logsumexp=numeric_scores["class_mass_logsumexp"],
        delta=numeric_scores["delta"],
        probability=probability,
        generated_class=generated_class,
        scored_class=scored_class,
        generated_scored_class_agreement=agreement,
        raw_generated_text=outcome.raw_text,
        generated_token_ids=generated_token_ids,
        generated_label_token_ids=generated_label_token_ids,
        generated_terminal_token_ids=generated_terminal_token_ids,
        generated_token_texts=generated_token_texts,
        first_token_logprobs=tuple(first_token_logprobs),
        usage=usage,
        response_id=identity["response_id"],
        response_model=identity["response_model"],
        system_fingerprint=identity["system_fingerprint"],
        finish_reason=(
            finish_reason_value if isinstance(finish_reason_value, str) else ""
        ),
        thinking_enabled=thinking_enabled,
        probability_conditioning=probability_conditioning,
        reasoning=reasoning,
        reasoning_sha256=reasoning_sha256,
        reasoning_token_count=reasoning_token_count,
        think_end_token_ids=think_end_token_ids,
        think_end_start=think_end_start,
        separator_token_ids=separator_token_ids,
        label_token_position=label_token_position,
        final_content=final_content,
        final_content_sha256=final_content_sha256,
    )


@dataclass(frozen=True)
class ServerEnvironment:
    path: Path
    sha256: str
    canonical_sha256: str
    manifest: dict[str, Any]


@dataclass(frozen=True)
class ClientEnvironment:
    canonical_sha256: str
    manifest: dict[str, Any]


class _ConsoleVisibilityFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return bool(getattr(record, "console_visible", True))


def load_live_binary_metrics(project_root: Path) -> LiveMetricsProvider:
    """Build the live provider from the same committed profile as offline eval."""

    return LiveBinaryMetrics(project_root)


class LiveBinaryMetrics(LiveBinaryProvider):
    """Strict live metrics for the semantic binary prediction contract."""

    def __init__(self, project_root: Path | None = None) -> None:
        if project_root is None:
            from diagvul.common.resources import resource_path
            project_root = resource_path("configs/modeling").parents[1]
        super().__init__(
            load_evaluation_profile(
                project_root / "configs/modeling/eval/profiles/binary_vulnerability_v1.toml"
            )
        )

    @property
    def display(self) -> tuple[str, ...]:
        """Names rendered by the generic ordered-writer progress reporter."""

        return tuple(self.profile.display)

    def add(self, record: Mapping[str, Any]) -> None:
        """Enforce probability/log-odds consistency before updating metrics."""

        label = record.get("dataset_label")
        probability = record.get("probability_vulnerable")
        ranking_score = record.get("log_odds_vulnerable")
        if type(label) is not bool:
            raise ValueError("live metrics require a boolean dataset_label")
        for name, value in (
            ("probability_vulnerable", probability),
            ("log_odds_vulnerable", ranking_score),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"live metrics require numeric {name}")
            if not math.isfinite(float(value)):
                raise ValueError(f"live metrics require finite {name}")
        assert isinstance(probability, (int, float))
        assert isinstance(ranking_score, (int, float))
        if not 0.0 <= float(probability) <= 1.0:
            raise ValueError("live metrics require probability_vulnerable in [0, 1]")
        if not math.isclose(
            float(probability),
            stable_sigmoid(float(ranking_score)),
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "live metrics require probability_vulnerable = "
                "sigmoid(log_odds_vulnerable)"
            )
        self.observe(
            label=label,
            probability=float(probability),
            ranking_score=float(ranking_score),
        )

    @staticmethod
    def empty_snapshot() -> dict[str, float | None]:
        return {
            "ap": None,
            "mcc": None,
            "tpr_at_fpr_1_percent": None,
            "brier": None,
            "ece": None,
        }


@dataclass
class ProgressReporter:
    """Render one live TTY line and write sparse human-readable snapshots."""

    total: int
    initial_completed: int
    log_every: int
    logger: logging.Logger
    stream: TextIO = sys.stdout
    min_refresh_seconds: float = 0.25
    clock: Callable[[], float] = time.perf_counter
    metric_names: tuple[str, ...] = (
        "ap",
        "mcc",
        "tpr_at_fpr_1_percent",
        "brier",
        "ece",
    )
    _started: float = field(init=False)
    _last_refresh: float = field(init=False)
    _rendered: bool = field(default=False, init=False)
    _closed: bool = field(default=False, init=False)
    _last_metrics: dict[str, float | None] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.total < 0:
            raise ValueError("progress total must be non-negative")
        if not 0 <= self.initial_completed <= self.total:
            raise ValueError("initial progress must be within [0, total]")
        if self.log_every < 1:
            raise ValueError("progress log interval must be positive")
        if self.min_refresh_seconds < 0.0:
            raise ValueError("progress refresh interval must be non-negative")
        if not self.metric_names or len(set(self.metric_names)) != len(
            self.metric_names
        ):
            raise ValueError("progress metric names must be non-empty and unique")
        if any(
            not isinstance(name, str) or not name or name != name.strip()
            for name in self.metric_names
        ):
            raise ValueError("progress metric names must be non-empty strings")
        self._last_metrics = {name: None for name in self.metric_names}
        self._started = self.clock()
        self._last_refresh = self._started

    @property
    def interactive(self) -> bool:
        isatty = getattr(self.stream, "isatty", None)
        return bool(isatty is not None and isatty())

    @staticmethod
    def _duration(seconds: float) -> str:
        if not math.isfinite(seconds):
            return "--:--"
        rounded = max(0, int(round(seconds)))
        hours, remainder = divmod(rounded, 3600)
        minutes, secs = divmod(remainder, 60)
        return (
            f"{hours:02d}:{minutes:02d}:{secs:02d}"
            if hours
            else f"{minutes:02d}:{secs:02d}"
        )

    @staticmethod
    def _metric(value: float | None) -> str:
        if value is None or not math.isfinite(value):
            return "--"
        rendered = f"{value:.3f}"
        if rendered.startswith("0."):
            return rendered[1:]
        if rendered.startswith("-0."):
            return "-" + rendered[2:]
        return rendered

    def _line(
        self,
        *,
        completed: int,
        counts: Mapping[str, int],
        elapsed: float,
        eta: float,
        rate: float,
    ) -> str:
        fraction = completed / self.total if self.total else 1.0
        if completed == self.total:
            progress = "[DONE]"
        else:
            width = 20
            filled = min(width, int(fraction * width))
            progress = "[" + "█" * filled + "░" * (width - filled) + "]"
        ok = self.initial_completed + int(counts.get("ok", 0))
        errors = int(counts.get("error", 0)) + int(counts.get("input_too_long", 0))
        metrics = " · ".join(
            f"{self._metric_label(name)}={self._metric(self._last_metrics.get(name))}"
            for name in self.metric_names
        )
        return (
            f"{progress} {completed:,}/{self.total:,} ({fraction * 100.0:.1f}%) "
            f"│ Elapsed {self._duration(elapsed)} · ETA {self._duration(eta)} "
            f"· {rate:.1f} samples/s │ OK {ok:,} · ERR {errors:,} │ "
            f"{metrics}"
        )

    @staticmethod
    def _metric_label(name: str) -> str:
        return {
            "ap": "AP",
            "mcc": "MCC@0.5",
            "tpr_at_fpr_1_percent": "TPR@1%FPR",
            "brier": "BRIER",
            "ece": "ECE",
        }.get(name, name.upper())

    def update(
        self,
        *,
        new_received: int,
        new_written: int,
        counts: Mapping[str, int],
        metrics_provider: Callable[[], Mapping[str, float | None]] | None = None,
        force: bool = False,
    ) -> None:
        if self._closed:
            raise RuntimeError("cannot update a closed progress reporter")
        received = self.initial_completed + new_received
        written = self.initial_completed + new_written
        if not 0 <= written <= received <= self.total:
            raise ValueError("progress must satisfy 0 <= written <= received <= total")
        now = self.clock()
        elapsed = max(now - self._started, 1e-9)
        rate = new_received / elapsed
        remaining = self.total - received
        eta = remaining / rate if rate > 0.0 else math.inf
        is_final = received == self.total
        should_log = new_received > 0 and (
            new_received % self.log_every == 0 or is_final or force
        )
        should_render = self.interactive and (
            force or is_final or now - self._last_refresh >= self.min_refresh_seconds
        )
        if not should_log and not should_render:
            return
        if should_log and metrics_provider is not None:
            self._last_metrics = dict(metrics_provider())
        line = self._line(
            completed=received,
            counts=counts,
            elapsed=elapsed,
            eta=eta,
            rate=rate,
        )
        if should_log:
            self.logger.info(
                "%s", line, extra={"console_visible": not self.interactive}
            )
        if should_render:
            self.stream.write("\r\033[2K" + line)
            self.stream.flush()
            self._last_refresh = now
            self._rendered = True

    def close(self) -> None:
        if self._closed:
            return
        if self.interactive and self._rendered:
            self.stream.write("\n")
            self.stream.flush()
        self._closed = True


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def installed_distribution_record(name: str) -> dict[str, Any]:
    installed = distribution(name)
    dist_info = Path(str(getattr(installed, "_path", ""))).resolve()
    if not dist_info.is_dir():
        raise RuntimeError(f"cannot resolve installed distribution metadata for {name}")
    required = ("METADATA", "WHEEL", "RECORD")
    missing = [
        filename for filename in required if not (dist_info / filename).is_file()
    ]
    if missing:
        raise RuntimeError(f"{name} distribution metadata is missing {missing}")
    files: dict[str, dict[str, Any]] = {}
    for filename in (*required, "direct_url.json"):
        path = dist_info / filename
        if path.is_file():
            files[filename] = {
                "sha256": file_sha256(path),
                "size_bytes": path.stat().st_size,
            }
    aggregate = hashlib.sha256()
    for filename in sorted(files):
        aggregate.update(filename.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(files[filename]["sha256"].encode("ascii"))
        aggregate.update(b"\n")
    return {
        "version": version(name),
        "dist_info_name": dist_info.name,
        "metadata_files": files,
        "installed_distribution_manifest_sha256": aggregate.hexdigest(),
    }


def collect_and_validate_client_environment(
    server_environment: ServerEnvironment,
) -> ClientEnvironment:
    software = {
        name: installed_distribution_record(name)
        for name in ("transformers", "tokenizers", "datasets", "httpx")
    }
    server_software = server_environment.manifest["software"]
    for name in ("transformers", "tokenizers"):
        server_record = server_software.get(name)
        if not isinstance(server_record, dict):
            raise ValueError(f"server environment is missing software.{name}")
        server_version = server_record.get("version")
        client_version = software[name]["version"]
        if server_version != client_version:
            raise ValueError(
                f"client/server {name} version mismatch: "
                f"client={client_version!r}, server={server_version!r}"
            )
    manifest = {
        "schema_version": "diagvul.client-environment.v1",
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
        },
        "software": software,
        "server_tokenizer_compatibility": {
            "status": "passed",
            "requirements": "exact transformers and tokenizers versions",
            "server_environment_canonical_sha256": (
                server_environment.canonical_sha256
            ),
        },
    }
    return ClientEnvironment(
        canonical_sha256=canonical_json_sha256(manifest),
        manifest=manifest,
    )


def _require_object(
    parent: Mapping[str, Any], key: str, location: str
) -> dict[str, Any]:
    value = parent.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{location}.{key} must be an object")
    return value


def _require_exact(
    parent: Mapping[str, Any], key: str, expected: Any, location: str
) -> None:
    actual = parent.get(key)
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(
            f"{location}.{key} mismatch: expected={expected!r}, actual={actual!r}"
        )


def validate_tokenizer_eos_identity(
    server_environment: ServerEnvironment,
    tokenizer_eos_token_id: int | None,
) -> None:
    """Bind tokenizer-dependent terminal parsing to the serving tokenizer."""

    if tokenizer_eos_token_id is not None and (
        isinstance(tokenizer_eos_token_id, bool)
        or not isinstance(tokenizer_eos_token_id, int)
        or tokenizer_eos_token_id < 0
    ):
        raise TypeError(
            "client tokenizer eos_token_id must be a non-negative integer or null"
        )
    artifacts = _require_object(
        server_environment.manifest,
        "artifacts",
        "server_environment",
    )
    _require_exact(
        artifacts,
        "tokenizer_eos_token_id",
        tokenizer_eos_token_id,
        "server_environment.artifacts",
    )


def load_and_validate_server_environment(config: RuntimeConfig) -> ServerEnvironment:
    strategy_requirements = requirements_for_task(config.task)
    validate_server_settings(
        strategy_requirements,
        logprobs_mode=config.logprobs_mode,
        thinking_enabled=config.thinking_enabled,
        reasoning_parser=config.reasoning_parser,
    )
    expected_structured_outputs = structured_outputs_config_json(strategy_requirements)
    run_log_dir = config.client_log_path.parent.resolve()
    current_link = run_log_dir / "server.environment.current.json"
    if current_link.is_symlink():
        path = current_link.resolve()
        try:
            path.relative_to(run_log_dir)
        except ValueError as exc:
            raise ValueError(
                "current server environment link escapes the run log directory"
            ) from exc
        if path.name != "server.environment.json":
            raise ValueError(
                "current server environment link must target server.environment.json"
            )
    elif current_link.exists():
        raise ValueError("current server environment pointer must be a symbolic link")
    else:
        path = run_log_dir / "server.environment.json"
    if not path.is_file():
        raise FileNotFoundError(
            "server environment manifest is missing; start vLLM with the same "
            f"config and run_id before inference: {path}"
        )
    raw = path.read_bytes()
    try:
        manifest = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid server environment manifest: {path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("server environment manifest must be a JSON object")
    location = "server_environment"
    _require_exact(
        manifest, "schema_version", SERVER_ENVIRONMENT_SCHEMA_VERSION, location
    )
    _require_exact(manifest, "run_id", config.run_id, location)

    artifacts = _require_object(manifest, "artifacts", location)
    artifact_requirements: dict[str, Any] = {
        "runtime_config_sha256": file_sha256(config.config_path),
        "task_config_sha256": file_sha256(config.task.config_path),
        "model_path": str(config.model_path.resolve()),
        "tokenizer_path": str(config.tokenizer_path.resolve()),
        "model_revision": config.model_revision,
        "tokenizer_revision": config.tokenizer_revision,
        "model_manifest_path": str(config.model_manifest_path.resolve()),
        "model_manifest_sha256": config.model_manifest_sha256,
    }
    if config.lora_enabled:
        if (
            config.lora_adapter_path is None
            or config.lora_adapter_manifest_path is None
            or config.lora_adapter_manifest_sha256 is None
        ):
            raise RuntimeError("LoRA runtime configuration is incomplete")
        artifact_requirements.update(
            {
                "lora_adapter_path": str(config.lora_adapter_path.resolve()),
                "lora_adapter_manifest_path": str(
                    config.lora_adapter_manifest_path.resolve()
                ),
                "lora_adapter_manifest_sha256": (
                    config.lora_adapter_manifest_sha256
                ),
            }
        )
    if config.resolved_config_path is not None:
        artifact_requirements.update(
            {
                "resolved_runtime_path": str(config.resolved_config_path),
                "resolved_runtime_sha256": config.resolved_config_sha256,
                "runtime_protocol_sha256": config.runtime_protocol_sha256,
                "runtime_execution_sha256": config.runtime_execution_sha256,
            }
        )
    for key, expected in artifact_requirements.items():
        _require_exact(artifacts, key, expected, f"{location}.artifacts")
    eos_artifact = "tokenizer_eos_token_id"
    if strategy_requirements.requires_tokenizer_eos_identity:
        eos_token_id = artifacts.get(eos_artifact)
        if eos_token_id is not None and (
            isinstance(eos_token_id, bool)
            or not isinstance(eos_token_id, int)
            or eos_token_id < 0
        ):
            raise ValueError(
                f"{location}.artifacts.{eos_artifact} must be a "
                "non-negative integer or null"
            )
        if eos_artifact not in artifacts:
            raise ValueError(f"{location}.artifacts is missing required {eos_artifact}")
    elif eos_artifact in artifacts:
        raise ValueError(
            f"server manifest must not declare {eos_artifact} for strategy "
            f"{config.task.strategy_id!r}"
        )
    raw_pid_path = artifacts.get("server_pid_path")
    if not isinstance(raw_pid_path, str) or not raw_pid_path:
        raise ValueError(f"{location}.artifacts.server_pid_path must be non-empty")
    pid_path = Path(raw_pid_path).resolve()
    try:
        pid_path.relative_to(config.project_root)
    except ValueError as exc:
        raise ValueError("server PID path must stay inside the project root") from exc
    if pid_path.name != "server.pid" or not pid_path.is_file():
        raise FileNotFoundError(f"active server PID file not found: {pid_path}")
    raw_pid = pid_path.read_text(encoding="utf-8").strip()
    if not raw_pid.isdigit() or int(raw_pid) < 1:
        raise ValueError(f"invalid server PID: {raw_pid!r}")
    server_pid = int(raw_pid)
    try:
        os.kill(server_pid, 0)
    except OSError as exc:
        raise RuntimeError(f"recorded vLLM PID is not running: {server_pid}") from exc
    command_path = Path(f"/proc/{server_pid}/cmdline")
    if not command_path.is_file():
        raise RuntimeError(f"cannot inspect recorded vLLM process: {server_pid}")
    command_tokens = tuple(
        token.decode("utf-8", errors="strict")
        for token in command_path.read_bytes().split(b"\0")
        if token
    )
    try:
        serve_position = command_tokens.index("serve")
    except ValueError as exc:
        raise ValueError("recorded PID is not a vLLM serve process") from exc
    if serve_position + 1 >= len(command_tokens) or command_tokens[
        serve_position + 1
    ] != str(config.model_path.resolve()):
        raise ValueError("live vLLM model path differs from the configured model")

    def require_live_option(flag: str, expected: str) -> None:
        positions = [
            position for position, token in enumerate(command_tokens) if token == flag
        ]
        if len(positions) != 1 or positions[0] + 1 >= len(command_tokens):
            raise ValueError(f"live vLLM command must contain {flag} exactly once")
        actual = command_tokens[positions[0] + 1]
        if actual != expected:
            raise ValueError(
                f"live vLLM option {flag} mismatch: "
                f"expected={expected!r}, actual={actual!r}"
            )

    host, port = config.base_url.removeprefix("http://").rsplit(":", 1)
    expected_hf_overrides_json = json.dumps(
        config.hf_overrides,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    expected_model_class_overrides_json = json.dumps(
        config.model_class_overrides,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    live_options = {
        "--tokenizer": str(config.tokenizer_path.resolve()),
        "--served-model-name": (
            config.base_served_model_name or config.served_model_name
        ),
        "--host": host,
        "--port": port,
        "--dtype": config.vllm_dtype,
        "--data-parallel-size": str(config.data_parallel_size),
        "--tensor-parallel-size": str(config.tensor_parallel_size),
        "--data-parallel-backend": config.data_parallel_backend,
        "--api-server-count": str(config.api_server_count),
        "--max-model-len": str(config.max_model_len),
        "--max-num-seqs": str(config.max_num_seqs),
        "--max-num-batched-tokens": str(config.max_num_batched_tokens),
        "--gpu-memory-utilization": str(config.gpu_memory_utilization),
        "--logprobs-mode": config.logprobs_mode,
        "--mamba-cache-mode": config.mamba_cache_mode,
        "--generation-config": config.vllm_generation_config,
        "--hf-overrides": expected_hf_overrides_json,
        "--seed": str(config.seed),
    }
    for flag, expected in live_options.items():
        require_live_option(flag, expected)
    model_class_overrides_flag = "--model-class-overrides"
    if config.model_class_overrides:
        require_live_option("--model-impl", "vllm")
        require_live_option(
            model_class_overrides_flag,
            expected_model_class_overrides_json,
        )
    elif model_class_overrides_flag in command_tokens:
        raise ValueError(
            "vLLM command must not override model classes when no override "
            "is configured"
        )
    elif "--model-impl" in command_tokens:
        raise ValueError(
            "vLLM command must not pin model implementation without a class "
            "override"
        )
    lora_flags = {
        "--enable-lora",
        "--lora-modules",
        "--max-lora-rank",
        "--max-loras",
        "--max-cpu-loras",
        "--lora-dtype",
    }
    if config.lora_enabled:
        if (
            config.lora_adapter_path is None
            or config.lora_adapter_name is None
            or config.lora_max_rank is None
            or config.lora_dtype is None
        ):
            raise RuntimeError("LoRA runtime configuration is incomplete")
        expected_lora_spec = json.dumps(
            {
                "base_model_name": (
                    config.base_served_model_name or config.served_model_name
                ),
                "name": config.lora_adapter_name,
                "path": str(config.lora_adapter_path.resolve()),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        require_live_option("--lora-modules", expected_lora_spec)
        require_live_option("--max-lora-rank", str(config.lora_max_rank))
        require_live_option("--max-loras", "1")
        require_live_option("--max-cpu-loras", "1")
        require_live_option("--lora-dtype", config.lora_dtype)
        if command_tokens.count("--enable-lora") != 1:
            raise ValueError("live vLLM command must enable LoRA exactly once")
    else:
        present_lora_flags = sorted(
            flag for flag in lora_flags if command_tokens.count(flag) != 0
        )
        if present_lora_flags:
            raise ValueError(
                f"base-only vLLM command contains LoRA flags: {present_lora_flags}"
            )
    structured_outputs_flag = "--structured-outputs-config"
    if expected_structured_outputs:
        require_live_option(structured_outputs_flag, expected_structured_outputs)
    elif structured_outputs_flag in command_tokens:
        raise ValueError(
            "vLLM command must not override the structured-output backend when "
            "the selected strategy does not require one"
        )
    reasoning_parser_flag = "--reasoning-parser"
    if config.reasoning_parser:
        require_live_option(reasoning_parser_flag, config.reasoning_parser)
    elif reasoning_parser_flag in command_tokens:
        raise ValueError(
            "vLLM command must not enable a reasoning parser in no-think mode"
        )
    required_flags = {
        "--language-model-only",
        "--enable-chunked-prefill",
        "--no-enable-auto-tool-choice",
        "--no-enable-log-requests",
        "--disable-uvicorn-access-log",
        (
            "--enable-prefix-caching"
            if config.prefix_caching
            else "--no-enable-prefix-caching"
        ),
    }
    if config.trust_remote_code:
        required_flags.add("--trust-remote-code")
    invalid_flag_counts = {
        flag: command_tokens.count(flag)
        for flag in required_flags
        if command_tokens.count(flag) != 1
    }
    if invalid_flag_counts:
        raise ValueError(
            "live vLLM command must contain every frozen flag exactly once: "
            f"{invalid_flag_counts}"
        )
    forbidden_flags = {
        "--enable-prefix-caching"
        if not config.prefix_caching
        else "--no-enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--enable-log-requests",
    }
    if not config.trust_remote_code:
        forbidden_flags.add("--trust-remote-code")
    present_forbidden = sorted(
        flag for flag in forbidden_flags if command_tokens.count(flag) != 0
    )
    if present_forbidden:
        raise ValueError(
            f"live vLLM command contains forbidden flags: {present_forbidden}"
        )
    if os.getsid(server_pid) != server_pid:
        raise ValueError("recorded vLLM process is not its own session leader")
    environ_path = Path(f"/proc/{server_pid}/environ")
    if not environ_path.is_file():
        raise RuntimeError(f"cannot inspect recorded vLLM environment: {server_pid}")
    process_environment = {
        item.partition(b"=")[0]
        .decode("utf-8", errors="strict"): item.partition(b"=")[2]
        .decode("utf-8", errors="strict")
        for item in environ_path.read_bytes().split(b"\0")
        if b"=" in item
    }
    expected_cuda_devices = ",".join(config.cuda_devices)
    if process_environment.get("CUDA_VISIBLE_DEVICES") != expected_cuda_devices:
        raise ValueError(
            "live vLLM CUDA_VISIBLE_DEVICES mismatch: "
            f"expected={expected_cuda_devices!r}, "
            f"actual={process_environment.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    if process_environment.get("NCCL_NET") != config.nccl_net:
        raise ValueError(
            "live vLLM NCCL_NET mismatch: "
            f"expected={config.nccl_net!r}, "
            f"actual={process_environment.get('NCCL_NET')!r}"
        )
    expected_pythonpath = str(config.project_root / "src")
    if process_environment.get("PYTHONPATH") != expected_pythonpath:
        raise ValueError(
            "live vLLM PYTHONPATH mismatch: "
            f"expected={expected_pythonpath!r}, "
            f"actual={process_environment.get('PYTHONPATH')!r}"
        )

    raw_command_path = artifacts.get("server_command_path")
    raw_command_sha256 = artifacts.get("server_command_sha256")
    if not isinstance(raw_command_path, str) or not raw_command_path:
        raise ValueError("server_environment.artifacts.server_command_path is invalid")
    command_manifest_path = Path(raw_command_path).resolve()
    try:
        command_manifest_path.relative_to(config.project_root)
    except ValueError as exc:
        raise ValueError(
            "server command file must stay inside the project root"
        ) from exc
    if not command_manifest_path.is_file():
        raise FileNotFoundError(
            f"recorded server command file is missing: {command_manifest_path}"
        )
    if file_sha256(command_manifest_path) != raw_command_sha256:
        raise ValueError("recorded server command file SHA-256 mismatch")

    serving = _require_object(manifest, "serving", location)
    serving_requirements = {
        "served_model_name": config.served_model_name,
        "data_parallel_size": config.data_parallel_size,
        "tensor_parallel_size": config.tensor_parallel_size,
        "api_server_count": config.api_server_count,
        "data_parallel_backend": config.data_parallel_backend,
        "host": config.base_url.removeprefix("http://").rsplit(":", 1)[0],
        "port": int(config.base_url.rsplit(":", 1)[1]),
        "dtype": config.vllm_dtype,
        "max_model_len": config.max_model_len,
        "max_num_seqs": config.max_num_seqs,
        "max_num_batched_tokens": config.max_num_batched_tokens,
        "gpu_memory_utilization": config.gpu_memory_utilization,
        "logprobs_mode": config.logprobs_mode,
        "prefix_caching": config.prefix_caching,
        "mamba_cache_mode": config.mamba_cache_mode,
        "generation_config": config.vllm_generation_config,
        "language_model_only": config.language_model_only,
        "trust_remote_code": config.trust_remote_code,
        "hf_overrides": config.hf_overrides,
        "effective_hf_overrides": config.hf_overrides,
        "seed": config.seed,
        "speculative_decoding": False,
        "mtp": False,
        "automatic_tool_choice": False,
        "reasoning_output": config.thinking_enabled,
        "chunked_prefill_enabled": True,
        "request_logging_enabled": False,
        "uvicorn_access_logging_enabled": False,
    }
    if config.model_class_overrides:
        serving_requirements["model_class_overrides"] = (
            config.model_class_overrides
        )
        serving_requirements["model_impl"] = "vllm"
    elif "model_class_overrides" in serving:
        raise ValueError(
            "server manifest declares unexpected model_class_overrides"
        )
    elif "model_impl" in serving:
        raise ValueError("server manifest declares unexpected model_impl")
    if config.base_served_model_name is not None:
        serving_requirements.update(
            {
                "base_served_model_name": config.base_served_model_name,
                "lora_enabled": config.lora_enabled,
            }
        )
    for key, expected_setting in serving_requirements.items():
        _require_exact(serving, key, expected_setting, f"{location}.serving")
    if config.lora_enabled:
        _require_exact(
            serving,
            "lora_adapter_name",
            config.lora_adapter_name,
            f"{location}.serving",
        )
        _require_exact(
            serving,
            "lora_max_rank",
            config.lora_max_rank,
            f"{location}.serving",
        )
        _require_exact(serving, "lora_max_adapters", 1, f"{location}.serving")
        _require_exact(
            serving, "lora_max_cpu_adapters", 1, f"{location}.serving"
        )
        _require_exact(
            serving, "lora_dtype", config.lora_dtype, f"{location}.serving"
        )
    else:
        unexpected_lora_manifest_fields = sorted(
            field
            for field in (
                "lora_adapter_name",
                "lora_max_rank",
                "lora_max_adapters",
                "lora_max_cpu_adapters",
                "lora_dtype",
            )
            if field in serving
        )
        if unexpected_lora_manifest_fields:
            raise ValueError(
                "base-only server manifest contains LoRA fields: "
                f"{unexpected_lora_manifest_fields}"
            )
    if config.reasoning_parser:
        _require_exact(
            serving,
            "reasoning_parser",
            config.reasoning_parser,
            f"{location}.serving",
        )
    elif "reasoning_parser" in serving:
        raise ValueError("no-think server manifest must not declare reasoning_parser")
    structured_backend = strategy_requirements.structured_outputs_backend
    if structured_backend is not None:
        _require_exact(
            serving,
            "structured_outputs_backend",
            structured_backend,
            f"{location}.serving",
        )
        expected_enable_in_reasoning = (
            strategy_requirements.structured_outputs_enable_in_reasoning
        )
        if expected_enable_in_reasoning is not None:
            _require_exact(
                serving,
                "structured_outputs_enable_in_reasoning",
                expected_enable_in_reasoning,
                f"{location}.serving",
            )
        elif "structured_outputs_enable_in_reasoning" in serving:
            raise ValueError(
                "server manifest declares unexpected structured reasoning mode"
            )
    elif "structured_outputs_backend" in serving:
        raise ValueError(
            "server manifest must not declare structured_outputs_backend when "
            "the selected strategy does not require one"
        )
    declared_process_environment = _require_object(
        manifest, "process_environment", location
    )
    _require_exact(
        declared_process_environment,
        "NCCL_NET",
        config.nccl_net,
        f"{location}.process_environment",
    )
    _require_exact(
        declared_process_environment,
        "PYTHONPATH",
        str(config.project_root / "src"),
        f"{location}.process_environment",
    )
    hardware = _require_object(manifest, "hardware", location)
    cuda_devices = hardware.get("cuda_visible_devices")
    gpus = hardware.get("gpus")
    expected_gpu_count = config.data_parallel_size * config.tensor_parallel_size
    if (
        not isinstance(cuda_devices, list)
        or not isinstance(gpus, list)
        or len(cuda_devices) != expected_gpu_count
        or len(gpus) != expected_gpu_count
    ):
        raise ValueError(
            f"{location}.hardware must describe exactly {expected_gpu_count} GPUs"
        )
    if cuda_devices != list(config.cuda_devices):
        raise ValueError(
            f"{location}.hardware.cuda_visible_devices mismatch: "
            f"expected={list(config.cuda_devices)!r}, actual={cuda_devices!r}"
        )

    software = _require_object(manifest, "software", location)
    required_distributions = ["vllm", "transformers", "tokenizers"]
    if structured_backend is not None:
        required_distributions.append(structured_backend)
    elif "xgrammar" in software:
        raise ValueError(
            "server manifest must not declare software.xgrammar when the selected "
            "strategy does not require it"
        )
    for distribution_name in required_distributions:
        distribution = _require_object(
            software, distribution_name, f"{location}.software"
        )
        version = distribution.get("version")
        fingerprint = distribution.get("installed_distribution_manifest_sha256")
        if not isinstance(version, str) or not version:
            raise ValueError(
                f"{location}.software.{distribution_name}.version must be non-empty"
            )
        if (
            not isinstance(fingerprint, str)
            or len(fingerprint) != 64
            or any(character not in "0123456789abcdef" for character in fingerprint)
        ):
            raise ValueError(
                f"{location}.software.{distribution_name} has an invalid fingerprint"
            )
    torch_record = _require_object(software, "torch", f"{location}.software")
    if not isinstance(torch_record.get("version"), str) or not torch_record["version"]:
        raise ValueError(f"{location}.software.torch.version must be non-empty")

    return ServerEnvironment(
        path=path.resolve(),
        sha256=hashlib.sha256(raw).hexdigest(),
        canonical_sha256=canonical_json_sha256(manifest),
        manifest=manifest,
    )


def load_prompt_templates(
    system_path: Path, user_path: Path, placeholder: str
) -> PromptTemplates:
    system_path = system_path.resolve()
    user_path = user_path.resolve()
    if not placeholder:
        raise ValueError("prompt code placeholder must not be empty")
    for name, path in (("system", system_path), ("user", user_path)):
        if not path.is_file():
            raise FileNotFoundError(f"{name} prompt file not found: {path}")
    system = system_path.read_text(encoding="utf-8").strip()
    user = user_path.read_text(encoding="utf-8").strip()
    if not system:
        raise ValueError(f"system prompt is empty: {system_path}")
    if not user:
        raise ValueError(f"user prompt is empty: {user_path}")
    if placeholder in system:
        raise ValueError(
            f"{placeholder} must only appear in the user prompt: {system_path}"
        )
    placeholder_count = user.count(placeholder)
    if placeholder_count != 1:
        raise ValueError(
            f"user prompt must contain {placeholder} exactly once, "
            f"found={placeholder_count}: {user_path}"
        )
    return PromptTemplates(
        system=system,
        user=user,
        placeholder=placeholder,
        system_path=system_path,
        user_path=user_path,
        system_sha256=file_sha256(system_path),
        user_sha256=file_sha256(user_path),
    )


def load_task_prompt(task: Any) -> PromptTemplates:
    """Load the binary task's required registered prompt lock."""

    prompt_spec = task.prompt
    lock = getattr(prompt_spec, "lock", None)
    if lock is None:
        raise ValueError(
            f"{task.schema_version} requires a registered prompt lock"
        )
    if not isinstance(lock, PromptLock):
        raise TypeError("task prompt lock must be a PromptLock")
    if len(lock.messages) != 2 or tuple(message.role for message in lock.messages) != (
        "system",
        "user",
    ):
        raise ValueError(
            "the current binary runner requires one system and one user message"
        )
    system, user = lock.messages
    return PromptTemplates(
        system=system.template,
        user=user.template,
        placeholder=lock.binding.placeholder,
        system_path=system.template_path,
        user_path=user.template_path,
        system_sha256=system.sha256,
        user_sha256=user.sha256,
        lock=lock,
    )


def line_number_code(code: str) -> str:
    if not isinstance(code, str) or not code.strip():
        raise ValueError("code must be a non-empty string")
    lines = code.splitlines()
    width = max(3, len(str(len(lines))))
    return "\n".join(
        f"{line_no:0{width}d} | {line}" for line_no, line in enumerate(lines, start=1)
    )


def build_messages(
    code: str, prompts: PromptTemplates, *, add_line_numbers: bool
) -> list[dict[str, str]]:
    if not isinstance(code, str) or not code.strip():
        raise ValueError("code must be a non-empty string")
    if prompts.lock is not None:
        transform = prompts.lock.binding.transform
        lock_adds_line_numbers = transform in {
            "line_numbered",
            "line_numbered_unpadded",
        }
        if add_line_numbers is not lock_adds_line_numbers:
            raise ValueError(
                "prompt transform differs from task rendering mode: "
                f"lock={transform!r}, add_line_numbers={add_line_numbers!r}"
            )
        return prompts.lock.render(
            {prompts.lock.binding.input_field: code}
        ).as_chat_messages()
    rendered_code = line_number_code(code) if add_line_numbers else code
    return [
        {"role": "system", "content": prompts.system},
        {
            "role": "user",
            "content": prompts.user.replace(prompts.placeholder, rendered_code),
        },
    ]


def configured_output_labels(task: Any) -> dict[str, str]:
    """Map canonical semantic classes to their configured model labels."""

    mapping = task.output_labels.by_class(task.classes)
    if any(not isinstance(value, str) or not value for value in mapping.values()):
        raise ValueError("configured output labels must be non-empty strings")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("configured output labels must be distinct")
    return mapping


def apply_chat_template_ids(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
    chat_template_kwargs: dict[str, Any],
    continue_final_message: bool = False,
) -> tuple[int, ...]:
    if continue_final_message and add_generation_prompt:
        raise ValueError(
            "continue_final_message and add_generation_prompt are mutually exclusive"
        )
    result = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        continue_final_message=continue_final_message,
        **chat_template_kwargs,
    )
    return _template_token_ids(result)


def tokenization_protocol(
    classes: tuple[str, str],
    canonical_token_ids: Mapping[str, tuple[int, ...]],
    valid_tokenizations: Mapping[str, tuple[tuple[int, ...], ...]],
    class_first_token_ids: Mapping[str, tuple[int, ...]],
    first_token_text_by_id: Mapping[int, str],
) -> dict[str, Any]:
    """Return the canonical class-tokenization object bound by result artifacts."""

    class_set = set(classes)
    if not all(
        set(mapping) == class_set
        for mapping in (
            canonical_token_ids,
            valid_tokenizations,
            class_first_token_ids,
        )
    ):
        raise ValueError("tokenization protocol mappings must contain both classes")
    return {
        "canonical_token_ids": {
            class_name: list(canonical_token_ids[class_name])
            for class_name in classes
        },
        "valid_tokenizations": {
            class_name: [list(path) for path in valid_tokenizations[class_name]]
            for class_name in classes
        },
        "first_token_ids": {
            class_name: list(class_first_token_ids[class_name])
            for class_name in classes
        },
        "first_token_decoded_tokens": {
            str(token_id): first_token_text_by_id[token_id]
            for token_id in sorted(first_token_text_by_id)
        },
    }


def chat_template_value_sha256(template: Any) -> str:
    if not template:
        raise ValueError("official chat template must not be empty")
    payload = (
        template
        if isinstance(template, str)
        else json.dumps(template, ensure_ascii=False, sort_keys=True)
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def manifested_chat_template_sha256(
    model_manifest: Mapping[str, Any], model_path: Path
) -> str:
    files = model_manifest.get("files")
    if not isinstance(files, list):
        raise ValueError("model manifest files must be an array")
    manifested_files = {
        item.get("path"): item
        for item in files
        if isinstance(item, dict) and isinstance(item.get("path"), str)
    }
    standalone = manifested_files.get("chat_template.jinja")
    if isinstance(standalone, dict):
        sha256 = standalone.get("sha256")
        if not isinstance(sha256, str):
            raise ValueError("manifested chat_template.jinja SHA-256 is invalid")
        return sha256

    if "tokenizer_config.json" not in manifested_files:
        raise ValueError(
            "model manifest must include either chat_template.jinja or "
            "tokenizer_config.json with an embedded chat_template"
        )
    tokenizer_config_path = model_path / "tokenizer_config.json"
    tokenizer_config = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
    if not isinstance(tokenizer_config, dict):
        raise ValueError("tokenizer_config.json must contain an object")
    embedded_template = tokenizer_config.get("chat_template")
    if not embedded_template:
        raise ValueError(
            "tokenizer_config.json does not contain an embedded official chat_template"
        )
    return chat_template_value_sha256(embedded_template)


def _qualified_class_name(value: Any) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def chat_completion_template_kwargs_for_protocol(
    protocol_kind: str,
    configured_kwargs: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Resolve the actual chat-completion request field for a chat protocol.

    vLLM's backend-native Mistral renderer rejects ``chat_template_kwargs`` on
    the Chat API even though the local/server tokenizer APIs can consume the
    configured rendering kwargs.  Official-template renderers keep sending the
    configured object.  ``None`` means that the HTTP field must be omitted.
    """

    if not isinstance(configured_kwargs, Mapping):
        raise TypeError("configured chat_template_kwargs must be an object")
    if protocol_kind == "official_chat_template":
        return dict(configured_kwargs)
    if protocol_kind == "backend_native_chat_protocol":
        return None
    raise ValueError(f"unsupported effective chat protocol kind: {protocol_kind!r}")


def chat_completion_template_kwargs_transport(
    protocol_kind: str,
    configured_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    request_kwargs = chat_completion_template_kwargs_for_protocol(
        protocol_kind, configured_kwargs
    )
    if request_kwargs is None:
        return {"mode": "omitted"}
    return {"mode": "included", "value": request_kwargs}


def _manifested_file(
    model_manifest: Mapping[str, Any], relative_path: str
) -> dict[str, Any]:
    files = model_manifest.get("files")
    if not isinstance(files, list):
        raise ValueError("model manifest files must be an array")
    matches = [
        item
        for item in files
        if isinstance(item, dict) and item.get("path") == relative_path
    ]
    if len(matches) != 1:
        raise ValueError(
            "model manifest must contain the effective tokenizer asset exactly "
            f"once: {relative_path!r}"
        )
    item = matches[0]
    sha256 = item.get("sha256")
    size = item.get("size")
    if (
        not isinstance(sha256, str)
        or len(sha256) != 64
        or any(character not in "0123456789abcdef" for character in sha256)
        or isinstance(size, bool)
        or not isinstance(size, int)
        or size < 0
    ):
        raise ValueError(
            f"manifest entry for {relative_path!r} has invalid size or SHA-256"
        )
    return item


def build_effective_chat_protocol(
    tokenizer: Any,
    model_manifest: Mapping[str, Any],
    model_path: Path,
    *,
    chat_template_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Freeze the chat renderer actually executed by the loaded tokenizer.

    Hugging Face tokenizers remain bound to their manifested official template.
    MistralCommonBackend has no Jinja template: its native renderer is instead
    bound to the Tekken asset, implementation distributions, class chain, mode,
    kwargs, and an exact fixed token-ID canary.
    """

    if not isinstance(chat_template_kwargs, Mapping):
        raise TypeError("chat_template_kwargs must be an object")
    frozen_kwargs = dict(chat_template_kwargs)
    canary_messages = [dict(message) for message in CHAT_PROTOCOL_CANARY_MESSAGES]
    canary_token_ids = apply_chat_template_ids(
        tokenizer,
        canary_messages,
        add_generation_prompt=True,
        chat_template_kwargs=frozen_kwargs,
    )
    if not canary_token_ids:
        raise ValueError("effective chat protocol canary produced no token IDs")
    fixed_canary = {
        "messages": canary_messages,
        "messages_sha256": canonical_json_sha256(canary_messages),
        "add_generation_prompt": True,
        "continue_final_message": False,
        "token_ids": list(canary_token_ids),
        "token_count": len(canary_token_ids),
        "token_ids_sha256": canonical_json_sha256(list(canary_token_ids)),
    }

    template = getattr(tokenizer, "chat_template", None)
    if template:
        loaded_template_sha256 = chat_template_value_sha256(template)
        manifested_template_sha256 = manifested_chat_template_sha256(
            model_manifest, model_path
        )
        if loaded_template_sha256 != manifested_template_sha256:
            raise ValueError(
                "loaded tokenizer chat template differs from model manifest: "
                f"loaded={loaded_template_sha256}, "
                f"manifested={manifested_template_sha256}"
            )
        kind = "official_chat_template"
        identity = {
            "rendering_method": "transformers.apply_chat_template",
            "template_execution": "official_chat_template",
            "tokenizer_class": _qualified_class_name(tokenizer),
            "official_chat_template_sha256": loaded_template_sha256,
            "transformers_distribution": installed_distribution_record("transformers"),
            "chat_template_kwargs": frozen_kwargs,
            "fixed_canary": fixed_canary,
        }
    else:
        tokenizer_class = _qualified_class_name(tokenizer)
        expected_class = "transformers.tokenization_mistral_common.MistralCommonBackend"
        if tokenizer_class != expected_class:
            raise ValueError(
                "tokenizer has no official chat template and is not an approved "
                f"backend-native renderer: {tokenizer_class}"
            )
        raw_asset_path = getattr(tokenizer, "_tokenizer_path", None)
        if not isinstance(raw_asset_path, (str, os.PathLike)):
            raise ValueError(
                "MistralCommonBackend does not expose its tokenizer asset path"
            )
        asset_path = Path(raw_asset_path).resolve()
        resolved_model_path = model_path.resolve()
        try:
            asset_relative_path = asset_path.relative_to(resolved_model_path).as_posix()
        except ValueError as exc:
            raise ValueError(
                "MistralCommonBackend tokenizer asset must stay inside model_path"
            ) from exc
        if not asset_path.is_file():
            raise FileNotFoundError(
                f"MistralCommonBackend tokenizer asset not found: {asset_path}"
            )
        asset_manifest = _manifested_file(model_manifest, asset_relative_path)
        if asset_path.stat().st_size != asset_manifest["size"]:
            raise ValueError(
                "effective tokenizer asset size differs from model manifest: "
                f"{asset_relative_path}"
            )
        if file_sha256(asset_path) != asset_manifest["sha256"]:
            raise ValueError(
                "effective tokenizer asset SHA-256 differs from model manifest: "
                f"{asset_relative_path}"
            )

        native_tokenizer = getattr(tokenizer, "tokenizer", None)
        instruct_tokenizer = getattr(native_tokenizer, "instruct_tokenizer", None)
        subword_tokenizer = getattr(instruct_tokenizer, "tokenizer", None)
        if any(
            value is None
            for value in (native_tokenizer, instruct_tokenizer, subword_tokenizer)
        ):
            raise ValueError(
                "MistralCommonBackend does not expose its native tokenizer class chain"
            )
        mode = getattr(getattr(tokenizer, "mode", None), "value", None)
        tokenizer_type = getattr(
            getattr(tokenizer, "_tokenizer_type", None), "value", None
        )
        if not isinstance(mode, str) or not mode:
            raise ValueError("MistralCommonBackend validation mode is unavailable")
        if not isinstance(tokenizer_type, str) or not tokenizer_type:
            raise ValueError("MistralCommonBackend tokenizer type is unavailable")

        kind = "backend_native_chat_protocol"
        identity = {
            "rendering_method": (
                "mistral_common.MistralTokenizer.encode_chat_completion"
            ),
            "template_execution": "backend_native_no_jinja",
            "tokenizer_class": tokenizer_class,
            "native_tokenizer_class": _qualified_class_name(native_tokenizer),
            "instruct_tokenizer_class": _qualified_class_name(instruct_tokenizer),
            "subword_tokenizer_class": _qualified_class_name(subword_tokenizer),
            "validation_mode": mode,
            "tokenizer_type": tokenizer_type,
            "tokenizer_asset": {
                "path": asset_relative_path,
                "size": asset_manifest["size"],
                "sha256": asset_manifest["sha256"],
            },
            "transformers_distribution": installed_distribution_record("transformers"),
            "mistral_common_distribution": installed_distribution_record(
                "mistral_common"
            ),
            "chat_template_kwargs": frozen_kwargs,
            "fixed_canary": fixed_canary,
        }

    identity[
        "chat_completion_request_chat_template_kwargs"
    ] = chat_completion_template_kwargs_transport(kind, frozen_kwargs)
    protocol = {
        "schema_version": EFFECTIVE_CHAT_PROTOCOL_SCHEMA_VERSION,
        "kind": kind,
        "identity": identity,
    }
    protocol["identity_sha256"] = canonical_json_sha256(protocol)
    return protocol


def stable_sigmoid(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"sigmoid input must be finite, got {value!r}")
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def logsumexp(values: Iterable[float]) -> float:
    parsed = tuple(float(value) for value in values)
    if not parsed or any(not math.isfinite(value) for value in parsed):
        raise ValueError("logsumexp requires non-empty finite values")
    maximum = max(parsed)
    return maximum + math.log(sum(math.exp(value - maximum) for value in parsed))


def prompt_sha256(messages: list[dict[str, str]]) -> str:
    payload = json.dumps(
        messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def record_key(split: str, sample_id: Any) -> tuple[str, type[Any], str | int]:
    if not isinstance(split, str) or not split:
        raise ValueError("split must be a non-empty string")
    if isinstance(sample_id, bool) or not isinstance(sample_id, (str, int)):
        raise TypeError("sample id must be a string or integer")
    if isinstance(sample_id, str) and not sample_id:
        raise ValueError("sample id must not be empty")
    return split, type(sample_id), sample_id


def load_result_rows(path: Path) -> tuple[dict[str, Any], ...]:
    if not path.exists():
        return ()
    seen: set[tuple[str, type[Any], str | int]] = set()
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                raise ValueError(f"{path}:{line_no}: blank lines are not allowed")
            row = json.loads(text)
            if not isinstance(row, dict) or "id" not in row or "split" not in row:
                raise ValueError(f"{path}:{line_no}: missing id or split")
            key = record_key(row["split"], row["id"])
            if key in seen:
                raise ValueError(f"{path}:{line_no}: duplicate result key {key}")
            seen.add(key)
            rows.append(row)
    return tuple(rows)


def load_existing_results(path: Path) -> tuple[dict[str, Any], ...]:
    """Load legacy binary results, whose completed rows always have status=ok."""

    rows = load_result_rows(path)
    for line_no, row in enumerate(rows, start=1):
        if row.get("status") != "ok":
            raise ValueError(
                f"{path}:{line_no}: resume requires status='ok'"
            )
    return rows


def load_existing_keys(path: Path) -> set[tuple[str, type[Any], str | int]]:
    return {record_key(row["split"], row["id"]) for row in load_existing_results(path)}


def normalize_binary_label(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    raise TypeError(f"dataset label must be bool or 0/1, got {value!r}")


def select_dataset_indices(dataset: Any, config: RuntimeConfig) -> tuple[int, ...]:
    mode = config.selection_mode
    if mode == "all":
        return tuple(range(len(dataset)))
    if mode == "range":
        if config.offset >= len(dataset):
            raise ValueError(
                f"offset {config.offset} is outside split with {len(dataset)} rows"
            )
        stop = (
            len(dataset)
            if config.limit is None
            else min(len(dataset), config.offset + config.limit)
        )
        return tuple(range(config.offset, stop))
    if mode == "explicit_indices":
        outside = tuple(index for index in config.selection_indices if index >= len(dataset))
        if outside:
            raise ValueError(
                "explicit selection contains indices outside the split: "
                f"first={outside[0]}, split_rows={len(dataset)}"
            )
        return config.selection_indices

    if mode == "cohort":
        indices = config.selection_indices
        ids = config.selection_ids
        if config.cohort_count != len(indices) or len(ids) != len(indices):
            raise ValueError("cohort selection cardinality changed after resolution")
        outside = tuple(index for index in indices if index >= len(dataset))
        if outside:
            raise ValueError(
                "cohort contains indices outside the split: "
                f"first={outside[0]}, split_rows={len(dataset)}"
            )
        id_column = config.task.dataset.id_column
        for position, (dataset_index, expected_id) in enumerate(
            zip(indices, ids, strict=True)
        ):
            actual_id = dataset[dataset_index][id_column]
            if type(actual_id) is not type(expected_id) or actual_id != expected_id:
                raise ValueError(
                    "cohort dataset identity mismatch: "
                    f"position={position}, dataset_index={dataset_index}, "
                    f"expected_id={expected_id!r}, actual_id={actual_id!r}"
                )
        return indices

    if mode != "stratified_binary":
        raise ValueError(f"unsupported dataset selection mode: {mode!r}")

    label_column = config.task.dataset.label_column
    positive: list[int] = []
    negative: list[int] = []
    for index, value in enumerate(dataset[label_column]):
        (positive if normalize_binary_label(value) else negative).append(index)
    if len(positive) < config.positive_count:
        raise ValueError(
            f"requested {config.positive_count} positive rows, available={len(positive)}"
        )
    if len(negative) < config.negative_count:
        raise ValueError(
            f"requested {config.negative_count} negative rows, available={len(negative)}"
        )
    rng = random.Random(config.selection_seed)
    rng.shuffle(positive)
    rng.shuffle(negative)
    selected = positive[: config.positive_count] + negative[: config.negative_count]
    rng.shuffle(selected)
    return tuple(selected)


def index_sequence_sha256(indices: tuple[int, ...]) -> str:
    encoded = json.dumps(indices, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_model_manifest(
    config: RuntimeConfig, logger: logging.Logger
) -> dict[str, Any]:
    manifest_path = config.model_manifest_path.resolve()
    model_path = config.model_path.resolve()
    tokenizer_path = config.tokenizer_path.resolve()
    model_root = config.model_root.resolve()
    if config.model_verification != "trusted_local_path":
        raise ValueError(
            "the online runner supports only trusted_local_path model verification"
        )
    if not model_root.is_dir():
        raise NotADirectoryError(f"trusted model root not found: {model_root}")
    for candidate, location in (
        (model_path, "model"),
        (tokenizer_path, "tokenizer"),
    ):
        try:
            candidate.relative_to(model_root)
        except ValueError as exc:
            raise ValueError(
                f"resolved {location} path is outside the trusted model root: "
                f"{candidate}"
            ) from exc
    if not model_path.is_dir():
        raise NotADirectoryError(f"model directory not found: {model_path}")
    if not tokenizer_path.is_dir():
        raise NotADirectoryError(f"tokenizer directory not found: {tokenizer_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"model manifest not found: {manifest_path}")
    actual_manifest_sha256 = file_sha256(manifest_path)
    if actual_manifest_sha256 != config.model_manifest_sha256:
        raise ValueError(
            "model manifest SHA-256 mismatch: "
            f"expected={config.model_manifest_sha256}, "
            f"actual={actual_manifest_sha256}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError("model manifest must be a JSON object")
    if manifest.get("schema_version") != "diagvul.model-manifest.v1":
        raise ValueError("unsupported model manifest schema")
    if not isinstance(manifest.get("model_id"), str) or not manifest["model_id"]:
        raise ValueError("model manifest model_id must be a non-empty string")
    if not isinstance(manifest.get("source"), str) or not manifest["source"]:
        raise ValueError("model manifest source must be a non-empty string")
    source_revisions = manifest.get("source_revisions")
    if not isinstance(source_revisions, dict) or not source_revisions:
        raise ValueError("model manifest source_revisions must be a non-empty object")
    revision_values = {
        value for value in source_revisions.values() if isinstance(value, str) and value
    }
    if config.model_revision not in revision_values:
        raise ValueError(
            "configured model revision is not recorded in model manifest: "
            f"{config.model_revision}"
        )
    if config.tokenizer_revision not in revision_values:
        raise ValueError(
            "configured tokenizer revision is not recorded in model manifest: "
            f"{config.tokenizer_revision}"
        )
    if tokenizer_path != model_path:
        raise ValueError(
            "tokenizer_path must equal model_path until a separately hashed tokenizer "
            "manifest is supported"
        )
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("model manifest files must be a non-empty array")

    seen_paths: set[str] = set()
    cheap_hashed_files: list[str] = []
    trusted_weight_files: list[str] = []
    externally_linked_hashed_files: list[str] = []
    for position, item in enumerate(files):
        location = f"model manifest files[{position}]"
        if not isinstance(item, dict) or set(item) != {"path", "size", "sha256"}:
            raise ValueError(f"{location} must contain exactly path/size/sha256")
        relative = item["path"]
        expected_size = item["size"]
        expected_sha256 = item["sha256"]
        if not isinstance(relative, str) or not relative:
            raise ValueError(f"{location}.path must be a non-empty string")
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"{location}.path must stay inside the model directory")
        if relative in seen_paths:
            raise ValueError(f"duplicate model manifest path: {relative}")
        seen_paths.add(relative)
        if (
            isinstance(expected_size, bool)
            or not isinstance(expected_size, int)
            or expected_size < 0
        ):
            raise ValueError(f"{location}.size must be a non-negative integer")
        if (
            not isinstance(expected_sha256, str)
            or len(expected_sha256) != 64
            or any(character not in "0123456789abcdef" for character in expected_sha256)
        ):
            raise ValueError(f"{location}.sha256 must be lowercase SHA-256")
        lexical_path = model_path / relative_path
        file_path = lexical_path.resolve()
        try:
            file_path.relative_to(model_path)
            resolves_outside = False
        except ValueError:
            resolves_outside = True
        if resolves_outside and not lexical_path.is_symlink():
            raise ValueError(
                "only an explicitly manifested symbolic link may resolve outside "
                f"the derived model view: {relative}"
            )
        if not file_path.is_file():
            raise FileNotFoundError(f"manifested model file not found: {file_path}")
        if not os.access(file_path, os.R_OK):
            raise PermissionError(f"manifested model file is not readable: {file_path}")
        actual_size = file_path.stat().st_size
        if actual_size != expected_size:
            raise ValueError(
                f"model file size mismatch for {relative}: "
                f"expected={expected_size}, actual={actual_size}"
            )
        if resolves_outside:
            actual_sha256 = file_sha256(file_path)
            if actual_sha256 != expected_sha256:
                raise ValueError(
                    f"externally linked model file SHA-256 mismatch for {relative}: "
                    f"expected={expected_sha256}, actual={actual_sha256}"
                )
            externally_linked_hashed_files.append(relative)
            if file_path.suffix == ".safetensors":
                trusted_weight_files.append(relative)
            else:
                cheap_hashed_files.append(relative)
            continue
        if file_path.suffix == ".safetensors":
            trusted_weight_files.append(relative)
            continue
        actual_sha256 = file_sha256(file_path)
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"model file SHA-256 mismatch for {relative}: "
                f"expected={expected_sha256}, actual={actual_sha256}"
            )
        cheap_hashed_files.append(relative)
    required_files = {"config.json", "tokenizer_config.json"}
    missing_required = sorted(required_files - seen_paths)
    if missing_required:
        raise ValueError(
            f"model manifest is missing required runtime files: {missing_required}"
        )
    if not any(
        name in seen_paths for name in ("tokenizer.json", "tekken.json", "vocab.json")
    ):
        raise ValueError("model manifest has no supported tokenizer vocabulary asset")
    if not trusted_weight_files:
        raise ValueError("model manifest has no trusted safetensors weight files")
    logger.info(
        "event=model_manifest_validated mode=trusted_local_path "
        "cheap_hashed_files=%s trusted_weight_files=%s "
        "externally_linked_hashed_files=%s external_links_hashed=true",
        len(cheap_hashed_files),
        len(trusted_weight_files),
        len(externally_linked_hashed_files),
    )
    return manifest


def _nearest_rank(values: list[int], percentile: float) -> int:
    if not values:
        raise ValueError("cannot compute a percentile from no values")
    if not 0.0 <= percentile <= 1.0:
        raise ValueError("percentile must be in [0, 1]")
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return ordered[rank - 1]


def preflight_selected_rows(
    dataset: Any,
    config: RuntimeConfig,
    selected_indices: tuple[int, ...],
    prompts: PromptTemplates,
    tokenizer: Any,
    logger: logging.Logger,
    recovery_policy: RecoveryPolicy | None = None,
) -> tuple[dict[int, int], dict[str, Any]]:
    policy = (
        NoRecoveryPolicy(config.task.generation.max_tokens)
        if recovery_policy is None
        else recovery_policy
    )
    prompt_token_counts: dict[int, int] = {}
    lengths: list[int] = []
    required_context_lengths: list[int] = []
    empty_code_ids: list[Any] = []
    template_failures: list[dict[str, Any]] = []
    over_limit: list[dict[str, Any]] = []
    seen_ids: set[tuple[type[Any], str | int]] = set()
    spec = config.task.dataset
    maximum_prompt_tokens = config.max_model_len - config.task.generation.max_tokens
    if maximum_prompt_tokens < 1:
        raise ValueError("max_model_len leaves no room for the required output token")

    logger.info(
        "event=preflight_started selected=%s max_model_len=%s reserved_output_tokens=%s",
        len(selected_indices),
        config.max_model_len,
        config.task.generation.max_tokens,
    )
    for position, dataset_index in enumerate(selected_indices, start=1):
        source_row = dataset[dataset_index]
        sample_id = source_row[spec.id_column]
        if isinstance(sample_id, bool) or not isinstance(sample_id, (str, int)):
            raise TypeError(
                f"dataset id at index {dataset_index} must be a string or integer"
            )
        if isinstance(sample_id, str) and not sample_id:
            raise ValueError(f"dataset id at index {dataset_index} must not be empty")
        typed_id = (type(sample_id), sample_id)
        if typed_id in seen_ids:
            raise ValueError(
                f"selected dataset rows contain duplicate typed id {sample_id!r}"
            )
        seen_ids.add(typed_id)
        source_id = source_row[spec.source_id_column]
        if not isinstance(source_id, str) or not source_id:
            raise TypeError(
                f"dataset source_id at index {dataset_index} must be a non-empty string"
            )
        normalize_binary_label(source_row[spec.label_column])
        if "split" in source_row and source_row["split"] != config.split:
            raise ValueError(
                f"dataset split at index {dataset_index} differs from "
                f"configured split {config.split!r}"
            )
        code = source_row[spec.code_column]
        if not isinstance(code, str) or not code.strip():
            empty_code_ids.append(sample_id)
            continue
        try:
            messages = build_messages(
                code,
                prompts,
                add_line_numbers=config.task.prompt.add_line_numbers,
            )
            token_ids = apply_chat_template_ids(
                tokenizer,
                messages,
                add_generation_prompt=True,
                chat_template_kwargs=config.chat_template_kwargs,
            )
        except Exception as exc:
            template_failures.append(
                {
                    "id": sample_id,
                    "dataset_index": dataset_index,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        prompt_tokens = len(token_ids)
        prompt_token_counts[dataset_index] = prompt_tokens
        lengths.append(prompt_tokens)
        required_context_tokens = policy.preflight_required_context_tokens(
            initial_messages=messages,
            initial_prompt_tokens=prompt_tokens,
            line_count=len(code.splitlines()),
        )
        required_context_lengths.append(required_context_tokens)
        if required_context_tokens > config.max_model_len:
            over_limit.append(
                {
                    "id": sample_id,
                    "dataset_index": dataset_index,
                    "prompt_tokens": prompt_tokens,
                    "required_context_tokens": required_context_tokens,
                    "max_model_len": config.max_model_len,
                }
            )
        if position % 1000 == 0 or position == len(selected_indices):
            logger.info(
                "event=preflight_progress completed=%s total=%s empty=%s "
                "template_failures=%s over_limit=%s",
                position,
                len(selected_indices),
                len(empty_code_ids),
                len(template_failures),
                len(over_limit),
            )

    summary = {
        "schema_version": "diagvul.inference-token-preflight.v1",
        "selected_rows": len(selected_indices),
        "successfully_tokenized_rows": len(lengths),
        "max_model_len": config.max_model_len,
        "reserved_output_tokens": config.task.generation.max_tokens,
        "maximum_allowed_prompt_tokens": maximum_prompt_tokens,
        "percentile_method": "nearest_rank",
        "prompt_tokens": (
            None
            if not lengths
            else {
                "p50": _nearest_rank(lengths, 0.50),
                "p90": _nearest_rank(lengths, 0.90),
                "p95": _nearest_rank(lengths, 0.95),
                "p99": _nearest_rank(lengths, 0.99),
                "max": max(lengths),
            }
        ),
        "empty_code_count": len(empty_code_ids),
        "empty_code_ids_first_20": empty_code_ids[:20],
        "template_failure_count": len(template_failures),
        "template_failures_first_20": template_failures[:20],
        "over_limit_count": len(over_limit),
        "over_limit_first_20": over_limit[:20],
        "status": (
            "ok"
            if not empty_code_ids and not template_failures and not over_limit
            else "failed"
        ),
    }
    if policy.max_corrections:
        summary["recovery"] = {
            "max_protocol_corrections": policy.max_corrections,
            "required_context_tokens": (
                None
                if not required_context_lengths
                else {
                    "p50": _nearest_rank(required_context_lengths, 0.50),
                    "p90": _nearest_rank(required_context_lengths, 0.90),
                    "p95": _nearest_rank(required_context_lengths, 0.95),
                    "p99": _nearest_rank(required_context_lengths, 0.99),
                    "max": max(required_context_lengths),
                }
            ),
        }

    logger.info(
        "event=preflight_finished summary=%s",
        json.dumps(summary, ensure_ascii=False, sort_keys=True),
    )
    if summary["status"] != "ok":
        raise ValueError(
            "tokenizer preflight failed before inference: "
            f"empty={len(empty_code_ids)}, "
            f"template_failures={len(template_failures)}, "
            f"over_limit={len(over_limit)}"
        )
    if len(prompt_token_counts) != len(selected_indices):
        raise RuntimeError("preflight token count cardinality mismatch")
    return prompt_token_counts, summary


def cached_preflight_selected_rows(
    dataset: Any,
    config: RuntimeConfig,
    selected_indices: tuple[int, ...],
    prompts: PromptTemplates,
    tokenizer: Any,
    logger: logging.Logger,
    recovery_policy: RecoveryPolicy | None = None,
    *,
    model_manifest_sha256: str,
    effective_chat_protocol_sha256: str,
    rebuild: bool,
) -> tuple[dict[int, int], dict[str, Any]]:
    """Load or create a fail-fast prompt-token preflight cache.

    The cache is an execution optimization only: the returned preflight payload
    remains byte-for-byte compatible with the uncached calculation.
    """

    policy = (
        NoRecoveryPolicy(config.task.generation.max_tokens)
        if recovery_policy is None
        else recovery_policy
    )
    cache_inputs = {
        "schema_version": "diagvul.token-preflight-cache-key.v1",
        "dataset_fingerprint": config.expected_dataset_fingerprint,
        "split": config.split,
        "selected_indices_sha256": index_sequence_sha256(selected_indices),
        "system_prompt_sha256": prompts.system_sha256,
        "user_prompt_sha256": prompts.user_sha256,
        "tokenizer_revision": config.tokenizer_revision,
        "model_manifest_sha256": model_manifest_sha256,
        "effective_chat_protocol_sha256": effective_chat_protocol_sha256,
        "recovery": policy.cache_identity,
        "chat_template_kwargs": config.chat_template_kwargs,
        "add_line_numbers": config.task.prompt.add_line_numbers,
        "thinking_enabled": config.thinking_enabled,
        "max_model_len": config.max_model_len,
        "reserved_output_tokens": config.task.generation.max_tokens,
    }
    cache_key = canonical_json_sha256(cache_inputs)
    cache_path = (
        config.tmp_root / "infer" / "token-preflight-cache" / f"{cache_key}.json"
    )

    def load_cache() -> tuple[dict[int, int], dict[str, Any]]:
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                "prompt-token preflight cache is unreadable or corrupt; "
                f"explicitly rebuild it: {cache_path}"
            ) from exc
        if not isinstance(payload, dict) or set(payload) != {
            "schema_version",
            "cache_key",
            "inputs",
            "prompt_token_counts",
            "preflight",
        }:
            raise ValueError(
                "prompt-token preflight cache has an invalid schema; "
                f"explicitly rebuild it: {cache_path}"
            )
        if (
            payload["schema_version"] != "diagvul.token-preflight-cache.v1"
            or payload["cache_key"] != cache_key
            or payload["inputs"] != cache_inputs
        ):
            raise ValueError(
                "prompt-token preflight cache identity mismatch; "
                f"explicitly rebuild it: {cache_path}"
            )
        raw_counts = payload["prompt_token_counts"]
        if (
            not isinstance(raw_counts, list)
            or len(raw_counts) != len(selected_indices)
            or any(
                not isinstance(item, list)
                or len(item) != 2
                or isinstance(item[0], bool)
                or not isinstance(item[0], int)
                or isinstance(item[1], bool)
                or not isinstance(item[1], int)
                or item[1] < 0
                for item in raw_counts
            )
        ):
            raise ValueError(
                "prompt-token preflight cache counts are invalid; "
                f"explicitly rebuild it: {cache_path}"
            )
        counts = {index: count for index, count in raw_counts}
        if tuple(counts) != selected_indices or len(counts) != len(raw_counts):
            raise ValueError(
                "prompt-token preflight cache selection is invalid; "
                f"explicitly rebuild it: {cache_path}"
            )
        preflight = payload["preflight"]
        if not isinstance(preflight, dict) or preflight.get("status") != "ok":
            raise ValueError(
                "prompt-token preflight cache summary is invalid; "
                f"explicitly rebuild it: {cache_path}"
            )
        logger.info("event=preflight_cache_hit path=%s key=%s", cache_path, cache_key)
        return counts, preflight

    if cache_path.exists() and not rebuild:
        return load_cache()

    counts, preflight = preflight_selected_rows(
        dataset,
        config,
        selected_indices,
        prompts,
        tokenizer,
        logger,
        policy,
    )
    payload = {
        "schema_version": "diagvul.token-preflight-cache.v1",
        "cache_key": cache_key,
        "inputs": cache_inputs,
        "prompt_token_counts": [
            [index, counts[index]] for index in selected_indices
        ],
        "preflight": preflight,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=cache_path.parent, delete=False
    ) as handle:
        handle.write(serialized)
        handle.flush()
        os.fsync(handle.fileno())
        temporary_path = Path(handle.name)
    os.replace(temporary_path, cache_path)
    logger.info(
        "event=preflight_cache_written path=%s key=%s rebuilt=%s",
        cache_path,
        cache_key,
        rebuild,
    )
    return counts, preflight


def selected_rows(
    dataset: Any,
    config: RuntimeConfig,
    indices: tuple[int, ...],
    *,
    existing_keys: set[tuple[str, type[Any], str | int]],
    prompt_token_counts: Mapping[int, int],
    effective_chat_protocol_sha256: str,
    official_chat_template_sha256: str | None,
    label_token_ids: Mapping[str, tuple[int, ...]],
    label_token_texts: Mapping[str, str],
    class_first_token_ids: Mapping[str, tuple[int, ...]],
    first_token_text_by_id: Mapping[int, str],
    candidate_tokenization_sha256: str,
    model_manifest_canonical_sha256: str,
    server_environment: ServerEnvironment,
    client_environment: ClientEnvironment,
    server_tokenization_canary_sha256: str,
) -> Iterable[dict[str, Any]]:
    spec = config.task.dataset
    for selection_position, index in enumerate(indices):
        source_row = dataset[index]
        sample_id = source_row[spec.id_column]
        key = record_key(config.split, sample_id)
        if key in existing_keys:
            continue
        row = {
            "id": sample_id,
            "source_id": source_row[spec.source_id_column],
            "split": config.split,
            "dataset_index": index,
            "selection_position": selection_position,
            "dataset_label": normalize_binary_label(source_row[spec.label_column]),
            "expected_prompt_tokens": prompt_token_counts[index],
            "effective_chat_protocol_sha256": effective_chat_protocol_sha256,
            "candidate_token_ids": {
                class_name: list(label_token_ids[class_name])
                for class_name in config.task.classes.values
            },
            "candidate_decoded_continuations": dict(label_token_texts),
            "candidate_first_token_ids": {
                class_name: list(token_ids)
                for class_name, token_ids in class_first_token_ids.items()
            },
            "candidate_first_token_decoded_tokens": {
                str(token_id): first_token_text_by_id[token_id]
                for token_id in sorted(first_token_text_by_id)
            },
            "candidate_tokenization_sha256": candidate_tokenization_sha256,
            "model_manifest_canonical_sha256": model_manifest_canonical_sha256,
            "server_environment_sha256": server_environment.sha256,
            "server_environment_canonical_sha256": (
                server_environment.canonical_sha256
            ),
            "client_environment_canonical_sha256": (
                client_environment.canonical_sha256
            ),
            "server_tokenization_canary_sha256": (server_tokenization_canary_sha256),
            "hf_overrides_sha256": canonical_json_sha256(config.hf_overrides),
            "code": source_row[spec.code_column],
        }
        if official_chat_template_sha256 is not None:
            row["chat_template_sha256"] = official_chat_template_sha256
        yield row


def validate_binary_resume_prefix(
    existing_rows: tuple[dict[str, Any], ...],
    *,
    dataset: Any,
    config: RuntimeConfig,
    selected_indices: tuple[int, ...],
    prompts: PromptTemplates,
    prompt_token_counts: Mapping[int, int],
    effective_chat_protocol_sha256: str,
    official_chat_template_sha256: str | None,
    label_token_ids: Mapping[str, tuple[int, ...]],
    label_token_texts: Mapping[str, str],
    valid_tokenizations: Mapping[str, tuple[tuple[int, ...], ...]],
    class_first_token_ids: Mapping[str, tuple[int, ...]],
    first_token_text_by_id: Mapping[int, str],
    candidate_tokenization_sha256: str,
    model_manifest_canonical_sha256: str,
    server_environment: ServerEnvironment,
    client_environment: ClientEnvironment,
    server_tokenization_canary_sha256: str,
    allowed_environment_bindings: frozenset[tuple[str, str, str, str]] | None,
) -> set[tuple[str, type[Any], str | int]]:
    """Validate that existing semantic rows are an exact immutable prefix."""

    if len(existing_rows) > len(selected_indices):
        raise ValueError(
            "resume output contains more rows than the configured selection"
        )
    if allowed_environment_bindings is None:
        allowed_environment_bindings = frozenset(
            {
                (
                    server_environment.sha256,
                    server_environment.canonical_sha256,
                    client_environment.canonical_sha256,
                    server_tokenization_canary_sha256,
                )
            }
        )
    if not allowed_environment_bindings:
        raise ValueError("resume metadata contains no environment bindings")

    classes = config.task.classes.values
    labels_by_class = configured_output_labels(config.task)
    expected_classes = config.task.classes.mapping
    expected_output_labels = {
        "positive": config.task.output_labels.positive,
        "negative": config.task.output_labels.negative,
    }
    expected_candidate_tokens = {
        class_name: list(label_token_ids[class_name]) for class_name in classes
    }
    expected_first_tokens = {
        class_name: list(class_first_token_ids[class_name])
        for class_name in classes
    }
    expected_first_text = {
        str(token_id): first_token_text_by_id[token_id]
        for token_id in sorted(first_token_text_by_id)
    }
    spec = config.task.dataset
    keys: set[tuple[str, type[Any], str | int]] = set()
    system_fingerprints: set[str] = set()
    for position, row in enumerate(existing_rows):
        location = f"resume row {position + 1}"
        dataset_index = selected_indices[position]
        source_row = dataset[dataset_index]
        messages = build_messages(
            source_row[spec.code_column],
            prompts,
            add_line_numbers=config.task.prompt.add_line_numbers,
        )
        exact_fields: dict[str, Any] = {
            "schema_version": BINARY_PREDICTION_SCHEMA_VERSION,
            "experiment_version": config.experiment_version,
            "run_id": config.run_id,
            "id": source_row[spec.id_column],
            "source_id": source_row[spec.source_id_column],
            "split": config.split,
            "dataset_index": dataset_index,
            "selection_position": position,
            "dataset_label": normalize_binary_label(source_row[spec.label_column]),
            "status": "ok",
            "classes": expected_classes,
            "output_labels": expected_output_labels,
            "threshold": config.task.classes.threshold,
            "prompt_sha256": prompt_sha256(messages),
            "effective_chat_protocol_sha256": effective_chat_protocol_sha256,
            "candidate_token_ids": expected_candidate_tokens,
            "candidate_decoded_continuations": dict(label_token_texts),
            "candidate_first_token_ids": expected_first_tokens,
            "candidate_first_token_decoded_tokens": expected_first_text,
            "candidate_tokenization_sha256": candidate_tokenization_sha256,
            "expected_prompt_tokens": prompt_token_counts[dataset_index],
            "prompt_tokens": prompt_token_counts[dataset_index],
            "model_id": config.served_model_name,
            "model_revision": config.model_revision,
            "tokenizer_revision": config.tokenizer_revision,
            "model_manifest_sha256": config.model_manifest_sha256,
            "model_manifest_canonical_sha256": model_manifest_canonical_sha256,
            "hf_overrides_sha256": canonical_json_sha256(config.hf_overrides),
            "response_model": config.served_model_name,
            "requested_data_parallel_rank": (
                dataset_index % config.data_parallel_size
            ),
            "engine_id": f"dp_rank_{dataset_index % config.data_parallel_size}",
        }
        if official_chat_template_sha256 is not None:
            exact_fields["chat_template_sha256"] = official_chat_template_sha256
        elif "chat_template_sha256" in row:
            raise ValueError(
                f"{location}: backend-native protocol must not claim a "
                "chat_template_sha256"
            )
        for field_name, expected in exact_fields.items():
            actual = row.get(field_name)
            if type(actual) is not type(expected) or actual != expected:
                raise ValueError(
                    f"{location}: {field_name} mismatch: "
                    f"expected={expected!r}, actual={actual!r}"
                )

        environment_binding = (
            row.get("server_environment_sha256"),
            row.get("server_environment_canonical_sha256"),
            row.get("client_environment_canonical_sha256"),
            row.get("server_tokenization_canary_sha256"),
        )
        if environment_binding not in allowed_environment_bindings:
            raise ValueError(
                f"{location}: environment binding is not declared by run metadata"
            )

        generated_class = row.get("generated_class")
        scored_class = row.get("scored_class")
        if generated_class not in classes or scored_class not in classes:
            raise ValueError(f"{location}: generated/scored class is invalid")
        generated_label = labels_by_class[generated_class]
        scored_label = labels_by_class[scored_class]
        class_fields = {
            "generated_label": generated_label,
            "scored_label": scored_label,
            "generated_scored_class_agreement": (
                generated_class == scored_class
            ),
            "raw_generated_text": generated_label,
        }
        for field_name, expected in class_fields.items():
            if row.get(field_name) != expected:
                raise ValueError(f"{location}: {field_name} is inconsistent")

        numeric: dict[str, float] = {}
        for field_name in (
            "logp_positive",
            "logp_negative",
            "log_odds_vulnerable",
            "probability_vulnerable",
        ):
            value = row.get(field_name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{location}: {field_name} must be numeric")
            numeric[field_name] = float(value)
            if not math.isfinite(numeric[field_name]):
                raise ValueError(f"{location}: {field_name} must be finite")
        expected_log_odds = numeric["logp_positive"] - numeric["logp_negative"]
        if not math.isclose(
            numeric["log_odds_vulnerable"],
            expected_log_odds,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError(f"{location}: log odds are inconsistent")
        if not math.isclose(
            numeric["probability_vulnerable"],
            stable_sigmoid(expected_log_odds),
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError(f"{location}: vulnerable probability is inconsistent")
        expected_scored_class = classes[0] if expected_log_odds >= 0.0 else classes[1]
        if scored_class != expected_scored_class:
            raise ValueError(f"{location}: scored_class disagrees with log odds")

        label_ids = row.get("generated_label_token_ids")
        raw_token_ids = row.get("generated_token_ids")
        if (
            not isinstance(label_ids, list)
            or tuple(label_ids) not in valid_tokenizations[generated_class]
            or not isinstance(raw_token_ids, list)
            or any(
                isinstance(token_id, bool) or not isinstance(token_id, int)
                for token_id in raw_token_ids
            )
        ):
            raise ValueError(f"{location}: generated token evidence is invalid")
        completion_tokens = row.get("completion_tokens")
        label_position = row.get("final_label_token_position", 0)
        if (
            isinstance(label_position, bool)
            or not isinstance(label_position, int)
            or label_position < 0
            or completion_tokens != label_position + len(raw_token_ids)
            or row.get("total_tokens")
            != prompt_token_counts[dataset_index] + completion_tokens
        ):
            raise ValueError(f"{location}: token usage evidence is inconsistent")

        fingerprint = row.get("system_fingerprint")
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError(f"{location}: system_fingerprint must be non-empty")
        system_fingerprints.add(fingerprint)
        if len(system_fingerprints) > 1:
            raise ValueError("resume rows contain multiple system fingerprints")
        key = record_key(config.split, source_row[spec.id_column])
        if key in keys:
            raise ValueError(f"{location}: duplicate result key")
        keys.add(key)
    return keys


def metadata_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.name}.meta.json")


def preflight_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.name}.preflight.json")


def model_io_sample_path(output_path: Path) -> Path:
    """Return the single model-input/output sample artifact for a run."""

    return output_path.parent / "sample_io.json"


def failure_audit_path(output_path: Path) -> Path:
    """Return the append-only audit log for incomplete infrastructure attempts."""

    return output_path.parent / "failures.jsonl"


def standalone_preflight_path(output_path: Path) -> Path:
    """Return the immutable token summary written by ``--preflight-only``."""

    return output_path.parent / "preflight-only.json"


def standalone_preflight_metadata_path(output_path: Path) -> Path:
    """Return metadata dedicated to ``--preflight-only`` execution."""

    return output_path.parent / "preflight-only.meta.json"


def standalone_preflight_log_path(client_log_path: Path) -> Path:
    """Keep a standalone preflight log separate from the formal client log."""

    return client_log_path.parent / "preflight-only.log"


def write_or_validate_json(
    path: Path, payload: dict[str, Any], *, resume: bool
) -> None:
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != payload:
            raise ValueError(f"resume artifact mismatch: {path}")
        if not resume:
            raise FileExistsError(f"artifact already exists: {path}; use --resume")
        return
    if resume:
        raise FileNotFoundError(f"resume artifact is missing: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_or_validate_metadata(
    path: Path, metadata: dict[str, Any], *, resume: bool
) -> dict[str, Any]:
    if not path.exists() or not resume:
        write_or_validate_json(path, metadata, resume=resume)
        return metadata

    existing = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(existing, dict):
        raise ValueError(f"resume metadata must be a JSON object: {path}")
    if metadata.get("artifact_mode") != "formal_inference":
        if existing != metadata:
            raise ValueError(f"resume artifact mismatch: {path}")
        return existing

    def invariant_payload(payload: dict[str, Any]) -> dict[str, Any]:
        frozen = deepcopy(payload)
        frozen.pop("server_environment", None)
        frozen.pop("client_environment", None)
        frozen.pop("resume_environments", None)
        tokenizer = frozen.get("tokenizer")
        if isinstance(tokenizer, dict):
            tokenizer.pop("server_tokenization_canary", None)
        return frozen

    if invariant_payload(existing) != invariant_payload(metadata):
        raise ValueError(
            "resume metadata scientific/execution contract mismatch: " f"{path}"
        )
    if existing.get("tokenizer", {}).get("server_tokenization_canary") != metadata.get(
        "tokenizer", {}
    ).get("server_tokenization_canary"):
        raise ValueError("resume server tokenization canary changed")

    current_session = {
        "server_environment": metadata["server_environment"],
        "client_environment": metadata["client_environment"],
        "server_tokenization_canary": metadata["tokenizer"][
            "server_tokenization_canary"
        ],
    }
    sessions = existing.get("resume_environments", [])
    if not isinstance(sessions, list) or any(
        not isinstance(session, dict) for session in sessions
    ):
        raise ValueError("metadata.resume_environments must be an array of objects")
    declared = [
        {
            "server_environment": existing["server_environment"],
            "client_environment": existing["client_environment"],
            "server_tokenization_canary": existing["tokenizer"][
                "server_tokenization_canary"
            ],
        },
        *sessions,
    ]
    if current_session in declared:
        return existing

    updated = deepcopy(existing)
    updated.setdefault("resume_environments", []).append(current_session)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(updated, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return updated


def metadata_environment_bindings(
    metadata: Mapping[str, Any],
) -> frozenset[tuple[str, str, str, str]]:
    initial = {
        "server_environment": metadata.get("server_environment"),
        "client_environment": metadata.get("client_environment"),
        "server_tokenization_canary": (
            metadata.get("tokenizer", {}).get("server_tokenization_canary")
            if isinstance(metadata.get("tokenizer"), dict)
            else None
        ),
    }
    raw_sessions = metadata.get("resume_environments", [])
    if not isinstance(raw_sessions, list) or any(
        not isinstance(session, dict) for session in raw_sessions
    ):
        raise ValueError("metadata.resume_environments must be an array of objects")
    bindings: set[tuple[str, str, str, str]] = set()
    for position, session in enumerate((initial, *raw_sessions)):
        server = session.get("server_environment")
        client = session.get("client_environment")
        canary = session.get("server_tokenization_canary")
        if (
            not isinstance(server, dict)
            or not isinstance(client, dict)
            or not isinstance(canary, dict)
        ):
            raise ValueError(f"environment session {position} is incomplete")
        binding = (
            server.get("sha256"),
            server.get("manifest_canonical_sha256"),
            client.get("manifest_canonical_sha256"),
            canary.get("token_ids_sha256"),
        )
        if any(
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in binding
        ):
            raise ValueError(
                f"environment session {position} contains an invalid SHA-256 binding"
            )
        bindings.add(cast(tuple[str, str, str, str], binding))
    return frozenset(bindings)


def configure_logger(path: Path, *, resume: bool) -> logging.Logger:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not resume:
        raise FileExistsError(f"client log already exists: {path}; use --resume")
    if resume and not path.is_file():
        raise FileNotFoundError(f"resume client log is missing: {path}")

    logger = logging.getLogger("diagvul.infer")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for existing_handler in logger.handlers:
        existing_handler.close()
    logger.handlers.clear()
    formatter = logging.Formatter(
        fmt="%(asctime)sZ %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    formatter.converter = time.gmtime
    file_handler = logging.FileHandler(
        path, mode="a" if resume else "x", encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(_ConsoleVisibilityFilter())
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


async def wait_for_endpoint(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    expected_vllm_version: str,
) -> None:
    health = await client.get(f"{base_url}/health")
    health.raise_for_status()
    models_response = await client.get(f"{base_url}/v1/models")
    models_response.raise_for_status()
    payload = models_response.json()
    model_ids: set[str] = set()
    for item in payload.get("data", []):
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        if isinstance(model_id, str):
            model_ids.add(model_id)
    if model not in model_ids:
        raise ValueError(
            f"served model {model!r} not found; available={sorted(model_ids)}"
        )
    version_response = await client.get(f"{base_url}/version")
    version_response.raise_for_status()
    version_payload = version_response.json()
    actual_version = (
        version_payload.get("version") if isinstance(version_payload, dict) else None
    )
    expected_api_version = expected_vllm_version.partition("+")[0]
    if actual_version != expected_api_version:
        raise ValueError(
            "served vLLM version mismatch: "
            f"expected_api_version={expected_api_version!r}, "
            f"installed_distribution={expected_vllm_version!r}, "
            f"actual={actual_version!r}"
        )


async def validate_server_tokenization_canary(
    client: httpx.AsyncClient,
    *,
    config: RuntimeConfig,
    messages: list[dict[str, str]],
    expected_token_ids: tuple[int, ...],
    dataset_index: int,
) -> dict[str, Any]:
    response = await client.post(
        f"{config.base_url}/tokenize",
        json={
            "model": config.served_model_name,
            "messages": messages,
            "add_generation_prompt": True,
            "add_special_tokens": False,
            "return_token_strs": False,
            "chat_template_kwargs": config.chat_template_kwargs,
        },
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("server /tokenize response must be an object")
    raw_tokens = payload.get("tokens")
    if not isinstance(raw_tokens, list) or any(
        isinstance(token, bool) or not isinstance(token, int) for token in raw_tokens
    ):
        raise ValueError("server /tokenize response tokens must be an integer array")
    server_token_ids = tuple(raw_tokens)
    if server_token_ids != expected_token_ids:
        mismatch_index = next(
            (
                index
                for index, (local, server) in enumerate(
                    zip(expected_token_ids, server_token_ids)
                )
                if local != server
            ),
            min(len(expected_token_ids), len(server_token_ids)),
        )
        raise ValueError(
            "client/server tokenizer output mismatch for canary: "
            f"dataset_index={dataset_index}, first_mismatch={mismatch_index}, "
            f"client_count={len(expected_token_ids)}, "
            f"server_count={len(server_token_ids)}"
        )
    if payload.get("count") != len(expected_token_ids):
        raise ValueError("server /tokenize count is inconsistent with returned tokens")
    if payload.get("max_model_len") != config.max_model_len:
        raise ValueError(
            "server /tokenize max_model_len mismatch: "
            f"expected={config.max_model_len}, actual={payload.get('max_model_len')!r}"
        )
    token_ids_sha256 = canonical_json_sha256(list(expected_token_ids))
    return {
        "status": "passed",
        "dataset_index": dataset_index,
        "token_count": len(expected_token_ids),
        "token_ids_sha256": token_ids_sha256,
        "comparison": "exact_token_id_sequence",
        "endpoint": "/tokenize",
    }


def result_record(
    row: dict[str, Any],
    config: RuntimeConfig,
    messages: list[dict[str, str]],
    *,
    started: float,
    attempts: int,
    status: str,
    score: ParsedScore | None,
    request_id: str | None,
    response_header_request_id: str | None,
    data_parallel_rank: int,
    http_status: int | None,
    error: str | None,
) -> dict[str, Any]:
    """Build one self-describing semantic binary prediction row."""

    labels_by_class = configured_output_labels(config.task)
    generated_class = None if score is None else score.generated_class
    scored_class = None if score is None else score.scored_class
    generated_label = (
        None if generated_class is None else labels_by_class[generated_class]
    )
    scored_label = None if scored_class is None else labels_by_class[scored_class]
    usage = None if score is None else score.usage
    record: dict[str, Any] = {
        "schema_version": result_schema_version(config.task),
        "experiment_version": config.experiment_version,
        "run_id": config.run_id,
        "id": row["id"],
        "source_id": row["source_id"],
        "split": row["split"],
        "dataset_index": row["dataset_index"],
        "dataset_label": row["dataset_label"],
        "selection_position": row["selection_position"],
        "status": status,
        "classes": config.task.classes.mapping,
        "output_labels": {
            "positive": config.task.output_labels.positive,
            "negative": config.task.output_labels.negative,
        },
        "generated_class": generated_class,
        "scored_class": scored_class,
        "generated_label": generated_label,
        "scored_label": scored_label,
        "generated_scored_class_agreement": (
            None if score is None else score.generated_scored_class_agreement
        ),
        "raw_generated_text": (
            None if score is None else score.raw_generated_text
        ),
        "generated_token_ids": (
            None if score is None else list(score.generated_token_ids)
        ),
        "generated_label_token_ids": (
            None if score is None else list(score.generated_label_token_ids)
        ),
        "generated_terminal_token_ids": (
            None if score is None else list(score.generated_terminal_token_ids)
        ),
        "generated_token_texts": (
            None if score is None else list(score.generated_token_texts)
        ),
        "logp_positive": None if score is None else score.logp_positive,
        "logp_negative": None if score is None else score.logp_negative,
        "log_odds_vulnerable": None if score is None else score.delta,
        "probability_vulnerable": None if score is None else score.probability,
        "threshold": config.task.classes.threshold,
        "class_mass_logsumexp": (
            None if score is None else score.class_mass_logsumexp
        ),
        "first_token_logprobs": (
            None
            if score is None
            else [
                {
                    "class": class_name,
                    "token_id": token_id,
                    "decoded_token": decoded_token,
                    "logprob": logprob,
                }
                for (
                    class_name,
                    token_id,
                    decoded_token,
                    logprob,
                ) in score.first_token_logprobs
            ]
        ),
        "candidate_token_ids": row["candidate_token_ids"],
        "candidate_decoded_continuations": row[
            "candidate_decoded_continuations"
        ],
        "candidate_first_token_ids": row["candidate_first_token_ids"],
        "candidate_first_token_decoded_tokens": row[
            "candidate_first_token_decoded_tokens"
        ],
        "candidate_tokenization_sha256": row["candidate_tokenization_sha256"],
        "constraint_mode": (
            "structured_outputs_choice"
            if config.task.strategy_id == TERMINAL_BRANCH_CLASS_MASS_STRATEGY_ID
            else "allowed_token_ids"
        ),
        "scoring_method": (
            "terminal_branch_class_mass_raw_logprob"
            if config.task.strategy_id == TERMINAL_BRANCH_CLASS_MASS_STRATEGY_ID
            else "single_token_raw_logprob"
        ),
        "class_mass_aggregation": "logsumexp",
        "finish_reason": None if score is None else score.finish_reason,
        "prompt_sha256": prompt_sha256(messages),
        "effective_chat_protocol_sha256": row[
            "effective_chat_protocol_sha256"
        ],
        "expected_prompt_tokens": row["expected_prompt_tokens"],
        "prompt_tokens": None if usage is None else usage["prompt_tokens"],
        "completion_tokens": (
            None if usage is None else usage["completion_tokens"]
        ),
        "total_tokens": None if usage is None else usage["total_tokens"],
        "model_id": config.served_model_name,
        "model_revision": config.model_revision,
        "tokenizer_revision": config.tokenizer_revision,
        "model_manifest_sha256": config.model_manifest_sha256,
        "model_manifest_canonical_sha256": row[
            "model_manifest_canonical_sha256"
        ],
        "server_environment_sha256": row["server_environment_sha256"],
        "server_environment_canonical_sha256": row[
            "server_environment_canonical_sha256"
        ],
        "client_environment_canonical_sha256": row[
            "client_environment_canonical_sha256"
        ],
        "server_tokenization_canary_sha256": row[
            "server_tokenization_canary_sha256"
        ],
        "hf_overrides_sha256": row["hf_overrides_sha256"],
        "request_id": request_id,
        "response_id": None if score is None else score.response_id,
        "response_model": None if score is None else score.response_model,
        "system_fingerprint": (
            None if score is None else score.system_fingerprint
        ),
        "response_header_request_id": response_header_request_id,
        "engine_id": f"dp_rank_{data_parallel_rank}",
        "engine_id_source": "X-data-parallel-rank request header",
        "requested_data_parallel_rank": data_parallel_rank,
        "latency_seconds": time.perf_counter() - started,
        "attempts": attempts,
        "retry_count": max(attempts - 1, 0),
        "http_status": http_status,
        "error": error,
    }
    if "chat_template_sha256" in row:
        record["chat_template_sha256"] = row["chat_template_sha256"]
    if config.task.strategy_id == TERMINAL_BRANCH_CLASS_MASS_STRATEGY_ID:
        record.update(
            {
                "thinking_enabled": config.thinking_enabled,
                "reasoning_effort": config.reasoning_effort,
                "probability_conditioning": (
                    None if score is None else score.probability_conditioning
                ),
                "reasoning": None if score is None else score.reasoning,
                "reasoning_sha256": (
                    None if score is None else score.reasoning_sha256
                ),
                "reasoning_token_count": (
                    None if score is None else score.reasoning_token_count
                ),
                "think_end_token_ids": (
                    None if score is None else list(score.think_end_token_ids)
                ),
                "think_end_start": (
                    None if score is None else score.think_end_start
                ),
                "separator_token_ids": (
                    None if score is None else list(score.separator_token_ids)
                ),
                "final_label_token_position": (
                    None if score is None else score.label_token_position
                ),
                "reasoning_logprobs_persisted": False,
                "full_completion_token_ids_persisted": False,
            }
        )
    return record


@dataclass(frozen=True)
class BinaryArtifactAdapter:
    """Translate canonical strategy results into semantic result rows."""

    config: RuntimeConfig
    strategy_id: str
    protocol_id: str

    def metric_record_from_artifact(
        self,
        artifact_row: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        output = adapt_binary_result(artifact_row)
        metric_record = output.metric_record
        if (
            output.outcome_status != "valid_prediction"
            or metric_record is None
        ):
            raise ValueError("binary resume metrics require a successful artifact")
        return metric_record

    def from_strategy_result(
        self,
        *,
        sample: Mapping[str, Any],
        messages: Iterable[Mapping[str, Any]],
        result: StrategyResult,
        request_audit: RequestAudit,
        started: float,
        trace: ExecutionTrace | None = None,
    ) -> WorkerOutput:
        score = parsed_score_from_strategy_result(
            result,
            expected_strategy_id=self.strategy_id,
            expected_protocol_id=self.protocol_id,
        )
        if score.response_model != self.config.served_model_name:
            raise ValueError(
                "response model mismatch: "
                f"expected={self.config.served_model_name!r}, "
                f"actual={score.response_model!r}"
            )
        artifact_row = result_record(
            dict(sample),
            self.config,
            [dict(message) for message in messages],
            started=started,
            attempts=request_audit.attempts,
            status="ok",
            score=score,
            request_id=request_audit.request_id,
            response_header_request_id=request_audit.response_header_request_id,
            data_parallel_rank=request_audit.data_parallel_rank,
            http_status=request_audit.http_status,
            error=None,
        )
        return adapt_binary_result(artifact_row)

    def from_infrastructure_failure(
        self,
        *,
        sample: Mapping[str, Any],
        messages: Iterable[Mapping[str, Any]],
        failure: InfrastructureFailure,
        request_audit: RequestAudit,
        started: float,
        trace: ExecutionTrace | None = None,
    ) -> WorkerOutput:
        body = None if failure.body is None else failure.body[:2000]
        is_too_long = (
            failure.kind == "http_error"
            and request_audit.http_status == 400
            and body is not None
            and any(marker in body.lower() for marker in INPUT_TOO_LONG_MARKERS)
        )
        if failure.kind == "http_error" and body is not None:
            error_message = body
        elif (
            failure.kind == "retry_exhausted" and request_audit.http_status is not None
        ):
            suffix = "" if body is None else f": {body[:500]}"
            error_message = f"HTTP {request_audit.http_status}{suffix}"
        else:
            error_message = failure.message
        artifact_row = result_record(
            dict(sample),
            self.config,
            [dict(message) for message in messages],
            started=started,
            attempts=request_audit.attempts,
            status="input_too_long" if is_too_long else "error",
            score=None,
            request_id=request_audit.request_id,
            response_header_request_id=request_audit.response_header_request_id,
            data_parallel_rank=request_audit.data_parallel_rank,
            http_status=request_audit.http_status,
            error=error_message,
        )
        return adapt_binary_result(artifact_row)


@dataclass(frozen=True)
class BinaryRuntimeBinding:
    """Bind semantic binary scoring to its artifacts and resume contract."""

    successful_terminal_statuses = frozenset({"ok"})

    config: RuntimeConfig
    prepared_strategy: PreparedBinaryStrategy
    artifact_adapter: BinaryArtifactAdapter
    recovery_policy: NoRecoveryPolicy
    label_continuation_token_ids: dict[str, tuple[int, ...]]
    label_token_texts: dict[str, str]
    terminal_token_ids: tuple[int, ...]
    valid_tokenizations: dict[str, tuple[tuple[int, ...], ...]]
    class_first_token_ids: dict[str, tuple[int, ...]]
    first_token_text_by_id: dict[int, str]
    candidate_tokenization_sha256: str
    tokenizer_eos_token_id: int | None

    @classmethod
    def create(
        cls,
        *,
        config: RuntimeConfig,
        prepared_strategy: PreparedStrategy,
        tokenizer: Any,
        server_environment: ServerEnvironment | None,
        preflight_only: bool,
    ) -> "BinaryRuntimeBinding":
        if not isinstance(prepared_strategy, PreparedBinaryStrategy):
            raise TypeError(
                "the binary runtime binding requires a prepared probability strategy"
            )
        token_binding = prepared_strategy.binding
        label_continuation_token_ids = dict(token_binding.canonical_token_ids)
        valid_tokenizations = dict(token_binding.valid_tokenizations)
        class_first_token_ids = dict(token_binding.first_token_ids)
        first_token_text_by_id = dict(token_binding.first_token_text_by_id)
        label_token_texts = dict(token_binding.candidate_text_by_class)
        terminal_token_ids = tuple(token_binding.terminal_token_ids)
        tokenizer_eos_token_id = getattr(tokenizer, "eos_token_id", None)
        if prepared_strategy.server_requirements.requires_tokenizer_eos_identity:
            if server_environment is not None:
                validate_tokenizer_eos_identity(
                    server_environment,
                    tokenizer_eos_token_id,
                )
            elif not preflight_only:
                raise RuntimeError(
                    "formal inference is missing the validated server environment"
                )
        over_generation_limit = {
            choice: max(len(path) for path in paths) + len(terminal_token_ids)
            for choice, paths in valid_tokenizations.items()
            if max(len(path) for path in paths) + len(terminal_token_ids)
            > config.task.generation.max_tokens
        }
        if over_generation_limit:
            raise ValueError(
                "label continuation plus structural terminal exceeds "
                "generation.max_tokens: "
                f"max_tokens={config.task.generation.max_tokens}, "
                f"found={over_generation_limit}"
            )
        frozen_tokenization_protocol = tokenization_protocol(
            config.task.classes.values,
            label_continuation_token_ids,
            valid_tokenizations,
            class_first_token_ids,
            first_token_text_by_id,
        )
        return cls(
            config=config,
            prepared_strategy=prepared_strategy,
            artifact_adapter=BinaryArtifactAdapter(
                config=config,
                strategy_id=prepared_strategy.strategy_id,
                protocol_id=prepared_strategy.output_protocol.protocol_id,
            ),
            recovery_policy=NoRecoveryPolicy(
                generation_max_tokens=config.task.generation.max_tokens
            ),
            label_continuation_token_ids=label_continuation_token_ids,
            label_token_texts=label_token_texts,
            terminal_token_ids=terminal_token_ids,
            valid_tokenizations=valid_tokenizations,
            class_first_token_ids=class_first_token_ids,
            first_token_text_by_id=first_token_text_by_id,
            candidate_tokenization_sha256=canonical_json_sha256(
                frozen_tokenization_protocol
            ),
            tokenizer_eos_token_id=tokenizer_eos_token_id,
        )

    def build_metadata(self, context: MetadataBuildContext) -> dict[str, Any]:
        return build_binary_metadata(
            context.config,
            context.dataset,
            context.prompts,
            self.label_continuation_token_ids,
            self.label_token_texts,
            self.terminal_token_ids,
            self.valid_tokenizations,
            self.class_first_token_ids,
            self.first_token_text_by_id,
            self.candidate_tokenization_sha256,
            self.tokenizer_eos_token_id,
            context.effective_chat_protocol,
            context.model_manifest,
            context.server_environment,
            context.client_environment,
            context.server_tokenization_canary,
            context.preflight,
            context.selected_indices,
            preflight_only=context.preflight_only,
        )

    def validate_resume_prefix(
        self,
        existing_rows: tuple[dict[str, Any], ...],
        context: DatasetArtifactContext,
    ) -> set[tuple[str, type[Any], str | int]]:
        return validate_binary_resume_prefix(
            existing_rows,
            dataset=context.dataset,
            config=context.config,
            selected_indices=context.selected_indices,
            prompts=context.prompts,
            prompt_token_counts=context.prompt_token_counts,
            effective_chat_protocol_sha256=(context.effective_chat_protocol_sha256),
            official_chat_template_sha256=(context.official_chat_template_sha256),
            label_token_ids=self.label_continuation_token_ids,
            label_token_texts=self.label_token_texts,
            valid_tokenizations=self.valid_tokenizations,
            class_first_token_ids=self.class_first_token_ids,
            first_token_text_by_id=self.first_token_text_by_id,
            candidate_tokenization_sha256=self.candidate_tokenization_sha256,
            model_manifest_canonical_sha256=(context.model_manifest_canonical_sha256),
            server_environment=context.server_environment,
            client_environment=context.client_environment,
            server_tokenization_canary_sha256=(
                context.server_tokenization_canary_sha256
            ),
            allowed_environment_bindings=context.allowed_environment_bindings,
        )

    def selected_rows(
        self,
        context: DatasetArtifactContext,
        *,
        existing_keys: set[tuple[str, type[Any], str | int]],
    ) -> Iterable[dict[str, Any]]:
        return selected_rows(
            context.dataset,
            context.config,
            context.selected_indices,
            existing_keys=existing_keys,
            prompt_token_counts=context.prompt_token_counts,
            effective_chat_protocol_sha256=(context.effective_chat_protocol_sha256),
            official_chat_template_sha256=(context.official_chat_template_sha256),
            label_token_ids=self.label_continuation_token_ids,
            label_token_texts=self.label_token_texts,
            class_first_token_ids=self.class_first_token_ids,
            first_token_text_by_id=self.first_token_text_by_id,
            candidate_tokenization_sha256=self.candidate_tokenization_sha256,
            model_manifest_canonical_sha256=(context.model_manifest_canonical_sha256),
            server_environment=context.server_environment,
            client_environment=context.client_environment,
            server_tokenization_canary_sha256=(
                context.server_tokenization_canary_sha256
            ),
        )

    def create_live_metrics(self, project_root: Path) -> LiveMetricsProvider:
        return load_live_binary_metrics(project_root)


_BINARY_RUNTIME_STRATEGY_IDS = frozenset(
    {
        SINGLE_TOKEN_LOGPROB_STRATEGY_ID,
        SCORE_AUTHORITATIVE_SINGLE_TOKEN_LOGPROB_STRATEGY_ID,
        TERMINAL_BRANCH_CLASS_MASS_STRATEGY_ID,
    }
)

_RUNTIME_BINDING_FACTORIES = {
    **{
        strategy_id: BinaryRuntimeBinding.create
        for strategy_id in _BINARY_RUNTIME_STRATEGY_IDS
    },
    STRUCTURED_VULNERABILITY_SINGLE_JSON_GENERATION_STRATEGY_ID: (
        StructuredVulnerabilityRuntimeBinding.create
    ),
    STRUCTURED_VULNERABILITY_MULTI_JSON_GENERATION_STRATEGY_ID: (
        StructuredVulnerabilityRuntimeBinding.create
    ),
}

def bind_experiment_runtime(
    *,
    config: RuntimeConfig,
    prepared_strategy: PreparedStrategy,
    tokenizer: Any,
    server_environment: ServerEnvironment | None,
    preflight_only: bool,
) -> ExperimentRuntimeBinding:
    """Resolve the artifact/runtime contract for one prepared strategy.

    The closed dispatch is deliberate: an inference strategy is not runnable
    until its artifact, resume and evaluation semantics have been registered.
    """

    try:
        factory = _RUNTIME_BINDING_FACTORIES[prepared_strategy.strategy_id]
    except KeyError as exc:
        raise KeyError(
            "prepared strategy has no experiment runtime binding: "
            f"{prepared_strategy.strategy_id!r}"
        ) from exc
    return factory(
        config=config,
        prepared_strategy=prepared_strategy,
        tokenizer=tokenizer,
        server_environment=server_environment,
        preflight_only=preflight_only,
    )


def plan_with_model_input_capture(plan: RequestPlan) -> RequestPlan:
    """Enable vLLM prompt capture on the same requests used for prediction."""

    requests: list[StrategyRequest] = []
    for request in plan.requests:
        body = deepcopy(request.body)
        if "return_prompt_text" in body:
            raise ValueError("strategy request already owns return_prompt_text")
        body["return_token_ids"] = True
        body["return_prompt_text"] = True
        requests.append(StrategyRequest(request.request_key, body))
    return RequestPlan(
        strategy_id=plan.strategy_id,
        requests=tuple(requests),
        parse_context=plan.parse_context,
    )


def build_model_io_sample(
    *,
    config: RuntimeConfig,
    row: Mapping[str, Any],
    plan: RequestPlan,
    execution: PlanExecution,
    normalized_prediction: Mapping[str, Any],
    endpoint: str,
    data_parallel_rank: int,
    model_input_tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Build a strict record of the first real request and vLLM response."""

    if row.get("selection_position") != 0:
        raise ValueError("model I/O capture is restricted to selection_position=0")
    if len(plan.requests) != len(execution.responses):
        raise ValueError("model I/O request/response counts differ")
    response_by_key = {
        response.request_key: response.payload for response in execution.responses
    }
    audit_by_key = {
        audit.request_key: audit for audit in execution.request_audits
    }
    exchanges: list[dict[str, Any]] = []
    for request in plan.requests:
        response_payload = response_by_key[request.request_key]
        audit = audit_by_key[request.request_key]
        prompt_text = response_payload.get("prompt_text")
        prompt_token_ids = response_payload.get("prompt_token_ids")
        if not isinstance(prompt_token_ids, list) or any(
            isinstance(token_id, bool) or not isinstance(token_id, int)
            for token_id in prompt_token_ids
        ):
            raise ValueError(
                "vLLM response is missing integer prompt_token_ids; "
                "return_token_ids=true was requested"
            )
        if isinstance(prompt_text, str) and prompt_text:
            prompt_text_source = "server_response"
        else:
            if model_input_tokenizer is None:
                raise ValueError(
                    "vLLM response is missing non-empty prompt_text; "
                    "return_prompt_text=true was requested and no model-input "
                    "tokenizer was provided"
                )
            decoded_prompt = model_input_tokenizer.decode(
                prompt_token_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            if not isinstance(decoded_prompt, str) or not decoded_prompt:
                raise ValueError(
                    "model-input tokenizer did not decode prompt_token_ids "
                    "to non-empty text"
                )
            prompt_text = decoded_prompt
            prompt_text_source = "decoded_from_server_prompt_token_ids"
        usage = response_payload.get("usage")
        if not isinstance(usage, Mapping):
            raise ValueError("vLLM response is missing usage")
        if usage.get("prompt_tokens") != len(prompt_token_ids):
            raise ValueError(
                "vLLM prompt_token_ids length disagrees with usage.prompt_tokens"
            )
        expected_prompt_tokens = row.get("expected_prompt_tokens")
        if expected_prompt_tokens != len(prompt_token_ids):
            raise ValueError(
                "captured vLLM prompt tokens disagree with local token preflight: "
                f"expected={expected_prompt_tokens!r}, "
                f"actual={len(prompt_token_ids)}"
            )
        exchanges.append(
            {
                "request_key": request.request_key,
                "endpoint": endpoint,
                "request": {
                    "body": deepcopy(request.body),
                    "headers": {
                        "X-Request-Id": audit.request_id,
                        "X-data-parallel-rank": str(data_parallel_rank),
                    },
                },
                "model_input": {
                    "prompt_text": prompt_text,
                    "prompt_text_source": prompt_text_source,
                    "prompt_text_sha256": hashlib.sha256(
                        prompt_text.encode("utf-8")
                    ).hexdigest(),
                    "prompt_token_ids": list(prompt_token_ids),
                    "prompt_token_ids_sha256": canonical_json_sha256(
                        prompt_token_ids
                    ),
                    "prompt_tokens": len(prompt_token_ids),
                },
                "response": {
                    "http_status": audit.http_status,
                    "response_header_request_id": (
                        audit.response_header_request_id
                    ),
                    "body": deepcopy(response_payload),
                },
            }
        )
    return {
        "schema_version": MODEL_IO_SAMPLE_SCHEMA_VERSION,
        "run_id": config.run_id,
        "selection": {
            "selection_position": 0,
            "dataset_index": row["dataset_index"],
            "id": row["id"],
            "source_id": row["source_id"],
            "split": row["split"],
        },
        "capture": {
            "request_reused_for_prediction": True,
            "additional_model_calls": 0,
            "vllm_return_prompt_text": True,
            "vllm_return_token_ids": True,
        },
        "exchanges": exchanges,
        "normalized_prediction": deepcopy(dict(normalized_prediction)),
    }


def validate_model_io_sample_resume(
    path: Path,
    *,
    config: RuntimeConfig,
    first_result: Mapping[str, Any],
) -> None:
    """Validate the immutable sample artifact before resuming a run."""

    if not path.is_file():
        raise FileNotFoundError(f"resume model I/O sample is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"resume model I/O sample must be an object: {path}")
    if payload.get("schema_version") != MODEL_IO_SAMPLE_SCHEMA_VERSION:
        raise ValueError("resume model I/O sample schema mismatch")
    if payload.get("run_id") != config.run_id:
        raise ValueError("resume model I/O sample run_id mismatch")
    selection = payload.get("selection")
    if not isinstance(selection, dict) or selection.get("selection_position") != 0:
        raise ValueError("resume model I/O sample selection is invalid")
    if selection.get("dataset_index") != first_result.get("dataset_index"):
        raise ValueError("resume model I/O sample dataset index mismatch")
    if payload.get("normalized_prediction") != dict(first_result):
        raise ValueError("resume model I/O sample prediction differs from result row")
    exchanges = payload.get("exchanges")
    if not isinstance(exchanges, list) or not exchanges:
        raise ValueError("resume model I/O sample has no request/response exchanges")


def build_model_io_trace_sample(
    *,
    config: RuntimeConfig,
    row: Mapping[str, Any],
    trace: ExecutionTrace,
    normalized_prediction: Mapping[str, Any],
    endpoint: str,
    data_parallel_rank: int,
    model_input_tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Capture every real protocol round without issuing extra model calls."""

    if not isinstance(trace, ExecutionTrace):
        raise TypeError("trace must be an ExecutionTrace")
    if len(trace.attempts) == 1:
        attempt = trace.first
        return build_model_io_sample(
            config=config,
            row=row,
            plan=attempt.plan,
            execution=attempt.execution,
            normalized_prediction=normalized_prediction,
            endpoint=endpoint,
            data_parallel_rank=data_parallel_rank,
            model_input_tokenizer=model_input_tokenizer,
        )

    exchanges: list[dict[str, Any]] = []
    first_payload: dict[str, Any] | None = None
    for attempt in trace.attempts:
        attempt_row = dict(row)
        attempt_row["expected_prompt_tokens"] = attempt.expected_prompt_tokens
        payload = build_model_io_sample(
            config=config,
            row=attempt_row,
            plan=attempt.plan,
            execution=attempt.execution,
            normalized_prediction=normalized_prediction,
            endpoint=endpoint,
            data_parallel_rank=data_parallel_rank,
            model_input_tokenizer=model_input_tokenizer,
        )
        if first_payload is None:
            first_payload = payload
        raw_exchanges = payload.get("exchanges")
        if not isinstance(raw_exchanges, list) or not raw_exchanges:
            raise ValueError("model I/O round contains no exchanges")
        for raw_exchange in raw_exchanges:
            if not isinstance(raw_exchange, dict):
                raise TypeError("model I/O exchange must be an object")
            exchange = deepcopy(raw_exchange)
            exchange["protocol_round"] = attempt.round_name
            exchanges.append(exchange)

    if first_payload is None:
        raise RuntimeError("execution trace unexpectedly produced no model I/O")
    return {
        "schema_version": MODEL_IO_SAMPLE_SCHEMA_VERSION,
        "run_id": config.run_id,
        "selection": deepcopy(first_payload["selection"]),
        "capture": {
            "request_reused_for_prediction": True,
            "additional_model_calls": 0,
            "protocol_round_count": len(trace.attempts),
            "vllm_return_prompt_text": True,
            "vllm_return_token_ids": True,
        },
        "exchanges": exchanges,
        "normalized_prediction": deepcopy(dict(normalized_prediction)),
    }


def _request_audit_from_execution(
    execution: PlanExecution,
    *,
    data_parallel_rank: int,
) -> RequestAudit:
    return RequestAudit(
        attempts=execution.attempts,
        request_id=execution.request_id,
        response_header_request_id=execution.response_header_request_id,
        data_parallel_rank=data_parallel_rank,
        http_status=execution.http_status,
        members=tuple(
            RequestMemberAudit(
                request_key=member.request_key,
                attempts=member.attempts,
                request_id=member.request_id,
                response_header_request_id=member.response_header_request_id,
                http_status=member.http_status,
            )
            for member in execution.request_audits
        ),
    )


def _request_audit_from_transport_error(
    error: TransportExecutionError,
    *,
    data_parallel_rank: int,
) -> RequestAudit:
    return RequestAudit(
        attempts=error.attempts,
        request_id=error.request_id,
        response_header_request_id=(
            error.response_header_request_id
            if error.kind == "http_error"
            else None
        ),
        data_parallel_rank=data_parallel_rank,
        http_status=error.http_status,
        completed_members=tuple(
            RequestMemberAudit(
                request_key=member.request_key,
                attempts=member.attempts,
                request_id=member.request_id,
                response_header_request_id=member.response_header_request_id,
                http_status=member.http_status,
            )
            for member in error.completed_request_audits
        ),
    )


async def execute_sample(
    client: httpx.AsyncClient,
    *,
    config: RuntimeConfig,
    row: dict[str, Any],
    messages: list[dict[str, str]],
    prepared_strategy: PreparedStrategy,
    artifact_adapter: ArtifactAdapter,
    sample_context: Mapping[str, Any] | None = None,
    recovery_policy: RecoveryPolicy | None = None,
    model_input_tokenizer: Any | None = None,
) -> WorkerOutput:
    if sample_context is None:
        sample_context = {"expected_prompt_tokens": row["expected_prompt_tokens"]}
    policy = (
        NoRecoveryPolicy(config.task.generation.max_tokens)
        if recovery_policy is None
        else recovery_policy
    )
    if not isinstance(policy, RecoveryPolicy):
        raise TypeError("recovery_policy must be a RecoveryPolicy")

    initial_messages = [dict(message) for message in messages]
    current_messages = [dict(message) for message in messages]
    current_context = dict(sample_context)
    capture_model_io = row.get("selection_position") == 0
    started = time.perf_counter()
    data_parallel_rank = row["dataset_index"] % config.data_parallel_size
    base_request_id_prefix = (
        f"{config.run_id}-{row['split']}-{row['dataset_index']}"
    )
    endpoint = f"{config.base_url}/v1/chat/completions"
    completed_attempts: list[ProtocolAttemptTrace] = []

    for round_index in range(policy.max_corrections + 1):
        round_name = "initial" if round_index == 0 else "corrective_retry"
        expected_prompt_tokens = current_context.get("expected_prompt_tokens")
        if (
            isinstance(expected_prompt_tokens, bool)
            or not isinstance(expected_prompt_tokens, int)
            or expected_prompt_tokens < 1
        ):
            raise ValueError(
                "sample context expected_prompt_tokens must be a positive integer"
            )
        plan = prepared_strategy.build_request(
            {"model": config.served_model_name, "seed": config.seed},
            current_messages,
            sample_context=current_context,
        )
        if plan.strategy_id != prepared_strategy.strategy_id:
            raise ValueError(
                "prepared strategy returned a plan with a different identity"
            )
        if capture_model_io:
            plan = plan_with_model_input_capture(plan)

        request_id_prefix = (
            base_request_id_prefix
            if policy.max_corrections == 0
            else f"{base_request_id_prefix}-protocol-{round_name}"
        )
        try:
            execution = await execute_request_plan(
                client,
                endpoint=endpoint,
                plan=plan,
                request_id_prefix=request_id_prefix,
                data_parallel_rank=data_parallel_rank,
                retries=config.retries,
                retryable_status_codes=config.retryable_status_codes,
                retry_base_seconds=config.retry_base_seconds,
            )
        except TransportExecutionError as exc:
            completed_trace = (
                None
                if not completed_attempts
                else ExecutionTrace(tuple(completed_attempts))
            )
            return artifact_adapter.from_infrastructure_failure(
                sample=row,
                messages=current_messages,
                failure=InfrastructureFailure(exc.kind, str(exc), exc.body),
                request_audit=_request_audit_from_transport_error(
                    exc,
                    data_parallel_rank=data_parallel_rank,
                ),
                started=started,
                trace=completed_trace,
            )

        request_audit = _request_audit_from_execution(
            execution,
            data_parallel_rank=data_parallel_rank,
        )
        try:
            strategy_result = prepared_strategy.parse_response(
                plan, execution.responses
            )
        except InfrastructureResponseError as exc:
            completed_trace = (
                None
                if not completed_attempts
                else ExecutionTrace(tuple(completed_attempts))
            )
            return artifact_adapter.from_infrastructure_failure(
                sample=row,
                messages=current_messages,
                failure=InfrastructureFailure(
                    "response_contract",
                    f"{type(exc).__name__}: {exc}",
                    json.dumps(
                        [
                            {
                                "request_key": response.request_key,
                                "payload": response.payload,
                            }
                            for response in execution.responses
                        ],
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    ),
                ),
                request_audit=request_audit,
                started=started,
                trace=completed_trace,
            )
        if strategy_result.audit.get("request_count") != len(plan.requests):
            raise ValueError("strategy result request_count differs from its plan")

        completed_attempts.append(
            ProtocolAttemptTrace(
                round_name=round_name,
                messages=tuple(current_messages),
                expected_prompt_tokens=expected_prompt_tokens,
                plan=plan,
                execution=execution,
                result=strategy_result,
            )
        )
        trace = ExecutionTrace(tuple(completed_attempts))
        if policy.should_correct(trace):
            line_count = current_context.get("line_count")
            if isinstance(line_count, bool) or not isinstance(line_count, int):
                raise ValueError(
                    "corrective retry requires sample_context.line_count"
                )
            corrected, corrected_prompt_tokens = policy.build_correction_messages(
                initial_messages=initial_messages,
                trace=trace,
                line_count=line_count,
            )
            current_messages = [dict(message) for message in corrected]
            current_context = dict(current_context)
            current_context["expected_prompt_tokens"] = corrected_prompt_tokens
            continue
        break
    else:
        raise RuntimeError("protocol recovery loop exceeded its frozen limit")

    trace = ExecutionTrace(tuple(completed_attempts))
    final_attempt = trace.final
    output = artifact_adapter.from_strategy_result(
        sample=row,
        messages=final_attempt.messages,
        result=final_attempt.result,
        request_audit=_request_audit_from_execution(
            final_attempt.execution,
            data_parallel_rank=data_parallel_rank,
        ),
        started=started,
        trace=trace,
    )
    if capture_model_io:
        output = output.with_model_io_sample(
            build_model_io_trace_sample(
                config=config,
                row=row,
                trace=trace,
                normalized_prediction=output.artifact_row,
                endpoint=endpoint,
                data_parallel_rank=data_parallel_rank,
                model_input_tokenizer=model_input_tokenizer,
            )
        )
        logging.getLogger("diagvul.infer").info(
            "event=model_io_sample_captured selection_position=0 protocol_rounds=%s",
            len(trace.attempts),
        )
    return output


async def infer_one(
    client: httpx.AsyncClient,
    *,
    config: RuntimeConfig,
    row: dict[str, Any],
    messages: list[dict[str, str]],
    prepared_strategy: PreparedStrategy,
    sample_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convenience facade returning one semantic binary artifact row."""

    adapter = BinaryArtifactAdapter(
        config=config,
        strategy_id=prepared_strategy.strategy_id,
        protocol_id=prepared_strategy.output_protocol.protocol_id,
    )
    output = await execute_sample(
        client,
        config=config,
        row=row,
        messages=messages,
        prepared_strategy=prepared_strategy,
        artifact_adapter=adapter,
        sample_context=sample_context,
    )
    return output.artifact_row


async def producer(
    queue: asyncio.Queue[Any],
    rows: Iterable[dict[str, Any]],
    worker_count: int,
    prompts: PromptTemplates,
    *,
    add_line_numbers: bool,
) -> int:
    produced = 0
    for row in rows:
        code = row["code"]
        messages = build_messages(code, prompts, add_line_numbers=add_line_numbers)
        prepared = dict(row)
        prepared.pop("code")
        await queue.put(
            SampleWorkItem(
                raw_sample=prepared,
                messages=messages,
                sample_context={
                    "expected_prompt_tokens": row["expected_prompt_tokens"],
                    "line_count": len(code.splitlines()),
                },
            )
        )
        produced += 1
    for _ in range(worker_count):
        await queue.put(None)
    return produced


async def worker(
    task_queue: asyncio.Queue[Any],
    result_queue: asyncio.Queue[Any],
    client: httpx.AsyncClient,
    config: RuntimeConfig,
    prepared_strategy: PreparedStrategy,
    artifact_adapter: ArtifactAdapter,
    recovery_policy: RecoveryPolicy,
    model_input_tokenizer: Any,
) -> None:
    while True:
        row = await task_queue.get()
        try:
            if row is None:
                await result_queue.put(None)
                return
            if not isinstance(row, SampleWorkItem):
                raise TypeError("worker input must be a SampleWorkItem")
            messages = cast(
                list[dict[str, str]],
                [dict(message) for message in row.messages],
            )
            result = await execute_sample(
                client,
                config=config,
                row=row.raw_sample,
                messages=messages,
                prepared_strategy=prepared_strategy,
                artifact_adapter=artifact_adapter,
                sample_context=row.sample_context,
                recovery_policy=recovery_policy,
                model_input_tokenizer=model_input_tokenizer,
            )
            await result_queue.put(result)
        finally:
            task_queue.task_done()


async def writer(
    result_queue: asyncio.Queue[Any],
    output_path: Path,
    *,
    worker_count: int,
    resume: bool,
    flush_every: int,
    progress_every: int,
    expected_total: int,
    initial_completed: int,
    initial_system_fingerprint: str | None,
    logger: logging.Logger,
    initial_results: Iterable[Mapping[str, Any]] = (),
    live_metrics: LiveMetricsProvider,
    initial_metric_adapter: (
        Callable[[Mapping[str, Any]], Mapping[str, Any] | None] | None
    ) = None,
    progress_stream: TextIO = sys.stdout,
    progress_min_refresh_seconds: float = 0.25,
) -> Counter[str]:
    counts: Counter[str] = Counter()
    finished_workers = 0
    received = 0
    written = 0
    next_position = initial_completed
    pending: dict[int, WorkerOutput] = {}
    system_fingerprints: set[str] = (
        set() if initial_system_fingerprint is None else {initial_system_fingerprint}
    )
    expected_new_results = expected_total - initial_completed
    if expected_new_results < 0:
        raise ValueError("initial_completed cannot exceed expected_total")
    initial_metric_results = tuple(initial_results)
    if len(initial_metric_results) != initial_completed:
        raise ValueError(
            "initial_results length must equal initial_completed: "
            f"rows={len(initial_metric_results)}, completed={initial_completed}"
        )
    metric_adapter = (
        (lambda artifact: artifact)
        if initial_metric_adapter is None
        else initial_metric_adapter
    )
    for existing_result in initial_metric_results:
        metric_record = metric_adapter(existing_result)
        if metric_record is not None:
            live_metrics.add(metric_record)
    progress = ProgressReporter(
        total=expected_total,
        initial_completed=initial_completed,
        log_every=progress_every,
        logger=logger,
        stream=progress_stream,
        min_refresh_seconds=progress_min_refresh_seconds,
        metric_names=live_metrics.display,
    )
    mode = "a" if resume else "x"
    try:
        with output_path.open(mode, encoding="utf-8") as handle:
            while finished_workers < worker_count:
                result = await result_queue.get()
                try:
                    if result is None:
                        finished_workers += 1
                        continue
                    output = (
                        result
                        if isinstance(result, WorkerOutput)
                        else adapt_binary_result(result)
                    )
                    artifact_row = output.artifact_row
                    position = artifact_row.get("selection_position")
                    if (
                        isinstance(position, bool)
                        or not isinstance(position, int)
                        or not initial_completed <= position < expected_total
                    ):
                        raise ValueError(
                            "worker returned an invalid selection_position: "
                            f"{position!r}"
                        )
                    if position in pending or position < next_position:
                        raise ValueError(
                            f"worker returned duplicate selection_position {position}"
                        )
                    status = artifact_row.get("status")
                    if not isinstance(status, str) or not status:
                        raise ValueError("worker result status must be non-empty")
                    latency = artifact_row.get("latency_seconds")
                    if (
                        isinstance(latency, bool)
                        or not isinstance(latency, (int, float))
                        or not math.isfinite(float(latency))
                        or float(latency) < 0.0
                    ):
                        raise ValueError(
                            "worker result latency_seconds must be finite and "
                            "non-negative"
                        )
                    if output.outcome_status == "infrastructure_error":
                        audit_path = failure_audit_path(output_path)
                        with audit_path.open("a", encoding="utf-8") as audit_handle:
                            audit_handle.write(
                                json.dumps(
                                    artifact_row,
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                    allow_nan=False,
                                )
                                + "\n"
                            )
                            audit_handle.flush()
                            os.fsync(audit_handle.fileno())
                        counts[status] += 1
                        received += 1
                        progress.update(
                            new_received=received,
                            new_written=written,
                            counts=counts,
                            metrics_provider=live_metrics.snapshot,
                            force=True,
                        )
                        progress.close()
                        logger.error(
                            "event=inference_result_failed dataset_index=%s id=%r "
                            "status=%s http_status=%r attempts=%r error=%r",
                            artifact_row.get("dataset_index"),
                            artifact_row.get("id"),
                            status,
                            artifact_row.get("http_status"),
                            artifact_row.get("attempts"),
                            str(artifact_row.get("error"))[:500],
                        )
                        raise RuntimeError(
                            "inference stopped on the first unsuccessful response: "
                            f"dataset_index={artifact_row.get('dataset_index')!r}, "
                            f"id={artifact_row.get('id')!r}, status={status!r}"
                        )
                    if not output.writable:
                        raise ValueError(
                            "non-infrastructure worker output must be writable"
                        )
                    fingerprint = output.system_fingerprint
                    if not isinstance(fingerprint, str) or not fingerprint:
                        raise ValueError(
                            "writable result must contain system_fingerprint"
                        )
                    system_fingerprints.add(fingerprint)
                    if len(system_fingerprints) > 1:
                        raise ValueError(
                            "responses came from multiple system fingerprints: "
                            f"{sorted(system_fingerprints)}"
                        )
                    model_io_sample = output.model_io_sample
                    if model_io_sample is not None:
                        if position != 0:
                            raise ValueError(
                                "model_io_sample is restricted to selection_position=0"
                            )
                        selection = model_io_sample.get("selection")
                        if (
                            not isinstance(selection, Mapping)
                            or selection.get("selection_position") != 0
                            or model_io_sample.get("normalized_prediction")
                            != artifact_row
                        ):
                            raise ValueError(
                                "model_io_sample does not match its prediction row"
                            )
                    metric_record = output.metric_record
                    if metric_record is not None:
                        live_metrics.add(metric_record)
                    counts[status] += 1
                    received += 1
                    pending[position] = output

                    while next_position in pending:
                        ordered_output = pending.pop(next_position)
                        ordered_result = ordered_output.artifact_row
                        ordered_model_io = ordered_output.model_io_sample
                        if (
                            ordered_model_io is not None
                            and model_io_sample_path(output_path).exists()
                        ):
                            raise FileExistsError(
                                "model I/O sample already exists before position 0 commit"
                            )
                        handle.write(
                            json.dumps(
                                ordered_result,
                                ensure_ascii=False,
                                separators=(",", ":"),
                                allow_nan=False,
                            )
                            + "\n"
                        )
                        written += 1
                        next_position += 1
                        if ordered_model_io is not None:
                            handle.flush()
                            os.fsync(handle.fileno())
                            artifact_path = model_io_sample_path(output_path)
                            write_or_validate_json(
                                artifact_path,
                                ordered_model_io,
                                resume=False,
                            )
                            logger.info(
                                "event=model_io_sample_written path=%s "
                                "selection_position=0",
                                artifact_path,
                            )
                        if written % flush_every == 0:
                            handle.flush()
                            os.fsync(handle.fileno())

                    progress.update(
                        new_received=received,
                        new_written=written,
                        counts=counts,
                        metrics_provider=live_metrics.snapshot,
                        force=received == expected_new_results,
                    )
                finally:
                    result_queue.task_done()
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        progress.close()
    if received != expected_new_results:
        raise RuntimeError(
            f"writer received {received} new results, expected={expected_new_results}"
        )
    if written != expected_new_results or pending:
        raise RuntimeError(
            "ordered writer did not flush every received result: "
            f"written={written}, pending={len(pending)}, expected={expected_new_results}"
        )
    return counts


def build_binary_metadata(
    config: RuntimeConfig,
    dataset: Any,
    prompts: PromptTemplates,
    label_token_ids: Mapping[str, tuple[int, ...]],
    label_token_texts: Mapping[str, str],
    terminal_token_ids: tuple[int, ...],
    valid_tokenizations: Mapping[str, tuple[tuple[int, ...], ...]],
    class_first_token_ids: Mapping[str, tuple[int, ...]],
    first_token_text_by_id: Mapping[int, str],
    candidate_tokenization_sha256: str,
    tokenizer_eos_token_id: int | None,
    effective_chat_protocol: Mapping[str, Any],
    model_manifest: dict[str, Any],
    server_environment: ServerEnvironment | None,
    client_environment: ClientEnvironment | None,
    server_tokenization_canary: dict[str, Any] | None,
    preflight: dict[str, Any],
    selected_indices: tuple[int, ...],
    *,
    preflight_only: bool,
) -> dict[str, Any]:
    """Build metadata for the semantic binary prediction contract."""

    if preflight_only:
        if any(
            value is not None
            for value in (
                server_environment,
                client_environment,
                server_tokenization_canary,
            )
        ):
            raise ValueError(
                "preflight-only metadata must not contain server/client artifacts"
            )
    elif any(
        value is None
        for value in (
            server_environment,
            client_environment,
            server_tokenization_canary,
        )
    ):
        raise ValueError(
            "formal inference metadata requires server/client validation artifacts"
        )
    task = config.task
    generation = task.generation
    classes = task.classes.values
    terminal_strategy = (
        task.strategy_id == TERMINAL_BRANCH_CLASS_MASS_STRATEGY_ID
    )
    protocol_identity = effective_chat_protocol.get("identity")
    if not isinstance(protocol_identity, Mapping):
        raise ValueError("effective chat protocol identity must be an object")
    tokenizer_metadata: dict[str, Any] = {
        "resolved_path": str(config.tokenizer_path),
        "revision": config.tokenizer_revision,
        "eos_token_id": tokenizer_eos_token_id,
        "effective_chat_protocol": dict(effective_chat_protocol),
        "server_tokenization_canary": (
            {
                "status": "not_applicable_preflight_only",
                "reason": "token preflight does not contact a vLLM server",
            }
            if server_tokenization_canary is None
            else server_tokenization_canary
        ),
    }
    official_chat_template_sha256 = protocol_identity.get(
        "official_chat_template_sha256"
    )
    if official_chat_template_sha256 is not None:
        if not isinstance(official_chat_template_sha256, str):
            raise TypeError("official chat template SHA-256 must be a string")
        tokenizer_metadata[
            "official_chat_template_sha256"
        ] = official_chat_template_sha256
    return {
        "schema_version": (
            PREFLIGHT_METADATA_SCHEMA_VERSION
            if preflight_only
            else BINARY_PREDICTION_SCHEMA_VERSION
        ),
        "artifact_mode": "preflight_only" if preflight_only else "formal_inference",
        "experiment_version": config.experiment_version,
        "run_id": config.run_id,
        "runtime_config": {
            "path": str(config.config_path),
            "sha256": file_sha256(config.config_path),
            "resolved_path": (
                None
                if config.resolved_config_path is None
                else str(config.resolved_config_path)
            ),
            "resolved_sha256": config.resolved_config_sha256,
            "protocol_sha256": config.runtime_protocol_sha256,
            "execution_sha256": config.runtime_execution_sha256,
        },
        "task_config": {
            "path": str(task.config_path),
            "sha256": file_sha256(task.config_path),
            "schema_version": task.schema_version,
            "name": task.name,
            "strategy_id": task.strategy_id,
        },
        "dataset": {
            "path": str(config.dataset_path),
            "fingerprint": dataset._fingerprint,
            "expected_fingerprint": config.expected_dataset_fingerprint,
            "split": config.split,
            "split_rows": len(dataset),
            "expected_split_rows": config.expected_split_rows,
            "offset": config.offset,
            "limit": config.limit,
            "columns": {
                "id": task.dataset.id_column,
                "source_id": task.dataset.source_id_column,
                "code": task.dataset.code_column,
                "label": task.dataset.label_column,
            },
        },
        "selection": {
            "mode": config.selection_mode,
            "positive_count": config.positive_count,
            "negative_count": config.negative_count,
            "seed": config.selection_seed,
            "selected_rows": len(selected_indices),
            "dataset_indices_sha256": index_sequence_sha256(selected_indices),
            "dataset_indices": (
                list(selected_indices) if len(selected_indices) <= 1000 else None
            ),
        },
        "model": {
            "served_model_name": config.served_model_name,
            "resolved_model_path": str(config.model_path),
            "revision": config.model_revision,
            "manifest_path": str(config.model_manifest_path),
            "manifest_sha256": config.model_manifest_sha256,
            "manifest_canonical_sha256": canonical_json_sha256(model_manifest),
            "manifest_validation": "trusted_local_path",
            "weights_hashed": False,
            "manifest": model_manifest,
            **(
                {}
                if not config.model_class_overrides
                else {
                    "model_class_overrides": config.model_class_overrides,
                }
            ),
            **(
                {}
                if not config.lora_enabled
                else {
                    "base_served_model_name": (
                        config.base_served_model_name
                        or config.served_model_name
                    ),
                    "adapter": {
                        "name": config.lora_adapter_name,
                        "resolved_path": str(config.lora_adapter_path),
                        "manifest_path": str(config.lora_adapter_manifest_path),
                        "manifest_sha256": (
                            config.lora_adapter_manifest_sha256
                        ),
                        "max_rank": config.lora_max_rank,
                        "dtype": config.lora_dtype,
                        "validation": (
                            "sha256_tensor_inventory_and_base_module_match"
                        ),
                    },
                }
            ),
        },
        "tokenizer": tokenizer_metadata,
        "base_url": config.base_url,
        "prompts": {
            "system": {
                "path": str(prompts.system_path),
                "sha256": prompts.system_sha256,
            },
            "user": {
                "path": str(prompts.user_path),
                "sha256": prompts.user_sha256,
                "code_placeholder": prompts.placeholder,
                "add_line_numbers": task.prompt.add_line_numbers,
            },
        },
        "classes": task.classes.mapping,
        "output_labels": {
            "positive": task.output_labels.positive,
            "negative": task.output_labels.negative,
            "by_class": configured_output_labels(task),
            "threshold": task.classes.threshold,
            "tokenization": {
                "canonical_token_ids": {
                    class_name: list(label_token_ids[class_name])
                    for class_name in classes
                },
                "decoded_continuations": dict(label_token_texts),
                "first_token_ids": {
                    class_name: list(class_first_token_ids[class_name])
                    for class_name in classes
                },
                "first_token_decoded_tokens": {
                    str(token_id): first_token_text_by_id[token_id]
                    for token_id in sorted(first_token_text_by_id)
                },
                "valid_tokenizations": {
                    class_name: [
                        list(path) for path in valid_tokenizations[class_name]
                    ]
                    for class_name in classes
                },
                "sha256": candidate_tokenization_sha256,
            },
        },
        "generation": {
            "n": generation.n,
            "temperature": generation.temperature,
            "top_p": generation.top_p,
            "top_k": generation.top_k,
            "min_p": generation.min_p,
            "presence_penalty": generation.presence_penalty,
            "frequency_penalty": generation.frequency_penalty,
            "repetition_penalty": generation.repetition_penalty,
            "max_tokens": generation.max_tokens,
            "min_tokens": generation.min_tokens,
            "logprobs": generation.logprobs,
            "top_logprobs": generation.top_logprobs,
            "logprob_token_ids": [
                token_id
                for class_name in classes
                for token_id in class_first_token_ids[class_name]
            ],
            "logprobs_mode": config.logprobs_mode,
            "structured_choice": generation.structured_choice,
            "constraint_mode": (
                "structured_outputs_choice"
                if terminal_strategy
                else "allowed_token_ids"
            ),
            "scoring_method": (
                "terminal_branch_class_mass_raw_logprob"
                if terminal_strategy
                else "single_token_raw_logprob"
            ),
            "class_mass_aggregation": "logsumexp",
            "class_mass_logsumexp_tolerance": (
                CLASS_MASS_LOGSUMEXP_TOLERANCE
            ),
            "class_mass_normalization": (
                "logsumexp(logp_positive,logp_negative)=0"
                if terminal_strategy
                else "renormalized_over_positive_and_negative"
            ),
            "scored_token_position": (
                "first_final_label_token_after_unique_think_boundary"
                if terminal_strategy and config.thinking_enabled
                else 0
            ),
            "probability_semantics": (
                "P(label | prompt, sampled reasoning)"
                if terminal_strategy and config.thinking_enabled
                else "P(label | prompt)"
            ),
            "reasoning_logprobs_persisted": False,
            "full_completion_token_ids_persisted": False,
            "structured_outputs": (
                {"choice": [label_token_texts[name] for name in classes]}
                if terminal_strategy
                else None
            ),
            "allowed_token_ids": (
                None
                if terminal_strategy
                else [label_token_ids[name][0] for name in classes]
            ),
            "allowed_terminal_token_ids": list(terminal_token_ids),
            "terminal_token_policy": "optional_single_tokenizer_eos",
            "chat_template_kwargs": config.chat_template_kwargs,
            "seed": config.seed,
        },
        "serving": {
            "max_model_len": config.max_model_len,
            "data_parallel_size": config.data_parallel_size,
            "deterministic_data_parallel_routing": (
                "dataset_index modulo data_parallel_size via X-data-parallel-rank"
            ),
            "prefix_caching": config.prefix_caching,
            "mamba_cache_mode": config.mamba_cache_mode,
            "language_model_only": config.language_model_only,
            "generation_config": config.vllm_generation_config,
            "hf_overrides": config.hf_overrides,
            "thinking_enabled": config.thinking_enabled,
            "reasoning_effort": config.reasoning_effort,
            "reasoning_parser": config.reasoning_parser or False,
            "speculative_decoding": False,
            "multi_token_prediction": False,
            "tool_choice": False,
            "chunked_prefill_enabled": True,
            "return_token_ids": True,
            "sample_return_prompt_text": True,
            "request_logging_enabled": False,
            "uvicorn_access_logging_enabled": False,
        },
        "sample_io": {
            "enabled": not preflight_only,
            "selection_position": 0 if not preflight_only else None,
            "path": (
                str(model_io_sample_path(config.output_path))
                if not preflight_only
                else None
            ),
            "schema_version": (
                MODEL_IO_SAMPLE_SCHEMA_VERSION if not preflight_only else None
            ),
        },
        "server_environment": (
            {
                "status": "not_applicable_preflight_only",
                "reason": "token preflight does not contact a vLLM server",
            }
            if server_environment is None
            else {
                "status": "validated",
                "path": str(server_environment.path),
                "sha256": server_environment.sha256,
                "manifest_canonical_sha256": server_environment.canonical_sha256,
                "manifest": server_environment.manifest,
            }
        ),
        "client_environment": (
            {
                "status": "not_collected_preflight_only",
                "reason": "no compatibility check is needed for token preflight",
            }
            if client_environment is None
            else {
                "status": "validated",
                "manifest_canonical_sha256": client_environment.canonical_sha256,
                "manifest": client_environment.manifest,
            }
        ),
        "token_preflight": preflight,
        "client": {
            "concurrency": config.concurrency,
            "queue_factor": config.queue_factor,
            "retries": config.retries,
            "retryable_status_codes": sorted(config.retryable_status_codes),
            "http2": config.http2,
        },
    }


async def run(
    config: RuntimeConfig,
    logger: logging.Logger,
    *,
    resume: bool,
    preflight_only: bool,
    rebuild_preflight_cache: bool = False,
) -> Counter[str]:
    if resume and preflight_only:
        raise ValueError("resume and preflight-only cannot be combined")
    if rebuild_preflight_cache and not preflight_only:
        raise ValueError("preflight cache rebuild requires preflight-only mode")
    if not config.dataset_path.is_dir():
        raise NotADirectoryError(f"dataset directory not found: {config.dataset_path}")
    if not config.tokenizer_path.exists():
        raise FileNotFoundError(f"tokenizer path not found: {config.tokenizer_path}")
    prompts = load_task_prompt(config.task)
    dataset_dict = load_from_disk(str(config.dataset_path))
    if not isinstance(dataset_dict, DatasetDict):
        raise TypeError(f"expected DatasetDict at {config.dataset_path}")
    if config.split not in dataset_dict:
        raise ValueError(
            f"split {config.split!r} not found; available={list(dataset_dict)}"
        )
    dataset = dataset_dict[config.split]
    missing_columns = sorted(
        config.task.dataset.required_columns - set(dataset.column_names)
    )
    if missing_columns:
        raise ValueError(f"dataset is missing required columns: {missing_columns}")
    if len(dataset) != config.expected_split_rows:
        raise ValueError(
            f"split row count mismatch: expected={config.expected_split_rows}, "
            f"actual={len(dataset)}"
        )
    if dataset._fingerprint != config.expected_dataset_fingerprint:
        raise ValueError(
            "dataset fingerprint mismatch: "
            f"expected={config.expected_dataset_fingerprint}, actual={dataset._fingerprint}"
        )
    selected_indices = select_dataset_indices(dataset, config)
    if not selected_indices:
        raise ValueError("configured dataset selection is empty")
    if resume:
        if not config.output_path.is_file():
            raise FileNotFoundError(f"resume output is missing: {config.output_path}")
        existing_rows = load_result_rows(config.output_path)
        sample_path = model_io_sample_path(config.output_path)
        if existing_rows:
            validate_model_io_sample_resume(
                sample_path,
                config=config,
                first_result=existing_rows[0],
            )
        elif sample_path.exists():
            raise ValueError(
                "resume output has no rows but its model I/O sample already exists; "
                "use a new run_id"
            )
    elif preflight_only:
        existing_artifacts = [
            path
            for path in (
                standalone_preflight_path(config.output_path),
                standalone_preflight_metadata_path(config.output_path),
            )
            if path.exists()
        ]
        if existing_artifacts and not rebuild_preflight_cache:
            raise FileExistsError(
                "standalone preflight artifacts already exist: "
                f"{existing_artifacts}; use a new run ID"
            )
        existing_rows = ()
    else:
        existing_artifacts = [
            path
            for path in (
                config.output_path,
                metadata_path(config.output_path),
                preflight_path(config.output_path),
                model_io_sample_path(config.output_path),
            )
            if path.exists()
        ]
        if existing_artifacts:
            raise FileExistsError(
                f"run artifacts already exist: {existing_artifacts}; use --resume"
            )
        existing_rows = ()

    server_environment = (
        None if preflight_only else load_and_validate_server_environment(config)
    )

    model_manifest = validate_model_manifest(config, logger)
    if config.lora_enabled:
        if (
            config.lora_adapter_path is None
            or config.lora_adapter_manifest_path is None
            or config.lora_adapter_manifest_sha256 is None
        ):
            raise RuntimeError("LoRA runtime configuration is incomplete")
        lora_validation = validate_peft_adapter(
            config.lora_adapter_path,
            config.lora_adapter_manifest_path,
            config.lora_adapter_manifest_sha256,
            config.model_path / "model.safetensors.index.json",
        )
        logger.info(
            "event=lora_adapter_validated adapter=%s tensors=%s modules=%s "
            "matched_base_modules=%s manifest_sha256=%s",
            config.lora_adapter_name,
            lora_validation.tensor_count,
            lora_validation.module_count,
            lora_validation.matched_base_modules,
            lora_validation.manifest_sha256,
        )
    tokenizer = AutoTokenizer.from_pretrained(
        str(config.tokenizer_path),
        local_files_only=config.local_files_only,
        trust_remote_code=config.trust_remote_code,
    )
    effective_chat_protocol = build_effective_chat_protocol(
        tokenizer,
        model_manifest,
        config.model_path,
        chat_template_kwargs=config.chat_template_kwargs,
    )
    effective_chat_protocol_sha256 = effective_chat_protocol["identity_sha256"]
    official_chat_template_sha256 = effective_chat_protocol["identity"].get(
        "official_chat_template_sha256"
    )

    first_row = dataset[selected_indices[0]]
    candidate_messages = build_messages(
        first_row[config.task.dataset.code_column],
        prompts,
        add_line_numbers=config.task.prompt.add_line_numbers,
    )
    prepared_strategy = get_scoring_strategy(config.task.strategy_id).prepare(
        tokenizer=tokenizer,
        task=config.task,
        chat_context=ChatPreparationContext(
            candidate_messages=cast(
                tuple[dict[str, Any], ...], tuple(candidate_messages)
            ),
            chat_template_kwargs=dict(config.chat_template_kwargs),
            effective_protocol_kind=effective_chat_protocol["kind"],
        ),
    )
    runtime_binding = bind_experiment_runtime(
        config=config,
        prepared_strategy=prepared_strategy,
        tokenizer=tokenizer,
        server_environment=server_environment,
        preflight_only=preflight_only,
    )
    prepared_strategy = runtime_binding.prepared_strategy
    artifact_adapter = runtime_binding.artifact_adapter

    prompt_token_counts, preflight = cached_preflight_selected_rows(
        dataset,
        config,
        selected_indices,
        prompts,
        tokenizer,
        logger,
        runtime_binding.recovery_policy,
        model_manifest_sha256=config.model_manifest_sha256,
        effective_chat_protocol_sha256=effective_chat_protocol_sha256,
        rebuild=rebuild_preflight_cache,
    )
    timeout = httpx.Timeout(
        connect=config.connect_timeout,
        read=config.read_timeout,
        write=config.write_timeout,
        pool=config.pool_timeout,
    )
    limits = httpx.Limits(
        max_connections=config.concurrency,
        max_keepalive_connections=config.concurrency,
        keepalive_expiry=config.keepalive_expiry,
    )
    if server_environment is None:
        client_environment = None
        server_tokenization_canary = None
    else:
        client_environment = collect_and_validate_client_environment(server_environment)
        canary_token_ids = apply_chat_template_ids(
            tokenizer,
            candidate_messages,
            add_generation_prompt=True,
            chat_template_kwargs=config.chat_template_kwargs,
        )
        async with httpx.AsyncClient(
            timeout=timeout, limits=limits, http2=config.http2
        ) as validation_client:
            await wait_for_endpoint(
                validation_client,
                config.base_url,
                config.served_model_name,
                str(server_environment.manifest["software"]["vllm"]["version"]),
            )
            server_tokenization_canary = await validate_server_tokenization_canary(
                validation_client,
                config=config,
                messages=candidate_messages,
                expected_token_ids=canary_token_ids,
                dataset_index=selected_indices[0],
            )
        logger.info(
            "event=server_tokenization_canary_passed dataset_index=%s "
            "token_count=%s token_ids_sha256=%s",
            server_tokenization_canary["dataset_index"],
            server_tokenization_canary["token_count"],
            server_tokenization_canary["token_ids_sha256"],
        )
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    token_preflight_artifact = (
        standalone_preflight_path(config.output_path)
        if preflight_only
        else preflight_path(config.output_path)
    )
    metadata_artifact = (
        standalone_preflight_metadata_path(config.output_path)
        if preflight_only
        else metadata_path(config.output_path)
    )
    token_preflight_exists = token_preflight_artifact.exists()
    metadata_exists = metadata_artifact.exists()
    write_or_validate_json(
        token_preflight_artifact,
        preflight,
        resume=resume or (rebuild_preflight_cache and token_preflight_exists),
    )
    metadata = runtime_binding.build_metadata(
        MetadataBuildContext(
            config=config,
            dataset=dataset,
            prompts=prompts,
            effective_chat_protocol=effective_chat_protocol,
            model_manifest=model_manifest,
            server_environment=server_environment,
            client_environment=client_environment,
            server_tokenization_canary=server_tokenization_canary,
            preflight=preflight,
            selected_indices=selected_indices,
            preflight_only=preflight_only,
        )
    )
    metadata = write_or_validate_metadata(
        metadata_artifact,
        metadata,
        resume=resume or (rebuild_preflight_cache and metadata_exists),
    )
    logger.info(
        "event=run_started experiment_version=%s run_id=%s runtime_config_sha256=%s "
        "task_config_sha256=%s dataset_fingerprint=%s system_prompt_sha256=%s "
        "user_prompt_sha256=%s chat_protocol_kind=%s "
        "effective_chat_protocol_sha256=%s official_chat_template_sha256=%s "
        "model_manifest_sha256=%s "
        "server_environment_sha256=%s selection_mode=%s selected=%s "
        "positive=%s negative=%s concurrency=%s "
        "resume=%s",
        config.experiment_version,
        config.run_id,
        metadata["runtime_config"]["sha256"],
        metadata["task_config"]["sha256"],
        dataset._fingerprint,
        prompts.system_sha256,
        prompts.user_sha256,
        effective_chat_protocol["kind"],
        effective_chat_protocol_sha256,
        official_chat_template_sha256,
        config.model_manifest_sha256,
        None if server_environment is None else server_environment.sha256,
        config.selection_mode,
        len(selected_indices),
        config.positive_count,
        config.negative_count,
        config.concurrency,
        resume,
    )
    if preflight_only:
        logger.info(
            "event=preflight_only_finished run_id=%s selected=%s "
            "artifact=%s metadata=%s",
            config.run_id,
            len(selected_indices),
            token_preflight_artifact,
            metadata_artifact,
        )
        return Counter()

    if server_environment is None:
        raise RuntimeError("server environment validation was unexpectedly skipped")
    if client_environment is None or server_tokenization_canary is None:
        raise RuntimeError("client/server tokenizer compatibility was not validated")

    model_manifest_canonical_sha256 = canonical_json_sha256(model_manifest)
    artifact_context = DatasetArtifactContext(
        dataset=dataset,
        config=config,
        selected_indices=selected_indices,
        prompts=prompts,
        prompt_token_counts=prompt_token_counts,
        effective_chat_protocol_sha256=effective_chat_protocol_sha256,
        official_chat_template_sha256=official_chat_template_sha256,
        model_manifest_canonical_sha256=model_manifest_canonical_sha256,
        server_environment=server_environment,
        client_environment=client_environment,
        server_tokenization_canary_sha256=server_tokenization_canary[
            "token_ids_sha256"
        ],
        allowed_environment_bindings=metadata_environment_bindings(metadata),
    )
    existing_keys = runtime_binding.validate_resume_prefix(
        existing_rows,
        artifact_context,
    )

    selected_keys = {
        record_key(config.split, dataset[index][config.task.dataset.id_column])
        for index in selected_indices
    }
    unexpected_existing = existing_keys - selected_keys
    if unexpected_existing:
        raise ValueError(
            "existing output contains rows outside configured selection: "
            f"count={len(unexpected_existing)}"
        )
    total_selected = len(selected_indices)
    initial_completed = len(existing_rows)
    expected_new_results = total_selected - initial_completed
    if expected_new_results == 0:
        if not model_io_sample_path(config.output_path).is_file():
            raise FileNotFoundError("completed run is missing sample_io.json")
        logger.info(
            "event=run_already_complete run_id=%s selected=%s output=%s",
            config.run_id,
            total_selected,
            config.output_path,
        )
        return Counter()
    rows = runtime_binding.selected_rows(
        artifact_context,
        existing_keys=existing_keys,
    )
    queue_size = config.concurrency * config.queue_factor
    task_queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=queue_size)
    result_queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=queue_size)
    live_metrics = runtime_binding.create_live_metrics(config.project_root)
    async with httpx.AsyncClient(
        timeout=timeout, limits=limits, http2=config.http2
    ) as client:
        await wait_for_endpoint(
            client,
            config.base_url,
            config.served_model_name,
            str(server_environment.manifest["software"]["vllm"]["version"]),
        )
        logger.info(
            "event=endpoint_ready base_url=%s model=%s",
            config.base_url,
            config.served_model_name,
        )
        async with asyncio.TaskGroup() as task_group:
            producer_task = task_group.create_task(
                producer(
                    task_queue,
                    rows,
                    config.concurrency,
                    prompts,
                    add_line_numbers=config.task.prompt.add_line_numbers,
                )
            )
            worker_tasks = [
                task_group.create_task(
                    worker(
                        task_queue,
                        result_queue,
                        client,
                        config,
                        prepared_strategy,
                        artifact_adapter,
                        runtime_binding.recovery_policy,
                        tokenizer,
                    )
                )
                for _ in range(config.concurrency)
            ]
            writer_task = task_group.create_task(
                writer(
                    result_queue,
                    config.output_path,
                    worker_count=config.concurrency,
                    resume=resume,
                    flush_every=config.flush_every,
                    progress_every=config.progress_every,
                    expected_total=total_selected,
                    initial_completed=initial_completed,
                    initial_system_fingerprint=(
                        None
                        if not existing_rows
                        else str(existing_rows[0]["system_fingerprint"])
                    ),
                    logger=logger,
                    initial_results=existing_rows,
                    initial_metric_adapter=(
                        artifact_adapter.metric_record_from_artifact
                    ),
                    live_metrics=live_metrics,
                )
            )
        produced = producer_task.result()
        if produced != expected_new_results:
            raise RuntimeError(
                f"producer emitted {produced} rows, expected={expected_new_results}"
            )
        for worker_task in worker_tasks:
            if worker_task.result() is not None:
                raise RuntimeError("worker returned an unexpected value")
        counts = writer_task.result()
    unexpected_terminal_statuses = {
        status: count
        for status, count in counts.items()
        if count and status not in runtime_binding.successful_terminal_statuses
    }
    if unexpected_terminal_statuses:
        raise RuntimeError(
            "runtime binding rejected terminal inference statuses: "
            f"{unexpected_terminal_statuses}"
        )
    if not model_io_sample_path(config.output_path).is_file():
        raise FileNotFoundError("inference completed without sample_io.json")
    logger.info(
        "event=run_finished run_id=%s produced=%s skipped_existing=%s counts=%s output=%s",
        config.run_id,
        produced,
        len(existing_keys),
        json.dumps(dict(counts), sort_keys=True),
        config.output_path,
    )
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run configured vulnerability scoring against an online vLLM Chat API."
    )
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--rebuild-preflight-cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.resume and args.preflight_only:
        raise SystemExit("--resume and --preflight-only cannot be combined")
    if args.rebuild_preflight_cache and not args.preflight_only:
        raise SystemExit("--rebuild-preflight-cache requires --preflight-only")
    config = load_runtime_config(
        project_root=Path(args.project_root),
        config_path=Path(args.config),
        run_id=args.run_id,
    )
    client_log_path = (
        standalone_preflight_log_path(config.client_log_path)
        if args.preflight_only
        else config.client_log_path
    )
    logger = configure_logger(
        client_log_path,
        resume=args.resume
        or (args.rebuild_preflight_cache and client_log_path.is_file()),
    )
    try:
        asyncio.run(
            run(
                config,
                logger,
                resume=args.resume,
                preflight_only=args.preflight_only,
                rebuild_preflight_cache=args.rebuild_preflight_cache,
            )
        )
    except BaseException:
        logger.exception("event=run_failed run_id=%s", config.run_id)
        raise


if __name__ == "__main__":
    main()
