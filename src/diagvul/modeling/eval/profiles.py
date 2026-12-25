from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any

import tomllib

from .metrics.binary import (
    CAPABILITY_BINARY_LABELS,
    CAPABILITY_BINARY_PROBABILITY,
    CAPABILITY_BINARY_RANKING_SCORE,
    BinaryBatch,
    average_precision,
    brier_score,
    ece,
    matthews_correlation,
    tpr_at_fpr,
)


PROFILE_SCHEMA_VERSION = "diagvul.evaluation-profile.v1"

AVERAGE_PRECISION = "binary.average_precision.v1"
MCC_AT_THRESHOLD = "binary.mcc_at_threshold.v1"
TPR_AT_FPR = "binary.tpr_at_fpr.v1"
BRIER = "binary.brier.v1"
ECE_EQUAL_FREQUENCY = "binary.ece_equal_frequency.v1"


@dataclass(frozen=True)
class MetricDefinition:
    metric_id: str
    required_capabilities: frozenset[str]
    output_keys: Callable[["EvaluationProfile"], tuple[str, ...]]
    compute: Callable[[BinaryBatch, "EvaluationProfile"], Mapping[str, float]]


@dataclass(frozen=True)
class EvaluationProfile:
    schema_version: str
    name: str
    metric_ids: tuple[str, ...]
    decision_threshold: float
    fpr_targets: tuple[float, ...]
    ece_bins: int
    display: tuple[str, ...]
    source_path: Path
    source_sha256: str

    @property
    def required_capabilities(self) -> frozenset[str]:
        required: set[str] = set()
        for metric_id in self.metric_ids:
            required.update(METRIC_REGISTRY[metric_id].required_capabilities)
        return frozenset(required)

    @property
    def output_keys(self) -> tuple[str, ...]:
        keys: list[str] = []
        for metric_id in self.metric_ids:
            keys.extend(METRIC_REGISTRY[metric_id].output_keys(self))
        return tuple(keys)

    def require_capabilities(self, available: Iterable[str]) -> None:
        parsed_available = frozenset(available)
        missing = self.required_capabilities - parsed_available
        if missing:
            raise ValueError(
                "evaluation profile is missing required capabilities: "
                + ", ".join(sorted(missing))
            )


def _constant_output_key(value: str) -> Callable[[EvaluationProfile], tuple[str, ...]]:
    def output_keys(_: EvaluationProfile) -> tuple[str, ...]:
        return (value,)

    return output_keys


def _decimal_component(value: float) -> str:
    rendered = format(Decimal(str(value)) * Decimal("100"), "f")
    rendered = rendered.rstrip("0").rstrip(".") if "." in rendered else rendered
    return rendered.replace("-", "minus_").replace(".", "_")


def fpr_output_key(fpr_target: float) -> str:
    if not math.isfinite(fpr_target) or not 0.0 <= fpr_target <= 1.0:
        raise ValueError("FPR target must be finite and in [0, 1]")
    return f"tpr_at_fpr_{_decimal_component(fpr_target)}_percent"


def _fpr_output_keys(profile: EvaluationProfile) -> tuple[str, ...]:
    return tuple(fpr_output_key(target) for target in profile.fpr_targets)


def _compute_average_precision(
    batch: BinaryBatch, _: EvaluationProfile
) -> Mapping[str, float]:
    return {"ap": average_precision(batch)}


def _compute_mcc(batch: BinaryBatch, profile: EvaluationProfile) -> Mapping[str, float]:
    return {"mcc": matthews_correlation(batch, profile.decision_threshold)}


def _compute_tpr_at_fpr(
    batch: BinaryBatch, profile: EvaluationProfile
) -> Mapping[str, float]:
    return {
        fpr_output_key(target): tpr_at_fpr(batch, target)
        for target in profile.fpr_targets
    }


def _compute_brier(batch: BinaryBatch, _: EvaluationProfile) -> Mapping[str, float]:
    return {"brier": brier_score(batch)}


def _compute_ece(batch: BinaryBatch, profile: EvaluationProfile) -> Mapping[str, float]:
    return {"ece": ece(batch, profile.ece_bins)}


METRIC_REGISTRY: Mapping[str, MetricDefinition] = MappingProxyType(
    {
        AVERAGE_PRECISION: MetricDefinition(
            metric_id=AVERAGE_PRECISION,
            required_capabilities=frozenset(
                {CAPABILITY_BINARY_LABELS, CAPABILITY_BINARY_RANKING_SCORE}
            ),
            output_keys=_constant_output_key("ap"),
            compute=_compute_average_precision,
        ),
        MCC_AT_THRESHOLD: MetricDefinition(
            metric_id=MCC_AT_THRESHOLD,
            required_capabilities=frozenset(
                {CAPABILITY_BINARY_LABELS, CAPABILITY_BINARY_PROBABILITY}
            ),
            output_keys=_constant_output_key("mcc"),
            compute=_compute_mcc,
        ),
        TPR_AT_FPR: MetricDefinition(
            metric_id=TPR_AT_FPR,
            required_capabilities=frozenset(
                {CAPABILITY_BINARY_LABELS, CAPABILITY_BINARY_RANKING_SCORE}
            ),
            output_keys=_fpr_output_keys,
            compute=_compute_tpr_at_fpr,
        ),
        BRIER: MetricDefinition(
            metric_id=BRIER,
            required_capabilities=frozenset(
                {CAPABILITY_BINARY_LABELS, CAPABILITY_BINARY_PROBABILITY}
            ),
            output_keys=_constant_output_key("brier"),
            compute=_compute_brier,
        ),
        ECE_EQUAL_FREQUENCY: MetricDefinition(
            metric_id=ECE_EQUAL_FREQUENCY,
            required_capabilities=frozenset(
                {CAPABILITY_BINARY_LABELS, CAPABILITY_BINARY_PROBABILITY}
            ),
            output_keys=_constant_output_key("ece"),
            compute=_compute_ece,
        ),
    }
)


def _check_keys(
    value: Mapping[str, Any],
    *,
    location: str,
    required: set[str],
) -> None:
    actual = set(value)
    missing = required - actual
    unknown = actual - required
    if missing or unknown:
        details: list[str] = []
        if missing:
            details.append(f"missing={sorted(missing)!r}")
        if unknown:
            details.append(f"unknown={sorted(unknown)!r}")
        raise ValueError(f"{location} keys are invalid: {'; '.join(details)}")


def _object(value: Any, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{location} must be a table")
    return value


def _string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{location} must be a non-empty string")
    return value


def _string_array(value: Any, location: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise TypeError(f"{location} must be a non-empty string array")
    parsed = tuple(_string(item, f"{location}[]") for item in value)
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"{location} must not contain duplicates")
    return parsed


def _finite_number(
    value: Any,
    location: str,
    *,
    minimum: float,
    maximum: float,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{location} must be numeric")
    parsed = float(value)
    if not math.isfinite(parsed) or not minimum <= parsed <= maximum:
        raise ValueError(f"{location} must be finite and in [{minimum}, {maximum}]")
    return parsed


def _fpr_targets(value: Any, location: str) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise TypeError(f"{location} must be a non-empty numeric array")
    parsed = tuple(
        _finite_number(item, f"{location}[]", minimum=0.0, maximum=1.0)
        for item in value
    )
    if tuple(sorted(set(parsed))) != parsed:
        raise ValueError(f"{location} must be strictly increasing and unique")
    return parsed


def _positive_integer(value: Any, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{location} must be a positive integer")
    return value


def load_evaluation_profile(path: Path) -> EvaluationProfile:
    resolved_path = path.resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"evaluation profile not found: {resolved_path}")
    raw_bytes = resolved_path.read_bytes()
    try:
        raw = tomllib.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(
            f"invalid evaluation profile TOML: {resolved_path}: {exc}"
        ) from exc
    _check_keys(
        raw,
        location="evaluation profile",
        required={"schema_version", "name", "metrics", "parameters", "live"},
    )
    schema_version = _string(raw["schema_version"], "schema_version")
    if schema_version != PROFILE_SCHEMA_VERSION:
        raise ValueError(f"unsupported evaluation profile schema: {schema_version!r}")
    metric_ids = _string_array(raw["metrics"], "metrics")
    unknown_metrics = set(metric_ids) - set(METRIC_REGISTRY)
    if unknown_metrics:
        raise ValueError("unknown metric IDs: " + ", ".join(sorted(unknown_metrics)))

    parameters = _object(raw["parameters"], "parameters")
    _check_keys(
        parameters,
        location="parameters",
        required={"decision_threshold", "fpr_targets", "ece_bins"},
    )
    live = _object(raw["live"], "live")
    _check_keys(live, location="live", required={"display"})
    profile = EvaluationProfile(
        schema_version=schema_version,
        name=_string(raw["name"], "name"),
        metric_ids=metric_ids,
        decision_threshold=_finite_number(
            parameters["decision_threshold"],
            "parameters.decision_threshold",
            minimum=0.0,
            maximum=1.0,
        ),
        fpr_targets=_fpr_targets(parameters["fpr_targets"], "parameters.fpr_targets"),
        ece_bins=_positive_integer(parameters["ece_bins"], "parameters.ece_bins"),
        display=_string_array(live["display"], "live.display"),
        source_path=resolved_path,
        source_sha256=hashlib.sha256(raw_bytes).hexdigest(),
    )
    output_keys = profile.output_keys
    if len(set(output_keys)) != len(output_keys):
        raise ValueError(
            "evaluation profile metrics produce duplicate output keys: "
            f"{output_keys!r}"
        )
    unknown_display = set(profile.display) - set(output_keys)
    if unknown_display:
        raise ValueError(
            "live.display contains unavailable metric outputs: "
            + ", ".join(sorted(unknown_display))
        )
    return profile


def evaluate_binary_profile(
    batch: BinaryBatch,
    profile: EvaluationProfile,
) -> dict[str, float]:
    """Evaluate a closed, prevalidated metric profile against one batch."""

    profile.require_capabilities(batch.capabilities)
    values: dict[str, float] = {}
    for metric_id in profile.metric_ids:
        computed = METRIC_REGISTRY[metric_id].compute(batch, profile)
        expected_keys = METRIC_REGISTRY[metric_id].output_keys(profile)
        if tuple(computed) != expected_keys:
            raise RuntimeError(
                f"metric {metric_id!r} returned unexpected keys: "
                f"expected={expected_keys!r}, actual={tuple(computed)!r}"
            )
        for key, value in computed.items():
            parsed = float(value)
            if not math.isfinite(parsed):
                raise ValueError(f"metric {metric_id!r} returned non-finite {key}")
            values[key] = parsed
    return values
