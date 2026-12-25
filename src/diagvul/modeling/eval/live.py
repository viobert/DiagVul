from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .metrics.binary import (
    CAPABILITY_BINARY_LABELS,
    CAPABILITY_BINARY_PROBABILITY,
    CAPABILITY_BINARY_RANKING_SCORE,
    BinaryBatch,
)
from .profiles import EvaluationProfile, evaluate_binary_profile


@dataclass
class LiveBinaryProvider:
    """Collect binary outcomes and compute only profile-selected live metrics."""

    profile: EvaluationProfile
    labels: list[bool] = field(default_factory=list)
    probabilities: list[float] = field(default_factory=list)
    ranking_scores: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.profile.require_capabilities(
            {
                CAPABILITY_BINARY_LABELS,
                CAPABILITY_BINARY_PROBABILITY,
                CAPABILITY_BINARY_RANKING_SCORE,
            }
        )

    def empty_snapshot(self) -> dict[str, float | None]:
        return {name: None for name in self.profile.display}

    def observe(
        self,
        *,
        label: bool,
        probability: float,
        ranking_score: float,
    ) -> None:
        if type(label) is not bool:
            raise TypeError("live binary label must be a boolean")
        if (
            isinstance(probability, bool)
            or not isinstance(probability, (int, float))
            or not math.isfinite(float(probability))
            or not 0.0 <= float(probability) <= 1.0
        ):
            raise ValueError("live binary probability must be finite and in [0, 1]")
        if (
            isinstance(ranking_score, bool)
            or not isinstance(ranking_score, (int, float))
            or not math.isfinite(float(ranking_score))
        ):
            raise ValueError("live binary ranking score must be finite")
        self.labels.append(label)
        self.probabilities.append(float(probability))
        self.ranking_scores.append(float(ranking_score))

    def add_record(
        self,
        record: Mapping[str, Any],
        *,
        label_field: str = "dataset_label",
        probability_field: str = "probability_vulnerable",
        ranking_score_field: str = "log_odds_vulnerable",
    ) -> None:
        label = record.get(label_field)
        probability = record.get(probability_field)
        ranking_score = record.get(ranking_score_field)
        if type(label) is not bool:
            raise TypeError(f"{label_field} must be a boolean")
        if isinstance(probability, bool) or not isinstance(probability, (int, float)):
            raise TypeError(f"{probability_field} must be numeric")
        if isinstance(ranking_score, bool) or not isinstance(
            ranking_score, (int, float)
        ):
            raise TypeError(f"{ranking_score_field} must be numeric")
        self.observe(
            label=label,
            probability=float(probability),
            ranking_score=float(ranking_score),
        )

    # ``add`` is the intentionally small interface used by the asynchronous
    # writer.  Keep ``add_record`` as the descriptive public spelling for code
    # that consumes artifact rows directly.
    def add(self, record: Mapping[str, Any]) -> None:
        self.add_record(record)

    def snapshot(self) -> dict[str, float | None]:
        if not self.labels or len(set(self.labels)) < 2:
            return self.empty_snapshot()
        batch = BinaryBatch(
            labels=np.asarray(self.labels, dtype=np.int8),
            probabilities=np.asarray(self.probabilities, dtype=np.float64),
            ranking_scores=np.asarray(self.ranking_scores, dtype=np.float64),
        )
        metrics = evaluate_binary_profile(batch, self.profile)
        return {name: metrics[name] for name in self.profile.display}
