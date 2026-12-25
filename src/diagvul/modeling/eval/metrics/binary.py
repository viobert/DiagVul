from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (  # type: ignore[import-untyped]
    average_precision_score,
    brier_score_loss,
    matthews_corrcoef,
)


CAPABILITY_BINARY_LABELS = "binary.labels"
CAPABILITY_BINARY_PROBABILITY = "binary.probability"
CAPABILITY_BINARY_RANKING_SCORE = "binary.ranking_score"


def _one_dimensional_array(
    value: Any,
    *,
    name: str,
    dtype: np.dtype[Any],
) -> np.ndarray:
    array = np.asarray(value, dtype=dtype)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    if len(array) == 0:
        raise ValueError(f"{name} must not be empty")
    result = array.copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class BinaryBatch:
    """Validated, evaluator-neutral inputs for binary metric kernels.

    Probabilities and ranking scores are independent capabilities. This matters
    for future inference strategies whose ranking score need not be the logit of
    the reported probability.
    """

    labels: np.ndarray
    probabilities: np.ndarray | None = None
    ranking_scores: np.ndarray | None = None

    def __post_init__(self) -> None:
        labels = _one_dimensional_array(
            self.labels, name="labels", dtype=np.dtype(np.int8)
        )
        if np.any((labels != 0) & (labels != 1)):
            raise ValueError("labels must contain only binary values 0 and 1")
        object.__setattr__(self, "labels", labels)

        probabilities = self.probabilities
        if probabilities is not None:
            probabilities = _one_dimensional_array(
                probabilities,
                name="probabilities",
                dtype=np.dtype(np.float64),
            )
            self._validate_length(probabilities, "probabilities")
            if not np.all(np.isfinite(probabilities)):
                raise ValueError("probabilities must all be finite")
            if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
                raise ValueError("probabilities must be in [0, 1]")
            object.__setattr__(self, "probabilities", probabilities)

        ranking_scores = self.ranking_scores
        if ranking_scores is not None:
            ranking_scores = _one_dimensional_array(
                ranking_scores,
                name="ranking_scores",
                dtype=np.dtype(np.float64),
            )
            self._validate_length(ranking_scores, "ranking_scores")
            if not np.all(np.isfinite(ranking_scores)):
                raise ValueError("ranking_scores must all be finite")
            object.__setattr__(self, "ranking_scores", ranking_scores)

    def _validate_length(self, values: np.ndarray, name: str) -> None:
        if len(values) != len(self.labels):
            raise ValueError(
                f"{name} length must equal labels length: "
                f"{len(values)} != {len(self.labels)}"
            )

    @property
    def sample_count(self) -> int:
        return len(self.labels)

    @property
    def capabilities(self) -> frozenset[str]:
        capabilities = {CAPABILITY_BINARY_LABELS}
        if self.probabilities is not None:
            capabilities.add(CAPABILITY_BINARY_PROBABILITY)
        if self.ranking_scores is not None:
            capabilities.add(CAPABILITY_BINARY_RANKING_SCORE)
        return frozenset(capabilities)

    def require_both_classes(self, metric_name: str) -> None:
        positive_count = int(self.labels.sum())
        if positive_count == 0 or positive_count == self.sample_count:
            raise ValueError(
                f"{metric_name} requires both positive and negative labels; "
                f"positive={positive_count}, "
                f"negative={self.sample_count - positive_count}"
            )

    def require_probabilities(self) -> np.ndarray:
        if self.probabilities is None:
            raise ValueError(
                f"missing required capability: {CAPABILITY_BINARY_PROBABILITY}"
            )
        return self.probabilities

    def require_ranking_scores(self) -> np.ndarray:
        if self.ranking_scores is None:
            raise ValueError(
                f"missing required capability: {CAPABILITY_BINARY_RANKING_SCORE}"
            )
        return self.ranking_scores


def stable_sigmoid(value: float) -> float:
    if value >= 0.0:
        exp_negative = math.exp(-value)
        return 1.0 / (1.0 + exp_negative)
    exp_positive = math.exp(value)
    return exp_positive / (1.0 + exp_positive)


def average_precision(batch: BinaryBatch) -> float:
    batch.require_both_classes("average precision")
    return float(average_precision_score(batch.labels, batch.require_ranking_scores()))


def matthews_correlation(batch: BinaryBatch, threshold: float) -> float:
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("decision threshold must be finite and in [0, 1]")
    predictions = (batch.require_probabilities() >= threshold).astype(np.int8)
    return float(matthews_corrcoef(batch.labels, predictions))


def brier_score(batch: BinaryBatch) -> float:
    return float(brier_score_loss(batch.labels, batch.require_probabilities()))


def curve_fnr_at_fpr(
    labels: np.ndarray,
    scores: np.ndarray,
    fpr_limit: float,
    *,
    score_name: str = "score",
) -> dict[str, Any]:
    """Return the best complete score-tie group under an FPR budget.

    This deliberately preserves the v3 evaluator semantics: interpolation is
    disabled and equal-score groups are never split.
    """

    if not math.isfinite(fpr_limit) or not 0.0 <= fpr_limit <= 1.0:
        raise ValueError("fpr_limit must be finite and in [0, 1]")
    parsed_labels = np.asarray(labels, dtype=np.int8)
    parsed_scores = np.asarray(scores, dtype=np.float64)
    positives = int(parsed_labels.sum())
    negatives = int(len(parsed_labels) - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("curve FNR@FPR requires both positive and negative labels")
    if len(parsed_labels) != len(parsed_scores) or len(parsed_labels) == 0:
        raise ValueError("labels and scores must be non-empty and have equal length")
    if not np.all(np.isfinite(parsed_scores)):
        raise ValueError("scores must all be finite")

    order = np.argsort(-parsed_scores, kind="stable")
    sorted_scores = parsed_scores[order]
    sorted_labels = parsed_labels[order]
    true_positives = 0
    false_positives = 0
    best: dict[str, Any] = {
        "threshold": None,
        "threshold_rule": "predict_none",
        "true_positives": 0,
        "false_positives": 0,
        "false_negatives": positives,
        "true_negatives": negatives,
        "fpr": 0.0,
        "fnr": 1.0,
    }

    index = 0
    while index < len(sorted_scores):
        next_index = index + 1
        while (
            next_index < len(sorted_scores)
            and sorted_scores[next_index] == sorted_scores[index]
        ):
            next_index += 1
        group_labels = sorted_labels[index:next_index]
        true_positives += int(group_labels.sum())
        false_positives += int(len(group_labels) - group_labels.sum())
        fpr = false_positives / negatives
        if fpr > fpr_limit:
            break
        fnr = (positives - true_positives) / positives
        if fnr < best["fnr"]:
            best = {
                "threshold": float(sorted_scores[index]),
                "threshold_rule": f"{score_name} >= threshold",
                "true_positives": true_positives,
                "false_positives": false_positives,
                "false_negatives": positives - true_positives,
                "true_negatives": negatives - false_positives,
                "fpr": float(fpr),
                "fnr": float(fnr),
            }
        index = next_index

    best.update(
        {
            "fpr_limit": float(fpr_limit),
            "false_positive_budget": math.floor(fpr_limit * negatives),
            "interpolation": "none",
            "score_ties": "included_or_excluded_as_complete_groups",
            "selection": "minimum_fnr_then_minimum_fpr",
            "score": score_name,
        }
    )
    return best


def tpr_at_fpr(batch: BinaryBatch, fpr_limit: float) -> float:
    point = curve_fnr_at_fpr(
        batch.labels,
        batch.require_ranking_scores(),
        fpr_limit,
        score_name="ranking_score",
    )
    return float(1.0 - point["fnr"])


def equal_frequency_ece(
    labels: np.ndarray,
    scores: np.ndarray,
    n_bins: int,
) -> dict[str, Any]:
    """Compute tie-preserving equal-frequency ECE using v3 semantics."""

    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins <= 0:
        raise ValueError("n_bins must be a positive integer")
    parsed_labels = np.asarray(labels, dtype=np.int8)
    parsed_scores = np.asarray(scores, dtype=np.float64)
    if len(parsed_labels) != len(parsed_scores) or len(parsed_labels) == 0:
        raise ValueError("labels and scores must be non-empty and have equal length")
    if not np.all(np.isfinite(parsed_scores)):
        raise ValueError("scores must all be finite")
    if np.any(parsed_scores < 0.0) or np.any(parsed_scores > 1.0):
        raise ValueError("ECE scores must be in [0, 1]")

    order = np.argsort(parsed_scores, kind="stable")
    sorted_scores = parsed_scores[order]
    group_starts = np.flatnonzero(np.r_[True, sorted_scores[1:] != sorted_scores[:-1]])
    group_ends = np.r_[group_starts[1:], len(order)]
    unique_group_count = len(group_starts)
    desired_bin_count = min(n_bins, unique_group_count)
    if desired_bin_count == 1:
        boundary_group_indices: list[int] = []
    else:
        cumulative_group_counts = group_ends[:-1]
        chosen_boundaries: set[int] = set()
        for bin_number in range(1, desired_bin_count):
            target = bin_number * len(order) / desired_bin_count
            distances = np.abs(cumulative_group_counts - target)
            boundary = int(np.argmin(distances)) + 1
            chosen_boundaries.add(boundary)
        boundary_group_indices = sorted(chosen_boundaries)

    group_slices: list[tuple[int, int]] = []
    previous_group = 0
    for boundary_group in [*boundary_group_indices, unique_group_count]:
        start = int(group_starts[previous_group])
        end = int(group_ends[boundary_group - 1])
        group_slices.append((start, end))
        previous_group = boundary_group

    bins: list[dict[str, Any]] = []
    weighted_error = 0.0
    for bin_index, (start, end) in enumerate(group_slices):
        indices = order[start:end]
        bin_scores = parsed_scores[indices]
        bin_labels = parsed_labels[indices]
        confidence = float(np.mean(bin_scores))
        observed_rate = float(np.mean(bin_labels))
        absolute_gap = abs(observed_rate - confidence)
        weighted_error += len(indices) * absolute_gap
        bins.append(
            {
                "index": bin_index,
                "count": int(len(indices)),
                "score_min": float(np.min(bin_scores)),
                "score_max": float(np.max(bin_scores)),
                "mean_score": confidence,
                "positive_rate": observed_rate,
                "absolute_gap": float(absolute_gap),
            }
        )
    return {
        "value": float(weighted_error / len(parsed_labels)),
        "requested_bins": n_bins,
        "actual_bins": len(bins),
        "strategy": "equal_frequency_nearest_boundary_without_splitting_ties",
        "score_ties": "never_split",
        "bins": bins,
    }


def ece(batch: BinaryBatch, n_bins: int) -> float:
    return float(
        equal_frequency_ece(
            batch.labels,
            batch.require_probabilities(),
            n_bins,
        )["value"]
    )
