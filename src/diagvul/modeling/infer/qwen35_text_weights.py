from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any


EXPECTED_QWEN35_9B_CHECKPOINT_COUNTS = {
    "lm_head": 1,
    "language_model": 426,
    "visual": 333,
    "mtp": 15,
}


class AuditedQwen35TextWeights(Iterator[tuple[str, Any]]):
    """One-shot, fail-closed text view over the frozen multimodal checkpoint."""

    def __init__(self, weights: Iterable[tuple[str, Any]]) -> None:
        self._weights = iter(weights)
        self._counts = {key: 0 for key in EXPECTED_QWEN35_9B_CHECKPOINT_COUNTS}
        self._raw_names: set[str] = set()
        self._runtime_names: set[str] = set()
        self._complete = False

    @property
    def counts(self) -> dict[str, int]:
        return dict(self._counts)

    def __iter__(self) -> AuditedQwen35TextWeights:
        return self

    def __next__(self) -> tuple[str, Any]:
        while True:
            try:
                name, tensor = next(self._weights)
            except StopIteration:
                self._complete = True
                self.assert_complete()
                raise
            if not isinstance(name, str) or not name:
                raise ValueError("checkpoint weight names must be non-empty strings")
            if name in self._raw_names:
                raise ValueError(f"duplicate checkpoint weight: {name}")
            self._raw_names.add(name)

            runtime_name: str | None
            if name == "lm_head.weight":
                bucket = "lm_head"
                runtime_name = name
            elif name.startswith("model.language_model."):
                bucket = "language_model"
                runtime_name = "model." + name.removeprefix(
                    "model.language_model."
                )
            elif name.startswith("model.visual."):
                bucket = "visual"
                runtime_name = None
            elif name.startswith("mtp."):
                bucket = "mtp"
                runtime_name = None
            else:
                raise ValueError(f"unsupported Qwen3.5 checkpoint weight: {name}")
            self._counts[bucket] += 1

            if runtime_name is None:
                continue
            if runtime_name in self._runtime_names:
                raise ValueError(
                    f"duplicate normalized Qwen3.5 runtime weight: {runtime_name}"
                )
            self._runtime_names.add(runtime_name)
            return runtime_name, tensor

    def assert_complete(self) -> None:
        if not self._complete:
            raise RuntimeError(
                "Qwen3.5 checkpoint iterator was not consumed completely"
            )
        if self._counts != EXPECTED_QWEN35_9B_CHECKPOINT_COUNTS:
            raise ValueError(
                "Qwen3.5 checkpoint tensor inventory mismatch: "
                f"expected={EXPECTED_QWEN35_9B_CHECKPOINT_COUNTS}, "
                f"actual={self._counts}"
            )
        expected_runtime_count = (
            EXPECTED_QWEN35_9B_CHECKPOINT_COUNTS["lm_head"]
            + EXPECTED_QWEN35_9B_CHECKPOINT_COUNTS["language_model"]
        )
        if len(self._runtime_names) != expected_runtime_count:
            raise ValueError(
                "Qwen3.5 normalized runtime tensor count mismatch: "
                f"expected={expected_runtime_count}, "
                f"actual={len(self._runtime_names)}"
            )


__all__ = [
    "AuditedQwen35TextWeights",
    "EXPECTED_QWEN35_9B_CHECKPOINT_COUNTS",
]
