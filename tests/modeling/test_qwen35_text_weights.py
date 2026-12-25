from __future__ import annotations

import unittest

from diagvul.modeling.infer.qwen35_text_weights import (
    AuditedQwen35TextWeights,
    EXPECTED_QWEN35_9B_CHECKPOINT_COUNTS,
)


def complete_inventory() -> list[tuple[str, object]]:
    weights: list[tuple[str, object]] = [("lm_head.weight", object())]
    weights.extend(
        (f"model.language_model.synthetic_{index}", object())
        for index in range(
            EXPECTED_QWEN35_9B_CHECKPOINT_COUNTS["language_model"]
        )
    )
    weights.extend(
        (f"model.visual.synthetic_{index}", object())
        for index in range(EXPECTED_QWEN35_9B_CHECKPOINT_COUNTS["visual"])
    )
    weights.extend(
        (f"mtp.synthetic_{index}", object())
        for index in range(EXPECTED_QWEN35_9B_CHECKPOINT_COUNTS["mtp"])
    )
    return weights


class Qwen35TextWeightsTests(unittest.TestCase):
    def test_exact_inventory_is_mapped_and_non_text_weights_are_dropped(self) -> None:
        audited = AuditedQwen35TextWeights(complete_inventory())
        names = [name for name, _ in audited]
        self.assertEqual(names[0], "lm_head.weight")
        self.assertEqual(names[1], "model.synthetic_0")
        self.assertEqual(len(names), 427)
        self.assertEqual(audited.counts, EXPECTED_QWEN35_9B_CHECKPOINT_COUNTS)
        audited.assert_complete()

    def test_unknown_prefix_fails_closed(self) -> None:
        weights = complete_inventory()
        weights.insert(0, ("unexpected.weight", object()))
        with self.assertRaisesRegex(ValueError, "unsupported"):
            list(AuditedQwen35TextWeights(weights))

    def test_missing_tensor_fails_closed(self) -> None:
        weights = complete_inventory()
        weights.pop()
        with self.assertRaisesRegex(ValueError, "inventory mismatch"):
            list(AuditedQwen35TextWeights(weights))

    def test_partial_consumption_is_rejected(self) -> None:
        audited = AuditedQwen35TextWeights(complete_inventory())
        next(audited)
        with self.assertRaisesRegex(RuntimeError, "not consumed completely"):
            audited.assert_complete()

    def test_duplicate_raw_name_is_rejected(self) -> None:
        weights = complete_inventory()
        weights.insert(1, ("lm_head.weight", object()))
        with self.assertRaisesRegex(ValueError, "duplicate checkpoint"):
            list(AuditedQwen35TextWeights(weights))


if __name__ == "__main__":
    unittest.main()
