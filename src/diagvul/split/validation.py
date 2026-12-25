"""Shared release counts and exact retained-row validation.

Deletion policies and artifact publication stay with their owning workflows.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from datasets import DatasetDict

SPLITS = ("train", "valid", "test")


def dataset_counts(dataset: DatasetDict) -> dict[str, Any]:
    by_split: dict[str, Any] = {}
    label_total = Counter()
    for split in SPLITS:
        labels = Counter(bool(value) for value in dataset[split]["label"])
        label_total.update(labels)
        by_split[split] = {
            "rows": dataset[split].num_rows,
            "label": {"vul": labels[True], "nonvul": labels[False]},
        }
    return {
        "rows": sum(dataset[split].num_rows for split in SPLITS),
        "label": {"vul": label_total[True], "nonvul": label_total[False]},
        "split": by_split,
    }


def validate_round_trip(
    *,
    source: DatasetDict,
    output: DatasetDict,
    deleted_ids: set[int],
    batch_size: int = 256,
) -> None:
    if set(output) != set(SPLITS):
        raise ValueError("Round-trip output does not contain exactly train/valid/test.")
    output_ids: set[int] = set()
    source_ids: set[int] = set()
    for split in SPLITS:
        source_part = source[split]
        output_part = output[split]
        if output_part.column_names != source_part.column_names:
            raise ValueError(f"{split}: round-trip columns changed.")
        if output_part.features != source_part.features:
            raise ValueError(f"{split}: round-trip features changed.")
        keep_indices = [
            index
            for index, sample_id in enumerate(source_part["id"])
            if sample_id not in deleted_ids
        ]
        expected = source_part.select(keep_indices)
        if output_part.num_rows != expected.num_rows:
            raise ValueError(f"{split}: round-trip row count changed.")
        for start in range(0, expected.num_rows, batch_size):
            end = min(start + batch_size, expected.num_rows)
            if expected[start:end] != output_part[start:end]:
                raise ValueError(
                    f"{split}: a retained row changed during round trip at offset {start}."
                )
        source_ids.update(int(value) for value in source_part["id"])
        for sample_id, row_split in zip(
            output_part["id"], output_part["split"], strict=True
        ):
            if sample_id in output_ids:
                raise ValueError(f"Round-trip output contains duplicate ID={sample_id}.")
            if row_split != split:
                raise ValueError(
                    f"Round-trip ID={sample_id} has split={row_split!r} in {split}."
                )
            output_ids.add(sample_id)
    if source_ids - output_ids != deleted_ids or output_ids & deleted_ids:
        raise ValueError("Round-trip dataset difference is not exactly the deletion union.")
