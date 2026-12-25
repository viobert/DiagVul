from __future__ import annotations

from typing import Any, Iterable, TypeVar

from diagvul.annotate.modes import LABEL_FILTERS, label_matches


T = TypeVar("T")


def iter_dataset_rows(
    dataset: Any,
    *,
    start: int,
    limit: int | None,
    label_filter: str = "all",
) -> Iterable[dict[str, Any]]:
    if start < 0:
        raise ValueError(f"start must be >= 0, got {start}.")
    if label_filter not in LABEL_FILTERS:
        raise ValueError(f"Unsupported label_filter: {label_filter}")
    if start >= dataset.num_rows:
        return
    selected = 0
    for idx in range(start, dataset.num_rows):
        row = dict(dataset[idx])
        if not label_matches(row, label_filter):
            continue
        yield row
        selected += 1
        if limit is not None and selected >= limit:
            break


def chunks(rows: Iterable[T], size: int) -> Iterable[list[T]]:
    if size < 1:
        raise ValueError(f"chunk size must be >= 1, got {size}.")
    chunk: list[T] = []
    for row in rows:
        chunk.append(row)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk
