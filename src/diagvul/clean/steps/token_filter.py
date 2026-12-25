from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, TextIO

from diagvul.common.io import require_new_outputs

from diagvul.clean.base import (
    _counter_to_nested_dict,
    _increment,
    _label_key,
    _load_dataset_from_records,
    _progress,
    _source_name,
    _validate_sequential_id,
    _write_json,
    _write_jsonl,
    load_clean_input,
)
from diagvul.clean.defaults import TOKEN_BUCKETS
from diagvul.clean.paths import default_final_summary_path
from diagvul.clean.tokenization import build_tokenizer, count_code_tokens


def _bucket_name(token_count: int) -> str:
    for name, low, high in TOKEN_BUCKETS:
        if token_count >= low and (high is None or token_count < high):
            return name
    raise ValueError(f"Token count did not match any bucket: {token_count}")


def _quantile(sorted_values: list[int], q: float) -> int:
    if not sorted_values:
        return 0
    index = round((len(sorted_values) - 1) * q)
    return int(sorted_values[index])


def run_step2_3_token_filter(
    *,
    dataset_path: Path,
    output_path: Path,
    work_dir: Path,
    tokenizer_name: str,
    min_code_tokens: int,
    max_code_tokens: int,
    progress_every: int,
    progress_stream: TextIO | None,
) -> dict[str, Any]:
    if min_code_tokens < 0:
        raise ValueError("min_code_tokens must be >= 0")
    if max_code_tokens < min_code_tokens:
        raise ValueError("max_code_tokens must be >= min_code_tokens")

    require_new_outputs(output_path, output_path.parent / f"{output_path.name}_summary.json",
                        work_dir, input_paths=(dataset_path,))
    dataset = load_clean_input(dataset_path)
    tokenizer = build_tokenizer(tokenizer_name)
    work_dir.mkdir(parents=True, exist_ok=False)
    kept_records_path = work_dir / ".step2_3_kept.tmp.jsonl"
    dropped_records_path = work_dir / "dropped_token_filter_records.jsonl"
    token_records_path = work_dir / "token_count_records.jsonl"

    token_values: list[int] = []
    bucket_counts: Counter[str] = Counter()
    token_out_by_source_label: Counter[tuple[str, str]] = Counter()
    too_short_by_source_label: Counter[tuple[str, str]] = Counter()
    too_long_by_source_label: Counter[tuple[str, str]] = Counter()
    kept_by_source_label: Counter[tuple[str, str]] = Counter()
    total_by_source_label: Counter[tuple[str, str]] = Counter()
    kept_count = 0

    try:
        with kept_records_path.open("w", encoding="utf-8") as kept_handle, dropped_records_path.open(
            "w", encoding="utf-8"
        ) as dropped_handle, token_records_path.open("w", encoding="utf-8") as token_handle:
            for idx, raw_row in enumerate(dataset):
                _progress(progress_stream, "clean_2_3_token_filter", idx, progress_every)
                row = dict(raw_row)
                _validate_sequential_id(row, idx)
                source = _source_name(str(row["source_id"]))
                label = _label_key(row["label"])
                _increment(total_by_source_label, source, label)

                token_count = count_code_tokens(tokenizer, str(row["code"]))
                token_values.append(token_count)
                bucket_counts[_bucket_name(token_count)] += 1
                _write_jsonl(
                    token_handle,
                    {
                        "id": idx,
                        "source_id": str(row["source_id"]),
                        "source": source,
                        "label": label,
                        "code_tokens": token_count,
                    },
                )
                if token_count < min_code_tokens:
                    reason = "too_short"
                    _increment(token_out_by_source_label, source, label)
                    _increment(too_short_by_source_label, source, label)
                elif token_count > max_code_tokens:
                    reason = "too_long"
                    _increment(token_out_by_source_label, source, label)
                    _increment(too_long_by_source_label, source, label)
                else:
                    reason = None

                if reason is not None:
                    _write_jsonl(
                        dropped_handle,
                        {
                            "id": idx,
                            "source_id": str(row["source_id"]),
                            "source": source,
                            "label": label,
                            "reason": reason,
                            "code_tokens": token_count,
                        },
                    )
                    continue

                row["id"] = kept_count
                kept_count += 1
                _increment(kept_by_source_label, source, label)
                _write_jsonl(kept_handle, row)

        summary_path = default_final_summary_path(output_path)
        dataset_out = _load_dataset_from_records(kept_records_path, output_path, summary_path)
    finally:
        if kept_records_path.exists():
            kept_records_path.unlink()

    sorted_tokens = sorted(token_values)
    summary = {
        "step": "2.3_token_filter",
        "input_dataset": str(dataset_path),
        "output_dataset": str(output_path),
        "output_summary": str(summary_path),
        "input_rows": int(dataset.num_rows),
        "kept_rows": int(dataset_out.num_rows),
        "dropped_token_out_rows": int(sum(token_out_by_source_label.values())),
        "tokenizer": tokenizer_name,
        "min_code_tokens": min_code_tokens,
        "max_code_tokens": max_code_tokens,
        "token_quantiles": {
            "p25": _quantile(sorted_tokens, 0.25),
            "p50": _quantile(sorted_tokens, 0.50),
            "p75": _quantile(sorted_tokens, 0.75),
            "p97": _quantile(sorted_tokens, 0.97),
        },
        "token_bucket_counts": {name: int(bucket_counts[name]) for name, _, _ in TOKEN_BUCKETS},
        "total_by_source_label": _counter_to_nested_dict(total_by_source_label),
        "kept_by_source_label": _counter_to_nested_dict(kept_by_source_label),
        "token_out_by_source_label": _counter_to_nested_dict(token_out_by_source_label),
        "too_short_by_source_label": _counter_to_nested_dict(too_short_by_source_label),
        "too_long_by_source_label": _counter_to_nested_dict(too_long_by_source_label),
        "dropped_records": str(dropped_records_path),
        "token_count_records": str(token_records_path),
    }
    _write_json(work_dir / "summary.json", summary)
    return summary
