from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, TextIO

from datasets import Dataset

from diagvul.common.io import (load_hf_dataset, require_new_outputs, save_dataset,
                              validate_sequential_id as _validate_sequential_id)
from diagvul.clean.lexical import canonical_hash
from diagvul.dedup.policy import keep_key, label_name, source_name


REQUIRED_HASH_COLUMNS = {"id", "source_id", "code", "label", "lines", "cwe_id", "fixed_code"}


def default_hash_output_path(dataset_path: Path) -> Path:
    return dataset_path.with_name(f"{dataset_path.name}_hash_dedup")


def default_hash_summary_path(output_path: Path) -> Path:
    return output_path.parent / f"{output_path.name}_summary.json"


def default_hash_work_dir(dataset_path: Path) -> Path:
    return dataset_path.parent / "dedup" / "hash"


def load_hash_input(dataset_path: Path) -> Dataset:
    if not dataset_path.exists():
        raise FileNotFoundError(dataset_path)
    dataset = load_hf_dataset(dataset_path)
    missing = sorted(REQUIRED_HASH_COLUMNS - set(dataset.column_names))
    if missing:
        raise ValueError(f"Missing required columns for hash dedup: {missing}")
    return dataset


def _progress(stream: TextIO | None, label: str, idx: int, progress_every: int) -> None:
    if stream is not None and progress_every and idx and idx % progress_every == 0:
        print(f"{label}={idx}", file=stream, flush=True)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def apply_hash_dedup(
    *,
    dataset_path: Path,
    output_path: Path,
    work_dir: Path,
    summary_path: Path | None = None,
    progress_every: int = 100_000,
    progress_stream: TextIO | None = sys.stderr,
) -> dict[str, Any]:
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)
    work_dir = Path(work_dir)
    summary_path = Path(summary_path) if summary_path else default_hash_summary_path(output_path)

    if dataset_path.resolve() == output_path.resolve():
        raise ValueError("Hash dedup output path must differ from input dataset path.")

    dropped_path = work_dir / "hash_dedup_dropped_records.jsonl"
    kept_path = work_dir / "hash_dedup_kept_ids.jsonl"
    apply_summary_path = work_dir / "hash_dedup_apply_summary.json"
    require_new_outputs(output_path, summary_path, dropped_path, kept_path, apply_summary_path,
                        input_paths=(dataset_path,))
    dataset = load_hash_input(dataset_path)
    work_dir.mkdir(parents=True, exist_ok=True)

    best_by_hash: dict[str, tuple[tuple[Any, ...], int, str, str, str]] = {}
    label_counts_by_hash: dict[str, Counter[str]] = {}
    invalid_by_source: Counter[str] = Counter()
    invalid_by_reason: Counter[str] = Counter()
    invalid_dropped_by_label: Counter[str] = Counter()
    valid_rows = 0

    for idx, raw_row in enumerate(dataset):
        _progress(progress_stream, "pass1", idx, progress_every)
        row = dict(raw_row)
        _validate_sequential_id(row, idx)
        source = source_name(str(row["source_id"]))
        label = label_name(row["label"])
        digest, issues = canonical_hash(str(row["code"]))
        if issues:
            invalid_by_source[source] += 1
            invalid_dropped_by_label[label] += 1
            for issue in set(issues):
                invalid_by_reason[issue] += 1
            continue

        valid_rows += 1
        label_counts_by_hash.setdefault(digest, Counter())[label] += 1
        key = keep_key(row)
        current = best_by_hash.get(digest)
        if current is None or key < current[0]:
            best_by_hash[digest] = (key, idx, str(row["source_id"]), source, label)

    kept_ids = {item[1] for item in best_by_hash.values()}
    duplicate_dropped_by_source: Counter[str] = Counter()
    duplicate_dropped_by_label: Counter[str] = Counter()
    cross_label_nonvul_dropped = 0

    def kept_records() -> Iterable[dict[str, Any]]:
        nonlocal cross_label_nonvul_dropped
        with dropped_path.open("w", encoding="utf-8") as dropped_handle:
            with kept_path.open("w", encoding="utf-8") as kept_handle:
                for idx, raw_row in enumerate(dataset):
                    _progress(progress_stream, "pass2", idx, progress_every)
                    row = dict(raw_row)
                    source = source_name(str(row["source_id"]))
                    label = label_name(row["label"])
                    digest, issues = canonical_hash(str(row["code"]))
                    if issues:
                        dropped_handle.write(
                            json.dumps(
                                {
                                    "id": idx,
                                    "source_id": row["source_id"],
                                    "source": source,
                                    "label": label,
                                    "reason": "invalid_code",
                                    "issues": list(issues),
                                },
                                ensure_ascii=False,
                            )
                        )
                        dropped_handle.write("\n")
                        continue
                    if idx in kept_ids:
                        kept_handle.write(
                            json.dumps(
                                {
                                    "old_id": idx,
                                    "source_id": row["source_id"],
                                    "source": source,
                                    "label": label,
                                    "hash": digest,
                                },
                                ensure_ascii=False,
                            )
                        )
                        kept_handle.write("\n")
                        yield row
                        continue

                    kept = best_by_hash[digest]
                    duplicate_dropped_by_source[source] += 1
                    duplicate_dropped_by_label[label] += 1
                    if label == "nonvul" and label_counts_by_hash[digest]["vul"]:
                        cross_label_nonvul_dropped += 1
                    dropped_handle.write(
                        json.dumps(
                            {
                                "id": idx,
                                "source_id": row["source_id"],
                                "source": source,
                                "label": label,
                                "reason": "hash_duplicate",
                                "hash": digest,
                                "kept_id": kept[1],
                                "kept_source_id": kept[2],
                                "kept_source": kept[3],
                                "kept_label": kept[4],
                            },
                            ensure_ascii=False,
                        )
                    )
                    dropped_handle.write("\n")

    saved_rows = save_dataset(kept_records(), output_path, summary_path=summary_path).num_rows
    if saved_rows != len(kept_ids):
        raise ValueError(f"Saved rows mismatch: {saved_rows} != {len(kept_ids)}")

    summary = {
        "input_dataset": str(dataset_path),
        "output_dataset": str(output_path),
        "output_summary": str(summary_path),
        "input_rows": dataset.num_rows,
        "invalid_rows_removed": sum(invalid_by_source.values()),
        "valid_rows": valid_rows,
        "unique_hashes": len(best_by_hash),
        "output_rows": saved_rows,
        "hash_duplicate_rows_removed": valid_rows - saved_rows,
        "total_rows_removed": dataset.num_rows - saved_rows,
        "invalid_by_source": dict(sorted(invalid_by_source.items())),
        "invalid_by_reason": dict(sorted(invalid_by_reason.items())),
        "invalid_dropped_by_label": dict(invalid_dropped_by_label),
        "duplicate_dropped_by_source": dict(sorted(duplicate_dropped_by_source.items())),
        "duplicate_dropped_by_label": dict(duplicate_dropped_by_label),
        "cross_label_nonvul_dropped": cross_label_nonvul_dropped,
        "dropped_records": str(dropped_path),
        "kept_ids": str(kept_path),
    }
    _write_json(apply_summary_path, summary)
    return summary
