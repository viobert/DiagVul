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
    bad_code_reuse_contract,
)
from diagvul.clean.formatting import remove_comments_keep_layout
from diagvul.clean.lexical import canonical_hash


def _bad_text_issues(text: str) -> tuple[str, ...]:
    _, canonical_issues = canonical_hash(text)
    _, strip_issues = remove_comments_keep_layout(text)
    return tuple(dict.fromkeys([*canonical_issues, *strip_issues]))


def _bad_sample_issues(row: dict[str, Any]) -> dict[str, list[str]]:
    issues_by_field: dict[str, list[str]] = {}
    code_issues = _bad_text_issues(str(row["code"]))
    if code_issues:
        issues_by_field["code"] = list(code_issues)
    fixed_code = str(row.get("fixed_code") or "")
    if fixed_code.strip():
        fixed_issues = _bad_text_issues(fixed_code)
        if fixed_issues:
            issues_by_field["fixed_code"] = list(fixed_issues)
    return issues_by_field

def run_step2_1_bad_code(
    *,
    dataset_path: Path,
    output_path: Path,
    work_dir: Path,
    progress_every: int,
    progress_stream: TextIO | None,
) -> dict[str, Any]:
    require_new_outputs(output_path, output_path.parent / f"{output_path.name}_summary.json",
                        work_dir, input_paths=(dataset_path,))
    dataset = load_clean_input(dataset_path)
    work_dir.mkdir(parents=True, exist_ok=False)
    kept_records_path = work_dir / ".step2_1_kept.tmp.jsonl"
    dropped_records_path = work_dir / "dropped_bad_code_records.jsonl"

    total_by_source_label: Counter[tuple[str, str]] = Counter()
    bad_by_source_label: Counter[tuple[str, str]] = Counter()
    bad_issues: Counter[str] = Counter()
    kept_count = 0

    try:
        with kept_records_path.open("w", encoding="utf-8") as kept_handle, dropped_records_path.open(
            "w", encoding="utf-8"
        ) as dropped_handle:
            for idx, raw_row in enumerate(dataset):
                _progress(progress_stream, "clean_2_1_bad_code", idx, progress_every)
                row = dict(raw_row)
                _validate_sequential_id(row, idx)
                source = _source_name(str(row["source_id"]))
                label = _label_key(row["label"])
                _increment(total_by_source_label, source, label)

                issues_by_field = _bad_sample_issues(row)
                if issues_by_field:
                    _increment(bad_by_source_label, source, label)
                    for field, issues in issues_by_field.items():
                        for issue in issues:
                            bad_issues[f"{field}:{issue}"] += 1
                    _write_jsonl(
                        dropped_handle,
                        {
                            "id": idx,
                            "source_id": str(row["source_id"]),
                            "source": source,
                            "label": label,
                            "issues_by_field": issues_by_field,
                        },
                    )
                    continue

                row["id"] = kept_count
                kept_count += 1
                _write_jsonl(kept_handle, row)

        summary_path = output_path.parent / f"{output_path.name}_summary.json"
        dataset_out = _load_dataset_from_records(kept_records_path, output_path, summary_path)
    finally:
        if kept_records_path.exists():
            kept_records_path.unlink()

    summary = {
        "step": "2.1_bad_code_removal",
        "input_dataset": str(dataset_path),
        "output_dataset": str(output_path),
        "output_summary": str(summary_path),
        "input_rows": int(dataset.num_rows),
        "kept_rows": int(dataset_out.num_rows),
        "dropped_bad_code_rows": int(sum(bad_by_source_label.values())),
        "total_by_source_label": _counter_to_nested_dict(total_by_source_label),
        "bad_code_by_source_label": _counter_to_nested_dict(bad_by_source_label),
        "bad_code_issues": dict(sorted(bad_issues.items())),
        "dropped_records": str(dropped_records_path),
    }
    summary["reuse_contract"] = bad_code_reuse_contract(dataset_path, output_path)
    _write_json(work_dir / "summary.json", summary)
    return summary
