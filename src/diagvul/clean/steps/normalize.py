from __future__ import annotations

import shutil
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
from diagvul.clean.formatting import (
    ClangFormatter,
    finalize_normalized_text,
    format_files_parallel,
    lex_tokens,
    map_lines,
    prepare_text_for_normalization,
    token_lines,
)


def run_step2_2_normalize(
    *,
    dataset_path: Path,
    output_path: Path,
    work_dir: Path,
    clang_format_path: Path,
    batch_size: int,
    workers: int,
    max_format_bytes: int,
    progress_every: int,
    progress_stream: TextIO | None,
) -> dict[str, Any]:
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    if workers <= 0:
        raise ValueError("workers must be > 0")

    require_new_outputs(output_path, output_path.parent / f"{output_path.name}_summary.json",
                        work_dir, input_paths=(dataset_path,))
    dataset = load_clean_input(dataset_path)
    formatter = ClangFormatter(clang_format_path)
    work_dir.mkdir(parents=True, exist_ok=False)

    kept_records_path = work_dir / ".step2_2_normalized.tmp.jsonl"
    batch_dir = work_dir / ".clang_format_batch"
    line_map_records_path = work_dir / "line_map_records.jsonl"
    line_issue_records_path = work_dir / "line_annotation_issue_records.jsonl"
    failed_records_path = work_dir / "normalization_failed_records.jsonl"

    line_issue_by_source_label: Counter[tuple[str, str]] = Counter()
    line_issue_refs_by_source_label: Counter[tuple[str, str]] = Counter()
    line_rows_by_source_label: Counter[tuple[str, str]] = Counter()
    normalized_by_source_label: Counter[tuple[str, str]] = Counter()
    failures_by_reason: Counter[str] = Counter()
    skipped_format_reasons: Counter[str] = Counter()
    protected_range_rows = 0
    skipped_format_rows = 0
    kept_count = 0
    max_line_growth = {"id": None, "source_id": "", "before": 0, "after": 0}
    batch_rows: list[dict[str, Any]] = []

    try:
        with kept_records_path.open("w", encoding="utf-8") as kept_handle, line_map_records_path.open(
            "w", encoding="utf-8"
        ) as line_map_handle, line_issue_records_path.open("w", encoding="utf-8") as line_issue_handle, failed_records_path.open(
            "w", encoding="utf-8"
        ) as failed_handle:
            def process_batch() -> None:
                nonlocal kept_count
                nonlocal protected_range_rows
                nonlocal skipped_format_rows
                nonlocal max_line_growth
                if not batch_rows:
                    return
                if batch_dir.exists():
                    shutil.rmtree(batch_dir)
                batch_dir.mkdir(parents=True, exist_ok=True)

                format_paths: list[Path] = []
                for batch_index, item in enumerate(batch_rows):
                    code_path = batch_dir / f"{batch_index:06d}_code.cpp"
                    code_path.write_text(item["code_prepared"].guarded_text, encoding="utf-8")
                    item["code_path"] = code_path
                    if not item["code_prepared"].skip_clang_format:
                        format_paths.append(code_path)
                    fixed_prepared = item.get("fixed_prepared")
                    if fixed_prepared is not None:
                        fixed_path = batch_dir / f"{batch_index:06d}_fixed.cpp"
                        fixed_path.write_text(fixed_prepared.guarded_text, encoding="utf-8")
                        item["fixed_path"] = fixed_path
                        if not fixed_prepared.skip_clang_format:
                            format_paths.append(fixed_path)

                try:
                    format_files_parallel(
                        formatter=formatter,
                        paths=format_paths,
                        file_list_prefix=batch_dir / "files",
                        workers=workers,
                    )
                except Exception as exc:
                    for item in batch_rows:
                        failures_by_reason[type(exc).__name__] += 1
                        _write_jsonl(
                            failed_handle,
                            {
                                "id": item["idx"],
                                "source_id": str(item["row"]["source_id"]),
                                "source": item["source"],
                                "label": item["label"],
                                "stage": "clang_format_batch",
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            },
                        )
                    batch_rows.clear()
                    return

                for item in batch_rows:
                    idx = item["idx"]
                    row = item["row"]
                    source = item["source"]
                    label = item["label"]
                    code_prepared = item["code_prepared"]
                    code_norm = finalize_normalized_text(
                        code_prepared,
                        item["code_path"].read_text(encoding="utf-8"),
                    )
                    fixed_prepared = item.get("fixed_prepared")
                    fixed_norm = (
                        finalize_normalized_text(
                            fixed_prepared,
                            item["fixed_path"].read_text(encoding="utf-8"),
                        )
                        if fixed_prepared is not None
                        else None
                    )

                    code_ok = (
                        code_norm["token_sequence_equal"]
                        and not code_norm["strip_issues"]
                        and not code_norm["before_issues"]
                        and not code_norm["after_issues"]
                    )
                    fixed_ok = True
                    if fixed_norm is not None:
                        fixed_ok = (
                            fixed_norm["token_sequence_equal"]
                            and not fixed_norm["strip_issues"]
                            and not fixed_norm["before_issues"]
                            and not fixed_norm["after_issues"]
                        )
                    if not code_ok or not fixed_ok:
                        reason = "code_token_mismatch" if not code_ok else "fixed_code_token_mismatch"
                        failures_by_reason[reason] += 1
                        _write_jsonl(
                            failed_handle,
                            {
                                "id": idx,
                                "source_id": str(row["source_id"]),
                                "source": source,
                                "label": label,
                                "reason": reason,
                                "code_issues": {
                                    "strip": code_norm["strip_issues"],
                                    "before_lex": code_norm["before_issues"],
                                    "after_lex": code_norm["after_issues"],
                                    "mismatch_at": code_norm["mismatch_at"],
                                },
                                "fixed_code_issues": (
                                    {
                                        "strip": fixed_norm["strip_issues"],
                                        "before_lex": fixed_norm["before_issues"],
                                        "after_lex": fixed_norm["after_issues"],
                                        "mismatch_at": fixed_norm["mismatch_at"],
                                    }
                                    if fixed_norm is not None
                                    else None
                                ),
                            },
                        )
                        continue

                    original_lines = item["original_lines"]
                    mapped_lines: list[int] = []
                    comment_or_blank_lines: list[int] = []
                    unmapped_code_lines: list[int] = []
                    line_status = "not_applicable"
                    if original_lines:
                        _increment(line_rows_by_source_label, source, label)
                        original_tokens, _ = lex_tokens(str(row["code"]))
                        line_result = map_lines(
                            original_lines,
                            code_norm["before_tokens"],
                            code_norm["after_tokens"],
                            code_norm["output_to_original_line"],
                            token_lines(original_tokens),
                        )
                        mapped_lines = line_result["mapped_lines"]
                        comment_or_blank_lines = line_result["comment_or_blank_lines"]
                        unmapped_code_lines = line_result["unmapped_code_lines"]
                        if unmapped_code_lines:
                            line_status = "unmapped_code_line"
                        elif comment_or_blank_lines:
                            line_status = "ok_comment_or_blank_removed"
                        else:
                            line_status = "ok"
                        if comment_or_blank_lines:
                            _increment(line_issue_by_source_label, source, label)
                            _increment(
                                line_issue_refs_by_source_label,
                                source,
                                label,
                                len(comment_or_blank_lines),
                            )
                            _write_jsonl(
                                line_issue_handle,
                                {
                                    "id": idx,
                                    "source_id": str(row["source_id"]),
                                    "source": source,
                                    "label": label,
                                    "original_lines": original_lines,
                                    "comment_or_blank_lines": comment_or_blank_lines,
                                    "mapped_lines": mapped_lines,
                                },
                            )
                        if unmapped_code_lines:
                            failures_by_reason["unmapped_code_line"] += 1
                            _write_jsonl(
                                failed_handle,
                                {
                                    "id": idx,
                                    "source_id": str(row["source_id"]),
                                    "source": source,
                                    "label": label,
                                    "reason": "unmapped_code_line",
                                    "original_lines": original_lines,
                                    "unmapped_code_lines": unmapped_code_lines,
                                },
                            )
                            continue

                    if code_norm["protected_ranges"]:
                        protected_range_rows += 1
                    fixed_skipped = fixed_prepared is not None and fixed_prepared.skip_clang_format
                    if code_prepared.skip_clang_format or fixed_skipped:
                        skipped_format_rows += 1
                        for reason in code_prepared.skip_reasons:
                            skipped_format_reasons[f"code:{reason}"] += 1
                        if fixed_prepared is not None:
                            for reason in fixed_prepared.skip_reasons:
                                skipped_format_reasons[f"fixed_code:{reason}"] += 1
                    before_lines = len(str(row["code"]).splitlines())
                    after_lines = len(str(code_norm["formatted"]).splitlines())
                    if after_lines - before_lines > max_line_growth["after"] - max_line_growth["before"]:
                        max_line_growth = {
                            "id": idx,
                            "source_id": str(row["source_id"]),
                            "before": before_lines,
                            "after": after_lines,
                        }

                    row["id"] = kept_count
                    row["code"] = code_norm["formatted"]
                    if fixed_norm is not None:
                        row["fixed_code"] = fixed_norm["formatted"]
                    row["lines"] = mapped_lines
                    kept_count += 1
                    _increment(normalized_by_source_label, source, label)
                    _write_jsonl(kept_handle, row)
                    if original_lines:
                        _write_jsonl(
                            line_map_handle,
                            {
                                "id": idx,
                                "new_id": row["id"],
                                "source_id": str(row["source_id"]),
                                "source": source,
                                "label": label,
                                "original_lines": original_lines,
                                "mapped_lines": mapped_lines,
                                "comment_or_blank_lines": comment_or_blank_lines,
                                "line_status": line_status,
                            },
                        )
                batch_rows.clear()

            for idx, raw_row in enumerate(dataset):
                _progress(progress_stream, "clean_2_2_normalize", idx, progress_every)
                row = dict(raw_row)
                _validate_sequential_id(row, idx)
                source = _source_name(str(row["source_id"]))
                label = _label_key(row["label"])
                try:
                    original_lines = [int(value) for value in row.get("lines") or []]
                    code_prepared = prepare_text_for_normalization(
                        str(row["code"]),
                        max_format_bytes,
                        needs_tokens=bool(original_lines),
                    )
                    fixed_code = str(row.get("fixed_code") or "")
                    fixed_prepared = (
                        prepare_text_for_normalization(fixed_code, max_format_bytes)
                        if fixed_code.strip()
                        else None
                    )
                except Exception as exc:
                    failures_by_reason[type(exc).__name__] += 1
                    _write_jsonl(
                        failed_handle,
                        {
                            "id": idx,
                            "source_id": str(row["source_id"]),
                            "source": source,
                            "label": label,
                            "stage": "clang_format",
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    )
                    continue
                batch_rows.append(
                    {
                        "idx": idx,
                        "row": row,
                        "source": source,
                        "label": label,
                        "original_lines": original_lines,
                        "code_prepared": code_prepared,
                        "fixed_prepared": fixed_prepared,
                    }
                )
                if len(batch_rows) >= batch_size:
                    process_batch()
            process_batch()

        if failures_by_reason:
            raise RuntimeError(
                "Normalization produced blocking failures. "
                f"See {failed_records_path}; reasons={dict(failures_by_reason)}"
            )

        summary_path = output_path.parent / f"{output_path.name}_summary.json"
        dataset_out = _load_dataset_from_records(kept_records_path, output_path, summary_path)
    finally:
        if kept_records_path.exists():
            kept_records_path.unlink()
        if batch_dir.exists():
            shutil.rmtree(batch_dir)

    summary = {
        "step": "2.2_normalize",
        "input_dataset": str(dataset_path),
        "output_dataset": str(output_path),
        "output_summary": str(summary_path),
        "input_rows": int(dataset.num_rows),
        "normalized_rows": int(dataset_out.num_rows),
        "clang_format_path": str(formatter.path),
        "clang_format_version": formatter.version,
        "clang_format_style": formatter.style,
        "batch_size": batch_size,
        "workers": workers,
        "max_format_bytes": max_format_bytes,
        "normalized_by_source_label": _counter_to_nested_dict(normalized_by_source_label),
        "rows_with_lines_by_source_label": _counter_to_nested_dict(line_rows_by_source_label),
        "line_issue_by_source_label": _counter_to_nested_dict(line_issue_by_source_label),
        "line_issue_refs_by_source_label": _counter_to_nested_dict(line_issue_refs_by_source_label),
        "normalization_failures_by_reason": dict(sorted(failures_by_reason.items())),
        "protected_range_rows": protected_range_rows,
        "skipped_format_rows": skipped_format_rows,
        "skipped_format_reasons": dict(sorted(skipped_format_reasons.items())),
        "max_line_growth": max_line_growth,
        "line_map_records": str(line_map_records_path),
        "line_issue_records": str(line_issue_records_path),
        "failed_records": str(failed_records_path),
    }
    _write_json(work_dir / "summary.json", summary)
    return summary
