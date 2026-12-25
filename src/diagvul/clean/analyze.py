from __future__ import annotations

import shutil
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any, TextIO

from datasets import Dataset, load_dataset

from diagvul.clean.base import (
    REQUIRED_CLEAN_COLUMNS,
    _label_name,
    _progress,
    _source_name,
    _validate_sequential_id,
    _write_json,
    load_clean_input,
)
from diagvul.clean.defaults import DEFAULT_MAX_CODE_TOKENS, DEFAULT_MIN_CODE_TOKENS, DEFAULT_TOKENIZER
from diagvul.clean.lexical import canonical_hash
from diagvul.clean.paths import default_clean_summary_path, default_clean_work_dir
from diagvul.clean.tokenization import build_tokenizer, count_code_tokens
from diagvul.common.io import validate_dataset, write_summary
from diagvul.common.schema import FEATURES


def default_clean_output_path(dataset_path: Path) -> Path:
    return dataset_path.with_name(f"{dataset_path.name}_clean")


def _format_int(value: int) -> str:
    return f"{value:,}"


def _format_pct(numerator: int, denominator: int) -> str:
    pct = numerator / denominator * 100 if denominator else 0
    return f"{pct:.2f}%"


def _drop_decision(
    *,
    code: str,
    code_tokens: int,
    min_code_tokens: int,
    max_code_tokens: int,
) -> tuple[str | None, tuple[str, ...]]:
    _, issues = canonical_hash(code)
    if issues:
        return "invalid_code", issues
    if code_tokens < min_code_tokens:
        return "too_short", ()
    if code_tokens > max_code_tokens:
        return "too_long", ()
    return None, ()


def _write_report(
    *,
    path: Path,
    summary: dict[str, Any],
    dropped_by_source: Counter[str],
    dropped_reasons_by_source: dict[str, Counter[str]],
) -> None:
    sources = sorted(set(summary["total_by_source"]) | set(dropped_by_source))
    lines = [
        "# Clean Dataset Report",
        "",
        f"Input dataset: `{summary['input_dataset']}`",
        f"Tokenizer: `{summary['tokenizer']}`",
        f"Token range: `{summary['min_code_tokens']}..{summary['max_code_tokens']}`",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Input rows | {_format_int(summary['input_rows'])} |",
        f"| Dropped rows | {_format_int(summary['dropped_rows'])} |",
        f"| Kept rows | {_format_int(summary['kept_rows'])} |",
        "",
        "## Dropped Rows By Source",
        "",
        "| Source | Total Rows | Dropped Rows | Dropped Rate | Reasons |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for source in sources:
        total = int(summary["total_by_source"].get(source, 0))
        dropped = dropped_by_source[source]
        reasons = dropped_reasons_by_source.get(source, Counter())
        reason_text = ", ".join(f"{reason}:{count}" for reason, count in sorted(reasons.items()))
        if not reason_text:
            reason_text = "-"
        lines.append(
            f"| {source} | {_format_int(total)} | {_format_int(dropped)} | "
            f"{_format_pct(dropped, total)} | `{reason_text}` |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _scan_clean(
    *,
    dataset: Dataset,
    dropped_records_path: Path,
    kept_records_path: Path | None = None,
    tokenizer_name: str,
    min_code_tokens: int,
    max_code_tokens: int,
    progress_every: int,
    progress_stream: TextIO | None,
) -> tuple[dict[str, Any], Counter[str], dict[str, Counter[str]]]:
    if min_code_tokens < 0:
        raise ValueError("min_code_tokens must be >= 0.")
    if max_code_tokens < min_code_tokens:
        raise ValueError("max_code_tokens must be >= min_code_tokens.")

    tokenizer = build_tokenizer(tokenizer_name)
    kept_count = 0
    total_by_source: Counter[str] = Counter()
    total_by_label: Counter[str] = Counter()
    kept_by_source: Counter[str] = Counter()
    kept_by_label: Counter[str] = Counter()
    dropped_by_source: Counter[str] = Counter()
    dropped_by_label: Counter[str] = Counter()
    dropped_by_reason: Counter[str] = Counter()
    dropped_issues: Counter[str] = Counter()
    dropped_reasons_by_source: dict[str, Counter[str]] = defaultdict(Counter)

    dropped_records_path.parent.mkdir(parents=True, exist_ok=True)
    if kept_records_path is not None:
        kept_records_path.parent.mkdir(parents=True, exist_ok=True)

    with ExitStack() as stack:
        dropped_handle = stack.enter_context(dropped_records_path.open("w", encoding="utf-8"))
        kept_handle = (
            stack.enter_context(kept_records_path.open("w", encoding="utf-8"))
            if kept_records_path is not None
            else None
        )
        for idx, raw_row in enumerate(dataset):
            _progress(progress_stream, "clean", idx, progress_every)
            row = dict(raw_row)
            _validate_sequential_id(row, idx)
            source_id = str(row["source_id"])
            source = _source_name(source_id)
            label = _label_name(row["label"])
            code = str(row["code"])
            code_tokens = count_code_tokens(tokenizer, code)

            total_by_source[source] += 1
            total_by_label[label] += 1

            reason, issues = _drop_decision(
                code=code,
                code_tokens=code_tokens,
                min_code_tokens=min_code_tokens,
                max_code_tokens=max_code_tokens,
            )
            if reason is None:
                if kept_handle is not None:
                    item = dict(row)
                    item["id"] = kept_count
                    kept_handle.write(json.dumps(item, ensure_ascii=False))
                    kept_handle.write("\n")
                kept_count += 1
                kept_by_source[source] += 1
                kept_by_label[label] += 1
                continue

            dropped_by_source[source] += 1
            dropped_by_label[label] += 1
            dropped_by_reason[reason] += 1
            dropped_reasons_by_source[source][reason] += 1
            for issue in issues:
                dropped_issues[issue] += 1
            dropped_handle.write(
                json.dumps(
                    {
                        "id": idx,
                        "source_id": source_id,
                        "source": source,
                        "label": label,
                        "reason": reason,
                        "issues": list(issues),
                        "code_tokens": code_tokens,
                    },
                    ensure_ascii=False,
                )
            )
            dropped_handle.write("\n")

    summary = {
        "input_rows": dataset.num_rows,
        "kept_rows": kept_count,
        "dropped_rows": sum(dropped_by_reason.values()),
        "tokenizer": tokenizer_name,
        "min_code_tokens": min_code_tokens,
        "max_code_tokens": max_code_tokens,
        "total_by_source": dict(sorted(total_by_source.items())),
        "total_by_label": dict(total_by_label),
        "kept_by_source": dict(sorted(kept_by_source.items())),
        "kept_by_label": dict(kept_by_label),
        "dropped_by_source": dict(sorted(dropped_by_source.items())),
        "dropped_by_label": dict(dropped_by_label),
        "dropped_by_reason": dict(sorted(dropped_by_reason.items())),
        "dropped_lexical_issues": dict(sorted(dropped_issues.items())),
        "dropped_records": str(dropped_records_path),
    }
    return summary, dropped_by_source, dropped_reasons_by_source


def _save_jsonl_records(
    records_path: Path,
    output_path: Path,
    summary_path: Path,
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with records_path.open("r", encoding="utf-8") as handle:
        count = sum(1 for _ in handle)
    if count == 0:
        raise ValueError("Clean produced no records; refusing to save an empty dataset.")

    dataset = load_dataset("json", data_files=str(records_path), split="train", features=FEATURES)
    if dataset.num_rows != count:
        raise ValueError(f"Loaded row count mismatch: {dataset.num_rows} != {count}")

    validate_dataset(dataset)
    if output_path.exists():
        shutil.rmtree(output_path)
    dataset.save_to_disk(str(output_path))
    write_summary(dataset, summary_path)
    return count


def analyze_clean(
    *,
    dataset_path: Path,
    summary_path: Path,
    report_path: Path,
    dropped_records_path: Path,
    tokenizer_name: str = DEFAULT_TOKENIZER,
    min_code_tokens: int = DEFAULT_MIN_CODE_TOKENS,
    max_code_tokens: int = DEFAULT_MAX_CODE_TOKENS,
    progress_every: int = 100_000,
    progress_stream: TextIO | None = sys.stderr,
) -> dict[str, Any]:
    dataset_path = Path(dataset_path)
    dataset = load_clean_input(dataset_path)
    summary, dropped_by_source, dropped_reasons_by_source = _scan_clean(
        dataset=dataset,
        dropped_records_path=Path(dropped_records_path),
        tokenizer_name=tokenizer_name,
        min_code_tokens=min_code_tokens,
        max_code_tokens=max_code_tokens,
        progress_every=progress_every,
        progress_stream=progress_stream,
    )
    summary.update(
        {
            "input_dataset": str(dataset_path),
            "summary": str(summary_path),
            "report": str(report_path),
        }
    )
    _write_json(Path(summary_path), summary)
    _write_report(
        path=Path(report_path),
        summary=summary,
        dropped_by_source=dropped_by_source,
        dropped_reasons_by_source=dropped_reasons_by_source,
    )
    return summary


def apply_clean(
    *,
    dataset_path: Path,
    output_path: Path,
    work_dir: Path,
    summary_path: Path | None = None,
    report_path: Path | None = None,
    dropped_records_path: Path | None = None,
    tokenizer_name: str = DEFAULT_TOKENIZER,
    min_code_tokens: int = DEFAULT_MIN_CODE_TOKENS,
    max_code_tokens: int = DEFAULT_MAX_CODE_TOKENS,
    progress_every: int = 100_000,
    progress_stream: TextIO | None = sys.stderr,
) -> dict[str, Any]:
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)
    work_dir = Path(work_dir)
    summary_path = Path(summary_path) if summary_path else default_clean_summary_path(output_path)
    report_path = Path(report_path) if report_path else work_dir / "clean_report.md"
    dropped_records_path = (
        Path(dropped_records_path) if dropped_records_path else work_dir / "clean_dropped_records.jsonl"
    )

    if dataset_path.resolve() == output_path.resolve():
        raise ValueError("Clean output path must differ from input dataset path.")

    dataset = load_clean_input(dataset_path)
    work_dir.mkdir(parents=True, exist_ok=True)
    kept_records_path = work_dir / ".clean_kept_records.tmp.jsonl"
    try:
        summary, dropped_by_source, dropped_reasons_by_source = _scan_clean(
            dataset=dataset,
            dropped_records_path=dropped_records_path,
            kept_records_path=kept_records_path,
            tokenizer_name=tokenizer_name,
            min_code_tokens=min_code_tokens,
            max_code_tokens=max_code_tokens,
            progress_every=progress_every,
            progress_stream=progress_stream,
        )
        saved_rows = _save_jsonl_records(kept_records_path, output_path, summary_path)
    finally:
        if kept_records_path.exists():
            kept_records_path.unlink()
    if saved_rows != summary["kept_rows"]:
        raise ValueError(f"Saved rows mismatch: {saved_rows} != {summary['kept_rows']}")

    summary.update(
        {
            "input_dataset": str(dataset_path),
            "output_dataset": str(output_path),
            "output_summary": str(summary_path),
            "report": str(report_path),
        }
    )
    _write_json(work_dir / "clean_apply_summary.json", summary)
    _write_report(
        path=report_path,
        summary=summary,
        dropped_by_source=dropped_by_source,
        dropped_reasons_by_source=dropped_reasons_by_source,
    )
    return summary
