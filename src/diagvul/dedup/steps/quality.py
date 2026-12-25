from __future__ import annotations

import json
import re
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TextIO

from diagvul.common.io import (require_new_outputs, save_dataset,
                              validate_sequential_id as _validate_sequential_id)
from diagvul.common.reporting import nested_source_label as _nested_source_label
from diagvul.common.reporting import progress_line, upsert_markdown_section
from diagvul.dedup.policy import label_name, source_name
from diagvul.dedup.steps.hash import load_hash_input
from diagvul.dedup.steps.syntax import load_parse_rows as _load_parse_rows


QUALITY_SUMMARY_FILENAME = "parse_quality_filter_summary.json"
QUALITY_DROPPED_FILENAME = "parse_quality_dropped_records.jsonl"

CONTROL_AT_TOP_RE = re.compile(
    r"^(?:if|for|while|switch|return|break|continue|goto|else|do|case|default)\b"
)
BAD_START_RE = re.compile(r"^[},;]")
UPPER_MACRO_CALL_RE = re.compile(r"\b[A-Z_][A-Z0-9_]{2,}\s*\(")
PREPROCESSOR_OPEN_RE = re.compile(r"^\s*#\s*(if|ifdef|ifndef)\b")
PREPROCESSOR_ELSE_RE = re.compile(r"^\s*#\s*(else|elif)\b")
PREPROCESSOR_END_RE = re.compile(r"^\s*#\s*endif\b")
PREPROCESSOR_LINE_RE = re.compile(r"^\s*#")

HIGH_CONF_FLAGS = (
    "unbalanced_brace",
    "top_level_control_statement",
    "dangling_preprocessor",
    "unclosed_preprocessor",
    "bad_start_token",
)


def default_quality_work_dir(dataset_path: Path) -> Path:
    return Path(dataset_path).parent / "dedup" / "quality"


def default_quality_output_path(dataset_path: Path) -> Path:
    return Path(dataset_path).with_name(f"{Path(dataset_path).name}_quality_filtered")


def default_quality_summary_path(output_path: Path) -> Path:
    return Path(output_path).parent / f"{Path(output_path).name}_summary.json"


def _progress(stream: TextIO | None, label: str, idx: int, progress_every: int) -> None:
    if stream is not None and progress_every and idx and idx % progress_every == 0:
        print(f"{label}={idx}", file=stream, flush=True)


def _mask_literals_and_comments(code: str) -> str:
    chars: list[str] = []
    i = 0
    length = len(code)
    while i < length:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < length else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < length and code[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i < length - 1:
                if code[i] == "\n":
                    chars.append("\n")
                if code[i] == "*" and code[i + 1] == "/":
                    i += 2
                    break
                i += 1
            else:
                i = length
            continue
        if ch in {"'", '"'}:
            quote = ch
            chars.append(" ")
            i += 1
            escaped = False
            while i < length:
                current = code[i]
                if current == "\n":
                    chars.append("\n")
                    i += 1
                    escaped = False
                    continue
                if escaped:
                    escaped = False
                    i += 1
                    continue
                if current == "\\":
                    escaped = True
                    i += 1
                    continue
                if current == quote:
                    i += 1
                    break
                i += 1
            continue
        chars.append(ch)
        i += 1
    return "".join(chars)


def _balance_flags(masked_code: str) -> dict[str, bool]:
    balances = {"{": 0, "(": 0, "[": 0}
    negative = {"{": False, "(": False, "[": False}
    pairs = {"}": "{", ")": "(", "]": "["}
    for ch in masked_code:
        if ch in balances:
            balances[ch] += 1
        elif ch in pairs:
            open_ch = pairs[ch]
            balances[open_ch] -= 1
            if balances[open_ch] < 0:
                negative[open_ch] = True
    return {
        "unbalanced_brace": negative["{"] or balances["{"] != 0,
        "unbalanced_paren": negative["("] or balances["("] != 0,
        "unbalanced_bracket": negative["["] or balances["["] != 0,
    }


def _preprocessor_flags(lines: list[str]) -> dict[str, bool]:
    stack = 0
    dangling = False
    for line in lines:
        if PREPROCESSOR_OPEN_RE.match(line):
            stack += 1
        elif PREPROCESSOR_END_RE.match(line):
            if stack == 0:
                dangling = True
            else:
                stack -= 1
        elif PREPROCESSOR_ELSE_RE.match(line) and stack == 0:
            dangling = True
    return {
        "dangling_preprocessor": dangling,
        "unclosed_preprocessor": stack > 0,
    }


def _first_significant_line(lines: list[str]) -> str:
    for line in lines:
        stripped = line.strip()
        if not stripped or PREPROCESSOR_LINE_RE.match(stripped):
            continue
        return stripped
    return ""


def _has_top_level_control_statement(lines: list[str]) -> bool:
    brace_depth = 0
    for line in lines:
        stripped = line.strip()
        if not stripped or PREPROCESSOR_LINE_RE.match(stripped):
            continue
        if brace_depth == 0 and CONTROL_AT_TOP_RE.match(stripped):
            return True
        for ch in stripped:
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth = max(0, brace_depth - 1)
    return False


def classify_parse_error_code(code: str) -> dict[str, Any]:
    masked = _mask_literals_and_comments(code)
    lines = masked.splitlines()
    first_significant = _first_significant_line(lines)

    flags = {
        **_balance_flags(masked),
        **_preprocessor_flags(lines),
        "top_level_control_statement": _has_top_level_control_statement(lines),
        "bad_start_token": bool(first_significant and BAD_START_RE.match(first_significant)),
    }
    macro_clues = {
        "preprocessor": any(PREPROCESSOR_LINE_RE.match(line) for line in lines),
        "uppercase_macro_call": bool(UPPER_MACRO_CALL_RE.search(masked)),
        "kernel_iomem_macro": "__iomem" in code or "__user" in code or "__force" in code,
        "token_paste": "##" in code,
    }
    hard_flags = [name for name in HIGH_CONF_FLAGS if flags.get(name)]
    return {
        "high_conf_incomplete": bool(hard_flags),
        "hard_flags": hard_flags,
        "flags": flags,
        "macro_clues": macro_clues,
        "first_significant": first_significant[:160],
    }


def _nested_status_label(counter: dict[str, Counter[str]]) -> dict[str, dict[str, int]]:
    return {
        status: dict(sorted(counts.items()))
        for status, counts in sorted(counter.items())
    }


def _write_quality_report(path: Path, summary: dict[str, Any]) -> None:
    total_dropped = int(summary["dropped_rows"])
    reason_lines = [
        progress_line(reason, count, total_dropped)
        for reason, count in sorted(summary["dropped_by_reason"].items())
    ]
    label_lines = [
        progress_line(label, count, total_dropped)
        for label, count in sorted(summary["dropped_by_label"].items())
    ]
    flag_total = int(summary["vul_high_conf_dropped"])
    flag_lines = [
        progress_line(flag, count, flag_total)
        for flag, count in sorted(summary["vul_high_conf_flags"].items())
    ]

    lines = [
        "## Parse quality 过滤",
        "",
        f"- Dataset: `{summary['dataset']}`",
        f"- Syntax dir: `{summary['syntax_dir']}`",
        f"- Output: `{summary['output']}`",
        f"- Dropped records: `{summary['dropped_records']}`",
        f"- Input rows: {summary['input_rows']:,}",
        f"- Output rows: {summary['output_rows']:,}",
        "",
        "### 删除策略",
        "",
        "- `parse_status=error` 的 `non-vul` 全部删除。",
        "- `parse_status=error` 的 `vul` 只删除高置信不完整/错误代码。",
        "- `parse_status=too_large` 或 `parser_lang=skipped` 的 `non-vul` 删除，`vul` 保留。",
        "",
        "高置信 `vul` 删除规则为：大括号不平衡、顶层控制流语句、悬挂预处理条件块、未闭合预处理条件块、明显异常起始 token。",
        "",
        "### 删除原因",
        "",
        "```text",
        *reason_lines,
        "```",
        "",
        "### Label Impact",
        "",
        "```text",
        *label_lines,
        "```",
        "",
        "### Vul 高置信触发规则",
        "",
    ]
    if flag_lines:
        lines.extend(["```text", *flag_lines, "```"])
    else:
        lines.append("本次没有删除 `vul` parse error 高置信不完整样本。")

    upsert_markdown_section(
        path,
        "dedup.quality",
        "\n".join(lines),
        title="# DiagVul 去重报告",
    )


def apply_parse_quality_filter(
    *,
    dataset_path: Path,
    syntax_dir: Path,
    output_path: Path | None = None,
    work_dir: Path | None = None,
    summary_path: Path | None = None,
    report_path: Path | None = None,
    dry_run: bool = False,
    progress_every: int = 100_000,
    progress_stream: TextIO | None = sys.stderr,
) -> dict[str, Any]:
    dataset_path = Path(dataset_path)
    output_path = Path(output_path) if output_path else default_quality_output_path(dataset_path)
    work_dir = Path(work_dir) if work_dir else default_quality_work_dir(dataset_path)
    summary_path = Path(summary_path) if summary_path else default_quality_summary_path(output_path)
    report_path = Path(report_path) if report_path else Path("docs/mainline/dedup/dedup_report.md")
    dropped_path = work_dir / QUALITY_DROPPED_FILENAME

    if dataset_path.resolve() == output_path.resolve():
        raise ValueError("Quality filter output path must differ from input dataset path.")

    if not dry_run:
        require_new_outputs(output_path, summary_path, dropped_path, work_dir / QUALITY_SUMMARY_FILENAME,
                            input_paths=(dataset_path, Path(syntax_dir)))

    dataset = load_hash_input(dataset_path)
    parse_rows = _load_parse_rows(Path(syntax_dir), dataset)

    drop_ids: set[int] = set()
    drop_records: dict[int, dict[str, Any]] = {}
    dropped_by_reason: Counter[str] = Counter()
    dropped_by_label: Counter[str] = Counter()
    dropped_by_source: Counter[str] = Counter()
    dropped_by_source_label: Counter[tuple[str, str]] = Counter()
    parse_status_by_label: dict[str, Counter[str]] = {}
    parser_lang_by_label: dict[str, Counter[str]] = {}
    vul_high_conf_flags: Counter[str] = Counter()
    macro_clues_on_kept_vul_error: Counter[str] = Counter()
    kept_parse_error_by_label: Counter[str] = Counter()
    unknown_parse_status_by_label: Counter[str] = Counter()

    for idx, raw_row in enumerate(dataset):
        _progress(progress_stream, "quality_filter_scanned", idx, progress_every)
        row = dict(raw_row)
        _validate_sequential_id(row, idx)
        parse_row = parse_rows[idx]
        status = str(parse_row["parse_status"])
        parser_lang = str(parse_row["parser_lang"])
        label = label_name(row["label"])
        source = source_name(str(row["source_id"]))
        parse_status_by_label.setdefault(status, Counter())[label] += 1
        parser_lang_by_label.setdefault(parser_lang, Counter())[label] += 1

        reason = ""
        classifier: dict[str, Any] | None = None
        if status == "error":
            if label == "nonvul":
                reason = "parse_error_nonvul"
            else:
                classifier = classify_parse_error_code(str(row["code"]))
                if classifier["high_conf_incomplete"]:
                    reason = "parse_error_vul_high_conf_incomplete"
                    for flag in classifier["hard_flags"]:
                        vul_high_conf_flags[flag] += 1
                else:
                    kept_parse_error_by_label[label] += 1
                    for clue, present in classifier["macro_clues"].items():
                        if present:
                            macro_clues_on_kept_vul_error[clue] += 1
        elif status == "too_large" or parser_lang == "skipped":
            if label == "nonvul":
                reason = "too_large_or_skipped_nonvul"
        elif status not in {"ok", "empty_tokens", "timeout"}:
            unknown_parse_status_by_label[label] += 1

        if not reason:
            continue

        drop_ids.add(idx)
        dropped_by_reason[reason] += 1
        dropped_by_label[label] += 1
        dropped_by_source[source] += 1
        dropped_by_source_label[(source, label)] += 1
        record = {
            "id": idx,
            "source_id": row["source_id"],
            "source": source,
            "label": label,
            "reason": reason,
            "parse_status": status,
            "parser_lang": parser_lang,
            "error_count": int(parse_row["error_count"]),
            "missing_count": int(parse_row["missing_count"]),
            "token_count": int(parse_row["token_count"]),
        }
        if classifier is not None:
            record.update(
                {
                    "quality_flags": classifier["flags"],
                    "hard_flags": classifier["hard_flags"],
                    "macro_clues": classifier["macro_clues"],
                    "first_significant": classifier["first_significant"],
                }
            )
        drop_records[idx] = record

    summary = {
        "dataset": str(dataset_path),
        "syntax_dir": str(syntax_dir),
        "output": str(output_path),
        "output_summary": str(summary_path),
        "work_dir": str(work_dir),
        "dropped_records": str(dropped_path),
        "report": str(report_path),
        "dry_run": dry_run,
        "input_rows": dataset.num_rows,
        "dropped_rows": len(drop_ids),
        "output_rows": dataset.num_rows - len(drop_ids),
        "dropped_by_reason": dict(sorted(dropped_by_reason.items())),
        "dropped_by_label": dict(sorted(dropped_by_label.items())),
        "dropped_by_source": dict(sorted(dropped_by_source.items())),
        "dropped_by_source_label": _nested_source_label(dropped_by_source_label),
        "parse_status_by_label": _nested_status_label(parse_status_by_label),
        "parser_lang_by_label": _nested_status_label(parser_lang_by_label),
        "vul_high_conf_dropped": int(dropped_by_reason["parse_error_vul_high_conf_incomplete"]),
        "vul_high_conf_flags": dict(sorted(vul_high_conf_flags.items())),
        "kept_parse_error_by_label": dict(sorted(kept_parse_error_by_label.items())),
        "macro_clues_on_kept_vul_error": dict(sorted(macro_clues_on_kept_vul_error.items())),
        "unknown_parse_status_by_label": dict(sorted(unknown_parse_status_by_label.items())),
        "policy": {
            "parse_error_nonvul": "drop_all",
            "parse_error_vul": "drop_only_high_conf_incomplete",
            "too_large_or_skipped_nonvul": "drop_all",
            "too_large_or_skipped_vul": "keep",
            "high_conf_flags": list(HIGH_CONF_FLAGS),
            "paren_or_bracket_unbalance": "record_only_not_drop_trigger",
        },
    }

    if dry_run:
        return summary

    work_dir.mkdir(parents=True, exist_ok=True)

    def kept_records() -> Iterable[dict[str, Any]]:
        with dropped_path.open("w", encoding="utf-8") as handle:
            for idx, raw_row in enumerate(dataset):
                _progress(progress_stream, "quality_filter_written", idx, progress_every)
                if idx not in drop_ids:
                    yield dict(raw_row)
                    continue
                handle.write(json.dumps(drop_records[idx], ensure_ascii=False))
                handle.write("\n")

    saved_rows = save_dataset(kept_records(), output_path, summary_path=summary_path).num_rows
    if saved_rows != summary["output_rows"]:
        raise ValueError(f"Saved rows mismatch: {saved_rows} != {summary['output_rows']}")
    summary["dry_run"] = False
    apply_summary_path = work_dir / QUALITY_SUMMARY_FILENAME
    apply_summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_quality_report(report_path, summary)
    return summary
