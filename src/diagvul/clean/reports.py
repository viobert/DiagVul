from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from diagvul.clean.defaults import TOKEN_BUCKETS
from diagvul.common.reporting import format_int, progress_line


def _nested_count(data: dict[str, dict[str, int]], source: str, label: str) -> int:
    return int(data.get(source, {}).get(label, 0))


def _all_sources(*nested_dicts: dict[str, dict[str, int]]) -> list[str]:
    sources: set[str] = set()
    for data in nested_dicts:
        sources.update(data.keys())
    return sorted(sources)


def write_clean_report(
    *,
    report_path: Path,
    step2_1: dict[str, Any],
    step2_2: dict[str, Any],
    step2_3: dict[str, Any],
) -> None:
    sources = _all_sources(
        step2_1["total_by_source_label"],
        step2_1["bad_code_by_source_label"],
        step2_3["total_by_source_label"],
        step2_2["line_issue_by_source_label"],
        step2_3["token_out_by_source_label"],
        step2_3["too_short_by_source_label"],
        step2_3["too_long_by_source_label"],
    )
    total_for_buckets = sum(step2_3["token_bucket_counts"].values())
    lines = [
        "# DiagVul Clean Report",
        "",
        "## Scope",
        "",
        f"- Input dataset: `{step2_1['input_dataset']}`",
        f"- Final clean dataset: `{step2_3['output_dataset']}`",
        f"- Tokenizer: `{step2_3['tokenizer']}`",
        f"- Token range: `[{step2_3['min_code_tokens']}, {step2_3['max_code_tokens']}]`",
        f"- clang-format: `{step2_2['clang_format_path']}`",
        f"- clang-format version: `{step2_2['clang_format_version']}`",
        f"- clang-format style: `{json.dumps(step2_2['clang_format_style'], ensure_ascii=False)}`",
        f"- normalize workers: `{step2_2['workers']}`",
        f"- max format bytes: `{step2_2['max_format_bytes']}`",
        "",
        "## Clean Process Summary",
        "",
        "| Step | Input Rows | Output Rows | Removed / Flagged Rows |",
        "| --- | ---: | ---: | ---: |",
        f"| 2.1 Bad-code removal | {format_int(step2_1['input_rows'])} | {format_int(step2_1['kept_rows'])} | {format_int(step2_1['dropped_bad_code_rows'])} removed |",
        f"| 2.2 Comment removal + format normalization | {format_int(step2_2['input_rows'])} | {format_int(step2_2['normalized_rows'])} | {format_int(sum(sum(label_counts.values()) for label_counts in step2_2['line_issue_by_source_label'].values()))} line-issue rows flagged |",
        f"| 2.3 Token filter | {format_int(step2_3['input_rows'])} | {format_int(step2_3['kept_rows'])} | {format_int(step2_3['dropped_token_out_rows'])} removed |",
        "",
        "## Required Per-source Counts",
        "",
        "| Source | Bad vul | Bad non-vul | Line-issue vul | Line-issue non-vul | Too-short vul | Too-short non-vul | Too-long vul | Too-long non-vul | Token-out vul | Token-out non-vul |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for source in sources:
        lines.append(
            "| {source} | {bad_vul} | {bad_nonvul} | {line_vul} | {line_nonvul} | {short_vul} | {short_nonvul} | {long_vul} | {long_nonvul} | {out_vul} | {out_nonvul} |".format(
                source=source,
                bad_vul=format_int(_nested_count(step2_1["bad_code_by_source_label"], source, "vul")),
                bad_nonvul=format_int(_nested_count(step2_1["bad_code_by_source_label"], source, "nonvul")),
                line_vul=format_int(_nested_count(step2_2["line_issue_by_source_label"], source, "vul")),
                line_nonvul=format_int(_nested_count(step2_2["line_issue_by_source_label"], source, "nonvul")),
                short_vul=format_int(_nested_count(step2_3["too_short_by_source_label"], source, "vul")),
                short_nonvul=format_int(_nested_count(step2_3["too_short_by_source_label"], source, "nonvul")),
                long_vul=format_int(_nested_count(step2_3["too_long_by_source_label"], source, "vul")),
                long_nonvul=format_int(_nested_count(step2_3["too_long_by_source_label"], source, "nonvul")),
                out_vul=format_int(_nested_count(step2_3["token_out_by_source_label"], source, "vul")),
                out_nonvul=format_int(_nested_count(step2_3["token_out_by_source_label"], source, "nonvul")),
            )
        )

    lines.extend(
        [
            "",
            "## Token Distribution Before 2.3 Filter",
            "",
            "```text",
        ]
    )
    max_bucket = max(step2_3["token_bucket_counts"].values(), default=0)
    for bucket_name, _, _ in TOKEN_BUCKETS:
        count = step2_3["token_bucket_counts"].get(bucket_name, 0)
        lines.append(progress_line(bucket_name, count, total_for_buckets, width=28))
    lines.extend(
        [
            "```",
            "",
            "Quantiles:",
            "",
            "| P25 | P50 | P75 | P97 |",
            "| ---: | ---: | ---: | ---: |",
            "| {p25} | {p50} | {p75} | {p97} |".format(
                p25=format_int(step2_3["token_quantiles"]["p25"]),
                p50=format_int(step2_3["token_quantiles"]["p50"]),
                p75=format_int(step2_3["token_quantiles"]["p75"]),
                p97=format_int(step2_3["token_quantiles"]["p97"]),
            ),
            "",
            "## Sidecar Files",
            "",
            f"- 2.1 bad code dropped records: `{step2_1['dropped_records']}`",
            f"- 2.2 line map records: `{step2_2['line_map_records']}`",
            f"- 2.2 line issue records: `{step2_2['line_issue_records']}`",
            f"- 2.2 normalization failure records: `{step2_2['failed_records']}`",
            f"- 2.3 token dropped records: `{step2_3['dropped_records']}`",
            f"- 2.3 token count records: `{step2_3['token_count_records']}`",
            "",
            "## Other Errors",
            "",
        ]
    )
    failures = step2_2.get("normalization_failures_by_reason") or {}
    if failures:
        lines.append(f"- Blocking normalization failures: `{json.dumps(failures, ensure_ascii=False)}`")
    else:
        lines.append("- No blocking normalization failures were found.")
    lines.append(
        f"- Rows protected from full clang-format range rewriting: {format_int(step2_2['protected_range_rows'])}."
    )
    lines.append(
        f"- Rows skipped clang-format: {format_int(step2_2['skipped_format_rows'])}."
    )
    lines.append(
        f"- clang-format skip reasons: `{json.dumps(step2_2.get('skipped_format_reasons', {}), ensure_ascii=False)}`"
    )
    max_line_growth = step2_2["max_line_growth"]
    if max_line_growth["id"] is None:
        lines.append("- Maximum line growth after normalization: no positive line growth was observed.")
    else:
        lines.append(
            "- Maximum line growth after normalization: `{source_id}` {before}->{after} lines.".format(
                source_id=max_line_growth["source_id"],
                before=max_line_growth["before"],
                after=max_line_growth["after"],
            )
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
