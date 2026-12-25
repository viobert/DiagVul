from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from diagvul.common.io import (require_new_outputs, save_dataset,
                              validate_sequential_id as _validate_sequential_id)
from diagvul.common.reporting import nested_source_label as _nested_source_label
from diagvul.common.reporting import (
    format_int,
    progress_line,
    upsert_markdown_section,
)
from diagvul.dedup.steps.hash import load_hash_input
from diagvul.dedup.policy import keep_key, label_name, source_name
from diagvul.dedup.steps.syntax import (load_parse_rows as _load_parse_rows,
                                        eligible_parse_row as _eligible_parse_row)


TYPE2_SUMMARY_FILENAME = "type2_dedup_summary.json"
TYPE2_AUDIT_FILENAME = "type2_audit_groups.jsonl"
TYPE2_DROPPED_FILENAME = "type2_dropped_records.jsonl"


@dataclass
class DuplicateGroup:
    group_hash: str
    size: int = 0
    labels: Counter[str] = field(default_factory=Counter)
    sources: Counter[str] = field(default_factory=Counter)
    source_labels: Counter[tuple[str, str]] = field(default_factory=Counter)
    best_id: int = -1
    best_key: tuple[Any, ...] | None = None
    best_source_id: str = ""
    best_source: str = ""
    best_label: str = ""
    examples: list[dict[str, Any]] = field(default_factory=list)

    def update(self, row: dict[str, Any], idx: int, max_examples: int) -> None:
        source_id = str(row["source_id"])
        source = source_name(source_id)
        label = label_name(row["label"])
        key = keep_key(row)
        self.size += 1
        self.labels[label] += 1
        self.sources[source] += 1
        self.source_labels[(source, label)] += 1
        if self.best_key is None or key < self.best_key:
            self.best_id = idx
            self.best_key = key
            self.best_source_id = source_id
            self.best_source = source
            self.best_label = label
        if len(self.examples) < max_examples:
            self.examples.append(
                {
                    "id": idx,
                    "source_id": source_id,
                    "source": source,
                    "label": label,
                }
            )

    @property
    def conflict_type(self) -> str:
        return "cross_label" if self.labels["vul"] and self.labels["nonvul"] else "same_label"

    @property
    def duplicate_rows(self) -> int:
        return max(self.size - 1, 0)

    def to_record(self) -> dict[str, Any]:
        return {
            "group_hash": self.group_hash,
            "size": self.size,
            "labels": dict(self.labels),
            "sources": dict(self.sources),
            "keep_id": self.best_id,
            "keep_source_id": self.best_source_id,
            "keep_source": self.best_source,
            "keep_label": self.best_label,
            "conflict_type": self.conflict_type,
            "examples": self.examples,
        }


def default_type2_work_dir(dataset_path: Path) -> Path:
    return Path(dataset_path).parent / "dedup" / "type2"


def default_type2_output_path(dataset_path: Path) -> Path:
    return Path(dataset_path).with_name(f"{Path(dataset_path).name}_type2_dedup")


def default_type2_summary_path(output_path: Path) -> Path:
    return Path(output_path).parent / f"{Path(output_path).name}_summary.json"


def _progress(stream: TextIO | None, label: str, idx: int, progress_every: int) -> None:
    if stream is not None and progress_every and idx and idx % progress_every == 0:
        print(f"{label}={idx}", file=stream, flush=True)


def _count_hashes(parse_rows: list[dict[str, Any]], hash_column: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in parse_rows:
        if not _eligible_parse_row(row):
            continue
        digest = str(row.get(hash_column) or "")
        if digest:
            counts[digest] += 1
    return counts


def _count_hashes_by_label(
    parse_rows: list[dict[str, Any]],
    hash_column: str,
) -> Counter[tuple[str, str]]:
    counts: Counter[tuple[str, str]] = Counter()
    for row in parse_rows:
        if not _eligible_parse_row(row):
            continue
        digest = str(row.get(hash_column) or "")
        if digest:
            counts[(label_name(row["label"]), digest)] += 1
    return counts


def _count_cross_label_hash_groups(
    parse_rows: list[dict[str, Any]],
    hash_column: str,
) -> dict[str, int]:
    labels_by_hash: dict[str, Counter[str]] = {}
    for row in parse_rows:
        if not _eligible_parse_row(row):
            continue
        digest = str(row.get(hash_column) or "")
        if not digest:
            continue
        labels_by_hash.setdefault(digest, Counter())[label_name(row["label"])] += 1
    groups = 0
    rows = 0
    for counts in labels_by_hash.values():
        if counts["vul"] and counts["nonvul"]:
            groups += 1
            rows += sum(counts.values())
    return {"groups": groups, "rows": rows}


def _build_duplicate_groups(
    *,
    dataset: Any,
    parse_rows: list[dict[str, Any]],
    duplicate_hashes: set[str],
    hash_column: str,
    max_examples_per_group: int,
    progress_every: int,
    progress_stream: TextIO | None,
    label: str,
) -> dict[str, DuplicateGroup]:
    groups: dict[str, DuplicateGroup] = {}
    for idx, raw_row in enumerate(dataset):
        _progress(progress_stream, label, idx, progress_every)
        row = dict(raw_row)
        _validate_sequential_id(row, idx)
        parse_row = parse_rows[idx]
        if not _eligible_parse_row(parse_row):
            continue
        digest = str(parse_row.get(hash_column) or "")
        if digest not in duplicate_hashes:
            continue
        group = groups.setdefault(digest, DuplicateGroup(group_hash=digest))
        group.update(row, idx, max_examples_per_group)
    return groups


def _build_same_label_duplicate_groups(
    *,
    dataset: Any,
    parse_rows: list[dict[str, Any]],
    duplicate_keys: set[tuple[str, str]],
    hash_column: str,
    max_examples_per_group: int,
    progress_every: int,
    progress_stream: TextIO | None,
    label: str,
) -> dict[tuple[str, str], DuplicateGroup]:
    groups: dict[tuple[str, str], DuplicateGroup] = {}
    for idx, raw_row in enumerate(dataset):
        _progress(progress_stream, label, idx, progress_every)
        row = dict(raw_row)
        _validate_sequential_id(row, idx)
        parse_row = parse_rows[idx]
        if not _eligible_parse_row(parse_row):
            continue
        row_label = label_name(row["label"])
        parse_label = label_name(parse_row["label"])
        if row_label != parse_label:
            raise ValueError(f"Label mismatch at row {idx}: dataset={row_label}, syntax={parse_label}")
        digest = str(parse_row.get(hash_column) or "")
        key = (row_label, digest)
        if key not in duplicate_keys:
            continue
        group_hash = f"{row_label}:{digest}"
        group = groups.setdefault(key, DuplicateGroup(group_hash=group_hash))
        group.update(row, idx, max_examples_per_group)
    return groups


def _summarize_groups(groups: dict[str, DuplicateGroup]) -> dict[str, Any]:
    duplicate_groups = 0
    duplicate_rows = 0
    cross_label_groups = 0
    cross_label_nonvul_dropped = 0
    dropped_by_source: Counter[str] = Counter()
    dropped_by_label: Counter[str] = Counter()
    dropped_by_source_label: Counter[tuple[str, str]] = Counter()
    group_size_hist: Counter[str] = Counter()
    top_groups: list[dict[str, Any]] = []

    for group in groups.values():
        if group.size <= 1:
            continue
        duplicate_groups += 1
        duplicate_rows += group.duplicate_rows
        group_size_hist[str(group.size)] += 1

        dropped_sources = Counter(group.sources)
        dropped_sources[group.best_source] -= 1
        dropped_by_source.update({key: value for key, value in dropped_sources.items() if value})

        dropped_labels = Counter(group.labels)
        dropped_labels[group.best_label] -= 1
        dropped_by_label.update({key: value for key, value in dropped_labels.items() if value})

        dropped_source_labels = Counter(group.source_labels)
        dropped_source_labels[(group.best_source, group.best_label)] -= 1
        dropped_by_source_label.update(
            {key: value for key, value in dropped_source_labels.items() if value}
        )

        if group.conflict_type == "cross_label":
            cross_label_groups += 1
            cross_label_nonvul_dropped += group.labels["nonvul"]

        top_groups.append(group.to_record())

    top_groups.sort(key=lambda item: item["size"], reverse=True)
    return {
        "duplicate_groups": duplicate_groups,
        "duplicate_rows": duplicate_rows,
        "cross_label_groups": cross_label_groups,
        "cross_label_nonvul_dropped": cross_label_nonvul_dropped,
        "dropped_by_source": dict(sorted(dropped_by_source.items())),
        "dropped_by_label": dict(sorted(dropped_by_label.items())),
        "dropped_by_source_label": _nested_source_label(dropped_by_source_label),
        "group_size_histogram": dict(
            sorted(group_size_hist.items(), key=lambda item: int(item[0]))
        ),
        "top_groups": top_groups,
    }


def _write_audit_groups(
    *,
    path: Path,
    consistent_groups: dict[str, DuplicateGroup],
    blind_groups: dict[str, DuplicateGroup],
    max_groups: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    items: list[tuple[str, DuplicateGroup]] = []
    items.extend(("consistent", group) for group in consistent_groups.values() if group.size > 1)
    items.extend(("blind", group) for group in blind_groups.values() if group.size > 1)
    items.sort(key=lambda item: (item[1].conflict_type != "cross_label", -item[1].size))
    with path.open("w", encoding="utf-8") as handle:
        for mode, group in items[:max_groups]:
            record = group.to_record()
            record["mode"] = mode
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")


def _nested_status_label(counter: dict[str, Counter[str]]) -> dict[str, dict[str, int]]:
    return {
        status: dict(sorted(counts.items()))
        for status, counts in sorted(counter.items())
    }


def write_type2_report(path: Path, summary: dict[str, Any]) -> None:
    consistent = summary["consistent"]
    blind = summary["blind"]
    parse_status_by_label = summary.get("parse_status_by_label", {})

    dropped_label_lines = [
        progress_line(label, count, consistent["duplicate_rows"])
        for label, count in sorted(consistent["dropped_by_label"].items())
    ]
    top_source_lines = [
        progress_line(source, count, consistent["duplicate_rows"])
        for source, count in sorted(
            consistent["dropped_by_source"].items(),
            key=lambda item: item[1],
            reverse=True,
        )[:5]
    ]
    group_hist = {
        int(size): int(count)
        for size, count in consistent["group_size_histogram"].items()
    }
    group_total = int(consistent["duplicate_groups"])
    group_shape_lines = [
        progress_line("size=2 groups", group_hist.get(2, 0), group_total),
        progress_line(
            "size=3-5 groups",
            sum(count for size, count in group_hist.items() if 3 <= size <= 5),
            group_total,
        ),
        progress_line(
            "size>=10 groups",
            sum(count for size, count in group_hist.items() if size >= 10),
            group_total,
        ),
    ]
    largest_group_size = max(group_hist) if group_hist else 0
    parse_label_lines: list[str] = []
    if parse_status_by_label:
        for status in sorted(parse_status_by_label):
            counts = parse_status_by_label[status]
            total = int(counts.get("vul", 0)) + int(counts.get("nonvul", 0))
            parse_label_lines.append(f"{status}:")
            parse_label_lines.append(
                "  " + progress_line("vul", int(counts.get("vul", 0)), total)
            )
            parse_label_lines.append(
                "  " + progress_line("nonvul", int(counts.get("nonvul", 0)), total)
            )

    lines = [
        "## Type-2 consistent 去重",
        "",
        f"- Dataset: `{summary['dataset']}`",
        f"- Rows: {summary['rows']:,}",
        f"- Eligible parse-ok rows: {summary['eligible_rows']:,}",
        f"- Parse issue rows kept out of automatic Type-2 dedup: {summary['parse_issue_rows']:,}",
        f"- Audit groups: `{summary['audit_groups']}`",
        "",
        "### Scale",
        "",
        "```text",
        progress_line("eligible parse-ok", summary["eligible_rows"], summary["rows"]),
        progress_line("parse issues kept", summary["parse_issue_rows"], summary["rows"]),
        progress_line("consistent dropped", consistent["duplicate_rows"], summary["eligible_rows"]),
        progress_line("blind duplicate view", blind["duplicate_rows"], summary["eligible_rows"]),
        "```",
        "",
        "### Label Impact",
        "",
        "Type-2 自动删除只使用 `type2_consistent_hash`。删除样本 label 分布如下：",
        "",
        "```text",
        *dropped_label_lines,
        "```",
        "",
        (
            f"跨 label duplicate groups 为 {format_int(consistent['cross_label_groups'])}，"
            f"其中按保留策略删除 non-vul {format_int(consistent['cross_label_nonvul_dropped'])} 条。"
        ),
        "",
        "### Source Impact",
        "",
        "删除量最高的来源如下；完整来源分布没有再拆小 CSV，避免和报告正文重复。",
        "",
        "```text",
        *top_source_lines,
        "```",
        "",
        "### Group Shape",
        "",
        f"consistent duplicate group 共 {format_int(group_total)} 个，最大 group size 为 {format_int(largest_group_size)}。",
        "",
        "```text",
        *group_shape_lines,
        "```",
        "",
        "### Parse Issue Labels",
        "",
    ]
    if parse_label_lines:
        lines.extend(["```text", *parse_label_lines, "```", ""])
    else:
        lines.extend(["当前 summary 未包含 parse status × label 交叉统计。", ""])

    upsert_markdown_section(
        path,
        "dedup.type2",
        "\n".join(lines),
        title="# DiagVul 去重报告",
    )


def write_type2_blind_same_label_report(path: Path, summary: dict[str, Any]) -> None:
    total_dropped = int(summary["duplicate_rows_to_drop"])
    label_lines = [
        progress_line(label, count, total_dropped)
        for label, count in sorted(summary["dropped_by_label"].items())
    ]
    source_lines = [
        progress_line(source, count, total_dropped)
        for source, count in sorted(
            summary["dropped_by_source"].items(),
            key=lambda item: item[1],
            reverse=True,
        )[:5]
    ]
    lines = [
        "## Type-2 blind 同类去重",
        "",
        f"- Dataset: `{summary['dataset']}`",
        f"- Syntax dir: `{summary['syntax_dir']}`",
        f"- Output: `{summary['output']}`",
        f"- Dropped records: `{summary['dropped_records']}`",
        f"- Input rows: {summary['input_rows']:,}",
        f"- Output rows: {summary['output_rows']:,}",
        f"- Duplicate groups: {summary['duplicate_groups']:,}",
        "",
        "### 策略",
        "",
        "`type2_blind_hash` 只在同 label 内去重；跨 `vul/non-vul` 的 blind 相同样本只记录为风险信号，不自动跨标签删除。",
        "",
        f"- Cross-label blind groups observed: {summary['cross_label_blind_hash_observed']['groups']:,}",
        f"- Cross-label blind rows observed: {summary['cross_label_blind_hash_observed']['rows']:,}",
        "",
        "### Label Impact",
        "",
        "```text",
        *label_lines,
        "```",
        "",
        "### Source Impact",
        "",
        "```text",
        *source_lines,
        "```",
    ]
    upsert_markdown_section(
        path,
        "dedup.type2_blind_same_label",
        "\n".join(lines),
        title="# DiagVul 去重报告",
    )


def analyze_type2_dedup(
    *,
    dataset_path: Path,
    syntax_dir: Path,
    work_dir: Path | None = None,
    report_path: Path | None = None,
    max_audit_groups: int = 200,
    max_examples_per_group: int = 10,
    progress_every: int = 100_000,
    progress_stream: TextIO | None = sys.stderr,
) -> dict[str, Any]:
    dataset_path = Path(dataset_path)
    syntax_dir = Path(syntax_dir)
    work_dir = Path(work_dir) if work_dir else default_type2_work_dir(dataset_path)
    report_path = Path(report_path) if report_path else Path("docs/mainline/dedup/dedup_report.md")
    summary_path = work_dir / TYPE2_SUMMARY_FILENAME
    audit_path = work_dir / TYPE2_AUDIT_FILENAME

    dataset = load_hash_input(dataset_path)
    parse_rows = _load_parse_rows(syntax_dir, dataset)
    parse_status = Counter(str(row["parse_status"]) for row in parse_rows)
    parse_status_by_label: dict[str, Counter[str]] = {}
    for row in parse_rows:
        parse_status_by_label.setdefault(str(row["parse_status"]), Counter())[
            label_name(row["label"])
        ] += 1
    eligible_rows = sum(1 for row in parse_rows if _eligible_parse_row(row))
    parse_issue_rows = dataset.num_rows - eligible_rows

    consistent_counts = _count_hashes(parse_rows, "type2_consistent_hash")
    blind_counts = _count_hashes(parse_rows, "type2_blind_hash")
    consistent_duplicate_hashes = {key for key, count in consistent_counts.items() if count > 1}
    blind_duplicate_hashes = {key for key, count in blind_counts.items() if count > 1}

    consistent_groups = _build_duplicate_groups(
        dataset=dataset,
        parse_rows=parse_rows,
        duplicate_hashes=consistent_duplicate_hashes,
        hash_column="type2_consistent_hash",
        max_examples_per_group=max_examples_per_group,
        progress_every=progress_every,
        progress_stream=progress_stream,
        label="type2_consistent_grouped",
    )
    blind_groups = _build_duplicate_groups(
        dataset=dataset,
        parse_rows=parse_rows,
        duplicate_hashes=blind_duplicate_hashes,
        hash_column="type2_blind_hash",
        max_examples_per_group=max_examples_per_group,
        progress_every=progress_every,
        progress_stream=progress_stream,
        label="type2_blind_grouped",
    )

    consistent_summary = _summarize_groups(consistent_groups)
    blind_summary = _summarize_groups(blind_groups)
    consistent_summary["top_groups"] = consistent_summary["top_groups"][:20]
    blind_summary["top_groups"] = blind_summary["top_groups"][:20]

    summary = {
        "dataset": str(dataset_path),
        "syntax_dir": str(syntax_dir),
        "work_dir": str(work_dir),
        "summary": str(summary_path),
        "report": str(report_path),
        "audit_groups": str(audit_path),
        "rows": dataset.num_rows,
        "eligible_rows": eligible_rows,
        "parse_issue_rows": parse_issue_rows,
        "parse_status": dict(sorted(parse_status.items())),
        "parse_status_by_label": _nested_status_label(parse_status_by_label),
        "consistent": consistent_summary,
        "blind": blind_summary,
        "automatic_apply_policy": "type2_consistent_hash_only",
    }

    work_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_audit_groups(
        path=audit_path,
        consistent_groups=consistent_groups,
        blind_groups=blind_groups,
        max_groups=max_audit_groups,
    )
    write_type2_report(report_path, summary)
    return summary


def apply_type2_dedup(
    *,
    dataset_path: Path,
    syntax_dir: Path,
    output_path: Path | None = None,
    work_dir: Path | None = None,
    summary_path: Path | None = None,
    dry_run: bool = False,
    progress_every: int = 100_000,
    progress_stream: TextIO | None = sys.stderr,
) -> dict[str, Any]:
    dataset_path = Path(dataset_path)
    output_path = Path(output_path) if output_path else default_type2_output_path(dataset_path)
    work_dir = Path(work_dir) if work_dir else default_type2_work_dir(dataset_path)
    summary_path = Path(summary_path) if summary_path else default_type2_summary_path(output_path)
    dropped_path = work_dir / TYPE2_DROPPED_FILENAME

    if dataset_path.resolve() == output_path.resolve():
        raise ValueError("Type-2 dedup output path must differ from input dataset path.")

    if not dry_run:
        require_new_outputs(output_path, summary_path, dropped_path, work_dir / "type2_apply_summary.json",
                            input_paths=(dataset_path, Path(syntax_dir)))

    dataset = load_hash_input(dataset_path)
    parse_rows = _load_parse_rows(Path(syntax_dir), dataset)
    consistent_counts = _count_hashes(parse_rows, "type2_consistent_hash")
    duplicate_hashes = {key for key, count in consistent_counts.items() if count > 1}
    groups = _build_duplicate_groups(
        dataset=dataset,
        parse_rows=parse_rows,
        duplicate_hashes=duplicate_hashes,
        hash_column="type2_consistent_hash",
        max_examples_per_group=0,
        progress_every=progress_every,
        progress_stream=progress_stream,
        label="type2_apply_grouped",
    )
    keep_by_hash = {digest: group.best_id for digest, group in groups.items()}
    kept_ids = set(keep_by_hash.values())
    duplicate_drop_ids = set()
    dropped_by_source: Counter[str] = Counter()
    dropped_by_label: Counter[str] = Counter()
    dropped_by_source_label: Counter[tuple[str, str]] = Counter()
    cross_label_nonvul_dropped = 0

    for idx, raw_row in enumerate(dataset):
        parse_row = parse_rows[idx]
        if not _eligible_parse_row(parse_row):
            continue
        digest = str(parse_row.get("type2_consistent_hash") or "")
        if digest not in keep_by_hash or idx in kept_ids:
            continue
        row = dict(raw_row)
        duplicate_drop_ids.add(idx)
        source = source_name(str(row["source_id"]))
        label = label_name(row["label"])
        dropped_by_source[source] += 1
        dropped_by_label[label] += 1
        dropped_by_source_label[(source, label)] += 1
        group = groups[digest]
        if label == "nonvul" and group.labels["vul"]:
            cross_label_nonvul_dropped += 1

    summary = {
        "dataset": str(dataset_path),
        "syntax_dir": str(syntax_dir),
        "output": str(output_path),
        "output_summary": str(summary_path),
        "work_dir": str(work_dir),
        "dry_run": dry_run,
        "input_rows": dataset.num_rows,
        "duplicate_groups": len(groups),
        "duplicate_rows_to_drop": len(duplicate_drop_ids),
        "output_rows": dataset.num_rows - len(duplicate_drop_ids),
        "dropped_by_source": dict(sorted(dropped_by_source.items())),
        "dropped_by_label": dict(sorted(dropped_by_label.items())),
        "dropped_by_source_label": _nested_source_label(dropped_by_source_label),
        "cross_label_nonvul_dropped": cross_label_nonvul_dropped,
        "dropped_records": str(dropped_path),
        "policy": "type2_consistent_hash_only",
    }

    if dry_run:
        return summary

    work_dir.mkdir(parents=True, exist_ok=True)

    def kept_records() -> Iterable[dict[str, Any]]:
        with dropped_path.open("w", encoding="utf-8") as handle:
            for idx, raw_row in enumerate(dataset):
                _progress(progress_stream, "type2_apply_written", idx, progress_every)
                row = dict(raw_row)
                if idx not in duplicate_drop_ids:
                    yield row
                    continue
                parse_row = parse_rows[idx]
                digest = str(parse_row.get("type2_consistent_hash") or "")
                group = groups[digest]
                handle.write(
                    json.dumps(
                        {
                            "id": idx,
                            "source_id": row["source_id"],
                            "source": source_name(str(row["source_id"])),
                            "label": label_name(row["label"]),
                            "reason": "type2_consistent_duplicate",
                            "hash": digest,
                            "kept_id": group.best_id,
                            "kept_source_id": group.best_source_id,
                            "kept_source": group.best_source,
                            "kept_label": group.best_label,
                        },
                        ensure_ascii=False,
                    )
                )
                handle.write("\n")

    saved_rows = save_dataset(kept_records(), output_path, summary_path=summary_path).num_rows
    if saved_rows != summary["output_rows"]:
        raise ValueError(f"Saved rows mismatch: {saved_rows} != {summary['output_rows']}")
    summary["dry_run"] = False
    apply_summary_path = work_dir / "type2_apply_summary.json"
    apply_summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def apply_type2_blind_same_label_dedup(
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
    output_path = (
        Path(output_path)
        if output_path
        else Path(dataset_path).with_name(f"{Path(dataset_path).name}_type2_blind_dedup")
    )
    work_dir = Path(work_dir) if work_dir else default_type2_work_dir(dataset_path)
    summary_path = Path(summary_path) if summary_path else default_type2_summary_path(output_path)
    report_path = Path(report_path) if report_path else Path("docs/mainline/dedup/dedup_report.md")
    dropped_path = work_dir / "type2_blind_same_label_dropped_records.jsonl"

    if dataset_path.resolve() == output_path.resolve():
        raise ValueError("Type-2 blind dedup output path must differ from input dataset path.")
    if not dry_run:
        require_new_outputs(output_path, summary_path, dropped_path,
                            work_dir / "type2_blind_same_label_apply_summary.json",
                            input_paths=(dataset_path, Path(syntax_dir)))

    dataset = load_hash_input(dataset_path)
    parse_rows = _load_parse_rows(Path(syntax_dir), dataset)
    counts = _count_hashes_by_label(parse_rows, "type2_blind_hash")
    duplicate_keys = {key for key, count in counts.items() if count > 1}
    groups = _build_same_label_duplicate_groups(
        dataset=dataset,
        parse_rows=parse_rows,
        duplicate_keys=duplicate_keys,
        hash_column="type2_blind_hash",
        max_examples_per_group=0,
        progress_every=progress_every,
        progress_stream=progress_stream,
        label="type2_blind_same_label_grouped",
    )
    keep_by_key = {key: group.best_id for key, group in groups.items()}
    kept_ids = set(keep_by_key.values())
    duplicate_drop_ids: set[int] = set()
    dropped_by_source: Counter[str] = Counter()
    dropped_by_label: Counter[str] = Counter()
    dropped_by_source_label: Counter[tuple[str, str]] = Counter()

    for idx, raw_row in enumerate(dataset):
        parse_row = parse_rows[idx]
        if not _eligible_parse_row(parse_row):
            continue
        digest = str(parse_row.get("type2_blind_hash") or "")
        key = (label_name(parse_row["label"]), digest)
        if key not in keep_by_key or idx in kept_ids:
            continue
        row = dict(raw_row)
        duplicate_drop_ids.add(idx)
        source = source_name(str(row["source_id"]))
        label = label_name(row["label"])
        dropped_by_source[source] += 1
        dropped_by_label[label] += 1
        dropped_by_source_label[(source, label)] += 1

    summary = {
        "dataset": str(dataset_path),
        "syntax_dir": str(syntax_dir),
        "output": str(output_path),
        "output_summary": str(summary_path),
        "work_dir": str(work_dir),
        "dry_run": dry_run,
        "input_rows": dataset.num_rows,
        "duplicate_groups": len(groups),
        "duplicate_rows_to_drop": len(duplicate_drop_ids),
        "output_rows": dataset.num_rows - len(duplicate_drop_ids),
        "dropped_by_source": dict(sorted(dropped_by_source.items())),
        "dropped_by_label": dict(sorted(dropped_by_label.items())),
        "dropped_by_source_label": _nested_source_label(dropped_by_source_label),
        "cross_label_blind_hash_observed": _count_cross_label_hash_groups(
            parse_rows,
            "type2_blind_hash",
        ),
        "dropped_records": str(dropped_path),
        "policy": "type2_blind_hash_same_label_only",
    }

    if dry_run:
        return summary

    work_dir.mkdir(parents=True, exist_ok=True)

    def kept_records() -> Iterable[dict[str, Any]]:
        with dropped_path.open("w", encoding="utf-8") as handle:
            for idx, raw_row in enumerate(dataset):
                _progress(progress_stream, "type2_blind_same_label_written", idx, progress_every)
                row = dict(raw_row)
                if idx not in duplicate_drop_ids:
                    yield row
                    continue
                parse_row = parse_rows[idx]
                digest = str(parse_row.get("type2_blind_hash") or "")
                key = (label_name(parse_row["label"]), digest)
                group = groups[key]
                handle.write(
                    json.dumps(
                        {
                            "id": idx,
                            "source_id": row["source_id"],
                            "source": source_name(str(row["source_id"])),
                            "label": label_name(row["label"]),
                            "reason": "type2_blind_same_label_duplicate",
                            "hash": digest,
                            "kept_id": group.best_id,
                            "kept_source_id": group.best_source_id,
                            "kept_source": group.best_source,
                            "kept_label": group.best_label,
                        },
                        ensure_ascii=False,
                    )
                )
                handle.write("\n")

    saved_rows = save_dataset(kept_records(), output_path, summary_path=summary_path).num_rows
    if saved_rows != summary["output_rows"]:
        raise ValueError(f"Saved rows mismatch: {saved_rows} != {summary['output_rows']}")
    summary["dry_run"] = False
    apply_summary_path = work_dir / "type2_blind_same_label_apply_summary.json"
    apply_summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_type2_blind_same_label_report(report_path, summary)
    return summary
