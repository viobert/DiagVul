from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset

from diagvul.common.schema import normalize_label

from diagvul.dedup.fingerprint import (
    exact_token_hash,
    stable_hash_tokens,
    type2_blind_hash,
    type2_consistent_hash,
)
from diagvul.dedup.steps.hash import load_hash_input
from diagvul.dedup.policy import source_name, label_name as _label_key
from diagvul.common.io import require_new_outputs, validate_sequential_id as _validate_sequential_id
from diagvul.common.reporting import (
    format_int,
    format_pct,
    progress_line,
    upsert_markdown_section,
    write_csv_rows,
)


PARSE_FILENAME = "syntax_parse.parquet"
TOKENS_FILENAME = "syntax_tokens.parquet"
SUMMARY_FILENAME = "syntax_summary.json"
CHECKPOINT_FILENAME = "syntax_checkpoint.json"


@dataclass(frozen=True)
class SyntaxToken:
    text: str
    node_type: str
    start_byte: int
    end_byte: int
    start_line: int
    end_line: int
    is_named: bool


@dataclass(frozen=True)
class TreeSitterParsers:
    c: Any
    cpp: Any


@dataclass(frozen=True)
class ParseCandidate:
    lang: str
    root: Any | None
    error_count: int
    missing_count: int
    named_node_count: int
    tokens: tuple[SyntaxToken, ...]
    node_types: tuple[str, ...]
    forced_status: str | None = None

    @property
    def parse_status(self) -> str:
        if self.forced_status is not None:
            return self.forced_status
        if not self.tokens:
            return "empty_tokens"
        if self.error_count or self.missing_count or (self.root is not None and self.root.has_error):
            return "error"
        return "ok"

    @property
    def score(self) -> tuple[int, int, int, int]:
        return (
            1
            if self.root is None or self.root.has_error or self.error_count or self.missing_count
            else 0,
            self.error_count,
            self.missing_count,
            -self.named_node_count,
        )



def load_parse_rows(syntax_dir: Path, dataset: Dataset) -> list[dict[str, Any]]:
    """Read one index and verify its row lineage before any filtering policy uses it."""
    parse_path = Path(syntax_dir) / PARSE_FILENAME
    if not parse_path.is_file():
        raise FileNotFoundError(parse_path)
    rows = pq.read_table(parse_path).to_pylist()
    if len(rows) != dataset.num_rows:
        raise ValueError(f"Syntax parse row mismatch: {len(rows)} != {dataset.num_rows}")
    source_rows = dataset.select_columns(["id", "source_id", "label"])
    for idx, (row, source) in enumerate(zip(rows, source_rows, strict=True)):
        _validate_sequential_id(row, idx)
        _validate_sequential_id(source, idx)
        if row["source_id"] != source["source_id"] or normalize_label(row["label"]) != normalize_label(source["label"]):
            raise ValueError(f"Syntax lineage mismatch at row {idx}: {parse_path}")
    return rows


def eligible_parse_row(row: dict[str, Any]) -> bool:
    return (row["parse_status"] == "ok" and int(row["error_count"]) == 0
            and int(row["missing_count"]) == 0 and int(row["token_count"]) > 0)


def default_syntax_work_dir(dataset_path: Path) -> Path:
    return Path(dataset_path).parent / "dedup" / "syntax"


def default_syntax_report_path() -> Path:
    return Path("docs/mainline/dedup/dedup_report.md")


def load_tree_sitter_parsers(parse_timeout_micros: int | None = None) -> TreeSitterParsers:
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_c
        import tree_sitter_cpp
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Tree-sitter syntax indexing requires `tree-sitter`, `tree-sitter-c`, "
            "and `tree-sitter-cpp`. Install them with `pip install -e .` in the "
            "`agent` conda environment."
        ) from exc

    c_parser = Parser(Language(tree_sitter_c.language()))
    cpp_parser = Parser(Language(tree_sitter_cpp.language()))
    if parse_timeout_micros is not None:
        c_parser.timeout_micros = parse_timeout_micros
        cpp_parser.timeout_micros = parse_timeout_micros
    return TreeSitterParsers(c=c_parser, cpp=cpp_parser)


def _count_nodes(root: Any) -> tuple[int, int, int, tuple[str, ...]]:
    error_count = 0
    missing_count = 0
    named_node_count = 0
    node_types: list[str] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.is_error or node.type == "ERROR":
            error_count += 1
        if node.is_missing:
            missing_count += 1
        if node.is_named:
            named_node_count += 1
            node_types.append(str(node.type))
        stack.extend(reversed(node.children))
    return error_count, missing_count, named_node_count, tuple(node_types)


def _extract_tokens(root: Any, code_bytes: bytes) -> tuple[SyntaxToken, ...]:
    tokens: list[SyntaxToken] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.child_count:
            stack.extend(reversed(node.children))
            continue
        if node.is_missing or node.is_error or node.type == "ERROR":
            continue
        if node.type == "comment":
            continue
        if node.start_byte == node.end_byte:
            continue
        text = code_bytes[node.start_byte : node.end_byte].decode(
            "utf-8", errors="surrogatepass"
        )
        if not text.strip():
            continue
        tokens.append(
            SyntaxToken(
                text=text,
                node_type=str(node.type),
                start_byte=int(node.start_byte),
                end_byte=int(node.end_byte),
                start_line=int(node.start_point.row) + 1,
                end_line=int(node.end_point.row) + 1,
                is_named=bool(node.is_named),
            )
        )
    return tuple(tokens)


def parse_code(
    code: str,
    parsers: TreeSitterParsers | None = None,
    *,
    max_code_bytes: int | None = None,
) -> ParseCandidate:
    active = parsers or load_tree_sitter_parsers()
    code_bytes = str(code).encode("utf-8", errors="surrogatepass")
    if max_code_bytes is not None and len(code_bytes) > max_code_bytes:
        return ParseCandidate(
            lang="skipped",
            root=None,
            error_count=0,
            missing_count=0,
            named_node_count=0,
            tokens=(),
            node_types=(),
            forced_status="too_large",
        )

    candidates: list[ParseCandidate] = []
    for lang, parser in (("cpp", active.cpp), ("c", active.c)):
        tree = parser.parse(code_bytes)
        if tree is None:
            candidates.append(
                ParseCandidate(
                    lang=lang,
                    root=None,
                    error_count=0,
                    missing_count=0,
                    named_node_count=0,
                    tokens=(),
                    node_types=(),
                    forced_status="timeout",
                )
            )
            continue
        root = tree.root_node
        error_count, missing_count, named_node_count, node_types = _count_nodes(root)
        tokens = _extract_tokens(root, code_bytes)
        candidates.append(
            ParseCandidate(
                lang=lang,
                root=root,
                error_count=error_count,
                missing_count=missing_count,
                named_node_count=named_node_count,
                tokens=tokens,
                node_types=node_types,
            )
        )
    return min(candidates, key=lambda item: item.score)


def _progress(stream: TextIO | None, label: str, idx: int, progress_every: int) -> None:
    if stream is not None and progress_every and idx and idx % progress_every == 0:
        print(f"{label}={idx}", file=stream, flush=True)


def _write_batch(
    *,
    path: Path,
    schema: pa.Schema,
    records: list[dict[str, Any]],
    writer: pq.ParquetWriter | None,
) -> pq.ParquetWriter:
    if writer is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = pq.ParquetWriter(path, schema)
    table = pa.Table.from_pylist(records, schema=schema)
    writer.write_table(table)
    records.clear()
    return writer


def _dedup_res_dir(report_path: Path) -> Path:
    if report_path.parent.name == "dedup" and report_path.parent.parent.name == "docs":
        return report_path.parent.parent.parent / "res" / "dedup"
    return Path("res/dedup")


def _nested_status_label(counter: dict[str, Counter[str]]) -> dict[str, dict[str, int]]:
    return {
        status: dict(sorted(counts.items()))
        for status, counts in sorted(counter.items())
    }


def _nested_source_status_label(
    counter: dict[str, dict[str, Counter[str]]],
) -> dict[str, dict[str, dict[str, int]]]:
    return {
        source: {
            status: dict(sorted(counts.items()))
            for status, counts in sorted(statuses.items())
        }
        for source, statuses in sorted(counter.items())
    }


def write_syntax_report(path: Path, summary: dict[str, Any]) -> None:
    res_dir = _dedup_res_dir(path)
    statuses = sorted(summary["parse_status"])
    by_source = summary["parse_status_by_source"]

    source_rows: list[dict[str, Any]] = []
    for source in sorted(by_source):
        counts = by_source[source]
        total = sum(int(counts.get(status, 0)) for status in statuses)
        row: dict[str, Any] = {"source": source, "total": total}
        for status in statuses:
            row[status] = int(counts.get(status, 0))
        row["error_rate"] = format_pct(row.get("error", 0), total)
        row["too_large_rate"] = format_pct(row.get("too_large", 0), total)
        source_rows.append(row)
    source_csv = res_dir / "syntax" / "parse_status_by_source.csv"
    write_csv_rows(
        source_csv,
        source_rows,
        ["source", "total", *statuses, "error_rate", "too_large_rate"],
    )

    status_label = summary.get("parse_status_by_label", {})

    parser_lines = [
        progress_line(parser, count, summary["rows"])
        for parser, count in sorted(summary["parser_lang"].items())
    ]
    status_lines = [
        progress_line(status, count, summary["rows"])
        for status, count in sorted(summary["parse_status"].items())
    ]
    label_breakdown_lines: list[str] = []
    if status_label:
        for status in sorted(status_label):
            counts = status_label[status]
            total = int(counts.get("vul", 0)) + int(counts.get("nonvul", 0))
            label_breakdown_lines.append(f"{status}:")
            label_breakdown_lines.append(
                "  " + progress_line("vul", int(counts.get("vul", 0)), total)
            )
            label_breakdown_lines.append(
                "  " + progress_line("nonvul", int(counts.get("nonvul", 0)), total)
            )

    lines = [
        "## Tree-sitter 语法索引",
        "",
        f"- Dataset: `{summary['dataset']}`",
        f"- Rows: {summary['rows']:,}",
        f"- Parse ok: {summary['parse_status'].get('ok', 0):,}",
        f"- Parse error: {summary['parse_status'].get('error', 0):,}",
        f"- Parse timeout: {summary['parse_status'].get('timeout', 0):,}",
        f"- Too large skipped: {summary['parse_status'].get('too_large', 0):,}",
        f"- Empty tokens: {summary['parse_status'].get('empty_tokens', 0):,}",
        f"- Output parse cache: `{summary['parse_output']}`",
        f"- Output token cache: `{summary['tokens_output']}`",
        f"- Parse timeout ms: {summary['parse_timeout_ms']:,}",
        f"- Max code bytes: {summary['max_code_bytes']:,}",
        (
            "- `too_large` means the UTF-8 encoded `code` length exceeded "
            "`max_code_bytes`, so parsing was intentionally skipped."
        ),
        "",
        "### Parse Status",
        "",
        "```text",
        *status_lines,
        "```",
        "",
        "### Parser Choice",
        "",
        "```text",
        *parser_lines,
        "```",
        "",
        "### Label Breakdown",
        "",
    ]
    if label_breakdown_lines:
        lines.extend(["```text", *label_breakdown_lines, "```", ""])
    else:
        lines.extend(
            [
                "当前 summary 未包含 label 交叉统计；请运行 dedup report assets 刷新脚本补齐。",
                "",
            ]
        )
    lines.extend(
        [
            "### Result Table",
            "",
            f"- `{source_csv}`：按来源展开的 parse status 明细。label 交叉统计已在上文用比例条展示，不再单独生成小 CSV。",
        ]
    )

    upsert_markdown_section(
        path,
        "dedup.syntax_index",
        "\n".join(lines),
        title="# DiagVul 去重报告",
    )


def build_syntax_index(
    *,
    dataset_path: Path,
    work_dir: Path | None = None,
    report_path: Path | None = None,
    progress_every: int = 100_000,
    batch_size: int = 10_000,
    parse_timeout_ms: int = 2_000,
    max_code_bytes: int = 2_000_000,
    checkpoint_every: int = 1_000,
    progress_stream: TextIO | None = sys.stderr,
) -> dict[str, Any]:
    dataset_path = Path(dataset_path)
    work_dir = Path(work_dir) if work_dir else default_syntax_work_dir(dataset_path)
    report_path = Path(report_path) if report_path else default_syntax_report_path()
    parse_output = work_dir / PARSE_FILENAME
    tokens_output = work_dir / TOKENS_FILENAME
    summary_output = work_dir / SUMMARY_FILENAME
    checkpoint_output = work_dir / CHECKPOINT_FILENAME

    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive: {batch_size}")
    if parse_timeout_ms <= 0:
        raise ValueError(f"parse_timeout_ms must be positive: {parse_timeout_ms}")
    if max_code_bytes <= 0:
        raise ValueError(f"max_code_bytes must be positive: {max_code_bytes}")
    if checkpoint_every <= 0:
        raise ValueError(f"checkpoint_every must be positive: {checkpoint_every}")

    require_new_outputs(parse_output, tokens_output, summary_output, checkpoint_output,
                        input_paths=(dataset_path,))
    dataset = load_hash_input(dataset_path)
    parsers = load_tree_sitter_parsers(parse_timeout_ms * 1000)

    parse_schema = pa.schema(
        [
            ("id", pa.int64()),
            ("source_id", pa.string()),
            ("source", pa.string()),
            ("label", pa.bool_()),
            ("parser_lang", pa.string()),
            ("parse_status", pa.string()),
            ("error_count", pa.int64()),
            ("missing_count", pa.int64()),
            ("token_count", pa.int64()),
            ("named_node_count", pa.int64()),
            ("exact_token_hash", pa.string()),
            ("type2_consistent_hash", pa.string()),
            ("type2_blind_hash", pa.string()),
            ("node_type_hash", pa.string()),
        ]
    )
    tokens_schema = pa.schema(
        [
            ("id", pa.int64()),
            ("parser_lang", pa.string()),
            ("tokens", pa.list_(pa.string())),
            ("token_types", pa.list_(pa.string())),
            ("token_start_lines", pa.list_(pa.int64())),
            ("token_end_lines", pa.list_(pa.int64())),
        ]
    )

    parse_records: list[dict[str, Any]] = []
    token_records: list[dict[str, Any]] = []
    parse_writer: pq.ParquetWriter | None = None
    tokens_writer: pq.ParquetWriter | None = None

    parser_lang = Counter()
    parse_status = Counter()
    parse_status_by_source: dict[str, Counter[str]] = {}
    parse_status_by_label: dict[str, Counter[str]] = {}
    parse_status_by_source_label: dict[str, dict[str, Counter[str]]] = {}
    total_tokens = 0
    max_tokens = 0

    try:
        for idx, raw_row in enumerate(dataset):
            _progress(progress_stream, "syntax_indexed", idx, progress_every)
            row = dict(raw_row)
            _validate_sequential_id(row, idx)
            src = source_name(str(row["source_id"]))
            if idx % checkpoint_every == 0:
                checkpoint_output.parent.mkdir(parents=True, exist_ok=True)
                checkpoint_output.write_text(
                    json.dumps(
                        {
                            "current_id": idx,
                            "current_source_id": str(row["source_id"]),
                            "rows_completed": idx,
                            "parse_status": dict(sorted(parse_status.items())),
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            result = parse_code(str(row["code"]), parsers, max_code_bytes=max_code_bytes)
            tokens = [token.text for token in result.tokens]
            token_types = [token.node_type for token in result.tokens]
            label = _label_key(row["label"])

            exact_hash = exact_token_hash(tokens)
            consistent_hash = (
                type2_consistent_hash(tokens, token_types) if tokens else ""
            )
            blind_hash = type2_blind_hash(tokens, token_types) if tokens else ""
            node_hash = stable_hash_tokens(result.node_types)
            token_count = len(tokens)

            parser_lang[result.lang] += 1
            parse_status[result.parse_status] += 1
            parse_status_by_source.setdefault(src, Counter())[result.parse_status] += 1
            parse_status_by_label.setdefault(result.parse_status, Counter())[label] += 1
            parse_status_by_source_label.setdefault(src, {}).setdefault(
                result.parse_status,
                Counter(),
            )[label] += 1
            total_tokens += token_count
            max_tokens = max(max_tokens, token_count)

            parse_records.append(
                {
                    "id": idx,
                    "source_id": str(row["source_id"]),
                    "source": src,
                    "label": bool(row["label"]),
                    "parser_lang": result.lang,
                    "parse_status": result.parse_status,
                    "error_count": int(result.error_count),
                    "missing_count": int(result.missing_count),
                    "token_count": token_count,
                    "named_node_count": int(result.named_node_count),
                    "exact_token_hash": exact_hash,
                    "type2_consistent_hash": consistent_hash,
                    "type2_blind_hash": blind_hash,
                    "node_type_hash": node_hash,
                }
            )
            token_records.append(
                {
                    "id": idx,
                    "parser_lang": result.lang,
                    "tokens": tokens,
                    "token_types": token_types,
                    "token_start_lines": [token.start_line for token in result.tokens],
                    "token_end_lines": [token.end_line for token in result.tokens],
                }
            )
            if len(parse_records) >= batch_size:
                parse_writer = _write_batch(
                    path=parse_output,
                    schema=parse_schema,
                    records=parse_records,
                    writer=parse_writer,
                )
                tokens_writer = _write_batch(
                    path=tokens_output,
                    schema=tokens_schema,
                    records=token_records,
                    writer=tokens_writer,
                )
        if parse_records:
            parse_writer = _write_batch(
                path=parse_output,
                schema=parse_schema,
                records=parse_records,
                writer=parse_writer,
            )
            tokens_writer = _write_batch(
                path=tokens_output,
                schema=tokens_schema,
                records=token_records,
                writer=tokens_writer,
            )
    finally:
        if parse_writer is not None:
            parse_writer.close()
        if tokens_writer is not None:
            tokens_writer.close()

    if not parse_output.exists() or not tokens_output.exists():
        raise ValueError("Syntax index produced no parquet output.")

    parse_rows = pq.ParquetFile(parse_output).metadata.num_rows
    token_rows = pq.ParquetFile(tokens_output).metadata.num_rows
    if parse_rows != dataset.num_rows or token_rows != dataset.num_rows:
        raise ValueError(
            f"Syntax row count mismatch: parse={parse_rows}, tokens={token_rows}, "
            f"dataset={dataset.num_rows}"
        )

    summary = {
        "dataset": str(dataset_path),
        "work_dir": str(work_dir),
        "parse_output": str(parse_output),
        "tokens_output": str(tokens_output),
        "report": str(report_path),
        "rows": dataset.num_rows,
        "parser_lang": dict(sorted(parser_lang.items())),
        "parse_status": dict(sorted(parse_status.items())),
        "parse_status_by_source": {
            src: dict(sorted(counts.items())) for src, counts in sorted(parse_status_by_source.items())
        },
        "parse_status_by_label": _nested_status_label(parse_status_by_label),
        "parse_status_by_source_label": _nested_source_status_label(
            parse_status_by_source_label
        ),
        "total_tokens": total_tokens,
        "avg_tokens": total_tokens / dataset.num_rows if dataset.num_rows else 0,
        "max_tokens": max_tokens,
        "parse_timeout_ms": parse_timeout_ms,
        "max_code_bytes": max_code_bytes,
        "checkpoint": str(checkpoint_output),
    }
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_syntax_report(report_path, summary)
    return summary


def _load_dropped_ids(path: Path) -> set[int]:
    if not path.exists():
        raise FileNotFoundError(path)
    dropped_ids: set[int] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            row_id = int(record["id"])
            if row_id in dropped_ids:
                raise ValueError(f"Duplicate dropped id {row_id} in {path}:{line_no}")
            dropped_ids.add(row_id)
    return dropped_ids


def filter_syntax_index(
    *,
    source_syntax_dir: Path,
    dropped_records_path: Path,
    output_dir: Path,
    expected_rows: int | None = None,
    batch_size: int = 10_000,
) -> dict[str, Any]:
    source_syntax_dir = Path(source_syntax_dir)
    output_dir = Path(output_dir)
    parse_input = source_syntax_dir / PARSE_FILENAME
    tokens_input = source_syntax_dir / TOKENS_FILENAME
    parse_output = output_dir / PARSE_FILENAME
    tokens_output = output_dir / TOKENS_FILENAME
    summary_output = output_dir / SUMMARY_FILENAME

    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive: {batch_size}")
    if not parse_input.exists():
        raise FileNotFoundError(parse_input)
    if not tokens_input.exists():
        raise FileNotFoundError(tokens_input)

    require_new_outputs(parse_output, tokens_output, summary_output,
                        input_paths=(source_syntax_dir, Path(dropped_records_path)))
    dropped_ids = _load_dropped_ids(Path(dropped_records_path))

    parse_parquet = pq.ParquetFile(parse_input)
    tokens_parquet = pq.ParquetFile(tokens_input)
    if parse_parquet.metadata.num_rows != tokens_parquet.metadata.num_rows:
        raise ValueError(
            "Source syntax parse/token row mismatch: "
            f"{parse_parquet.metadata.num_rows} != {tokens_parquet.metadata.num_rows}"
        )

    parse_writer: pq.ParquetWriter | None = None
    tokens_writer: pq.ParquetWriter | None = None
    parse_records: list[dict[str, Any]] = []
    token_records: list[dict[str, Any]] = []
    parse_status = Counter()
    parser_lang = Counter()
    parse_status_by_source: dict[str, Counter[str]] = {}
    parse_status_by_label: dict[str, Counter[str]] = {}
    parse_status_by_source_label: dict[str, dict[str, Counter[str]]] = {}
    total_tokens = 0
    max_tokens = 0
    kept_rows = 0
    seen_input_rows = 0

    try:
        parse_batches = parse_parquet.iter_batches(batch_size=batch_size)
        token_batches = tokens_parquet.iter_batches(batch_size=batch_size)
        for parse_batch, token_batch in zip(parse_batches, token_batches, strict=True):
            parse_items = parse_batch.to_pylist()
            token_items = token_batch.to_pylist()
            if len(parse_items) != len(token_items):
                raise ValueError(
                    f"Syntax batch row mismatch: {len(parse_items)} != {len(token_items)}"
                )
            for parse_row, token_row in zip(parse_items, token_items, strict=True):
                old_id = int(parse_row["id"])
                if old_id != seen_input_rows or int(token_row["id"]) != seen_input_rows:
                    raise ValueError(
                        "Unexpected source syntax id at row "
                        f"{seen_input_rows}: parse={parse_row['id']}, tokens={token_row['id']}"
                    )
                seen_input_rows += 1
                if old_id in dropped_ids:
                    continue

                parse_item = dict(parse_row)
                token_item = dict(token_row)
                parse_item["id"] = kept_rows
                token_item["id"] = kept_rows
                kept_rows += 1

                status = str(parse_item["parse_status"])
                lang = str(parse_item["parser_lang"])
                source = str(parse_item["source"])
                label = _label_key(parse_item["label"])
                token_count = int(parse_item["token_count"])
                parse_status[status] += 1
                parser_lang[lang] += 1
                parse_status_by_source.setdefault(source, Counter())[status] += 1
                parse_status_by_label.setdefault(status, Counter())[label] += 1
                parse_status_by_source_label.setdefault(source, {}).setdefault(
                    status,
                    Counter(),
                )[label] += 1
                total_tokens += token_count
                max_tokens = max(max_tokens, token_count)

                parse_records.append(parse_item)
                token_records.append(token_item)
                if len(parse_records) >= batch_size:
                    parse_writer = _write_batch(
                        path=parse_output,
                        schema=parse_parquet.schema_arrow,
                        records=parse_records,
                        writer=parse_writer,
                    )
                    tokens_writer = _write_batch(
                        path=tokens_output,
                        schema=tokens_parquet.schema_arrow,
                        records=token_records,
                        writer=tokens_writer,
                    )
        if parse_records:
            parse_writer = _write_batch(
                path=parse_output,
                schema=parse_parquet.schema_arrow,
                records=parse_records,
                writer=parse_writer,
            )
            tokens_writer = _write_batch(
                path=tokens_output,
                schema=tokens_parquet.schema_arrow,
                records=token_records,
                writer=tokens_writer,
            )
    finally:
        if parse_writer is not None:
            parse_writer.close()
        if tokens_writer is not None:
            tokens_writer.close()

    if expected_rows is not None and kept_rows != expected_rows:
        raise ValueError(f"Filtered syntax rows mismatch: {kept_rows} != {expected_rows}")
    if kept_rows != parse_parquet.metadata.num_rows - len(dropped_ids):
        raise ValueError(
            f"Filtered syntax count mismatch: {kept_rows} != "
            f"{parse_parquet.metadata.num_rows} - {len(dropped_ids)}"
        )

    summary = {
        "source_syntax_dir": str(source_syntax_dir),
        "dropped_records": str(dropped_records_path),
        "work_dir": str(output_dir),
        "parse_output": str(parse_output),
        "tokens_output": str(tokens_output),
        "rows": kept_rows,
        "dropped_ids": len(dropped_ids),
        "parser_lang": dict(sorted(parser_lang.items())),
        "parse_status": dict(sorted(parse_status.items())),
        "parse_status_by_source": {
            src: dict(sorted(counts.items())) for src, counts in sorted(parse_status_by_source.items())
        },
        "parse_status_by_label": _nested_status_label(parse_status_by_label),
        "parse_status_by_source_label": _nested_source_status_label(
            parse_status_by_source_label
        ),
        "total_tokens": total_tokens,
        "avg_tokens": total_tokens / kept_rows if kept_rows else 0,
        "max_tokens": max_tokens,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
