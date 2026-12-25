from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Iterator

import pyarrow.parquet as pq
from datasets import Dataset

from diagvul.common.config import DatasetConfig
from diagvul.common.io import save_dataset
from diagvul.common.schema import build_record

REQUIRED_COLUMNS = {
    "idx",
    "project",
    "commit_message",
    "is_vulnerable",
    "func_body",
    "changed_lines",
    "cwe_list",
}


def build(config: DatasetConfig) -> Dataset:
    if not config.raw_path.exists():
        raise FileNotFoundError(f"SecVulEval raw path does not exist: {config.raw_path}")
    if not config.raw_path.is_dir():
        raise ValueError(f"SecVulEval raw path must be a directory: {config.raw_path}")

    parquet_files = sorted(config.raw_path.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No SecVulEval parquet files found under {config.raw_path}")

    def records() -> Iterator[dict[str, Any]]:
        for path in parquet_files:
            table = pq.read_table(path)
            _require_columns(path, table.column_names)
            for row_idx, row in enumerate(table.to_pylist()):
                source_id = _source_id(config, path, row, row_idx)
                label = _label(row["is_vulnerable"], source_id)
                try:
                    yield build_record(
                        source_id=source_id,
                        split="all",
                        project=row["project"],
                        cwe_id=row["cwe_list"],
                        code=row["func_body"],
                        fixed_code="",
                        lines=_changed_relative_lines(row["changed_lines"], row["func_body"], source_id)
                        if label
                        else [],
                        description=row["commit_message"],
                        label=label,
                    )
                except ValueError as exc:
                    if "Empty code" not in str(exc):
                        raise

    return save_dataset(records(), config.output_path)


def _require_columns(path: Path, columns: list[str]) -> None:
    missing = sorted(REQUIRED_COLUMNS - set(columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def _source_id(config: DatasetConfig, path: Path, row: dict[str, Any], row_idx: int) -> str:
    idx = row.get("idx")
    suffix = idx if idx is not None else row_idx
    return f"{config.name}/{path.name}#{suffix}"


def _label(value: Any, source_id: str) -> bool:
    if isinstance(value, bool):
        return value
    text = "" if value is None else str(value).strip().lower()
    if text in {"1", "1.0", "true"}:
        return True
    if text in {"0", "0.0", "false"}:
        return False
    raise ValueError(f"Invalid SecVulEval is_vulnerable `{value}` for {source_id}.")


def _parse_changed_lines(value: Any, source_id: str) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"nan", "none", "null"}:
            return []
        try:
            parsed = ast.literal_eval(text)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"Invalid SecVulEval changed_lines for {source_id}.") from exc
    else:
        parsed = value

    if not isinstance(parsed, list):
        raise ValueError(f"SecVulEval changed_lines must be a list for {source_id}.")
    return parsed


def _changed_relative_lines(value: Any, code: Any, source_id: str) -> list[int]:
    changed_lines = _parse_changed_lines(value, source_id)
    if not changed_lines:
        return []

    code_lines = str(code or "").splitlines(keepends=True)
    stripped_code_lines = [line.strip() for line in code_lines]
    lines: list[int] = []
    for idx, item in enumerate(changed_lines):
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            raise ValueError(f"SecVulEval changed_lines[{idx}] must contain a line number and text.")
        changed_text = str(item[1])
        matches = [line_no + 1 for line_no, code_line in enumerate(code_lines) if code_line == changed_text]
        if not matches:
            stripped = changed_text.strip()
            if stripped:
                matches = [
                    line_no + 1 for line_no, code_line in enumerate(stripped_code_lines) if code_line == stripped
                ]
        lines.extend(matches)
    return list(dict.fromkeys(lines))
