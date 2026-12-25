from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from datasets import Dataset

from diagvul.common.config import DatasetConfig
from diagvul.common.io import save_dataset
from diagvul.common.schema import build_record

REQUIRED_COLUMNS = {
    "function",
    "function_numbers",
    "target",
    "line_numbers",
    "cwe_id",
    "cve_description",
    "project",
    "file_language",
}

LANGUAGES = {"c", "cpp", "cc"}
SPLIT_FILES = {
    "train_c_cpp_repository2.jsonl": "train",
    "valid_c_cpp_repository2.jsonl": "valid",
    "test_c_cpp_repository2.jsonl": "test",
}


def build(config: DatasetConfig) -> Dataset:
    if not config.raw_path.exists():
        raise FileNotFoundError(f"ReposVul raw path does not exist: {config.raw_path}")
    if not config.raw_path.is_dir():
        raise ValueError(f"ReposVul raw path must be a directory: {config.raw_path}")

    def records() -> Iterator[dict[str, Any]]:
        for filename, split in SPLIT_FILES.items():
            path = config.raw_path / filename
            if not path.exists():
                raise FileNotFoundError(f"Missing ReposVul split file: {path}")
            yield from _read_split(config, path, split)

    return save_dataset(records(), config.output_path)

def _read_split(config: DatasetConfig, path: Path, split: str) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = _parse_json(path, line, line_no)
            _require_columns(path, line_no, row)
            language = "" if row["file_language"] is None else str(row["file_language"]).strip().lower()
            if language not in LANGUAGES:
                continue
            source_id = f"{config.name}/{path.name}#L{line_no}"
            label = _label(row["target"], source_id)
            try:
                yield build_record(
                    source_id=source_id,
                    split=split,
                    project=row["project"],
                    cwe_id=row["cwe_id"],
                    code=row["function"],
                    fixed_code="",
                    lines=_changed_relative_lines(row, source_id) if label else [],
                    description=row["cve_description"],
                    label=label,
                )
            except ValueError as exc:
                if "Empty code" not in str(exc):
                    raise


def _parse_json(path: Path, line: str, line_no: int) -> dict[str, Any]:
    try:
        row = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path} at line {line_no}.") from exc
    if not isinstance(row, dict):
        raise ValueError(f"{path} line {line_no} must be a JSON object.")
    return row


def _require_columns(path: Path, line_no: int, row: dict[str, Any]) -> None:
    missing = sorted(REQUIRED_COLUMNS - set(row))
    if missing:
        raise ValueError(f"{path} line {line_no} is missing required columns: {missing}")


def _label(value: Any, source_id: str) -> bool:
    text = "" if value is None else str(value).strip().lower()
    if text in {"1", "1.0", "true"}:
        return True
    if text in {"0", "0.0", "false"}:
        return False
    raise ValueError(f"Invalid ReposVul target `{value}` for {source_id}.")


def _changed_relative_lines(row: dict[str, Any], source_id: str) -> list[int]:
    line_numbers = row.get("line_numbers") or []
    if not line_numbers:
        return []
    if not isinstance(line_numbers, list):
        raise ValueError(f"ReposVul {source_id} field `line_numbers` must be a list.")

    function_numbers = row.get("function_numbers")
    if not isinstance(function_numbers, dict):
        raise ValueError(f"ReposVul {source_id} field `function_numbers` must be a mapping.")

    try:
        function_start = int(function_numbers["function_start"])
        function_end = int(function_numbers["function_end"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"ReposVul {source_id} has invalid `function_numbers`.") from exc

    lines: list[int] = []
    for idx, item in enumerate(line_numbers):
        if not isinstance(item, dict):
            raise ValueError(f"ReposVul {source_id} line_numbers[{idx}] must be a mapping.")
        try:
            line_start = int(item["line_start"])
            line_end = int(item["line_end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"ReposVul {source_id} has invalid line_numbers[{idx}].") from exc

        overlap_start = max(line_start, function_start)
        overlap_end = min(line_end, function_end)
        if overlap_start <= overlap_end:
            lines.extend(range(overlap_start - function_start + 1, overlap_end - function_start + 2))

    return list(dict.fromkeys(lines))
