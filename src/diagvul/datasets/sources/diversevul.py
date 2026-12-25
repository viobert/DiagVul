from __future__ import annotations

import json
from typing import Any, Iterator

from datasets import Dataset

from diagvul.common.config import DatasetConfig
from diagvul.common.io import save_dataset
from diagvul.common.schema import build_record

REQUIRED_COLUMNS = {
    "func",
    "target",
    "cwe",
    "project",
    "message",
}


def build(config: DatasetConfig) -> Dataset:
    if not config.raw_path.exists():
        raise FileNotFoundError(f"DiverseVul raw path does not exist: {config.raw_path}")
    if not config.raw_path.is_file():
        raise ValueError(f"DiverseVul raw path must be a JSONL file: {config.raw_path}")

    def records() -> Iterator[dict[str, Any]]:
        with config.raw_path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = _parse_json(line, line_no)
                _require_columns(line_no, row)
                source_id = f"{config.name}/{config.raw_path.name}#L{line_no}"
                try:
                    yield build_record(
                        source_id=source_id,
                        split="all",
                        project=row["project"],
                        cwe_id=row["cwe"],
                        code=row["func"],
                        fixed_code="",
                        lines=[],
                        description=row["message"],
                        label=_label(row["target"], source_id),
                    )
                except ValueError as exc:
                    if "Empty code" not in str(exc):
                        raise

    return save_dataset(records(), config.output_path)


def _parse_json(line: str, line_no: int) -> dict[str, Any]:
    try:
        row = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in DiverseVul at line {line_no}.") from exc
    if not isinstance(row, dict):
        raise ValueError(f"DiverseVul line {line_no} must be a JSON object.")
    return row


def _require_columns(line_no: int, row: dict[str, Any]) -> None:
    missing = sorted(REQUIRED_COLUMNS - set(row))
    if missing:
        raise ValueError(f"DiverseVul line {line_no} is missing required columns: {missing}")


def _label(value: Any, source_id: str) -> bool:
    text = "" if value is None else str(value).strip().lower()
    if text in {"1", "1.0", "true"}:
        return True
    if text in {"0", "0.0", "false"}:
        return False
    raise ValueError(f"Invalid DiverseVul target `{value}` for {source_id}.")
