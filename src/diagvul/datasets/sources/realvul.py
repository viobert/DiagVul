from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import pyarrow.parquet as pq
from datasets import Dataset

from diagvul.common.config import DatasetConfig
from diagvul.common.io import save_dataset
from diagvul.common.schema import build_record

REQUIRED_COLUMNS = {
    "dataset_type",
    "project",
    "target",
    "code",
    "CWE",
    "vulnerable_line_numbers",
}

SPLIT_MAP = {
    "train_val": "train",
    "test": "test",
}


def build(config: DatasetConfig) -> Dataset:
    if not config.raw_path.exists():
        raise FileNotFoundError(f"RealVul raw path does not exist: {config.raw_path}")
    if not config.raw_path.is_dir():
        raise ValueError(f"RealVul raw path must be a directory: {config.raw_path}")

    parquet_files = sorted(config.raw_path.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No RealVul parquet files found under {config.raw_path}")

    def records() -> Iterator[dict[str, Any]]:
        for path in parquet_files:
            table = pq.read_table(path)
            _require_columns(path, table.column_names)
            for row_idx, row in enumerate(table.to_pylist()):
                source_id = _source_id(config, path, row_idx)
                try:
                    yield build_record(
                        source_id=source_id,
                        split=_split(row["dataset_type"], source_id),
                        project=row["project"],
                        cwe_id=row["CWE"],
                        code=row["code"],
                        fixed_code="",
                        lines=row["vulnerable_line_numbers"],
                        description="",
                        label=_label(row["target"], source_id),
                    )
                except ValueError as exc:
                    if "Empty code" not in str(exc):
                        raise

    return save_dataset(records(), config.output_path)


def _require_columns(path: Path, columns: list[str]) -> None:
    missing = sorted(REQUIRED_COLUMNS - set(columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def _source_id(config: DatasetConfig, path: Path, row_idx: int) -> str:
    return f"{config.name}/{path.name}#{row_idx}"


def _split(value: Any, source_id: str) -> str:
    key = "" if value is None else str(value).strip()
    try:
        return SPLIT_MAP[key]
    except KeyError as exc:
        raise ValueError(f"Invalid RealVul dataset_type `{key}` for {source_id}.") from exc


def _label(value: Any, source_id: str) -> bool:
    text = "" if value is None else str(value).strip().lower()
    if text in {"1", "1.0", "true"}:
        return True
    if text in {"0", "0.0", "false"}:
        return False
    raise ValueError(f"Invalid RealVul target `{value}` for {source_id}.")
