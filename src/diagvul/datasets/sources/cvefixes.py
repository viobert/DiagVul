from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import pyarrow.parquet as pq
from datasets import Dataset

from diagvul.common.config import DatasetConfig
from diagvul.common.io import save_dataset
from diagvul.common.schema import build_record

REQUIRED_COLUMNS = {
    "language",
    "vulnerable_code",
    "fixed_code",
    "cwe_id",
    "cve_description",
    "repo_url",
}


def build(config: DatasetConfig) -> Dataset:
    if not config.raw_path.exists():
        raise FileNotFoundError(f"CVEfixes raw path does not exist: {config.raw_path}")
    if not config.raw_path.is_dir():
        raise ValueError(f"CVEfixes raw path must be a directory: {config.raw_path}")

    parquet_files = sorted(config.raw_path.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No CVEfixes parquet files found under {config.raw_path}")

    def records() -> Iterator[dict[str, Any]]:
        for path in parquet_files:
            table = pq.read_table(path)
            _require_columns(path, table.column_names)
            for row_idx, row in enumerate(table.to_pylist()):
                language = _clean_text(row["language"]).lower()
                if language not in {"c", "c++"}:
                    continue
                source_id = _source_id(config, path, row_idx)
                try:
                    yield build_record(
                        source_id=source_id,
                        split="all",
                        project=row["repo_url"],
                        cwe_id=row["cwe_id"],
                        code=row["vulnerable_code"],
                        fixed_code=row["fixed_code"],
                        lines=[],
                        description=row["cve_description"],
                        label=True,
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


def _clean_text(value: Any) -> str:
    return "" if value is None else str(value).strip()
