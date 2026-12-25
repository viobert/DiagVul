from __future__ import annotations

import json
import warnings
from pathlib import Path

from datasets import Dataset

from diagvul.common.config import DatasetConfig
from diagvul.common.io import save_dataset
from diagvul.common.schema import build_record


REQUIRED_KEYS = {"project", "target", "func"}


def _source_file(raw_path: Path) -> Path:
    path = raw_path / "function.json" if raw_path.is_dir() else raw_path
    if not path.exists():
        raise FileNotFoundError(f"Devign source file not found: {path}")
    return path


def build(config: DatasetConfig) -> Dataset:
    source_file = _source_file(config.raw_path)
    data = json.loads(source_file.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Devign source must be a JSON list: {source_file}")

    records: list[dict] = []
    skipped_empty_code = 0
    for idx, row in enumerate(data):
        if not isinstance(row, dict):
            raise ValueError(f"Devign row #{idx} must be a mapping.")
        missing = REQUIRED_KEYS - row.keys()
        if missing:
            raise ValueError(f"Devign row #{idx} missing keys: {sorted(missing)}")

        source_id = f"{config.name}/function.json#{idx}"
        try:
            records.append(
                build_record(
                    source_id=source_id,
                    split="all",
                    project=row["project"],
                    cwe_id=[],
                    code=row["func"],
                    fixed_code="",
                    lines=[],
                    description="",
                    label=row["target"],
                )
            )
        except ValueError as exc:
            if "Empty code" in str(exc):
                skipped_empty_code += 1
                continue
            raise

    if skipped_empty_code:
        warnings.warn(f"Skipped {skipped_empty_code} Devign rows with empty code.", stacklevel=2)
    if not records:
        raise ValueError("Devign produced no records.")
    return save_dataset(records, config.output_path)
