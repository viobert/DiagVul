from __future__ import annotations

import json
import warnings
from pathlib import Path

from datasets import Dataset

from diagvul.common.config import DatasetConfig
from diagvul.common.io import save_dataset
from diagvul.common.schema import build_record


SOURCE_FILES = (
    ("vulnerables.json", True),
    ("non-vulnerables.json", False),
)
REQUIRED_KEYS = {"code", "project"}


def _load_rows(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"REVEAL source file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"REVEAL source must be a JSON list: {path}")
    return data


def build(config: DatasetConfig) -> Dataset:
    records: list[dict] = []
    skipped_empty_code = 0

    for filename, label in SOURCE_FILES:
        rows = _load_rows(config.raw_path / filename)
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"REVEAL {filename} row #{idx} must be a mapping.")
            missing = REQUIRED_KEYS - row.keys()
            if missing:
                raise ValueError(f"REVEAL {filename} row #{idx} missing keys: {sorted(missing)}")

            source_id = f"{config.name}/{filename}#{idx}"
            try:
                records.append(
                    build_record(
                        source_id=source_id,
                        split="all",
                        project=row["project"],
                        cwe_id=[],
                        code=row["code"],
                        fixed_code="",
                        lines=[],
                        description="",
                        label=label,
                    )
                )
            except ValueError as exc:
                if "Empty code" in str(exc):
                    skipped_empty_code += 1
                    continue
                raise

    if skipped_empty_code:
        warnings.warn(f"Skipped {skipped_empty_code} REVEAL rows with empty code.", stacklevel=2)
    if not records:
        raise ValueError("REVEAL produced no records.")
    return save_dataset(records, config.output_path)
