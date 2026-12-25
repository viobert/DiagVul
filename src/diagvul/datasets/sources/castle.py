from __future__ import annotations

import json
import warnings
from pathlib import Path

from datasets import Dataset

from diagvul.common.config import DatasetConfig
from diagvul.common.io import save_dataset
from diagvul.common.schema import build_record


REQUIRED_KEYS = {"code", "vulnerable", "cwe", "lines", "description", "id"}


def _source_file(raw_path: Path) -> Path:
    if raw_path.is_file():
        path = raw_path
    else:
        candidates = [
            raw_path / "CASTLE-C250.json",
            raw_path / "datasets" / "CASTLE-C250.json",
            raw_path / "CASTLE-Benchmark-main" / "datasets" / "CASTLE-C250.json",
        ]
        path = next((candidate for candidate in candidates if candidate.exists()), candidates[-1])
    if not path.exists():
        raise FileNotFoundError(f"CASTLE source file not found: {path}")
    return path


def _relative_source(path: Path, raw_path: Path) -> str:
    try:
        return path.relative_to(raw_path).as_posix()
    except ValueError:
        return path.name


def build(config: DatasetConfig) -> Dataset:
    source_file = _source_file(config.raw_path)
    data = json.loads(source_file.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"CASTLE source must be a JSON mapping: {source_file}")
    tests = data.get("tests")
    if not isinstance(tests, list):
        raise ValueError(f"CASTLE source missing list field `tests`: {source_file}")

    records: list[dict] = []
    skipped_empty_code = 0
    source_rel = _relative_source(source_file, config.raw_path)
    for idx, row in enumerate(tests):
        if not isinstance(row, dict):
            raise ValueError(f"CASTLE tests row #{idx} must be a mapping.")
        missing = REQUIRED_KEYS - row.keys()
        if missing:
            raise ValueError(f"CASTLE tests row #{idx} missing keys: {sorted(missing)}")

        source_id = f"{config.name}/{source_rel}#{row['id']}"
        try:
            records.append(
                build_record(
                    source_id=source_id,
                    split="all",
                    project="CASTLE-Benchmark",
                    cwe_id=row["cwe"],
                    code=row["code"],
                    fixed_code="",
                    lines=row["lines"],
                    description=row["description"],
                    label=row["vulnerable"],
                )
            )
        except ValueError as exc:
            if "Empty code" in str(exc):
                skipped_empty_code += 1
                continue
            raise

    if skipped_empty_code:
        warnings.warn(f"Skipped {skipped_empty_code} CASTLE rows with empty code.", stacklevel=2)
    if not records:
        raise ValueError("CASTLE produced no records.")
    return save_dataset(records, config.output_path)
