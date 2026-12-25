from __future__ import annotations

import csv
import sys
import warnings
from pathlib import Path
from typing import Any

from datasets import Dataset

from diagvul.common.config import DatasetConfig
from diagvul.common.io import save_dataset
from diagvul.common.schema import build_record


REQUIRED_COLUMNS = {
    "cwe_id",
    "func_before",
    "func_after",
    "commit_msg",
    "programming_language",
    "repo_name",
}
ALLOWED_LANGUAGES = {"c", "cpp"}


def _source_file(raw_path: Path) -> Path:
    path = raw_path / "BenchVul.csv" if raw_path.is_dir() else raw_path
    if not path.exists():
        raise FileNotFoundError(f"BenchVul source file not found: {path}")
    return path


def _clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    return "" if text.strip().lower() in {"", "nan", "none", "null"} else text


def _description(row: dict[str, Any]) -> str:
    commit_msg = _clean(row.get("commit_msg"))
    if commit_msg:
        return commit_msg

    vulnerability_type = _clean(row.get("vulnerability_type"))
    attack_vector = _clean(row.get("attack_vector"))
    if vulnerability_type and attack_vector:
        return f"{vulnerability_type}\n\n{attack_vector}"
    return attack_vector or vulnerability_type


def build(config: DatasetConfig) -> Dataset:
    source_file = _source_file(config.raw_path)
    csv.field_size_limit(sys.maxsize)

    records: list[dict] = []
    skipped_language = 0
    skipped_empty_code = 0
    with source_file.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"BenchVul CSV has no header: {source_file}")
        missing = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(f"BenchVul CSV missing columns: {sorted(missing)}")

        for idx, row in enumerate(reader):
            language = _clean(row["programming_language"]).lower()
            if language not in ALLOWED_LANGUAGES:
                skipped_language += 1
                continue

            source_id = f"{config.name}/BenchVul.csv#{idx}"
            try:
                records.append(
                    build_record(
                        source_id=source_id,
                        split="all",
                        project=_clean(row["repo_name"]),
                        cwe_id=_clean(row["cwe_id"]),
                        code=row["func_before"],
                        fixed_code=_clean(row["func_after"]),
                        lines=[],
                        description=_description(row),
                        label=True,
                    )
                )
            except ValueError as exc:
                if "Empty code" in str(exc):
                    skipped_empty_code += 1
                    continue
                raise

    if skipped_language:
        warnings.warn(
            f"Skipped {skipped_language} BenchVul rows outside languages {sorted(ALLOWED_LANGUAGES)}.",
            stacklevel=2,
        )
    if skipped_empty_code:
        warnings.warn(f"Skipped {skipped_empty_code} BenchVul rows with empty code.", stacklevel=2)
    if not records:
        raise ValueError("BenchVul produced no records.")
    return save_dataset(records, config.output_path)
