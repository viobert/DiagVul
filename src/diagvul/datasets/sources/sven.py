from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

from datasets import Dataset

from diagvul.common.config import DatasetConfig
from diagvul.common.io import save_dataset
from diagvul.common.schema import build_record


REQUIRED_KEYS = {"func_src_before", "func_src_after", "file_name", "vul_type"}
ALLOWED_SUFFIXES = {".c", ".cpp", ".cc"}
SPLIT_DIRS = {"train": "train", "val": "valid"}


def _project_from_commit(commit_link: Any) -> str:
    text = "" if commit_link is None else str(commit_link).strip()
    marker = "github.com/"
    if marker not in text:
        return ""
    tail = text.split(marker, 1)[1]
    parts = [part for part in tail.split("/") if part]
    if len(parts) < 2:
        return ""
    return f"{parts[0]}/{parts[1]}"


def _deleted_line_numbers(line_changes: Any, source_id: str) -> list[Any]:
    if line_changes in (None, ""):
        return []
    if not isinstance(line_changes, dict):
        raise ValueError(f"SVEN {source_id} field `line_changes` must be a mapping.")
    deleted = line_changes.get("deleted") or []
    if not isinstance(deleted, list):
        raise ValueError(f"SVEN {source_id} field `line_changes.deleted` must be a list.")

    lines: list[Any] = []
    for idx, item in enumerate(deleted):
        if not isinstance(item, dict):
            raise ValueError(f"SVEN {source_id} deleted line #{idx} must be a mapping.")
        if "line_no" in item:
            lines.append(item["line_no"])
    return lines


def _iter_source_files(raw_path: Path) -> list[tuple[str, Path]]:
    train_val_root = raw_path if (raw_path / "train").exists() else raw_path / "data_train_val"
    if not train_val_root.exists():
        raise FileNotFoundError(f"SVEN data_train_val directory not found: {train_val_root}")

    files: list[tuple[str, Path]] = []
    for dirname, split in SPLIT_DIRS.items():
        split_dir = train_val_root / dirname
        if not split_dir.exists():
            raise FileNotFoundError(f"SVEN split directory not found: {split_dir}")
        split_files = sorted(split_dir.glob("*.jsonl"))
        if not split_files:
            raise FileNotFoundError(f"SVEN split directory has no jsonl files: {split_dir}")
        files.extend((split, path) for path in split_files)
    return files


def build(config: DatasetConfig) -> Dataset:
    source_files = _iter_source_files(config.raw_path)

    records: list[dict] = []
    skipped_language = 0
    skipped_empty_code = 0
    for split, path in source_files:
        with path.open(encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                source_id = f"{config.name}/{path.relative_to(config.raw_path).as_posix()}#{idx}"
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid SVEN JSONL row: {source_id}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"SVEN row must be a mapping: {source_id}")
                missing = REQUIRED_KEYS - row.keys()
                if missing:
                    raise ValueError(f"SVEN {source_id} missing keys: {sorted(missing)}")

                suffix = Path(str(row["file_name"])).suffix.lower()
                if suffix not in ALLOWED_SUFFIXES:
                    skipped_language += 1
                    continue

                try:
                    records.append(
                        build_record(
                            source_id=source_id,
                            split=split,
                            project=_project_from_commit(row.get("commit_link")),
                            cwe_id=row["vul_type"],
                            code=row["func_src_before"],
                            fixed_code=row["func_src_after"],
                            lines=_deleted_line_numbers(row.get("line_changes"), source_id),
                            description="",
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
            f"Skipped {skipped_language} SVEN rows outside suffixes {sorted(ALLOWED_SUFFIXES)}.",
            stacklevel=2,
        )
    if skipped_empty_code:
        warnings.warn(f"Skipped {skipped_empty_code} SVEN rows with empty code.", stacklevel=2)
    if not records:
        raise ValueError("SVEN produced no records.")
    return save_dataset(records, config.output_path)
