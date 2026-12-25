from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator
from urllib.parse import urlparse

from datasets import Dataset

from diagvul.common.config import DatasetConfig
from diagvul.common.io import save_dataset
from diagvul.common.schema import build_record

ALLOWED_LANG_DIRS = {"c", "cpp", "cc"}


def _project_from_url(url: str) -> str:
    parsed = urlparse(url)
    parts = [part for part in parsed.path.split("/") if part]
    if parsed.netloc.lower() != "github.com" or len(parts) < 2:
        return ""
    return f"{parts[0]}/{parts[1]}"


def _load_projects(root: Path) -> dict[str, str]:
    metadata_path = root / "metadata.json"
    if not metadata_path.exists():
        return {}

    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"CrossVul metadata must be a list: {metadata_path}")

    projects: dict[str, str] = {}
    for item in data:
        if not isinstance(item, dict):
            raise ValueError(f"CrossVul metadata item must be an object: {metadata_path}")
        project = _project_from_url(str(item.get("url", "")))
        files = item.get("files", [])
        if not isinstance(files, list):
            raise ValueError(f"CrossVul metadata item has invalid files: {metadata_path}")
        for file_item in files:
            if not isinstance(file_item, dict):
                raise ValueError(f"CrossVul metadata file item must be an object: {metadata_path}")
            database_name = file_item.get("database_name")
            if not database_name:
                continue
            projects[str(database_name)] = project
    return projects


def build(config: DatasetConfig) -> Dataset:
    root = config.raw_path
    if not root.exists():
        raise FileNotFoundError(root)
    if not root.is_dir():
        raise ValueError(f"CrossVul raw path must be a directory: {root}")

    project_by_database_name = _load_projects(root)

    def records() -> Iterator[dict]:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            parts = path.relative_to(root).parts
            if len(parts) != 3:
                continue
            cwe_id, lang_dir, filename = parts
            if lang_dir not in ALLOWED_LANG_DIRS:
                continue
            label_prefix = filename.split("_", 1)[0]
            if label_prefix == "bad":
                label = True
            elif label_prefix == "good":
                label = False
            else:
                raise ValueError(f"Unexpected CrossVul label in path: {path}")

            code = path.read_text(encoding="utf-8", errors="replace")
            if not code.strip():
                continue
            yield build_record(
                source_id=f"CrossVul/{path.relative_to(root)}",
                split="all",
                project=project_by_database_name.get(filename, ""),
                cwe_id=cwe_id if cwe_id != "None" else None,
                code=code,
                fixed_code="",
                lines=None,
                description="",
                label=label,
            )

    return save_dataset(records(), config.output_path)
