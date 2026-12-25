from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from datasets import Dataset

from diagvul.common.config import DatasetConfig
from diagvul.common.io import save_dataset
from diagvul.common.schema import build_record


def _iter_indexed_json_object(path: Path) -> Iterator[tuple[str, dict]]:
    """Stream a pretty-printed pandas orient=index JSON object."""
    record_lines: list[str] = []
    in_record = False

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            stripped = raw_line.strip()
            if not in_record:
                if stripped.startswith('"') and stripped.endswith("{"):
                    record_lines = [raw_line]
                    in_record = True
                continue

            record_lines.append(raw_line)
            if stripped in {"},", "}"}:
                text = "".join(record_lines).strip()
                if text.endswith(","):
                    text = text[:-1]
                payload = json.loads("{" + text + "}")
                if len(payload) != 1:
                    raise ValueError(f"Expected one BigVul record, got {len(payload)}.")
                key, value = next(iter(payload.items()))
                if not isinstance(value, dict):
                    raise ValueError(f"BigVul record `{key}` is not a mapping.")
                yield key, value
                in_record = False

    if in_record:
        raise ValueError(f"Unclosed BigVul record in {path}.")


def _to_bool(value: object) -> bool:
    text = str(value).strip().lower()
    if text in {"1", "true", "yes"}:
        return True
    if text in {"0", "false", "no"}:
        return False
    raise ValueError(f"Invalid BigVul vul label: {value!r}")


def _has_text(value: object) -> bool:
    text = "" if value is None else str(value).strip()
    return text.lower() not in {"", "nan", "none", "null", "0", "0.0", "[]"}


def _description(item: dict) -> str:
    if _has_text(item.get("Summary")):
        return str(item["Summary"])
    if _has_text(item.get("commit_message")):
        return str(item["commit_message"])
    return ""


def _deleted_relative_lines(item: dict) -> list[int]:
    deleted_text = item.get("lines_before")
    if not _has_text(deleted_text):
        return []

    deleted_lines = str(deleted_text).splitlines()
    code_lines = str(item.get("func_before", "")).splitlines()
    if not deleted_lines or not code_lines:
        return []

    deleted_count = len(deleted_lines)
    for start_idx in range(0, len(code_lines) - deleted_count + 1):
        if code_lines[start_idx : start_idx + deleted_count] == deleted_lines:
            return list(range(start_idx + 1, start_idx + deleted_count + 1))

    stripped_deleted = [line.strip() for line in deleted_lines if line.strip()]
    stripped_code = [line.strip() for line in code_lines]
    if not stripped_deleted:
        return []

    stripped_count = len(stripped_deleted)
    for start_idx in range(0, len(stripped_code) - stripped_count + 1):
        if stripped_code[start_idx : start_idx + stripped_count] == stripped_deleted:
            return list(range(start_idx + 1, start_idx + stripped_count + 1))

    lines: list[int] = []
    for deleted_line in stripped_deleted:
        lines.extend(idx + 1 for idx, code_line in enumerate(stripped_code) if code_line == deleted_line)
    return list(dict.fromkeys(lines))


def build(config: DatasetConfig) -> Dataset:
    path = config.raw_path
    if not path.exists():
        raise FileNotFoundError(path)

    def records() -> Iterator[dict]:
        for key, item in _iter_indexed_json_object(path):
            code = item.get("func_before")
            if not str(code or "").strip():
                continue
            label = _to_bool(item.get("vul"))
            yield build_record(
                source_id=f"BigVul/{path.name}#{key}",
                split="all",
                project=item.get("project", ""),
                cwe_id=item.get("CWE ID"),
                code=code,
                fixed_code=item.get("func_after", ""),
                lines=_deleted_relative_lines(item) if label else [],
                description=_description(item),
                label=label,
            )

    return save_dataset(records(), config.output_path)
