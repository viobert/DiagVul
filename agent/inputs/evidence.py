from __future__ import annotations

import difflib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from agent.config import DEFAULT_CWE_INDEX_VERSION, default_cwe_index_path


def normalize_cwe(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw_items = [value]
    elif isinstance(value, (list, tuple, set)):
        raw_items = list(value)
    else:
        raw_items = [str(value)]

    cwes: list[str] = []
    for item in raw_items:
        if item is None:
            continue
        text = str(item).strip()
        if not text or text.lower() == "nan":
            continue
        if text.startswith("[") and text.endswith("]"):
            # Some sources store Python-list-like strings; keep parsing simple and fail closed.
            text = text.strip("[]").replace("'", "").replace('"', "")
            parts = [part.strip() for part in text.split(",")]
        else:
            parts = [text]
        for part in parts:
            if not part:
                continue
            normalized = part.upper()
            if normalized.startswith("CWE-"):
                suffix = normalized.removeprefix("CWE-")
                cwes.append(f"CWE-{int(suffix)}" if suffix.isdigit() else normalized)
            elif normalized.startswith("NVD-CWE-"):
                suffix = normalized.removeprefix("NVD-CWE-")
                cwes.append(f"NVD-CWE-{int(suffix)}" if suffix.isdigit() else normalized)
            elif normalized.isdigit():
                cwes.append(f"CWE-{int(normalized)}")
            else:
                cwes.append(part)
    return list(dict.fromkeys(cwes))


LINE_NUMBER_BASE = 1


def numbered_code_text(code: str) -> str:
    lines = str(code).splitlines()
    if not lines:
        return ""
    width = len(str(LINE_NUMBER_BASE + len(lines) - 1))
    return "\n".join(
        f"{line_no:>{width}}: {text}"
        for line_no, text in enumerate(lines, start=LINE_NUMBER_BASE)
    )


def _numbered_code_text(code: str) -> str:
    return numbered_code_text(code)


def _diff_evidence(code: str, fixed_code: str) -> dict[str, Any]:
    if not str(fixed_code).strip():
        return {"hunks": []}

    original_lines = str(code).splitlines()
    fixed_lines = str(fixed_code).splitlines()
    diff = list(
        difflib.unified_diff(
            original_lines,
            fixed_lines,
            fromfile="code",
            tofile="fixed_code",
            lineterm="",
            n=3,
        )
    )
    return {
        "hunks": diff,
    }


def _validate_labeled_lines(lines: list[int], code_line_count: int, sample_id: Any) -> list[int]:
    invalid_lines = [
        line for line in lines if line < LINE_NUMBER_BASE or line >= LINE_NUMBER_BASE + code_line_count
    ]
    if invalid_lines:
        raise ValueError(
            f"Dataset lines out of range for sample id={sample_id!r}: "
            f"lines={invalid_lines}, code_line_count={code_line_count}."
        )
    return lines


def _normalize_lines_strict(value: Any, sample_id: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() == "nan":
            return []
        items = [part.strip() for part in text.replace(";", ",").split(",")]
    elif isinstance(value, (list, tuple, set)):
        items = list(value)
    else:
        items = [value]

    lines: list[int] = []
    invalid: list[Any] = []
    for item in items:
        if item is None:
            continue
        if isinstance(item, bool):
            invalid.append(item)
            continue
        text = str(item).strip()
        if not text:
            continue
        try:
            numeric = float(text)
        except ValueError:
            invalid.append(item)
            continue
        if not numeric.is_integer():
            invalid.append(item)
            continue
        lines.append(int(numeric))
    if invalid:
        raise ValueError(
            f"Invalid dataset line value(s) for sample id={sample_id!r}: {invalid}."
        )
    return list(dict.fromkeys(lines))


def _is_standard_cwe_id(cwe_id: str) -> bool:
    return cwe_id.startswith("CWE-") and cwe_id.removeprefix("CWE-").isdigit()


@lru_cache(maxsize=4)
def _load_cwe_index(index_path: str) -> dict[str, dict[str, str]]:
    path = Path(index_path)
    if not path.exists():
        raise FileNotFoundError(f"CWE index file not found: {path}")
    if path.is_dir():
        meta_path = path / "cwe_meta.json"
        text_path = path / "cwe_text.jsonl"
        if not meta_path.is_file() or not text_path.is_file():
            raise FileNotFoundError(
                "Method-neutral CWE metadata requires cwe_meta.json and cwe_text.jsonl "
                f"in {path}."
            )
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        nodes = metadata.get("nodes") if isinstance(metadata, dict) else None
        if not isinstance(nodes, dict):
            raise ValueError(f"CWE metadata nodes must be an object: {meta_path}")
        index: dict[str, dict[str, str]] = {}
        with text_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"Expected object at {text_path}:{line_number}.")
                cwe_id = str(row.get("cwe_id") or "")
                node = nodes.get(cwe_id) or {}
                name = str(node.get("name") or row.get("name") or "").strip()
                description = str(row.get("semantic_text") or "").strip()
                if not cwe_id or not name or not description:
                    raise ValueError(f"Incomplete CWE metadata at {text_path}:{line_number}.")
                index[cwe_id] = {"name": name, "description": description}
        for cwe_id, node in nodes.items():
            if cwe_id in index:
                continue
            if not isinstance(node, dict):
                raise ValueError(f"CWE metadata node must be an object for {cwe_id}: {meta_path}")
            name = str(node.get("name") or "").strip()
            if not name:
                raise ValueError(f"CWE metadata node missing name for {cwe_id}: {meta_path}")
            status = str(node.get("status") or "").strip()
            kind = str(node.get("kind") or "").strip()
            mapping_usage = str(node.get("mapping_usage") or "").strip()
            qualifiers = [
                f"kind={kind}" if kind else "",
                f"status={status}" if status else "",
                f"mapping_usage={mapping_usage}" if mapping_usage else "",
            ]
            suffix = "; ".join(item for item in qualifiers if item)
            description = (
                f"{name}. Metadata-only CWE node"
                + (f" ({suffix})." if suffix else ".")
            )
            index[str(cwe_id)] = {"name": name, "description": description}
        return index
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"CWE index must be a JSON object: {path}")

    index: dict[str, dict[str, str]] = {}
    for cwe_id, value in raw.items():
        if not isinstance(value, dict):
            raise ValueError(f"CWE index entry must be an object for {cwe_id}: {path}")
        name = str(value.get("name") or "").strip()
        description = str(value.get("description") or "").strip()
        if not name or not description:
            raise ValueError(f"CWE index entry missing name/description for {cwe_id}: {path}")
        index[str(cwe_id)] = {
            "name": name,
            "description": description,
        }
    return index


def _resolve_cwe_index_path(
    cwe_index_path: Path | str | None,
    *,
    cwe_version: str,
) -> Path:
    if cwe_index_path is not None:
        return Path(cwe_index_path)
    return default_cwe_index_path(cwe_version)


def _dataset_cwe_details(
    cwes: list[str],
    *,
    cwe_index_path: Path,
) -> list[dict[str, str]]:
    details: list[dict[str, str]] = []
    if not any(_is_standard_cwe_id(cwe_id) for cwe_id in cwes):
        return details

    cwe_index = _load_cwe_index(str(cwe_index_path))
    for cwe_id in cwes:
        if not _is_standard_cwe_id(cwe_id):
            continue
        if cwe_id not in cwe_index:
            raise KeyError(f"Dataset CWE id not found in CWE index: {cwe_id}")
        entry = cwe_index[cwe_id]
        details.append(
            {
                "cwe_id": cwe_id,
                "cwe_name": entry["name"],
                "cwe_description": entry["description"],
            }
        )
    return details


def _metadata_evidence(
    sample: dict[str, Any],
    code_line_count: int,
    *,
    cwe_index_path: Path,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    cwes = normalize_cwe(sample.get("cwe_id"))
    if cwes:
        metadata["dataset_cwe_id"] = cwes
        cwe_details = _dataset_cwe_details(cwes, cwe_index_path=cwe_index_path)
        if cwe_details:
            metadata["dataset_cwe_details"] = cwe_details
    labeled_lines = _validate_labeled_lines(
        _normalize_lines_strict(sample.get("lines"), sample.get("id")),
        code_line_count,
        sample.get("id"),
    )
    if labeled_lines:
        metadata["dataset_labeled_lines"] = labeled_lines
    description = str(sample.get("description") or "").strip()
    if description:
        metadata["description"] = description
    return metadata


def build_evidence_profile(
    sample: dict[str, Any],
    *,
    cwe_index_path: Path | str | None = None,
    cwe_version: str = DEFAULT_CWE_INDEX_VERSION,
) -> dict[str, Any]:
    code = str(sample.get("code") or "")
    if not code.strip():
        raise ValueError(f"Empty code for sample id={sample.get('id')!r}")

    code_line_count = len(code.splitlines())
    resolved_cwe_index_path = _resolve_cwe_index_path(
        cwe_index_path,
        cwe_version=cwe_version,
    )
    return {
        "schema_version": "flow4.evidence_profile.v1",
        "sample_id": str(sample.get("id")),
        "label": bool(sample.get("label")),
        "numbered_code_text": _numbered_code_text(code),
        "metadata_evidence": _metadata_evidence(
            sample,
            code_line_count,
            cwe_index_path=resolved_cwe_index_path,
        ),
        "diff_evidence": _diff_evidence(code, str(sample.get("fixed_code") or "")),
    }
