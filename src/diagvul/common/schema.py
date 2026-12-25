from __future__ import annotations

from typing import Any
from decimal import Decimal, InvalidOperation
from numbers import Integral

from datasets import Features, Sequence, Value

VALID_SPLITS = {"all", "train", "valid", "test"}
REQUIRED_COLUMNS = [
    "id",
    "source_id",
    "split",
    "project",
    "cwe_id",
    "code",
    "fixed_code",
    "lines",
    "description",
    "label",
]

FEATURES = Features(
    {
        "id": Value("int64"),
        "source_id": Value("string"),
        "split": Value("string"),
        "project": Value("string"),
        "cwe_id": Sequence(Value("string")),
        "code": Value("string"),
        "fixed_code": Value("string"),
        "lines": Sequence(Value("int64")),
        "description": Value("string"),
        "label": Value("bool"),
    }
)


def empty_record() -> dict[str, Any]:
    return {
        "id": -1,
        "source_id": "",
        "split": "all",
        "project": "",
        "cwe_id": [],
        "code": "",
        "fixed_code": "",
        "lines": [],
        "description": "",
        "label": False,
    }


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


def normalize_lines(value: Any) -> list[int]:
    """Parse optional positive integral line numbers without dropping bad data."""
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        items = [part.strip() for part in text.replace(";", ",").split(",")]
    elif isinstance(value, (list, tuple, set)):
        items = list(value)
    else:
        items = [value]

    lines: list[int] = []
    for item in items:
        if item is None or isinstance(item, bool):
            raise ValueError(f"Invalid line number: {item!r}")
        text = str(item).strip()
        try:
            number = Decimal(text)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid line number: {item!r}") from exc
        if not number.is_finite() or number != number.to_integral_value() or number < 1:
            raise ValueError(f"Line number must be a positive integer: {item!r}")
        lines.append(int(number))
    return list(dict.fromkeys(lines))


def normalize_label(value: Any) -> bool:
    """Accept the boolean and integer 0/1 labels used by source adapters."""
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral) and value in (0, 1):
        return bool(value)
    raise ValueError(f"Label must be a boolean or integer 0/1, got {value!r}")


def build_record(
    *,
    source_id: str,
    split: str,
    project: Any,
    cwe_id: Any,
    code: Any,
    fixed_code: Any = "",
    lines: Any = None,
    description: Any = "",
    label: Any,
) -> dict[str, Any]:
    if split not in VALID_SPLITS:
        raise ValueError(f"Invalid split `{split}` for {source_id}.")

    code_text = "" if code is None else str(code)
    if not code_text.strip():
        raise ValueError(f"Empty code for {source_id}.")

    return {
        "id": -1,
        "source_id": source_id,
        "split": split,
        "project": "" if project is None else str(project),
        "cwe_id": normalize_cwe(cwe_id),
        "code": code_text,
        "fixed_code": "" if fixed_code is None else str(fixed_code),
        "lines": normalize_lines(lines),
        "description": "" if description is None else str(description),
        "label": normalize_label(label),
    }
