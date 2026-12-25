from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any


def upsert_markdown_section(
    path: Path,
    section_key: str,
    section_markdown: str,
    *,
    title: str,
) -> str:
    start_marker = f"<!-- diagvul:{section_key}:start -->"
    end_marker = f"<!-- diagvul:{section_key}:end -->"
    section = section_markdown.strip()
    block = f"{start_marker}\n{section}\n{end_marker}\n"

    current = path.read_text(encoding="utf-8") if path.exists() else f"{title.strip()}\n"
    has_start = start_marker in current
    has_end = end_marker in current
    if has_start != has_end:
        raise ValueError(f"Unbalanced report section markers for {section_key} in {path}")

    if has_start:
        start = current.index(start_marker)
        end = current.index(end_marker, start) + len(end_marker)
        updated = current[:start].rstrip() + "\n\n" + block + current[end:].lstrip()
    else:
        updated = current.rstrip() + "\n\n" + block

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(updated.rstrip() + "\n", encoding="utf-8")
    return updated.rstrip() + "\n"


def format_int(value: int | float) -> str:
    return f"{int(value):,}"


def format_pct(numerator: int | float, denominator: int | float) -> str:
    pct = numerator / denominator * 100 if denominator else 0
    return f"{pct:.2f}%"


def progress_bar(value: int | float, total: int | float, width: int = 20) -> str:
    if total <= 0:
        return "░" * width
    filled = int(round(value / total * width))
    filled = max(0, min(width, filled))
    return "█" * filled + "░" * (width - filled)


def progress_line(label: str, value: int | float, total: int | float, *, width: int = 20) -> str:
    return (
        f"{label:<28} {progress_bar(value, total, width)} "
        f"{format_int(value)} ({format_pct(value, total)})"
    )


def write_csv_rows(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def nested_source_label(counter: Counter[tuple[str, str]]) -> dict[str, dict[str, int]]:
    nested: dict[str, Counter[str]] = {}
    for (source, label), count in counter.items():
        nested.setdefault(source, Counter())[label] += count
    return {
        source: dict(sorted(counts.items()))
        for source, counts in sorted(nested.items())
    }
