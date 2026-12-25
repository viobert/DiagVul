from __future__ import annotations

from typing import Any

from diagvul.common.schema import normalize_label


SOURCE_RANK = {
    "SecVulEval": 0,
    "CASTLE": 0,
    "SVEN": 0,
    "ReposVul": 1,
    "BigVul": 1,
    "CVEfixes": 1,
    "DiverseVul": 2,
    "CrossVul": 2,
    "BenchVul": 2,
    "RealVul": 3,
    "Devign": 3,
    "REVEAL": 3,
}


def source_name(source_id: str) -> str:
    if "/" not in source_id:
        raise ValueError(f"Invalid source_id without source prefix: {source_id!r}")
    return source_id.split("/", 1)[0]


def label_name(label: Any) -> str:
    return "vul" if normalize_label(label) else "nonvul"


def keep_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Sort key for choosing the representative row in one hash class."""

    src = source_name(str(row["source_id"]))
    return (
        0 if normalize_label(row["label"]) else 1,
        SOURCE_RANK.get(src, 99),
        0 if row.get("lines") else 1,
        0 if row.get("cwe_id") else 1,
        0 if str(row.get("fixed_code", "")).strip() else 1,
        str(row["source_id"]),
    )
