from __future__ import annotations

import hashlib
import math
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


STRUCTURED_PROFILE_SCHEMA_VERSION = "diagvul.structured-evaluation-profile.v2"
CWE_GRAPH_SCHEMA_VERSION = "diagvul.cwe-childof-graph.v1"
EXPECTED_DATASET_FINGERPRINT = "fe4420f5d48ab59e"
EXPECTED_DATASET_ROWS = 13706
EXPECTED_MAIN_COUNT = 1094
EXPECTED_SENSITIVITY_COUNT = 946
EXPECTED_CWE_GRAPH_NAME = "cwe_4_20_view_1000_childof"
EXPECTED_CWE_VERSION = "4.20"
EXPECTED_CWE_VIEW_ID = "1000"
EXPECTED_CWE_RELATION = "ChildOf"
EXPECTED_CWE_NODE_COUNT = 969
EXPECTED_CWE_EDGE_COUNT = 1086
EXPECTED_PRIMARY_OUTPUTS = (
    "valid_vul_rate",
    "mean_line_hits_at_5",
    "mean_line_hits_at_10",
    "line_f1",
    "cwe_exact_at_1",
    "cwe_exact_at_3",
    "hierarchical_cwe",
    "svs_vul_v2",
)
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class StructuredEvaluationProfile:
    schema_version: str
    name: str
    main_cohort_name: str
    sensitivity_cohort_name: str
    primary_outputs: tuple[str, ...]
    source_path: Path
    source_sha256: str


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _exact_keys(
    value: Mapping[str, Any],
    *,
    location: str,
    expected: set[str],
) -> None:
    missing = sorted(expected - set(value))
    unknown = sorted(set(value) - expected)
    if missing or unknown:
        raise ValueError(
            f"{location} keys mismatch: missing={missing}, unknown={unknown}"
        )


def _table(value: Any, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{location} must be a TOML table")
    return value


def _string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise TypeError(f"{location} must be a non-empty stripped string")
    return value


def _integer(value: Any, location: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise TypeError(f"{location} must be an integer >= {minimum}")
    return value


def _number(value: Any, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{location} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{location} must be finite")
    return result


def _exact_value(
    value: Any,
    expected: Any,
    location: str,
) -> None:
    if type(value) is not type(expected) or value != expected:
        raise ValueError(
            f"{location} changed: expected={expected!r}, actual={value!r}"
        )


def _exact_number(value: Any, expected: float, location: str) -> None:
    parsed = _number(value, location)
    if parsed != expected:
        raise ValueError(
            f"{location} changed: expected={expected!r}, actual={parsed!r}"
        )


def _string_array(value: Any, location: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise TypeError(f"{location} must be a non-empty string array")
    result = tuple(_string(item, f"{location}[]") for item in value)
    if len(set(result)) != len(result):
        raise ValueError(f"{location} must contain unique values")
    return result


def load_structured_evaluation_profile(
    path: Path,
    expected_sha256: str,
) -> StructuredEvaluationProfile:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"structured evaluation profile not found: {path}")
    if not isinstance(expected_sha256, str) or not SHA256_PATTERN.fullmatch(
        expected_sha256
    ):
        raise ValueError("profile expected SHA-256 must be lowercase hexadecimal")
    actual_sha256 = file_sha256(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            "structured evaluation profile SHA-256 mismatch: "
            f"expected={expected_sha256}, actual={actual_sha256}"
        )
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"invalid structured evaluation profile: {path}") from exc
    root = _table(raw, "profile")
    _exact_keys(
        root,
        location="profile",
        expected={
            "schema_version",
            "name",
            "cohorts",
            "line",
            "cwe",
            "structured_score",
            "report",
        },
    )
    schema_version = _string(root["schema_version"], "profile.schema_version")
    if schema_version != STRUCTURED_PROFILE_SCHEMA_VERSION:
        raise ValueError(
            "structured evaluation profile schema mismatch: "
            f"expected={STRUCTURED_PROFILE_SCHEMA_VERSION!r}, "
            f"actual={schema_version!r}"
        )
    name = _string(root["name"], "profile.name")

    cohorts = _table(root["cohorts"], "profile.cohorts")
    _exact_keys(
        cohorts,
        location="profile.cohorts",
        expected={
            "main_name",
            "main_count",
            "sensitivity_name",
            "sensitivity_count",
        },
    )
    main_name = _string(cohorts["main_name"], "profile.cohorts.main_name")
    sensitivity_name = _string(
        cohorts["sensitivity_name"],
        "profile.cohorts.sensitivity_name",
    )
    if main_name == sensitivity_name:
        raise ValueError("main and sensitivity cohort names must differ")
    _exact_value(
        _integer(cohorts["main_count"], "profile.cohorts.main_count"),
        EXPECTED_MAIN_COUNT,
        "profile.cohorts.main_count",
    )
    _exact_value(
        _integer(
            cohorts["sensitivity_count"],
            "profile.cohorts.sensitivity_count",
        ),
        EXPECTED_SENSITIVITY_COUNT,
        "profile.cohorts.sensitivity_count",
    )

    line = _table(root["line"], "profile.line")
    expected_line = {
        "match": "exact",
        "max_predictions": 10,
        "hit_cutoffs": [5, 10],
        "root_cause_weight": 1.0,
        "sink_weight": 1.0,
        "context_weight": 0.5,
        "role_normalization": "present_roles_only",
        "same_line_policy": "sum_role_mass",
    }
    _exact_keys(line, location="profile.line", expected=set(expected_line))
    for key, expected in expected_line.items():
        location = f"profile.line.{key}"
        if isinstance(expected, float):
            _exact_number(line[key], expected, location)
        else:
            _exact_value(line[key], expected, location)

    cwe = _table(root["cwe"], "profile.cwe")
    expected_cwe = {
        "prediction_count": 3,
        "rank_discounts": [1.0, 0.7, 0.5],
        "exact": 1.0,
        "direct_parent_child": 0.7,
        "two_hop_ancestor_descendant": 0.4,
        "shared_direct_parent": 0.1,
        "unrelated": 0.0,
        "unknown": "zero",
        "relation_direction": "symmetric",
        "graph_schema_version": CWE_GRAPH_SCHEMA_VERSION,
        "graph_name": EXPECTED_CWE_GRAPH_NAME,
        "cwe_version": EXPECTED_CWE_VERSION,
        "view_id": EXPECTED_CWE_VIEW_ID,
        "relation": EXPECTED_CWE_RELATION,
        "node_count": EXPECTED_CWE_NODE_COUNT,
        "edge_count": EXPECTED_CWE_EDGE_COUNT,
    }
    _exact_keys(cwe, location="profile.cwe", expected=set(expected_cwe))
    for key, expected in expected_cwe.items():
        location = f"profile.cwe.{key}"
        if isinstance(expected, float):
            _exact_number(cwe[key], expected, location)
        else:
            _exact_value(cwe[key], expected, location)

    structured = _table(
        root["structured_score"],
        "profile.structured_score",
    )
    expected_structured = {
        "line_weight": 2.0 / 3.0,
        "cwe_weight": 1.0 / 3.0,
        "formula": "(2 * line_f1 + hierarchical_cwe) / 3",
        "gate": "final_valid_and_predicted_vul",
        "invalid_or_novul": "zero",
        "population": "known_vulnerable_exactly_one_annotated_issue",
        "aggregation": "mean_over_all_population_samples",
    }
    _exact_keys(
        structured,
        location="profile.structured_score",
        expected=set(expected_structured),
    )
    for key, expected in expected_structured.items():
        location = f"profile.structured_score.{key}"
        if isinstance(expected, float):
            _exact_number(structured[key], expected, location)
        else:
            _exact_value(structured[key], expected, location)

    report = _table(root["report"], "profile.report")
    _exact_keys(report, location="profile.report", expected={"primary"})
    primary = _string_array(report["primary"], "profile.report.primary")
    if primary != EXPECTED_PRIMARY_OUTPUTS:
        raise ValueError(
            "profile.report.primary changed: "
            f"expected={EXPECTED_PRIMARY_OUTPUTS!r}, actual={primary!r}"
        )
    return StructuredEvaluationProfile(
        schema_version=schema_version,
        name=name,
        main_cohort_name=main_name,
        sensitivity_cohort_name=sensitivity_name,
        primary_outputs=primary,
        source_path=path,
        source_sha256=actual_sha256,
    )


__all__ = [
    "CWE_GRAPH_SCHEMA_VERSION",
    "EXPECTED_CWE_EDGE_COUNT",
    "EXPECTED_CWE_GRAPH_NAME",
    "EXPECTED_CWE_NODE_COUNT",
    "EXPECTED_CWE_RELATION",
    "EXPECTED_CWE_VERSION",
    "EXPECTED_CWE_VIEW_ID",
    "EXPECTED_DATASET_FINGERPRINT",
    "EXPECTED_DATASET_ROWS",
    "EXPECTED_MAIN_COUNT",
    "EXPECTED_PRIMARY_OUTPUTS",
    "EXPECTED_SENSITIVITY_COUNT",
    "STRUCTURED_PROFILE_SCHEMA_VERSION",
    "StructuredEvaluationProfile",
    "file_sha256",
    "load_structured_evaluation_profile",
]
