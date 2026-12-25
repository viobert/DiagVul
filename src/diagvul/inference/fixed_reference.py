"""Shared fixed references with the frozen matched-answer eligibility rule.

Reference ledgers are external, content-bound inputs, identical for every model.
The historical matcher establishes answer eligibility (and explicit reviews);
only eligible answers are rescored against the sample's fixed reference.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .config import RunConfig, sha256_file, sha256_json
from .multi_issue import METRICS, score_sample as score_matched_sample

MODE = "table5_fixed_reference_preserve_eligibility"
IDENTITY_FIELDS = ("id", "source_id", "code", "label", "info_vul")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"fixed reference: {message}")


def validate_reference(row: dict, reference: dict) -> dict:
    require(row["label"] is True, "reference population must be vulnerable")
    require(row["id"] == reference["id"] and row["source_id"] == reference["source_id"],
            "reference identity mismatch")
    require(reference["reference_sha256"] == sha256_json(row), "ground-truth reference checksum mismatch")
    candidates = [issue for issue in row["info_vul"]
                  if issue["issue_id"] == reference["representative_issue_id"]]
    require(len(candidates) == 1, "fixed issue must identify exactly one annotation")
    require(candidates[0]["cwe_id"][0] == reference["cwe"], "fixed issue CWE mismatch")
    require(isinstance(reference["selection_reason"], str) and bool(reference["selection_reason"].strip()),
            "fixed issue requires selection evidence")
    return candidates[0]


def _bound_rows(source: Path, expected: str) -> list[dict]:
    require(sha256_file(source) == expected, "reference input file checksum mismatch")
    records = []
    for line in source.read_text(encoding="utf-8").splitlines():
        require(bool(line.strip()), "blank reference record")
        row = json.loads(line)
        require(isinstance(row, dict), "reference record must be an object")
        records.append(row)
    require(bool(records), "empty reference population")
    return records


def load_bound_reference_population(
    binding: dict[str, str], *, resolve_path: Callable[[str], Path]
) -> dict[Any, tuple[dict, dict]]:
    """Load a content-bound population independently of an inference runtime."""
    require(isinstance(binding, dict), "fixed_references must be a mapping")
    expected = {"ledger_path", "ledger_sha256", "ground_truth_path", "ground_truth_sha256"}
    require(set(binding) == expected and all(isinstance(v, str) and v for v in binding.values()),
            "fixed_references requires ledger and ground-truth paths and checksums")
    references = _bound_rows(resolve_path(binding["ledger_path"]), binding["ledger_sha256"])
    population = _bound_rows(resolve_path(binding["ground_truth_path"]), binding["ground_truth_sha256"])
    require(len(references) == len(population), "incomplete reference ledger")
    indexed = {}
    sources, indices = set(), set()
    for row, reference in zip(population, references, strict=True):
        validate_reference(row, reference)
        require(type(row["id"]) is int and isinstance(row["source_id"], str) and row["source_id"],
                "invalid sample identity")
        require(row["id"] not in indexed and row["source_id"] not in sources, "duplicate reference identity")
        index = row["dataset_index"]
        require(type(index) is int and index >= 0 and index not in indices, "invalid reference dataset index")
        indexed[row["id"]] = (row, reference)
        sources.add(row["source_id"])
        indices.add(index)
    return indexed


def validate_population(config: RunConfig, dataset, indices: list[int]) -> None:
    bound = load_bound_reference_population(
        config.raw["evaluation"]["fixed_references"], resolve_path=config.path
    )
    rows = [pair[0] for pair in bound.values()]
    require([row["dataset_index"] for row in rows] == indices, "ledger does not cover the ordered cohort")
    for expected, index in zip(rows, indices, strict=True):
        actual = dataset[index]
        require(all(actual[field] == expected[field] for field in IDENTITY_FIELDS),
                "dataset source, code, label, or annotations differ from the fixed population")


def score_sample(row: dict, record: dict, graph, *, reference: dict, review: dict | None = None) -> dict:
    selected = validate_reference(row, reference)
    original = score_matched_sample(row, record, graph, review=review)
    result = dict(original, scoring_mode=MODE, reference_issue_id=selected["issue_id"],
                  reference_cwe=reference["cwe"], reference_sha256=reference["reference_sha256"],
                  original_score_sha256=sha256_json(original),
                  eligible_for_scoring=original["gate"] and original["matched_issue_id"] is not None)
    result["diagnosis_rate"] = 0
    if original["matching"]["status"] == "ambiguous":
        result["diagnosis_rate"] = None
        return result  # Unresolved eligibility remains unscored, never a zero.
    if result["eligible_for_scoring"]:
        # The one-reference branch reuses the exact role weights, CWE discounts
        # and SVS formula. It does not change the original eligibility decision.
        fixed = score_matched_sample({**row, "info_vul": [selected]}, record, graph)
        result.update({key: fixed[key] for key in METRICS})
        roots = {item["line"] for item in selected["line_localization"]
                 if item["role"] == "root_cause"}
        result["diagnosis_rate"] = int(
            fixed["cwe_exact_at_1"] and bool(roots.intersection(result["prediction"]["lines"][:10]))
        )
    return result
