"""Match one reported vulnerability to one annotated issue before scoring.

Matching uses ranked localization evidence, then CWE only to resolve a
localization tie. It never selects a different reference for each metric.
Ambiguous matches require an explicit, prediction-bound review decision.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any

from .metrics import _CweGraph, _gold
from .protocols import validate_structured


METRICS = (
    "line_precision", "line_recall", "line_f1", "hits_at_5", "hits_at_10",
    "cwe_exact_at_1", "cwe_exact_at_3", "hierarchical_cwe", "svs_vul",
)


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode()).hexdigest()


def match_issue(issues: list[dict], lines: list[int], cwes: list[str]) -> dict:
    """Return a unique target, unmatched, or an unresolved candidate set."""
    if not issues:
        raise ValueError("vulnerable sample has no ground-truth issues")
    ids = [issue["issue_id"] for issue in issues]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ground-truth issue_id")
    gold = [_gold(issue) for issue in issues]
    if len(issues) == 1:
        return dict(status="single_issue", issue_id=ids[0], candidates=ids, trace=[])
    core = [
        {entry["line"] for entry in issue["line_localization"]
         if entry["role"] in {"root_cause", "sink"}}
        for issue in issues
    ]
    if any(not value for value in core):
        raise ValueError("multi-issue reference lacks root-cause/sink evidence")
    vectors = {
        "ranked_core_lines": [tuple(int(line in value) for line in lines) for value in core],
        "ranked_all_lines": [tuple(int(line in item[1]) for line in lines) for item in gold],
        "ranked_exact_cwe": [tuple(int(cwe == item[2]) for cwe in cwes) for item in gold],
    }
    if not any(any(v) for v in vectors["ranked_core_lines"]):
        return dict(status="unmatched", issue_id=None, candidates=[], trace=[],
                    reason="no_predicted_core_line_matches_any_issue")
    candidates = list(range(len(issues)))
    trace = []
    for stage, values in vectors.items():
        best = max(values[index] for index in candidates)
        trace.append(dict(stage=stage, evidence={ids[index]: values[index] for index in candidates}))
        candidates = [index for index in candidates if values[index] == best]
        if len(candidates) == 1:
            return dict(status="matched", issue_id=ids[candidates[0]],
                        candidates=[ids[candidates[0]]], trace=trace, selected_by=stage)
    return dict(status="ambiguous", issue_id=None,
                candidates=[ids[index] for index in candidates], trace=trace)


def score_sample(row: dict, record: dict, graph: _CweGraph, *, review: dict | None = None) -> dict:
    if row["label"] is not True or row["id"] != record["id"]:
        raise ValueError("prediction must identify the same vulnerable sample")
    if row["source_id"] != record["source_id"]:
        raise ValueError("prediction source identity mismatch")
    if type(record["final_valid"]) is not bool:
        raise ValueError("final_valid must be boolean")
    if record["status"] not in {"ok", "invalid_prediction"}:
        raise ValueError(f"unresolved inference failure: {record['status']}")
    valid = record["final_valid"]
    output = record["prediction"]
    if (record["status"] == "ok") != valid or (not valid and output is not None):
        raise ValueError("inconsistent prediction status, final_valid, or canonical output")
    if valid:
        checked = validate_structured(json.dumps(output), line_count=len(row["code"].splitlines()))
        if not checked["valid"]:
            raise ValueError(f"stored valid output violates protocol: {checked['validation_errors']}")
    gate = valid and output["vulnerability"] == "VUL"
    lines = output["issues"][0]["lines"] if gate else []
    cwes = output["issues"][0]["cwe"] if gate else []
    # The review key is blind to model identity and reusable for identical answers.
    review_key = digest(dict(source_id=row["source_id"], code=row["code"],
                             ground_truth=row["info_vul"], prediction=output))
    match = match_issue(row["info_vul"], lines, cwes) if gate else dict(
        status="novul" if valid else "invalid", issue_id=None, candidates=[], trace=[])
    if review is not None:
        if match["status"] != "ambiguous" or review["review_key"] != review_key:
            raise ValueError("review is not bound to this ambiguous prediction")
        target = review["issue_id"]
        if target is not None and target not in match["candidates"]:
            raise ValueError("review target is outside the evidence candidates")
        if not review["reason"].strip() or not review["reviewer"].strip():
            raise ValueError("review must document reviewer and evidence")
        match.update(status="reviewed_matched" if target is not None else "reviewed_unmatched",
                     issue_id=target, review=review)
    result = dict(id=row["id"], source_id=row["source_id"], dataset_index=row["dataset_index"],
                  prediction_record_sha256=digest(record), review_key=review_key,
                  final_valid=valid, gate=gate, predicted_line_count=len(lines),
                  prediction=dict(lines=lines, cwe=cwes), matching=match,
                  matched_issue_id=match["issue_id"], matched_primary_cwe=None,
                  **{key: 0.0 for key in METRICS})
    if match["status"] == "ambiguous":
        # Do not manufacture a zero score for a still-unresolved reference.
        result.update({key: None for key in METRICS})
        return result
    if match["issue_id"] is None:
        return result
    issue = next(item for item in row["info_vul"] if item["issue_id"] == match["issue_id"])
    weights, gold_lines, cwe = _gold(issue)
    matched = set(lines) & gold_lines
    precision = len(matched) / len(lines) if lines else 0.0
    recall = sum(weights[line] for line in matched)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    hierarchical = max((graph.similarity(cwe, pred) * discount
                        for pred, discount in zip(cwes, (1.0, 0.7, 0.5), strict=True)), default=0.0)
    result.update(matched_primary_cwe=cwe, line_precision=precision, line_recall=recall,
                  line_f1=f1, hits_at_5=len(set(lines[:5]) & gold_lines),
                  hits_at_10=len(set(lines[:10]) & gold_lines),
                  cwe_exact_at_1=int(cwes[0] == cwe), cwe_exact_at_3=int(cwe in cwes[:3]),
                  hierarchical_cwe=hierarchical, svs_vul=(2 * f1 + hierarchical) / 3)
    return result


def aggregate(scores: list[dict]) -> dict:
    if not scores or len({row["id"] for row in scores}) != len(scores):
        raise ValueError("aggregation requires a nonempty, unique sample population")
    unresolved = [row["review_key"] for row in scores if row["matching"]["status"] == "ambiguous"]
    if unresolved:
        raise ValueError(f"unreviewed ambiguous predictions: {unresolved}")
    conditional = [row for row in scores if row["gate"]]
    means = lambda rows: {key: sum(row[key] for row in rows) / len(rows) for key in METRICS}
    # A zero-sized condition is undefined, not a claimed 0% success rate.
    return dict(sample_count=len(scores), valid_vul_count=len(conditional),
                valid_vul_rate=len(conditional) / len(scores), metrics=means(scores),
                conditional_valid_vul=means(conditional) if conditional else None,
                matching_counts=dict(Counter(row["matching"]["status"] for row in scores)))
