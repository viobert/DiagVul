from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from diagvul.modeling.eval.metrics.binary import equal_frequency_ece

from .config import FIXED_REFERENCE_PROFILE, ISSUE_MATCHING_PROFILES, RunConfig, sha256_file, sha256_json
from .transport import utc_now


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, limit: float) -> dict[str, Any]:
    positives = int(labels.sum())
    negatives = len(labels) - positives
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    tp = 0
    fp = 0
    best = {
        "threshold": None,
        "threshold_rule": "predict_none",
        "true_positives": 0,
        "false_positives": 0,
        "false_negatives": positives,
        "true_negatives": negatives,
        "fpr": 0.0,
        "tpr": 0.0,
    }
    index = 0
    while index < len(scores):
        next_index = index + 1
        while next_index < len(scores) and sorted_scores[next_index] == sorted_scores[index]:
            next_index += 1
        group = sorted_labels[index:next_index]
        tp += int(group.sum())
        fp += int(len(group) - group.sum())
        fpr = fp / negatives
        if fpr > limit:
            break
        tpr = tp / positives
        if tpr > best["tpr"]:
            best = {
                "threshold": float(sorted_scores[index]),
                "threshold_rule": "score >= threshold",
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": positives - tp,
                "true_negatives": negatives - fp,
                "fpr": float(fpr),
                "tpr": float(tpr),
            }
        index = next_index
    best.update(
        {
            "fpr_limit": limit,
            "false_positive_budget": math.floor(limit * negatives),
            "interpolation": "none",
            "score_ties": "included_or_excluded_as_complete_groups",
        }
    )
    return best


def _binary_metrics(config: RunConfig, samples: list[dict[str, Any]], *, smoke: bool) -> dict[str, Any]:
    predictions = [sample["prediction_record"] for sample in samples]
    invalid = [row for row in predictions if row["status"] != "ok"]
    probabilities = [row.get("probability_vulnerable") for row in predictions]
    probability_complete = all(
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and 0.0 <= float(value) <= 1.0
        for value in probabilities
    )
    result: dict[str, Any] = {
        "schema_version": "diagvul.gptge-binary-metrics.v1",
        "generated_at": utc_now(),
        "run_id": config.raw["run_id"],
        "task": config.task,
        "model_id": config.provider["model"],
        "sample_count": len(samples),
        "smoke": smoke,
        "invalid_prediction_count": len(invalid),
        "probability_complete": probability_complete,
        "score_semantics": "first_token_VUL_vs_NOVUL_top_logprobs_branch_mass",
        "reference_score_semantics": "terminal_branch_class_mass_raw_logprob",
        "metrics": None,
    }
    if invalid:
        result["metrics_unavailable_reason"] = "binary predictions contain invalid model outputs; no fallback label was assigned"
        return result
    labels = np.asarray([int(bool(row["dataset_label"])) for row in predictions], dtype=np.int8)
    hard = np.asarray([int(row["prediction"] == "VUL") for row in predictions], dtype=np.int8)
    tn, fp, fn, tp = (int(value) for value in confusion_matrix(labels, hard, labels=[0, 1]).ravel())
    metrics: dict[str, Any] = {
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "precision": float(precision_score(labels, hard, zero_division=0)),
        "recall": float(recall_score(labels, hard, zero_division=0)),
        "f1": float(f1_score(labels, hard, zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, hard)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, hard)),
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "fnr": fn / (fn + tp) if fn + tp else 0.0,
        "predicted_positive_rate": (tp + fp) / len(labels),
    }
    both_classes = 0 < int(labels.sum()) < len(labels)
    if probability_complete and both_classes:
        scores = np.asarray(probabilities, dtype=np.float64)
        ece = equal_frequency_ece(labels, scores, 15)
        tpr_05 = _tpr_at_fpr(labels, scores, 0.05)
        tpr_01 = _tpr_at_fpr(labels, scores, 0.01)
        metrics.update(
            {
                "average_precision": float(average_precision_score(labels, scores)),
                "auroc": float(roc_auc_score(labels, scores)),
                "brier_score": float(brier_score_loss(labels, scores)),
                "ece": float(ece["value"]),
                "tpr_at_fpr_le_5_percent": float(tpr_05["tpr"]),
                "tpr_at_fpr_le_1_percent": float(tpr_01["tpr"]),
            }
        )
        result["metric_audit"] = {
            "ece": ece,
            "tpr_at_fpr_le_5_percent": tpr_05,
            "tpr_at_fpr_le_1_percent": tpr_01,
        }
    else:
        result["continuous_metrics_unavailable_reason"] = (
            "both classes required" if not both_classes else "not every row exposes both first-token label branches"
        )
    result["metrics"] = metrics
    return result


def _gold(issue: dict[str, Any]) -> tuple[dict[int, float], set[int], str]:
    localization = issue.get("line_localization")
    if not isinstance(localization, list) or not localization:
        raise ValueError("structured ground truth issue lacks line_localization")
    role_lines: dict[str, set[int]] = {"root_cause": set(), "sink": set(), "context": set()}
    for row in localization:
        if not isinstance(row, dict) or row.get("role") not in role_lines:
            raise ValueError("invalid structured ground truth line_localization row")
        line = row.get("line")
        if isinstance(line, bool) or not isinstance(line, int) or line < 1:
            raise ValueError("invalid structured ground truth line number")
        role_lines[row["role"]].add(line)
    role_mass = {"root_cause": 1.0, "sink": 1.0, "context": 0.5}
    present_mass = sum(role_mass[role] for role, lines in role_lines.items() if lines)
    if present_mass <= 0:
        raise ValueError("structured ground truth has no scored lines")
    weights: dict[int, float] = {}
    for role, lines in role_lines.items():
        if not lines:
            continue
        each = role_mass[role] / present_mass / len(lines)
        for line in lines:
            weights[line] = weights.get(line, 0.0) + each
    cwes = issue.get("cwe_id")
    if not isinstance(cwes, list) or not cwes or not isinstance(cwes[0], str):
        raise ValueError("structured ground truth issue lacks primary CWE")
    return weights, set(weights), cwes[0]


class _CweGraph:
    def __init__(self, raw: dict[str, Any]) -> None:
        nodes = raw.get("nodes")
        edges = raw.get("parent_to_child")
        if not isinstance(nodes, list) or not isinstance(edges, list):
            raise ValueError("invalid CWE graph")
        self.nodes = set(nodes)
        self.children: dict[str, set[str]] = {node: set() for node in self.nodes}
        self.parents: dict[str, set[str]] = {node: set() for node in self.nodes}
        for edge in edges:
            if not isinstance(edge, list) or len(edge) != 2:
                raise ValueError("invalid CWE graph edge")
            parent, child = edge
            self.children[parent].add(child)
            self.parents[child].add(parent)

    def similarity(self, gold: str, predicted: str) -> float:
        if gold == predicted:
            return 1.0
        if gold not in self.nodes or predicted not in self.nodes:
            return 0.0
        if predicted in self.children[gold] or gold in self.children[predicted]:
            return 0.7
        gold_grandchildren = {
            grandchild for child in self.children[gold] for grandchild in self.children[child]
        }
        predicted_grandchildren = {
            grandchild for child in self.children[predicted] for grandchild in self.children[child]
        }
        if predicted in gold_grandchildren or gold in predicted_grandchildren:
            return 0.4
        if self.parents[gold] & self.parents[predicted]:
            return 0.1
        return 0.0


def _mean(rows: Iterable[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows]
    return sum(values) / len(values) if values else 0.0


def _population(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    conditional = [row for row in rows if row["gate"]]
    count = len(rows)
    attempted = sum(int(row["correction_attempted"]) for row in rows)
    succeeded = sum(int(row["correction_succeeded"]) for row in rows)
    diagnostics = {
        "sample_count": count,
        "first_pass_valid_count": sum(int(row["first_pass_valid"]) for row in rows),
        "first_pass_valid_rate": _mean(rows, "first_pass_valid"),
        "final_valid_count": sum(int(row["final_valid"]) for row in rows),
        "final_valid_rate": _mean(rows, "final_valid"),
        "correction_attempted_count": attempted,
        "correction_attempted_rate": attempted / count if count else 0.0,
        "correction_succeeded_count": succeeded,
        "correction_success_rate": succeeded / attempted if attempted else 0.0,
        "invalid_prediction_count": sum(int(not row["final_valid"]) for row in rows),
        "valid_vul_count": len(conditional),
        "valid_vul_rate": len(conditional) / count if count else 0.0,
        "final_novul_count": sum(int(row["final_valid"] and not row["predicted_vul"]) for row in rows),
    }
    metric_keys = (
        "line_precision",
        "line_recall",
        "line_f1",
        "hits_at_5",
        "hits_at_10",
        "cwe_exact_at_1",
        "cwe_exact_at_3",
        "hierarchical_cwe",
        "svs_vul",
    )
    if any("diagnosis_rate" in row for row in rows):
        if any(row.get("diagnosis_rate") not in (0, 1) for row in rows):
            raise ValueError("Incomplete fixed-reference diagnosis scores")
        metric_keys += ("diagnosis_rate",)
    end_to_end = {key: _mean(rows, key) for key in metric_keys}
    conditional_metrics = {key: _mean(conditional, key) for key in metric_keys}
    conditional_metrics["n_cond"] = len(conditional)
    conditional_metrics["average_predicted_lines"] = _mean(conditional, "predicted_line_count")
    return {
        "cohort_name": name,
        "sample_count": count,
        "primary": {
            "valid_vul_rate": diagnostics["valid_vul_rate"],
            "mean_line_hits_at_5": end_to_end["hits_at_5"],
            "mean_line_hits_at_10": end_to_end["hits_at_10"],
            "line_f1": end_to_end["line_f1"],
            **({"diagnosis_rate": end_to_end["diagnosis_rate"]} if "diagnosis_rate" in end_to_end else {}),
            "cwe_exact_at_1": end_to_end["cwe_exact_at_1"],
            "cwe_exact_at_3": end_to_end["cwe_exact_at_3"],
            "hierarchical_cwe": end_to_end["hierarchical_cwe"],
            "svs_vul": end_to_end["svs_vul"],
        },
        "end_to_end": end_to_end,
        "conditional_valid_vul": conditional_metrics,
        "protocol_diagnostics": diagnostics,
    }


def structured_evaluation_setup(config: RunConfig) -> tuple[_CweGraph, dict[str, set[int]], str]:
    """Validate the explicitly selected scoring profile before making API calls."""
    evaluation = config.raw["evaluation"]
    profile = evaluation["profile"]
    if profile == "structured_vulnerability_primary_v1":
        names = {"main": "main", "p2c2_sensitivity": "p2c2"}
        formula = "0.4*vulnerability_gate + 0.4*line_f1 + 0.2*hierarchical_cwe"
    elif profile == "fresh_cve_structured_main_v2" or profile in ISSUE_MATCHING_PROFILES:
        names = {"main": "main"}
        formula = "(2 * line_f1 + hierarchical_cwe) / 3"
    else:
        raise ValueError(f"unsupported structured evaluation profile {profile!r}")
    graph_path = config.path(str(evaluation["cwe_graph_path"]))
    expected_sha = str(evaluation["cwe_graph_sha256"])
    actual_sha = sha256_file(graph_path)
    if actual_sha != expected_sha:
        raise ValueError(f"{graph_path}: sha256={actual_sha}, expected={expected_sha}")
    graph = _CweGraph(json.loads(graph_path.read_text(encoding="utf-8")))
    cohort_path = config.path(str(config.raw["cohort_manifest"]["path"]))
    if sha256_file(cohort_path) != config.raw["cohort_manifest"]["sha256"]:
        raise ValueError(f"{cohort_path}: cohort checksum mismatch")
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))["cohorts"]
    populations = {}
    for population, name in names.items():
        if name not in cohort:
            raise ValueError(f"{cohort_path}: profile {profile!r} requires cohort {name!r}")
        indices = cohort[name]["ordered_dataset_indices"]
        if (not isinstance(indices, list) or not indices
                or any(type(index) is not int or index < 0 for index in indices)
                or cohort[name]["count"] != len(indices) or len(set(indices)) != len(indices)):
            raise ValueError(f"{cohort_path}: invalid cohort {name!r}")
        populations[population] = set(indices)
    return graph, populations, formula


def _structured_metrics(config: RunConfig, samples: list[dict[str, Any]], *, smoke: bool, run_dir: Path) -> dict[str, Any]:
    evaluation = config.raw["evaluation"]
    graph, population_indices, formula = structured_evaluation_setup(config)
    if evaluation["profile"] in ISSUE_MATCHING_PROFILES:
        return _multi_issue_metrics(config, samples, graph=graph,
                                    indices=population_indices["main"], formula=formula,
                                    smoke=smoke, run_dir=run_dir)
    audits: list[dict[str, Any]] = []
    discounts = [1.0, 0.7, 0.5]
    for sample in samples:
        issue_rows = sample["input"]["ground_truth_issues"]
        if not isinstance(issue_rows, list) or len(issue_rows) != 1:
            raise ValueError("structured evaluation requires exactly one ground-truth issue")
        weights, gold_lines, gold_cwe = _gold(issue_rows[0])
        prediction = sample["prediction_record"]
        final_valid = bool(prediction["final_valid"])
        output = prediction.get("prediction")
        predicted_vul = final_valid and isinstance(output, dict) and output.get("vulnerability") == "VUL"
        lines: list[int] = []
        cwes: list[str] = []
        if predicted_vul:
            issue = output["issues"][0]
            lines = list(issue["lines"])
            cwes = list(issue["cwe"])
        matched = set(lines) & gold_lines
        precision = len(matched) / len(lines) if lines else 0.0
        recall = sum(weights[line] for line in matched)
        line_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        hits5 = len(set(lines[:5]) & gold_lines)
        hits10 = len(set(lines[:10]) & gold_lines)
        exact1 = int(bool(cwes) and cwes[0] == gold_cwe)
        exact3 = int(gold_cwe in cwes[:3])
        hierarchical = max(
            (graph.similarity(gold_cwe, cwe) * discounts[index] for index, cwe in enumerate(cwes[:3])),
            default=0.0,
        )
        gate = bool(predicted_vul)
        if evaluation["profile"] == "fresh_cve_structured_main_v2":
            svs = (2 * line_f1 + hierarchical) / 3 if gate else 0.0
        else:
            svs = 0.4 + 0.4 * line_f1 + 0.2 * hierarchical if gate else 0.0
        audits.append(
            {
                "schema_version": "diagvul.structured-vulnerability-sample-score.v1",
                "id": sample["id"],
                "source_id": sample["source_id"],
                "dataset_index": sample["dataset_index"],
                "selection_position": sample["selection_position"],
                "prediction_record_sha256": sha256_json(prediction),
                **({"in_p2c2": sample["dataset_index"] in population_indices["p2c2_sensitivity"]}
                   if "p2c2_sensitivity" in population_indices else {}),
                "first_pass_valid": bool(prediction["first_pass_valid"]),
                "final_valid": final_valid,
                "correction_attempted": bool(prediction["correction_attempted"]),
                "correction_succeeded": bool(prediction["correction_succeeded"]),
                "predicted_vul": predicted_vul,
                "gate": gate,
                "predicted_line_count": len(lines),
                "line_precision": precision,
                "line_recall": recall,
                "line_f1": line_f1,
                "hits_at_5": hits5,
                "hits_at_10": hits10,
                "cwe_exact_at_1": exact1,
                "cwe_exact_at_3": exact3,
                "hierarchical_cwe": hierarchical,
                "svs_vul": svs,
                "ground_truth": {
                    "line_weights": [{"line": line, "weight": weights[line]} for line in sorted(weights)],
                    "cwe": gold_cwe,
                },
                "prediction": {"lines": lines, "cwe": cwes},
            }
        )
    audit_path = run_dir / "structured_score_audit.jsonl"
    with audit_path.open("w", encoding="utf-8") as handle:
        for row in audits:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return {
        "schema_version": "diagvul.structured-vulnerability-metrics.v1",
        "generated_at": utc_now(),
        "run_id": config.raw["run_id"],
        "model": {"model_id": config.provider["model"], "provider": config.provider["name"]},
        "smoke": smoke,
        "profile": {
            "name": evaluation["profile"],
            "line_match": "exact",
            "cwe_graph_sha256": evaluation["cwe_graph_sha256"],
            "structured_score": formula,
        },
        "populations": {
            name: _population([row for row in audits if row["dataset_index"] in indices],
                              "p2c2" if name == "p2c2_sensitivity" else name)
            for name, indices in population_indices.items()
        },
        "artifacts": {
            "sample_audit": {
                "path": "structured_score_audit.jsonl",
                "rows": len(audits),
                "sha256": sha256_file(audit_path),
            },
            "cwe_graph": {"path": str(evaluation["cwe_graph_path"]), "sha256": evaluation["cwe_graph_sha256"]},
        },
    }


def _multi_issue_metrics(
    config: RunConfig, samples: list[dict[str, Any]], *, graph: _CweGraph,
    indices: set[int], formula: str, smoke: bool, run_dir: Path,
) -> dict[str, Any]:
    """Score an explicitly selected population without guessing ambiguous matches.

    The pure multi_issue.score_sample/aggregate API accepts prediction-bound
    reviews for offline recalculation. The runner leaves an audit and review
    queue, then fails incomplete until that separate review has been resolved.
    """
    from .multi_issue import aggregate, score_sample

    profile = config.raw["evaluation"]["profile"]
    fixed = profile == FIXED_REFERENCE_PROFILE
    bound = None
    if fixed:
        from .fixed_reference import IDENTITY_FIELDS, load_bound_reference_population, score_sample as score_fixed_sample
        bound = load_bound_reference_population(
            config.raw["evaluation"]["fixed_references"], resolve_path=config.path
        )
        if {pair[0]["dataset_index"] for pair in bound.values()} != indices:
            raise ValueError("fixed-reference population differs from the configured cohort")
    selected = [sample["dataset_index"] for sample in samples]
    if (len(selected) != len(set(selected)) or not set(selected) <= indices
            or (not smoke and set(selected) != indices)):
        raise ValueError("multi-issue score population differs from the configured cohort")
    audits = []
    for sample in samples:
        evidence = sample["input"]
        code = evidence["code"]
        if (not isinstance(code, str) or not code
                or sha256_json(code) != evidence["code_sha256"]
                or len(code.splitlines()) != evidence["line_count"]):
            raise ValueError("multi-issue scoring code differs from the durable input")
        prediction = sample["prediction_record"]
        flags = ("first_pass_valid", "final_valid", "correction_attempted", "correction_succeeded")
        if any(type(prediction[key]) is not bool for key in flags):
            raise ValueError("multi-issue protocol flags must be boolean")
        if prediction["correction_succeeded"] != (prediction["correction_attempted"] and prediction["final_valid"]):
            raise ValueError("multi-issue correction success is inconsistent")
        row = dict(id=sample["id"], source_id=sample["source_id"],
                   dataset_index=sample["dataset_index"], label=evidence["dataset_label"],
                   code=code, info_vul=evidence["ground_truth_issues"])
        if fixed:
            if row["id"] not in bound:
                raise ValueError("sample is absent from the fixed-reference population")
            reference_row, reference = bound[row["id"]]
            if (row["dataset_index"] != reference_row["dataset_index"]
                    or any(row[field] != reference_row[field] for field in IDENTITY_FIELDS)):
                raise ValueError("durable input differs from the fixed-reference population")
            score = score_fixed_sample(reference_row, prediction, graph, reference=reference)
        else:
            score = score_sample(row, prediction, graph)
        score.update(selection_position=sample["selection_position"],
                     predicted_vul=score["gate"], **{key: prediction[key] for key in flags})
        audits.append(score)
    audit_path = run_dir / "structured_score_audit.jsonl"
    with audit_path.open("w", encoding="utf-8") as stream:
        for score in audits:
            stream.write(json.dumps(score, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    unresolved = [score for score in audits if score["matching"]["status"] == "ambiguous"]
    _write_json(run_dir / "issue_review_queue.json", {
        "schema_version": "diagvul.issue-review-queue.v1", "profile": profile,
        "sample_audit_sha256": sha256_file(audit_path), "unresolved": unresolved,
    })
    totals = aggregate(audits)  # Refuses ambiguous scores; never reports them as zero.
    population = _population(audits, "main")
    if totals["conditional_valid_vul"] is None:
        population["conditional_valid_vul"] = None
    population["matching_counts"] = totals["matching_counts"]
    return {
        "schema_version": "diagvul.structured-vulnerability-metrics.v1",
        "generated_at": utc_now(), "run_id": config.raw["run_id"],
        "model": {"model_id": config.provider["model"], "provider": config.provider["name"]},
        "smoke": smoke,
        "profile": {"name": profile, "line_match": "exact",
                    "cwe_graph_sha256": config.raw["evaluation"]["cwe_graph_sha256"],
                    "structured_score": formula,
                    "matching": ("fixed sample reference with original matched-answer eligibility" if fixed
                                 else "one issue shared by all metrics")},
        "populations": {"main": population},
        "artifacts": {
            **({"fixed_references": dict(config.raw["evaluation"]["fixed_references"])} if fixed else {}),
            "sample_audit": {"path": audit_path.name, "rows": len(audits), "sha256": sha256_file(audit_path)},
            "cwe_graph": {"path": str(config.raw["evaluation"]["cwe_graph_path"]),
                          "sha256": config.raw["evaluation"]["cwe_graph_sha256"]},
        },
    }


def compute_and_write_metrics(
    *,
    config: RunConfig,
    samples: list[dict[str, Any]],
    run_dir: Path,
    smoke: bool,
) -> Path:
    if config.task == "binary_semantic":
        metrics = _binary_metrics(config, samples, smoke=smoke)
        path = run_dir / "metrics.json"
    else:
        metrics = _structured_metrics(config, samples, smoke=smoke, run_dir=run_dir)
        path = run_dir / "structured_metrics.json"
    _write_json(path, metrics)
    return path


__all__ = ["compute_and_write_metrics"]
