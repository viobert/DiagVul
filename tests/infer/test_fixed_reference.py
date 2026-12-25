"""Fixed-reference tests use synthetic evidence only; no private ledgers."""
from copy import deepcopy
import json

import pytest
from datasets import Dataset

from diagvul.inference.config import FIXED_REFERENCE_PROFILE, RunConfig, sha256_file, sha256_json
from diagvul.inference.data import select_samples
from diagvul.inference.fixed_reference import load_bound_reference_population, score_sample, validate_population
from diagvul.inference.metrics import _CweGraph, compute_and_write_metrics
from diagvul.inference.multi_issue import METRICS, aggregate


def make_issue(name, cwe, root, context=()):
    return {"issue_id": name, "cwe_id": [cwe], "line_localization": [
        {"line": line, "role": role}
        for role, lines in (("root_cause", [root]), ("context", context)) for line in lines]}


@pytest.fixture
def inputs():
    row = {"id": 1, "source_id": "synthetic/one", "dataset_index": 0, "label": True,
           "code": "\n".join(f"line {i};" for i in range(1, 31)),
           "info_vul": [make_issue("A", "CWE-119", 10, [12]), make_issue("B", "CWE-787", 20)]}
    reference = {"id": 1, "source_id": row["source_id"], "reference_sha256": sha256_json(row),
                 "representative_issue_id": "A", "cwe": "CWE-119", "selection_reason": "Synthetic fixed evidence."}
    prediction = {"id": 1, "source_id": row["source_id"], "status": "ok", "final_valid": True,
                  "first_pass_valid": True, "correction_attempted": False, "correction_succeeded": False,
                  "prediction": {"vulnerability": "VUL", "issues": [
                      {"lines": [20], "cwe": ["CWE-787", "CWE-119", "CWE-190"]}]}}
    graph = _CweGraph({"nodes": ["CWE-119", "CWE-787", "CWE-190"],
                       "parent_to_child": [["CWE-119", "CWE-787"]]})
    return row, reference, prediction, graph


def bound_config(tmp_path, row, reference):
    dataset = Dataset.from_list([row])
    gold = tmp_path / "gold.jsonl"
    ledger = tmp_path / "ledger.jsonl"
    gold.write_text(json.dumps(row) + "\n")
    ledger.write_text(json.dumps(reference) + "\n")
    graph = tmp_path / "graph.json"
    graph.write_text(json.dumps({"nodes": ["CWE-119", "CWE-787", "CWE-190"],
                                 "parent_to_child": [["CWE-119", "CWE-787"]]}))
    cohort = tmp_path / "cohort.json"
    cohort.write_text(json.dumps({"schema_version": "diagvul.inference-cohort.v1",
                                  "dataset": {"split": "test", "fingerprint": dataset._fingerprint, "row_count": 1},
                                  "cohorts": {"main": {"count": 1, "ordered_dataset_indices": [0]}}}))
    config = RunConfig(tmp_path / "config.yaml", tmp_path, {
        "task": "structured_vulnerability", "run_id": "synthetic-fixed",
        "provider": {"name": "synthetic", "model": "synthetic"},
        "dataset": {"split": "test", "fingerprint": dataset._fingerprint, "rows": 1},
        "evaluation": {"profile": FIXED_REFERENCE_PROFILE, "cwe_graph_path": str(graph),
                       "cwe_graph_sha256": sha256_file(graph), "fixed_references": {
                           "ledger_path": str(ledger), "ledger_sha256": sha256_file(ledger),
                           "ground_truth_path": str(gold), "ground_truth_sha256": sha256_file(gold)}},
        "cohort_manifest": {"path": str(cohort), "sha256": sha256_file(cohort)},
    })
    return config, dataset


def test_all_answers_use_same_reference_even_when_dynamic_targets_differ(inputs):
    row, ref, pred, graph = inputs
    first = score_sample(row, pred, graph, reference=ref)
    another = deepcopy(pred)
    another["prediction"]["issues"][0] = {"lines": [10], "cwe": ["CWE-119", "CWE-787", "CWE-190"]}
    second = score_sample(row, another, graph, reference=ref)
    assert first["matched_issue_id"] == "B" and second["matched_issue_id"] == "A"
    assert first["reference_issue_id"] == second["reference_issue_id"] == "A"
    assert first["reference_sha256"] == second["reference_sha256"] == ref["reference_sha256"]
    assert first["line_f1"] == first["cwe_exact_at_1"] == 0
    assert second["line_f1"] > 0 and second["cwe_exact_at_1"] == 1


def test_original_unmatched_stays_zero_even_when_fixed_reference_would_give_credit(inputs):
    row, ref, pred, graph = inputs
    pred["prediction"]["issues"][0] = {"lines": [12], "cwe": ["CWE-119", "CWE-787", "CWE-190"]}
    result = score_sample(row, pred, graph, reference=ref)
    assert result["matching"]["status"] == "unmatched"
    assert result["gate"] is True and result["eligible_for_scoring"] is False
    assert all(result[key] == 0 for key in METRICS)


@pytest.mark.parametrize("invalid", [False, True])
def test_novul_and_invalid_answers_keep_zero_eligibility(inputs, invalid):
    row, ref, pred, graph = inputs
    pred.update(status="invalid_prediction" if invalid else "ok", final_valid=not invalid,
                prediction=None if invalid else {"vulnerability": "NOVUL", "issues": []})
    result = score_sample(row, pred, graph, reference=ref)
    assert result["eligible_for_scoring"] is False
    assert all(result[key] == 0 for key in METRICS)


def test_fixed_reference_does_not_resolve_ambiguous_original_eligibility(inputs):
    row, ref, pred, graph = inputs
    row["info_vul"][1] = {**deepcopy(row["info_vul"][0]), "issue_id": "B"}
    ref["reference_sha256"] = sha256_json(row)
    pred["prediction"]["issues"][0]["lines"] = [10]
    result = score_sample(row, pred, graph, reference=ref)
    assert result["matching"]["status"] == "ambiguous"
    assert all(result[key] is None for key in METRICS)
    with pytest.raises(ValueError, match="unreviewed ambiguous"):
        aggregate([result])
    review = {"review_key": result["review_key"], "issue_id": "B", "reason": "Synthetic reviewed evidence.",
              "reviewer": "synthetic-reviewer"}
    reviewed = score_sample(row, pred, graph, reference=ref, review=review)
    assert reviewed["matched_issue_id"] == "B" and reviewed["reference_issue_id"] == "A"
    assert reviewed["eligible_for_scoring"] is True


def test_reference_checksum_prevents_changing_gold(inputs):
    row, ref, pred, graph = inputs
    row["code"] += "\nchanged;"
    with pytest.raises(ValueError, match="checksum mismatch"):
        score_sample(row, pred, graph, reference=ref)


@pytest.mark.parametrize("mutation,match", [
    ({"source_id": "synthetic/other"}, "identity mismatch"),
    ({"representative_issue_id": "missing"}, "exactly one"),
    ({"cwe": "CWE-190"}, "CWE mismatch"),
    ({"selection_reason": " "}, "selection evidence"),
])
def test_invalid_reference_contract_fails(inputs, mutation, match):
    row, ref, pred, graph = inputs
    with pytest.raises(ValueError, match=match):
        score_sample(row, pred, graph, reference={**ref, **mutation})


def test_bound_ledger_selects_complete_population(tmp_path, inputs):
    row, ref, _, _ = inputs
    config, dataset = bound_config(tmp_path, row, ref)
    binding = config.raw["evaluation"]["fixed_references"]
    binding.update(ledger_path="ledger.jsonl", ground_truth_path="gold.jsonl")
    samples, selected = select_samples(config, dataset, smoke_count=None)
    assert [sample.id for sample in samples] == [1] and selected["count"] == 1
    with pytest.raises(ValueError, match="ordered cohort"):
        validate_population(config, dataset, [])
    changed = deepcopy(row)
    changed["code"] += "\nmodified;"
    with pytest.raises(ValueError, match="differ from the fixed population"):
        validate_population(config, Dataset.from_list([changed]), [0])


def test_file_hash_and_duplicate_reference_records_fail(tmp_path, inputs):
    row, ref, _, _ = inputs
    config, _ = bound_config(tmp_path, row, ref)
    binding = config.raw["evaluation"]["fixed_references"]
    ledger = config.path(binding["ledger_path"])
    ledger.write_text(ledger.read_text() + json.dumps(ref) + "\n")
    with pytest.raises(ValueError, match="file checksum mismatch"):
        load_bound_reference_population(binding, resolve_path=config.path)
    binding["ledger_sha256"] = sha256_file(ledger)
    with pytest.raises(ValueError, match="incomplete reference ledger"):
        load_bound_reference_population(binding, resolve_path=config.path)
    gold = config.path(binding["ground_truth_path"])
    gold.write_text(gold.read_text() + json.dumps(row) + "\n")
    binding["ground_truth_sha256"] = sha256_file(gold)
    with pytest.raises(ValueError, match="duplicate reference identity"):
        load_bound_reference_population(binding, resolve_path=config.path)


def test_fixed_profile_writes_bound_metrics_and_audit(tmp_path, inputs):
    row, ref, prediction, _ = inputs
    config, _ = bound_config(tmp_path, row, ref)
    durable = {"id": row["id"], "source_id": row["source_id"], "dataset_index": 0, "selection_position": 0,
               "input": {"dataset_label": True, "ground_truth_issues": row["info_vul"], "code": row["code"],
                         "code_sha256": sha256_json(row["code"]), "line_count": 30},
               "prediction_record": prediction}
    path = compute_and_write_metrics(config=config, samples=[durable], run_dir=tmp_path, smoke=False)
    metrics = json.loads(path.read_text())
    audit = json.loads((tmp_path / "structured_score_audit.jsonl").read_text())
    assert metrics["profile"]["name"] == FIXED_REFERENCE_PROFILE
    assert metrics["artifacts"]["fixed_references"] == config.raw["evaluation"]["fixed_references"]
    assert audit["matched_issue_id"] == "B" and audit["reference_issue_id"] == "A"
    assert metrics["populations"]["main"]["primary"]["line_f1"] == 0
    assert metrics["populations"]["main"]["primary"]["cwe_exact_at_1"] == 0
    durable["input"]["ground_truth_issues"][0]["cwe_id"] = ["CWE-190"]
    with pytest.raises(ValueError, match="durable input differs"):
        compute_and_write_metrics(config=config, samples=[durable], run_dir=tmp_path, smoke=False)


@pytest.mark.parametrize("lines,first,hit", [([10], "CWE-119", 1), ([12], "CWE-119", 0),
                                            ([10], "CWE-787", 0), ([20], "CWE-119", 0)])
def test_diagnosis_requires_root_and_first_cwe_for_same_reference(inputs, lines, first, hit):
    row, ref, pred, graph = inputs
    pred["prediction"]["issues"][0] = {
        "lines": lines,
        "cwe": [first] + [c for c in ("CWE-119", "CWE-787", "CWE-190") if c != first],
    }
    score = score_sample(row, pred, graph, reference=ref)
    assert score["diagnosis_rate"] == hit
