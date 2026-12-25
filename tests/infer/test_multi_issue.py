from copy import deepcopy
import asyncio
import json
from types import SimpleNamespace

from datasets import Dataset

from diagvul.inference.config import MULTI_ISSUE_PROFILE, RunConfig, sha256_file, sha256_json
from diagvul.inference.data import Sample, select_samples
from diagvul.inference.metrics import compute_and_write_metrics, structured_evaluation_setup

import pytest

from diagvul.inference.metrics import _CweGraph
from diagvul.inference.multi_issue import METRICS, aggregate, match_issue, score_sample


def issue(name, cwe, *, root=(), sink=(), context=()):
    return {
        "issue_id": name,
        "cwe_id": [cwe],
        "line_localization": [
            {"line": line, "role": role}
            for role, lines in (("root_cause", root), ("sink", sink), ("context", context))
            for line in lines
        ],
    }


def sample(issues):
    return dict(id=1, source_id="synthetic/one", dataset_index=0, label=True,
                code="\n".join(f"line {i};" for i in range(1, 31)), info_vul=issues)


def prediction(lines, cwes=("CWE-119", "CWE-787", "CWE-190")):
    return dict(id=1, source_id="synthetic/one", status="ok", final_valid=True,
                prediction={"vulnerability": "VUL", "issues": [{"lines": lines, "cwe": list(cwes)}]})


@pytest.fixture
def graph():
    return _CweGraph({"nodes": ["CWE-119", "CWE-787", "CWE-190", "CWE-125"],
                      "parent_to_child": [["CWE-119", "CWE-787"]]})


def test_single_target_keeps_cross_issue_lines_and_cwe_wrong(graph):
    # B would maximize hits and CWE, but the first core line establishes A.
    row = sample([issue("A", "CWE-190", root=[10], sink=[11], context=[12]),
                  issue("B", "CWE-787", root=[20], sink=[21])])
    answer = prediction([10, 20, 21], ("CWE-787", "CWE-119", "CWE-125"))
    score = score_sample(row, answer, graph)
    assert score["matched_issue_id"] == "A"
    assert score["predicted_line_count"] == 3
    assert score["prediction"]["lines"] == [10, 20, 21]
    assert score["line_precision"] == pytest.approx(1 / 3)
    assert score["line_recall"] == pytest.approx(0.4)
    assert score["line_f1"] == pytest.approx(4 / 11)
    assert score["hits_at_5"] == score["hits_at_10"] == 1
    assert score["cwe_exact_at_1"] == score["cwe_exact_at_3"] == 0
    assert score["hierarchical_cwe"] == 0


def test_ranked_core_evidence_disambiguates_before_cwe():
    issues = [issue("A", "CWE-119", root=[10, 11]),
              issue("B", "CWE-787", root=[10, 20])]
    selected = match_issue(issues, [10, 20, 11], ["CWE-119", "CWE-190", "CWE-125"])
    assert selected["issue_id"] == "B"
    assert selected["selected_by"] == "ranked_core_lines"
    assert match_issue(list(reversed(issues)), [10, 20, 11], ["CWE-119"])["issue_id"] == "B"


def test_supporting_evidence_resolves_shared_core_before_cwe():
    issues = [issue("A", "CWE-119", root=[10], context=[12]),
              issue("B", "CWE-787", root=[10], context=[13])]
    selected = match_issue(issues, [10, 13, 12], ["CWE-119", "CWE-787", "CWE-190"])
    assert selected["issue_id"] == "B"
    assert selected["selected_by"] == "ranked_all_lines"


def test_cwe_is_only_a_localization_tie_breaker():
    shared = [issue("A", "CWE-119", root=[10]), issue("B", "CWE-787", root=[10])]
    selected = match_issue(shared, [10], ["CWE-787", "CWE-119", "CWE-190"])
    assert selected["issue_id"] == "B"
    assert selected["selected_by"] == "ranked_exact_cwe"
    separate = [shared[0], issue("B", "CWE-787", root=[20])]
    assert match_issue(separate, [10, 20], ["CWE-787"])["issue_id"] == "A"


def test_context_and_correct_cwe_without_core_match_get_zero(graph):
    row = sample([issue("A", "CWE-119", root=[10], context=[12]),
                  issue("B", "CWE-787", root=[20], context=[22])])
    score = score_sample(row, prediction([12, 22]), graph)
    assert score["matching"]["status"] == "unmatched"
    assert score["matched_issue_id"] is None
    assert all(score[key] == 0 for key in METRICS)
    assert score["gate"] is True


def test_single_issue_preserves_cwe_credit_without_line_overlap(graph):
    score = score_sample(sample([issue("A", "CWE-119", root=[10])]), prediction([12]), graph)
    assert score["matching"]["status"] == "single_issue"
    assert score["line_f1"] == 0
    assert score["cwe_exact_at_1"] == score["cwe_exact_at_3"] == 1


def test_unresolved_ambiguity_has_no_scores_and_blocks_aggregation(graph):
    row = sample([issue("A", "CWE-119", root=[10]), issue("B", "CWE-119", root=[10])])
    score = score_sample(row, prediction([10]), graph)
    assert score["matching"]["status"] == "ambiguous"
    assert score["matched_issue_id"] is None
    assert all(score[key] is None for key in METRICS)
    with pytest.raises(ValueError, match="unreviewed ambiguous"):
        aggregate([score])


def test_review_is_bound_to_prediction_and_cannot_choose_outside_candidates(graph):
    row = sample([issue("A", "CWE-119", root=[10]), issue("B", "CWE-119", root=[10])])
    answer = prediction([10])
    original = score_sample(row, answer, graph)
    review = dict(review_key=original["review_key"], issue_id="A",
                  reviewer="unit-test", reason="Explicit evidence review selects A.")
    approved = score_sample(row, answer, graph, review=review)
    assert approved["matched_issue_id"] == "A"
    assert approved["matching"]["status"] == "reviewed_matched"
    assert approved["line_f1"] == 1
    assert aggregate([approved])["sample_count"] == 1
    changed = prediction([10, 11])
    with pytest.raises(ValueError, match="not bound"):
        score_sample(row, changed, graph, review=review)
    with pytest.raises(ValueError, match="outside"):
        score_sample(row, answer, graph, review={**review, "issue_id": "C"})


@pytest.mark.parametrize("invalid", [False, True])
def test_novul_and_invalid_output_get_zero_without_fabricated_target(graph, invalid):
    row = sample([issue("A", "CWE-119", root=[10]), issue("B", "CWE-787", root=[20])])
    record = prediction([10])
    record.update(final_valid=not invalid, status="invalid_prediction" if invalid else "ok",
                  prediction=None if invalid else {"vulnerability": "NOVUL", "issues": []})
    score = score_sample(row, record, graph)
    assert score["gate"] is False and score["matched_issue_id"] is None
    assert all(score[key] == 0 for key in METRICS)
    summary = aggregate([score])
    assert summary["conditional_valid_vul"] is None


def test_malformed_stored_valid_answer_is_rejected(graph):
    row = sample([issue("A", "CWE-119", root=[10])])
    record = prediction([10, 10])
    with pytest.raises(ValueError, match="violates protocol"):
        score_sample(row, record, graph)


def test_unknown_transport_outcome_is_not_scored_as_model_error(graph):
    row = sample([issue("A", "CWE-119", root=[10])])
    record = prediction([10])
    record["status"] = "infrastructure_error"
    with pytest.raises(ValueError, match="unresolved inference failure"):
        score_sample(row, record, graph)


@pytest.mark.parametrize("status,valid,keep_output", [
    ("invalid_prediction", True, True),
    ("ok", False, False),
    ("invalid_prediction", False, True),
])
def test_inconsistent_prediction_state_is_rejected(graph, status, valid, keep_output):
    row = sample([issue("A", "CWE-119", root=[10])])
    record = prediction([10])
    record.update(status=status, final_valid=valid)
    if not keep_output:
        record["prediction"] = None
    with pytest.raises(ValueError, match="inconsistent prediction"):
        score_sample(row, record, graph)


def test_invalid_gold_and_duplicate_issue_ids_fail_closed():
    missing_core = issue("B", "CWE-787", context=[20])
    with pytest.raises(ValueError, match="lacks root-cause/sink"):
        match_issue([issue("A", "CWE-119", root=[10]), missing_core], [10], ["CWE-119"])
    duplicate = issue("A", "CWE-787", root=[20])
    with pytest.raises(ValueError, match="duplicate ground-truth"):
        match_issue([issue("A", "CWE-119", root=[10]), duplicate], [10], ["CWE-119"])


def test_aggregation_is_sample_average_and_rejects_duplicate_samples(graph):
    row = sample([issue("A", "CWE-119", root=[10])])
    correct = score_sample(row, prediction([10]), graph)
    wrong = score_sample(row, prediction([12], ("CWE-190", "CWE-125", "CWE-787")), graph)
    wrong["id"] = 2
    assert aggregate([correct, wrong])["metrics"]["line_f1"] == 0.5
    with pytest.raises(ValueError, match="unique sample"):
        aggregate([correct, deepcopy(correct)])


def configured_population(tmp_path, *, ambiguous=False):
    issues = [issue("A", "CWE-119", root=[10]),
              issue("B", "CWE-119" if ambiguous else "CWE-787", root=[10] if ambiguous else [20])]
    row = sample(issues)
    dataset = Dataset.from_list([row])
    cohort = tmp_path / "cohort.json"
    cohort.write_text(json.dumps({
        "schema_version": "diagvul.inference-cohort.v1", "name": "synthetic",
        "dataset": {"split": "test", "fingerprint": dataset._fingerprint, "row_count": 1},
        "cohorts": {"main": {"count": 1, "ordered_dataset_indices": [0]}},
    }))
    graph_path = tmp_path / "cwe.json"
    graph_path.write_text(json.dumps({"nodes": ["CWE-119", "CWE-787", "CWE-190"],
                                     "parent_to_child": [["CWE-119", "CWE-787"]]}))
    config = RunConfig(tmp_path / "config.yaml", tmp_path, {
        "task": "structured_vulnerability", "run_id": "synthetic", "output_root": str(tmp_path),
        "provider": {"model": "synthetic", "name": "synthetic"},
        "dataset": {"path": "synthetic", "split": "test", "rows": 1, "fingerprint": dataset._fingerprint},
        "evaluation": {"profile": MULTI_ISSUE_PROFILE, "cwe_graph_path": str(graph_path),
                       "cwe_graph_sha256": sha256_file(graph_path)},
        "cohort_manifest": {"path": str(cohort), "sha256": sha256_file(cohort)},
    })
    record = prediction([10])
    record.update(first_pass_valid=True, correction_attempted=False, correction_succeeded=False)
    durable = dict(id=1, source_id=row["source_id"], dataset_index=0, selection_position=0,
                   input=dict(code=row["code"], code_sha256=sha256_json(row["code"]),
                              line_count=30, dataset_label=True, ground_truth_issues=issues),
                   prediction_record=record)
    return config, dataset, durable


def test_multiple_gold_issues_require_explicit_profile(tmp_path):
    config, dataset, _ = configured_population(tmp_path)
    samples, selection = select_samples(config, dataset, smoke_count=None)
    assert len(samples) == selection["count"] == 1
    config.raw["evaluation"]["profile"] = "fresh_cve_structured_main_v2"
    with pytest.raises(ValueError, match="single-issue cohort"):
        select_samples(config, dataset, smoke_count=None)


def test_multi_issue_profile_validates_reference_bounds_before_inference(tmp_path):
    config, dataset, _ = configured_population(tmp_path)
    row = dataset[0]
    row["info_vul"][0]["line_localization"][0]["line"] = 31
    changed = Dataset.from_list([row])
    # Keep identity checks pointed at this explicitly supplied synthetic revision.
    config.raw["dataset"]["fingerprint"] = changed._fingerprint
    cohort_path = config.path(config.raw["cohort_manifest"]["path"])
    cohort = json.loads(cohort_path.read_text())
    cohort["dataset"]["fingerprint"] = changed._fingerprint
    cohort_path.write_text(json.dumps(cohort))
    config.raw["cohort_manifest"]["sha256"] = sha256_file(cohort_path)
    with pytest.raises(ValueError, match="out-of-bounds"):
        select_samples(config, changed, smoke_count=None)


def test_runner_scoring_profile_uses_one_target_for_all_metrics(tmp_path):
    config, _, durable = configured_population(tmp_path)
    durable["prediction_record"]["prediction"]["issues"][0] = {
        "lines": [10, 20], "cwe": ["CWE-787", "CWE-190", "CWE-119"]}
    path = compute_and_write_metrics(config=config, samples=[durable], run_dir=tmp_path, smoke=False)
    metrics = json.loads(path.read_text())
    audit = json.loads((tmp_path / "structured_score_audit.jsonl").read_text())
    assert audit["matched_issue_id"] == "A"
    assert audit["line_precision"] == 0.5
    assert audit["cwe_exact_at_1"] == 0
    assert metrics["profile"]["name"] == MULTI_ISSUE_PROFILE
    assert metrics["populations"]["main"]["sample_count"] == 1
    assert metrics["populations"]["main"]["primary"]["svs_vul"] == pytest.approx((2 * 2/3 + 0.7) / 3)


def test_ambiguity_persists_queue_and_does_not_publish_metrics(tmp_path):
    config, _, durable = configured_population(tmp_path, ambiguous=True)
    with pytest.raises(ValueError, match="unreviewed ambiguous"):
        compute_and_write_metrics(config=config, samples=[durable], run_dir=tmp_path, smoke=False)
    assert not (tmp_path / "structured_metrics.json").exists()
    queue = json.loads((tmp_path / "issue_review_queue.json").read_text())
    assert len(queue["unresolved"]) == 1
    unresolved = queue["unresolved"][0]
    assert unresolved["matching"]["candidates"] == ["A", "B"]
    assert unresolved["svs_vul"] is None
    assert unresolved["prediction_record_sha256"] == sha256_json(durable["prediction_record"])
    assert queue["sample_audit_sha256"] == sha256_file(tmp_path / "structured_score_audit.jsonl")


def test_undefined_conditional_metrics_are_null_in_runner_report(tmp_path):
    config, _, durable = configured_population(tmp_path)
    durable["prediction_record"]["prediction"] = {"vulnerability": "NOVUL", "issues": []}
    path = compute_and_write_metrics(config=config, samples=[durable], run_dir=tmp_path, smoke=False)
    result = json.loads(path.read_text())["populations"]["main"]
    assert result["conditional_valid_vul"] is None
    assert result["primary"]["svs_vul"] == 0


def test_durable_input_tampering_blocks_multi_issue_score(tmp_path):
    config, _, durable = configured_population(tmp_path)
    durable["input"]["code"] += "\nextra code;"
    with pytest.raises(ValueError, match="differs from the durable input"):
        compute_and_write_metrics(config=config, samples=[durable], run_dir=tmp_path, smoke=False)


def test_incomplete_formal_population_is_not_scored(tmp_path):
    config, _, durable = configured_population(tmp_path)
    cohort_path = config.path(config.raw["cohort_manifest"]["path"])
    cohort = json.loads(cohort_path.read_text())
    cohort["cohorts"]["main"] = {"count": 2, "ordered_dataset_indices": [0, 1]}
    cohort_path.write_text(json.dumps(cohort))
    config.raw["cohort_manifest"]["sha256"] = sha256_file(cohort_path)
    with pytest.raises(ValueError, match="population differs"):
        compute_and_write_metrics(config=config, samples=[durable], run_dir=tmp_path, smoke=False)


@pytest.mark.parametrize("indices", [[True], [-1], ["0"], [0, 0]])
def test_scoring_setup_rejects_malformed_population(tmp_path, indices):
    config, _, _ = configured_population(tmp_path)
    cohort_path = config.path(config.raw["cohort_manifest"]["path"])
    cohort = json.loads(cohort_path.read_text())
    cohort["cohorts"]["main"] = {"count": len(indices), "ordered_dataset_indices": indices}
    cohort_path.write_text(json.dumps(cohort))
    config.raw["cohort_manifest"]["sha256"] = sha256_file(cohort_path)
    with pytest.raises(ValueError, match="invalid cohort"):
        structured_evaluation_setup(config)


def test_runner_records_local_scoring_failure_as_incomplete(tmp_path, monkeypatch):
    from diagvul.inference import runner
    config, dataset, durable = configured_population(tmp_path, ambiguous=True)
    config.raw["protocol"] = {"reference_schema_sha256": sha256_json(runner.STRUCTURED_SCHEMA)}
    config.raw["prompt"] = {}
    config.raw["correction_prompt"] = {}
    config.provider.update(api_key_env="DIAGVUL_SYNTHETIC_TEST_KEY", max_concurrency=1,
                           wire_protocol="openai_chat_completions")
    monkeypatch.setenv("DIAGVUL_SYNTHETIC_TEST_KEY", "synthetic-placeholder")
    updates = []

    class Store:
        def __init__(self, **kwargs):
            kwargs["run_dir"].mkdir()
        def prepare(self):
            pass
        def completed_positions(self):
            return {0}
        def response_id_registry(self):
            return {}
        def update_manifest(self, **values):
            updates.append(values)
        def finalize_predictions(self, count):
            assert count == 1
            return [durable]

    class NoNetwork:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass

    monkeypatch.setattr(runner, "ArtifactStore", Store)
    monkeypatch.setattr(runner, "load_dataset", lambda config: dataset)
    monkeypatch.setattr(runner, "load_prompt", lambda *args: [])
    monkeypatch.setattr(runner, "_snapshot_paths", lambda config: [])
    monkeypatch.setattr(runner, "_create_transport", lambda *args, **kwargs: NoNetwork())
    with pytest.raises(ValueError, match="unreviewed ambiguous"):
        asyncio.run(runner.run(config, smoke_count=None, concurrency_override=None))
    assert updates[-1]["status"] == "incomplete"
    assert updates[-1]["stop_stage"] == "local_scoring"
    assert updates[-1]["durable_completed_count"] == 1
    assert not any(update["status"] == "complete" for update in updates)


@pytest.mark.parametrize("profile,stores_code", [(MULTI_ISSUE_PROFILE, True),
                                                 ("fresh_cve_structured_main_v2", False)])
def test_durable_samples_store_matching_input_only_for_new_profile(tmp_path, monkeypatch, profile, stores_code):
    from diagvul.inference import runner
    config, dataset, durable = configured_population(tmp_path)
    config.raw["evaluation"]["profile"] = profile
    config.raw["protocol"] = {}
    saved = []

    async def infer(*args):
        return {"outcome_status": "ok", "rendered_prompt": [], "protocol_attempts": [],
                "prediction_record": durable["prediction_record"]}

    async def write(record):
        saved.append(record)

    store = SimpleNamespace(contract_sha256="synthetic", previous_sample=lambda *args: None,
                            write_sample=write)
    monkeypatch.setattr(runner, "_infer_structured", infer)
    asyncio.run(runner._run_sample(transport=None, config=config, store=store,
                                  sample=Sample(0, 0, dataset[0]), initial_template=[], correction_template=[]))
    assert len(saved) == 1
    assert ("code" in saved[0]["input"]) is stores_code
    if stores_code:
        assert saved[0]["input"]["code_sha256"] == sha256_json(saved[0]["input"]["code"])
