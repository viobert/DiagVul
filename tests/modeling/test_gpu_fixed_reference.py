"""Synthetic GPU bundle scoring; heavyweight runtime seals use explicit test doubles.

Real prediction-row, population, ledger, hash and shared metric validators run.
The metadata-rejection test also exercises the real metadata seal validator.
"""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace as NS

from datasets import Dataset, DatasetDict, load_from_disk
import pytest

from diagvul.common.resources import resource_path
from diagvul.inference.config import FIXED_REFERENCE_PROFILE, sha256_file, sha256_json
from diagvul.inference.fixed_reference import score_sample
from diagvul.inference.metrics import _CweGraph
from diagvul.modeling.eval import fixed_reference as evaluator


def write_json(path, value):
    path.write_text(json.dumps(value) + "\n")
    return {"path": str(path), "sha256": sha256_file(path)}


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return {"path": str(path), "sha256": sha256_file(path)}


def issue(name, line, cwe):
    return {"issue_id": name, "cwe_id": [cwe], "primary_lines": [line], "supporting_lines": [],
            "cwe_evidence_summary": "Synthetic weakness evidence.", "cwe_rejected_alternatives": [],
            "reason_summary": "Synthetic unsafe operation.", "fix_reason_summary": "Add a guard.",
            "keywords": ["synthetic", "guard", "operation"],
            "line_localization": [{"line": line, "role": "root_cause", "reason": "Unsafe operation."}]}


def prediction(source, metadata, *, index, position, lines):
    canonical = {"vulnerability": "VUL", "issues": [{"lines": lines, "cwe": ["CWE-119", "CWE-787", "CWE-190"]}]}
    attempt = dict(round="initial", prompt_sha256="f" * 64, expected_prompt_tokens=10,
        raw_output=json.dumps(canonical), parsed_output=canonical, canonical_output=canonical,
        validation_errors=[], valid=True, finish_reason="stop", usage={}, response_id="fixture",
        response_model=metadata.model_id, system_fingerprint="fixture-system", transport={"attempts": 1})
    result = {key: getattr(metadata, key) for key in ("model_id", "model_revision", "tokenizer_revision",
        "model_manifest_sha256", "model_manifest_canonical_sha256", "effective_chat_protocol_sha256", "hf_overrides_sha256")}
    result.update(schema_version="fixture.prediction.v1", experiment_version=metadata.experiment_version,
        run_id=metadata.run_id, id=source["id"], source_id=source["source_id"], split="test",
        dataset_index=index, selection_position=position, server_environment_sha256="1" * 64,
        server_environment_canonical_sha256="2" * 64, client_environment_canonical_sha256="3" * 64,
        server_tokenization_canary_sha256="4" * 64, requested_data_parallel_rank=index % 2,
        engine_id=f"dp_rank_{index % 2}", latency_seconds=1.0, status="ok", initial_prompt_sha256="f" * 64,
        expected_prompt_tokens=10, first_pass_valid=True, final_valid=True, correction_attempted=False,
        correction_succeeded=False, prediction=canonical, protocol_attempts=[attempt], protocol_round_count=1,
        transport_attempts=1, system_fingerprint="fixture-system", error=None)
    assert set(result) == evaluator.gpu.PREDICTION_ROW_FIELDS
    return result


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    rows = [{"id": i + 11, "source_id": f"synthetic/{i}", "dataset_index": i,
             "label": True, "code": "first();\nsecond();\nthird();",
             "info_vul": [issue("fixed", 1, "CWE-119"), issue("other", 2, "CWE-787")]}
            for i in range(3)]
    ds = Dataset.from_list(rows)
    dataset_path = tmp_path / "dataset"
    DatasetDict({"test": ds}).save_to_disk(str(dataset_path))
    ds = load_from_disk(str(dataset_path))["test"]
    refs = [{"id": row["id"], "source_id": row["source_id"], "reference_sha256": sha256_json(row),
             "representative_issue_id": "fixed", "cwe": "CWE-119", "selection_reason": "Synthetic source evidence."} for row in rows]
    gold = write_rows(tmp_path / "gold.jsonl", rows)
    ledger = write_rows(tmp_path / "ledger.jsonl", refs)
    graph_path = resource_path("configs/modeling/eval/resources/cwe_4_20_view_1000_childof.json")
    graph = {"path": str(graph_path), "sha256": sha256_file(graph_path)}
    dummy = write_json(tmp_path / "runtime.json", {})
    file_identity = NS(path=Path(dummy["path"]), sha256=dummy["sha256"])
    graph_identity = NS(path=graph_path, sha256=graph["sha256"])
    contracts, metadata, cohorts, bundles = {}, {}, {}, []
    for number, indices in enumerate(([0, 2], [1])):
        name = f"bundle-{number}"
        meta_path = tmp_path / f"{name}.meta.json"
        contract_path = tmp_path / f"{name}.toml"
        manifest_path = tmp_path / f"{name}.cohort.json"
        cohort = NS(name=name, count=len(indices), ordered_dataset_indices=indices, ordered_ids=[rows[i]["id"] for i in indices])
        cohorts[manifest_path] = NS(select=lambda name, c=cohort: c)
        cohort_file = write_json(manifest_path, {"synthetic_indices": indices})
        contract = NS(source=NS(path=contract_path, sha256=""), recipe=NS(file=file_identity), task=NS(file=file_identity, mode="structured", strategy_id="code_only", max_protocol_corrections=1),
            initial_prompt=NS(lock=file_identity, source=file_identity, identity_sha256="e" * 64), correction_prompt=NS(lock=file_identity, source=file_identity, identity_sha256="f" * 64),
            protocol=NS(protocol_id=evaluator.STRUCTURED_VULNERABILITY_SINGLE_JSON_PROTOCOL_ID, schema_sha256="a" * 64), generation={"temperature": 0.0},
            selection=NS(manifest=NS(path=manifest_path, sha256=cohort_file["sha256"]), cohort_name=name, count=len(indices)),
            scoring=NS(cwe_graph=graph_identity, profile=file_identity),
            dataset=NS(relative_path="dataset", split="test", fingerprint=ds._fingerprint, rows=len(ds)),
            result=NS(prediction_schema_version="fixture.prediction.v1"), identity_sha256=f"{number + 5}" * 64)
        contract_spec = write_json(contract_path, {"synthetic_contract": name})
        contract.source.sha256 = contract_spec["sha256"]
        contracts[contract_path] = contract
        meta = NS(experiment_version="synthetic", run_id=name, model_id="fixture-model", model_revision="revision",
            tokenizer_revision="revision", model_manifest_sha256="a" * 64, model_manifest_canonical_sha256="b" * 64,
            effective_chat_protocol_sha256="c" * 64, hf_overrides_sha256="d" * 64, data_parallel_size=2,
            environment_bindings=frozenset({("1" * 64, "2" * 64, "3" * 64, "4" * 64)}),
            resolved_runtime=file_identity)
        metadata[meta_path] = meta
        pred_rows = [prediction(rows[i], meta, index=i, position=p, lines=[(1, 2, 3)[i]]) for p, i in enumerate(indices)]
        bundles.append({"predictions": write_rows(tmp_path / f"{name}.jsonl", pred_rows),
                        "metadata": write_json(meta_path, {"synthetic_metadata": name}), "contract": contract_spec})
    config = {"schema_version": evaluator.SCHEMA, "profile": FIXED_REFERENCE_PROFILE, "model_id": "fixture-model",
        "dataset": {"path": str(dataset_path), "split": "test", "fingerprint": ds._fingerprint, "rows": 3,
                    "files": {p.relative_to(dataset_path).as_posix(): sha256_file(p) for p in dataset_path.rglob("*") if p.is_file()}},
        "cwe_graph": graph, "fixed_references": {"ledger_path": ledger["path"], "ledger_sha256": ledger["sha256"],
            "ground_truth_path": gold["path"], "ground_truth_sha256": gold["sha256"]}, "reviews": None, "bundles": bundles}
    real_metadata = evaluator.gpu.load_and_validate_metadata
    monkeypatch.setattr(evaluator, "load_structured_evaluation_contract", lambda path, *args: contracts[path])
    monkeypatch.setattr(evaluator, "load_cohort_manifest", lambda path, *args: cohorts[path])
    monkeypatch.setattr(evaluator.gpu, "load_and_validate_metadata", lambda path, **kwargs: metadata[path])
    return NS(root=tmp_path, config=config, rows=rows, refs=refs, metadata=metadata, contracts=contracts,
              real_metadata=real_metadata, output=tmp_path / "evaluation", path=tmp_path / "config.json")


def run(fixture):
    spec = write_json(fixture.path, fixture.config)
    return evaluator.evaluate(fixture.path, spec["sha256"], fixture.root, fixture.output)


def mutate_prediction(f, key, value):
    spec = f.config["bundles"][0]["predictions"]
    rows = [json.loads(line) for line in Path(spec["path"]).read_text().splitlines()]
    rows[0][key] = value
    spec.update(write_rows(Path(spec["path"]), rows))


def test_two_gpu_bundles_close_population_and_preserve_fixed_formula(fixture):
    before = {p: p.read_bytes() for p in fixture.root.rglob("*") if p.is_file()}
    metrics = run(fixture)
    scores = [json.loads(line) for line in (fixture.output / "sample_scores.jsonl").read_text().splitlines()]
    assert metrics["profile"]["name"] == FIXED_REFERENCE_PROFILE
    assert [r["id"] for r in scores] == [11, 12, 13]  # Ledger order, independent of bundle order.
    assert scores[1]["matched_issue_id"] == "other" and scores[1]["reference_issue_id"] == "fixed"
    assert scores[1]["line_f1"] == 0
    assert scores[2]["matching"]["status"] == "unmatched" and scores[2]["svs_vul"] == 0
    assert metrics["sample_count"] == 3
    assert json.loads((fixture.output / "manifest.json").read_text())["status"] == "complete"
    assert not fixture.output.with_name("evaluation.staging").exists()
    assert all(p.read_bytes() == content for p, content in before.items())
    graph = _CweGraph(json.loads(Path(fixture.config["cwe_graph"]["path"]).read_text()))
    for row, ref, score in zip(fixture.rows, fixture.refs, scores):
        predictions = [json.loads(line) for bundle in fixture.config["bundles"]
                       for line in Path(bundle["predictions"]["path"]).read_text().splitlines()]
        pred = next(p for p in predictions if p["id"] == row["id"])
        expected = score_sample(row, pred, graph, reference=ref)
        assert sha256_json({k: score[k] for k in expected}) == sha256_json(expected)


@pytest.mark.parametrize("key,value", [
    ("id", 99), ("source_id", "different"), ("dataset_index", 1), ("selection_position", 1),
    ("model_manifest_sha256", "0" * 64), ("requested_data_parallel_rank", 1),
    ("server_environment_sha256", "0" * 64), ("final_valid", False),
])
def test_existing_gpu_prediction_seals_cannot_be_bypassed(fixture, key, value):
    mutate_prediction(fixture, key, value)
    with pytest.raises(ValueError):
        run(fixture)
    assert not fixture.output.exists()


@pytest.mark.parametrize("change,match", [
    ("missing_bundle", "complete fixed population"), ("duplicate_bundle", "duplicate GPU run"),
    ("wrong_profile", "explicit fixed-reference"), ("wrong_hash", "input checksum"),
    ("missing_shard", "not hash-bound"), ("wrong_model", "bundle model identity"),
    ("extra_ledger_row", "incomplete reference ledger"),
])
def test_population_and_content_bindings_fail_closed(fixture, change, match):
    c = fixture.config
    if change == "missing_bundle": c["bundles"].pop()
    elif change == "duplicate_bundle": c["bundles"].append(deepcopy(c["bundles"][0]))
    elif change == "wrong_profile": c["profile"] = "structured_vulnerability_multi_issue_v1"
    elif change == "wrong_hash": c["bundles"][0]["predictions"]["sha256"] = "0" * 64
    elif change == "missing_shard": del c["dataset"]["files"][next(k for k in c["dataset"]["files"] if k.endswith(".arrow"))]
    elif change == "wrong_model": c["model_id"] = "another-model"
    elif change == "extra_ledger_row":
        p = Path(c["fixed_references"]["ledger_path"])
        p.write_text(p.read_text() + p.read_text().splitlines()[0] + "\n")
        c["fixed_references"]["ledger_sha256"] = sha256_file(p)
    with pytest.raises(ValueError, match=match): run(fixture)
    assert not fixture.output.exists()


def test_real_metadata_validator_is_required(fixture, monkeypatch):
    monkeypatch.setattr(evaluator.gpu, "load_and_validate_metadata", fixture.real_metadata)
    with pytest.raises(ValueError, match="metadata keys mismatch"):
        run(fixture)
    assert not fixture.output.exists()


def test_mixed_model_revisions_fail_even_when_each_bundle_is_consistent(fixture):
    bundle = fixture.config["bundles"][1]
    fixture.metadata[Path(bundle["metadata"]["path"])].model_revision = "other-revision"
    rows = [json.loads(line) for line in Path(bundle["predictions"]["path"]).read_text().splitlines()]
    rows[0]["model_revision"] = "other-revision"
    bundle["predictions"].update(write_rows(Path(bundle["predictions"]["path"]), rows))
    with pytest.raises(ValueError, match="mix model"):
        run(fixture)
    assert not fixture.output.exists()


def test_hash_bound_stale_review_is_rejected(fixture):
    fixture.config["reviews"] = write_json(fixture.root / "reviews.json", [{"review_key": "0" * 64,
        "issue_id": "fixed", "reason": "Synthetic review", "reviewer": "test"}])
    with pytest.raises(ValueError, match="unused or stale"):
        run(fixture)
    assert not fixture.output.exists()


def test_overlapping_output_and_existing_destination_are_protected(fixture):
    fixture.output = Path(fixture.config["dataset"]["path"]) / "result"
    with pytest.raises(ValueError, match="overlap"):
        run(fixture)
    assert not fixture.output.exists()
    fixture.output = fixture.root / "existing"
    fixture.output.mkdir()
    (fixture.output / "owner").write_text("preserve")
    with pytest.raises(FileExistsError): run(fixture)
    assert (fixture.output / "owner").read_text() == "preserve"


def test_input_drift_after_scoring_cannot_publish(fixture, monkeypatch):
    original = evaluator._population
    def drift(*args, **kwargs):
        result = original(*args, **kwargs)
        p = Path(fixture.config["bundles"][0]["metadata"]["path"])
        p.write_text(p.read_text() + "\n")
        return result
    monkeypatch.setattr(evaluator, "_population", drift)
    with pytest.raises(ValueError, match="input changed during"):
        run(fixture)
    assert not fixture.output.exists()


@pytest.mark.parametrize("kind", ["NOVUL", "invalid"])
def test_invalid_and_novul_are_zero_without_dropping_samples(fixture, kind):
    spec = fixture.config["bundles"][0]["predictions"]
    rows = [json.loads(line) for line in Path(spec["path"]).read_text().splitlines()]
    row = rows[0]
    if kind == "NOVUL":
        row["prediction"] = {"vulnerability": "NOVUL", "issues": []}
        row["protocol_attempts"][0].update(parsed_output=row["prediction"], canonical_output=row["prediction"],
                                           raw_output=json.dumps(row["prediction"]))
    else:
        row.update(status="invalid_prediction", first_pass_valid=False, final_valid=False,
                   correction_attempted=True, correction_succeeded=False, prediction=None,
                   protocol_round_count=2, transport_attempts=2)
        row["protocol_attempts"][0].update(valid=False, canonical_output=None, parsed_output=None,
            raw_output="invalid", validation_errors=[{"code": "fixture", "path": [], "message": "Invalid synthetic output"}])
        retry = deepcopy(row["protocol_attempts"][0])
        retry["round"] = "corrective_retry"
        row["protocol_attempts"].append(retry)
    spec.update(write_rows(Path(spec["path"]), rows))
    metrics = run(fixture)
    scores = [json.loads(line) for line in (fixture.output / "sample_scores.jsonl").read_text().splitlines()]
    assert metrics["sample_count"] == 3
    assert scores[0]["gate"] is False and scores[0]["eligible_for_scoring"] is False
    assert scores[0]["svs_vul"] == 0


def rebind_gold(fixture):
    new_root = fixture.root / "review-dataset"
    DatasetDict({"test": Dataset.from_list(fixture.rows)}).save_to_disk(str(new_root))
    ds = load_from_disk(str(new_root))["test"]
    spec = fixture.config["dataset"]
    spec.update(path=str(new_root), fingerprint=ds._fingerprint,
                files={p.relative_to(new_root).as_posix(): sha256_file(p) for p in new_root.rglob("*") if p.is_file()})
    for contract in fixture.contracts.values():
        contract.dataset.relative_path = new_root.name
        contract.dataset.fingerprint = ds._fingerprint
    for row, ref in zip(fixture.rows, fixture.refs):
        ref["reference_sha256"] = sha256_json(row)
    binding = fixture.config["fixed_references"]
    for prefix, rows in (("ledger", fixture.refs), ("ground_truth", fixture.rows)):
        binding[f"{prefix}_sha256"] = write_rows(Path(binding[f"{prefix}_path"]), rows)["sha256"]


def test_ambiguous_eligibility_requires_hash_bound_prediction_review(fixture):
    fixture.rows[0]["info_vul"][1] = {**deepcopy(fixture.rows[0]["info_vul"][0]), "issue_id": "other"}
    rebind_gold(fixture)
    with pytest.raises(ValueError, match="unreviewed ambiguous"):
        run(fixture)
    assert not fixture.output.exists()
    graph = _CweGraph(json.loads(Path(fixture.config["cwe_graph"]["path"]).read_text()))
    pred = json.loads(Path(fixture.config["bundles"][0]["predictions"]["path"]).read_text().splitlines()[0])
    score = score_sample(fixture.rows[0], pred, graph, reference=fixture.refs[0])
    fixture.config["reviews"] = write_json(fixture.root / "reviews.json", [{"review_key": score["review_key"],
        "issue_id": "other", "reason": "Synthetic reviewed code evidence.", "reviewer": "test"}])
    run(fixture)
    published = json.loads((fixture.output / "sample_scores.jsonl").read_text().splitlines()[0])
    assert published["matching"]["status"] == "reviewed_matched"
    assert published["matched_issue_id"] == "other" and published["reference_issue_id"] == "fixed"


def test_review_checksum_is_mandatory(fixture):
    fixture.config["reviews"] = write_json(fixture.root / "reviews.json", [])
    fixture.config["reviews"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="input checksum"):
        run(fixture)
    assert not fixture.output.exists()


def test_distinct_run_bundles_cannot_overlap_samples(fixture):
    extra = deepcopy(fixture.config["bundles"][0])
    meta = deepcopy(fixture.metadata[Path(extra["metadata"]["path"])])
    meta.run_id = "overlapping-run"
    extra["metadata"] = write_json(fixture.root / "overlap.meta.json", {})
    fixture.metadata[Path(extra["metadata"]["path"])] = meta
    rows = [json.loads(line) for line in Path(extra["predictions"]["path"]).read_text().splitlines()]
    for row in rows: row["run_id"] = meta.run_id
    extra["predictions"] = write_rows(fixture.root / "overlap.jsonl", rows)
    fixture.config["bundles"].append(extra)
    with pytest.raises(ValueError, match="overlap sample identities"):
        run(fixture)
    assert not fixture.output.exists()


def test_mixed_prompt_or_generation_cannot_be_merged(fixture):
    contract = fixture.contracts[Path(fixture.config["bundles"][1]["contract"]["path"])]
    contract.generation["temperature"] = 0.5
    with pytest.raises(ValueError, match="inference protocol identities"):
        run(fixture)
    assert not fixture.output.exists()


def test_staging_roundtrip_failure_has_no_complete_final(fixture, monkeypatch):
    original = evaluator.gpu.load_prediction_rows
    def unreadable_audit(path, count):
        if path.name == "sample_scores.jsonl":
            raise ValueError("Injected audit readback failure")
        return original(path, count)
    monkeypatch.setattr(evaluator.gpu, "load_prediction_rows", unreadable_audit)
    with pytest.raises(ValueError, match="audit readback failure"):
        run(fixture)
    assert not fixture.output.exists()
    stage = fixture.output.with_name("evaluation.staging")
    assert stage.exists() and not (stage / "manifest.json").exists()


def test_atomic_publication_preserves_concurrent_destination(fixture, monkeypatch):
    install = evaluator._install_no_replace
    def racing_writer(stage, destination):
        destination.mkdir()
        (destination / "owner").write_text("other publisher")
        install(stage, destination)
    monkeypatch.setattr(evaluator, "_install_no_replace", racing_writer)
    with pytest.raises(FileExistsError):
        run(fixture)
    assert sorted(p.name for p in fixture.output.iterdir()) == ["owner"]
    assert (fixture.output / "owner").read_text() == "other publisher"


@pytest.fixture
def real_fixture(fixture, monkeypatch):
    """Replace unit-test stand-ins with actual TOML, cohort and runtime seals."""
    monkeypatch.undo()
    from tests.modeling._gpu_fixed_fixture import build_real_contract, build_metadata
    assert evaluator.gpu.load_and_validate_metadata is fixture.real_metadata
    fixture.config["bundles"] = []
    fixture.real_contracts = []
    for number, indices in enumerate(([0, 2], [1])):
        built = build_real_contract(fixture.root, Path(fixture.config["dataset"]["path"]),
            fixture.config["dataset"]["fingerprint"], fixture.rows, indices, f"multi_gold_subset_{number}")
        metadata_binding, identity = build_metadata(fixture.root / f"sealed-{number}", built.contract,
                                                   run_id=f"sealed-{number}")
        predictions = [prediction(fixture.rows[index], identity, index=index, position=p,
                                   lines=[(1, 2, 3)[index]]) for p, index in enumerate(indices)]
        for row in predictions:
            row["schema_version"] = built.contract.result.prediction_schema_version
        fixture.config["bundles"].append({
            "predictions": write_rows(fixture.root / f"sealed-{number}.jsonl", predictions),
            "metadata": metadata_binding, "contract": built.binding})
        fixture.real_contracts.append(built)
    return fixture


def test_public_cli_closes_real_contract_and_runtime_seals_without_mocks(real_fixture):
    from diagvul.entry import main
    f = real_fixture
    assert [b.contract.selection.count for b in f.real_contracts] == [2, 1]
    assert [b.contract.selection.cohort_name for b in f.real_contracts] == ["multi_gold_subset_0", "multi_gold_subset_1"]
    assert all(len(row["info_vul"]) == 2 for row in f.rows)
    spec = write_json(f.path, f.config)
    assert main(["evaluate-structured-fixed", "--config", str(f.path), "--config-sha256", spec["sha256"],
                 "--project-root", str(f.root), "--output", str(f.output)]) == 0
    metrics = json.loads((f.output / "metrics.json").read_text())
    assert metrics["sample_count"] == 3 and len(metrics["bundles"]) == 2
    assert metrics["profile"]["name"] == FIXED_REFERENCE_PROFILE
    assert json.loads((f.output / "manifest.json").read_text())["status"] == "complete"


@pytest.mark.parametrize("change,match", [
    ("metadata_cohort", "metadata.selection.selected_rows mismatch"),
    ("runtime_protocol", "protocol canonical SHA-256 mismatch"),
    ("contract_cohort", "contract cohort identity.count changed"),
])
def test_real_seal_cross_links_reject_rehashed_corruption(real_fixture, change, match):
    from tests.modeling._gpu_fixed_fixture import write_toml
    f = real_fixture
    bundle = f.config["bundles"][0]
    if change == "contract_cohort":
        built = f.real_contracts[0]
        raw = deepcopy(built.raw)
        raw["selection"]["count"] += 1
        path = Path(bundle["contract"]["path"])
        write_toml(path, raw)
        bundle["contract"]["sha256"] = sha256_file(path)
    else:
        path = Path(bundle["metadata"]["path"])
        raw = json.loads(path.read_text())
        if change == "metadata_cohort":
            raw["selection"]["selected_rows"] += 1
        else:
            runtime_path = Path(raw["runtime_config"]["resolved_path"])
            runtime = json.loads(runtime_path.read_text())
            runtime["protocol"]["generation"]["temperature"] = 0.5
            write_json(runtime_path, runtime)
            raw["runtime_config"]["resolved_sha256"] = sha256_file(runtime_path)
        bundle["metadata"].update(write_json(path, raw))
    with pytest.raises(ValueError, match=match):
        run(f)
    assert not f.output.exists()


def test_multi_reported_issue_protocol_is_not_silently_reinterpreted(fixture):
    contract = fixture.contracts[Path(fixture.config["bundles"][0]["contract"]["path"])]
    contract.protocol.protocol_id = "diagvul.structured_vulnerability_multi_json.v1"
    with pytest.raises(ValueError, match="single-reported-issue protocol"):
        run(fixture)
    assert not fixture.output.exists()
