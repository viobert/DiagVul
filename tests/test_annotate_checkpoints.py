from __future__ import annotations

import json
from pathlib import Path

import pytest

from diagvul.annotate.runs.artifact_io import read_jsonl_objects, write_json, write_jsonl
from diagvul.annotate.runs.checkpoints import (
    available_shard_records,
    complete_shard_records,
    merge_shard_outputs,
    partial_shard_contract,
    partial_shard_resume_records,
)


def _result(sample_id: str, *, decision: str | None = "accepted") -> dict:
    return {
        "id": sample_id,
        "execution": "error" if decision is None else "completed",
        "decision": decision,
        "stop_node": "model" if decision is None else "annotation_summarizer",
    }


@pytest.mark.parametrize("kind", ["results", "dataset"])
@pytest.mark.parametrize("corruption", ["duplicate", "foreign", "invalid_json", "non_object"])
def test_corrupt_shards_are_not_complete_or_silently_reused(
    tmp_path: Path, kind: str, corruption: str,
) -> None:
    path = tmp_path / "checkpoint.jsonl"
    if corruption == "duplicate":
        write_jsonl(path, [_result("1"), _result("1")])
    elif corruption == "foreign":
        write_jsonl(path, [_result("2")])
    elif corruption == "invalid_json":
        path.write_text('{"id":', encoding="utf-8")
    else:
        path.write_text('[1, 2]\n', encoding="utf-8")
    assert complete_shard_records(path=path, expected_sample_ids=["1"], kind=kind) is None
    with pytest.raises(ValueError):
        available_shard_records(path=path, expected_sample_ids=["1"], kind=kind)


@pytest.mark.parametrize("kind", ["results", "dataset"])
def test_only_exact_manifest_coverage_counts_as_complete(tmp_path: Path, kind: str) -> None:
    path = tmp_path / "checkpoint.jsonl"
    assert complete_shard_records(path=path, expected_sample_ids=["1", "2"], kind=kind) is None
    assert available_shard_records(path=path, expected_sample_ids=["1", "2"], kind=kind) == []
    write_jsonl(path, [_result("2")])
    assert complete_shard_records(path=path, expected_sample_ids=["1", "2"], kind=kind) is None
    assert available_shard_records(path=path, expected_sample_ids=["1", "2"], kind=kind) == [_result("2")]
    write_jsonl(path, [_result("2"), _result("1")])
    assert complete_shard_records(path=path, expected_sample_ids=["1", "2"], kind=kind) == [_result("2"), _result("1")]


def test_result_protocol_does_not_apply_to_dataset_payloads(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.jsonl"
    write_jsonl(path, [{"id": "1"}])
    assert complete_shard_records(path=path, expected_sample_ids=["1"], kind="results") is None
    with pytest.raises(ValueError, match="invalid annotation result"):
        available_shard_records(path=path, expected_sample_ids=["1"], kind="results")
    assert complete_shard_records(path=path, expected_sample_ids=["1"], kind="dataset") == [{"id": "1"}]


def test_merge_orders_both_streams_by_manifest_and_counts_execution_errors(tmp_path: Path) -> None:
    first = [{"sample_id": "1"}, {"sample_id": "2"}]
    second = [{"sample_id": "3"}]
    first_dir = tmp_path / "shards/shard_00000"
    second_dir = tmp_path / "shards/shard_00001"
    write_jsonl(first_dir / "results.jsonl", [_result("2", decision=None), _result("1")])
    write_jsonl(first_dir / "dataset_records.jsonl", [{"id": "2"}, {"id": "1"}])
    write_jsonl(second_dir / "results.jsonl", [_result("3", decision="review")])
    write_jsonl(second_dir / "dataset_records.jsonl", [{"id": "3"}])
    results, datasets = merge_shard_outputs(
        manifest=first + second, shards=[(1, second), (0, first)], run_dir=tmp_path,
    )
    assert [row["id"] for row in results["records"]] == ["1", "2", "3"]
    assert [row["id"] for row in datasets["records"]] == ["1", "2", "3"]
    assert results["failed_count"] == 1
    assert results["review_count"] == 1
    assert results["outcome_counts"]["error"] == 1
    assert results["missing_count"] == datasets["missing_count"] == 0
    assert read_jsonl_objects(tmp_path / "all_results.jsonl") == results["records"]
    assert read_jsonl_objects(tmp_path / "dataset_records.jsonl") == datasets["records"]


def test_merge_rejects_invalid_dataset_stream_before_writing_projections(tmp_path: Path) -> None:
    manifest = [{"sample_id": "1"}]
    shard_dir = tmp_path / "shards/shard_00000"
    write_jsonl(shard_dir / "results.jsonl", [_result("1")])
    write_jsonl(shard_dir / "dataset_records.jsonl", [{"id": "foreign"}])
    with pytest.raises(ValueError, match="complete dataset records JSONL"):
        merge_shard_outputs(manifest=manifest, shards=[(0, manifest)], run_dir=tmp_path)
    assert not (tmp_path / "all_results.jsonl").exists()
    assert not (tmp_path / "dataset_records.jsonl").exists()


def test_partial_merge_keeps_missing_counts_and_requires_completed_shards(tmp_path: Path) -> None:
    first = [{"sample_id": "1"}, {"sample_id": "2"}]
    second = [{"sample_id": "3"}]
    shard_dir = tmp_path / "shards/shard_00000"
    write_jsonl(shard_dir / "results.jsonl", [_result("1", decision=None)])
    write_jsonl(shard_dir / "dataset_records.jsonl", [{"id": "1"}])
    results, datasets = merge_shard_outputs(
        manifest=first + second, shards=[(0, first), (1, second)], run_dir=tmp_path,
        shard_states=[{"shard_id": 0, "status": "aborted_circuit_breaker"}],
        allow_partial=True,
    )
    assert results["result_count"] == datasets["record_count"] == 1
    assert results["missing_count"] == datasets["missing_count"] == 2
    with pytest.raises(ValueError, match="complete result JSONL"):
        merge_shard_outputs(
            manifest=first + second, shards=[(0, first), (1, second)], run_dir=tmp_path,
            shard_states=[{"shard_id": 0, "status": "completed"}], allow_partial=True,
        )


@pytest.mark.parametrize("field", ["config_fingerprint", "annotation_contract_fingerprint", "cwe_artifact_fingerprint", "sample_ids_fingerprint"])
def test_partial_resume_refuses_changed_contract(tmp_path: Path, field: str) -> None:
    contract = partial_shard_contract(
        run_id="test", shard_id=0, workflow_mode="full", expected_sample_ids=["1"],
        run_config={
            "config_fingerprint": "config",
            "annotation_contract_fingerprint": "code-and-prompts",
            "cwe_artifact_fingerprint": "cwe",
        },
    )
    state_path = tmp_path / "partial_state.json"
    result_path = tmp_path / "results.jsonl"
    write_json(state_path, {**contract, field: "changed"})
    write_jsonl(result_path, [_result("1")])
    with pytest.raises(ValueError, match="Partial-shard contract mismatch"):
        partial_shard_resume_records(
            result_jsonl=result_path,
            dataset_records_jsonl=tmp_path / "dataset_records.jsonl",
            partial_state_path=state_path,
            rows=[{"id": "1"}], expected_sample_ids=["1"], expected_contract=contract,
        )
    assert json.loads(state_path.read_text())[field] == "changed"
    assert read_jsonl_objects(result_path) == [_result("1")]


@pytest.mark.parametrize("results_exist", [False, True])
def test_empty_results_do_not_authorize_overwriting_a_changed_contract(tmp_path: Path, results_exist: bool) -> None:
    state_path = tmp_path / "partial_state.json"
    result_path = tmp_path / "results.jsonl"
    original = {"config_fingerprint": "old", "created_at": "original"}
    write_json(state_path, original)
    if results_exist:
        result_path.touch()
    with pytest.raises(ValueError, match="Partial-shard contract mismatch"):
        partial_shard_resume_records(
            result_jsonl=result_path, dataset_records_jsonl=tmp_path / "dataset_records.jsonl",
            partial_state_path=state_path, rows=[{"id": "1"}], expected_sample_ids=["1"],
            expected_contract={"config_fingerprint": "new"},
        )
    assert json.loads(state_path.read_text()) == original


@pytest.mark.parametrize("contract_exists", [False, True])
def test_orphan_dataset_checkpoint_is_not_silently_discarded(tmp_path: Path, contract_exists: bool) -> None:
    state_path = tmp_path / "partial_state.json"
    dataset_path = tmp_path / "dataset_records.jsonl"
    contract = {"config_fingerprint": "same"}
    if contract_exists:
        write_json(state_path, contract)
    write_jsonl(dataset_path, [{"id": "1"}])
    with pytest.raises(ValueError, match="without"):
        partial_shard_resume_records(
            result_jsonl=tmp_path / "results.jsonl", dataset_records_jsonl=dataset_path,
            partial_state_path=state_path, rows=[{"id": "1"}], expected_sample_ids=["1"],
            expected_contract=contract,
        )
    assert read_jsonl_objects(dataset_path) == [{"id": "1"}]
    assert state_path.exists() == contract_exists


def test_empty_matching_checkpoint_keeps_its_original_contract(tmp_path: Path) -> None:
    state_path = tmp_path / "partial_state.json"
    original = {"config_fingerprint": "same", "created_at": "original"}
    write_json(state_path, original)
    assert partial_shard_resume_records(
        result_jsonl=tmp_path / "results.jsonl", dataset_records_jsonl=tmp_path / "dataset_records.jsonl",
        partial_state_path=state_path, rows=[{"id": "1"}], expected_sample_ids=["1"],
        expected_contract={"config_fingerprint": "same"},
    ) == ([], [])
    assert json.loads(state_path.read_text()) == original
