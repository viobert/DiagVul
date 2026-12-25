from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from datasets import load_from_disk

from diagvul import cli
from diagvul.clean.steps import normalize, token_filter
from diagvul.common.io import save_dataset
from diagvul.common.schema import build_record
from diagvul.dedup.steps.syntax import PARSE_FILENAME, load_parse_rows
from diagvul.workflow.processing import IncompleteType3Coverage, run_processing


@pytest.fixture
def offline_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub only external formatter/tokenizer; all data policies execute for real."""
    class Formatter:
        version = "test identity formatter"

        def __init__(self, path: Path) -> None:
            self.path = path
            self.style = {}

        def format_files(self, paths: list[Path], file_list_path: Path) -> None:
            pass

    class Tokenizer:
        def encode(self, text: str, **kwargs: object) -> list[int]:
            return list(range(120))

    monkeypatch.setattr(normalize, "ClangFormatter", Formatter)
    monkeypatch.setattr(token_filter, "build_tokenizer", lambda name: Tokenizer())


def merged(tmp_path: Path) -> Path:
    basic = "int sum(int left, int right) { return left + right; }"
    codes = [basic, basic, "int add(int x, int y) { return x + y; }",
             "int repeat(int x, int y) { return x + x; }"]
    # Different sequence lengths prevent Type-2 removal. Repeated normalized
    # shingles give real Type-3 near-miss candidates at the paper thresholds.
    codes += ["int heavy(int x) { int total = 0;\n" + "total += x * 2;\n" * count
              + "return total; }" for count in (30, 31, 32)]
    path = tmp_path / "merged"
    save_dataset([build_record(source_id=f"Devign/fixture.json#{idx}", split="all", project="fixture",
                               cwe_id=[], code=code, label=False) for idx, code in enumerate(codes)], path)
    return path


def test_public_processing_real_policies_and_lineage(tmp_path: Path, offline_dependencies: None) -> None:
    source = merged(tmp_path)
    before = load_from_disk(str(source)).to_list()
    progress = io.StringIO()
    root = tmp_path / "processed"
    state = run_processing(dataset_path=source, output_root=root, progress_every=0, progress_stream=progress)
    assert state["status"] == "complete"
    assert json.loads((root / "processing.json").read_text()) == state
    assert load_from_disk(str(source)).to_list() == before
    assert state["parameters"]["tokenizer"] == "gpt2"
    assert state["parameters"]["max_code_bytes"] == 50_000
    assert state["parameters"]["vul_threshold"] == .95
    assert state["parameters"]["nonvul_threshold"] == .88
    assert state["parameters"]["min_length_ratio"] == .90
    expected_rows = {"type1": 6, "syntax_quality": 6, "type2_consistent": 5, "type2_blind": 4, "type3": 2}
    for stage, count in expected_rows.items():
        rows = load_from_disk(state["outputs"][stage])
        assert rows.num_rows == count
        assert rows["id"] == list(range(count))
        assert set(rows["source_id"]) <= {row["source_id"] for row in before}
        if stage != "type1":
            index = root / "work" / f"syntax_{stage}"
            assert (index / PARSE_FILENAME).is_file()
            assert len(load_parse_rows(index, rows)) == count
    assert len(state["lineage"]) == 7
    for lineage in state["lineage"]:
        assert Path(lineage["dropped_records"]).is_relative_to(root)
        assert Path(lineage["dropped_records"]).is_file()
    assert "processing: type3" in progress.getvalue()
    assert state["type3_coverage"]["candidate_pairs_scored"] == 3
    assert state["result"]["rows"] == 2
    with pytest.raises(FileExistsError):
        run_processing(dataset_path=source, output_root=root)
    assert json.loads((root / "processing.json").read_text()) == state


@pytest.mark.parametrize("relative", ["", "nested", "../"])
def test_overlapping_output_rejected_before_work(tmp_path: Path, relative: str, monkeypatch: pytest.MonkeyPatch) -> None:
    source = merged(tmp_path)
    output = source / relative
    def forbidden(**kwargs: object) -> None:
        pytest.fail("processing ran before output preflight")
    monkeypatch.setattr("diagvul.workflow.processing.apply_clean_pipeline", forbidden)
    with pytest.raises((ValueError, FileExistsError)):
        run_processing(dataset_path=source, output_root=output)
    assert not (source / "nested").exists()
    assert not (tmp_path / "processing.json").exists()


def test_symlink_output_into_input_rejected(tmp_path: Path) -> None:
    source = merged(tmp_path)
    alias = tmp_path / "alias"
    alias.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="overlap"):
        run_processing(dataset_path=source, output_root=alias / "processed")
    assert not (source / "processed").exists()


def test_failure_is_audited_and_not_complete(tmp_path: Path, offline_dependencies: None,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    source = merged(tmp_path)
    def broken_formatter(**kwargs: object) -> None:
        raise RuntimeError("synthetic formatter failure")
    monkeypatch.setattr(normalize, "format_files_parallel", broken_formatter)
    root = tmp_path / "failure"
    with pytest.raises(RuntimeError, match="blocking failures"):
        run_processing(dataset_path=source, output_root=root, progress_stream=None)
    state = json.loads((root / "processing.json").read_text())
    assert state["status"] == "failed"
    assert state["stages"][-1]["name"] == "clean"
    assert state["stages"][-1]["status"] == "failed"
    assert state["error"]["type"] == "RuntimeError"
    assert not (root / "result").exists()
    assert (root / "work/clean/2_2_normalize/normalization_failed_records.jsonl").is_file()


@pytest.mark.parametrize("limits,field", [({"max_candidate_pairs": 1}, "candidate_pair_cap_reached"),
                                         ({"max_bucket_size": 2}, "oversized_buckets_total")])
def test_real_type3_coverage_gaps_stop_before_removal(tmp_path: Path, offline_dependencies: None,
                                                     limits: dict, field: str) -> None:
    source = merged(tmp_path)
    root = tmp_path / "incomplete"
    with pytest.raises(IncompleteType3Coverage, match="No Type-3 removal"):
        run_processing(dataset_path=source, output_root=root, progress_stream=None, **limits)
    state = json.loads((root / "processing.json").read_text())
    assert state["status"] == "coverage_incomplete"
    assert state["type3_coverage"][field]
    assert state["stages"][-1]["name"] == "type3_candidates"
    assert not (root / "result").exists()
    assert not (root / "work/type3/type3_same_label_dropped_records.jsonl").exists()


def test_cli_process_does_not_require_dataset_config(tmp_path: Path, offline_dependencies: None,
                                                    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    source = merged(tmp_path)
    def no_config(*args: object) -> None:
        pytest.fail("standalone processing tried to load an import config")
    monkeypatch.setattr(cli, "load_config", no_config)
    root = tmp_path / "cli-output"
    assert cli.main(["process", "--dataset", str(source), "--output-root", str(root), "--progress-every", "0"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "complete"


@pytest.mark.parametrize("problem", ["fresh_candidate", "duplicate_lineage", "annotated"])
def test_nonpublic_or_ambiguous_input_rejected_before_creating_root(tmp_path: Path, problem: str) -> None:
    from datasets import Dataset

    source = merged(tmp_path)
    rows = load_from_disk(str(source)).to_list()
    if problem == "fresh_candidate":
        rows[0]["source_id"] = "FreshCVE/fixture#0"
    elif problem == "duplicate_lineage":
        rows[1]["source_id"] = rows[0]["source_id"]
    else:
        for row in rows:
            row["info_vul"] = []
    invalid = tmp_path / "invalid-input"
    Dataset.from_list(rows).save_to_disk(str(invalid))
    root = tmp_path / "must-not-exist"
    with pytest.raises(ValueError):
        run_processing(dataset_path=invalid, output_root=root, progress_stream=None)
    assert not root.exists()
