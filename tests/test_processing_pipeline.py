from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from datasets import Dataset, DatasetDict, load_from_disk
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from diagvul.common.config import AppConfig, DatasetConfig
from diagvul.common.io import load_hf_dataset, require_new_outputs, save_dataset
from diagvul.common.schema import build_record
from diagvul.datasets.pipeline import build_sources, merge_sources
from diagvul.workflow.graph import run_dataset_build_workflow
from diagvul.clean.base import _load_dataset_from_records, bad_code_reuse_contract
from diagvul.clean.pipeline import apply_clean_pipeline
from diagvul.clean.steps.bad_code import run_step2_1_bad_code
from diagvul.dedup.policy import label_name
from diagvul.dedup.steps.hash import apply_hash_dedup
from diagvul.dedup.steps.quality import apply_parse_quality_filter
from diagvul.dedup.steps.syntax import PARSE_FILENAME, build_syntax_index, filter_syntax_index, load_parse_rows
from diagvul.dedup.steps.type2 import apply_type2_blind_same_label_dedup


def record(idx: int, *, code: str | None = None, split: str = "all") -> dict:
    return build_record(source_id=f"Devign/function.json#{idx}", split=split, project="fixture",
                        cwe_id=[], code=code or f"int fn{idx}(void) {{ return {idx}; }}", label=False)


def config_at(root: Path) -> AppConfig:
    raw = root / "raw/function.json"
    raw.parent.mkdir()
    raw.write_text(json.dumps([
        {"project": "fixture", "target": False, "func": "int f(void) { return 0; }"},
        {"project": "fixture", "target": False, "func": "int f(void) { return 0; }"},
        {"project": "fixture", "target": True, "func": "int g(int x) { return 1 / x; }"},
    ]))
    return AppConfig(root, root / "merged/hf_dataset", {
        "devign": DatasetConfig("devign", "Devign", raw, root / "import/devign/hf_dataset")})


def test_source_build_merge_and_clean_dedup_preserve_raw_and_lineage(tmp_path: Path) -> None:
    config = config_at(tmp_path)
    raw = config.datasets["devign"].raw_path.read_bytes()
    state = run_dataset_build_workflow(config)
    assert state.built_sources == ["devign"] and state.merged
    before = load_from_disk(str(config.final_output)).to_list()
    clean_path = tmp_path / "cleaned/hf_dataset"
    summary = run_step2_1_bad_code(dataset_path=config.final_output, output_path=clean_path,
                                 work_dir=tmp_path / "clean-work", progress_every=0, progress_stream=None)
    assert summary["kept_rows"] == 3
    assert summary["reuse_contract"] == bad_code_reuse_contract(config.final_output, clean_path)
    output = tmp_path / "deduped/hf_dataset"
    dedup = apply_hash_dedup(dataset_path=clean_path, output_path=output,
                            work_dir=tmp_path / "dedup-work", progress_stream=None)
    rows = load_from_disk(str(output)).to_list()
    assert dedup["output_rows"] == 2
    assert [row["id"] for row in rows] == [0, 1]
    assert {row["source_id"] for row in rows} == {before[0]["source_id"], before[2]["source_id"]}
    assert {row["split"] for row in rows} == {"all"}
    assert config.datasets["devign"].raw_path.read_bytes() == raw
    assert load_from_disk(str(config.final_output)).to_list() == before
    assert len((tmp_path / "dedup-work/hash_dedup_dropped_records.jsonl").read_text().splitlines()) == 1
    with pytest.raises(FileExistsError):
        apply_hash_dedup(dataset_path=clean_path, output_path=output,
                         work_dir=tmp_path / "other-work", progress_stream=None)
    assert not (tmp_path / "other-work").exists()


@pytest.mark.parametrize("names", [[], ["devign", "devign"], ["devign", "unknown"]])
def test_invalid_selection_is_rejected_before_building(tmp_path: Path, names: list[str]) -> None:
    config = config_at(tmp_path)
    with pytest.raises(ValueError), patch("diagvul.datasets.pipeline.importlib.import_module") as adapter:
        build_sources(config, names)
    adapter.assert_not_called()
    assert not config.datasets["devign"].output_path.parent.exists()


def test_workflow_checks_final_output_before_building_sources(tmp_path: Path) -> None:
    config = config_at(tmp_path)
    config.final_output.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        run_dataset_build_workflow(config)
    assert not config.datasets["devign"].output_path.parent.exists()


def test_import_cannot_mix_output_into_raw_directory(tmp_path: Path) -> None:
    config = config_at(tmp_path)
    raw_dir = config.datasets["devign"].raw_path.parent
    source = DatasetConfig("devign", "Devign", raw_dir, raw_dir / "hf_dataset")
    with pytest.raises(ValueError, match="overlap"):
        build_sources(AppConfig(tmp_path, config.final_output, {"devign": source}))
    assert not source.output_path.exists()


def test_merge_keeps_existing_source_splits(tmp_path: Path) -> None:
    config = config_at(tmp_path)
    save_dataset([record(0, split="train"), record(1, split="test")], config.datasets["devign"].output_path)
    rows = merge_sources(config).to_list()
    assert [row["split"] for row in rows] == ["train", "test"]
    assert [row["id"] for row in rows] == [0, 1]


def test_merge_rejects_duplicate_lineage_without_publishing(tmp_path: Path) -> None:
    config = config_at(tmp_path)
    save_dataset([record(0), record(0)], config.datasets["devign"].output_path)
    with pytest.raises(ValueError, match="duplicate source_id"):
        merge_sources(config)
    assert not config.final_output.exists()
    assert not (config.final_output.parent / "hf_dataset_summary.json").exists()


def test_custom_summary_and_sequential_id_contract(tmp_path: Path) -> None:
    output = tmp_path / "output"
    summary = tmp_path / "audit/summary.json"
    rows = [{**record(0), "id": 0}]
    result = save_dataset(rows, output, summary_path=summary, reindex=False)
    assert result[0]["id"] == 0 and rows[0]["id"] == 0
    assert json.loads(summary.read_text())["rows"] == 1
    assert not (tmp_path / "hf_dataset_summary.json").exists()


@pytest.mark.parametrize("bad_id", [True, 0.0, "0", 1])
def test_clean_record_publication_rejects_invalid_ids(tmp_path: Path, bad_id: object) -> None:
    records = tmp_path / "records.jsonl"
    records.write_text(json.dumps({**record(0), "id": bad_id}) + "\n")
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="Unexpected id"):
        _load_dataset_from_records(records, output, tmp_path / "summary.json")
    assert not output.exists()


@pytest.mark.parametrize("bad_label", ["false", "0", None, [], 2])
def test_invalid_labels_are_never_coerced_in_processing(tmp_path: Path, bad_label: object) -> None:
    with pytest.raises(ValueError):
        label_name(bad_label)
    with pytest.raises(ValueError):
        save_dataset([{**record(0), "label": bad_label}], tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_datasetdict_is_not_implicitly_flattened(tmp_path: Path) -> None:
    path = tmp_path / "split-data"
    DatasetDict({"train": Dataset.from_list([record(0)])}).save_to_disk(str(path))
    with pytest.raises(ValueError, match="unsplit Dataset"):
        load_hf_dataset(path)


def test_output_aliases_and_raw_descendants_are_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    for outputs in [(tmp_path / "out", tmp_path / "out/summary.json"), (source / "child",)]:
        with pytest.raises(ValueError, match="overlap"):
            require_new_outputs(*outputs, input_paths=(source,))
    link = tmp_path / "dangling"
    link.symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError):
        require_new_outputs(link)


def test_clean_pipeline_checks_later_outputs_before_starting(tmp_path: Path) -> None:
    input_path = tmp_path / "input"
    save_dataset([record(0)], input_path)
    output = tmp_path / "final"
    output.mkdir()
    with pytest.raises(FileExistsError), patch("diagvul.clean.pipeline.run_step2_1_bad_code") as first:
        apply_clean_pipeline(dataset_path=input_path, output_path=output, work_dir=tmp_path / "work")
    first.assert_not_called()
    assert not (tmp_path / "work").exists()


@pytest.mark.parametrize("mutation", ["legacy_summary", "source_bytes", "result_bytes", "code_contract"])
def test_bad_code_reuse_rejects_unbound_or_modified_artifacts(tmp_path: Path, mutation: str) -> None:
    input_path = tmp_path / "input/hf_dataset"
    output = tmp_path / "filtered/hf_dataset"
    work = tmp_path / "work"
    save_dataset([record(0)], input_path)
    run_step2_1_bad_code(dataset_path=input_path, output_path=output,
                        work_dir=work / "2_1_bad_code", progress_every=0, progress_stream=None)
    summary_path = work / "2_1_bad_code/summary.json"
    summary = json.loads(summary_path.read_text())
    if mutation == "legacy_summary":
        del summary["reuse_contract"]
    elif mutation == "code_contract":
        summary["reuse_contract"]["implementation"] = "sha256:old"
    else:
        directory = input_path if mutation == "source_bytes" else output
        (directory / "dataset_info.json").write_text((directory / "dataset_info.json").read_text() + "\n")
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="reuse contract"), patch("diagvul.clean.pipeline.run_step2_2_normalize") as normalize:
        apply_clean_pipeline(dataset_path=input_path, work_dir=work, step2_1_output_path=output,
                             reuse_step2_1=True)
    normalize.assert_not_called()


def test_clean_stage_never_deletes_a_foreign_work_directory(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    marker = work / ".clang_format_batch"
    marker.mkdir()
    with pytest.raises(FileExistsError):
        run_step2_1_bad_code(dataset_path=tmp_path / "input", output_path=tmp_path / "out",
                            work_dir=work, progress_every=0, progress_stream=None)
    assert marker.is_dir()


def test_syntax_quality_and_type2_processing_share_publication_contract(tmp_path: Path) -> None:
    input_path = tmp_path / "input/hf_dataset"
    save_dataset([record(0), record(1)], input_path)
    syntax = tmp_path / "syntax"
    build_syntax_index(dataset_path=input_path, work_dir=syntax, report_path=tmp_path / "report.md",
                       progress_stream=None, batch_size=1)
    original_index = (syntax / PARSE_FILENAME).read_bytes()
    with pytest.raises(FileExistsError):
        build_syntax_index(dataset_path=input_path, work_dir=syntax, report_path=tmp_path / "report.md",
                           progress_stream=None)
    assert (syntax / PARSE_FILENAME).read_bytes() == original_index
    quality_path = tmp_path / "quality/hf_dataset"
    quality = apply_parse_quality_filter(dataset_path=input_path, syntax_dir=syntax, output_path=quality_path,
                                         work_dir=tmp_path / "quality-work", report_path=tmp_path / "report.md",
                                         progress_stream=None)
    assert quality["output_rows"] == 2
    quality_syntax = tmp_path / "quality-syntax"
    filter_syntax_index(source_syntax_dir=syntax, dropped_records_path=Path(quality["dropped_records"]),
                        output_dir=quality_syntax, expected_rows=2)
    with pytest.raises(FileExistsError):
        filter_syntax_index(source_syntax_dir=syntax, dropped_records_path=Path(quality["dropped_records"]),
                            output_dir=syntax, expected_rows=2)
    type2 = apply_type2_blind_same_label_dedup(dataset_path=quality_path, syntax_dir=quality_syntax,
                                              output_path=tmp_path / "type2/hf_dataset", work_dir=tmp_path / "type2-work",
                                              report_path=tmp_path / "report.md", progress_stream=None)
    assert type2["output_rows"] == 1
    rows = load_from_disk(type2["output"]).to_list()
    assert rows[0]["source_id"] == record(0)["source_id"]
    assert rows[0]["id"] == 0


def test_syntax_index_from_another_population_is_rejected(tmp_path: Path) -> None:
    dataset = Dataset.from_list([{**record(0), "id": 0}])
    pq.write_table(pa.Table.from_pylist([{"id": 0, "source_id": "Other/source#0", "label": False}]),
                   tmp_path / PARSE_FILENAME)
    with pytest.raises(ValueError, match="Syntax lineage mismatch"):
        load_parse_rows(tmp_path, dataset)


def test_bad_code_reuse_accepts_exact_bound_artifacts(tmp_path: Path) -> None:
    input_path = tmp_path / "input/hf_dataset"
    output = tmp_path / "filtered/hf_dataset"
    work = tmp_path / "work"
    save_dataset([record(0)], input_path)
    first = run_step2_1_bad_code(dataset_path=input_path, output_path=output,
                                work_dir=work / "2_1_bad_code", progress_every=0, progress_stream=None)
    with (patch("diagvul.clean.pipeline.run_step2_2_normalize", return_value={}) as normalize,
          patch("diagvul.clean.pipeline.run_step2_3_token_filter", return_value={}),
          patch("diagvul.clean.pipeline.write_clean_report")):
        result = apply_clean_pipeline(dataset_path=input_path, work_dir=work,
                                      step2_1_output_path=output, reuse_step2_1=True)
    assert result["step2_1"] == first
    normalize.assert_called_once()


@pytest.mark.parametrize("failure", ["io_error", "concurrent_summary"])
def test_summary_install_failure_withdraws_only_our_published_dataset(tmp_path: Path, failure: str) -> None:
    from diagvul.common.io import _install_no_replace

    output = tmp_path / "dataset"
    summary = tmp_path / "summary.json"

    def install(source: Path, destination: Path) -> None:
        if destination == summary:
            if failure == "concurrent_summary":
                summary.write_text("another writer")
            else:
                raise OSError("simulated summary failure")
        _install_no_replace(source, destination)

    with patch("diagvul.common.io._install_no_replace", side_effect=install), pytest.raises(OSError):
        save_dataset([record(0)], output, summary_path=summary)
    assert not output.exists()
    if failure == "concurrent_summary":
        assert summary.read_text() == "another writer"
    else:
        assert not summary.exists()
    assert not list(tmp_path.glob(".*"))


def test_summary_failure_does_not_remove_a_replaced_dataset(tmp_path: Path) -> None:
    from diagvul.common.io import _install_no_replace

    output = tmp_path / "dataset"
    summary = tmp_path / "summary.json"
    moved = tmp_path / "moved-original"

    def install(source: Path, destination: Path) -> None:
        if destination == summary:
            output.rename(moved)
            output.mkdir()
            (output / "foreign").write_text("another writer")
            raise OSError("simulated replacement")
        _install_no_replace(source, destination)

    with patch("diagvul.common.io._install_no_replace", side_effect=install), pytest.raises(RuntimeError, match="changed during rollback"):
        save_dataset([record(0)], output, summary_path=summary)
    assert (output / "foreign").read_text() == "another writer"
    assert load_from_disk(str(moved)).num_rows == 1


@pytest.mark.parametrize("relationship", ["same", "work_in_output", "output_in_work"])
def test_clean_rejects_stage_output_work_overlap_before_loading_input(tmp_path: Path, relationship: str) -> None:
    output = tmp_path / "output"
    work = output if relationship == "same" else output / "work"
    if relationship == "output_in_work":
        work, output = output, work
    with patch("diagvul.clean.steps.bad_code.load_clean_input") as load, pytest.raises(ValueError, match="overlap"):
        run_step2_1_bad_code(dataset_path=tmp_path / "input", output_path=output,
                            work_dir=work, progress_every=0, progress_stream=None)
    load.assert_not_called()
    assert list(tmp_path.iterdir()) == []


def test_clean_checks_cross_stage_output_work_overlap_before_starting(tmp_path: Path) -> None:
    work = tmp_path / "work"
    with patch("diagvul.clean.pipeline.run_step2_1_bad_code") as first, pytest.raises(ValueError, match="overlap"):
        apply_clean_pipeline(dataset_path=tmp_path / "input/hf_dataset", work_dir=work,
                             step2_1_output_path=work / "2_2_normalize")
    first.assert_not_called()
    assert not work.exists()
