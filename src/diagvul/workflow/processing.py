"""The public-benchmark processing method, in execution order.

Input is the integrated public HF Dataset, before agent annotation. Fresh CVE
candidates belong to the collection workflow. Each invocation owns a new output
root; failed runs are audit artifacts and are never implicitly resumed.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TextIO

from diagvul.clean.pipeline import apply_clean_pipeline
from diagvul.common.io import load_hf_dataset, require_new_outputs, validate_dataset, validate_sequential_id
from diagvul.common.schema import normalize_label
from diagvul.dedup.pipeline import (
    analyze_type3_candidates,
    apply_hash_dedup,
    apply_parse_quality_filter,
    apply_type2_blind_same_label_dedup,
    apply_type2_dedup,
    apply_type3_same_label_dedup,
    build_syntax_index,
    filter_syntax_index,
)
from diagvul.dedup.policy import SOURCE_RANK, source_name
from diagvul.dedup.steps.syntax import load_parse_rows


class IncompleteType3Coverage(RuntimeError):
    """Candidate limits prevented a complete execution of the configured search."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tree_sha256(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Dataset artifacts must not contain symlinks: {path}")
        if path.is_file():
            digest.update(path.relative_to(directory).as_posix().encode())
            digest.update(b"\0")
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            digest.update(b"\0")
    return "sha256:" + digest.hexdigest()


def _save_state(path: Path, state: dict[str, Any]) -> None:
    # This file is the only mutable artifact, inside this invocation's new root.
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def run_processing(
    *,
    dataset_path: Path,
    output_root: Path,
    clang_format_path: Path = Path("clang-format"),
    normalize_workers: int = 1,
    max_bucket_size: int = 500,
    max_candidate_pairs: int = 1_000_000,
    progress_every: int = 100_000,
    progress_stream: TextIO | None = sys.stderr,
) -> dict[str, Any]:
    """Execute the fixed public-data method without changing algorithms or labels.

    Only operational resource limits are configurable. Reaching a Type-3 cap or
    skipping oversized buckets stops before removal and records incomplete
    coverage. Review the candidate audit before choosing larger limits and a new
    output root; there is no silent bypass or automatic checkpoint reuse.
    """
    dataset_path, output_root = Path(dataset_path).resolve(), Path(output_root).absolute()
    require_new_outputs(output_root, input_paths=(dataset_path,))
    if normalize_workers < 1 or max_bucket_size < 2 or max_candidate_pairs < 1 or progress_every < 0:
        raise ValueError("Workers/pair cap must be positive, bucket size >= 2, progress interval >= 0.")
    dataset = load_hf_dataset(dataset_path)
    validate_dataset(dataset)
    if not dataset.num_rows or {"info_vul", "info_nonvul"}.intersection(dataset.column_names):
        raise ValueError("Expected a nonempty integrated public benchmark before agent annotation.")
    sources: set[str] = set()
    for idx, row in enumerate(dataset):
        validate_sequential_id(row, idx)
        source_id = row["source_id"]
        if not isinstance(source_id, str) or not source_id.strip() or source_id in sources:
            raise ValueError(f"Invalid or duplicate source_id at input row {idx}.")
        if source_name(source_id) not in SOURCE_RANK:
            raise ValueError(f"Unsupported public benchmark at row {idx}; fresh CVEs use collection.")
        normalize_label(row["label"])
        sources.add(source_id)
    input_hash = _tree_sha256(dataset_path)
    input_rows = dataset.num_rows
    del dataset, sources

    # The entire root is exclusively created after every input/output preflight.
    # Fixed child paths cannot escape it or overwrite artifacts from another run.
    output_root.mkdir(parents=True, exist_ok=False)
    output_root = output_root.resolve()
    intermediate, work, reports = (output_root / name for name in ("intermediate", "work", "reports"))
    outputs = {name: intermediate / name for name in ("lexical", "normalized", "clean", "type1",
                                                        "syntax_quality", "type2_consistent", "type2_blind")}
    outputs["type3"] = output_root / "result" / "dataset"
    state_path = output_root / "processing.json"
    state: dict[str, Any] = {
        "schema": "diagvul.public_processing.v1", "status": "running", "started_at": _now(),
        "input": {"dataset": str(dataset_path), "rows": input_rows, "artifact_sha256": input_hash},
        "output_root": str(output_root), "outputs": {name: str(path) for name, path in outputs.items()},
        "parameters": {"tokenizer": "gpt2", "min_code_tokens": 100, "max_code_tokens": 100_000,
                       "max_format_bytes": 100_000, "parse_timeout_ms": 2000, "max_code_bytes": 50_000,
                       "vul_threshold": .95, "nonvul_threshold": .88, "min_length_ratio": .90,
                       "shingle_size": 5, "num_perm": 128, "bands": 32,
                       "max_bucket_size": max_bucket_size, "max_candidate_pairs": max_candidate_pairs,
                       "normalize_workers": normalize_workers, "clang_format": str(clang_format_path)},
        "stages": [], "lineage": [],
    }
    _save_state(state_path, state)

    def stage(name: str, operation: Callable[..., dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        item: dict[str, Any] = {"name": name, "status": "running", "started_at": _now()}
        state["stages"].append(item)
        _save_state(state_path, state)
        if progress_stream is not None:
            print(f"processing: {name}", file=progress_stream, flush=True)
        result = operation(**kwargs)
        item.update(status="complete", finished_at=_now(), result=result)
        _save_state(state_path, state)
        return result

    def filtered_syntax(name: str, source: Path, result: dict[str, Any]) -> Path:
        target = work / f"syntax_{name}"
        lineage = Path(result["dropped_records"])
        state["lineage"].append({"stage": name, "dropped_records": str(lineage)})
        stage(f"syntax_after_{name}", filter_syntax_index, source_syntax_dir=source,
              dropped_records_path=lineage, output_dir=target, expected_rows=result["output_rows"])
        # Validate the new ids, source lineage and labels too.
        load_parse_rows(target, load_hf_dataset(outputs[name]))
        return target

    common = {"progress_every": progress_every, "progress_stream": progress_stream}
    try:
        clean = stage("clean", apply_clean_pipeline, dataset_path=dataset_path, work_dir=work / "clean",
                      step2_1_output_path=outputs["lexical"], step2_2_output_path=outputs["normalized"],
                      output_path=outputs["clean"], report_path=reports / "clean.md",
                      clang_format_path=clang_format_path, tokenizer_name="gpt2",
                      min_code_tokens=100, max_code_tokens=100_000, max_format_bytes=100_000,
                      normalize_workers=normalize_workers, reuse_step2_1=False, **common)
        for step in ("step2_1", "step2_3"):
            state["lineage"].append({"stage": step, "dropped_records": clean[step]["dropped_records"]})
        hashed = stage("type1", apply_hash_dedup, dataset_path=outputs["clean"], output_path=outputs["type1"],
                       work_dir=work / "type1", **common)
        state["lineage"].append({"stage": "type1", "dropped_records": hashed["dropped_records"]})
        syntax = work / "syntax_type1"
        stage("syntax_index", build_syntax_index, dataset_path=outputs["type1"], work_dir=syntax,
              report_path=reports / "syntax.md", parse_timeout_ms=2000, max_code_bytes=50_000, **common)
        quality = stage("syntax_quality", apply_parse_quality_filter, dataset_path=outputs["type1"],
                        syntax_dir=syntax, output_path=outputs["syntax_quality"],
                        work_dir=work / "syntax_quality", report_path=reports / "syntax_quality.md", **common)
        syntax = filtered_syntax("syntax_quality", syntax, quality)
        consistent = stage("type2_consistent", apply_type2_dedup, dataset_path=outputs["syntax_quality"],
                           syntax_dir=syntax, output_path=outputs["type2_consistent"],
                           work_dir=work / "type2_consistent", **common)
        syntax = filtered_syntax("type2_consistent", syntax, consistent)
        blind = stage("type2_blind", apply_type2_blind_same_label_dedup,
                      dataset_path=outputs["type2_consistent"], syntax_dir=syntax,
                      output_path=outputs["type2_blind"], work_dir=work / "type2_blind",
                      report_path=reports / "type2_blind.md", **common)
        syntax = filtered_syntax("type2_blind", syntax, blind)
        candidates = stage("type3_candidates", analyze_type3_candidates,
                           dataset_path=outputs["type2_blind"], syntax_dir=syntax, work_dir=work / "type3",
                           report_path=reports / "type3_candidates.md", shingle_size=5, num_perm=128, bands=32,
                           max_bucket_size=max_bucket_size, max_candidate_pairs=max_candidate_pairs, **common)
        scoring = candidates["scoring"]
        state["type3_coverage"] = {key: scoring[key] for key in (
            "candidate_pairs_scored", "candidate_pair_cap_reached", "oversized_buckets",
            "oversized_buckets_total", "oversized_rows_total", "oversized_pair_slots_total")}
        if scoring["candidate_pair_cap_reached"] or scoring["oversized_buckets_total"]:
            raise IncompleteType3Coverage(
                "Type-3 candidate coverage is incomplete: " + json.dumps(state["type3_coverage"])
                + ". No Type-3 removal was applied. Review the audit and choose limits in a new output root.")
        final = stage("type3", apply_type3_same_label_dedup, dataset_path=outputs["type2_blind"],
                      scored_pairs_path=Path(candidates["scored_pairs"]), output_path=outputs["type3"],
                      work_dir=work / "type3", report_path=reports / "type3.md",
                      vul_threshold=.95, nonvul_threshold=.88, min_length_ratio=.90, **common)
        syntax = filtered_syntax("type3", syntax, final)
        if _tree_sha256(dataset_path) != input_hash:
            raise ValueError("Input dataset artifacts changed during processing; result is not complete.")
        state.update(status="complete", finished_at=_now(),
                     result={"dataset": str(outputs["type3"]), "rows": final["output_rows"],
                             "syntax_dir": str(syntax), "artifact_sha256": _tree_sha256(outputs["type3"])})
        _save_state(state_path, state)
        return state
    except BaseException as exc:
        state.update(status="coverage_incomplete" if isinstance(exc, IncompleteType3Coverage) else "failed",
                     finished_at=_now(), error={"type": type(exc).__name__, "message": str(exc)})
        if state["stages"] and state["stages"][-1]["status"] == "running":
            state["stages"][-1].update(status="failed", finished_at=_now(), error=state["error"])
        _save_state(state_path, state)
        raise
