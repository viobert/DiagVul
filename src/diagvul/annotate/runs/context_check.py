from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TextIO

from datasets import load_from_disk

from diagvul.annotate.config import AnnotateConfig
from diagvul.annotate.cwe.traversal_runtime import (
    CweGraph,
    build_cwe_context_check_trace,
)
from diagvul.annotate.inputs.contexts import build_contexts
from diagvul.annotate.inputs.evidence import build_evidence_profile
from diagvul.annotate.runs.artifact_io import write_json, write_json_line
from diagvul.annotate.runs.selection import chunks, iter_dataset_rows


def _prepare_output_paths(output_root: Path) -> dict[str, Path]:
    context_root = output_root / "context_check"
    paths = {
        "root": context_root,
        "evidence": context_root / "evidence" / "evidence.jsonl",
        "contexts": context_root / "contexts" / "contexts.jsonl",
        "cwe_traces": context_root / "cwe_skill" / "cwe_traces.jsonl",
        "summary": context_root / "summary.json",
        "checkpoint": context_root / "checkpoint.json",
    }
    for path in paths.values():
        if path.suffix:
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            path.mkdir(parents=True, exist_ok=True)
    return paths


def _build_state(
    *,
    sample: dict[str, Any],
    config: AnnotateConfig,
    cwe_graph: CweGraph | None,
) -> dict[str, Any]:
    evidence = build_evidence_profile(sample, cwe_index_path=config.cwe.metadata_path)
    contexts = build_contexts(
        evidence,
        cwe_method=config.cwe.method,
        cwe_retrieval_prompt_path=(
            Path(str(config.cwe.retrieval["validator"]["prompt_path"]))
            if config.cwe.method == "retrieval"
            else None
        ),
    )
    route = contexts["route"]
    cwe_classification = {}
    if route == "vul_annotation" and config.cwe.method == "traversal":
        if cwe_graph is None:
            raise ValueError("Traversal context check requires a loaded CWE graph.")
        cwe_classification = build_cwe_context_check_trace(
            evidence_profile=evidence,
            graph=cwe_graph,
            config=config.cwe,
        )
    return {
        "sample_id": evidence["sample_id"],
        "label": bool(evidence["label"]),
        "route": route,
        "evidence_profile": evidence,
        "contexts": contexts,
        "cwe_classification": cwe_classification,
        "status": "context_check_built",
        "errors": [],
    }


def run_context_check_batch(
    *,
    config: AnnotateConfig,
    start: int = 0,
    limit: int | None,
    label_filter: str = "all",
    max_workers: int | None = None,
    shard_size: int | None = None,
    progress_stream: TextIO | None = None,
) -> dict[str, Any]:
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1 when set, got {limit}.")
    dataset = load_from_disk(str(config.input_path))
    cwe_graph = (
        CweGraph.load(
            config.cwe.artifacts_dir,
            view_id=config.cwe.view_id,
            expected_version=config.cwe.version,
        )
        if config.cwe.method == "traversal"
        else None
    )
    output_paths = _prepare_output_paths(config.output_root)

    active_workers = config.runtime.max_workers if max_workers is None else max_workers
    active_shard_size = config.runtime.shard_size if shard_size is None else shard_size
    if active_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {active_workers}.")
    if active_shard_size < 1:
        raise ValueError(f"shard_size must be >= 1, got {active_shard_size}.")
    status_counts: Counter[str] = Counter()
    route_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    processed = 0
    errors: list[dict[str, Any]] = []

    tmp_paths = {
        key: path.with_suffix(path.suffix + ".tmp")
        for key, path in output_paths.items()
        if key in {"evidence", "contexts", "cwe_traces"}
    }
    handles = {
        key: tmp_path.open("w", encoding="utf-8")
        for key, tmp_path in tmp_paths.items()
    }
    try:
        for chunk_index, chunk in enumerate(
            chunks(
                iter_dataset_rows(
                    dataset,
                    start=start,
                    limit=limit,
                    label_filter=label_filter,
                ),
                active_shard_size,
            ),
            start=1,
        ):
            with ThreadPoolExecutor(max_workers=active_workers) as executor:
                results = list(
                    executor.map(
                        lambda row: _build_state(
                            sample=row,
                            config=config,
                            cwe_graph=cwe_graph,
                        ),
                        chunk,
                    )
                )

            for state in results:
                processed += 1
                status_counts[str(state.get("status", ""))] += 1
                route_counts[str(state.get("route", ""))] += 1
                label_counts["vul" if bool(state.get("label")) else "nonvul"] += 1
                if state.get("errors"):
                    errors.extend(state["errors"])
                write_json_line(handles["evidence"], state["evidence_profile"])
                write_json_line(
                    handles["contexts"],
                    {
                        "sample_id": state["sample_id"],
                        "route": state["route"],
                        "contexts": state["contexts"],
                    },
                )
                if state.get("cwe_classification"):
                    write_json_line(handles["cwe_traces"], state["cwe_classification"])

            checkpoint = {
                "processed": processed,
                "chunk_index": chunk_index,
                "dataset": str(config.input_path),
            }
            write_json(
                output_paths["checkpoint"],
                checkpoint,
                trailing_newline=True,
            )
            if progress_stream is not None:
                print(
                    f"annotate_context_check_processed={processed}",
                    file=progress_stream,
                    flush=True,
                )
    finally:
        for handle in handles.values():
            handle.close()

    for key, tmp_path in tmp_paths.items():
        tmp_path.replace(output_paths[key])

    summary = {
        "schema_version": "flow4.annotate_context_check_summary.v1",
        "ok": not errors,
        "dataset": str(config.input_path),
        "output_root": str(config.output_root),
        "processed": processed,
        "start": start,
        "limit": limit,
        "label_filter": label_filter,
        "workers": active_workers,
        "shard_size": active_shard_size,
        "routes": dict(sorted(route_counts.items())),
        "labels": dict(sorted(label_counts.items())),
        "statuses": dict(sorted(status_counts.items())),
        "errors": errors[:100],
        "error_count": len(errors),
        "model_bindings": dict(sorted(config.agent_models.items())),
        "outputs": {
            key: str(value)
            for key, value in output_paths.items()
            if key in {"evidence", "contexts", "cwe_traces", "summary", "checkpoint"}
        },
    }
    write_json(output_paths["summary"], summary, trailing_newline=True)
    return summary
