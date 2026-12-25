from __future__ import annotations

from pathlib import Path
from typing import Any, TextIO

from diagvul.annotate.runs.batch import run_annotation_workflow_batch
from diagvul.annotate.config import load_annotate_config, resolve_default_annotate_config
from diagvul.annotate.runs.context_check import run_context_check_batch
from diagvul.annotate.runs.diagnostics import check_annotate_config
from diagvul.annotate.graph import build_annotation_workflow_graph
from diagvul.annotate.runs.run import (
    DEFAULT_ANNOTATE_RUN_ROOT,
    export_annotation_run_dataset,
    run_annotation_run,
)
from diagvul.annotate.runs.merge import merge_annotation_runs
from diagvul.annotate.trace.artifacts import write_annotation_workflow_graph_png


class _WorkflowGraphRenderRuntime:
    def __init__(self, config: Any) -> None:
        self.config = config

    def invoke_agent_role(self, state: dict[str, Any], role: str) -> dict[str, Any]:
        raise RuntimeError("Workflow graph rendering does not execute agent nodes.")

    async def run_cwe_retrieval_stage(
        self,
        state: dict[str, Any],
        stage: str,
    ) -> dict[str, Any]:
        raise RuntimeError("Workflow graph rendering does not execute CWE retrieval.")


def _validate_workflow_graph_png_path(path: Path) -> Path:
    output_path = Path(path)
    if output_path.exists() and output_path.is_dir():
        raise ValueError(f"Workflow graph output path is a directory: {output_path}")
    if output_path.suffix.lower() != ".png":
        raise ValueError(
            f"Workflow graph output path must be a .png file: {output_path}"
        )
    return output_path


def run_annotate_context_check(
    *,
    annotate_config_path: Path | None = None,
    dataset_path: Path | None = None,
    output_root: Path | None = None,
    start: int = 0,
    limit: int | None = 20,
    label_filter: str = "all",
    max_workers: int | None = None,
    shard_size: int | None = None,
    progress_stream: TextIO | None = None,
) -> dict:
    config_path = annotate_config_path or resolve_default_annotate_config()
    config = load_annotate_config(
        config_path,
        dataset_path=dataset_path,
        output_root=output_root,
        require_profile_files=False,
        require_api_key_values=False,
    )
    return run_context_check_batch(
        config=config,
        start=start,
        limit=limit,
        label_filter=label_filter,
        max_workers=max_workers,
        shard_size=shard_size,
        progress_stream=progress_stream,
    )


def run_annotate_workflow(
    *,
    annotate_config_path: Path | None = None,
    dataset_path: Path | None = None,
    output_root: Path | None = None,
    start: int = 0,
    limit: int = 2,
    workflow_mode: str = "vulnerability_review",
    label_filter: str = "all",
    max_workers: int | None = None,
    trace_output: Path | None = None,
    agent_io_mode: str = "none",
    debug_force_full_trace: bool = False,
    dataset_output: Path | None = None,
    result_jsonl: Path | None = None,
    progress_stream: TextIO | None = None,
) -> dict:
    config_path = annotate_config_path or resolve_default_annotate_config()
    preflight = check_annotate_config(
        annotate_config_path=config_path,
        dataset_path=dataset_path,
        output_root=output_root,
        require_api_keys=True,
    )
    if not preflight["ok"]:
        return {
            "schema_version": "flow4.annotation_workflow_preflight.v1",
            "ok": False,
            "reason": "api_preflight_failed",
            "preflight": preflight,
        }
    config = load_annotate_config(
        config_path,
        dataset_path=dataset_path,
        output_root=output_root,
        require_profile_files=True,
        require_api_key_values=True,
    )
    return run_annotation_workflow_batch(
        config=config,
        start=start,
        limit=limit,
        workflow_mode=workflow_mode,
        label_filter=label_filter,
        max_workers=max_workers,
        trace_output=trace_output,
        agent_io_mode=agent_io_mode,
        debug_force_full_trace=debug_force_full_trace,
        dataset_output=dataset_output,
        result_jsonl=result_jsonl,
        progress_stream=progress_stream,
    )


def run_annotate_run(
    *,
    annotate_config_path: Path | None = None,
    dataset_path: Path | None = None,
    run_root: Path = DEFAULT_ANNOTATE_RUN_ROOT,
    run_id: str | None = None,
    start: int = 0,
    limit: int | None = None,
    workflow_mode: str = "full",
    label_filter: str = "all",
    shard_size: int | None = None,
    max_shards: int | None = None,
    resume: bool = False,
    max_workers: int | None = None,
    trace_output: Path | None = None,
    agent_io_mode: str = "none",
    debug_force_full_trace: bool = False,
    progress_stream: TextIO | None = None,
    progress_enabled: bool | None = None,
    run_log_enabled: bool | None = None,
) -> dict:
    config_path = annotate_config_path or resolve_default_annotate_config()
    preflight = check_annotate_config(
        annotate_config_path=config_path,
        dataset_path=dataset_path,
        output_root=None,
        require_api_keys=True,
    )
    if not preflight["ok"]:
        return {
            "schema_version": "flow4.annotation_run_preflight.v1",
            "ok": False,
            "reason": "api_preflight_failed",
            "preflight": preflight,
        }
    config = load_annotate_config(
        config_path,
        dataset_path=dataset_path,
        output_root=None,
        require_profile_files=True,
        require_api_key_values=True,
    )
    return run_annotation_run(
        config=config,
        run_root=run_root,
        run_id=run_id,
        start=start,
        limit=limit,
        workflow_mode=workflow_mode,
        label_filter=label_filter,
        shard_size=shard_size,
        max_shards=max_shards,
        resume=resume,
        max_workers=max_workers,
        trace_output=trace_output,
        agent_io_mode=agent_io_mode,
        debug_force_full_trace=debug_force_full_trace,
        progress_stream=progress_stream,
        progress_enabled=progress_enabled,
        run_log_enabled=run_log_enabled,
    )


def render_annotate_workflow_graph(
    *,
    output_path: Path,
    annotate_config_path: Path | None = None,
    dataset_path: Path | None = None,
    output_root: Path | None = None,
) -> dict[str, Any]:
    config_path = annotate_config_path or resolve_default_annotate_config()
    config = load_annotate_config(
        config_path,
        dataset_path=dataset_path,
        output_root=output_root,
        require_profile_files=False,
        require_api_key_values=False,
    )
    active_output_path = _validate_workflow_graph_png_path(output_path)
    app = build_annotation_workflow_graph(
        runtime=_WorkflowGraphRenderRuntime(config),
        cwe_index_path=config.cwe.metadata_path,
    )
    graph_path = write_annotation_workflow_graph_png(
        app=app,
        output_path=active_output_path,
    )
    return {
        "schema_version": "flow4.annotation_workflow_graph_render.v1",
        "ok": True,
        "annotate_config": str(config_path),
        "dataset": str(config.input_path),
        "output_root": str(config.output_root),
        "cwe_method": config.cwe.method,
        "outputs": {"graph_png": str(graph_path)},
    }


def run_annotate_config_check(
    *,
    annotate_config_path: Path | None = None,
    dataset_path: Path | None = None,
    output_root: Path | None = None,
    require_api_keys: bool = False,
) -> dict:
    return check_annotate_config(
        annotate_config_path=annotate_config_path,
        dataset_path=dataset_path,
        output_root=output_root,
        require_api_keys=require_api_keys,
    )


def run_annotate_export_dataset(
    *,
    run_dir: Path,
    output_path: Path,
    policy: str = "accepted-only",
    summary_path: Path | None = None,
    include_manual_quality_excluded: bool = False,
) -> dict:
    return export_annotation_run_dataset(
        run_dir=run_dir,
        output_path=output_path,
        policy=policy,
        summary_path=summary_path,
        include_manual_quality_excluded=include_manual_quality_excluded,
    )


def run_annotate_merge_runs(
    *,
    base_run_dir: Path,
    overlay_run_dirs: list[Path],
    output_run_dir: Path,
    policy: str = "error-recovery",
    manual_quality_table: Path | None = Path(
        "manual_quality_filter/low_quality_samples.yaml"
    ),
    allow_unrecovered_errors: bool = False,
    dry_run: bool = False,
) -> dict:
    return merge_annotation_runs(
        base_run_dir=base_run_dir,
        overlay_run_dirs=overlay_run_dirs,
        output_run_dir=output_run_dir,
        policy=policy,
        manual_quality_table=manual_quality_table,
        allow_unrecovered_errors=allow_unrecovered_errors,
        dry_run=dry_run,
    )
