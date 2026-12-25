"""Annotation, recovery, export and CWE commands owned by the annotation domain."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from diagvul.annotate import (
    render_annotate_workflow_graph,
    run_annotate_run,
    run_annotate_workflow,
    run_annotate_config_check,
    run_annotate_context_check,
    run_annotate_export_dataset,
    run_annotate_merge_runs,
)
from diagvul.annotate.cwe import (
    build_cwe_index,
    build_traversal_artifacts,
    check_cwe_index,
    check_traversal_artifacts,
)
from diagvul.annotate.final_dataset import build_final_annotation_datasets
from diagvul.annotate.runs.run import DEFAULT_ANNOTATE_RUN_ROOT
from diagvul.annotate.runs.exports import ANNOTATED_DATASET_EXPORT_POLICIES
from diagvul.annotate.runs.merge import ANNOTATION_RUN_MERGE_POLICIES
from diagvul.annotate.trace.artifacts import AGENT_IO_MODES
from diagvul.common.env import load_project_env


def _progress_stream(verbose: bool):
    return sys.stderr if verbose else None


def _add_execution_options(parser) -> None:
    parser.add_argument(
        "--annotate-config",
        default=None,
        help="Defaults to configs/annotate/pipeline.yaml.",
    )
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument(
        "--workflow-mode",
        choices=[
            "code_only",
            "vulnerability_review",
            "line_localization",
            "repair_review",
            "full",
        ],
        default="full",
        help=(
            "code_only runs only code_evidence_checker; vulnerability_review runs evidence triage "
            "through evidence_reviewer; line_localization also runs causal line localization; "
            "repair_review also runs patch generation and repair review; full runs the "
            "bounded end-to-end vul chain through "
            "CWE classification and annotation_summarizer."
        ),
    )
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument(
        "--trace-output",
        default=None,
        help=(
            "Optional trace output root. When set, each sample writes "
            "workflow_report.md, stage_summary.json, and cwe_branch_map.png "
            "under sample_<id>/. Agent IO files are controlled by "
            "--agent-io-mode."
        ),
    )
    parser.add_argument(
        "--agent-io-mode",
        choices=AGENT_IO_MODES,
        default="none",
        help=(
            "Agent IO files to write when --trace-output is set. "
            "Use pretty for human-readable Markdown, raw for JSON payloads, "
            "all for both, or none for no agent_io files."
        ),
    )
    parser.add_argument(
        "--debug-force-full-trace",
        action="store_true",
        help=(
            "Debug/tuning only: for full vul samples, continue downstream after "
            "the evidence reviewer returns need_review so later node IO can be "
            "inspected. The review queue marker is preserved; rejected decisions "
            "still stop."
        ),
    )
    parser.add_argument("--verbose", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DiagVul annotation workflow")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def _add_parser(name, **kwargs):
        if "help" in kwargs:
            kwargs.setdefault("description", kwargs["help"])
        return subparsers.add_parser(name, **kwargs)

    annotate_context_check = _add_parser(
        "check-inputs",
        help="Inspect local sample inputs and agent payloads without calling models.",
    )
    annotate_context_check.add_argument(
        "--annotate-config",
        default=None,
        help="Defaults to configs/annotate/pipeline.yaml.",
    )
    annotate_context_check.add_argument("--dataset", default=None)
    annotate_context_check.add_argument("--output-root", default=None)
    annotate_context_check.add_argument("--start", type=int, default=0)
    annotate_context_check.add_argument("--limit", type=int, default=20)
    annotate_context_check.add_argument(
        "--label-filter",
        choices=["all", "vul", "nonvul"],
        default="all",
        help="Select matching samples from --start until --limit rows are collected.",
    )
    annotate_context_check.add_argument("--max-workers", type=int, default=None)
    annotate_context_check.add_argument("--shard-size", type=int, default=None)
    annotate_context_check.add_argument("--verbose", action="store_true")

    annotate_run = _add_parser(
        "run-batch",
        help="Run the sharded/resumable annotation batch workflow.",
    )
    _add_execution_options(annotate_run)
    annotate_run.add_argument("--run-root", default=str(DEFAULT_ANNOTATE_RUN_ROOT))
    annotate_run.add_argument("--run-id", default=None)
    annotate_run.add_argument("--limit", type=int, default=None)
    annotate_run_label = annotate_run.add_mutually_exclusive_group()
    annotate_run_label.add_argument(
        "--label-filter",
        choices=["all", "vul", "nonvul"],
        default="all",
        help="Select matching samples from --start before sharding.",
    )
    annotate_run_label.add_argument(
        "--only-vul",
        action="store_const",
        const="vul",
        dest="label_filter",
        help="Shortcut for --label-filter vul.",
    )
    annotate_run_label.add_argument(
        "--only-nonvul",
        action="store_const",
        const="nonvul",
        dest="label_filter",
        help="Shortcut for --label-filter nonvul.",
    )
    annotate_run.add_argument(
        "--shard-size",
        type=int,
        default=None,
        help="Override runtime.shard_size from the annotation config.",
    )
    annotate_run.add_argument("--max-shards", type=int, default=None)
    annotate_run.add_argument("--resume", action="store_true")
    annotate_run.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable terminal progress while keeping configured run logs.",
    )
    annotate_run.add_argument(
        "--no-run-log",
        action="store_true",
        help="Disable persistent text/status logs while keeping terminal progress.",
    )

    annotate_workflow = _add_parser(
        "run-debug",
        help="Run a small debug annotation batch with optional trace/export outputs.",
    )
    _add_execution_options(annotate_workflow)
    annotate_workflow.add_argument("--output-root", default=None)
    annotate_workflow.add_argument("--limit", type=int, default=2)
    annotate_workflow.add_argument(
        "--label-filter",
        choices=["all", "vul", "nonvul"],
        default="all",
        help="Select matching samples from --start until --limit rows are collected.",
    )
    annotate_workflow.add_argument(
        "--dataset-output",
        default=None,
        help=(
            "Optional HuggingFace dataset output path. The exported dataset removes "
            "top-level lines/cwe_id and writes code, fixed_code, and issues as a "
            "typed list of issue structs, together with annotation execution metadata."
        ),
    )
    annotate_workflow.add_argument(
        "--result-jsonl",
        default=None,
        help=(
            "Optional compact per-sample JSONL. Each line contains id, "
            "execution, decision, stop_node, and the ordered workflow outputs."
        ),
    )

    annotate_workflow_graph = _add_parser(
        "workflow-graph",
        help="Render the annotation LangGraph workflow PNG without running samples.",
    )
    annotate_workflow_graph.add_argument(
        "--annotate-config",
        default=None,
        help="Defaults to configs/annotate/pipeline.yaml.",
    )
    annotate_workflow_graph.add_argument("--dataset", default=None)
    annotate_workflow_graph.add_argument("--output-root", default=None)
    annotate_workflow_graph.add_argument(
        "--output",
        required=True,
        help="PNG output path for the xray-expanded annotation workflow graph.",
    )

    annotate_config_check = _add_parser(
        "check-config",
        help="Check annotation config, model profiles, API keys, and artifacts.",
    )
    annotate_config_check.add_argument(
        "--annotate-config",
        default=None,
        help="Defaults to configs/annotate/pipeline.yaml.",
    )
    annotate_config_check.add_argument("--dataset", default=None)
    annotate_config_check.add_argument("--output-root", default=None)
    annotate_config_check.add_argument("--require-api-keys", action="store_true")

    annotate_export_dataset = _add_parser(
        "export-dataset",
        help="Export a HuggingFace dataset from an annotation run directory.",
    )
    run_location = annotate_export_dataset.add_mutually_exclusive_group(required=True)
    run_location.add_argument("--run-dir", default=None)
    run_location.add_argument("--run-id", default=None)
    annotate_export_dataset.add_argument(
        "--run-root",
        default=str(DEFAULT_ANNOTATE_RUN_ROOT),
        help="Used with --run-id. Defaults to res/annotate_runs.",
    )
    annotate_export_dataset.add_argument("--output", required=True)
    annotate_export_dataset.add_argument(
        "--policy",
        choices=sorted(ANNOTATED_DATASET_EXPORT_POLICIES),
        default="accepted-only",
    )
    annotate_export_dataset.add_argument("--summary", default=None)
    annotate_export_dataset.add_argument(
        "--include-manual-quality-excluded",
        action="store_true",
        help=(
            "Diagnostic override: include IDs marked as manually excluded in a "
            "merged run. Disabled by default."
        ),
    )

    annotate_merge_runs = _add_parser(
        "merge-runs",
        help="Build an immutable canonical run by overlaying retry runs on a base run.",
    )
    annotate_merge_runs.add_argument("--base-run", required=True)
    annotate_merge_runs.add_argument(
        "--overlay-run",
        action="append",
        required=True,
        help="Retry run directory. Repeat to provide ordered overlays.",
    )
    annotate_merge_runs.add_argument("--output-run", required=True)
    annotate_merge_runs.add_argument(
        "--policy",
        choices=sorted(ANNOTATION_RUN_MERGE_POLICIES),
        default="error-recovery",
    )
    annotate_merge_runs.add_argument(
        "--manual-quality-table",
        default="manual_quality_filter/low_quality_samples.yaml",
    )
    annotate_merge_runs.add_argument("--allow-unrecovered-errors", action="store_true")
    annotate_merge_runs.add_argument("--dry-run", action="store_true")

    annotate_build_final = _add_parser(
        "build-final-datasets",
        help="Historical reproduction only: build frozen canonical_v1/release_v1 populations; use export-dataset for new runs.",
    )
    annotate_build_final.add_argument("--base-dataset", required=True)
    annotate_build_final.add_argument("--vul-round-1", required=True)
    annotate_build_final.add_argument("--vul-round-2", required=True)
    annotate_build_final.add_argument("--vul-recovery", required=True)
    annotate_build_final.add_argument("--nonvul-profiler", required=True)
    annotate_build_final.add_argument("--nonvul-verifier", required=True)
    annotate_build_final.add_argument(
        "--manual-quality-table",
        default="manual_quality_filter/low_quality_samples.yaml",
    )
    annotate_build_final.add_argument("--output-root", required=True)
    annotate_build_final.add_argument("--max-shard-size", default="128MB")

    cwe_index_build = _add_parser("cwe-index-build")
    cwe_index_build.add_argument("--xml", required=True)
    cwe_index_build.add_argument("--out", required=True)
    cwe_index_build.add_argument(
        "--config",
        required=True,
        help="CWE retrieval configuration.",
    )
    cwe_index_build.add_argument(
        "--models",
        default="configs/annotate/models.yaml",
        help="Unified model catalog.",
    )

    cwe_index_check = _add_parser("cwe-index-check")
    cwe_index_check.add_argument("--artifacts", required=True)

    cwe_traversal_build = _add_parser("cwe-traversal-build")
    cwe_traversal_build.add_argument("--xml", required=True)
    cwe_traversal_build.add_argument("--out", required=True)

    cwe_traversal_check = _add_parser("cwe-traversal-check")
    cwe_traversal_check.add_argument("--artifacts", required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_project_env()
    if args.command == "check-inputs":
        summary = run_annotate_context_check(
            annotate_config_path=Path(args.annotate_config) if args.annotate_config else None,
            dataset_path=Path(args.dataset) if args.dataset else None,
            output_root=Path(args.output_root) if args.output_root else None,
            start=args.start,
            limit=args.limit,
            label_filter=args.label_filter,
            max_workers=args.max_workers,
            shard_size=args.shard_size,
            progress_stream=_progress_stream(args.verbose),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary.get("ok", True) else 2

    if args.command == "run-batch":
        summary = run_annotate_run(
            annotate_config_path=Path(args.annotate_config) if args.annotate_config else None,
            dataset_path=Path(args.dataset) if args.dataset else None,
            run_root=Path(args.run_root),
            run_id=args.run_id,
            start=args.start,
            limit=args.limit,
            workflow_mode=args.workflow_mode,
            label_filter=args.label_filter,
            shard_size=args.shard_size,
            max_shards=args.max_shards,
            resume=args.resume,
            max_workers=args.max_workers,
            trace_output=Path(args.trace_output) if args.trace_output else None,
            agent_io_mode=args.agent_io_mode,
            debug_force_full_trace=args.debug_force_full_trace,
            progress_stream=sys.stderr,
            progress_enabled=(
                False if args.no_progress else True if args.verbose else None
            ),
            run_log_enabled=False if args.no_run_log else None,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary.get("ok", True) else 2

    if args.command == "run-debug":
        summary = run_annotate_workflow(
            annotate_config_path=Path(args.annotate_config) if args.annotate_config else None,
            dataset_path=Path(args.dataset) if args.dataset else None,
            output_root=Path(args.output_root) if args.output_root else None,
            start=args.start,
            limit=args.limit,
            workflow_mode=args.workflow_mode,
            label_filter=args.label_filter,
            max_workers=args.max_workers,
            trace_output=Path(args.trace_output) if args.trace_output else None,
            agent_io_mode=args.agent_io_mode,
            debug_force_full_trace=args.debug_force_full_trace,
            dataset_output=Path(args.dataset_output) if args.dataset_output else None,
            result_jsonl=Path(args.result_jsonl) if args.result_jsonl else None,
            progress_stream=_progress_stream(args.verbose),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary.get("ok", True) else 2

    if args.command == "workflow-graph":
        summary = render_annotate_workflow_graph(
            annotate_config_path=Path(args.annotate_config) if args.annotate_config else None,
            dataset_path=Path(args.dataset) if args.dataset else None,
            output_root=Path(args.output_root) if args.output_root else None,
            output_path=Path(args.output),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary.get("ok", True) else 2

    if args.command == "check-config":
        report = run_annotate_config_check(
            annotate_config_path=Path(args.annotate_config) if args.annotate_config else None,
            dataset_path=Path(args.dataset) if args.dataset else None,
            output_root=Path(args.output_root) if args.output_root else None,
            require_api_keys=args.require_api_keys,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 2

    if args.command == "export-dataset":
        run_dir = (
            Path(args.run_dir)
            if args.run_dir
            else Path(args.run_root) / str(args.run_id)
        )
        summary = run_annotate_export_dataset(
            run_dir=run_dir,
            output_path=Path(args.output),
            policy=args.policy,
            summary_path=Path(args.summary) if args.summary else None,
            include_manual_quality_excluded=args.include_manual_quality_excluded,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary.get("ok", True) else 2

    if args.command == "merge-runs":
        summary = run_annotate_merge_runs(
            base_run_dir=Path(args.base_run),
            overlay_run_dirs=[Path(value) for value in args.overlay_run],
            output_run_dir=Path(args.output_run),
            policy=args.policy,
            manual_quality_table=(
                Path(args.manual_quality_table) if args.manual_quality_table else None
            ),
            allow_unrecovered_errors=args.allow_unrecovered_errors,
            dry_run=args.dry_run,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary.get("ok", True) else 2

    if args.command == "build-final-datasets":
        summary = build_final_annotation_datasets(
            base_dataset_path=Path(args.base_dataset),
            round_1_dir=Path(args.vul_round_1),
            round_2_dir=Path(args.vul_round_2),
            recovery_dir=Path(args.vul_recovery),
            profiler_jsonl=Path(args.nonvul_profiler),
            verifier_jsonl=Path(args.nonvul_verifier),
            manual_quality_table=Path(args.manual_quality_table),
            output_root=Path(args.output_root),
            max_shard_size=args.max_shard_size,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary.get("ok", True) else 2

    if args.command == "cwe-index-build":
        summary = build_cwe_index(
            xml_path=Path(args.xml),
            output_dir=Path(args.out),
            config_path=Path(args.config),
            model_catalog_path=Path(args.models),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "cwe-index-check":
        summary = check_cwe_index(Path(args.artifacts))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "cwe-traversal-build":
        summary = build_traversal_artifacts(
            xml_path=Path(args.xml),
            output_dir=Path(args.out),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "cwe-traversal-check":
        summary = check_traversal_artifacts(Path(args.artifacts))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    raise ValueError(f"Unknown annotation command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
