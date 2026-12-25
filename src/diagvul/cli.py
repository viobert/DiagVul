from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from diagvul.clean import (
    DEFAULT_MAX_CODE_TOKENS,
    DEFAULT_MAX_FORMAT_BYTES,
    DEFAULT_MIN_CODE_TOKENS,
    DEFAULT_TOKENIZER,
    analyze_clean,
    apply_clean,
    default_clean_output_path,
    default_clean_work_dir,
    default_normalize_workers,
)
from diagvul.common.config import (
    load_config,
    resolve_default_config,
)
from diagvul.common.env import load_project_env
from diagvul.datasets.pipeline import (
    build_source,
    build_sources,
    merge_sources,
)
from diagvul.dedup.pipeline import (
    analyze_type2_dedup,
    analyze_type3_candidates,
    apply_hash_dedup,
    apply_parse_quality_filter,
    apply_type2_blind_same_label_dedup,
    apply_type2_dedup,
    apply_type3_same_label_dedup,
    build_syntax_index,
    default_hash_output_path,
    default_hash_summary_path,
    default_hash_work_dir,
    default_quality_output_path,
    default_quality_work_dir,
    default_syntax_work_dir,
    default_type2_output_path,
    default_type2_work_dir,
    default_type3_output_path,
    default_type3_work_dir,
    filter_syntax_index,
    score_type3_candidates,
)
from diagvul.manual_quality_filter import (
    apply_manual_quality_filter,
    draft_manual_quality_filter_sample,
)
from diagvul.manual_quality_filter.pipeline import (
    DEFAULT_DROPPED_RECORDS_PATH,
    DEFAULT_TABLE_PATH as DEFAULT_MANUAL_QUALITY_TABLE_PATH,
)
from diagvul.split import (
    build_release_splits,
    build_release_v2_dq_pairs_filtered,
    render_split_overview,
)
from diagvul.workflow.graph import run_dataset_build_workflow


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DiagVul data processing workflow",
        epilog="Annotation commands are listed under `diagvul annotate --help`.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Dataset config path. Defaults to configs/datasets/datasets.yaml.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_one = subparsers.add_parser("build-source")
    build_one.add_argument("--name", required=True)

    build_many = subparsers.add_parser("build-sources")
    build_many.add_argument("--names", nargs="*", default=None)

    merge = subparsers.add_parser("merge")
    merge.add_argument("--names", nargs="*", default=None)

    subparsers.add_parser("run-workflow")

    process = subparsers.add_parser("process", help="Process integrated public benchmarks through clean and Type-1/2/3 deduplication.")
    process.add_argument("--dataset", required=True, help="Integrated public HF Dataset before annotation (not fresh CVE candidates).")
    process.add_argument("--output-root", required=True, help="New directory for all outputs, lineage, reports and processing.json; never resumed or overwritten.")
    process.add_argument("--clang-format", default="clang-format")
    process.add_argument("--normalize-workers", type=int, default=1)
    process.add_argument("--max-bucket-size", type=int, default=500, help="Type-3 limit; skipped oversized buckets stop the run before removal.")
    process.add_argument("--max-candidate-pairs", type=int, default=1_000_000, help="Type-3 limit; reaching the cap stops the run before removal.")
    process.add_argument("--progress-every", type=int, default=100_000)

    clean_analyze = subparsers.add_parser("clean-analyze")
    clean_analyze.add_argument("--dataset", default=None)
    clean_analyze.add_argument("--work-dir", default=None)
    clean_analyze.add_argument("--summary", default=None)
    clean_analyze.add_argument("--report", default=None)
    clean_analyze.add_argument("--dropped-records", default=None)
    clean_analyze.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    clean_analyze.add_argument("--min-code-tokens", type=int, default=DEFAULT_MIN_CODE_TOKENS)
    clean_analyze.add_argument("--max-code-tokens", type=int, default=DEFAULT_MAX_CODE_TOKENS)
    clean_analyze.add_argument("--progress-every", type=int, default=100_000)

    clean_apply = subparsers.add_parser("clean-apply")
    clean_apply.add_argument("--dataset", default=None)
    clean_apply.add_argument("--work-dir", default=None)
    clean_apply.add_argument("--step2-1-output", default=None)
    clean_apply.add_argument("--step2-2-output", default=None)
    clean_apply.add_argument("--output", default=None)
    clean_apply.add_argument("--summary", default=None)
    clean_apply.add_argument("--report", default="docs/mainline/clean/clean_report.md")
    clean_apply.add_argument("--clang-format", default="clang-format")
    clean_apply.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    clean_apply.add_argument("--min-code-tokens", type=int, default=DEFAULT_MIN_CODE_TOKENS)
    clean_apply.add_argument("--max-code-tokens", type=int, default=DEFAULT_MAX_CODE_TOKENS)
    clean_apply.add_argument("--normalize-batch-size", type=int, default=1_000)
    clean_apply.add_argument("--normalize-workers", type=int, default=default_normalize_workers())
    clean_apply.add_argument("--max-format-bytes", type=int, default=DEFAULT_MAX_FORMAT_BYTES)
    clean_apply.add_argument("--reuse-step2-1", action="store_true")
    clean_apply.add_argument("--progress-every", type=int, default=100_000)
    clean_apply.add_argument("--verbose", action="store_true")

    hash_apply = subparsers.add_parser("hash-dedup-apply")
    hash_apply.add_argument("--dataset", default=None)
    hash_apply.add_argument("--output", default=None)
    hash_apply.add_argument("--work-dir", default=None)
    hash_apply.add_argument("--summary", default=None)
    hash_apply.add_argument("--progress-every", type=int, default=100_000)

    syntax_index = subparsers.add_parser("syntax-index")
    syntax_index.add_argument("--dataset", default=None)
    syntax_index.add_argument("--work-dir", default=None)
    syntax_index.add_argument("--report", default="docs/mainline/dedup/dedup_report.md")
    syntax_index.add_argument("--batch-size", type=int, default=10_000)
    syntax_index.add_argument("--parse-timeout-ms", type=int, default=2_000)
    syntax_index.add_argument("--max-code-bytes", type=int, default=2_000_000)
    syntax_index.add_argument("--checkpoint-every", type=int, default=1_000)
    syntax_index.add_argument("--progress-every", type=int, default=100_000)
    syntax_index.add_argument("--verbose", action="store_true")

    syntax_filter = subparsers.add_parser("syntax-filter")
    syntax_filter.add_argument("--source-syntax-dir", required=True)
    syntax_filter.add_argument("--dropped-records", required=True)
    syntax_filter.add_argument("--output-dir", required=True)
    syntax_filter.add_argument("--expected-rows", type=int, default=None)
    syntax_filter.add_argument("--batch-size", type=int, default=10_000)

    quality_filter = subparsers.add_parser("parse-quality-filter")
    quality_filter.add_argument("--dataset", default=None)
    quality_filter.add_argument("--syntax-dir", required=True)
    quality_filter.add_argument("--output", default=None)
    quality_filter.add_argument("--work-dir", default=None)
    quality_filter.add_argument("--summary", default=None)
    quality_filter.add_argument("--report", default="docs/mainline/dedup/dedup_report.md")
    quality_filter.add_argument(
        "--dry-run",
        action="store_true",
        help="Calculate parse quality drops without writing the output dataset.",
    )
    quality_filter.add_argument("--progress-every", type=int, default=100_000)
    quality_filter.add_argument("--verbose", action="store_true")

    type2_analyze = subparsers.add_parser("type2-dedup-analyze")
    type2_analyze.add_argument("--dataset", default=None)
    type2_analyze.add_argument("--syntax-dir", default=None)
    type2_analyze.add_argument("--work-dir", default=None)
    type2_analyze.add_argument("--report", default="docs/mainline/dedup/dedup_report.md")
    type2_analyze.add_argument("--max-audit-groups", type=int, default=200)
    type2_analyze.add_argument("--max-examples-per-group", type=int, default=10)
    type2_analyze.add_argument("--progress-every", type=int, default=100_000)
    type2_analyze.add_argument("--verbose", action="store_true")

    type2_apply = subparsers.add_parser("type2-dedup-apply")
    type2_apply.add_argument("--dataset", default=None)
    type2_apply.add_argument("--syntax-dir", default=None)
    type2_apply.add_argument("--output", default=None)
    type2_apply.add_argument("--work-dir", default=None)
    type2_apply.add_argument("--summary", default=None)
    type2_apply.add_argument(
        "--dry-run",
        action="store_true",
        help="Calculate Type-2 drops without writing the output dataset.",
    )
    type2_apply.add_argument("--progress-every", type=int, default=100_000)
    type2_apply.add_argument("--verbose", action="store_true")

    type2_blind_apply = subparsers.add_parser("type2-blind-same-label-apply")
    type2_blind_apply.add_argument("--dataset", default=None)
    type2_blind_apply.add_argument("--syntax-dir", default=None)
    type2_blind_apply.add_argument("--output", default=None)
    type2_blind_apply.add_argument("--work-dir", default=None)
    type2_blind_apply.add_argument("--summary", default=None)
    type2_blind_apply.add_argument("--report", default="docs/mainline/dedup/dedup_report.md")
    type2_blind_apply.add_argument(
        "--dry-run",
        action="store_true",
        help="Calculate Type-2 blind same-label drops without writing the output dataset.",
    )
    type2_blind_apply.add_argument("--progress-every", type=int, default=100_000)
    type2_blind_apply.add_argument("--verbose", action="store_true")

    type3_analyze = subparsers.add_parser("type3-dedup-analyze")
    type3_analyze.add_argument("--dataset", default=None)
    type3_analyze.add_argument("--syntax-dir", default=None)
    type3_analyze.add_argument("--work-dir", default=None)
    type3_analyze.add_argument("--report", default="docs/mainline/dedup/dedup_report.md")
    type3_analyze.add_argument("--shingle-size", type=int, default=5)
    type3_analyze.add_argument("--num-perm", type=int, default=128)
    type3_analyze.add_argument("--bands", type=int, default=32)
    type3_analyze.add_argument("--max-bucket-size", type=int, default=500)
    type3_analyze.add_argument("--max-candidate-pairs", type=int, default=1_000_000)
    type3_analyze.add_argument("--progress-every", type=int, default=100_000)
    type3_analyze.add_argument("--verbose", action="store_true")

    type3_score = subparsers.add_parser("type3-dedup-score")
    type3_score.add_argument("--work-dir", required=True)
    type3_score.add_argument("--report", default=None)
    type3_score.add_argument("--max-bucket-size", type=int, default=500)
    type3_score.add_argument("--max-candidate-pairs", type=int, default=1_000_000)
    type3_score.add_argument("--progress-every", type=int, default=100_000)
    type3_score.add_argument("--verbose", action="store_true")

    type3_apply = subparsers.add_parser("type3-dedup-apply")
    type3_apply.add_argument("--dataset", default=None)
    type3_apply.add_argument("--scored-pairs", required=True)
    type3_apply.add_argument("--output", default=None)
    type3_apply.add_argument("--work-dir", default=None)
    type3_apply.add_argument("--summary", default=None)
    type3_apply.add_argument("--report", default="docs/mainline/dedup/dedup_report.md")
    type3_apply.add_argument("--vul-threshold", type=float, default=0.95)
    type3_apply.add_argument("--nonvul-threshold", type=float, default=0.88)
    type3_apply.add_argument("--min-length-ratio", type=float, default=0.90)
    type3_apply.add_argument(
        "--dry-run",
        action="store_true",
        help="Calculate Type-3 same-label drops without writing the output dataset.",
    )
    type3_apply.add_argument("--progress-every", type=int, default=100_000)
    type3_apply.add_argument("--verbose", action="store_true")

    manual_quality_filter = subparsers.add_parser(
        "manual-quality-filter",
        help="Remove manually recorded low-quality samples from a HuggingFace dataset.",
    )
    manual_quality_filter.add_argument("--dataset", required=True)
    manual_quality_filter.add_argument(
        "--table",
        default=str(DEFAULT_MANUAL_QUALITY_TABLE_PATH),
        help="Manual low-quality sample YAML table.",
    )
    manual_quality_filter.add_argument("--output", required=True)
    manual_quality_filter.add_argument("--summary", default=None)
    manual_quality_filter.add_argument(
        "--dropped-records",
        default=str(DEFAULT_DROPPED_RECORDS_PATH),
    )
    manual_quality_filter.add_argument("--dry-run", action="store_true")

    manual_quality_draft = subparsers.add_parser(
        "manual-quality-filter-draft",
        help="Print a YAML entry for a dataset sample; note remains a human decision.",
    )
    manual_quality_draft.add_argument("--dataset", required=True)
    manual_quality_draft.add_argument("--sample-id", required=True)
    manual_quality_draft.add_argument("--decision", default="exclude")
    manual_quality_draft.add_argument("--decided-at", required=True)
    manual_quality_draft.add_argument("--note", required=True)

    split_release = subparsers.add_parser(
        "split-release",
        help="Build deterministic train/valid/test splits from an annotation Release.",
    )
    split_release.add_argument("--input", required=True)
    split_release.add_argument("--output", required=True)
    split_release.add_argument("--secvuleval-raw", required=True)
    split_release.add_argument("--crossvul-raw", required=True)
    split_release.add_argument("--type3-pairs", required=True)
    split_release.add_argument(
        "--lineage",
        action="append",
        required=True,
        help="Ordered dedup dropped-record JSONL. Repeat in pipeline order.",
    )
    split_release.add_argument("--seed", type=int, default=20260807)
    split_release.add_argument("--multi-eval-fraction", type=float, default=0.125)
    split_release.add_argument("--rare-project-threshold", type=int, default=20)
    split_release.add_argument("--max-shard-size", default="128MB")
    split_release.add_argument(
        "--overview-output",
        default=None,
        help="Optional post-split chart directory.",
    )

    split_release_v2 = subparsers.add_parser(
        "split-release-v2-filter-dq-pairs",
        help=(
            "Publish release_v2 without resplitting: remove formal D/Q records and "
            "their strict explicit paired non-vul endpoints."
        ),
    )
    split_release_v2.add_argument("--input", required=True)
    split_release_v2.add_argument("--output", required=True)
    split_release_v2.add_argument(
        "--audit-completion-manifest",
        required=True,
        help="Completed three-cohort manual-audit publication manifest.",
    )
    split_release_v2.add_argument("--secvuleval-raw", required=True)
    split_release_v2.add_argument("--crossvul-raw", required=True)
    split_release_v2.add_argument(
        "--dedup-lineage",
        action="append",
        required=True,
        help="Formal dedup lineage JSONL in release_v1 summary order; repeat per file.",
    )
    split_release_v2.add_argument(
        "--expected-input-dataset-sha256",
        required=True,
        help="Frozen SHA-256 tree fingerprint for the release_v1 input.",
    )
    split_release_v2.add_argument(
        "--expected-audit-dq-count",
        required=True,
        type=int,
        help="Frozen count of formal D/Q IDs.",
    )
    split_release_v2.add_argument(
        "--expected-audit-dq-ids-sha256",
        required=True,
        help="Frozen SHA-256 of sorted formal D/Q IDs.",
    )
    split_release_v2.add_argument(
        "--expected-paired-nonvul-count", required=True, type=int
    )
    split_release_v2.add_argument(
        "--expected-paired-nonvul-ids-sha256", required=True
    )
    split_release_v2.add_argument(
        "--expected-triggered-pair-record-count", required=True, type=int
    )
    split_release_v2.add_argument(
        "--expected-triggered-pair-records-sha256", required=True
    )
    split_release_v2.add_argument(
        "--expected-final-deleted-count", required=True, type=int
    )
    split_release_v2.add_argument(
        "--expected-final-deleted-ids-sha256", required=True
    )
    split_release_v2.add_argument("--max-shard-size", default="128MB")

    return parser


def _resolve_hash_dataset_path(value: str | None, config_final_output: Path) -> Path:
    return Path(value) if value else config_final_output


def _resolve_hash_dedup_dataset_path(value: str | None, config_final_output: Path) -> Path:
    return Path(value) if value else default_hash_output_path(config_final_output)


def _progress_stream(verbose: bool):
    return sys.stderr if verbose else None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_project_env()

    if args.command == "process":
        from diagvul.workflow.processing import run_processing

        summary = run_processing(dataset_path=Path(args.dataset), output_root=Path(args.output_root),
                                 clang_format_path=Path(args.clang_format), normalize_workers=args.normalize_workers,
                                 max_bucket_size=args.max_bucket_size, max_candidate_pairs=args.max_candidate_pairs,
                                 progress_every=args.progress_every)
        print(json.dumps({"status": summary["status"], "result": summary["result"],
                          "state": str(Path(summary["output_root"]) / "processing.json")}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "split-release":
        summary = build_release_splits(
            input_path=Path(args.input),
            output_path=Path(args.output),
            secvuleval_raw_path=Path(args.secvuleval_raw),
            crossvul_raw_path=Path(args.crossvul_raw),
            type3_pairs_path=Path(args.type3_pairs),
            lineage_paths=[Path(value) for value in args.lineage],
            seed=args.seed,
            multi_eval_fraction=args.multi_eval_fraction,
            rare_project_threshold=args.rare_project_threshold,
            max_shard_size=args.max_shard_size,
        )
        if args.overview_output:
            summary["overview"] = render_split_overview(
                summary_path=Path(args.output) / "summary.json",
                output_dir=Path(args.overview_output),
            )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary.get("validation", {}).get("round_trip") else 2

    if args.command == "split-release-v2-filter-dq-pairs":
        summary = build_release_v2_dq_pairs_filtered(
            input_path=Path(args.input),
            output_path=Path(args.output),
            audit_completion_manifest_path=Path(args.audit_completion_manifest),
            secvuleval_raw_path=Path(args.secvuleval_raw),
            crossvul_raw_path=Path(args.crossvul_raw),
            lineage_paths=[Path(path) for path in args.dedup_lineage],
            expected_input_dataset_sha256=args.expected_input_dataset_sha256,
            expected_audit_dq_count=args.expected_audit_dq_count,
            expected_audit_dq_ids_sha256=args.expected_audit_dq_ids_sha256,
            expected_paired_nonvul_count=args.expected_paired_nonvul_count,
            expected_paired_nonvul_ids_sha256=(
                args.expected_paired_nonvul_ids_sha256
            ),
            expected_triggered_pair_record_count=(
                args.expected_triggered_pair_record_count
            ),
            expected_triggered_pair_records_sha256=(
                args.expected_triggered_pair_records_sha256
            ),
            expected_final_deleted_count=args.expected_final_deleted_count,
            expected_final_deleted_ids_sha256=args.expected_final_deleted_ids_sha256,
            max_shard_size=args.max_shard_size,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary.get("validation", {}).get("round_trip") else 2

    if args.command == "manual-quality-filter":
        summary = apply_manual_quality_filter(
            dataset_path=Path(args.dataset),
            table_path=Path(args.table),
            output_path=Path(args.output),
            summary_path=Path(args.summary) if args.summary else None,
            dropped_records_path=Path(args.dropped_records),
            dry_run=args.dry_run,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "manual-quality-filter-draft":
        print(
            draft_manual_quality_filter_sample(
                dataset_path=Path(args.dataset),
                sample_id=args.sample_id,
                decision=args.decision,
                decided_at=args.decided_at,
                note=args.note,
            ),
            end="",
        )
        return 0

    config_path = Path(args.config) if args.config else resolve_default_config()
    config = load_config(config_path)

    if args.command == "build-source":
        dataset = build_source(config, args.name)
        print(json.dumps({"rows": dataset.num_rows, "output": str(config.datasets[args.name].output_path)}))
        return 0

    if args.command == "build-sources":
        outputs = build_sources(config, args.names)
        print(json.dumps({name: dataset.num_rows for name, dataset in outputs.items()}, ensure_ascii=False))
        return 0

    if args.command == "merge":
        dataset = merge_sources(config, args.names)
        print(json.dumps({"rows": dataset.num_rows, "output": str(config.final_output)}))
        return 0

    if args.command == "run-workflow":
        state = run_dataset_build_workflow(config)
        print(json.dumps({"built_sources": state.built_sources, "merged": state.merged}, ensure_ascii=False))
        return 0

    if args.command == "clean-analyze":
        dataset_path = _resolve_hash_dataset_path(args.dataset, config.final_output)
        work_dir = Path(args.work_dir) if args.work_dir else default_clean_work_dir(dataset_path)
        summary_path = Path(args.summary) if args.summary else work_dir / "clean_summary.json"
        report_path = Path(args.report) if args.report else work_dir / "clean_report.md"
        dropped_records_path = (
            Path(args.dropped_records)
            if args.dropped_records
            else work_dir / "clean_dropped_records.jsonl"
        )
        summary = analyze_clean(
            dataset_path=dataset_path,
            summary_path=summary_path,
            report_path=report_path,
            dropped_records_path=dropped_records_path,
            tokenizer_name=args.tokenizer,
            min_code_tokens=args.min_code_tokens,
            max_code_tokens=args.max_code_tokens,
            progress_every=args.progress_every,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "clean-apply":
        dataset_path = _resolve_hash_dataset_path(args.dataset, config.final_output)
        output_path = Path(args.output) if args.output else default_clean_output_path(dataset_path)
        work_dir = Path(args.work_dir) if args.work_dir else default_clean_work_dir(dataset_path)
        summary_path = Path(args.summary) if args.summary else None
        report_path = Path(args.report)
        summary = apply_clean(
            dataset_path=dataset_path,
            work_dir=work_dir,
            step2_1_output_path=Path(args.step2_1_output) if args.step2_1_output else None,
            step2_2_output_path=Path(args.step2_2_output) if args.step2_2_output else None,
            output_path=output_path,
            summary_path=summary_path,
            report_path=report_path,
            clang_format_path=Path(args.clang_format),
            tokenizer_name=args.tokenizer,
            min_code_tokens=args.min_code_tokens,
            max_code_tokens=args.max_code_tokens,
            normalize_batch_size=args.normalize_batch_size,
            normalize_workers=args.normalize_workers,
            max_format_bytes=args.max_format_bytes,
            reuse_step2_1=args.reuse_step2_1,
            progress_every=args.progress_every,
            progress_stream=_progress_stream(args.verbose),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "hash-dedup-apply":
        dataset_path = _resolve_hash_dataset_path(args.dataset, config.final_output)
        output_path = Path(args.output) if args.output else default_hash_output_path(dataset_path)
        work_dir = Path(args.work_dir) if args.work_dir else default_hash_work_dir(dataset_path)
        summary_path = Path(args.summary) if args.summary else default_hash_summary_path(output_path)
        summary = apply_hash_dedup(
            dataset_path=dataset_path,
            output_path=output_path,
            work_dir=work_dir,
            summary_path=summary_path,
            progress_every=args.progress_every,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "syntax-index":
        dataset_path = _resolve_hash_dedup_dataset_path(args.dataset, config.final_output)
        work_dir = Path(args.work_dir) if args.work_dir else default_syntax_work_dir(dataset_path)
        summary = build_syntax_index(
            dataset_path=dataset_path,
            work_dir=work_dir,
            report_path=Path(args.report),
            batch_size=args.batch_size,
            parse_timeout_ms=args.parse_timeout_ms,
            max_code_bytes=args.max_code_bytes,
            checkpoint_every=args.checkpoint_every,
            progress_every=args.progress_every,
            progress_stream=_progress_stream(args.verbose),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "syntax-filter":
        summary = filter_syntax_index(
            source_syntax_dir=Path(args.source_syntax_dir),
            dropped_records_path=Path(args.dropped_records),
            output_dir=Path(args.output_dir),
            expected_rows=args.expected_rows,
            batch_size=args.batch_size,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "parse-quality-filter":
        dataset_path = _resolve_hash_dedup_dataset_path(args.dataset, config.final_output)
        output_path = (
            Path(args.output) if args.output else default_quality_output_path(dataset_path)
        )
        work_dir = Path(args.work_dir) if args.work_dir else default_quality_work_dir(dataset_path)
        summary = apply_parse_quality_filter(
            dataset_path=dataset_path,
            syntax_dir=Path(args.syntax_dir),
            output_path=output_path,
            work_dir=work_dir,
            summary_path=Path(args.summary) if args.summary else None,
            report_path=Path(args.report) if args.report else None,
            dry_run=args.dry_run,
            progress_every=args.progress_every,
            progress_stream=_progress_stream(args.verbose),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "type2-dedup-analyze":
        dataset_path = _resolve_hash_dedup_dataset_path(args.dataset, config.final_output)
        syntax_dir = Path(args.syntax_dir) if args.syntax_dir else default_syntax_work_dir(dataset_path)
        work_dir = Path(args.work_dir) if args.work_dir else default_type2_work_dir(dataset_path)
        summary = analyze_type2_dedup(
            dataset_path=dataset_path,
            syntax_dir=syntax_dir,
            work_dir=work_dir,
            report_path=Path(args.report),
            max_audit_groups=args.max_audit_groups,
            max_examples_per_group=args.max_examples_per_group,
            progress_every=args.progress_every,
            progress_stream=_progress_stream(args.verbose),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "type2-dedup-apply":
        dataset_path = _resolve_hash_dedup_dataset_path(args.dataset, config.final_output)
        syntax_dir = Path(args.syntax_dir) if args.syntax_dir else default_syntax_work_dir(dataset_path)
        output_path = Path(args.output) if args.output else default_type2_output_path(dataset_path)
        work_dir = Path(args.work_dir) if args.work_dir else default_type2_work_dir(dataset_path)
        summary = apply_type2_dedup(
            dataset_path=dataset_path,
            syntax_dir=syntax_dir,
            output_path=output_path,
            work_dir=work_dir,
            summary_path=Path(args.summary) if args.summary else None,
            dry_run=args.dry_run,
            progress_every=args.progress_every,
            progress_stream=_progress_stream(args.verbose),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "type2-blind-same-label-apply":
        dataset_path = _resolve_hash_dedup_dataset_path(args.dataset, config.final_output)
        syntax_dir = Path(args.syntax_dir) if args.syntax_dir else default_syntax_work_dir(dataset_path)
        output_path = Path(args.output) if args.output else default_type2_output_path(dataset_path)
        work_dir = Path(args.work_dir) if args.work_dir else default_type2_work_dir(dataset_path)
        summary = apply_type2_blind_same_label_dedup(
            dataset_path=dataset_path,
            syntax_dir=syntax_dir,
            output_path=output_path,
            work_dir=work_dir,
            summary_path=Path(args.summary) if args.summary else None,
            report_path=Path(args.report) if args.report else None,
            dry_run=args.dry_run,
            progress_every=args.progress_every,
            progress_stream=_progress_stream(args.verbose),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "type3-dedup-analyze":
        dataset_path = _resolve_hash_dedup_dataset_path(args.dataset, config.final_output)
        syntax_dir = Path(args.syntax_dir) if args.syntax_dir else default_syntax_work_dir(dataset_path)
        work_dir = Path(args.work_dir) if args.work_dir else default_type3_work_dir(dataset_path)
        summary = analyze_type3_candidates(
            dataset_path=dataset_path,
            syntax_dir=syntax_dir,
            work_dir=work_dir,
            report_path=Path(args.report),
            shingle_size=args.shingle_size,
            num_perm=args.num_perm,
            bands=args.bands,
            max_bucket_size=args.max_bucket_size,
            max_candidate_pairs=args.max_candidate_pairs,
            progress_every=args.progress_every,
            progress_stream=_progress_stream(args.verbose),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "type3-dedup-score":
        summary = score_type3_candidates(
            work_dir=Path(args.work_dir),
            report_path=Path(args.report) if args.report else None,
            max_bucket_size=args.max_bucket_size,
            max_candidate_pairs=args.max_candidate_pairs,
            progress_every=args.progress_every,
            progress_stream=_progress_stream(args.verbose),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "type3-dedup-apply":
        dataset_path = _resolve_hash_dedup_dataset_path(args.dataset, config.final_output)
        output_path = Path(args.output) if args.output else default_type3_output_path(dataset_path)
        work_dir = Path(args.work_dir) if args.work_dir else default_type3_work_dir(dataset_path)
        summary = apply_type3_same_label_dedup(
            dataset_path=dataset_path,
            scored_pairs_path=Path(args.scored_pairs),
            output_path=output_path,
            work_dir=work_dir,
            summary_path=Path(args.summary) if args.summary else None,
            report_path=Path(args.report) if args.report else None,
            vul_threshold=args.vul_threshold,
            nonvul_threshold=args.nonvul_threshold,
            min_length_ratio=args.min_length_ratio,
            dry_run=args.dry_run,
            progress_every=args.progress_every,
            progress_stream=_progress_stream(args.verbose),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
