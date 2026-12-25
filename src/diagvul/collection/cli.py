"""Command-line interface for the standalone CVE data collector."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Sequence

from .acquire import run_acquisition
from .acquire_config import load_acquire_config
from .acquisition_migration import migrate_acquisition_v4_to_v5
from .schema import FunctionPair
from .storage import read_jsonl


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="diagvul collect")
    subparsers = parser.add_subparsers(dest="command", required=True)


    acquire = subparsers.add_parser(
        "acquire",
        description=(
            "Acquire immutable raw CVE, NVD, commit, patch, and C/C++ source "
            "evidence without extracting or annotating functions."
        ),
    )
    acquire.add_argument("--config", type=Path, required=True)
    acquire.add_argument("--run-id", required=True)
    acquire.add_argument("--data-root", type=Path)
    acquire.add_argument("--resume", action="store_true")
    acquire.add_argument("--refresh-cvelist", action="store_true")
    acquire.add_argument(
        "--max-git-tasks",
        type=int,
        help="Limit Git tasks for a pilot run; omitted means the full index.",
    )
    acquire.add_argument(
        "--max-nvd-batches",
        type=int,
        help="Limit NVD batches for a pilot run; omitted means all batches.",
    )


    build_candidates = subparsers.add_parser(
        "build-candidates",
        description=(
            "Build scoped vul/nonvul annotation candidates from one immutable "
            "logical acquisition rollup."
        ),
    )
    build_candidates.add_argument("--config", type=Path, required=True)
    build_candidates.add_argument("--run-id", required=True)
    build_candidates.add_argument("--data-root", type=Path)
    build_candidates.add_argument("--resume", action="store_true")
    build_candidates.add_argument(
        "--max-items",
        type=int,
        help="Limit source-file work items for a deterministic canary run.",
    )

    migrate = subparsers.add_parser(
        "migrate-acquire-v4-v5",
        description=(
            "Explicitly migrate a fenced raw-acquisition run from pipeline v4 "
            "to v5 with immutable state pre/post images."
        ),
    )
    migrate.add_argument("--config", type=Path, required=True)
    migrate.add_argument("--run-id", required=True)
    migrate.add_argument("--data-root", type=Path)
    migrate.add_argument("--expected-state-count", type=int, required=True)

    validate = subparsers.add_parser(
        "validate", description="Validate a produced ten-field JSONL file."
    )
    validate.add_argument("path", type=Path)
    validate.add_argument("--expected-rows", type=int)
    # Each command owns its parser; listing it here keeps the main help concise
    # without importing the audit/extraction stack for acquisition commands.
    subparsers.add_parser("rollup", help="Merge terminal acquisitions into one frozen view.")
    subparsers.add_parser("audit-acquisition", help="Audit raw acquisition evidence offline.")
    subparsers.add_parser("audit-candidates", help="Audit completed annotation candidates.")
    subparsers.add_parser("review", help="Build or validate a candidate human-review queue.")
    return parser


def _progress(message: str) -> None:
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"[{timestamp}] {message}", file=sys.stderr, flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "rollup":
        from .acquisition_rollup import main as rollup_main

        return rollup_main(argv[1:])
    if argv and argv[0] == "audit-acquisition":
        from .acquisition_audit import main as acquisition_audit_main

        return acquisition_audit_main(argv[1:])
    if argv and argv[0] == "audit-candidates":
        from .candidate_build.audit import main as candidate_audit_main

        return candidate_audit_main(argv[1:])
    if argv and argv[0] == "review":
        from .candidate_build.human_review import main as review_main

        return review_main(argv[1:])
    args = _parser().parse_args(argv)
    try:

        if args.command == "acquire":
            overrides = {}
            if args.data_root is not None:
                overrides["data_root"] = str(args.data_root.resolve())
            config = load_acquire_config(args.config, overrides=overrides)
            summary = run_acquisition(
                config,
                run_id=args.run_id,
                resume=args.resume,
                refresh_cvelist=args.refresh_cvelist,
                max_git_tasks=args.max_git_tasks,
                max_nvd_batches=args.max_nvd_batches,
                progress=_progress,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 3 if summary.get("status") == "incomplete_retryable" else 0


        if args.command == "build-candidates":
            from diagvul.common.env import load_project_env

            from .candidate_build import (
                load_candidate_build_config,
                run_candidate_build,
            )

            load_project_env()
            overrides = {}
            if args.data_root is not None:
                overrides["data_root"] = str(args.data_root.resolve())
            config = load_candidate_build_config(args.config, overrides=overrides)
            summary = run_candidate_build(
                config,
                run_id=args.run_id,
                resume=args.resume,
                max_items=args.max_items,
                progress=_progress,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 3 if summary.get("status") == "incomplete_retryable" else 0

        if args.command == "migrate-acquire-v4-v5":
            overrides = {}
            if args.data_root is not None:
                overrides["data_root"] = str(args.data_root.resolve())
            config = load_acquire_config(args.config, overrides=overrides)
            summary = migrate_acquisition_v4_to_v5(
                config,
                run_id=args.run_id,
                expected_state_count=args.expected_state_count,
                progress=_progress,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0

        rows = read_jsonl(args.path)
        pairs = [FunctionPair.from_mapping(row, final=True) for row in rows]
        if args.expected_rows is not None and len(pairs) != args.expected_rows:
            raise ValueError(
                f"Expected {args.expected_rows} rows, found {len(pairs)} in {args.path}."
            )
        source_ids = [pair.source_id for pair in pairs]
        if len(set(source_ids)) != len(source_ids):
            raise ValueError("JSONL contains duplicate source_id values.")
        print(json.dumps({"status": "valid", "rows": len(pairs)}, indent=2))
        return 0
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
