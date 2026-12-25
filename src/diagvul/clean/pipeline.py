from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, TextIO

from diagvul.clean.base import _read_json, _write_json, bad_code_reuse_contract
from diagvul.common.io import require_new_outputs
from diagvul.clean.defaults import (
    DEFAULT_MAX_CODE_TOKENS,
    DEFAULT_MAX_FORMAT_BYTES,
    DEFAULT_MIN_CODE_TOKENS,
    DEFAULT_TOKENIZER,
)
from diagvul.clean.paths import (
    default_clean_output_path,
    default_clean_summary_path,
    default_final_clean_output_path,
    default_clean_work_dir,
    default_normalize_workers,
    default_step2_1_output_path,
    default_step2_2_output_path,
)
from diagvul.clean.reports import write_clean_report
from diagvul.clean.steps.bad_code import run_step2_1_bad_code
from diagvul.clean.steps.normalize import run_step2_2_normalize
from diagvul.clean.steps.token_filter import run_step2_3_token_filter


def apply_clean_pipeline(
    *,
    dataset_path: Path,
    work_dir: Path | None = None,
    step2_1_output_path: Path | None = None,
    step2_2_output_path: Path | None = None,
    output_path: Path | None = None,
    summary_path: Path | None = None,
    report_path: Path = Path("docs/mainline/clean/clean_report.md"),
    clang_format_path: Path = Path("clang-format"),
    tokenizer_name: str = DEFAULT_TOKENIZER,
    min_code_tokens: int = DEFAULT_MIN_CODE_TOKENS,
    max_code_tokens: int = DEFAULT_MAX_CODE_TOKENS,
    normalize_batch_size: int = 1_000,
    normalize_workers: int | None = None,
    max_format_bytes: int = DEFAULT_MAX_FORMAT_BYTES,
    reuse_step2_1: bool = False,
    progress_every: int = 100_000,
    progress_stream: TextIO | None = sys.stderr,
) -> dict[str, Any]:
    dataset_path = Path(dataset_path)
    work_dir = Path(work_dir) if work_dir else default_clean_work_dir(dataset_path)
    step2_1_output_path = Path(step2_1_output_path) if step2_1_output_path else default_step2_1_output_path(dataset_path)
    step2_2_output_path = Path(step2_2_output_path) if step2_2_output_path else default_step2_2_output_path(dataset_path)
    output_path = Path(output_path) if output_path else default_clean_output_path(dataset_path)
    summary_path = Path(summary_path) if summary_path else work_dir / "clean_pipeline_summary.json"
    normalize_workers = normalize_workers if normalize_workers is not None else default_normalize_workers()

    for path in [step2_1_output_path, step2_2_output_path, output_path]:
        if path.resolve() == dataset_path.resolve():
            raise ValueError(f"Output path must differ from input dataset path: {path}")

    stage_outputs = [step2_2_output_path, output_path]
    if not reuse_step2_1:
        stage_outputs.insert(0, step2_1_output_path)
    protected = [dataset_path, *([step2_1_output_path] if reuse_step2_1 else [])]
    artifacts = [path for stage in stage_outputs
                 for path in (stage, stage.parent / f"{stage.name}_summary.json")]
    steps = (["2_1_bad_code"] if not reuse_step2_1 else []) + ["2_2_normalize", "2_3_token_filter"]
    if reuse_step2_1:
        protected.append(work_dir / "2_1_bad_code")
    require_new_outputs(*artifacts, summary_path, *(work_dir / step for step in steps),
                        input_paths=protected)

    if reuse_step2_1:
        step2_1_summary_path = work_dir / "2_1_bad_code" / "summary.json"
        step2_1 = _read_json(step2_1_summary_path)
        if Path(step2_1["input_dataset"]).resolve() != dataset_path.resolve():
            raise ValueError(f"Step 2.1 summary input mismatch: {step2_1_summary_path}")
        if Path(step2_1["output_dataset"]).resolve() != step2_1_output_path.resolve():
            raise ValueError(f"Step 2.1 summary output mismatch: {step2_1_summary_path}")
        if not step2_1_output_path.exists():
            raise FileNotFoundError(step2_1_output_path)
        contract = step2_1.get("reuse_contract")
        if contract is None or contract != bad_code_reuse_contract(dataset_path, step2_1_output_path):
            raise ValueError("Step 2.1 reuse contract is missing or changed; use a fresh work directory and outputs.")
    else:
        step2_1 = run_step2_1_bad_code(
            dataset_path=dataset_path,
            output_path=step2_1_output_path,
            work_dir=work_dir / "2_1_bad_code",
            progress_every=progress_every,
            progress_stream=progress_stream,
        )
    step2_2 = run_step2_2_normalize(
        dataset_path=step2_1_output_path,
        output_path=step2_2_output_path,
        work_dir=work_dir / "2_2_normalize",
        clang_format_path=clang_format_path,
        batch_size=normalize_batch_size,
        workers=normalize_workers,
        max_format_bytes=max_format_bytes,
        progress_every=progress_every,
        progress_stream=progress_stream,
    )
    step2_3 = run_step2_3_token_filter(
        dataset_path=step2_2_output_path,
        output_path=output_path,
        work_dir=work_dir / "2_3_token_filter",
        tokenizer_name=tokenizer_name,
        min_code_tokens=min_code_tokens,
        max_code_tokens=max_code_tokens,
        progress_every=progress_every,
        progress_stream=progress_stream,
    )

    summary = {
        "step": "clean",
        "input_dataset": str(dataset_path),
        "output_dataset": str(output_path),
        "summary": str(summary_path),
        "report": str(report_path),
        "work_dir": str(work_dir),
        "step2_1": step2_1,
        "step2_2": step2_2,
        "step2_3": step2_3,
    }
    _write_json(summary_path, summary)
    write_clean_report(report_path=report_path, step2_1=step2_1, step2_2=step2_2, step2_3=step2_3)
    return summary
