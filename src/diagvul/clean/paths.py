from __future__ import annotations

import os
from pathlib import Path

STEP2_1_NAME = "hf_dataset_clean_step2_1_bad_removed"
STEP2_2_NAME = "hf_dataset_clean_step2_2_normalized"
FINAL_CLEAN_NAME = "hf_dataset_clean"


def default_clean_work_dir(dataset_path: Path) -> Path:
    return Path(dataset_path).parent / "clean"


def default_clean_output_path(dataset_path: Path) -> Path:
    return Path(dataset_path).parent / FINAL_CLEAN_NAME


def default_clean_summary_path(output_path: Path) -> Path:
    return Path(output_path).parent / f"{Path(output_path).name}_summary.json"


def default_step2_1_output_path(dataset_path: Path) -> Path:
    return Path(dataset_path).parent / STEP2_1_NAME


def default_step2_2_output_path(dataset_path: Path) -> Path:
    return Path(dataset_path).parent / STEP2_2_NAME


def default_final_clean_output_path(dataset_path: Path) -> Path:
    return default_clean_output_path(dataset_path)


def default_final_summary_path(output_path: Path) -> Path:
    return default_clean_summary_path(output_path)


def default_normalize_workers() -> int:
    return max(1, min(4, os.cpu_count() or 1))
