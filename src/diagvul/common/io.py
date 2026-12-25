from __future__ import annotations

import json
import ctypes
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Iterable

from datasets import Dataset, load_dataset, load_from_disk

from .schema import FEATURES, REQUIRED_COLUMNS, VALID_SPLITS, normalize_label


def _install_no_replace(source: Path, destination: Path) -> None:
    """Install a complete artifact atomically on the supported Linux runtime."""
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if os.name != "posix" or renameat2 is None:
        raise RuntimeError("Atomic dataset publication requires Linux renameat2.")
    renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                          ctypes.c_char_p, ctypes.c_uint]
    renameat2.restype = ctypes.c_int
    if renameat2(-100, os.fsencode(source), -100, os.fsencode(destination), 1):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


def require_new_outputs(*paths: Path, input_paths: Iterable[Path] = ()) -> None:
    """Reject occupied, overlapping or input-contained artifact destinations."""
    resolved_outputs: list[Path] = []
    protected = [Path(path).resolve() for path in input_paths]
    for raw_path in paths:
        path = Path(raw_path)
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Dataset output already exists: {path}")
        resolved = path.resolve()
        for other in [*protected, *resolved_outputs]:
            if resolved == other or resolved.is_relative_to(other) or other.is_relative_to(resolved):
                raise ValueError(f"Artifact paths overlap: {path} and {other}")
        resolved_outputs.append(resolved)


def validate_sequential_id(row: dict, idx: int) -> None:
    row_id = row["id"]
    if type(row_id) is not int or row_id != idx:
        raise ValueError(f"Unexpected id at row {idx}: {row_id!r}")


def save_dataset(
    records: Iterable[dict],
    output_path: Path,
    *,
    summary_path: Path | None = None,
    reindex: bool = True,
) -> Dataset:
    """Publish records with stable lineage and new contiguous IDs when requested.

    Input records are never mutated. Dataset and summary are each staged and
    installed without replacement; re-running requires new artifact paths.
    """
    output_path = Path(output_path).absolute()
    summary_path = (Path(summary_path).absolute() if summary_path is not None
                    else output_path.parent / "hf_dataset_summary.json")
    require_new_outputs(output_path, summary_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_path.name}-", dir=output_path.parent) as temporary:
        work_dir = Path(temporary)
        tmp_path = work_dir / "records.jsonl"
        count = 0
        with tmp_path.open("w", encoding="utf-8") as handle:
            for idx, row in enumerate(records):
                if not reindex:
                    validate_sequential_id(row, idx)
                item = {**row, "id": idx, "label": normalize_label(row["label"])}
                handle.write(json.dumps(item, ensure_ascii=False))
                handle.write("\n")
                count += 1
        if count == 0:
            raise ValueError(f"No records were produced for {output_path}.")
        dataset = load_dataset("json", data_files=str(tmp_path), split="train",
                               features=FEATURES, cache_dir=str(work_dir / "cache"))
        if dataset.num_rows != count:
            raise ValueError(f"Loaded row count mismatch: {dataset.num_rows} != {count}")
        validate_dataset(dataset)
        staged_dataset = work_dir / "dataset"
        dataset.save_to_disk(str(staged_dataset))
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{summary_path.name}-", dir=summary_path.parent) as summary_temporary:
            staged_summary = Path(summary_temporary) / "summary.json"
            write_summary(dataset, staged_summary)
            require_new_outputs(output_path, summary_path)
            published = staged_dataset.stat()
            _install_no_replace(staged_dataset, output_path)
            try:
                _install_no_replace(staged_summary, summary_path)
            except BaseException:
                # Withdraw only the dataset this call installed. Never remove
                # another writer's summary or a replaced destination.
                current = output_path.lstat()
                if (current.st_dev, current.st_ino) != (published.st_dev, published.st_ino):
                    raise RuntimeError(f"Published dataset changed during rollback: {output_path}")
                _install_no_replace(output_path, staged_dataset)
                raise
    return load_from_disk(str(output_path))


def validate_dataset(dataset: Dataset) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in dataset.column_names]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    split_values = set(dataset.unique("split"))
    bad_splits = split_values - VALID_SPLITS
    if bad_splits:
        raise ValueError(f"Invalid split values: {sorted(bad_splits)}")

    empty_code_count = sum(1 for code in dataset["code"] if not isinstance(code, str) or not code.strip())
    if empty_code_count:
        raise ValueError(f"Found {empty_code_count} empty code records.")


def write_summary(dataset: Dataset, path: Path) -> dict:
    label_counts = Counter(bool(value) for value in dataset["label"])
    split_counts = Counter(str(value) for value in dataset["split"])
    is_annotation_dataset = {"info_vul", "info_nonvul"}.issubset(
        dataset.column_names
    )
    if is_annotation_dataset:
        cwe_missing = sum(
            1
            for label, info_vul in zip(
                dataset["label"], dataset["info_vul"], strict=True
            )
            if bool(label)
            and not any((item or {}).get("cwe_id") for item in info_vul or [])
        )
        line_missing = sum(
            1
            for label, info_vul, info_nonvul in zip(
                dataset["label"],
                dataset["info_vul"],
                dataset["info_nonvul"],
                strict=True,
            )
            if (
                bool(label)
                and not any(
                    (item or {}).get("primary_lines")
                    or (item or {}).get("supporting_lines")
                    for item in info_vul or []
                )
            )
            or (
                not bool(label)
                and not any(
                    (item or {}).get("operation_lines")
                    or (item or {}).get("protection_lines")
                    for item in info_nonvul or []
                )
            )
        )
    else:
        cwe_missing = sum(1 for value in dataset["cwe_id"] if not value)
        line_missing = sum(1 for value in dataset["lines"] if not value)
    if is_annotation_dataset:
        fixed_missing = sum(
            1
            for label, value in zip(
                dataset["label"], dataset["fixed_code"], strict=True
            )
            if bool(label) and not str(value).strip()
        )
    else:
        fixed_missing = sum(
            1 for value in dataset["fixed_code"] if not str(value).strip()
        )
    project_missing = sum(1 for value in dataset["project"] if not str(value).strip())
    missing = {
        "project": project_missing,
        "cwe_id": cwe_missing,
        "fixed_code": fixed_missing,
        "lines": line_missing,
    }
    if "description" in dataset.column_names:
        missing["description"] = sum(
            1 for value in dataset["description"] if not str(value).strip()
        )
    summary = {
        "rows": dataset.num_rows,
        "label": {"false": label_counts[False], "true": label_counts[True]},
        "split": dict(sorted(split_counts.items())),
        "missing": missing,
    }
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def load_hf_dataset(path: Path) -> Dataset:
    dataset = load_from_disk(str(path))
    if not isinstance(dataset, Dataset):
        raise ValueError(f"Expected one unsplit Dataset at {path}, got {type(dataset).__name__}.")
    return dataset
