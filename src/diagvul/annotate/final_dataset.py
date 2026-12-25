"""Assemble the nine DiagVul annotation partitions for the first processing stage.

The expected populations and reviewed variant IDs below belong to that release.
Use ``annotate.runs.exports`` for general per-run exports; this recipe must not
silently adapt its acceptance counts to another dataset.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterator

from datasets import Dataset, DatasetDict, Features, List, Value, load_from_disk

from diagvul.annotate.runs.exports import (
    DATASET_BASE_COLUMNS,
    info_nonvul_feature,
    info_vul_feature,
    normalize_annotated_dataset_record,
)
from diagvul.manual_quality_filter.registry import load_low_quality_samples


FINAL_DATASET_SCHEMA_VERSION = "diagvul.annotation_final_dataset.v1"
PUBLIC_COLUMNS = (*DATASET_BASE_COLUMNS, "info_vul", "info_nonvul")
MAX_PHYSICAL_SHARD_BYTES = 256 * 1024 * 1024

CANONICAL_SPLIT_COUNTS = {
    "vul_accepted": 14_485,
    "vul_rejected": 27_028,
    "vul_review": 801,
    "vul_excluded": 931,
    "vul_manual_excluded": 3,
    "nonvul_both_passed": 124_700,
    "nonvul_profiler_only": 40_421,
    "nonvul_verifier_only": 88_133,
    "nonvul_neither": 150_645,
}

RELEASE_SPLIT_COUNTS = {
    "vul": 14_485,
    "nonvul": 124_700,
}

VUL_ANNOTATION_VARIANT_IDS = (
    129_903,
    136_487,
    139_735,
    242_378,
    293_366,
    434_031,
)

CANONICAL_FEATURES = Features(
    {
        "id": Value("int64"),
        "source_id": Value("string"),
        "split": Value("string"),
        "project": Value("string"),
        "code": Value("string"),
        "fixed_code": Value("string"),
        "label": Value("bool"),
        "info_vul": info_vul_feature(),
        "info_nonvul": info_nonvul_feature(),
        "annotation_status": Value("string"),
        "annotation_source": Value("string"),
        "exclude_reason": Value("string"),
        "profiler_decision": Value("string"),
        "profiler_confidence": Value("string"),
        "profiler_risk_surface": Value("string"),
        "profiler_reason": Value("string"),
        "profiler_model": Value("string"),
        "verifier_decision": Value("string"),
        "verifier_quality": Value("string"),
        "verifier_risk_surface": Value("string"),
        "verifier_operation_lines": List(Value("int32")),
        "verifier_protection_lines": List(Value("int32")),
        "verifier_danger_point": Value("string"),
        "verifier_safety_basis": Value("string"),
        "verifier_reason": Value("string"),
        "verifier_model": Value("string"),
    }
)


def _read_jsonl_index(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    indexed: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            sample_id = str(record.get("id"))
            if not sample_id or sample_id == "None":
                raise ValueError(f"{path}:{line_number} has no id.")
            if sample_id in indexed:
                raise ValueError(f"{path} contains duplicate id={sample_id!r}.")
            indexed[sample_id] = record
    return indexed


def _run_records(
    run_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    results = _read_jsonl_index(run_dir / "all_results.jsonl")
    dataset_records = _read_jsonl_index(run_dir / "dataset_records.jsonl")
    if set(results) != set(dataset_records):
        raise ValueError(
            f"{run_dir} result/dataset id mismatch: "
            f"results={len(results)}, dataset_records={len(dataset_records)}."
        )
    return results, dataset_records


def _vul_status(result: dict[str, Any]) -> tuple[str, str]:
    execution = str(result.get("execution") or "")
    decision = str(result.get("decision") or "")
    if execution == "error":
        return "vul_excluded", "execution_error"
    if execution != "completed":
        raise ValueError(f"Unsupported vulnerability execution={execution!r}.")
    mapping = {
        "accepted": ("vul_accepted", ""),
        "rejected": ("vul_rejected", ""),
        "review": ("vul_review", ""),
        "excluded": ("vul_excluded", "workflow_excluded"),
    }
    if decision not in mapping:
        raise ValueError(f"Unsupported vulnerability decision={decision!r}.")
    return mapping[decision]


def classify_nonvul_group(
    profiler: dict[str, Any], verifier: dict[str, Any]
) -> tuple[str, bool, bool]:
    profiler_passed = (
        profiler.get("decision") == "non_vul"
        and profiler.get("risk_surface") != "none"
    )
    verifier_passed = (
        verifier.get("decision") == "non_vul"
        and verifier.get("quality") in {"high", "medium"}
    )
    if profiler_passed and verifier_passed:
        return "nonvul_both_passed", True, True
    if profiler_passed:
        return "nonvul_profiler_only", True, False
    if verifier_passed:
        return "nonvul_verifier_only", False, True
    return "nonvul_neither", False, False


def _empty_offline_fields() -> dict[str, Any]:
    return {
        "profiler_decision": "",
        "profiler_confidence": "",
        "profiler_risk_surface": "",
        "profiler_reason": "",
        "profiler_model": "",
        "verifier_decision": "",
        "verifier_quality": "",
        "verifier_risk_surface": "",
        "verifier_operation_lines": [],
        "verifier_protection_lines": [],
        "verifier_danger_point": "",
        "verifier_safety_basis": "",
        "verifier_reason": "",
        "verifier_model": "",
    }


def _public_source_record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "source_id": str(row["source_id"]),
        "split": str(row["split"]),
        "project": str(row["project"]),
        "code": str(row["code"]),
        "fixed_code": "",
        "label": bool(row["label"]),
        "info_vul": [],
        "info_nonvul": [],
    }


def _load_final_vul(
    *, round_1_dir: Path, round_2_dir: Path, recovery_dir: Path
) -> dict[str, tuple[dict[str, Any], dict[str, Any], str]]:
    selected: dict[str, tuple[dict[str, Any], dict[str, Any], str]] = {}
    base_error_ids: set[str] = set()
    for run_dir in (round_1_dir, round_2_dir):
        results, records = _run_records(run_dir)
        overlap = set(selected) & set(results)
        if overlap:
            raise ValueError(
                f"Formal vulnerability rounds overlap on {len(overlap)} ids."
            )
        for sample_id, result in results.items():
            normalized = normalize_annotated_dataset_record(records[sample_id])
            selected[sample_id] = (result, normalized, run_dir.name)
            if result.get("execution") == "error":
                base_error_ids.add(sample_id)
    if len(selected) != 43_245:
        raise ValueError(f"Expected 43,245 formal vul ids, found {len(selected)}.")
    if len(base_error_ids) != 2_290:
        raise ValueError(f"Expected 2,290 base errors, found {len(base_error_ids)}.")

    recovery_results, recovery_records = _run_records(recovery_dir)
    extra_ids = set(recovery_results) - base_error_ids
    if extra_ids:
        raise ValueError(
            f"Recovery contains {len(extra_ids)} ids that were not base errors."
        )
    for sample_id, result in recovery_results.items():
        base_record = selected[sample_id][1]
        recovery_record = normalize_annotated_dataset_record(
            recovery_records[sample_id]
        )
        # `code` is deliberately not an identity field: Graph2 may export its
        # authoritative annotation variant instead of the original input code.
        for field in ("id", "source_id", "split", "project", "label"):
            if str(base_record[field]) != str(recovery_record[field]):
                raise ValueError(
                    f"Recovery identity mismatch for id={sample_id}, field={field}."
                )
        if result.get("execution") == "completed":
            selected[sample_id] = (result, recovery_record, recovery_dir.name)

    status_counts = Counter(_vul_status(item[0])[0] for item in selected.values())
    expected = {
        "vul_accepted": 14_485,
        "vul_rejected": 27_028,
        "vul_review": 801,
        "vul_excluded": 931,
    }
    if dict(status_counts) != expected:
        raise ValueError(
            f"Final vulnerability counts differ from v1 contract: {dict(status_counts)}."
        )
    execution_errors = sum(
        result.get("execution") == "error" for result, _, _ in selected.values()
    )
    if execution_errors != 49:
        raise ValueError(f"Expected 49 residual execution errors, found {execution_errors}.")
    return selected


def _validate_offline_record(
    *, record: dict[str, Any], path: Path, line_number: int
) -> dict[str, Any]:
    if record.get("status") != "ok" or record.get("error") is not None:
        raise ValueError(f"{path}:{line_number} is not a successful model result.")
    parsed = record.get("parsed")
    if not isinstance(parsed, dict):
        raise ValueError(f"{path}:{line_number} has no parsed object.")
    return parsed


def _iter_canonical_records(
    *,
    base_dataset_path: str,
    round_1_dir: str,
    round_2_dir: str,
    recovery_dir: str,
    profiler_jsonl: str,
    verifier_jsonl: str,
    manual_quality_table: str,
) -> Iterator[dict[str, Any]]:
    base_path = Path(base_dataset_path)
    base = load_from_disk(str(base_path))
    ids = [int(value) for value in base["id"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Base dataset contains duplicate ids.")
    id_to_index = {sample_id: index for index, sample_id in enumerate(ids)}
    if len(ids) != 447_147:
        raise ValueError(f"Expected 447,147 base samples, found {len(ids)}.")

    final_vul = _load_final_vul(
        round_1_dir=Path(round_1_dir),
        round_2_dir=Path(round_2_dir),
        recovery_dir=Path(recovery_dir),
    )
    emitted_ids: set[int] = set()
    vul_annotation_variant_ids: set[int] = set()
    for sample_id in sorted(final_vul, key=int):
        result, record, source = final_vul[sample_id]
        status, exclude_reason = _vul_status(result)
        canonical = {
            **record,
            "id": int(record["id"]),
            "annotation_status": status,
            "annotation_source": source,
            "exclude_reason": exclude_reason,
            **_empty_offline_fields(),
        }
        base_row = base[id_to_index[canonical["id"]]]
        if str(canonical["code"]) != str(base_row["code"]):
            vul_annotation_variant_ids.add(canonical["id"])
        emitted_ids.add(canonical["id"])
        yield canonical
    if tuple(sorted(vul_annotation_variant_ids)) != VUL_ANNOTATION_VARIANT_IDS:
        raise ValueError(
            "Vul authoritative annotation variants differ from the v1 contract: "
            f"{sorted(vul_annotation_variant_ids)}."
        )
    del final_vul

    manual_samples = load_low_quality_samples(Path(manual_quality_table))
    if len(manual_samples) != 3:
        raise ValueError(
            f"Expected 3 manual exclusions, found {len(manual_samples)}."
        )
    for sample in sorted(manual_samples, key=lambda item: int(item.sample_id)):
        sample_id = int(sample.sample_id)
        if sample_id not in id_to_index:
            raise ValueError(f"Manual exclusion id={sample_id} is absent from base.")
        row = dict(base[id_to_index[sample_id]])
        if (
            str(row["source_id"]) != sample.source_id
            or bool(row["label"]) != sample.label
            or str(row["code"]) != sample.code
        ):
            raise ValueError(f"Manual exclusion identity mismatch for id={sample_id}.")
        if sample_id in emitted_ids:
            raise ValueError(f"Manual exclusion id={sample_id} also exists in formal vul runs.")
        canonical = {
            **_public_source_record(row),
            "annotation_status": "vul_manual_excluded",
            "annotation_source": "manual_quality_filter",
            "exclude_reason": "manual_quality",
            **_empty_offline_fields(),
        }
        emitted_ids.add(sample_id)
        yield canonical

    profiler_path = Path(profiler_jsonl)
    verifier_path = Path(verifier_jsonl)
    group_counts: Counter[str] = Counter()
    nonvul_count = 0
    with profiler_path.open(encoding="utf-8") as profiler_handle, verifier_path.open(
        encoding="utf-8"
    ) as verifier_handle:
        paired = zip_longest(profiler_handle, verifier_handle)
        for line_number, pair in enumerate(paired, start=1):
            profiler_line, verifier_line = pair
            if profiler_line is None or verifier_line is None:
                raise ValueError("Non-vul profiler/verifier files have different lengths.")
            profiler_record = json.loads(profiler_line)
            verifier_record = json.loads(verifier_line)
            profiler_id = int(profiler_record["id"])
            verifier_id = int(verifier_record["id"])
            if profiler_id != verifier_id:
                raise ValueError(
                    f"Non-vul id mismatch at line {line_number}: "
                    f"profiler={profiler_id}, verifier={verifier_id}."
                )
            if profiler_id in emitted_ids:
                raise ValueError(f"Duplicate canonical id={profiler_id}.")
            if profiler_id not in id_to_index:
                raise ValueError(f"Non-vul id={profiler_id} is absent from base.")
            row = dict(base[id_to_index[profiler_id]])
            if bool(row["label"]):
                raise ValueError(f"Offline non-vul id={profiler_id} has label=true.")
            profiler = _validate_offline_record(
                record=profiler_record,
                path=profiler_path,
                line_number=line_number,
            )
            verifier = _validate_offline_record(
                record=verifier_record,
                path=verifier_path,
                line_number=line_number,
            )
            group, _, verifier_passed = classify_nonvul_group(profiler, verifier)
            group_counts[group] += 1
            info_nonvul = (
                [
                    {
                        "operation_lines": list(verifier.get("focus_lines") or []),
                        "protection_lines": list(verifier.get("safety_lines") or []),
                        "risk_surface": str(verifier.get("risk_surface") or ""),
                        "danger_point": str(verifier.get("danger_point") or ""),
                        "safety_basis": str(verifier.get("safety_basis") or ""),
                        "reason_summary": str(verifier.get("final_reason") or ""),
                    }
                ]
                if verifier_passed
                else []
            )
            canonical = {
                **_public_source_record(row),
                "info_nonvul": info_nonvul,
                "annotation_status": group,
                "annotation_source": "offline_profiler+verifier",
                "exclude_reason": "",
                "profiler_decision": str(profiler.get("decision") or ""),
                "profiler_confidence": str(profiler.get("confidence") or ""),
                "profiler_risk_surface": str(profiler.get("risk_surface") or ""),
                "profiler_reason": str(profiler.get("reason") or ""),
                "profiler_model": str(profiler_record.get("model") or ""),
                "verifier_decision": str(verifier.get("decision") or ""),
                "verifier_quality": str(verifier.get("quality") or ""),
                "verifier_risk_surface": str(verifier.get("risk_surface") or ""),
                "verifier_operation_lines": list(verifier.get("focus_lines") or []),
                "verifier_protection_lines": list(verifier.get("safety_lines") or []),
                "verifier_danger_point": str(verifier.get("danger_point") or ""),
                "verifier_safety_basis": str(verifier.get("safety_basis") or ""),
                "verifier_reason": str(verifier.get("final_reason") or ""),
                "verifier_model": str(verifier_record.get("model") or ""),
            }
            emitted_ids.add(profiler_id)
            nonvul_count += 1
            yield canonical

    expected_nonvul = {
        key: value
        for key, value in CANONICAL_SPLIT_COUNTS.items()
        if key.startswith("nonvul_")
    }
    if dict(group_counts) != expected_nonvul:
        raise ValueError(
            f"Non-vul selection groups differ from v1 contract: {dict(group_counts)}."
        )
    if nonvul_count != 403_899:
        raise ValueError(f"Expected 403,899 non-vul rows, found {nonvul_count}.")
    if emitted_ids != set(ids):
        raise ValueError(
            f"Canonical id closure failed: emitted={len(emitted_ids)}, base={len(ids)}."
        )


def _id_digest(dataset: Dataset) -> str:
    digest = hashlib.sha256()
    for sample_id in sorted(int(value) for value in dataset["id"]):
        digest.update(str(sample_id).encode("ascii"))
        digest.update(b"\n")
    return f"sha256:{digest.hexdigest()}"


def _source_file_info(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "bytes": stat.st_size,
        "modified_ns": stat.st_mtime_ns,
    }


def _physical_shard_summary(dataset_path: Path) -> dict[str, Any]:
    files = sorted(dataset_path.glob("*/data-*.arrow"))
    if not files:
        raise ValueError(f"Dataset has no Arrow shards: {dataset_path}.")
    oversized = [path for path in files if path.stat().st_size > MAX_PHYSICAL_SHARD_BYTES]
    if oversized:
        details = {str(path): path.stat().st_size for path in oversized}
        raise ValueError(
            "Generated Arrow shards exceed the 256 MiB hard limit: "
            f"{details}. Use a smaller max_shard_size."
        )
    return {
        "count": len(files),
        "max_bytes": max(path.stat().st_size for path in files),
        "hard_limit_bytes": MAX_PHYSICAL_SHARD_BYTES,
    }


def _validate_release(release: DatasetDict) -> None:
    if set(release) != set(RELEASE_SPLIT_COUNTS):
        raise ValueError(f"Unexpected release splits: {sorted(release)}.")
    for split, expected in RELEASE_SPLIT_COUNTS.items():
        dataset = release[split]
        if dataset.num_rows != expected:
            raise ValueError(
                f"Release split {split} expected {expected}, found {dataset.num_rows}."
            )
        if tuple(dataset.column_names) != PUBLIC_COLUMNS:
            raise ValueError(
                f"Release split {split} public columns changed: {dataset.column_names}."
            )
    vul = release["vul"]
    nonvul = release["nonvul"]
    if not all(vul["label"]) or any(nonvul["label"]):
        raise ValueError("Release labels do not match DatasetDict splits.")
    if any(not str(value).strip() for value in vul["fixed_code"]):
        raise ValueError("Release vul contains an empty fixed_code.")
    if any(not items for items in vul["info_vul"]):
        raise ValueError("Release vul contains an empty info_vul.")
    if any(items for items in vul["info_nonvul"]):
        raise ValueError("Release vul contains non-empty info_nonvul.")
    if any(str(value).strip() for value in nonvul["fixed_code"]):
        raise ValueError("Release nonvul contains a fixed_code.")
    if any(items for items in nonvul["info_vul"]):
        raise ValueError("Release nonvul contains non-empty info_vul.")
    if any(not items for items in nonvul["info_nonvul"]):
        raise ValueError("Release nonvul contains an empty info_nonvul.")
    if set(vul["id"]) & set(nonvul["id"]):
        raise ValueError("Release vul/nonvul ids overlap.")


def build_final_annotation_datasets(
    *,
    base_dataset_path: Path,
    round_1_dir: Path,
    round_2_dir: Path,
    recovery_dir: Path,
    profiler_jsonl: Path,
    verifier_jsonl: Path,
    manual_quality_table: Path,
    output_root: Path,
    max_shard_size: str = "128MB",
) -> dict[str, Any]:
    paths = [
        base_dataset_path,
        round_1_dir,
        round_2_dir,
        recovery_dir,
        profiler_jsonl,
        verifier_jsonl,
        manual_quality_table,
    ]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Final dataset inputs are missing: {missing}.")
    output_root = output_root.resolve()
    canonical_path = output_root / "canonical_v1"
    release_path = output_root / "release_v1"
    existing = [str(path) for path in (canonical_path, release_path) if path.exists()]
    if existing:
        raise FileExistsError(
            f"Final dataset output already exists; refusing to overwrite: {existing}."
        )
    output_root.mkdir(parents=True, exist_ok=True)
    work_dir = Path(
        tempfile.mkdtemp(prefix=".final-dataset-v1-", dir=output_root)
    ).resolve()
    temp_canonical = work_dir / "canonical_v1"
    temp_release = work_dir / "release_v1"
    try:
        full = Dataset.from_generator(
            _iter_canonical_records,
            features=CANONICAL_FEATURES,
            cache_dir=str(work_dir / "cache"),
            gen_kwargs={
                "base_dataset_path": str(base_dataset_path.resolve()),
                "round_1_dir": str(round_1_dir.resolve()),
                "round_2_dir": str(round_2_dir.resolve()),
                "recovery_dir": str(recovery_dir.resolve()),
                "profiler_jsonl": str(profiler_jsonl.resolve()),
                "verifier_jsonl": str(verifier_jsonl.resolve()),
                "manual_quality_table": str(manual_quality_table.resolve()),
            },
        )
        if full.num_rows != 447_147:
            raise ValueError(f"Canonical staging rows={full.num_rows}, expected 447,147.")
        status_counts = Counter(str(value) for value in full["annotation_status"])
        if dict(status_counts) != CANONICAL_SPLIT_COUNTS:
            raise ValueError(f"Canonical split counts changed: {dict(status_counts)}.")
        if len(set(full["id"])) != full.num_rows:
            raise ValueError("Canonical staging dataset contains duplicate ids.")

        canonical = DatasetDict(
            {
                split: full.filter(
                    lambda value, expected=split: value == expected,
                    input_columns=["annotation_status"],
                    desc=f"Create {split}",
                )
                for split in CANONICAL_SPLIT_COUNTS
            }
        )
        for split, expected in CANONICAL_SPLIT_COUNTS.items():
            if canonical[split].num_rows != expected:
                raise ValueError(
                    f"Canonical split {split} expected {expected}, "
                    f"found {canonical[split].num_rows}."
                )

        release = DatasetDict(
            {
                "vul": canonical["vul_accepted"].select_columns(PUBLIC_COLUMNS),
                "nonvul": canonical["nonvul_both_passed"].select_columns(
                    PUBLIC_COLUMNS
                ),
            }
        )
        _validate_release(release)

        canonical.save_to_disk(
            str(temp_canonical), max_shard_size=max_shard_size
        )
        release.save_to_disk(str(temp_release), max_shard_size=max_shard_size)

        reloaded_canonical = load_from_disk(str(temp_canonical))
        reloaded_release = load_from_disk(str(temp_release))
        if not isinstance(reloaded_canonical, DatasetDict) or not isinstance(
            reloaded_release, DatasetDict
        ):
            raise ValueError("Final outputs did not round-trip as DatasetDict.")
        _validate_release(reloaded_release)
        for split, expected in CANONICAL_SPLIT_COUNTS.items():
            if reloaded_canonical[split].num_rows != expected:
                raise ValueError(
                    f"Canonical round-trip mismatch for {split}: "
                    f"{reloaded_canonical[split].num_rows}."
                )
        canonical_shards = _physical_shard_summary(temp_canonical)
        release_shards = _physical_shard_summary(temp_release)

        created_at = datetime.now(timezone.utc).isoformat()
        common_lineage = {
            "schema_version": FINAL_DATASET_SCHEMA_VERSION,
            "created_at": created_at,
            "inputs": {
                "base_dataset": str(base_dataset_path.resolve()),
                "vul_round_1": str(round_1_dir.resolve()),
                "vul_round_2": str(round_2_dir.resolve()),
                "vul_error_recovery": str(recovery_dir.resolve()),
                "nonvul_profiler": _source_file_info(profiler_jsonl),
                "nonvul_verifier": _source_file_info(verifier_jsonl),
                "manual_quality_table": str(manual_quality_table.resolve()),
            },
            "max_shard_size": max_shard_size,
        }
        canonical_summary = {
            **common_lineage,
            "dataset_role": "canonical",
            "output": str(canonical_path),
            "rows": sum(CANONICAL_SPLIT_COUNTS.values()),
            "split_counts": CANONICAL_SPLIT_COUNTS,
            "vul_excluded_breakdown": {
                "workflow_excluded": 882,
                "execution_error": 49,
            },
            "vul_code_contract": {
                "code": "authoritative_annotation_variant",
                "fixed_code": "final_repaired_variant",
                "different_from_base_count": len(VUL_ANNOTATION_VARIANT_IDS),
                "different_from_base_ids": list(VUL_ANNOTATION_VARIANT_IDS),
            },
            "public_columns": list(PUBLIC_COLUMNS),
            "canonical_columns": list(CANONICAL_FEATURES),
            "physical_shards": canonical_shards,
            "split_id_sha256": {
                split: _id_digest(reloaded_canonical[split])
                for split in CANONICAL_SPLIT_COUNTS
            },
            "validation": {
                "row_count_closed": True,
                "ids_unique": True,
                "splits_disjoint": True,
                "round_trip": True,
            },
        }
        release_summary = {
            **common_lineage,
            "dataset_role": "release",
            "output": str(release_path),
            "rows": sum(RELEASE_SPLIT_COUNTS.values()),
            "split_counts": RELEASE_SPLIT_COUNTS,
            "selection": {
                "vul": "canonical/vul_accepted",
                "nonvul": "canonical/nonvul_both_passed",
            },
            "columns": list(PUBLIC_COLUMNS),
            "physical_shards": release_shards,
            "split_id_sha256": {
                split: _id_digest(reloaded_release[split])
                for split in RELEASE_SPLIT_COUNTS
            },
            "validation": {
                "row_count_closed": True,
                "ids_unique_within_split": True,
                "splits_disjoint": True,
                "accepted_field_contract": True,
                "round_trip": True,
            },
        }
        (temp_canonical / "summary.json").write_text(
            json.dumps(canonical_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (temp_release / "summary.json").write_text(
            json.dumps(release_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        os.replace(temp_canonical, canonical_path)
        try:
            os.replace(temp_release, release_path)
        except BaseException:
            os.replace(canonical_path, temp_canonical)
            raise
        return {
            "schema_version": FINAL_DATASET_SCHEMA_VERSION,
            "ok": True,
            "canonical": canonical_summary,
            "release": release_summary,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
