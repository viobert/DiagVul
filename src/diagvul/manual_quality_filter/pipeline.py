from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import shutil
from typing import Any

from datasets import load_from_disk

from diagvul.common.io import validate_dataset, write_summary
from diagvul.common.resources import resource_path

from .registry import LowQualitySample, load_low_quality_samples


DEFAULT_TABLE_PATH = resource_path("manual_quality_filter/low_quality_samples.yaml")
DEFAULT_DROPPED_RECORDS_PATH = Path("res/manual_quality_filter/dropped_records.csv")


def _normalize_code(value: Any) -> str:
    return str(value or "").replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")


def _dataset_row_by_id(dataset: Any) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for row in dataset:
        item = dict(row)
        sample_id = str(item.get("id"))
        if sample_id in rows:
            raise ValueError(f"Dataset contains duplicate id `{sample_id}`.")
        rows[sample_id] = item
    return rows


def _find_dataset_row_by_id(dataset: Any, sample_id: str) -> dict[str, Any] | None:
    for row in dataset:
        item = dict(row)
        if str(item.get("id")) == sample_id:
            return item
    return None


def _validate_registry_against_dataset(
    *,
    samples: list[LowQualitySample],
    rows_by_id: dict[str, dict[str, Any]],
) -> None:
    for sample in samples:
        row = rows_by_id.get(sample.sample_id)
        if row is None:
            raise ValueError(f"Sample id `{sample.sample_id}` from manual table was not found in dataset.")
        if str(row.get("source_id")) != sample.source_id:
            raise ValueError(
                f"Sample `{sample.sample_id}` source_id mismatch: "
                f"table={sample.source_id!r}, dataset={row.get('source_id')!r}."
            )
        if bool(row.get("label")) != sample.label:
            raise ValueError(
                f"Sample `{sample.sample_id}` label mismatch: "
                f"table={sample.label!r}, dataset={row.get('label')!r}."
            )
        if _normalize_code(row.get("code")) != _normalize_code(sample.code):
            raise ValueError(f"Sample `{sample.sample_id}` code mismatch between table and dataset.")


def _write_dropped_records(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "source_id",
        "label",
        "decision",
        "decided_at",
        "note",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record[field] for field in fieldnames})


def _counter_bool(values: list[bool]) -> dict[str, int]:
    counts = Counter(bool(value) for value in values)
    return {"false": counts[False], "true": counts[True]}


def _build_apply_summary(
    *,
    dataset_path: Path,
    table_path: Path,
    output_path: Path,
    dropped_records_path: Path,
    input_rows: int,
    output_rows: int,
    dropped_records: list[dict[str, Any]],
    dry_run: bool,
) -> dict[str, Any]:
    dropped_labels = _counter_bool([record["label"] for record in dropped_records])
    dropped_sources = Counter(str(record["source_id"]).split("/", 1)[0] for record in dropped_records)
    summary = {
        "schema_version": "diagvul.manual_quality_filter.summary.v1",
        "dataset": str(dataset_path),
        "table": str(table_path),
        "output": str(output_path),
        "dropped_records": str(dropped_records_path),
        "dry_run": dry_run,
        "input_rows": input_rows,
        "dropped_rows": len(dropped_records),
        "output_rows": output_rows,
        "retention_rate": round(output_rows / input_rows, 6) if input_rows else 0.0,
        "dropped_label": dropped_labels,
        "dropped_source": dict(sorted(dropped_sources.items())),
    }
    return summary


def apply_manual_quality_filter(
    *,
    dataset_path: Path,
    table_path: Path = DEFAULT_TABLE_PATH,
    output_path: Path,
    summary_path: Path | None = None,
    dropped_records_path: Path = DEFAULT_DROPPED_RECORDS_PATH,
    dry_run: bool = False,
) -> dict[str, Any]:
    dataset_path = Path(dataset_path)
    table_path = Path(table_path)
    output_path = Path(output_path)
    dropped_records_path = Path(dropped_records_path)
    summary_path = Path(summary_path) if summary_path else output_path.parent / f"{output_path.name}_summary.json"

    if dataset_path.resolve() == output_path.resolve():
        raise ValueError("Manual quality filter output path must differ from input dataset path.")

    dataset = load_from_disk(str(dataset_path))
    validate_dataset(dataset)
    samples = load_low_quality_samples(table_path)
    rows_by_id = _dataset_row_by_id(dataset)
    _validate_registry_against_dataset(samples=samples, rows_by_id=rows_by_id)

    drop_ids = {sample.sample_id for sample in samples}
    output_rows = dataset.num_rows - len(drop_ids)
    if output_rows <= 0:
        raise ValueError("Manual quality filter would drop every row; refusing to continue.")

    dropped_records = [
        {
            "sample_id": sample.sample_id,
            "source_id": sample.source_id,
            "label": sample.label,
            "decision": sample.decision,
            "decided_at": sample.decided_at,
            "note": sample.note,
        }
        for sample in samples
    ]

    apply_summary = _build_apply_summary(
        dataset_path=dataset_path,
        table_path=table_path,
        output_path=output_path,
        dropped_records_path=dropped_records_path,
        input_rows=dataset.num_rows,
        output_rows=output_rows,
        dropped_records=dropped_records,
        dry_run=dry_run,
    )

    if not dry_run:
        kept_indices = [idx for idx, row in enumerate(dataset) if str(row["id"]) not in drop_ids]
        filtered = dataset.select(kept_indices)
        validate_dataset(filtered)
        if output_path.exists():
            shutil.rmtree(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        filtered.save_to_disk(str(output_path))
        write_summary(filtered, summary_path)
        _write_dropped_records(dropped_records_path, dropped_records)
        apply_summary_path = summary_path.with_name(
            f"{summary_path.stem}_manual_quality_filter.json"
        )
        apply_summary_path.write_text(
            json.dumps(apply_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return apply_summary


def _append_literal_block(lines: list[str], *, key: str, value: str) -> None:
    lines.append(f"  {key}: |")
    for line in value.rstrip("\n").splitlines():
        lines.append(f"    {line}")


def _append_folded_block(lines: list[str], *, key: str, value: str) -> None:
    lines.append(f"  {key}: >")
    for line in value.strip().splitlines():
        lines.append(f"    {line}")


def draft_manual_quality_filter_sample(
    *,
    dataset_path: Path,
    sample_id: str,
    decision: str = "exclude",
    decided_at: str,
    note: str,
) -> str:
    dataset = load_from_disk(str(dataset_path))
    validate_dataset(dataset)
    row = _find_dataset_row_by_id(dataset, str(sample_id))
    if row is None:
        raise ValueError(f"Sample id `{sample_id}` was not found in dataset.")
    if decision != "exclude":
        raise ValueError("Only decision `exclude` is supported for low-quality samples.")
    lines = ["- sample_id: " + json.dumps(str(row["id"]), ensure_ascii=False)]
    lines.append("  source_id: " + json.dumps(str(row["source_id"]), ensure_ascii=False))
    lines.append(f"  label: {str(bool(row['label'])).lower()}")
    _append_literal_block(lines, key="code", value=str(row["code"]))
    lines.append("  decision: " + decision)
    lines.append("  decided_at: " + json.dumps(decided_at, ensure_ascii=False))
    _append_folded_block(lines, key="note", value=note)
    return "\n".join(lines) + "\n"
