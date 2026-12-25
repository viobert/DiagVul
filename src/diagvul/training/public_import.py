"""Import a verified six-column DiagVul dataset for training.

Publication identities identify released rows, not their original repositories,
CVEs or private annotation lineage. Evaluation splits remain separate.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

from datasets import Dataset, DatasetDict, Features, Value
import pyarrow.parquet as pq

from diagvul.annotate.publication import COLUMNS, SPLITS, public_features, validate_row
from diagvul.common.io import require_new_outputs
from .recipes import ContractError, freeze_source, sha256, validate_files, write_json

SPLIT_MAP = {"train": "train", "validation": "valid", "test": "test", "test-fresh": "test-fresh"}


def _validate_package(package: Path, checksums_sha256: str, missing_project: str) -> tuple[dict, dict, dict]:
    if missing_project not in {"error", "empty-string"}:
        raise ContractError("Missing-project policy must be explicitly error or empty-string.")
    if not re.fullmatch(r"[a-f0-9]{64}", checksums_sha256):
        raise ContractError("Bind the public package with an explicit SHA-256 of SHA256SUMS.")
    checksums = package / "SHA256SUMS"
    if checksums.is_symlink() or not checksums.is_file() or sha256(checksums) != checksums_sha256:
        raise ContractError("Public SHA256SUMS identity differs from the supplied SHA-256.")
    entries: dict[str, str] = {}
    for line in checksums.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  ([A-Za-z0-9_.-]+)", line)
        if match is None or match[2] in entries:
            raise ContractError("Public checksum inventory has malformed or duplicate paths.")
        entries[match[2]] = match[1]
    expected = {"README.md", "dataset.json", "schema.json", *(f"{split}.parquet" for split in SPLITS)}
    if set(entries) != expected or {p.name for p in package.iterdir()} != expected | {"SHA256SUMS"}:
        raise ContractError("Public package must contain exactly its four splits and declared metadata.")
    validate_files(package, entries)
    metadata = json.loads((package / "dataset.json").read_bytes())
    features = public_features()
    if (not isinstance(metadata, dict) or metadata.get("name") != "DiagVul"
            or metadata.get("format") != "Apache Parquet" or metadata.get("columns") != COLUMNS
            or not isinstance(metadata.get("splits"), dict) or set(metadata["splits"]) != set(SPLITS)):
        raise ContractError("Unsupported public dataset metadata or split boundaries.")
    if json.loads((package / "schema.json").read_bytes()) != features.to_dict():
        raise ContractError("Public schema differs from the six-column publication contract.")
    code_splits: dict[str, str] = {}
    statistics = {}
    for split in SPLITS:
        path = package / f"{split}.parquet"
        declared = metadata["splits"][split]
        if not isinstance(declared, dict) or set(declared) != {"file", "rows", "vul", "nonvul", "missing_project", "sha256", "bytes"}:
            raise ContractError("Public split metadata is incomplete or unsupported.")
        if any(type(declared[field]) is not int or declared[field] < 0 for field in
               ("rows", "vul", "nonvul", "missing_project", "bytes")):
            raise ContractError("Public split counts and byte sizes must be nonnegative integers.")
        if declared["file"] != path.name or declared["sha256"] != entries[path.name] or declared["bytes"] != path.stat().st_size:
            raise ContractError("Public split file, digest or size differs from the package inventory.")
        parquet = pq.ParquetFile(path)
        # Match the publisher: Parquet canonicalizes nested list element names.
        if parquet.schema_arrow != features.arrow_schema:
            raise ContractError("Public Parquet Arrow schema differs from schema.json.")
        rows = vul = missing = 0
        for batch in parquet.iter_batches(batch_size=512):
            for row in batch.to_pylist():
                rows += 1
                validate_row(row, rows, private_markers=[])
                vul += int(row["label"])
                missing += int(row["project"] is None)
                if row["project"] is None and missing_project == "error":
                    raise ContractError("Public project is null; explicitly select --missing-project empty-string to represent the internal missing-project group.")
                code_hash = hashlib.sha256(row["code"].encode()).hexdigest()
                if code_hash in code_splits and code_splits[code_hash] != split:
                    raise ContractError("Exact code overlap across public split boundaries.")
                code_splits[code_hash] = split
        counts = {"rows": rows, "vul": vul, "nonvul": rows - vul, "missing_project": missing}
        if not rows or any(declared[key] != value for key, value in counts.items()):
            raise ContractError("Public split row/label/missing-project counts differ from dataset.json.")
        statistics[split] = counts
    return entries, metadata, statistics


def _records(package: str, public_split: str, package_sha256: str, missing_project: str):
    for batch in pq.ParquetFile(Path(package) / f"{public_split}.parquet").iter_batches(batch_size=512):
        for row in batch.to_pylist():
            was_null = row["project"] is None
            if was_null:
                if missing_project != "empty-string":
                    raise ContractError("Missing-project conversion was not explicitly selected.")
                row["project"] = ""
            yield {**row, "source_id": f"publication:sha256:{package_sha256}/{public_split}/{row['id']}",
                   "source_split": public_split, "split": SPLIT_MAP[public_split],
                   "publication_project_was_null": was_null}


def import_public(*, package: Path, checksums_sha256: str, output_root: Path,
                  missing_project: str = "error") -> dict[str, Any]:
    """Verify the whole public package, import into a new root, then freeze it."""
    package, output_root = Path(package).resolve(strict=True), Path(output_root).absolute()
    require_new_outputs(output_root, input_paths=(package,))
    entries, metadata, statistics = _validate_package(package, checksums_sha256, missing_project)
    output_root.mkdir(parents=True, exist_ok=False)
    output_root = output_root.resolve()
    try:
        features = Features({**dict(public_features()), "source_id": Value("string"),
                             "source_split": Value("string"), "split": Value("string"),
                             "publication_project_was_null": Value("bool")})
        datasets = DatasetDict({SPLIT_MAP[split]: Dataset.from_generator(
            _records, features=features, cache_dir=str(output_root / "cache"),
            gen_kwargs={"package": str(package), "public_split": split,
                        "package_sha256": checksums_sha256, "missing_project": missing_project}) for split in SPLITS})
        dataset_path = output_root / "dataset"
        datasets.save_to_disk(str(dataset_path))
        provenance = {
            "schema_version": "diagvul.publication-import.v1", "identity_scope": "published_rows_only",
            "publication_name": metadata["name"], "package_sha256": checksums_sha256,
            "package_hash_definition": "SHA-256 of the exact SHA256SUMS file bytes",
            "package_files": entries, "split_mapping": SPLIT_MAP,
            "row_identity": "source_id = publication:sha256:{package_sha256}/{original_split}/{original_id}",
            "original_split_field": "source_split", "original_id_field": "id",
            "missing_project_policy": missing_project,
            "null_to_empty_counts": {split: stats["missing_project"] for split, stats in statistics.items()},
            "original_null_indicator": "publication_project_was_null", "statistics": statistics,
            "code_labels_and_annotations_unchanged": True,
        }
        write_json(dataset_path / "publication.json", provenance)
        # Re-read identities after import; a concurrent input change invalidates
        # this attempt instead of publishing a lock for different source bytes.
        if (sha256(package / "SHA256SUMS") != checksums_sha256
                or {path.name for path in package.iterdir()} != set(entries) | {"SHA256SUMS"}):
            raise ContractError("Public checksum inventory changed during import.")
        validate_files(package, entries)
        lock_path = output_root / "source.lock.json"
        lock = freeze_source(dataset_path, lock_path)
        result = {"schema_version": "diagvul.publication-import.v1", "status": "completed",
                  "dataset_path": str(dataset_path), "source_manifest": str(lock_path),
                  "source_manifest_sha256": sha256(lock_path), "package_sha256": checksums_sha256,
                  "splits": lock["splits"], "missing_project_policy": missing_project,
                  "null_to_empty_counts": provenance["null_to_empty_counts"]}
        write_json(output_root / "import.json", result)
        return result
    except BaseException as exc:
        write_json(output_root / "failure.json", {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
        raise
