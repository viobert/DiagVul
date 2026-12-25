#!/usr/bin/env python3
"""Bind the fixed DiagVul issue choices to a checked public import."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from datasets import DatasetDict, load_from_disk

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from diagvul.common.io import _install_no_replace, require_new_outputs
from diagvul.inference.config import canonical_json, sha256_file, sha256_json
from diagvul.inference.fixed_reference import load_bound_reference_population
from diagvul.modeling.infer.cohorts import COHORT_MANIFEST_SCHEMA_VERSION, canonical_json_sha256, load_cohort_manifest
from diagvul.training.recipes import checked_json, validate_files, write_json
from tools.verify_dataset import EXPECTED, trusted_digest

MAP = ROOT / "docs" / "reference" / "issues.csv"
MAP_SHA256 = "0c30d805e9044fd0b124f2a4a3a1ac1aaa7208baa04e906d5fd3213e2f97a5c3"
# Canonical public fields of each positive row, in partition order, one LF per row.
FIELDS = ("id", "code", "label", "info_vul")
PUBLIC_SHA256 = {
    "test": "ea21ad6ee3798fd410e866ea23166030fd20526b69f73d8e979aeb91b850b412",
    "test-fresh": "2c7541877070dfd3bfc60d84add4428aba5857d1c714595c224b2081f01dbc44",
}


def issue_map() -> dict[str, dict[int, str]]:
    data = MAP.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != MAP_SHA256:
        raise ValueError("Issue map SHA-256 mismatch")
    reader = csv.reader(io.StringIO(data.decode("ascii")), strict=True)
    if next(reader, None) != ["split", "id", "issue_id"]:
        raise ValueError("Invalid issue map header")
    result = {split: {} for split in PUBLIC_SHA256}
    for split, raw_id, issue_id in reader:
        sample = int(raw_id)
        if (split not in result or not 1 <= sample <= EXPECTED[split].rows
                or sample in result[split] or not issue_id.strip()):
            raise ValueError("Invalid or duplicate public reference key")
        result[split][sample] = issue_id
    for split, ids in result.items():
        if len(ids) != EXPECTED[split].vulnerable or list(ids) != sorted(ids):
            raise ValueError(f"Wrong reference count or order for {split}")
    return result


def checked_import(dataset: Path, pin: str) -> DatasetDict:
    receipt = json.loads((dataset.parent / "import.json").read_bytes())
    if receipt["status"] != "completed" or receipt["package_sha256"] != pin:
        raise ValueError("Expected a completed import of the pinned DiagVul release")
    lock = checked_json(dataset.parent / "source.lock.json", receipt["source_manifest_sha256"])
    paths = list(dataset.rglob("*"))
    if (lock["status"] != "completed" or any(p.is_symlink() for p in paths)
            or set(lock["files"]) != {p.relative_to(dataset).as_posix() for p in paths if p.is_file()}):
        raise ValueError("Dataset inventory differs from the source lock")
    validate_files(dataset, lock["files"])
    provenance = json.loads((dataset / "publication.json").read_bytes())
    if (provenance["publication_name"] != "DiagVul" or provenance["package_sha256"] != pin
            or provenance["identity_scope"] != "published_rows_only"):
        raise ValueError("Unexpected dataset provenance")
    data = load_from_disk(str(dataset))
    if not isinstance(data, DatasetDict) or set(data) != {"train", "valid", "test", "test-fresh"}:
        raise ValueError("Invalid public dataset partitions")
    for split in PUBLIC_SHA256:
        if (len(data[split]) != EXPECTED[split].rows or lock["splits"][split] !=
                {"rows": len(data[split]), "fingerprint": data[split]._fingerprint}):
            raise ValueError(f"Dataset identity mismatch for {split}")
    return data


def write_split(stage: Path, split: str, data, choices: dict[int, str], pin: str) -> None:
    ledger = stage / f"{split}.ledger.jsonl"
    truth = stage / f"{split}.ground_truth.jsonl"
    projection = hashlib.sha256()
    columns = [*FIELDS, "source_id", "source_split", "split"]
    with ledger.open("xb") as refs, truth.open("xb") as ground:
        for index, item in enumerate(data.select_columns(columns)):
            sample = index + 1
            source = f"publication:sha256:{pin}/{split}/{sample}"
            if (type(item["id"]) is not int or item["id"] != sample or item["source_id"] != source
                    or item["split"] != split or item["source_split"] != split
                    or item["label"] is not (sample in choices)):
                raise ValueError(f"Public ID, split or label mismatch in {split}")
            if not item["label"]:
                continue
            public = {field: item[field] for field in FIELDS}
            projection.update((canonical_json(public) + "\n").encode())
            selected = [i for i in public["info_vul"] if i["issue_id"] == choices[sample]]
            if len(selected) != 1 or not selected[0]["cwe_id"]:
                raise ValueError(f"The fixed issue must be unique and carry a CWE in {split}")
            row = {**public, "source_id": source, "dataset_index": index}
            reference = {
                "id": sample, "source_id": source, "reference_sha256": sha256_json(row),
                "representative_issue_id": choices[sample], "cwe": selected[0]["cwe_id"][0],
                "selection_reason": f"Frozen public issue map SHA-256 {MAP_SHA256}",
            }
            ground.write((canonical_json(row) + "\n").encode())
            refs.write((canonical_json(reference) + "\n").encode())
    if projection.hexdigest() != PUBLIC_SHA256[split]:
        raise ValueError(f"Published reference fields changed in {split}")
    binding = {"ledger_path": ledger.name, "ledger_sha256": sha256_file(ledger),
               "ground_truth_path": truth.name, "ground_truth_sha256": sha256_file(truth)}
    bound = load_bound_reference_population(binding, resolve_path=stage.joinpath)
    if list(bound) != list(choices):
        raise ValueError(f"Coverage or order changed for {split}")
    write_json(stage / f"{split}.fixed_references.json", binding)
    # The import assigns consecutive one-based IDs within each partition.
    ids = list(bound)
    indices = [item - 1 for item in ids]
    manifest = stage / f"{split}.cohort.json"
    write_json(manifest, {
        "schema_version": COHORT_MANIFEST_SCHEMA_VERSION,
        "name": f"diagvul-{split}-diagnosis",
        "dataset": {"relative_path": "dataset", "split": split,
                    "fingerprint": data._fingerprint, "row_count": len(data)},
        "cohorts": {"main": {"count": len(ids), "ordered_ids": ids,
                             "ordered_dataset_indices": indices,
                             "index_sequence_sha256": canonical_json_sha256(indices),
                             "id_sequence_sha256": canonical_json_sha256(ids)}},
    })
    load_cohort_manifest(manifest, sha256_file(manifest)).select("main")


def prepare(dataset: Path, output: Path) -> None:
    dataset = dataset.resolve(strict=True)
    output = output.absolute()
    require_new_outputs(output, input_paths=(ROOT, dataset.parent))
    choices = issue_map()
    pin = trusted_digest()
    data = checked_import(dataset, pin)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".references-", dir=output.parent) as staging:
        stage = Path(staging)
        for split, ids in choices.items():
            write_split(stage, split, data[split], ids, pin)
        _install_no_replace(stage, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="dataset directory from import-public")
    parser.add_argument("--output", type=Path, required=True, help="new directory outside the checkout and import")
    args = parser.parse_args()
    try:
        prepare(args.dataset, args.output)
    except (KeyError, OSError, ValueError, TypeError, csv.Error) as error:
        parser.error(str(error))
    print("Prepared fixed references for Test and Test-Fresh. Keep these files local.")


if __name__ == "__main__":
    main()
