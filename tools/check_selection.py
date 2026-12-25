#!/usr/bin/env python3
"""Verify the two published DiagVul Train ID lists, optionally against train.parquet."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / "docs" / "selection"


def read_ids(spec: dict, total: int) -> set[int]:
    path = SELECTION / spec["file"]
    # Canonical LF line endings also support checkouts configured for Windows.
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(f"{path.name} failed the recorded SHA-256 check")
    ids = [int(line) for line in data.splitlines()]
    if (len(ids) != spec["rows"] or len(ids) != spec["vulnerable"] + spec["non_vulnerable"]
            or ids != sorted(set(ids)) or not ids or ids[0] < 1 or ids[-1] > total):
        raise ValueError(f"{path.name} has invalid counts, ID range or order")
    return set(ids)


def verify_train(directory: Path, manifest: dict, selections: dict[str, set[int]]) -> None:
    import pyarrow.parquet as pq

    sys.path.insert(0, str(ROOT / "src"))
    from diagvul.training.stage2 import quotas

    parquet = pq.ParquetFile(directory / "train.parquet")
    columns = ["id", "project", "label"]
    identity = sha256()
    available = Counter()
    positives = set()
    negatives = {key: Counter() for key in selections}
    rows = 0
    for batch in parquet.iter_batches(columns=columns):
        for row in batch.to_pylist():
            rows += 1
            index, project, label = (row[key] for key in columns)
            if type(index) is not int or index != rows or type(label) is not bool:
                raise ValueError("Train must contain consecutive integer IDs and Boolean labels")
            entry = json.dumps([index, project, label], ensure_ascii=False, separators=(",", ":"))
            identity.update((entry + "\n").encode("utf-8"))
            if label:
                positives.add(index)
            else:
                group = "" if project is None else project
                available[group] += 1
                for key, ids in selections.items():
                    if index in ids:
                        negatives[key][group] += 1
    if rows != manifest["train_rows"] or identity.hexdigest() != manifest["train_id_project_label_sha256"]:
        raise ValueError("Train metadata differs from the DiagVul release")
    for key, ids in selections.items():
        spec = manifest["selections"][key]
        if len(positives) != spec["vulnerable"] or not positives.issubset(ids):
            raise ValueError(f"{key} does not contain all vulnerable rows")
        expected = quotas(dict(available), spec["non_vulnerable"])
        if negatives[key] != Counter(expected):
            raise ValueError(f"{key} fails the non-vulnerable project quotas")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path, help="Extracted directory containing train.parquet")
    args = parser.parse_args()
    try:
        manifest = json.loads((SELECTION / "experiments.json").read_bytes())
        if manifest["dataset"] != "DiagVul" or manifest["split"] != "train":
            raise ValueError("Expected the DiagVul Train selection")
        selections = {
            key: read_ids(manifest["selections"][key], manifest["train_rows"])
            for key in ("balanced", "historical_retained")
        }
        shared = len(selections["balanced"] & selections["historical_retained"])
        if shared != manifest["shared_rows"]:
            raise ValueError("The overlap between the two lists has changed")
        if args.dataset is not None:
            verify_train(args.dataset, manifest, selections)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(f"Verified {len(selections['balanced']):,} balanced IDs and "
          f"{len(selections['historical_retained']):,} historical IDs with {shared:,} shared rows.")
    if args.dataset is None:
        print("Supply the extracted data directory to check Train metadata, labels and project quotas.")
    else:
        print("Verified Train metadata, labels and project quotas.")


if __name__ == "__main__":
    main()
