#!/usr/bin/env python3
"""Verify an unpacked DiagVul release against this checkout and the paper."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from typing import NamedTuple

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))

from diagvul.annotate.publication import SPLITS
from diagvul.training.public_import import _validate_package

PIN = ROOT / "docs" / "dataset.sha256"


class Counts(NamedTuple):
    rows: int
    vulnerable: int
    nonvulnerable: int
    cwes: int
    missing_project: int


# Partition statistics from the paper. Project names are absent on 154 rows.
EXPECTED = {
    "train": Counts(111160, 11412, 99748, 438, 124),
    "validation": Counts(13772, 1314, 12458, 295, 16),
    "test": Counts(13706, 1263, 12443, 280, 14),
    "test-fresh": Counts(1502, 159, 1343, 68, 0),
    "total": Counts(140140, 14148, 125992, 439, 154),
}
PROJECTS = 1796


def trusted_digest() -> str:
    """Read the manifest digest from the repository, independently of the data."""
    if PIN.is_symlink() or not PIN.is_file():
        raise ValueError(f"Missing trusted checksum file in the repository: {PIN}")
    match = re.fullmatch(r"([0-9a-f]{64})  SHA256SUMS\n?", PIN.read_text(encoding="ascii"))
    if not match:
        raise ValueError(f"Invalid checksum entry in {PIN}")
    return match[1]


def verify(package: Path) -> tuple[dict[str, Counts], int]:
    # This validates every field, all file digests and cross-split code overlap.
    # Permit null project names without importing or changing the records.
    _, metadata, _ = _validate_package(package, trusted_digest(), missing_project="empty-string")
    if metadata["name"] != "DiagVul":
        raise ValueError("This verifier requires the DiagVul release.")

    counts = {}
    projects, all_cwes = set(), set()
    for split in SPLITS:
        # Project only these Parquet leaves. Do not read source or prose twice.
        columns = ["label", "project", "info_vul.list.element.cwe_id"]
        rows = vulnerable = missing = 0
        cwes = set()
        with pq.ParquetFile(package / f"{split}.parquet") as parquet:
            for batch in parquet.iter_batches(batch_size=4096, columns=columns):
                data = batch.to_pydict()
                rows += batch.num_rows
                vulnerable += sum(data["label"])
                missing += data["project"].count(None)
                projects.update(p for p in data["project"] if p is not None)
                for issues in data["info_vul"]:
                    for issue in issues:
                        cwes.update(issue["cwe_id"])
        all_cwes.update(cwes)
        counts[split] = Counts(rows, vulnerable, rows - vulnerable, len(cwes), missing)

    counts["total"] = Counts(
        sum(c.rows for c in counts.values()), sum(c.vulnerable for c in counts.values()),
        sum(c.nonvulnerable for c in counts.values()), len(all_cwes),
        sum(c.missing_project for c in counts.values()),
    )
    for split, expected in EXPECTED.items():
        if counts[split] != expected:
            raise ValueError(f"{split}: expected {expected}, found {counts[split]}")
    if len(projects) != PROJECTS:
        raise ValueError(f"Expected {PROJECTS} distinct project names, found {len(projects)}")
    return counts, len(projects)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, metavar="DIR", help="directory containing SHA256SUMS")
    args = parser.parse_args()
    try:
        counts, projects = verify(args.directory)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Dataset verification failed: {error}\n")
    print("Split           Rows      Vul   NonVul   CWEs   Missing project")
    for split, c in counts.items():
        print(f"{split:<11} {c.rows:>8,} {c.vulnerable:>8,} {c.nonvulnerable:>8,}"
              f" {c.cwes:>6,} {c.missing_project:>17,}")
    print(f"Verified DiagVul with {projects:,} distinct project names.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
