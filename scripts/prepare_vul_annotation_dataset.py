from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from datasets import Dataset, DatasetDict, load_from_disk
import yaml


DEFAULT_EXCLUDE_TABLE = Path("manual_quality_filter/low_quality_samples.yaml")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a vul-only DatasetDict with an initial 1,000-sample baseline, "
            "two production rounds, and a manual-exclusion split."
        )
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--exclude-table", type=Path, default=DEFAULT_EXCLUDE_TABLE)
    parser.add_argument("--baseline-size", type=int, default=1000)
    parser.add_argument("--round-1-size", type=int, default=18245)
    parser.add_argument("--round-2-size", type=int, default=25000)
    parser.add_argument("--min-per-source", type=int, default=20)
    parser.add_argument("--code-length-bins", type=int, default=5)
    parser.add_argument("--seed", default="diagvul-annotate-prepare-vul-v1")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def ordered_id_fingerprint(values: Iterable[Any]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\n")
    return f"sha256:{digest.hexdigest()}"


def source_name(source_id: Any) -> str:
    value = str(source_id or "").strip()
    if not value:
        raise ValueError("Encountered a vul sample with an empty source_id.")
    return value.split("/", 1)[0]


def load_exclusions(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Manual exclusion table is missing: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("samples"), list):
        raise ValueError(f"Manual exclusion table has an invalid schema: {path}")
    exclusions = [
        dict(item)
        for item in payload["samples"]
        if isinstance(item, dict) and str(item.get("decision") or "") == "exclude"
    ]
    ids = [str(item.get("sample_id") or "") for item in exclusions]
    if not exclusions or any(not sample_id for sample_id in ids):
        raise ValueError("Manual exclusion entries must contain non-empty sample_id values.")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Manual exclusion table contains duplicate IDs: {ids}")
    return exclusions


def proportional_quotas(
    counts: dict[str, int],
    *,
    total: int,
    minimum: int,
) -> dict[str, int]:
    if not counts:
        raise ValueError("Cannot allocate quotas without source groups.")
    if minimum < 0:
        raise ValueError("minimum must be non-negative.")
    if any(count < minimum for count in counts.values()):
        too_small = {key: value for key, value in counts.items() if value < minimum}
        raise ValueError(f"Source groups smaller than minimum={minimum}: {too_small}")
    base_total = minimum * len(counts)
    if total < base_total:
        raise ValueError(
            f"pilot size {total} cannot provide minimum={minimum} to {len(counts)} sources."
        )
    if total > sum(counts.values()):
        raise ValueError("pilot size exceeds the eligible sample count.")

    remaining = total - base_total
    denominator = sum(counts.values())
    exact = {
        key: Fraction(remaining * count, denominator)
        for key, count in counts.items()
    }
    quotas = {key: minimum + int(value) for key, value in exact.items()}
    unassigned = total - sum(quotas.values())
    ranked = sorted(
        counts,
        key=lambda key: (exact[key] - int(exact[key]), key),
        reverse=True,
    )
    for key in ranked[:unassigned]:
        quotas[key] += 1
    if sum(quotas.values()) != total:
        raise AssertionError("Quota allocation did not reach the requested pilot size.")
    if any(quotas[key] > counts[key] for key in quotas):
        raise ValueError(f"Allocated quota exceeds a source population: {quotas}")
    return quotas


def bin_quotas(bin_sizes: list[int], total: int) -> list[int]:
    if total < 0 or total > sum(bin_sizes):
        raise ValueError("Invalid code-length bin quota request.")
    denominator = sum(bin_sizes)
    if denominator == 0:
        return [0 for _ in bin_sizes]
    exact = [Fraction(total * size, denominator) for size in bin_sizes]
    quotas = [int(value) for value in exact]
    unassigned = total - sum(quotas)
    ranked = sorted(
        range(len(bin_sizes)),
        key=lambda index: (exact[index] - int(exact[index]), -index),
        reverse=True,
    )
    for index in ranked[:unassigned]:
        quotas[index] += 1
    if any(quota > size for quota, size in zip(quotas, bin_sizes, strict=True)):
        raise AssertionError("A code-length bin quota exceeds its population.")
    return quotas


def stable_key(seed: str, *values: Any) -> str:
    text = "\0".join([seed, *(str(value) for value in values)])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def select_source_pilot(
    *,
    source: str,
    indices: list[int],
    quota: int,
    ids: list[Any],
    source_ids: list[Any],
    codes: list[Any],
    bins: int,
    seed: str,
) -> list[int]:
    ranked_by_length = sorted(
        indices,
        key=lambda index: (len(str(codes[index] or "")), str(ids[index])),
    )
    grouped: list[list[int]] = [[] for _ in range(bins)]
    population = len(ranked_by_length)
    for rank, index in enumerate(ranked_by_length):
        bin_index = min(rank * bins // population, bins - 1)
        grouped[bin_index].append(index)
    quotas = bin_quotas([len(items) for items in grouped], quota)

    selected: list[int] = []
    for bin_index, (items, bin_quota) in enumerate(zip(grouped, quotas, strict=True)):
        ordered = sorted(
            items,
            key=lambda index: stable_key(
                seed,
                "source-bin",
                source,
                bin_index,
                ids[index],
                source_ids[index],
            ),
        )
        selected.extend(ordered[:bin_quota])
    if len(selected) != quota or len(selected) != len(set(selected)):
        raise AssertionError(f"Pilot selection failed for source={source}.")
    return selected


def length_summary(dataset: Dataset) -> dict[str, int]:
    lengths = sorted(len(str(code or "")) for code in dataset["code"])
    if not lengths:
        return {"min": 0, "p50": 0, "p95": 0, "max": 0}

    def percentile(fraction: float) -> int:
        return lengths[round((len(lengths) - 1) * fraction)]

    return {
        "min": lengths[0],
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "max": lengths[-1],
    }


def split_source_counts(dataset: Dataset) -> dict[str, int]:
    return dict(
        sorted(Counter(source_name(value) for value in dataset["source_id"]).items())
    )


def main() -> None:
    args = parse_args()
    if args.baseline_size < 1:
        raise ValueError("--baseline-size must be positive.")
    if args.round_1_size < 1 or args.round_2_size < 1:
        raise ValueError("--round-1-size and --round-2-size must be positive.")
    if args.baseline_size > args.round_2_size:
        raise ValueError("--baseline-size cannot exceed --round-2-size.")
    if args.min_per_source < 1:
        raise ValueError("--min-per-source must be positive.")
    if args.code_length_bins < 1:
        raise ValueError("--code-length-bins must be positive.")
    if args.output.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {args.output}")
    if args.summary.exists():
        raise FileExistsError(f"Summary already exists; refusing to overwrite: {args.summary}")

    dataset = load_from_disk(str(args.source))
    if not isinstance(dataset, Dataset):
        raise TypeError(f"Expected a Dataset source, got {type(dataset).__name__}.")
    required_columns = {"id", "source_id", "label", "code"}
    missing_columns = sorted(required_columns - set(dataset.column_names))
    if missing_columns:
        raise ValueError(f"Source dataset is missing required columns: {missing_columns}")

    ids = list(dataset["id"])
    source_ids = list(dataset["source_id"])
    labels = list(dataset["label"])
    codes = list(dataset["code"])
    if len(ids) != len(set(ids)):
        raise ValueError("Source dataset IDs are not unique.")
    id_to_index = {str(sample_id): index for index, sample_id in enumerate(ids)}
    vul_indices = [index for index, label in enumerate(labels) if bool(label)]
    if any(not str(codes[index] or "").strip() for index in vul_indices):
        raise ValueError("At least one vul sample has empty code.")

    exclusion_entries = load_exclusions(args.exclude_table)
    excluded_indices: list[int] = []
    for entry in exclusion_entries:
        sample_id = str(entry["sample_id"])
        if sample_id not in id_to_index:
            raise ValueError(f"Manual exclusion ID is absent from the source: {sample_id}")
        index = id_to_index[sample_id]
        row = dataset[index]
        if not bool(row["label"]):
            raise ValueError(f"Manual exclusion is not a vul sample: {sample_id}")
        if str(entry.get("source_id") or "") != str(row["source_id"]):
            raise ValueError(f"Manual exclusion source_id mismatch for sample {sample_id}.")
        if bool(entry.get("label")) != bool(row["label"]):
            raise ValueError(f"Manual exclusion label mismatch for sample {sample_id}.")
        if str(entry.get("code") or "") != str(row["code"] or ""):
            raise ValueError(f"Manual exclusion code mismatch for sample {sample_id}.")
        excluded_indices.append(index)

    excluded_set = set(excluded_indices)
    eligible_indices = [index for index in vul_indices if index not in excluded_set]
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for index in eligible_indices:
        grouped_indices[source_name(source_ids[index])].append(index)
    source_counts = {key: len(value) for key, value in sorted(grouped_indices.items())}
    quotas = proportional_quotas(
        source_counts,
        total=args.baseline_size,
        minimum=args.min_per_source,
    )

    pilot_indices: list[int] = []
    for source, indices in sorted(grouped_indices.items()):
        pilot_indices.extend(
            select_source_pilot(
                source=source,
                indices=indices,
                quota=quotas[source],
                ids=ids,
                source_ids=source_ids,
                codes=codes,
                bins=args.code_length_bins,
                seed=args.seed,
            )
        )
    pilot_indices.sort(
        key=lambda index: stable_key(args.seed, "pilot-order", ids[index])
    )
    pilot_set = set(pilot_indices)
    non_baseline_by_source = {
        source: [index for index in indices if index not in pilot_set]
        for source, indices in sorted(grouped_indices.items())
    }
    round_2_quotas = proportional_quotas(
        source_counts,
        total=args.round_2_size,
        minimum=args.min_per_source,
    )
    round_2_extra_quotas = {
        source: round_2_quotas[source] - quotas[source]
        for source in source_counts
    }
    if any(value < 0 for value in round_2_extra_quotas.values()):
        raise AssertionError("Round-2 quota cannot be smaller than its baseline quota.")

    round_2_extra_indices: list[int] = []
    for source, indices in non_baseline_by_source.items():
        round_2_extra_indices.extend(
            select_source_pilot(
                source=source,
                indices=indices,
                quota=round_2_extra_quotas[source],
                ids=ids,
                source_ids=source_ids,
                codes=codes,
                bins=args.code_length_bins,
                seed=f"{args.seed}:round-2-extra",
            )
        )
    round_2_extra_indices.sort(
        key=lambda index: stable_key(args.seed, "round-2-extra-order", ids[index])
    )
    round_2_indices = [*pilot_indices, *round_2_extra_indices]
    round_2_set = set(round_2_indices)
    round_1_indices = [index for index in eligible_indices if index not in round_2_set]
    round_1_indices.sort(
        key=lambda index: stable_key(args.seed, "round-1-order", ids[index])
    )

    if len(eligible_indices) != args.round_1_size + args.round_2_size:
        raise ValueError(
            "Production round sizes must exactly cover all eligible vul samples: "
            f"eligible={len(eligible_indices)}, requested="
            f"{args.round_1_size + args.round_2_size}."
        )

    split_index_sets = {
        "initial_1000_baseline": pilot_set,
        "round_1": set(round_1_indices),
        "round_2": round_2_set,
        "manual_excluded": excluded_set,
    }
    if split_index_sets["initial_1000_baseline"] - split_index_sets["round_2"]:
        raise AssertionError("The initial baseline must be fully contained in round_2.")
    if split_index_sets["round_1"] & split_index_sets["round_2"]:
        raise AssertionError("Production rounds overlap.")
    if (split_index_sets["round_1"] | split_index_sets["round_2"]) != set(eligible_indices):
        raise AssertionError("Production rounds do not exactly cover eligible vul samples.")
    if excluded_set & (split_index_sets["round_1"] | split_index_sets["round_2"]):
        raise AssertionError("Manual exclusions leaked into a production round.")

    prepared = DatasetDict(
        {
            "initial_1000_baseline": dataset.select(pilot_indices),
            "round_1": dataset.select(round_1_indices),
            "round_2": dataset.select(round_2_indices),
            "manual_excluded": dataset.select(excluded_indices),
        }
    )
    expected_counts = {
        "initial_1000_baseline": args.baseline_size,
        "round_1": args.round_1_size,
        "round_2": args.round_2_size,
        "manual_excluded": len(exclusion_entries),
    }
    actual_counts = {name: split.num_rows for name, split in prepared.items()}
    if actual_counts != expected_counts:
        raise AssertionError(
            f"Prepared split counts mismatch: actual={actual_counts}, expected={expected_counts}"
        )
    if split_source_counts(prepared["initial_1000_baseline"]) != dict(sorted(quotas.items())):
        raise AssertionError("Initial-baseline source distribution does not match its quotas.")
    if split_source_counts(prepared["round_2"]) != dict(sorted(round_2_quotas.items())):
        raise AssertionError("Round-2 source distribution does not match its quotas.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    prepared.save_to_disk(str(args.output), max_shard_size="500MB")
    reloaded = load_from_disk(str(args.output))
    if not isinstance(reloaded, DatasetDict):
        raise TypeError("Reloaded annotate-prepare output is not a DatasetDict.")
    reloaded_counts = {name: split.num_rows for name, split in reloaded.items()}
    if reloaded_counts != expected_counts:
        raise AssertionError(
            f"Reloaded split counts mismatch: {reloaded_counts} != {expected_counts}"
        )

    split_summaries: dict[str, Any] = {}
    for name, split in reloaded.items():
        split_summaries[name] = {
            "rows": split.num_rows,
            "dataset_fingerprint": split._fingerprint,
            "ordered_id_fingerprint": ordered_id_fingerprint(split["id"]),
            "source_counts": split_source_counts(split),
            "code_length_chars": length_summary(split),
        }

    summary = {
        "schema_version": "diagvul.annotate_prepare.vul_datasetdict.v2",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "dataset": str(args.source.resolve()),
            "rows": dataset.num_rows,
            "dataset_fingerprint": dataset._fingerprint,
            "vul_rows": len(vul_indices),
        },
        "output": {
            "dataset_dict": str(args.output.resolve()),
            "summary": str(args.summary.resolve()),
            "splits": split_summaries,
        },
        "selection": {
            "baseline_size": args.baseline_size,
            "round_1_size": args.round_1_size,
            "round_2_size": args.round_2_size,
            "minimum_per_source": args.min_per_source,
            "code_length_bins": args.code_length_bins,
            "seed": args.seed,
            "strategy": (
                "minimum per source plus largest-remainder proportional allocation; "
                "deterministic sampling within source code-length rank bins"
            ),
            "eligible_source_counts": source_counts,
            "initial_baseline_source_quotas": dict(sorted(quotas.items())),
            "round_2_source_quotas": dict(sorted(round_2_quotas.items())),
        },
        "manual_exclusions": {
            "table": str(args.exclude_table.resolve()),
            "table_fingerprint": sha256_file(args.exclude_table),
            "count": len(exclusion_entries),
            "sample_ids": [str(entry["sample_id"]) for entry in exclusion_entries],
        },
        "validation": {
            "split_counts_match": True,
            "split_ids_unique": all(
                split.num_rows == len(set(str(value) for value in split["id"]))
                for split in reloaded.values()
            ),
            "production_rounds_pairwise_disjoint": True,
            "production_rounds_cover_all_eligible_vul": True,
            "baseline_is_subset_of_round_2": True,
            "manual_excluded_disjoint_from_production_rounds": True,
            "baseline_and_round_2_quotas_match": True,
            "reloaded_from_disk": True,
        },
    }
    if not summary["validation"]["split_ids_unique"]:
        raise AssertionError("At least one saved split contains duplicate IDs.")
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
