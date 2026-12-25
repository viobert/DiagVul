from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable, Iterable, Mapping, Sequence

import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk


SPLIT_SCHEMA_VERSION = "diagvul.release_split.v1"
SPLITS = ("train", "valid", "test")
SPLIT_WEIGHTS = {"train": 8, "valid": 1, "test": 1}
TIE_PRIORITY = {"test": 0, "valid": 1, "train": 2}
PUBLIC_INPUT_SPLITS = ("vul", "nonvul")
REQUIRED_COLUMNS = {
    "id",
    "source_id",
    "split",
    "project",
    "code",
    "fixed_code",
    "label",
    "info_vul",
    "info_nonvul",
}
OUTPUT_COLUMNS = (
    "id",
    "source_id",
    "source_split",
    "split",
    "project",
    "code",
    "fixed_code",
    "label",
    "info_vul",
    "info_nonvul",
)
DEFAULT_MULTI_EVAL_FRACTION = 0.125
DEFAULT_RARE_PROJECT_THRESHOLD = 20


@dataclass(frozen=True)
class SampleMeta:
    sample_id: int
    source_id: str
    source: str
    project: str
    project_key: str
    label: bool
    issue_class: str
    cwe_id: str
    risk_surface: str


@dataclass(frozen=True)
class ConstraintEdge:
    edge_id: str
    constraint_type: str
    left_id: int
    right_id: int
    origin: str = ""
    commit_id: str = ""
    function_name: str = ""
    lineage_representative: bool = False
    label_conflict: bool = False
    similarity: float | None = None
    length_ratio: float | None = None
    # Populated only for benchmark-declared before/after pairs.  These fields
    # preserve the provenance that is otherwise lost after dedup lineage is
    # resolved to current release representatives.
    provenance_type: str = ""
    raw_left_source_id: str = ""
    raw_right_source_id: str = ""
    resolved_left_source_id: str = ""
    resolved_right_source_id: str = ""
    left_lineage_stages: tuple[str, ...] = ()
    right_lineage_stages: tuple[str, ...] = ()


@dataclass(frozen=True)
class AtomicComponent:
    component_id: str
    sample_ids: tuple[int, ...]
    edge_ids: tuple[str, ...]
    constraint_types: tuple[str, ...]


@dataclass(frozen=True)
class LineageIndex:
    mapping: Mapping[str, str]
    stage_by_source: Mapping[str, str]

    def resolve(self, source_id: str) -> tuple[str, tuple[str, ...]]:
        current = source_id
        stages: list[str] = []
        seen: set[str] = set()
        while current in self.mapping:
            if current in seen:
                raise ValueError(f"Dedup lineage cycle detected at {current!r}.")
            seen.add(current)
            stages.append(self.stage_by_source[current])
            current = self.mapping[current]
        return current, tuple(stages)


def _stable_digest(seed: int, *parts: object) -> str:
    payload = "\x1f".join([str(seed), *(str(part) for part in parts)])
    return hashlib.sha256(payload.encode("utf-8", errors="surrogatepass")).hexdigest()


def _source_name(source_id: str) -> str:
    if "/" not in source_id:
        raise ValueError(f"Invalid source_id without source prefix: {source_id!r}")
    return source_id.split("/", 1)[0]


def _normalize_project(value: Any) -> str:
    text = "" if value is None else str(value).strip().casefold()
    return text or "__missing__"


def _normalize_cwe(value: Any) -> str:
    text = "" if value is None else str(value).strip().upper()
    if not text.startswith("CWE-") or not text[4:].isdigit():
        raise ValueError(f"Invalid annotated CWE id: {value!r}")
    return f"CWE-{int(text[4:])}"


def _exact_ratio_counts(total: int) -> dict[str, int]:
    if total < 0:
        raise ValueError(f"total must be non-negative, found {total}.")
    denominator = sum(SPLIT_WEIGHTS.values())
    counts = {
        split: total * SPLIT_WEIGHTS[split] // denominator for split in SPLITS
    }
    remainder = total - sum(counts.values())
    ranked = sorted(
        SPLITS,
        key=lambda split: (
            -(total * SPLIT_WEIGHTS[split] % denominator),
            TIE_PRIORITY[split],
        ),
    )
    for split in ranked[:remainder]:
        counts[split] += 1
    return counts


class _Dinic:
    def __init__(self, size: int) -> None:
        self.graph: list[list[list[int]]] = [[] for _ in range(size)]

    def add_edge(self, start: int, end: int, capacity: int) -> int:
        if capacity < 0:
            raise ValueError("Flow capacity cannot be negative.")
        forward_index = len(self.graph[start])
        reverse_index = len(self.graph[end])
        self.graph[start].append([end, capacity, reverse_index])
        self.graph[end].append([start, 0, forward_index])
        return forward_index

    def max_flow(self, source: int, sink: int) -> int:
        flow = 0
        while True:
            level = [-1] * len(self.graph)
            level[source] = 0
            queue = deque([source])
            while queue:
                node = queue.popleft()
                for target, capacity, _ in self.graph[node]:
                    if capacity > 0 and level[target] < 0:
                        level[target] = level[node] + 1
                        queue.append(target)
            if level[sink] < 0:
                return flow

            offsets = [0] * len(self.graph)

            def push(node: int, amount: int) -> int:
                if node == sink:
                    return amount
                while offsets[node] < len(self.graph[node]):
                    edge = self.graph[node][offsets[node]]
                    target, capacity, reverse_index = edge
                    if capacity > 0 and level[target] == level[node] + 1:
                        sent = push(target, min(amount, capacity))
                        if sent:
                            edge[1] -= sent
                            self.graph[target][reverse_index][1] += sent
                            return sent
                    offsets[node] += 1
                return 0

            while True:
                sent = push(source, 10**18)
                if not sent:
                    break
                flow += sent


def _transport_counts(
    *,
    row_counts: Mapping[str, int],
    column_counts: Mapping[str, int],
    capacities: Mapping[str, Mapping[str, int]],
    row_order: Sequence[str] | None = None,
) -> dict[str, dict[str, int]]:
    rows = list(row_order) if row_order is not None else sorted(row_counts)
    if set(rows) != set(row_counts):
        raise ValueError("row_order must contain every row key exactly once.")
    if sum(row_counts.values()) != sum(column_counts.values()):
        raise ValueError(
            "Transportation margins do not close: "
            f"rows={sum(row_counts.values())}, columns={sum(column_counts.values())}."
        )
    for row in rows:
        if row_counts[row] < 0:
            raise ValueError(f"Negative row count for {row!r}.")
        if set(capacities.get(row, {})) != set(column_counts):
            raise ValueError(f"Capacity columns are incomplete for {row!r}.")

    source = 0
    row_offset = 1
    column_offset = row_offset + len(rows)
    sink = column_offset + len(SPLITS)
    flow = _Dinic(sink + 1)
    edge_refs: dict[tuple[str, str], tuple[int, int, int]] = {}

    for row_index, row in enumerate(rows):
        row_node = row_offset + row_index
        flow.add_edge(source, row_node, int(row_counts[row]))
        split_order = sorted(
            SPLITS,
            key=lambda split: (-int(capacities[row][split]), TIE_PRIORITY[split]),
        )
        for split in split_order:
            column_node = column_offset + SPLITS.index(split)
            capacity = int(capacities[row][split])
            edge_index = flow.add_edge(row_node, column_node, capacity)
            edge_refs[(row, split)] = (row_node, edge_index, capacity)

    for split_index, split in enumerate(SPLITS):
        flow.add_edge(
            column_offset + split_index,
            sink,
            int(column_counts[split]),
        )

    required = sum(row_counts.values())
    achieved = flow.max_flow(source, sink)
    if achieved != required:
        raise ValueError(
            f"Infeasible transportation constraints: required={required}, achieved={achieved}."
        )

    result = {row: {split: 0 for split in SPLITS} for row in rows}
    for (row, split), (node, edge_index, original_capacity) in edge_refs.items():
        residual = flow.graph[node][edge_index][1]
        result[row][split] = original_capacity - residual
    return result


def _category_quotas(
    category_counts: Mapping[str, int],
    split_totals: Mapping[str, int],
    *,
    base: Mapping[str, Mapping[str, int]] | None = None,
    seed: int = 0,
) -> dict[str, dict[str, int]]:
    categories = sorted(
        category_counts,
        key=lambda value: (_stable_digest(seed, "quota", value), value),
    )
    quotas = {
        category: {
            split: int((base or {}).get(category, {}).get(split, 0))
            for split in SPLITS
        }
        for category in categories
    }
    for category in categories:
        used = sum(quotas[category].values())
        if used > int(category_counts[category]):
            raise ValueError(f"Base quota exceeds category count for {category!r}.")
    used_columns = {
        split: sum(quotas[category][split] for category in categories)
        for split in SPLITS
    }
    remaining_columns = {
        split: int(split_totals[split]) - used_columns[split] for split in SPLITS
    }
    if any(value < 0 for value in remaining_columns.values()):
        raise ValueError(
            f"Base quotas exceed split totals: base={used_columns}, targets={dict(split_totals)}."
        )
    remaining_rows = {
        category: int(category_counts[category]) - sum(quotas[category].values())
        for category in categories
    }
    total_remaining = sum(remaining_rows.values())
    if total_remaining != sum(remaining_columns.values()):
        raise ValueError(
            "Category quota margins do not close: "
            f"rows={total_remaining}, columns={sum(remaining_columns.values())}."
        )
    if total_remaining == 0:
        return quotas

    floors = {category: {split: 0 for split in SPLITS} for category in categories}
    row_residuals: dict[str, int] = {}
    column_residuals = dict(remaining_columns)
    fractions: dict[tuple[str, str], int] = {}
    for category in categories:
        row_total = remaining_rows[category]
        for split in SPLITS:
            numerator = row_total * remaining_columns[split]
            value = numerator // total_remaining
            floors[category][split] = value
            fractions[(category, split)] = numerator % total_remaining
            column_residuals[split] -= value
        row_residuals[category] = row_total - sum(floors[category].values())

    residual_capacities: dict[str, dict[str, int]] = {}
    for category in categories:
        split_order = sorted(
            SPLITS,
            key=lambda split: (
                -fractions[(category, split)],
                TIE_PRIORITY[split],
            ),
        )
        allowed = set(split_order[: row_residuals[category]])
        residual_capacities[category] = {
            split: int(split in allowed) for split in SPLITS
        }

    try:
        residual = _transport_counts(
            row_counts=row_residuals,
            column_counts=column_residuals,
            capacities=residual_capacities,
            row_order=categories,
        )
    except ValueError:
        residual_capacities = {
            category: {
                split: int(row_residuals[category] > 0) for split in SPLITS
            }
            for category in categories
        }
        residual = _transport_counts(
            row_counts=row_residuals,
            column_counts=column_residuals,
            capacities=residual_capacities,
            row_order=categories,
        )

    for category in categories:
        for split in SPLITS:
            quotas[category][split] += floors[category][split] + residual[category][split]
    _validate_quota_matrix(quotas, category_counts, split_totals)
    return quotas


def _validate_quota_matrix(
    quotas: Mapping[str, Mapping[str, int]],
    row_counts: Mapping[str, int],
    column_counts: Mapping[str, int],
) -> None:
    for category, expected in row_counts.items():
        actual = sum(int(quotas[category][split]) for split in SPLITS)
        if actual != int(expected):
            raise ValueError(
                f"Quota row mismatch for {category!r}: {actual} != {expected}."
            )
    for split, expected in column_counts.items():
        actual = sum(int(quotas[category][split]) for category in row_counts)
        if actual != int(expected):
            raise ValueError(f"Quota column mismatch for {split}: {actual} != {expected}.")


def _cwe_quotas(
    cwe_counts: Mapping[str, int],
    single_totals: Mapping[str, int],
    *,
    seed: int,
    minimum: Mapping[str, Mapping[str, int]] | None = None,
) -> dict[str, dict[str, int]]:
    base = {
        cwe: {
            split: int((minimum or {}).get(cwe, {}).get(split, 0))
            for split in SPLITS
        }
        for cwe in cwe_counts
    }
    ordered_cwes = sorted(
        cwe_counts,
        key=lambda cwe: (_stable_digest(seed, "cwe-coverage", cwe), cwe),
    )
    eval_coverage = Counter(
        {
            split: sum(base[cwe][split] > 0 for cwe in cwe_counts)
            for split in ("valid", "test")
        }
    )
    for cwe in ordered_cwes:
        count = int(cwe_counts[cwe])
        if count <= 0:
            raise ValueError(f"CWE {cwe} has invalid count {count}.")
        if sum(base[cwe].values()) > count:
            raise ValueError(f"Minimum quota exceeds count for CWE {cwe!r}.")
        if base[cwe]["train"] == 0:
            base[cwe]["train"] = 1
        remaining = count - sum(base[cwe].values())
        desired_eval_splits = 0 if count == 1 else 1 if count == 2 else 2
        missing_eval = [
            split for split in ("valid", "test") if base[cwe][split] == 0
        ]
        missing_eval.sort(
            key=lambda split: (
                eval_coverage[split],
                TIE_PRIORITY[split],
                _stable_digest(seed, "cwe-eval", cwe, split),
            )
        )
        already_covered = sum(base[cwe][split] > 0 for split in ("valid", "test"))
        to_add = min(remaining, max(desired_eval_splits - already_covered, 0))
        for split in missing_eval[:to_add]:
            base[cwe][split] += 1
            eval_coverage[split] += 1

    return _category_quotas(cwe_counts, single_totals, base=base, seed=seed)


def _load_release_metadata(
    dataset: DatasetDict,
    *,
    rare_project_threshold: int,
) -> tuple[dict[int, SampleMeta], dict[str, int]]:
    if set(dataset) != set(PUBLIC_INPUT_SPLITS):
        raise ValueError(
            f"Expected release DatasetDict splits {PUBLIC_INPUT_SPLITS}, found {sorted(dataset)}."
        )
    for split in PUBLIC_INPUT_SPLITS:
        missing = REQUIRED_COLUMNS - set(dataset[split].column_names)
        if missing:
            raise ValueError(f"Release split {split!r} is missing columns: {sorted(missing)}")

    raw: list[dict[str, Any]] = []
    for release_split, expected_label, info_column in (
        ("vul", True, "info_vul"),
        ("nonvul", False, "info_nonvul"),
    ):
        view = dataset[release_split].select_columns(
            ["id", "source_id", "project", "label", info_column]
        )
        for row in view:
            sample_id = int(row["id"])
            label = bool(row["label"])
            if label is not expected_label:
                raise ValueError(
                    f"Release split {release_split!r} contains id={sample_id} with label={label}."
                )
            source_id = str(row["source_id"])
            project = "" if row["project"] is None else str(row["project"])
            item: dict[str, Any] = {
                "sample_id": sample_id,
                "source_id": source_id,
                "source": _source_name(source_id),
                "project": project,
                "raw_project_key": _normalize_project(project),
                "label": label,
                "issue_class": "nonvul",
                "cwe_id": "",
                "risk_surface": "",
            }
            if label:
                issues = row["info_vul"]
                if not isinstance(issues, list) or not issues:
                    raise ValueError(f"Vul id={sample_id} has no info_vul issues.")
                if len(issues) == 1:
                    cwes = list(dict.fromkeys(_normalize_cwe(value) for value in issues[0]["cwe_id"]))
                    if len(cwes) != 1:
                        raise ValueError(
                            f"Single-issue vul id={sample_id} must have exactly one CWE, found {cwes}."
                        )
                    item["issue_class"] = "single"
                    item["cwe_id"] = cwes[0]
                else:
                    item["issue_class"] = "multi"
            else:
                annotations = row["info_nonvul"]
                if not isinstance(annotations, list) or len(annotations) != 1:
                    raise ValueError(
                        f"Non-vul id={sample_id} must have exactly one info_nonvul item."
                    )
                risk = str(annotations[0]["risk_surface"] or "").strip()
                if not risk:
                    raise ValueError(f"Non-vul id={sample_id} has an empty risk_surface.")
                item["risk_surface"] = risk
            raw.append(item)

    ids = [int(item["sample_id"]) for item in raw]
    if len(ids) != len(set(ids)):
        raise ValueError("Release contains duplicate sample ids.")
    source_ids = [str(item["source_id"]) for item in raw]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("Release contains duplicate source_ids.")

    project_counts = Counter(str(item["raw_project_key"]) for item in raw)
    metadata: dict[int, SampleMeta] = {}
    for item in raw:
        raw_key = str(item.pop("raw_project_key"))
        project_key = (
            raw_key
            if project_counts[raw_key] >= rare_project_threshold
            else "__rare__"
        )
        meta = SampleMeta(project_key=project_key, **item)
        metadata[meta.sample_id] = meta
    return metadata, dict(project_counts)


def _raw_label(value: Any, *, source_id: str) -> bool:
    if isinstance(value, bool):
        return value
    text = "" if value is None else str(value).strip().lower()
    if text in {"1", "1.0", "true"}:
        return True
    if text in {"0", "0.0", "false"}:
        return False
    raise ValueError(f"Invalid raw SecVulEval label {value!r} for {source_id}.")


def _type3_label(value: Any, *, path: Path, line_number: int) -> bool:
    text = "" if value is None else str(value).strip().lower()
    if text in {"vul", "1", "1.0", "true"}:
        return True
    if text in {"nonvul", "non-vul", "0", "0.0", "false"}:
        return False
    raise ValueError(f"Invalid Type-3 label {value!r} at {path}:{line_number}.")


def _load_dedup_lineage(paths: Sequence[Path]) -> LineageIndex:
    if not paths:
        raise ValueError("At least one dedup lineage file is required.")
    mapping: dict[str, str] = {}
    stage_by_source: dict[str, str] = {}
    for path_value in paths:
        path = Path(path_value)
        if not path.is_file():
            raise FileNotFoundError(path)
        stage = path.parent.name
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                source_id = str(record.get("source_id") or "")
                kept_source_id = str(record.get("kept_source_id") or "")
                if not source_id or not kept_source_id:
                    raise ValueError(
                        f"{path}:{line_number} has an incomplete source lineage edge."
                    )
                previous = mapping.get(source_id)
                if previous is not None and previous != kept_source_id:
                    raise ValueError(
                        f"Conflicting kept_source_id values for {source_id!r}: "
                        f"{previous!r} and {kept_source_id!r}."
                    )
                mapping[source_id] = kept_source_id
                stage_by_source[source_id] = stage
    index = LineageIndex(mapping=mapping, stage_by_source=stage_by_source)
    for source_id in mapping:
        index.resolve(source_id)
    return index


def _representative_edge(
    *,
    raw_left_source_id: str,
    raw_right_source_id: str,
    direct_type: str,
    origin: str,
    edge_key: str,
    metadata_by_source_id: Mapping[str, SampleMeta],
    lineage: LineageIndex,
    commit_id: str = "",
    function_name: str = "",
) -> tuple[ConstraintEdge | None, str]:
    left_source_id, left_stages = lineage.resolve(raw_left_source_id)
    right_source_id, right_stages = lineage.resolve(raw_right_source_id)
    left = metadata_by_source_id.get(left_source_id)
    right = metadata_by_source_id.get(right_source_id)
    if left is None or right is None:
        return None, "missing_release_endpoint"
    if left.sample_id == right.sample_id:
        return None, "lineage_self_loop"
    is_direct = not left_stages and not right_stages
    label_conflict = left.label is right.label
    constraint_type = direct_type if is_direct else "pair_lineage_leakage"
    return (
        ConstraintEdge(
            edge_id=f"{origin}:{edge_key}:{left.sample_id}->{right.sample_id}",
            constraint_type=constraint_type,
            origin=origin,
            left_id=left.sample_id,
            right_id=right.sample_id,
            commit_id=commit_id,
            function_name=function_name,
            lineage_representative=not is_direct,
            label_conflict=label_conflict,
            provenance_type=direct_type,
            raw_left_source_id=raw_left_source_id,
            raw_right_source_id=raw_right_source_id,
            resolved_left_source_id=left_source_id,
            resolved_right_source_id=right_source_id,
            left_lineage_stages=left_stages,
            right_lineage_stages=right_stages,
        ),
        "lineage_label_conflict" if label_conflict else (
            "direct_explicit" if is_direct else "lineage_representative"
        ),
    )


def _load_secvuleval_repair_edges(
    raw_path: Path,
    metadata: Mapping[int, SampleMeta],
    lineage: LineageIndex,
) -> tuple[list[ConstraintEdge], dict[str, int]]:
    if not raw_path.is_dir():
        raise FileNotFoundError(f"SecVulEval raw directory not found: {raw_path}")
    parquet_files = sorted(raw_path.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No SecVulEval parquet files found under {raw_path}")

    release_by_source_id = {meta.source_id: meta for meta in metadata.values()}
    raw_by_idx: dict[int, dict[str, Any]] = {}
    for path in parquet_files:
        required = {
            "idx",
            "commit_id",
            "is_vulnerable",
            "fixed_func_idx",
            "func_name",
        }
        table = pq.read_table(path, columns=sorted(required))
        for row in table.to_pylist():
            if row["idx"] is None:
                raise ValueError(f"SecVulEval raw row in {path} has no idx.")
            idx = int(row["idx"])
            if idx in raw_by_idx:
                raise ValueError(f"Duplicate SecVulEval raw idx={idx}.")
            source_id = f"SecVulEval/{path.name}#{idx}"
            raw_by_idx[idx] = {**row, "source_id": source_id}

    selected: dict[tuple[int, int], tuple[ConstraintEdge, str]] = {}
    status_counts: Counter[str] = Counter()
    for idx in sorted(raw_by_idx):
        row = raw_by_idx[idx]
        if not _raw_label(row["is_vulnerable"], source_id=row["source_id"]):
            continue
        fixed_value = row.get("fixed_func_idx")
        if fixed_value is None:
            continue
        fixed_idx = int(fixed_value)
        fixed_row = raw_by_idx.get(fixed_idx)
        if fixed_row is None:
            raise ValueError(
                f"SecVulEval idx={idx} references missing fixed_func_idx={fixed_idx}."
            )
        if _raw_label(fixed_row["is_vulnerable"], source_id=fixed_row["source_id"]):
            raise ValueError(
                f"SecVulEval idx={idx} fixed_func_idx={fixed_idx} is still vulnerable."
            )
        commit_id = str(row.get("commit_id") or "").strip()
        fixed_commit_id = str(fixed_row.get("commit_id") or "").strip()
        if not commit_id or commit_id != fixed_commit_id:
            raise ValueError(
                f"SecVulEval repair pair {idx}->{fixed_idx} has mismatched commit ids."
            )
        function_name = str(row.get("func_name") or "").strip()
        fixed_function_name = str(fixed_row.get("func_name") or "").strip()
        if function_name and fixed_function_name and function_name != fixed_function_name:
            raise ValueError(
                f"SecVulEval repair pair {idx}->{fixed_idx} has mismatched function names."
            )
        edge, status = _representative_edge(
            raw_left_source_id=str(row["source_id"]),
            raw_right_source_id=str(fixed_row["source_id"]),
            direct_type="secvuleval_fixed_pair",
            origin="SecVulEval",
            edge_key=f"{idx}->{fixed_idx}",
            metadata_by_source_id=release_by_source_id,
            lineage=lineage,
            commit_id=commit_id,
            function_name=function_name or fixed_function_name,
        )
        status_counts[status] += 1
        if edge is None:
            continue
        key = tuple(sorted((edge.left_id, edge.right_id)))
        previous = selected.get(key)
        if previous is None or (
            previous[0].lineage_representative and not edge.lineage_representative
        ):
            selected[key] = (edge, status)
    edges = [value[0] for _, value in sorted(selected.items())]
    status_counts["unique_release_edges"] = len(edges)
    status_counts["raw_pairs"] = sum(
        status_counts[key]
        for key in (
            "direct_explicit",
            "lineage_representative",
            "lineage_label_conflict",
            "lineage_self_loop",
            "missing_release_endpoint",
        )
    )
    return edges, dict(status_counts)


def _load_crossvul_pair_edges(
    raw_path: Path,
    metadata: Mapping[int, SampleMeta],
    lineage: LineageIndex,
) -> tuple[list[ConstraintEdge], dict[str, int]]:
    if not raw_path.is_dir():
        raise FileNotFoundError(f"CrossVul raw directory not found: {raw_path}")
    release_by_source_id = {meta.source_id: meta for meta in metadata.values()}
    selected: dict[tuple[int, int], tuple[ConstraintEdge, str]] = {}
    status_counts: Counter[str] = Counter()
    for path in sorted(raw_path.rglob("bad_*")):
        if not path.is_file():
            continue
        relative = path.relative_to(raw_path)
        if len(relative.parts) != 3:
            continue
        if relative.parts[1] not in {"c", "cpp", "cc"}:
            continue
        counterpart = path.with_name(f"good_{path.name[4:]}")
        if not counterpart.is_file():
            raise FileNotFoundError(
                f"CrossVul bad sample has no good counterpart: {path}"
            )
        left_source_id = f"CrossVul/{relative.as_posix()}"
        right_source_id = f"CrossVul/{counterpart.relative_to(raw_path).as_posix()}"
        edge, status = _representative_edge(
            raw_left_source_id=left_source_id,
            raw_right_source_id=right_source_id,
            direct_type="crossvul_bad_good_pair",
            origin="CrossVul",
            edge_key="/".join((*relative.parts[:-1], path.name[4:])),
            metadata_by_source_id=release_by_source_id,
            lineage=lineage,
        )
        status_counts[status] += 1
        if edge is None:
            continue
        key = tuple(sorted((edge.left_id, edge.right_id)))
        previous = selected.get(key)
        if previous is None or (
            previous[0].lineage_representative and not edge.lineage_representative
        ):
            selected[key] = (edge, status)
    edges = [value[0] for _, value in sorted(selected.items())]
    status_counts["unique_release_edges"] = len(edges)
    status_counts["raw_pairs"] = sum(
        status_counts[key]
        for key in (
            "direct_explicit",
            "lineage_representative",
            "lineage_label_conflict",
            "lineage_self_loop",
            "missing_release_endpoint",
        )
    )
    return edges, dict(status_counts)


def load_explicit_pair_edges_for_release(
    dataset: DatasetDict,
    *,
    secvuleval_raw_path: Path,
    crossvul_raw_path: Path,
    lineage_paths: Sequence[Path],
) -> tuple[list[ConstraintEdge], dict[str, dict[str, int]]]:
    """Resolve only benchmark-declared before/after pairs to release IDs.

    This deliberately excludes fixed-code equality, Type-3/near-clone edges,
    and whole-commit grouping.  It is the stable provenance boundary shared by
    split construction and post-review paired-counterpart removal.
    """

    if set(dataset) != set(SPLITS):
        raise ValueError("Pair resolution requires exactly train/valid/test.")
    metadata: dict[int, SampleMeta] = {}
    source_ids: set[str] = set()
    for split in SPLITS:
        part = dataset[split]
        missing = {"id", "source_id", "split", "label"} - set(part.column_names)
        if missing:
            raise ValueError(
                f"{split}: pair resolution is missing columns {sorted(missing)}."
            )
        for sample_id, source_id, row_split, label in zip(
            part["id"], part["source_id"], part["split"], part["label"], strict=True
        ):
            if not isinstance(sample_id, int) or isinstance(sample_id, bool):
                raise ValueError(f"{split}: pair resolution found a non-integer ID.")
            if sample_id in metadata:
                raise ValueError(f"Pair resolution found duplicate ID={sample_id}.")
            if not isinstance(source_id, str) or not source_id:
                raise ValueError(f"ID={sample_id} has an invalid source_id.")
            if source_id in source_ids:
                raise ValueError(
                    f"Pair resolution found duplicate source_id={source_id!r}."
                )
            if row_split != split:
                raise ValueError(
                    f"Pair resolution ID={sample_id} has split={row_split!r} in {split}."
                )
            if not isinstance(label, bool):
                raise ValueError(
                    f"Pair resolution ID={sample_id} has a non-boolean label."
                )
            source = _source_name(source_id)
            metadata[sample_id] = SampleMeta(
                sample_id=sample_id,
                source_id=source_id,
                source=source,
                project="",
                project_key="",
                label=label,
                issue_class="",
                cwe_id="",
                risk_surface="",
            )
            source_ids.add(source_id)

    lineage = _load_dedup_lineage(tuple(Path(path) for path in lineage_paths))
    secvuleval_edges, secvuleval_diagnostics = _load_secvuleval_repair_edges(
        Path(secvuleval_raw_path), metadata, lineage
    )
    crossvul_edges, crossvul_diagnostics = _load_crossvul_pair_edges(
        Path(crossvul_raw_path), metadata, lineage
    )
    return [*secvuleval_edges, *crossvul_edges], {
        "SecVulEval": secvuleval_diagnostics,
        "CrossVul": crossvul_diagnostics,
    }


def _load_fixed_code_exact_edges(
    dataset: DatasetDict,
) -> tuple[list[ConstraintEdge], dict[str, int]]:
    """Bind Vul repair targets to identical Non-vul rows already in Release.

    A spanning tree is sufficient when duplicate texts exist: every endpoint in
    the exact-text group is then forced into one atomic component without
    materializing a potentially quadratic complete bipartite graph.
    """

    nonvul = dataset["nonvul"].select_columns(["id", "code"])
    nonvul_by_digest: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for index, row in enumerate(nonvul):
        code = row["code"]
        if not isinstance(code, str):
            raise ValueError(f"Non-vul id={row['id']} has a non-string code value.")
        digest = hashlib.sha256(
            code.encode("utf-8", errors="surrogatepass")
        ).hexdigest()
        nonvul_by_digest[digest].append((int(row["id"]), index))

    candidate_vul: dict[str, list[tuple[int, str]]] = defaultdict(list)
    nonempty_fixed_code_rows = 0
    blank_fixed_code_rows = 0
    for row in dataset["vul"].select_columns(["id", "fixed_code"]):
        fixed_code = row["fixed_code"]
        if not isinstance(fixed_code, str):
            raise ValueError(f"Vul id={row['id']} has a non-string fixed_code value.")
        if not fixed_code.strip():
            blank_fixed_code_rows += 1
            continue
        nonempty_fixed_code_rows += 1
        digest = hashlib.sha256(
            fixed_code.encode("utf-8", errors="surrogatepass")
        ).hexdigest()
        if digest in nonvul_by_digest:
            candidate_vul[digest].append((int(row["id"]), fixed_code))

    edges: list[ConstraintEdge] = []
    matched_vul_ids: set[int] = set()
    matched_nonvul_ids: set[int] = set()
    exact_text_groups = 0
    many_to_many_groups = 0
    raw_pair_relationships = 0
    for digest in sorted(candidate_vul):
        vul_by_text: dict[str, list[int]] = defaultdict(list)
        for sample_id, fixed_code in candidate_vul[digest]:
            vul_by_text[fixed_code].append(sample_id)
        nonvul_by_text: dict[str, list[int]] = defaultdict(list)
        for sample_id, index in nonvul_by_digest[digest]:
            code = nonvul[index]["code"]
            if not isinstance(code, str):
                raise ValueError(f"Non-vul id={sample_id} has a non-string code value.")
            nonvul_by_text[code].append(sample_id)

        for text in sorted(set(vul_by_text) & set(nonvul_by_text)):
            vul_ids = sorted(vul_by_text[text])
            nonvul_ids = sorted(nonvul_by_text[text])
            exact_text_groups += 1
            raw_pair_relationships += len(vul_ids) * len(nonvul_ids)
            many_to_many_groups += len(vul_ids) > 1 or len(nonvul_ids) > 1
            matched_vul_ids.update(vul_ids)
            matched_nonvul_ids.update(nonvul_ids)

            anchor_vul = vul_ids[0]
            anchor_nonvul = nonvul_ids[0]
            endpoint_pairs = [
                *((anchor_vul, sample_id) for sample_id in nonvul_ids),
                *((sample_id, anchor_nonvul) for sample_id in vul_ids[1:]),
            ]
            for left_id, right_id in endpoint_pairs:
                edges.append(
                    ConstraintEdge(
                        edge_id=(
                            f"ReleaseFixedCode:{digest[:16]}:"
                            f"{left_id}->{right_id}"
                        ),
                        constraint_type="fixed_code_exact_leakage_guard",
                        origin="ReleaseFixedCode",
                        left_id=left_id,
                        right_id=right_id,
                    )
                )

    diagnostics = {
        "vul_rows": len(dataset["vul"]),
        "nonvul_rows": len(dataset["nonvul"]),
        "nonempty_fixed_code_rows": nonempty_fixed_code_rows,
        "blank_fixed_code_rows": blank_fixed_code_rows,
        "exact_text_groups": exact_text_groups,
        "many_to_many_groups": many_to_many_groups,
        "raw_pair_relationships": raw_pair_relationships,
        "matched_vul_rows": len(matched_vul_ids),
        "matched_nonvul_rows": len(matched_nonvul_ids),
        "unique_release_edges": len(edges),
    }
    return edges, diagnostics


def _load_type3_near_clone_edges(
    path: Path,
    metadata: Mapping[int, SampleMeta],
    lineage: LineageIndex,
) -> tuple[list[ConstraintEdge], dict[str, int]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    release_by_source_id = {meta.source_id: meta for meta in metadata.values()}
    selected: dict[tuple[int, int], tuple[ConstraintEdge, str]] = {}
    status_counts: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            status_counts["all_records"] += 1
            if record.get("tier") != "high_confidence":
                continue
            status_counts["high_confidence_records"] += 1
            expected_a = _type3_label(
                record.get("label_a"), path=path, line_number=line_number
            )
            expected_b = _type3_label(
                record.get("label_b"), path=path, line_number=line_number
            )
            if expected_a is expected_b:
                status_counts["high_confidence_same_label_skipped"] += 1
                continue
            source_id_a = str(record.get("source_id_a") or "")
            source_id_b = str(record.get("source_id_b") or "")
            if not source_id_a or not source_id_b:
                raise ValueError(f"{path}:{line_number} has an empty source_id.")
            key = tuple(sorted((source_id_a, source_id_b)))
            if key in seen:
                raise ValueError(f"{path}:{line_number} repeats Type-3 edge {key!r}.")
            seen.add(key)
            similarity = float(record["approx_minhash_jaccard"])
            length_ratio = float(record["length_ratio"])
            if similarity < 0.95 or length_ratio < 0.90:
                raise ValueError(
                    f"High-confidence Type-3 edge violates thresholds at {path}:{line_number}."
                )
            resolved_a, stages_a = lineage.resolve(source_id_a)
            resolved_b, stages_b = lineage.resolve(source_id_b)
            left = release_by_source_id.get(resolved_a)
            right = release_by_source_id.get(resolved_b)
            if left is None or right is None:
                status_counts["missing_release_endpoint"] += 1
                continue
            if left.sample_id == right.sample_id:
                status_counts["lineage_self_loop"] += 1
                continue
            is_direct = not stages_a and not stages_b
            if left.label is not expected_a or right.label is not expected_b:
                raise ValueError(
                    "Type-3 endpoint label changed while resolving dedup lineage at "
                    f"{path}:{line_number}: raw=({expected_a},{expected_b}), "
                    f"release=({left.label},{right.label})."
                )
            status = (
                "direct_high_confidence" if is_direct else "lineage_representative"
            )
            status_counts[status] += 1
            edge = ConstraintEdge(
                edge_id=(
                    f"Type3:{line_number}:{source_id_a}|{source_id_b}:"
                    f"{left.sample_id}->{right.sample_id}"
                ),
                constraint_type="near_clone_leakage_guard",
                origin="Type3",
                left_id=left.sample_id,
                right_id=right.sample_id,
                lineage_representative=not is_direct,
                similarity=similarity,
                length_ratio=length_ratio,
            )
            endpoint_key = tuple(sorted((left.sample_id, right.sample_id)))
            previous = selected.get(endpoint_key)
            if previous is None:
                selected[endpoint_key] = (edge, status)
                continue
            previous_edge = previous[0]
            if (
                edge.lineage_representative,
                -float(edge.similarity or 0.0),
                edge.edge_id,
            ) < (
                previous_edge.lineage_representative,
                -float(previous_edge.similarity or 0.0),
                previous_edge.edge_id,
            ):
                selected[endpoint_key] = (edge, status)

    edges = [value[0] for _, value in sorted(selected.items())]
    status_counts["unique_release_edges"] = len(edges)
    status_counts["unique_direct_edges"] = sum(
        not edge.lineage_representative for edge in edges
    )
    status_counts["unique_lineage_only_edges"] = sum(
        edge.lineage_representative for edge in edges
    )
    status_counts["collapsed_representative_duplicates"] = (
        status_counts["direct_high_confidence"]
        + status_counts["lineage_representative"]
        - len(edges)
    )
    status_counts["raw_pairs"] = sum(
        status_counts[key]
        for key in (
            "direct_high_confidence",
            "lineage_representative",
            "lineage_self_loop",
            "missing_release_endpoint",
        )
    )
    return edges, dict(status_counts)


def _build_atomic_components(
    edges: Sequence[ConstraintEdge],
    metadata: Mapping[int, SampleMeta],
) -> list[AtomicComponent]:
    parent: dict[int, int] = {}

    def find(value: int) -> int:
        root = parent.setdefault(value, value)
        while parent[root] != root:
            parent[root] = parent[parent[root]]
            root = parent[root]
        while parent[value] != value:
            next_value = parent[value]
            parent[value] = root
            value = next_value
        return root

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return
        if left_root < right_root:
            parent[right_root] = left_root
        else:
            parent[left_root] = right_root

    edge_ids: set[str] = set()
    for edge in edges:
        if edge.edge_id in edge_ids:
            raise ValueError(f"Duplicate constraint edge id={edge.edge_id!r}.")
        edge_ids.add(edge.edge_id)
        if edge.left_id == edge.right_id:
            raise ValueError(f"Self-loop constraint edge {edge.edge_id!r}.")
        if edge.left_id not in metadata or edge.right_id not in metadata:
            raise ValueError(f"Constraint edge {edge.edge_id!r} references an unknown id.")
        union(edge.left_id, edge.right_id)

    nodes_by_root: dict[int, set[int]] = defaultdict(set)
    edges_by_root: dict[int, list[ConstraintEdge]] = defaultdict(list)
    for sample_id in parent:
        nodes_by_root[find(sample_id)].add(sample_id)
    for edge in edges:
        edges_by_root[find(edge.left_id)].append(edge)

    components: list[AtomicComponent] = []
    for root in sorted(nodes_by_root):
        sample_ids = tuple(sorted(nodes_by_root[root]))
        component_edges = edges_by_root[root]
        component_id = f"atomic:{_id_digest(sample_ids)[:16]}"
        components.append(
            AtomicComponent(
                component_id=component_id,
                sample_ids=sample_ids,
                edge_ids=tuple(sorted(edge.edge_id for edge in component_edges)),
                constraint_types=tuple(
                    sorted({edge.constraint_type for edge in component_edges})
                ),
            )
        )
    return components


def _assign_exact_counts(
    sample_ids: Sequence[int],
    counts: Mapping[str, int],
    *,
    seed: int,
    namespace: str,
) -> dict[int, str]:
    if len(sample_ids) != sum(int(counts[split]) for split in SPLITS):
        raise ValueError(
            f"Assignment count mismatch for {namespace}: "
            f"ids={len(sample_ids)}, quotas={sum(counts.values())}."
        )
    ordered_ids = sorted(
        sample_ids,
        key=lambda sample_id: (
            _stable_digest(seed, namespace, "item", sample_id),
            sample_id,
        ),
    )
    slots = [
        (split, index)
        for split in SPLITS
        for index in range(int(counts[split]))
    ]
    slots.sort(
        key=lambda item: (
            _stable_digest(seed, namespace, "slot", item[0], item[1]),
            TIE_PRIORITY[item[0]],
            item[1],
        )
    )
    return {sample_id: slots[index][0] for index, sample_id in enumerate(ordered_ids)}


def _assign_partitioned_with_soft_balance(
    *,
    metadata: Mapping[int, SampleMeta],
    partitions: Mapping[str, Sequence[int]],
    partition_quotas: Mapping[str, Mapping[str, int]],
    assignments: dict[int, str],
    soft_targets: Sequence[tuple[Callable[[SampleMeta], str], Mapping[str, Mapping[str, int]], float]],
    soft_population: Callable[[SampleMeta], bool],
    seed: int,
    namespace: str,
) -> None:
    current: list[Counter[tuple[str, str]]] = [Counter() for _ in soft_targets]
    for sample_id, split in assignments.items():
        meta = metadata[sample_id]
        if not soft_population(meta):
            continue
        for index, (value, _, _) in enumerate(soft_targets):
            current[index][(value(meta), split)] += 1

    ordered_partitions = sorted(
        partitions,
        key=lambda partition: (
            len(partitions[partition]),
            _stable_digest(seed, namespace, "partition", partition),
            partition,
        ),
    )
    for partition in ordered_partitions:
        ids = [sample_id for sample_id in partitions[partition] if sample_id not in assignments]
        fixed_counts = Counter(
            assignments[sample_id]
            for sample_id in partitions[partition]
            if sample_id in assignments
        )
        remaining = {
            split: int(partition_quotas[partition][split]) - fixed_counts[split]
            for split in SPLITS
        }
        if any(value < 0 for value in remaining.values()):
            raise ValueError(
                f"Fixed assignments exceed partition quota for {partition!r}: {remaining}."
            )
        if sum(remaining.values()) != len(ids):
            raise ValueError(
                f"Partition {partition!r} does not close: ids={len(ids)}, quotas={remaining}."
            )

        category_frequencies = [
            Counter(value(metadata[sample_id]) for sample_id in ids)
            for value, _, _ in soft_targets
        ]
        ids.sort(
            key=lambda sample_id: (
                tuple(
                    frequencies[value(metadata[sample_id])]
                    for frequencies, (value, _, _) in zip(
                        category_frequencies, soft_targets, strict=True
                    )
                ),
                _stable_digest(seed, namespace, partition, sample_id),
                sample_id,
            )
        )
        for sample_id in ids:
            meta = metadata[sample_id]
            allowed = [split for split in SPLITS if remaining[split] > 0]
            if not allowed:
                raise ValueError(f"No remaining split capacity in partition {partition!r}.")

            def score(split: str) -> tuple[float, float, str]:
                soft_score = 0.0
                for index, (value, targets, weight) in enumerate(soft_targets):
                    category = value(meta)
                    target = int(targets[category][split])
                    deficit = target - current[index][(category, split)]
                    soft_score += weight * deficit / max(target, 1)
                capacity_score = remaining[split] / max(
                    int(partition_quotas[partition][split]), 1
                )
                return (
                    soft_score,
                    capacity_score,
                    _stable_digest(seed, namespace, partition, sample_id, split),
                )

            selected = max(allowed, key=score)
            assignments[sample_id] = selected
            remaining[selected] -= 1
            for index, (value, _, _) in enumerate(soft_targets):
                current[index][(value(meta), selected)] += 1


def _build_assignments(
    metadata: Mapping[int, SampleMeta],
    components: Sequence[AtomicComponent],
    *,
    seed: int,
    multi_eval_fraction: float,
) -> tuple[dict[int, str], dict[str, Any]]:
    if not 0.0 <= multi_eval_fraction <= 1.0:
        raise ValueError("multi_eval_fraction must be between 0 and 1.")
    vul_ids = [sample_id for sample_id, meta in metadata.items() if meta.label]
    nonvul_ids = [sample_id for sample_id, meta in metadata.items() if not meta.label]
    split_totals = _exact_ratio_counts(len(metadata))
    vul_totals = _exact_ratio_counts(len(vul_ids))
    nonvul_totals = _exact_ratio_counts(len(nonvul_ids))
    if any(
        split_totals[split] != vul_totals[split] + nonvul_totals[split]
        for split in SPLITS
    ):
        raise ValueError(
            "Independently rounded label quotas do not close to total quotas: "
            f"total={split_totals}, vul={vul_totals}, nonvul={nonvul_totals}."
        )

    single_ids = [sample_id for sample_id in vul_ids if metadata[sample_id].issue_class == "single"]
    multi_ids = [sample_id for sample_id in vul_ids if metadata[sample_id].issue_class == "multi"]
    multi_totals = {
        "valid": round(vul_totals["valid"] * multi_eval_fraction),
        "test": round(vul_totals["test"] * multi_eval_fraction),
        "train": 0,
    }
    multi_totals["train"] = len(multi_ids) - multi_totals["valid"] - multi_totals["test"]
    if any(value < 0 for value in multi_totals.values()):
        raise ValueError(
            f"Requested multi-issue enrichment is infeasible: {multi_totals}."
        )
    single_totals = {
        split: vul_totals[split] - multi_totals[split] for split in SPLITS
    }
    if sum(single_totals.values()) != len(single_ids) or any(
        value < 0 for value in single_totals.values()
    ):
        raise ValueError(
            f"Single-issue quotas are infeasible: {single_totals}, rows={len(single_ids)}."
        )

    simple_components: list[AtomicComponent] = []
    complex_components: list[AtomicComponent] = []
    for component in components:
        labels = Counter(metadata[sample_id].label for sample_id in component.sample_ids)
        if len(component.sample_ids) == 2 and labels == Counter({True: 1, False: 1}):
            simple_components.append(component)
        else:
            complex_components.append(component)

    assignments: dict[int, str] = {}
    for component in complex_components:
        for sample_id in component.sample_ids:
            assignments[sample_id] = "train"

    fixed_multi = sum(
        metadata[sample_id].issue_class == "multi"
        for sample_id in assignments
        if metadata[sample_id].label
    )
    if fixed_multi > multi_totals["train"]:
        raise ValueError(
            "Complex atomic groups exceed the train multi-issue quota: "
            f"{fixed_multi} > {multi_totals['train']}."
        )
    cwe_counts = Counter(metadata[sample_id].cwe_id for sample_id in single_ids)
    fixed_cwe_base: dict[str, dict[str, int]] = {
        cwe: {split: 0 for split in SPLITS} for cwe in cwe_counts
    }
    for sample_id, split in assignments.items():
        meta = metadata[sample_id]
        if meta.issue_class == "single":
            fixed_cwe_base[meta.cwe_id][split] += 1
    cwe_quotas = _cwe_quotas(
        cwe_counts,
        single_totals,
        seed=seed,
        minimum=fixed_cwe_base,
    )

    pair_targets = _exact_ratio_counts(len(simple_components))
    pair_by_vul: dict[int, AtomicComponent] = {}
    pair_strata: dict[str, list[int]] = defaultdict(list)
    for component in simple_components:
        vul_id = next(
            sample_id for sample_id in component.sample_ids if metadata[sample_id].label
        )
        if vul_id in pair_by_vul:
            raise ValueError(f"Atomic component endpoint is reused: id={vul_id}.")
        pair_by_vul[vul_id] = component
        meta = metadata[vul_id]
        stratum = "multi" if meta.issue_class == "multi" else f"single:{meta.cwe_id}"
        pair_strata[stratum].append(vul_id)
    pair_capacities: dict[str, dict[str, int]] = {}
    for stratum in pair_strata:
        if stratum == "multi":
            full_capacity = dict(multi_totals)
        else:
            full_capacity = dict(cwe_quotas[stratum.split(":", 1)[1]])
        fixed = Counter(
            assignments[sample_id]
            for component in complex_components
            for sample_id in component.sample_ids
            if metadata[sample_id].label
            and (
                (stratum == "multi" and metadata[sample_id].issue_class == "multi")
                or (
                    stratum.startswith("single:")
                    and metadata[sample_id].issue_class == "single"
                    and metadata[sample_id].cwe_id == stratum.split(":", 1)[1]
                )
            )
        )
        pair_capacities[stratum] = {
            split: full_capacity[split] - fixed[split] for split in SPLITS
        }
        if any(value < 0 for value in pair_capacities[stratum].values()):
            raise ValueError(
                f"Complex atomic groups exceed Vul stratum capacity for {stratum!r}."
            )
    pair_matrix = _transport_counts(
        row_counts={key: len(value) for key, value in pair_strata.items()},
        column_counts=pair_targets,
        capacities=pair_capacities,
        row_order=sorted(
            pair_strata,
            key=lambda value: (
                len(pair_strata[value]),
                _stable_digest(seed, "pair-stratum", value),
            ),
        ),
    )

    for stratum, ids in pair_strata.items():
        assigned = _assign_exact_counts(
            ids,
            pair_matrix[stratum],
            seed=seed,
            namespace=f"repair-pair:{stratum}",
        )
        for vul_id, split in assigned.items():
            assignments[vul_id] = split
            component = pair_by_vul[vul_id]
            nonvul_id = next(
                sample_id
                for sample_id in component.sample_ids
                if not metadata[sample_id].label
            )
            assignments[nonvul_id] = split

    source_counts = Counter(metadata[sample_id].source for sample_id in vul_ids)
    source_targets = _category_quotas(source_counts, vul_totals, seed=seed)
    project_counts = Counter(metadata[sample_id].project_key for sample_id in vul_ids)
    project_targets = _category_quotas(project_counts, vul_totals, seed=seed)
    vul_soft_targets = (
        (lambda meta: meta.source, source_targets, 1.0),
        (lambda meta: meta.project_key, project_targets, 0.25),
    )

    _assign_partitioned_with_soft_balance(
        metadata=metadata,
        partitions={"multi": multi_ids},
        partition_quotas={"multi": multi_totals},
        assignments=assignments,
        soft_targets=vul_soft_targets,
        soft_population=lambda meta: meta.label,
        seed=seed,
        namespace="vul-multi",
    )
    single_partitions = {
        cwe: [sample_id for sample_id in single_ids if metadata[sample_id].cwe_id == cwe]
        for cwe in cwe_counts
    }
    _assign_partitioned_with_soft_balance(
        metadata=metadata,
        partitions=single_partitions,
        partition_quotas=cwe_quotas,
        assignments=assignments,
        soft_targets=vul_soft_targets,
        soft_population=lambda meta: meta.label,
        seed=seed,
        namespace="vul-single-cwe",
    )

    fixed_nonvul = {
        sample_id: split
        for sample_id, split in assignments.items()
        if not metadata[sample_id].label
    }
    primary = lambda meta: f"{meta.risk_surface}\x1f{meta.source}"
    primary_counts = Counter(primary(metadata[sample_id]) for sample_id in nonvul_ids)
    primary_base = {
        category: {split: 0 for split in SPLITS} for category in primary_counts
    }
    for sample_id, split in fixed_nonvul.items():
        primary_base[primary(metadata[sample_id])][split] += 1
    primary_quotas = _category_quotas(
        primary_counts,
        nonvul_totals,
        base=primary_base,
        seed=seed,
    )
    project_counts_nonvul = Counter(
        metadata[sample_id].project_key for sample_id in nonvul_ids
    )
    project_base = {
        category: {split: 0 for split in SPLITS}
        for category in project_counts_nonvul
    }
    for sample_id, split in fixed_nonvul.items():
        project_base[metadata[sample_id].project_key][split] += 1
    project_targets_nonvul = _category_quotas(
        project_counts_nonvul,
        nonvul_totals,
        base=project_base,
        seed=seed,
    )
    nonvul_partitions = {
        category: [
            sample_id
            for sample_id in nonvul_ids
            if primary(metadata[sample_id]) == category
        ]
        for category in primary_counts
    }
    _assign_partitioned_with_soft_balance(
        metadata=metadata,
        partitions=nonvul_partitions,
        partition_quotas=primary_quotas,
        assignments=assignments,
        soft_targets=(
            (lambda meta: meta.project_key, project_targets_nonvul, 1.0),
        ),
        soft_population=lambda meta: not meta.label,
        seed=seed,
        namespace="nonvul-risk-source",
    )

    if set(assignments) != set(metadata):
        missing = sorted(set(metadata) - set(assignments))
        raise ValueError(f"Split assignment missed {len(missing)} ids; first={missing[:5]}.")
    diagnostics = {
        "targets": {
            "total": split_totals,
            "vul": vul_totals,
            "nonvul": nonvul_totals,
            "vul_single_issue": single_totals,
            "vul_multi_issue": multi_totals,
            "simple_atomic_components": pair_targets,
            "complex_atomic_components": {
                "train": len(complex_components),
                "valid": 0,
                "test": 0,
            },
        },
        "single_issue_cwe_quota": cwe_quotas,
        "nonvul_risk_source_quota": primary_quotas,
    }
    return assignments, diagnostics


def _distribution_by_split(
    metadata: Mapping[int, SampleMeta],
    assignments: Mapping[int, str],
    *,
    predicate: Callable[[SampleMeta], bool],
    value: Callable[[SampleMeta], str],
) -> dict[str, dict[str, int]]:
    result: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
    for sample_id, meta in metadata.items():
        if predicate(meta):
            result[assignments[sample_id]][value(meta)] += 1
    categories = sorted({category for counts in result.values() for category in counts})
    return {
        split: {category: result[split][category] for category in categories}
        for split in SPLITS
    }


def _distribution_balance_metrics(
    distribution: Mapping[str, Mapping[str, int]],
) -> dict[str, dict[str, float]]:
    categories = sorted(
        {category for split in SPLITS for category in distribution[split]}
    )
    overall = {
        category: sum(int(distribution[split].get(category, 0)) for split in SPLITS)
        for category in categories
    }
    overall_total = sum(overall.values())
    metrics: dict[str, dict[str, float]] = {}
    for split in SPLITS:
        split_total = sum(int(value) for value in distribution[split].values())
        differences = [
            abs(
                int(distribution[split].get(category, 0)) / max(split_total, 1)
                - overall[category] / max(overall_total, 1)
            )
            for category in categories
        ]
        metrics[split] = {
            "total_variation_distance": 0.5 * sum(differences),
            "max_absolute_percentage_point_difference": 100.0
            * max(differences, default=0.0),
        }
    return metrics


def _id_digest(ids: Iterable[int]) -> str:
    payload = "\n".join(str(value) for value in sorted(ids))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _physical_shards(path: Path) -> dict[str, Any]:
    files = sorted(path.rglob("*.arrow"))
    sizes = [file.stat().st_size for file in files]
    return {
        "files": len(files),
        "total_bytes": sum(sizes),
        "largest_bytes": max(sizes, default=0),
    }


def _build_summary(
    *,
    input_path: Path,
    output_path: Path,
    secvuleval_raw_path: Path,
    crossvul_raw_path: Path,
    type3_pairs_path: Path,
    lineage_paths: Sequence[Path],
    constraint_diagnostics: Mapping[str, Mapping[str, int]],
    metadata: Mapping[int, SampleMeta],
    assignments: Mapping[int, str],
    edges: Sequence[ConstraintEdge],
    components: Sequence[AtomicComponent],
    diagnostics: Mapping[str, Any],
    seed: int,
    multi_eval_fraction: float,
    rare_project_threshold: int,
    source_split_counts: Mapping[str, int],
) -> dict[str, Any]:
    counts = {
        split: {
            "total": sum(value == split for value in assignments.values()),
            "vul": sum(
                value == split and metadata[sample_id].label
                for sample_id, value in assignments.items()
            ),
            "nonvul": sum(
                value == split and not metadata[sample_id].label
                for sample_id, value in assignments.items()
            ),
        }
        for split in SPLITS
    }
    issue_counts = {
        split: {
            "single": sum(
                assignments[sample_id] == split and meta.issue_class == "single"
                for sample_id, meta in metadata.items()
            ),
            "multi": sum(
                assignments[sample_id] == split and meta.issue_class == "multi"
                for sample_id, meta in metadata.items()
            ),
        }
        for split in SPLITS
    }
    cwe_distribution = _distribution_by_split(
        metadata,
        assignments,
        predicate=lambda meta: meta.issue_class == "single",
        value=lambda meta: meta.cwe_id,
    )
    cwe_coverage = {
        split: sum(value > 0 for value in cwe_distribution[split].values())
        for split in SPLITS
    }
    risk_distribution = _distribution_by_split(
        metadata,
        assignments,
        predicate=lambda meta: not meta.label,
        value=lambda meta: meta.risk_surface,
    )
    source_distribution = _distribution_by_split(
        metadata,
        assignments,
        predicate=lambda meta: True,
        value=lambda meta: meta.source,
    )
    source_label_distribution = {
        label: _distribution_by_split(
            metadata,
            assignments,
            predicate=(lambda meta, expected=expected: meta.label is expected),
            value=lambda meta: meta.source,
        )
        for label, expected in (("vul", True), ("nonvul", False))
    }
    project_distribution = _distribution_by_split(
        metadata,
        assignments,
        predicate=lambda meta: True,
        value=lambda meta: meta.project_key,
    )
    edge_counts_by_type: dict[str, Counter[str]] = defaultdict(Counter)
    for edge in edges:
        edge_counts_by_type[edge.constraint_type][assignments[edge.left_id]] += 1
    cross_split_edges = [
        edge.edge_id
        for edge in edges
        if assignments[edge.left_id] != assignments[edge.right_id]
    ]
    component_counts = Counter(assignments[component.sample_ids[0]] for component in components)
    cross_split_components = [
        component.component_id
        for component in components
        if len({assignments[sample_id] for sample_id in component.sample_ids}) != 1
    ]
    component_size_counts = Counter(len(component.sample_ids) for component in components)
    edge_type_counts = Counter(edge.constraint_type for edge in edges)
    ids_by_split = {
        split: [sample_id for sample_id, value in assignments.items() if value == split]
        for split in SPLITS
    }
    return {
        "schema_version": SPLIT_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_role": "benchmark_split",
        "input": str(input_path.resolve()),
        "output": str(output_path.resolve()),
        "inputs": {
            "release_dataset": str(input_path.resolve()),
            "secvuleval_raw_metadata": str(secvuleval_raw_path.resolve()),
            "crossvul_raw_data": str(crossvul_raw_path.resolve()),
            "type3_scored_pairs": str(type3_pairs_path.resolve()),
            "dedup_lineage": [str(path.resolve()) for path in lineage_paths],
        },
        "policy": {
            "ratio": {"train": 0.8, "valid": 0.1, "test": 0.1},
            "seed": seed,
            "time_aware": False,
            "multi_issue": {
                "treated_as_separate_stratum": True,
                "cwe_used_for_balancing": False,
                "evaluation_target_fraction": multi_eval_fraction,
            },
            "single_issue_cwe": "coverage_first_then_frequency_proportional",
            "atomic_constraints": {
                "secvuleval_fixed_pair": "explicit same-commit before/after pair",
                "crossvul_bad_good_pair": "benchmark-provided bad/good pair",
                "pair_lineage_leakage": "raw pair endpoints resolved through dedup representatives; leakage guard only",
                "fixed_code_exact_leakage_guard": "Vul fixed_code exactly equals a Non-vul code; target leakage guard only",
                "near_clone_leakage_guard": "high-confidence cross-label near clone resolved through dedup lineage; not provenance",
            },
            "non_1v1n_atomic_components": "kept in train",
            "whole_commit_atomic": False,
            "nonvul_primary_strata": ["risk_surface", "source_dataset"],
            "nonvul_project_balance": "soft_margin",
            "rare_project_threshold": rare_project_threshold,
            "original_split_preserved_as": "source_split",
        },
        "rows": len(metadata),
        "counts": counts,
        "original_source_split_counts": dict(sorted(source_split_counts.items())),
        "vul_issue_counts": issue_counts,
        "single_issue_cwe": {
            "total_classes": len(next(iter(cwe_distribution.values()), {})),
            "coverage": cwe_coverage,
            "distribution": cwe_distribution,
        },
        "atomic_constraints": {
            "edges": len(edges),
            "edges_by_type": dict(sorted(edge_type_counts.items())),
            "unique_endpoint_relationships": len(
                {
                    tuple(sorted((edge.left_id, edge.right_id)))
                    for edge in edges
                }
            ),
            "constraint_diagnostics": {
                key: dict(value)
                for key, value in sorted(constraint_diagnostics.items())
            },
            "lineage_label_conflict_edges": sum(edge.label_conflict for edge in edges),
            "lineage_representative_edges": sum(
                edge.lineage_representative for edge in edges
            ),
            "edge_split_distribution": {
                constraint_type: {
                    split: edge_counts_by_type[constraint_type][split]
                    for split in SPLITS
                }
                for constraint_type in sorted(edge_counts_by_type)
            },
            "components": len(components),
            "rows": sum(len(component.sample_ids) for component in components),
            "component_size_counts": {
                str(size): count for size, count in sorted(component_size_counts.items())
            },
            "component_split_distribution": {
                split: component_counts[split] for split in SPLITS
            },
            "cross_split_edges": len(cross_split_edges),
            "cross_split_edge_ids": cross_split_edges,
            "cross_split_components": len(cross_split_components),
            "cross_split_component_ids": cross_split_components,
            "secvuleval_distinct_commits": len(
                {
                    edge.commit_id
                    for edge in edges
                    if edge.constraint_type == "secvuleval_fixed_pair"
                }
            ),
            "near_clone_raw_evidence_similarity": {
                "minimum": min(
                    (
                        edge.similarity
                        for edge in edges
                        if edge.constraint_type == "near_clone_leakage_guard"
                        and edge.similarity is not None
                    ),
                    default=None,
                ),
                "maximum": max(
                    (
                        edge.similarity
                        for edge in edges
                        if edge.constraint_type == "near_clone_leakage_guard"
                        and edge.similarity is not None
                    ),
                    default=None,
                ),
            },
        },
        "nonvul_risk_surface": risk_distribution,
        "source_distribution": source_distribution,
        "source_label_distribution": source_label_distribution,
        "project_balance": {
            "grouped_classes": len(project_distribution["train"]),
            "rare_rows": {
                split: int(project_distribution[split].get("__rare__", 0))
                for split in SPLITS
            },
            "missing_rows": {
                split: int(project_distribution[split].get("__missing__", 0))
                for split in SPLITS
            },
            "balance": _distribution_balance_metrics(project_distribution),
        },
        "balance_metrics": {
            "nonvul_risk_surface": _distribution_balance_metrics(risk_distribution),
            "source_dataset": _distribution_balance_metrics(source_distribution),
            "vul_source_dataset": _distribution_balance_metrics(
                source_label_distribution["vul"]
            ),
            "nonvul_source_dataset": _distribution_balance_metrics(
                source_label_distribution["nonvul"]
            ),
        },
        "targets": diagnostics["targets"],
        "split_id_sha256": {
            split: _id_digest(ids_by_split[split]) for split in SPLITS
        },
        "columns": list(OUTPUT_COLUMNS),
        "validation": {
            "row_count_closed": sum(value["total"] for value in counts.values()) == len(metadata),
            "ids_unique": len(set(assignments)) == len(metadata),
            "splits_disjoint": sum(len(value) for value in ids_by_split.values())
            == len(set().union(*(set(value) for value in ids_by_split.values()))),
            "target_counts_exact": all(
                counts[split][key] == diagnostics["targets"][key][split]
                for split in SPLITS
                for key in ("total", "vul", "nonvul")
            ),
            "multi_issue_targets_exact": all(
                issue_counts[split]["multi"]
                == diagnostics["targets"]["vul_multi_issue"][split]
                for split in SPLITS
            ),
            "atomic_constraints_closed": not cross_split_edges
            and not cross_split_components,
            "train_cwe_coverage_complete": cwe_coverage["train"]
            == len(next(iter(cwe_distribution.values()), {})),
            "round_trip": False,
        },
    }


def _materialize_dataset(
    dataset: DatasetDict,
    assignments: Mapping[int, str],
    *,
    seed: int,
) -> DatasetDict:
    combined = concatenate_datasets([dataset["vul"], dataset["nonvul"]])
    combined_ids = [int(value) for value in combined["id"]]
    id_to_index = {sample_id: index for index, sample_id in enumerate(combined_ids)}
    if len(id_to_index) != len(combined_ids):
        raise ValueError("Cannot materialize split dataset with duplicate ids.")
    renamed = combined.rename_column("split", "source_split")
    outputs: dict[str, Dataset] = {}
    for split in SPLITS:
        ids = [sample_id for sample_id, value in assignments.items() if value == split]
        ids.sort(
            key=lambda sample_id: (
                _stable_digest(seed, "output-row", split, sample_id),
                sample_id,
            )
        )
        subset = renamed.select([id_to_index[sample_id] for sample_id in ids])
        subset = subset.add_column("split", [split] * len(ids))
        outputs[split] = subset.select_columns(OUTPUT_COLUMNS)
    return DatasetDict(outputs)


def _validate_reloaded(
    dataset: DatasetDict,
    metadata: Mapping[int, SampleMeta],
    assignments: Mapping[int, str],
    components: Sequence[AtomicComponent],
) -> None:
    if tuple(dataset.keys()) != SPLITS:
        raise ValueError(f"Round-trip split keys changed: {tuple(dataset.keys())}.")
    seen: set[int] = set()
    observed: dict[int, str] = {}
    for split in SPLITS:
        part = dataset[split]
        if tuple(part.column_names) != OUTPUT_COLUMNS:
            raise ValueError(f"Round-trip columns changed for {split}: {part.column_names}.")
        if set(part["split"]) != {split}:
            raise ValueError(f"Row split values disagree with DatasetDict key {split}.")
        for sample_id in part["id"]:
            value = int(sample_id)
            if value in seen:
                raise ValueError(f"Round-trip duplicate id={value}.")
            seen.add(value)
            observed[value] = split
    if seen != set(metadata):
        raise ValueError("Round-trip ids do not close to the input Release.")
    if observed != dict(assignments):
        raise ValueError("Round-trip assignments changed.")
    for component in components:
        if len({observed[sample_id] for sample_id in component.sample_ids}) != 1:
            raise ValueError(
                f"Round-trip split broke atomic component {component.component_id}."
            )


def build_release_splits(
    *,
    input_path: Path,
    output_path: Path,
    secvuleval_raw_path: Path,
    crossvul_raw_path: Path,
    type3_pairs_path: Path,
    lineage_paths: Sequence[Path],
    seed: int = 20260807,
    multi_eval_fraction: float = DEFAULT_MULTI_EVAL_FRACTION,
    rare_project_threshold: int = DEFAULT_RARE_PROJECT_THRESHOLD,
    max_shard_size: str = "128MB",
) -> dict[str, Any]:
    input_path = Path(input_path)
    output_path = Path(output_path)
    secvuleval_raw_path = Path(secvuleval_raw_path)
    crossvul_raw_path = Path(crossvul_raw_path)
    type3_pairs_path = Path(type3_pairs_path)
    lineage_paths = tuple(Path(path) for path in lineage_paths)
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    if output_path.exists():
        raise FileExistsError(
            f"Split output already exists; refusing to overwrite: {output_path}"
        )
    if rare_project_threshold < 1:
        raise ValueError("rare_project_threshold must be at least 1.")

    loaded = load_from_disk(str(input_path))
    if not isinstance(loaded, DatasetDict):
        raise ValueError(f"Expected a DatasetDict at {input_path}.")
    metadata, _ = _load_release_metadata(
        loaded,
        rare_project_threshold=rare_project_threshold,
    )
    source_split_counts = Counter(
        str(value)
        for release_split in PUBLIC_INPUT_SPLITS
        for value in loaded[release_split]["split"]
    )
    lineage = _load_dedup_lineage(lineage_paths)
    secvuleval_edges, secvuleval_diagnostics = _load_secvuleval_repair_edges(
        secvuleval_raw_path,
        metadata,
        lineage,
    )
    crossvul_edges, crossvul_diagnostics = _load_crossvul_pair_edges(
        crossvul_raw_path,
        metadata,
        lineage,
    )
    fixed_code_edges, fixed_code_diagnostics = _load_fixed_code_exact_edges(loaded)
    type3_edges, type3_diagnostics = _load_type3_near_clone_edges(
        type3_pairs_path,
        metadata,
        lineage,
    )
    edges = [
        *secvuleval_edges,
        *crossvul_edges,
        *fixed_code_edges,
        *type3_edges,
    ]
    components = _build_atomic_components(edges, metadata)
    assignments, diagnostics = _build_assignments(
        metadata,
        components,
        seed=seed,
        multi_eval_fraction=multi_eval_fraction,
    )
    output_dataset = _materialize_dataset(loaded, assignments, seed=seed)
    summary = _build_summary(
        input_path=input_path,
        output_path=output_path,
        secvuleval_raw_path=secvuleval_raw_path,
        crossvul_raw_path=crossvul_raw_path,
        type3_pairs_path=type3_pairs_path,
        lineage_paths=lineage_paths,
        constraint_diagnostics={
            "SecVulEval": secvuleval_diagnostics,
            "CrossVul": crossvul_diagnostics,
            "ReleaseFixedCode": fixed_code_diagnostics,
            "Type3": type3_diagnostics,
        },
        metadata=metadata,
        assignments=assignments,
        edges=edges,
        components=components,
        diagnostics=diagnostics,
        seed=seed,
        multi_eval_fraction=multi_eval_fraction,
        rare_project_threshold=rare_project_threshold,
        source_split_counts=source_split_counts,
    )
    failed = [key for key, value in summary["validation"].items() if key != "round_trip" and not value]
    if failed:
        raise ValueError(f"Pre-save split validation failed: {failed}.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(prefix=f".{output_path.name}.", dir=output_path.parent))
    staged = temp_root / output_path.name
    try:
        output_dataset.save_to_disk(str(staged), max_shard_size=max_shard_size)
        reloaded = load_from_disk(str(staged))
        if not isinstance(reloaded, DatasetDict):
            raise ValueError("Split output did not round-trip as DatasetDict.")
        _validate_reloaded(reloaded, metadata, assignments, components)
        summary["validation"]["round_trip"] = True
        summary["physical_shards"] = _physical_shards(staged)
        (staged / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(staged, output_path)
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)
    return summary
