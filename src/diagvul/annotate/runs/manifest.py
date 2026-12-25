from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, is_dataclass
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

from diagvul.annotate.config import AnnotateConfig
from diagvul.annotate.modes import LABEL_FILTERS, label_matches
from diagvul.annotate.runs.artifact_io import json_default
from diagvul.common.resources import resource_path


def sanitized_config_payload(config: AnnotateConfig) -> dict[str, Any]:
    raw = asdict(config) if is_dataclass(config) else vars(config).copy()

    def sanitize(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                str(key): sanitize(item)
                for key, item in value.items()
                if str(key) not in {"api_key_value", "api_key"}
            }
        if isinstance(value, (list, tuple)):
            return [sanitize(item) for item in value]
        if isinstance(value, Path):
            return str(value)
        return value

    return sanitize(raw)


def config_fingerprint(config: AnnotateConfig) -> str:
    encoded = json.dumps(
        sanitized_config_payload(config),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=json_default,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def annotation_contract_fingerprint() -> str:
    """Fingerprint executable annotate semantics and every rendered agent prompt."""
    source_root = Path(__file__).resolve().parents[1]
    prompt_root = resource_path("prompts/annotate")
    if not source_root.is_dir() or not prompt_root.is_dir():
        raise FileNotFoundError(
            "Cannot fingerprint annotation contract: annotate source or prompt "
            "directory is missing."
        )
    paths = sorted(
        [(f"diagvul/annotate/{path.relative_to(source_root).as_posix()}", path)
         for path in source_root.rglob("*.py")]
        + [(f"prompts/annotate/{path.name}", path)
           for path in prompt_root.iterdir() if path.is_file()]
    )
    if not paths:
        raise FileNotFoundError(
            "Cannot fingerprint annotation contract: annotate source and prompts are missing."
        )
    digest = hashlib.sha256()
    for relative, path in paths:
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return f"sha256:{digest.hexdigest()}"


def cwe_artifact_fingerprint(config: AnnotateConfig) -> str | None:
    cwe = getattr(config, "cwe", None)
    if cwe is None or cwe.method != "retrieval":
        return None
    root = Path(cwe.artifacts_dir)
    relatives = (
        "cwe_text.jsonl",
        "cwe_meta.json",
        "cwe_graph.json",
        "cwe_semantic_embeddings.npz",
        "build_summary.json",
        "bm25/index.json",
    )
    digest = hashlib.sha256()
    for relative in relatives:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"CWE artifact fingerprint input missing: {path}")
        digest.update(relative.encode("utf-8"))
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def git_provenance() -> dict[str, Any]:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Cannot capture Git provenance: {exc}") from exc
    return {"git_sha": sha, "git_dirty": bool(status.strip())}


def build_run_config(
    *,
    run_id: str,
    config: AnnotateConfig,
    workflow_mode: str,
    label_filter: str,
    start: int,
    limit: int | None,
    shard_size: int,
    max_shards: int | None,
    max_workers: int | None,
    trace_output: Path | None,
    agent_io_mode: str,
) -> dict[str, Any]:
    provenance = git_provenance()
    artifact_fingerprint = (
        None if label_filter == "nonvul" else cwe_artifact_fingerprint(config)
    )
    return {
        "schema_version": "flow4.annotation_run_config.v2",
        "run_id": run_id,
        "dataset": str(config.input_path),
        "workflow_mode": workflow_mode,
        "label_filter": label_filter,
        "nonvul_assessment_mode": config.runtime.nonvul_assessment_mode,
        "start": start,
        "limit": limit,
        "shard_size": shard_size,
        "max_shards": max_shards,
        "max_workers": max_workers,
        "trace_output": str(trace_output) if trace_output else None,
        "agent_io_mode": agent_io_mode,
        **provenance,
        "config_fingerprint": config_fingerprint(config),
        "annotation_contract_fingerprint": annotation_contract_fingerprint(),
        "cwe_artifact_fingerprint": artifact_fingerprint,
    }


def assert_resume_config_compatible(
    *,
    existing: dict[str, Any],
    current: dict[str, Any],
) -> None:
    checked_keys = {
        "dataset",
        "workflow_mode",
        "label_filter",
        "start",
        "limit",
        "shard_size",
        "max_shards",
        "agent_io_mode",
        "config_fingerprint",
        "annotation_contract_fingerprint",
        "cwe_artifact_fingerprint",
    }
    mismatches = {
        key: {"existing": existing.get(key), "current": current.get(key)}
        for key in sorted(checked_keys)
        if existing.get(key) != current.get(key)
    }
    if mismatches:
        raise ValueError(
            "Cannot resume diagvul annotate run-batch with a different run configuration "
            "or annotation contract: "
            f"{mismatches}. Use a new --run-id for a different run."
        )


def build_manifest(
    *,
    dataset: Any,
    run_id: str,
    start: int,
    limit: int | None,
    label_filter: str,
    shard_size: int,
    max_shards: int | None,
) -> list[dict[str, Any]]:
    if start < 0:
        raise ValueError(f"start must be >= 0, got {start}.")
    if shard_size < 1:
        raise ValueError(f"shard_size must be >= 1, got {shard_size}.")
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1 when set, got {limit}.")
    if max_shards is not None and max_shards < 1:
        raise ValueError(f"max_shards must be >= 1 when set, got {max_shards}.")
    if label_filter not in LABEL_FILTERS:
        raise ValueError(f"Unsupported label_filter: {label_filter}")
    if start >= dataset.num_rows:
        raise ValueError(f"start={start} is outside dataset rows={dataset.num_rows}.")

    manifest: list[dict[str, Any]] = []
    selected = 0
    max_selected = shard_size * max_shards if max_shards is not None else None
    for row_index in range(start, dataset.num_rows):
        row = dict(dataset[row_index])
        if not label_matches(row, label_filter):
            continue
        if limit is not None and selected >= limit:
            break
        if max_selected is not None and selected >= max_selected:
            break
        raw_sample_id = row.get("id")
        sample_id = "" if raw_sample_id is None else str(raw_sample_id)
        if not sample_id:
            raise ValueError(f"Dataset row {row_index} has an empty id.")
        manifest.append(
            {
                "schema_version": "flow4.annotation_run_manifest_item.v1",
                "run_id": run_id,
                "shard_id": selected // shard_size,
                "row_index": row_index,
                "sample_id": sample_id,
                "label": bool(row.get("label")),
                "split": str(row.get("split") or ""),
                "source_id": str(row.get("source_id") or ""),
            }
        )
        selected += 1

    if not manifest:
        raise ValueError(
            f"No rows selected from dataset start={start}, limit={limit}, "
            f"label_filter={label_filter}."
        )
    sample_ids = [item["sample_id"] for item in manifest]
    duplicate_ids = sorted(
        sample_id
        for sample_id, count in Counter(sample_ids).items()
        if count > 1
    )
    if duplicate_ids:
        raise ValueError(
            "diagvul annotate run-batch requires unique sample ids, got duplicates: "
            f"{duplicate_ids[:20]}"
        )
    return manifest


def group_manifest_by_shard(
    manifest: list[dict[str, Any]],
) -> list[tuple[int, list[dict[str, Any]]]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in manifest:
        grouped[int(item["shard_id"])].append(item)
    return [(shard_id, grouped[shard_id]) for shard_id in sorted(grouped)]


def load_shard_rows(dataset: Any, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in items:
        row_index = int(item["row_index"])
        row = dict(dataset[row_index])
        sample_id = str(row.get("id"))
        if sample_id != str(item["sample_id"]):
            raise ValueError(
                f"Dataset row changed for row_index={row_index}: "
                f"manifest sample_id={item['sample_id']}, dataset sample_id={sample_id}."
            )
        rows.append(row)
    return rows
