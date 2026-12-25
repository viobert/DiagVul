from __future__ import annotations

from collections import Counter
import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
from typing import Any, Mapping, Sequence

from datasets import Dataset, DatasetDict, load_from_disk

from diagvul.split.pipeline import ConstraintEdge, load_explicit_pair_edges_for_release
from diagvul.split.validation import (
    SPLITS,
    dataset_counts,
    validate_round_trip,
)


RELEASE_V2_SCHEMA_VERSION = "diagvul.release_v2.dq_pair_filter.v2"
RELEASE_V2_SUMMARY_SCHEMA_VERSION = "diagvul.release_v2.dq_pair_filter_summary.v2"
RELEASE_V2_LEDGER_SCHEMA_VERSION = "diagvul.release_v2.change_ledger.v2"
AUDIT_COMPLETION_SCHEMA_VERSION = (
    "diagvul.manual_audit.snippet_v3.publish_completion.v2"
)
AUDIT_RELEASE_SCHEMA_VERSION = "diagvul.manual_audit.release_manifest.v2"
AUDIT_COHORTS = ("test", "valid", "train")
DISPOSITIONS = frozenset({"A", "B", "C", "D", "Q"})
DROP_DISPOSITIONS = frozenset({"D", "Q"})
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
PUBLICATION_RULE = (
    "release_v2 is complete only when release_manifest.json exists and its "
    "summary, change-ledger, audit-lineage, explicit-pair evidence, and "
    "dataset-artifact hashes validate"
)

_GLOBAL_FIELDS = {
    "schema_version",
    "status",
    "publish_transaction_id",
    "adjudication_manifest_sha256",
    "campaign_input_seal_sha256",
    "terminal_route_claim_sha256",
    "outputs",
    "raw_train_preflight",
    "terminal_quarantine",
    "publication_rule",
}
_COMMON_RELEASE_FIELDS = {
    "schema_version",
    "split",
    "terminal_quarantine",
    "publish_transaction_id",
    "adjudication_manifest_sha256",
    "campaign_input_seal_sha256",
    "terminal_cutoff_policy_sha256",
    "terminal_route_claim_sha256",
    "manual_review_integrity",
    "artifact_sha256",
}
_EVAL_RELEASE_FIELDS = _COMMON_RELEASE_FIELDS | {
    "current_view",
    "current_count",
    "current_ids_sha256_sorted",
    "target_count",
    "target_ids_sha256_sorted",
    "v2_inherited_count",
    "v2_inherited_ids_sha256_sorted",
    "release_partitions",
}
_TRAIN_RELEASE_FIELDS = _COMMON_RELEASE_FIELDS | {
    "sample_count",
    "usable_candidate_count",
    "sample_ids_sha256_sorted",
    "raw_train_preflight",
}
_EVAL_ARTIFACT_NAMES = {
    "current_adjudicated_results.jsonl",
    "targeted_snippet_reaudit_results.jsonl",
    "current_sample_index.jsonl",
    "current_audit_summary.json",
}
_TRAIN_ARTIFACT_NAMES = {
    "final_adjudicated_results.jsonl",
    "usable_candidates.jsonl",
    "sample_index.jsonl",
    "audit_summary.json",
}
_RESULT_ARTIFACT = {
    "test": "current_adjudicated_results.jsonl",
    "valid": "current_adjudicated_results.jsonl",
    "train": "final_adjudicated_results.jsonl",
}
_OUTPUT_METADATA_NAMES = {
    "summary.json",
    "change_ledger.jsonl",
    "release_manifest.json",
}
_RELEASE_MANIFEST_FIELDS = {
    "schema_version",
    "status",
    "input_dataset",
    "input_dataset_artifact",
    "output_dataset",
    "output_dataset_artifact",
    "policy",
    "frozen_contract",
    "manual_audit_completion_manifest",
    "manual_audit_completion_manifest_sha256",
    "manual_audit_publish_transaction_id",
    "manual_audit_releases",
    "explicit_pair_evidence",
    "deleted",
    "artifacts_sha256",
    "validation",
    "publication_rule",
}
_VALIDATION_FIELDS = {
    "audit_global_manifest",
    "audit_release_manifests",
    "audit_artifact_hashes",
    "audit_id_split_label_identity",
    "input_ids_unique",
    "explicit_pair_sources_match_release_v1_summary",
    "explicit_pair_evidence_reanchored",
    "audit_dq_set_unique_and_closed",
    "paired_nonvul_set_unique_and_closed",
    "triggered_pair_records_match_frozen_contract",
    "final_deletion_union_unique_and_closed",
    "difference_is_exactly_frozen_union",
    "retained_rows_unchanged",
    "round_trip",
}


@dataclass(frozen=True)
class AuditDecision:
    sample_id: int
    split: str
    expected_label: bool
    release_disposition: str
    terminal_quarantine: bool
    audit_artifact: str
    audit_artifact_sha256: str


@dataclass(frozen=True)
class AuditRelease:
    split: str
    directory: Path
    release_manifest_path: Path
    release_manifest_sha256: str
    result_artifact_path: Path
    result_artifact_sha256: str
    decisions: Mapping[int, AuditDecision]


@dataclass(frozen=True)
class AuditPublication:
    completion_manifest_path: Path
    completion_manifest_sha256: str
    publish_transaction_id: str
    releases: Mapping[str, AuditRelease]


@dataclass(frozen=True)
class FileSnapshot:
    data: bytes
    sha256: str
    device: int
    inode: int
    size: int


def _read_regular_snapshot(path: Path, label: str) -> FileSnapshot:
    """Read, identify, and hash one regular-file snapshot without reopening it."""

    flags = os.O_RDONLY
    flags |= getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"Cannot open regular {label}: {path}: {exc}") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{label} is not a regular file: {path}")
        chunks: list[bytes] = []
        while True:
            block = os.read(descriptor, 1024 * 1024)
            if not block:
                break
            chunks.append(block)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    identity_before = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )
    identity_after = (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    )
    if identity_before != identity_after:
        raise ValueError(f"{label} changed while it was being read: {path}")
    try:
        current = os.stat(path, follow_symlinks=False)
    except OSError as exc:
        raise ValueError(f"{label} disappeared after it was read: {path}") from exc
    if (
        not stat.S_ISREG(current.st_mode)
        or (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns)
        != identity_after
    ):
        raise ValueError(f"{label} path changed while it was being read: {path}")
    data = b"".join(chunks)
    if len(data) != after.st_size:
        raise ValueError(f"{label} byte count changed while it was being read: {path}")
    return FileSnapshot(
        data=data,
        sha256=hashlib.sha256(data).hexdigest(),
        device=after.st_dev,
        inode=after.st_ino,
        size=after.st_size,
    )


def _id_digest(ids: set[int] | list[int] | tuple[int, ...]) -> str:
    return hashlib.sha256("\n".join(map(str, sorted(ids))).encode()).hexdigest()


def _require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest.")
    return value


def _require_exact_fields(value: Any, fields: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object.")
    if set(value) != fields:
        missing = sorted(fields - set(value))
        unexpected = sorted(set(value) - fields)
        raise ValueError(
            f"{label} field allowlist mismatch: missing={missing}, "
            f"unexpected={unexpected}."
        )
    return value


def _parse_json_object(snapshot: FileSnapshot, path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(snapshot.data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read {label} at {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return value


def _parse_jsonl(snapshot: FileSnapshot, path: Path, label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        text = snapshot.data.decode("utf-8")
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(
                    f"{label} line {line_number} must be a JSON object."
                )
            rows.append(value)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON in {label} at {path}: {exc}") from exc
    return rows


def _verify_snapshot_anchors(anchors: Mapping[Path, str], label: str) -> None:
    for path, expected_hash in anchors.items():
        fresh = _read_regular_snapshot(path, f"{label} anchor")
        if fresh.sha256 != expected_hash:
            raise ValueError(f"{label} changed after its validated snapshot: {path}")


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    ).encode("utf-8")


def _write_exclusive(path: Path, data: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_CLOEXEC", 0)
    descriptor = os.open(path, flags, 0o644)
    try:
        view = memoryview(data)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError(f"Short write for {path}")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_rename_no_replace(source: Path, destination: Path) -> None:
    """Atomically install a directory while refusing every existing target."""

    if os.name != "posix":
        raise RuntimeError("Atomic no-clobber publication requires POSIX renameat2.")
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise RuntimeError("renameat2 is unavailable; refusing an unsafe publication.")
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    at_fdcwd = -100
    rename_noreplace = 1
    result = renameat2(
        at_fdcwd,
        os.fsencode(source),
        at_fdcwd,
        os.fsencode(destination),
        rename_noreplace,
    )
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number == errno.EEXIST:
        raise FileExistsError(
            error_number,
            f"Atomic publication target already exists: {destination}",
            str(destination),
        )
    raise OSError(error_number, os.strerror(error_number), str(destination))


def _resolve_manifest_directory(manifest_path: Path, declared: Any, split: str) -> Path:
    if not isinstance(declared, str) or not declared.strip():
        raise ValueError(f"{split}: audit output directory must be a non-empty string.")
    relative = Path(declared)
    if relative.is_absolute():
        candidates = [relative]
    else:
        if ".." in relative.parts:
            raise ValueError(f"{split}: unsafe audit output directory: {declared!r}.")
        candidates = [anchor / relative for anchor in manifest_path.parent.parents]
        candidates.insert(0, manifest_path.parent / relative)

    existing: dict[Path, Path] = {}
    for candidate in candidates:
        if candidate.is_dir() and not candidate.is_symlink():
            resolved = candidate.resolve(strict=True)
            existing.setdefault(resolved, candidate)
    if len(existing) != 1:
        raise ValueError(
            f"{split}: audit output directory resolves to {len(existing)} existing "
            f"locations; expected exactly one for {declared!r}."
        )
    return next(iter(existing))


def _validate_release_manifest(
    *,
    release: dict[str, Any],
    split: str,
    global_manifest: dict[str, Any],
) -> set[str]:
    expected_fields = _EVAL_RELEASE_FIELDS if split in {"test", "valid"} else _TRAIN_RELEASE_FIELDS
    _require_exact_fields(release, expected_fields, f"{split} release manifest")
    common_identity = {
        "schema_version": AUDIT_RELEASE_SCHEMA_VERSION,
        "split": split,
        "publish_transaction_id": global_manifest["publish_transaction_id"],
        "adjudication_manifest_sha256": global_manifest[
            "adjudication_manifest_sha256"
        ],
        "campaign_input_seal_sha256": global_manifest[
            "campaign_input_seal_sha256"
        ],
        "terminal_route_claim_sha256": global_manifest[
            "terminal_route_claim_sha256"
        ],
    }
    for key, expected in common_identity.items():
        if release.get(key) != expected:
            raise ValueError(f"{split}: release lineage mismatch for {key}.")

    expected_artifacts = (
        _EVAL_ARTIFACT_NAMES if split in {"test", "valid"} else _TRAIN_ARTIFACT_NAMES
    )
    artifacts = release.get("artifact_sha256")
    if not isinstance(artifacts, dict) or set(artifacts) != expected_artifacts:
        raise ValueError(f"{split}: release artifact allowlist mismatch.")
    for name, digest in artifacts.items():
        _require_sha256(digest, f"{split} artifact hash for {name}")

    terminal = _require_exact_fields(
        release.get("terminal_quarantine"),
        {
            "count",
            "ids_sha256_sorted",
            "terminal_cutoff_policy_sha256",
            "release_disposition",
            "quality_metric_eligible",
        },
        f"{split} terminal quarantine",
    )
    if (
        not isinstance(terminal["count"], int)
        or isinstance(terminal["count"], bool)
        or terminal["count"] < 0
        or terminal["release_disposition"] != "Q"
        or terminal["quality_metric_eligible"] is not False
        or terminal["terminal_cutoff_policy_sha256"]
        != release["terminal_cutoff_policy_sha256"]
    ):
        raise ValueError(f"{split}: invalid terminal quarantine metadata.")
    _require_sha256(
        terminal["ids_sha256_sorted"], f"{split} terminal quarantine ID hash"
    )
    _require_sha256(
        release["terminal_cutoff_policy_sha256"],
        f"{split} terminal cutoff policy hash",
    )

    if split in {"test", "valid"}:
        count = release.get("current_count")
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"{split}: current_count must be a non-negative integer.")
        partitions = release.get("release_partitions")
        if not isinstance(partitions, dict) or set(partitions) != {
            "retained",
            "deleted",
            "quarantined",
        }:
            raise ValueError(f"{split}: release partition allowlist mismatch.")
        partition_count = 0
        for name, partition in partitions.items():
            _require_exact_fields(
                partition,
                {"count", "ids_sha256_sorted"},
                f"{split} {name} partition",
            )
            if (
                not isinstance(partition["count"], int)
                or isinstance(partition["count"], bool)
                or partition["count"] < 0
            ):
                raise ValueError(f"{split}: invalid {name} partition count.")
            _require_sha256(
                partition["ids_sha256_sorted"], f"{split} {name} partition ID hash"
            )
            partition_count += partition["count"]
        if partition_count != count:
            raise ValueError(
                f"{split}: release partitions do not close to current_count."
            )
        _require_sha256(
            release["current_ids_sha256_sorted"], f"{split} current ID hash"
        )
    else:
        count = release.get("sample_count")
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError("train: sample_count must be a non-negative integer.")
        _require_sha256(release["sample_ids_sha256_sorted"], "train sample ID hash")
        if release.get("raw_train_preflight") != global_manifest["raw_train_preflight"]:
            raise ValueError("train: raw preflight differs from global completion manifest.")
    return expected_artifacts


def _load_audit_publication(completion_manifest_path: Path) -> AuditPublication:
    completion_manifest_path = completion_manifest_path.absolute()
    completion_snapshot = _read_regular_snapshot(
        completion_manifest_path, "manual-audit completion manifest"
    )
    global_manifest = _parse_json_object(
        completion_snapshot,
        completion_manifest_path,
        "manual-audit completion manifest",
    )
    anchors: dict[Path, str] = {
        completion_manifest_path: completion_snapshot.sha256
    }
    _require_exact_fields(
        global_manifest, _GLOBAL_FIELDS, "manual-audit completion manifest"
    )
    if (
        global_manifest["schema_version"] != AUDIT_COMPLETION_SCHEMA_VERSION
        or global_manifest["status"] != "complete"
    ):
        raise ValueError("Manual-audit publication is not a completed v2 publication.")
    transaction_id = global_manifest.get("publish_transaction_id")
    if not isinstance(transaction_id, str) or not transaction_id:
        raise ValueError("Manual-audit publish transaction ID is invalid.")
    for name in (
        "adjudication_manifest_sha256",
        "campaign_input_seal_sha256",
        "terminal_route_claim_sha256",
    ):
        _require_sha256(global_manifest[name], f"global {name}")

    outputs = global_manifest.get("outputs")
    if not isinstance(outputs, dict) or set(outputs) != set(AUDIT_COHORTS):
        raise ValueError("Manual-audit completion outputs must be test/valid/train.")

    releases: dict[str, AuditRelease] = {}
    all_terminal_ids: set[int] = set()
    common_manual_integrity: Any = None
    common_policy_hash: str | None = None
    for split in AUDIT_COHORTS:
        output_entry = _require_exact_fields(
            outputs[split],
            {"directory", "release_manifest_sha256"},
            f"global {split} output",
        )
        expected_release_hash = _require_sha256(
            output_entry["release_manifest_sha256"],
            f"global {split} release-manifest hash",
        )
        directory = _resolve_manifest_directory(
            completion_manifest_path, output_entry["directory"], split
        )
        release_manifest_path = directory / "release_manifest.json"
        release_snapshot = _read_regular_snapshot(
            release_manifest_path, f"{split} audit release manifest"
        )
        if release_snapshot.sha256 != expected_release_hash:
            raise ValueError(f"{split}: release manifest hash differs from global anchor.")
        release = _parse_json_object(
            release_snapshot,
            release_manifest_path,
            f"{split} audit release manifest",
        )
        anchors[release_manifest_path] = release_snapshot.sha256
        expected_artifacts = _validate_release_manifest(
            release=release, split=split, global_manifest=global_manifest
        )

        actual_names = {path.name for path in directory.iterdir()}
        if actual_names != expected_artifacts | {"release_manifest.json"}:
            raise ValueError(f"{split}: audit release directory allowlist mismatch.")
        artifact_snapshots: dict[str, FileSnapshot] = {}
        for name, expected_hash in release["artifact_sha256"].items():
            artifact = directory / name
            snapshot = _read_regular_snapshot(artifact, f"{split} audit artifact {name}")
            if snapshot.sha256 != expected_hash:
                raise ValueError(f"{split}: audit artifact hash mismatch: {name}.")
            artifact_snapshots[name] = snapshot
            anchors[artifact] = snapshot.sha256

        if common_manual_integrity is None:
            common_manual_integrity = release["manual_review_integrity"]
            common_policy_hash = release["terminal_cutoff_policy_sha256"]
        elif (
            release["manual_review_integrity"] != common_manual_integrity
            or release["terminal_cutoff_policy_sha256"] != common_policy_hash
        ):
            raise ValueError("Audit releases do not share one integrity/policy lineage.")

        result_name = _RESULT_ARTIFACT[split]
        result_path = directory / result_name
        rows = _parse_jsonl(
            artifact_snapshots[result_name], result_path, f"{split} final audit results"
        )
        expected_count = (
            release["current_count"] if split in {"test", "valid"} else release["sample_count"]
        )
        if len(rows) != expected_count:
            raise ValueError(
                f"{split}: final audit row count differs from release manifest."
            )

        decisions: dict[int, AuditDecision] = {}
        terminal_ids: set[int] = set()
        for position, row in enumerate(rows, start=1):
            sample_id = row.get("id")
            if not isinstance(sample_id, int) or isinstance(sample_id, bool):
                raise ValueError(f"{split}: audit row {position} has a non-integer ID.")
            if sample_id in decisions:
                raise ValueError(f"{split}: duplicate audit ID={sample_id}.")
            disposition = row.get("release_disposition")
            if disposition not in DISPOSITIONS:
                raise ValueError(
                    f"{split}: ID={sample_id} has invalid release_disposition={disposition!r}."
                )
            if split in {"test", "valid"}:
                expected_label = row.get("revealed_label")
                if not isinstance(expected_label, bool):
                    raise ValueError(
                        f"{split}: ID={sample_id} lacks a boolean revealed_label."
                    )
                declared_split = row.get("split")
                if declared_split is not None and declared_split != split:
                    raise ValueError(
                        f"{split}: ID={sample_id} declares split={declared_split!r}."
                    )
            else:
                if row.get("split") != "train":
                    raise ValueError(
                        f"train: ID={sample_id} lacks the required train identity."
                    )
                # This formal Train cohort was sampled exclusively from release_v1 vul.
                expected_label = True
            terminal = row.get("terminal_quarantine", False)
            if not isinstance(terminal, bool):
                raise ValueError(
                    f"{split}: ID={sample_id} has a non-boolean terminal flag."
                )
            if terminal:
                if disposition != "Q" or row.get("quality_metric_eligible") is not False:
                    raise ValueError(
                        f"{split}: terminal ID={sample_id} is not an excluded Q row."
                    )
                terminal_ids.add(sample_id)
            decisions[sample_id] = AuditDecision(
                sample_id=sample_id,
                split=split,
                expected_label=expected_label,
                release_disposition=disposition,
                terminal_quarantine=terminal,
                audit_artifact=result_name,
                audit_artifact_sha256=release["artifact_sha256"][result_name],
            )

        declared_id_hash = (
            release["current_ids_sha256_sorted"]
            if split in {"test", "valid"}
            else release["sample_ids_sha256_sorted"]
        )
        if _id_digest(set(decisions)) != declared_id_hash:
            raise ValueError(f"{split}: final audit ID set differs from release manifest.")
        terminal_meta = release["terminal_quarantine"]
        if (
            len(terminal_ids) != terminal_meta["count"]
            or _id_digest(terminal_ids) != terminal_meta["ids_sha256_sorted"]
        ):
            raise ValueError(f"{split}: terminal quarantine IDs do not close.")
        if all_terminal_ids & terminal_ids:
            raise ValueError("Terminal quarantine IDs overlap across audit cohorts.")
        all_terminal_ids.update(terminal_ids)
        releases[split] = AuditRelease(
            split=split,
            directory=directory,
            release_manifest_path=release_manifest_path,
            release_manifest_sha256=expected_release_hash,
            result_artifact_path=result_path,
            result_artifact_sha256=release["artifact_sha256"][result_name],
            decisions=decisions,
        )

    global_terminal = _require_exact_fields(
        global_manifest.get("terminal_quarantine"),
        {
            "count",
            "ids_sha256_sorted",
            "terminal_cutoff_policy_sha256",
            "status",
        },
        "global terminal quarantine",
    )
    if (
        global_terminal["count"] != len(all_terminal_ids)
        or global_terminal["ids_sha256_sorted"] != _id_digest(all_terminal_ids)
        or global_terminal["terminal_cutoff_policy_sha256"] != common_policy_hash
        or global_terminal["status"] != "cutoff_with_quarantine"
    ):
        raise ValueError("Global terminal quarantine does not close to cohort results.")

    _verify_snapshot_anchors(anchors, "manual-audit publication")

    return AuditPublication(
        completion_manifest_path=completion_manifest_path,
        completion_manifest_sha256=completion_snapshot.sha256,
        publish_transaction_id=transaction_id,
        releases=releases,
    )


def _tree_fingerprint(
    root: Path, *, excluded_root_names: set[str] | None = None
) -> dict[str, Any]:
    excluded = excluded_root_names or set()
    digest = hashlib.sha256()
    count = 0
    total_bytes = 0
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root)
        if len(relative.parts) == 1 and relative.name in excluded:
            continue
        if path.is_symlink():
            raise ValueError(f"Dataset artifact contains a symlink: {path}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"Dataset artifact contains a non-regular entry: {path}")
        size = path.stat().st_size
        digest.update(relative.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(size).encode("ascii"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        count += 1
        total_bytes += size
    return {
        "sha256": digest.hexdigest(),
        "file_count": count,
        "bytes": total_bytes,
    }


def _load_input_dataset(input_path: Path) -> DatasetDict:
    loaded = load_from_disk(str(input_path))
    if not isinstance(loaded, DatasetDict):
        raise ValueError(f"Expected a DatasetDict at {input_path}.")
    if set(loaded) != set(SPLITS):
        raise ValueError(
            f"release_v1 must contain exactly train/valid/test, found {sorted(loaded)}."
        )
    for split in SPLITS:
        missing = {"id", "split", "label"} - set(loaded[split].column_names)
        if missing:
            raise ValueError(f"{split}: release_v1 is missing columns {sorted(missing)}.")
    return loaded


def _validate_audit_identities(
    dataset: DatasetDict, audit: AuditPublication
) -> tuple[dict[int, AuditDecision], dict[int, dict[str, Any]]]:
    decisions: dict[int, AuditDecision] = {}
    for split in AUDIT_COHORTS:
        for sample_id, decision in audit.releases[split].decisions.items():
            if sample_id in decisions:
                raise ValueError(f"Audit ID={sample_id} occurs in more than one cohort.")
            decisions[sample_id] = decision

    seen_input_ids: set[int] = set()
    matched_audit_ids: set[int] = set()
    deleted_rows: dict[int, dict[str, Any]] = {}
    for split in SPLITS:
        part = dataset[split]
        for sample_id, row_split, label, source_id in zip(
            part["id"],
            part["split"],
            part["label"],
            part["source_id"] if "source_id" in part.column_names else [None] * part.num_rows,
            strict=True,
        ):
            if not isinstance(sample_id, int) or isinstance(sample_id, bool):
                raise ValueError(f"{split}: release_v1 contains a non-integer ID.")
            if sample_id in seen_input_ids:
                raise ValueError(f"release_v1 contains duplicate ID={sample_id}.")
            seen_input_ids.add(sample_id)
            if row_split != split:
                raise ValueError(
                    f"release_v1 ID={sample_id} has split={row_split!r} in {split}."
                )
            if not isinstance(label, bool):
                raise ValueError(f"release_v1 ID={sample_id} has a non-boolean label.")
            decision = decisions.get(sample_id)
            if decision is None:
                continue
            matched_audit_ids.add(sample_id)
            if decision.split != split or decision.expected_label is not label:
                raise ValueError(
                    f"Audit identity mismatch for ID={sample_id}: "
                    f"audit=({decision.split},{decision.expected_label}), "
                    f"dataset=({split},{label})."
                )
            if decision.release_disposition in DROP_DISPOSITIONS:
                deleted_rows[sample_id] = {
                    "schema_version": RELEASE_V2_LEDGER_SCHEMA_VERSION,
                    "id": sample_id,
                    "split": split,
                    "label": "vul" if label else "nonvul",
                    "source_id": source_id,
                    "release_disposition": decision.release_disposition,
                    "audit_artifact": decision.audit_artifact,
                    "audit_artifact_sha256": decision.audit_artifact_sha256,
                    "removal_reason": "dq_decision",
                }
    missing = set(decisions) - matched_audit_ids
    if missing:
        preview = sorted(missing)[:10]
        raise ValueError(
            f"{len(missing)} formal audit IDs are absent from release_v1; first={preview}."
        )
    expected_deleted = {
        sample_id
        for sample_id, decision in decisions.items()
        if decision.release_disposition in DROP_DISPOSITIONS
    }
    if set(deleted_rows) != expected_deleted:
        raise ValueError("D/Q deletion set does not close to formal audit decisions.")
    return decisions, deleted_rows


def _resolved_path(value: Any, label: str, *, directory: bool = False) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty path string.")
    unresolved = Path(value).absolute()
    if unresolved.is_symlink():
        raise ValueError(f"{label} must not be a symlink: {unresolved}")
    path = unresolved.resolve(strict=True)
    if directory and not path.is_dir():
        raise ValueError(f"{label} must be a directory: {path}")
    if not directory and not path.is_file():
        raise ValueError(f"{label} must be a regular file: {path}")
    return path


def _validate_pair_source_contract(
    *,
    input_path: Path,
    secvuleval_raw_path: Path,
    crossvul_raw_path: Path,
    lineage_paths: Sequence[Path],
) -> tuple[dict[str, Any], dict[Path, str]]:
    """Bind explicit-pair inputs to the sources frozen by release_v1."""

    summary_path = input_path / "summary.json"
    summary_snapshot = _read_regular_snapshot(summary_path, "release_v1 summary")
    summary = _parse_json_object(summary_snapshot, summary_path, "release_v1 summary")
    inputs = summary.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("release_v1 summary has no input provenance object.")
    declared_sec = _resolved_path(
        inputs.get("secvuleval_raw_metadata"),
        "release_v1 SecVulEval pair source",
        directory=True,
    )
    declared_cross = _resolved_path(
        inputs.get("crossvul_raw_data"),
        "release_v1 CrossVul pair source",
        directory=True,
    )
    declared_lineage_values = inputs.get("dedup_lineage")
    if not isinstance(declared_lineage_values, list) or not declared_lineage_values:
        raise ValueError("release_v1 summary has no formal dedup-lineage sequence.")
    declared_lineage = tuple(
        _resolved_path(value, f"release_v1 lineage[{index}]")
        for index, value in enumerate(declared_lineage_values)
    )
    if declared_sec != secvuleval_raw_path:
        raise ValueError("SecVulEval pair source differs from release_v1 summary.")
    if declared_cross != crossvul_raw_path:
        raise ValueError("CrossVul pair source differs from release_v1 summary.")
    if declared_lineage != tuple(lineage_paths):
        raise ValueError("Dedup-lineage inputs/order differ from release_v1 summary.")
    policy = summary.get("policy")
    atomic = policy.get("atomic_constraints") if isinstance(policy, dict) else None
    if (
        not isinstance(atomic, dict)
        or "secvuleval_fixed_pair" not in atomic
        or "crossvul_bad_good_pair" not in atomic
        or "pair_lineage_leakage" not in atomic
        or policy.get("whole_commit_atomic") is not False
    ):
        raise ValueError("release_v1 summary does not declare the formal pair policy.")

    anchors: dict[Path, str] = {summary_path: summary_snapshot.sha256}
    lineage_evidence: list[dict[str, str]] = []
    for index, path in enumerate(lineage_paths):
        snapshot = _read_regular_snapshot(path, f"dedup lineage[{index}]")
        anchors[path] = snapshot.sha256
        lineage_evidence.append({"path": str(path), "sha256": snapshot.sha256})
    return {
        "release_v1_summary": {
            "path": str(summary_path),
            "sha256": summary_snapshot.sha256,
        },
        "secvuleval_raw": {
            "path": str(secvuleval_raw_path),
            "artifact": _tree_fingerprint(secvuleval_raw_path),
        },
        "crossvul_raw": {
            "path": str(crossvul_raw_path),
            "artifact": _tree_fingerprint(crossvul_raw_path),
        },
        "dedup_lineage": lineage_evidence,
        "excluded_relationships": [
            "whole_commit",
            "fixed_code_exact_leakage_guard",
            "near_clone_leakage_guard",
            "type3",
        ],
    }, anchors


def _release_identity(dataset: DatasetDict) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for split in SPLITS:
        part = dataset[split]
        for sample_id, source_id, label in zip(
            part["id"], part["source_id"], part["label"], strict=True
        ):
            if sample_id in result:
                raise ValueError(f"Duplicate release ID={sample_id} during pair closure.")
            result[sample_id] = {
                "split": split,
                "source_id": source_id,
                "label": label,
            }
    return result


def _pair_record_digest(rows: list[dict[str, Any]]) -> str:
    fields = (
        "pair_type",
        "raw_vul_source_id",
        "raw_nonvul_source_id",
        "resolved_vul_id",
        "resolved_nonvul_id",
    )
    canonical = [
        {field: row[field] for field in fields}
        for row in sorted(rows, key=lambda row: tuple(row[field] for field in fields))
    ]
    payload = "\n".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":"))
        for row in canonical
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _derive_paired_nonvul_rows(
    *,
    dataset: DatasetDict,
    audit_dq_rows: Mapping[int, dict[str, Any]],
    edges: Sequence[ConstraintEdge],
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    identities = _release_identity(dataset)
    dq_ids = set(audit_dq_rows)
    seen_relationships: set[tuple[int, int]] = set()
    trigger_to_counterpart: dict[int, int] = {}
    counterpart_to_trigger: dict[int, int] = {}
    paired_rows: dict[int, dict[str, Any]] = {}
    pair_records: list[dict[str, Any]] = []
    allowed_provenance = {"secvuleval_fixed_pair", "crossvul_bad_good_pair"}
    for edge in edges:
        if edge.provenance_type not in allowed_provenance:
            raise ValueError(f"Unexpected explicit-pair provenance: {edge.provenance_type!r}.")
        expected_origin = {
            "secvuleval_fixed_pair": "SecVulEval",
            "crossvul_bad_good_pair": "CrossVul",
        }[edge.provenance_type]
        if (
            edge.origin != expected_origin
            or not edge.raw_left_source_id
            or not edge.raw_right_source_id
            or not edge.resolved_left_source_id
            or not edge.resolved_right_source_id
            or edge.constraint_type
            not in {edge.provenance_type, "pair_lineage_leakage"}
            or edge.lineage_representative
            != (edge.constraint_type == "pair_lineage_leakage")
            or edge.lineage_representative
            != bool(edge.left_lineage_stages or edge.right_lineage_stages)
        ):
            raise ValueError(f"Explicit pair {edge.edge_id!r} has inconsistent provenance.")
        left = identities.get(edge.left_id)
        right = identities.get(edge.right_id)
        if left is None or right is None:
            raise ValueError(f"Explicit pair {edge.edge_id!r} has a missing release endpoint.")
        # Dedup can collapse an explicit raw pair to same-label representatives.
        # Those are leakage constraints, not a current vul/non-vul counterpart.
        if left["label"] is right["label"]:
            continue
        if left["label"] is not True or right["label"] is not False:
            raise ValueError(f"Explicit pair {edge.edge_id!r} reverses vul/non-vul roles.")
        if left["split"] != right["split"]:
            raise ValueError(f"Explicit pair {edge.edge_id!r} crosses release splits.")
        if edge.left_id not in dq_ids or audit_dq_rows[edge.left_id]["label"] != "vul":
            continue
        if edge.right_id in dq_ids:
            # Already removed by its own formal decision; the strict additional
            # counterpart set is intentionally disjoint from the D/Q base set.
            continue
        relationship = (edge.left_id, edge.right_id)
        if relationship in seen_relationships:
            raise ValueError(f"Duplicate triggered explicit pair {relationship}.")
        seen_relationships.add(relationship)
        previous_counterpart = trigger_to_counterpart.get(edge.left_id)
        if previous_counterpart is not None and previous_counterpart != edge.right_id:
            raise ValueError(f"D/Q vul ID={edge.left_id} has ambiguous explicit counterparts.")
        previous_trigger = counterpart_to_trigger.get(edge.right_id)
        if previous_trigger is not None and previous_trigger != edge.left_id:
            raise ValueError(
                f"Non-vul ID={edge.right_id} is paired to multiple D/Q vul IDs."
            )
        trigger_to_counterpart[edge.left_id] = edge.right_id
        counterpart_to_trigger[edge.right_id] = edge.left_id
        pair_type = edge.provenance_type
        pair_record = {
            "pair_type": pair_type,
            "raw_vul_source_id": edge.raw_left_source_id,
            "raw_nonvul_source_id": edge.raw_right_source_id,
            "resolved_vul_id": edge.left_id,
            "resolved_nonvul_id": edge.right_id,
        }
        pair_records.append(pair_record)
        paired_rows[edge.right_id] = {
            "schema_version": RELEASE_V2_LEDGER_SCHEMA_VERSION,
            "id": edge.right_id,
            "split": right["split"],
            "label": "nonvul",
            "source_id": right["source_id"],
            "removal_reason": "paired_commit_nonvul",
            "paired_vul_id": edge.left_id,
            "edge_id": edge.edge_id,
            "origin": edge.origin,
            "constraint_type": edge.constraint_type,
            "provenance_type": edge.provenance_type,
            "lineage_representative": edge.lineage_representative,
            "raw_vul_source_id": edge.raw_left_source_id,
            "raw_nonvul_source_id": edge.raw_right_source_id,
            "resolved_vul_source_id": edge.resolved_left_source_id,
            "resolved_nonvul_source_id": edge.resolved_right_source_id,
            "vul_lineage_stages": list(edge.left_lineage_stages),
            "nonvul_lineage_stages": list(edge.right_lineage_stages),
            "commit_id": edge.commit_id,
            "function_name": edge.function_name,
        }
    if set(paired_rows) & dq_ids:
        raise ValueError("Paired non-vul deletion set overlaps the formal D/Q set.")
    return paired_rows, pair_records


def _materialize_filtered_dataset(
    dataset: DatasetDict, deleted_ids: set[int]
) -> DatasetDict:
    result: dict[str, Dataset] = {}
    for split in SPLITS:
        part = dataset[split]
        keep_indices = [
            index for index, sample_id in enumerate(part["id"]) if sample_id not in deleted_ids
        ]
        result[split] = part.select(keep_indices)
    return DatasetDict(result)


def _audit_counts(audit: AuditPublication) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for split in AUDIT_COHORTS:
        dispositions = Counter(
            decision.release_disposition
            for decision in audit.releases[split].decisions.values()
        )
        result[split] = {
            "records": len(audit.releases[split].decisions),
            "release_disposition": {
                value: dispositions[value] for value in sorted(DISPOSITIONS)
            },
        }
    return result


def _deletion_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_split = Counter(row["split"] for row in rows)
    by_disposition = Counter(
        row["release_disposition"]
        for row in rows
        if "release_disposition" in row
    )
    by_label = Counter(row["label"] for row in rows)
    by_reason = Counter(row["removal_reason"] for row in rows)
    return {
        "rows": len(rows),
        "ids_sha256_sorted": _id_digest({row["id"] for row in rows}),
        "split": {split: by_split[split] for split in SPLITS},
        "release_disposition": {
            disposition: by_disposition[disposition]
            for disposition in sorted(DROP_DISPOSITIONS)
        },
        "removal_reason": {
            reason: by_reason[reason]
            for reason in ("dq_decision", "paired_commit_nonvul")
        },
        "label": {label: by_label[label] for label in ("vul", "nonvul")},
    }


def _validate_fingerprint(value: Any, label: str) -> None:
    fingerprint = _require_exact_fields(
        value, {"sha256", "file_count", "bytes"}, label
    )
    _require_sha256(fingerprint["sha256"], f"{label} SHA-256")
    for field in ("file_count", "bytes"):
        if (
            not isinstance(fingerprint[field], int)
            or isinstance(fingerprint[field], bool)
            or fingerprint[field] < 0
        ):
            raise ValueError(f"{label} {field} must be a non-negative integer.")


def _validate_release_manifest_schema(manifest: Any) -> dict[str, Any]:
    value = _require_exact_fields(
        manifest, _RELEASE_MANIFEST_FIELDS, "release_v2 manifest"
    )
    if (
        value["schema_version"] != RELEASE_V2_SCHEMA_VERSION
        or value["status"] != "complete"
        or value["publication_rule"] != PUBLICATION_RULE
    ):
        raise ValueError("release_v2 manifest identity/status is invalid.")
    for name in (
        "input_dataset",
        "output_dataset",
        "manual_audit_completion_manifest",
        "manual_audit_publish_transaction_id",
    ):
        if not isinstance(value[name], str) or not value[name]:
            raise ValueError(f"release_v2 manifest {name} must be a non-empty string.")
    _validate_fingerprint(value["input_dataset_artifact"], "input artifact")
    _validate_fingerprint(value["output_dataset_artifact"], "output artifact")
    policy = _require_exact_fields(
        value["policy"],
        {
            "drop_release_dispositions",
            "resplit",
            "replacement",
            "paired_record_cascade",
            "explicit_pair_sources",
            "excluded_relationships",
        },
        "release_v2 policy",
    )
    if policy != {
        "drop_release_dispositions": ["D", "Q"],
        "resplit": False,
        "replacement": False,
        "paired_record_cascade": True,
        "explicit_pair_sources": [
            "SecVulEval.fixed_func_idx",
            "CrossVul.bad_good",
        ],
        "excluded_relationships": [
            "whole_commit",
            "fixed_code_exact_leakage_guard",
            "near_clone_leakage_guard",
            "type3",
        ],
    }:
        raise ValueError("release_v2 manifest policy is not the strict D/Q+pair policy.")
    contract = _require_exact_fields(
        value["frozen_contract"],
        {
            "input_dataset_sha256",
            "audit_dq_count",
            "audit_dq_ids_sha256",
            "paired_nonvul_count",
            "paired_nonvul_ids_sha256",
            "triggered_pair_record_count",
            "triggered_pair_records_sha256",
            "final_deleted_count",
            "final_deleted_ids_sha256",
        },
        "release_v2 frozen contract",
    )
    _require_sha256(
        contract["input_dataset_sha256"], "frozen input dataset SHA-256"
    )
    for key in (
        "audit_dq_ids_sha256",
        "paired_nonvul_ids_sha256",
        "triggered_pair_records_sha256",
        "final_deleted_ids_sha256",
    ):
        _require_sha256(contract[key], f"frozen {key}")
    if (
        any(
            not isinstance(contract[key], int)
            or isinstance(contract[key], bool)
            or contract[key] < 0
            for key in (
                "audit_dq_count",
                "paired_nonvul_count",
                "triggered_pair_record_count",
                "final_deleted_count",
            )
        )
        or contract["input_dataset_sha256"]
        != value["input_dataset_artifact"]["sha256"]
        or contract["audit_dq_count"] + contract["paired_nonvul_count"]
        != contract["final_deleted_count"]
        or contract["triggered_pair_record_count"]
        != contract["paired_nonvul_count"]
    ):
        raise ValueError("release_v2 frozen input/deletion contract is invalid.")
    _require_sha256(
        value["manual_audit_completion_manifest_sha256"],
        "release_v2 audit completion hash",
    )
    releases = value["manual_audit_releases"]
    if not isinstance(releases, dict) or set(releases) != set(AUDIT_COHORTS):
        raise ValueError("release_v2 audit lineage must contain test/valid/train.")
    for split, release in releases.items():
        entry = _require_exact_fields(
            release,
            {
                "release_manifest",
                "release_manifest_sha256",
                "result_artifact",
                "result_artifact_sha256",
            },
            f"release_v2 {split} audit lineage",
        )
        _require_sha256(
            entry["release_manifest_sha256"], f"release_v2 {split} release hash"
        )
        _require_sha256(
            entry["result_artifact_sha256"], f"release_v2 {split} result hash"
        )
        if (
            not isinstance(entry["release_manifest"], str)
            or not entry["release_manifest"]
            or not isinstance(entry["result_artifact"], str)
            or not entry["result_artifact"]
        ):
            raise ValueError(f"release_v2 {split} audit paths are invalid.")
    pair_evidence = _require_exact_fields(
        value["explicit_pair_evidence"],
        {
            "release_v1_summary",
            "secvuleval_raw",
            "crossvul_raw",
            "dedup_lineage",
            "excluded_relationships",
            "triggered_pair_records",
        },
        "release_v2 explicit-pair evidence",
    )
    summary_evidence = _require_exact_fields(
        pair_evidence["release_v1_summary"], {"path", "sha256"},
        "release_v2 source summary evidence",
    )
    if not isinstance(summary_evidence["path"], str) or not summary_evidence["path"]:
        raise ValueError("release_v2 source summary evidence path is invalid.")
    _require_sha256(summary_evidence["sha256"], "release_v2 source summary hash")
    for name in ("secvuleval_raw", "crossvul_raw"):
        entry = _require_exact_fields(
            pair_evidence[name], {"path", "artifact"}, f"release_v2 {name} evidence"
        )
        if not isinstance(entry["path"], str) or not entry["path"]:
            raise ValueError(f"release_v2 {name} evidence path is invalid.")
        _validate_fingerprint(entry["artifact"], f"release_v2 {name} artifact")
    lineage = pair_evidence["dedup_lineage"]
    if not isinstance(lineage, list) or not lineage:
        raise ValueError("release_v2 dedup-lineage evidence is empty.")
    for index, entry_value in enumerate(lineage):
        entry = _require_exact_fields(
            entry_value, {"path", "sha256"}, f"release_v2 lineage[{index}]"
        )
        if not isinstance(entry["path"], str) or not entry["path"]:
            raise ValueError(f"release_v2 lineage[{index}] path is invalid.")
        _require_sha256(entry["sha256"], f"release_v2 lineage[{index}] hash")
    if pair_evidence["excluded_relationships"] != policy["excluded_relationships"]:
        raise ValueError("release_v2 pair exclusions differ from policy.")
    pair_records = _require_exact_fields(
        pair_evidence["triggered_pair_records"], {"count", "sha256"},
        "release_v2 triggered pair records",
    )
    if (
        not isinstance(pair_records["count"], int)
        or isinstance(pair_records["count"], bool)
        or pair_records["count"] < 0
    ):
        raise ValueError("release_v2 triggered pair record count is invalid.")
    _require_sha256(pair_records["sha256"], "release_v2 triggered pair hash")
    if (
        pair_records["count"] != contract["triggered_pair_record_count"]
        or pair_records["sha256"] != contract["triggered_pair_records_sha256"]
    ):
        raise ValueError("release_v2 triggered pair records differ from frozen contract.")
    deleted = _require_exact_fields(
        value["deleted"],
        {
            "rows",
            "ids_sha256_sorted",
            "split",
            "release_disposition",
            "removal_reason",
            "label",
        },
        "release_v2 deleted summary",
    )
    _require_sha256(deleted["ids_sha256_sorted"], "release_v2 deleted ID hash")
    if (
        contract["final_deleted_count"] != deleted["rows"]
        or contract["final_deleted_ids_sha256"] != deleted["ids_sha256_sorted"]
    ):
        raise ValueError("release_v2 deletion result differs from the frozen contract.")
    if not isinstance(deleted["rows"], int) or isinstance(deleted["rows"], bool):
        raise ValueError("release_v2 deleted summary shape is invalid.")
    expected_count_keys = {
        "split": set(SPLITS),
        "release_disposition": set(DROP_DISPOSITIONS),
        "removal_reason": {"dq_decision", "paired_commit_nonvul"},
        "label": {"vul", "nonvul"},
    }
    for field, expected_keys in expected_count_keys.items():
        counts = deleted[field]
        if (
            not isinstance(counts, dict)
            or set(counts) != expected_keys
            or any(
                not isinstance(count, int)
                or isinstance(count, bool)
                or count < 0
                for count in counts.values()
            )
            or (
                field != "release_disposition"
                and sum(counts.values()) != deleted["rows"]
            )
            or (
                field == "release_disposition"
                and sum(counts.values()) != contract["audit_dq_count"]
            )
        ):
            raise ValueError(f"release_v2 deleted {field} counts do not close.")
    if (
        deleted["removal_reason"]["dq_decision"] != contract["audit_dq_count"]
        or deleted["removal_reason"]["paired_commit_nonvul"]
        != contract["paired_nonvul_count"]
    ):
        raise ValueError("release_v2 removal reasons differ from the frozen sets.")
    artifacts = value["artifacts_sha256"]
    if not isinstance(artifacts, dict) or set(artifacts) != {
        "change_ledger.jsonl",
        "summary.json",
    }:
        raise ValueError("release_v2 artifact hash allowlist mismatch.")
    for name, digest in artifacts.items():
        _require_sha256(digest, f"release_v2 artifact hash for {name}")
    validation = value["validation"]
    if (
        not isinstance(validation, dict)
        or set(validation) != _VALIDATION_FIELDS
        or any(result is not True for result in validation.values())
    ):
        raise ValueError("release_v2 validation closure is incomplete.")
    return value


def _verify_release_bundle(
    *,
    directory: Path,
    expected_manifest: dict[str, Any],
    expected_manifest_sha256: str,
    expected_summary: dict[str, Any],
    expected_summary_sha256: str,
    expected_ledger: list[dict[str, Any]],
    expected_ledger_sha256: str,
    source: DatasetDict,
    deleted_ids: set[int],
) -> dict[str, Any]:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"release_v2 bundle is not a real directory: {directory}")
    metadata_paths = {
        "manifest": directory / "release_manifest.json",
        "summary": directory / "summary.json",
        "ledger": directory / "change_ledger.jsonl",
    }
    snapshots = {
        name: _read_regular_snapshot(path, f"release_v2 {name}")
        for name, path in metadata_paths.items()
    }
    if snapshots["manifest"].sha256 != expected_manifest_sha256:
        raise ValueError("release_v2 manifest differs from its in-memory hash anchor.")
    if snapshots["summary"].sha256 != expected_summary_sha256:
        raise ValueError("release_v2 summary differs from its in-memory hash anchor.")
    if snapshots["ledger"].sha256 != expected_ledger_sha256:
        raise ValueError("release_v2 ledger differs from its in-memory hash anchor.")
    manifest = _validate_release_manifest_schema(
        _parse_json_object(
            snapshots["manifest"], metadata_paths["manifest"], "release_v2 manifest"
        )
    )
    summary = _parse_json_object(
        snapshots["summary"], metadata_paths["summary"], "release_v2 summary"
    )
    ledger = _parse_jsonl(
        snapshots["ledger"], metadata_paths["ledger"], "release_v2 ledger"
    )
    if manifest != expected_manifest:
        raise ValueError("release_v2 manifest semantic snapshot changed.")
    if summary != expected_summary:
        raise ValueError("release_v2 summary semantic snapshot changed.")
    if ledger != expected_ledger:
        raise ValueError("release_v2 ledger semantic snapshot changed.")
    if manifest["artifacts_sha256"] != {
        "change_ledger.jsonl": snapshots["ledger"].sha256,
        "summary.json": snapshots["summary"].sha256,
    }:
        raise ValueError("release_v2 manifest does not close summary/ledger hashes.")
    if summary.get("changes", {}).get("change_ledger_sha256") != snapshots[
        "ledger"
    ].sha256:
        raise ValueError("release_v2 summary does not close the ledger hash.")

    dataset_fingerprint = _tree_fingerprint(
        directory, excluded_root_names=_OUTPUT_METADATA_NAMES
    )
    if dataset_fingerprint != manifest["output_dataset_artifact"]:
        raise ValueError("release_v2 dataset differs from the manifest fingerprint.")
    loaded = load_from_disk(str(directory))
    if not isinstance(loaded, DatasetDict):
        raise ValueError("release_v2 bundle does not load as a DatasetDict.")
    validate_round_trip(source=source, output=loaded, deleted_ids=deleted_ids)
    output_summary = _require_exact_fields(
        summary.get("output"),
        {"dataset", "dataset_artifact", "rows", "label", "split"},
        "release_v2 summary output",
    )
    if output_summary["dataset_artifact"] != dataset_fingerprint:
        raise ValueError("release_v2 summary dataset fingerprint does not close.")
    expected_counts = {
        key: output_summary[key] for key in ("rows", "label", "split")
    }
    if dataset_counts(loaded) != expected_counts:
        raise ValueError("release_v2 summary counts differ from the installed dataset.")
    if _tree_fingerprint(
        directory, excluded_root_names=_OUTPUT_METADATA_NAMES
    ) != dataset_fingerprint:
        raise ValueError("release_v2 dataset changed during bundle verification.")
    _verify_snapshot_anchors(
        {metadata_paths[name]: snapshot.sha256 for name, snapshot in snapshots.items()},
        "release_v2 metadata",
    )
    return summary


def build_release_v2_dq_pairs_filtered(
    *,
    input_path: Path,
    output_path: Path,
    audit_completion_manifest_path: Path,
    secvuleval_raw_path: Path,
    crossvul_raw_path: Path,
    lineage_paths: Sequence[Path],
    expected_input_dataset_sha256: str,
    expected_audit_dq_count: int,
    expected_audit_dq_ids_sha256: str,
    expected_paired_nonvul_count: int,
    expected_paired_nonvul_ids_sha256: str,
    expected_triggered_pair_record_count: int,
    expected_triggered_pair_records_sha256: str,
    expected_final_deleted_count: int,
    expected_final_deleted_ids_sha256: str,
    max_shard_size: str = "128MB",
) -> dict[str, Any]:
    """Publish release_v2 by removing D/Q and strict paired non-vul endpoints.

    Split membership, ordering, schema, and every field of each retained row are
    preserved. Pair cascade is limited to benchmark-declared SecVulEval
    ``fixed_func_idx`` and CrossVul ``bad_``/``good_`` relationships after formal
    dedup-lineage resolution. Fixed-code equality, near clones, and whole commits
    are never cascade evidence.
    """

    unresolved_input_path = Path(input_path).absolute()
    if unresolved_input_path.is_symlink():
        raise ValueError(
            f"release_v1 input must not be a symlink: {unresolved_input_path}"
        )
    input_path = unresolved_input_path.resolve(strict=True)
    output_path = Path(output_path).absolute()
    audit_completion_manifest_path = Path(audit_completion_manifest_path)
    secvuleval_raw_path = _resolved_path(
        str(secvuleval_raw_path), "SecVulEval raw pair source", directory=True
    )
    crossvul_raw_path = _resolved_path(
        str(crossvul_raw_path), "CrossVul raw pair source", directory=True
    )
    lineage_paths = tuple(
        _resolved_path(str(path), f"dedup lineage[{index}]")
        for index, path in enumerate(lineage_paths)
    )
    expected_input_dataset_sha256 = _require_sha256(
        expected_input_dataset_sha256, "expected input dataset SHA-256"
    )
    hash_contract = {
        "expected_audit_dq_ids_sha256": expected_audit_dq_ids_sha256,
        "expected_paired_nonvul_ids_sha256": expected_paired_nonvul_ids_sha256,
        "expected_triggered_pair_records_sha256": expected_triggered_pair_records_sha256,
        "expected_final_deleted_ids_sha256": expected_final_deleted_ids_sha256,
    }
    for label, digest in hash_contract.items():
        _require_sha256(digest, label)
    count_contract = {
        "expected_audit_dq_count": expected_audit_dq_count,
        "expected_paired_nonvul_count": expected_paired_nonvul_count,
        "expected_triggered_pair_record_count": expected_triggered_pair_record_count,
        "expected_final_deleted_count": expected_final_deleted_count,
    }
    for label, count in count_contract.items():
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"{label} must be a non-negative integer.")
    if (
        expected_audit_dq_count + expected_paired_nonvul_count
        != expected_final_deleted_count
        or expected_triggered_pair_record_count != expected_paired_nonvul_count
    ):
        raise ValueError(
            "Frozen D/Q, paired-endpoint, pair-record, and union counts do not close."
        )
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(
            f"release_v2 output already exists; refusing to overwrite: {output_path}"
        )
    if output_path == input_path or input_path in output_path.parents:
        raise ValueError("release_v2 output must be outside the release_v1 directory.")

    audit = _load_audit_publication(audit_completion_manifest_path)
    source_fingerprint = _tree_fingerprint(input_path)
    if source_fingerprint["sha256"] != expected_input_dataset_sha256:
        raise ValueError(
            "release_v1 fingerprint differs from expected_input_dataset_sha256."
        )
    source = _load_input_dataset(input_path)
    decisions, audit_dq_by_id = _validate_audit_identities(source, audit)
    audit_dq_ids = set(audit_dq_by_id)
    if (
        len(audit_dq_ids) != expected_audit_dq_count
        or _id_digest(audit_dq_ids) != expected_audit_dq_ids_sha256
    ):
        raise ValueError("Formal D/Q deletion set differs from the frozen contract.")
    pair_evidence, pair_anchors = _validate_pair_source_contract(
        input_path=input_path,
        secvuleval_raw_path=secvuleval_raw_path,
        crossvul_raw_path=crossvul_raw_path,
        lineage_paths=lineage_paths,
    )
    explicit_edges, pair_diagnostics = load_explicit_pair_edges_for_release(
        source,
        secvuleval_raw_path=secvuleval_raw_path,
        crossvul_raw_path=crossvul_raw_path,
        lineage_paths=lineage_paths,
    )
    paired_by_id, pair_records = _derive_paired_nonvul_rows(
        dataset=source, audit_dq_rows=audit_dq_by_id, edges=explicit_edges
    )
    paired_ids = set(paired_by_id)
    pair_record_hash = _pair_record_digest(pair_records)
    if (
        len(paired_ids) != expected_paired_nonvul_count
        or _id_digest(paired_ids) != expected_paired_nonvul_ids_sha256
        or len(pair_records) != expected_triggered_pair_record_count
        or pair_record_hash != expected_triggered_pair_records_sha256
    ):
        raise ValueError("Strict paired non-vul set differs from the frozen contract.")
    if audit_dq_ids & paired_ids:
        raise ValueError("Frozen D/Q and strict paired non-vul sets overlap.")
    deleted_by_id = {**audit_dq_by_id, **paired_by_id}
    deleted_ids = set(deleted_by_id)
    if (
        len(deleted_ids) != expected_final_deleted_count
        or _id_digest(deleted_ids) != expected_final_deleted_ids_sha256
    ):
        raise ValueError("Final deletion union differs from the frozen contract.")
    pair_evidence["triggered_pair_records"] = {
        "count": len(pair_records),
        "sha256": pair_record_hash,
    }
    if (
        _tree_fingerprint(secvuleval_raw_path)
        != pair_evidence["secvuleval_raw"]["artifact"]
        or _tree_fingerprint(crossvul_raw_path)
        != pair_evidence["crossvul_raw"]["artifact"]
    ):
        raise ValueError("Explicit-pair raw evidence changed during resolution.")
    _verify_snapshot_anchors(pair_anchors, "explicit-pair evidence")
    filtered = _materialize_filtered_dataset(source, deleted_ids)
    input_counts = dataset_counts(source)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(
        tempfile.mkdtemp(prefix=f".{output_path.name}.", dir=output_path.parent)
    )
    staged = temporary_root / output_path.name
    try:
        filtered.save_to_disk(str(staged), max_shard_size=max_shard_size)
        reloaded = load_from_disk(str(staged))
        if not isinstance(reloaded, DatasetDict):
            raise ValueError("release_v2 did not round-trip as a DatasetDict.")
        validate_round_trip(
            source=source, output=reloaded, deleted_ids=deleted_ids
        )
        output_counts = dataset_counts(reloaded)
        if input_counts["rows"] - output_counts["rows"] != len(deleted_ids):
            raise ValueError("release_v2 count delta does not equal the frozen union.")
        output_dataset_fingerprint = _tree_fingerprint(staged)

        ledger_rows = [deleted_by_id[value] for value in sorted(deleted_by_id)]
        ledger_path = staged / "change_ledger.jsonl"
        ledger_bytes = _jsonl_bytes(ledger_rows)
        ledger_hash = hashlib.sha256(ledger_bytes).hexdigest()
        _write_exclusive(ledger_path, ledger_bytes)
        deletion_summary = _deletion_counts(ledger_rows)
        audit_lineage = {
            split: {
                "release_manifest": str(
                    audit.releases[split].release_manifest_path
                ),
                "release_manifest_sha256": audit.releases[
                    split
                ].release_manifest_sha256,
                "result_artifact": str(audit.releases[split].result_artifact_path),
                "result_artifact_sha256": audit.releases[
                    split
                ].result_artifact_sha256,
            }
            for split in AUDIT_COHORTS
        }
        summary = {
            "schema_version": RELEASE_V2_SUMMARY_SCHEMA_VERSION,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "policy": {
                "drop_release_dispositions": sorted(DROP_DISPOSITIONS),
                "retain_release_dispositions": sorted(DISPOSITIONS - DROP_DISPOSITIONS),
                "scope": "formal D/Q plus strict explicit paired non-vul endpoints",
                "resplit": False,
                "replacement": False,
                "paired_record_cascade": True,
                "explicit_pair_sources": [
                    "SecVulEval.fixed_func_idx",
                    "CrossVul.bad_good",
                ],
                "excluded_relationships": pair_evidence["excluded_relationships"],
                "retained_rows": "all fields and original order preserved",
            },
            "frozen_contract": {
                "input_dataset_sha256": expected_input_dataset_sha256,
                "audit_dq_count": expected_audit_dq_count,
                "audit_dq_ids_sha256": expected_audit_dq_ids_sha256,
                "paired_nonvul_count": expected_paired_nonvul_count,
                "paired_nonvul_ids_sha256": expected_paired_nonvul_ids_sha256,
                "triggered_pair_record_count": expected_triggered_pair_record_count,
                "triggered_pair_records_sha256": expected_triggered_pair_records_sha256,
                "final_deleted_count": expected_final_deleted_count,
                "final_deleted_ids_sha256": expected_final_deleted_ids_sha256,
            },
            "input": {
                "dataset": str(input_path),
                "dataset_artifact": source_fingerprint,
                **input_counts,
            },
            "manual_audit": {
                "completion_manifest": str(audit.completion_manifest_path),
                "completion_manifest_sha256": audit.completion_manifest_sha256,
                "publish_transaction_id": audit.publish_transaction_id,
                "cohort_counts": _audit_counts(audit),
                "lineage": audit_lineage,
            },
            "explicit_pair_evidence": {
                **pair_evidence,
                "resolution_diagnostics": pair_diagnostics,
            },
            "changes": {
                "operation": "delete",
                **deletion_summary,
                "change_ledger": "change_ledger.jsonl",
                "change_ledger_sha256": ledger_hash,
            },
            "output": {
                "dataset": str(output_path),
                "dataset_artifact": output_dataset_fingerprint,
                **output_counts,
            },
            "validation": {name: True for name in sorted(_VALIDATION_FIELDS)},
        }
        summary_path = staged / "summary.json"
        summary_bytes = _json_bytes(summary)
        summary_hash = hashlib.sha256(summary_bytes).hexdigest()
        _write_exclusive(summary_path, summary_bytes)

        release_manifest = {
            "schema_version": RELEASE_V2_SCHEMA_VERSION,
            "status": "complete",
            "input_dataset": str(input_path),
            "input_dataset_artifact": source_fingerprint,
            "output_dataset": str(output_path),
            "output_dataset_artifact": output_dataset_fingerprint,
            "policy": {
                "drop_release_dispositions": sorted(DROP_DISPOSITIONS),
                "resplit": False,
                "replacement": False,
                "paired_record_cascade": True,
                "explicit_pair_sources": [
                    "SecVulEval.fixed_func_idx",
                    "CrossVul.bad_good",
                ],
                "excluded_relationships": pair_evidence["excluded_relationships"],
            },
            "frozen_contract": summary["frozen_contract"],
            "manual_audit_completion_manifest": str(
                audit.completion_manifest_path
            ),
            "manual_audit_completion_manifest_sha256": audit.completion_manifest_sha256,
            "manual_audit_publish_transaction_id": audit.publish_transaction_id,
            "manual_audit_releases": audit_lineage,
            "explicit_pair_evidence": pair_evidence,
            "deleted": deletion_summary,
            "artifacts_sha256": {
                "change_ledger.jsonl": ledger_hash,
                "summary.json": summary_hash,
            },
            "validation": summary["validation"],
            "publication_rule": PUBLICATION_RULE,
        }
        _validate_release_manifest_schema(release_manifest)
        manifest_path = staged / "release_manifest.json"
        manifest_bytes = _json_bytes(release_manifest)
        manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
        _write_exclusive(manifest_path, manifest_bytes)

        # Finish the expensive staged-dataset verification before refreshing the
        # mutable source anchors used at the actual commit boundary.
        _verify_release_bundle(
            directory=staged,
            expected_manifest=release_manifest,
            expected_manifest_sha256=manifest_hash,
            expected_summary=summary,
            expected_summary_sha256=summary_hash,
            expected_ledger=ledger_rows,
            expected_ledger_sha256=ledger_hash,
            source=source,
            deleted_ids=deleted_ids,
        )
        if (
            len(audit_dq_ids) != expected_audit_dq_count
            or _id_digest(audit_dq_ids) != expected_audit_dq_ids_sha256
            or len(paired_ids) != expected_paired_nonvul_count
            or _id_digest(paired_ids) != expected_paired_nonvul_ids_sha256
            or len(pair_records) != expected_triggered_pair_record_count
            or _pair_record_digest(pair_records)
            != expected_triggered_pair_records_sha256
            or len(deleted_ids) != expected_final_deleted_count
            or _id_digest(deleted_ids) != expected_final_deleted_ids_sha256
        ):
            raise ValueError("Commit-time deletion sets differ from frozen contract.")
        source_fingerprint_before = _tree_fingerprint(input_path)
        if (
            source_fingerprint_before != source_fingerprint
            or source_fingerprint_before["sha256"]
            != expected_input_dataset_sha256
        ):
            raise ValueError("release_v1 changed before fresh source validation.")
        fresh_source = _load_input_dataset(input_path)
        validate_round_trip(
            source=source, output=fresh_source, deleted_ids=set()
        )
        source_fingerprint_after = _tree_fingerprint(input_path)
        if (
            source_fingerprint_after != source_fingerprint
            or source_fingerprint_after["sha256"]
            != expected_input_dataset_sha256
        ):
            raise ValueError("release_v1 changed during fresh source validation.")
        fresh_audit = _load_audit_publication(audit.completion_manifest_path)
        if fresh_audit != audit:
            raise ValueError("Manual-audit publication changed during release_v2 build.")
        _, fresh_audit_dq = _validate_audit_identities(fresh_source, fresh_audit)
        fresh_pair_evidence, fresh_pair_anchors = _validate_pair_source_contract(
            input_path=input_path,
            secvuleval_raw_path=secvuleval_raw_path,
            crossvul_raw_path=crossvul_raw_path,
            lineage_paths=lineage_paths,
        )
        expected_pair_evidence_base = {
            key: value
            for key, value in pair_evidence.items()
            if key != "triggered_pair_records"
        }
        if fresh_pair_evidence != expected_pair_evidence_base:
            raise ValueError("Explicit-pair evidence changed before publication.")
        fresh_edges, _ = load_explicit_pair_edges_for_release(
            fresh_source,
            secvuleval_raw_path=secvuleval_raw_path,
            crossvul_raw_path=crossvul_raw_path,
            lineage_paths=lineage_paths,
        )
        fresh_paired, fresh_pair_records = _derive_paired_nonvul_rows(
            dataset=fresh_source,
            audit_dq_rows=fresh_audit_dq,
            edges=fresh_edges,
        )
        if (
            fresh_audit_dq != audit_dq_by_id
            or fresh_paired != paired_by_id
            or fresh_pair_records != pair_records
        ):
            raise ValueError("Fresh deletion derivation differs at commit boundary.")
        final_source_fingerprint = _tree_fingerprint(input_path)
        if (
            final_source_fingerprint != source_fingerprint
            or final_source_fingerprint["sha256"]
            != expected_input_dataset_sha256
        ):
            raise ValueError("release_v1 changed at the atomic commit boundary.")
        if (
            _tree_fingerprint(secvuleval_raw_path)
            != pair_evidence["secvuleval_raw"]["artifact"]
            or _tree_fingerprint(crossvul_raw_path)
            != pair_evidence["crossvul_raw"]["artifact"]
        ):
            raise ValueError("Explicit-pair raw evidence changed at commit boundary.")
        _verify_snapshot_anchors(fresh_pair_anchors, "fresh explicit-pair evidence")
        if _load_audit_publication(audit.completion_manifest_path) != audit:
            raise ValueError("Manual-audit publication changed at commit boundary.")
        _atomic_rename_no_replace(staged, output_path)
        # Never move or delete the public path after installation. Another actor
        # may replace it before this check; a failure must preserve that path for
        # explicit human isolation instead of treating it as our own bundle.
        installed = _verify_release_bundle(
            directory=output_path,
            expected_manifest=release_manifest,
            expected_manifest_sha256=manifest_hash,
            expected_summary=summary,
            expected_summary_sha256=summary_hash,
            expected_ledger=ledger_rows,
            expected_ledger_sha256=ledger_hash,
            source=fresh_source,
            deleted_ids=deleted_ids,
        )
    finally:
        shutil.rmtree(temporary_root, ignore_errors=True)

    if len(decisions) != sum(
        len(audit.releases[split].decisions) for split in AUDIT_COHORTS
    ):
        raise ValueError("Internal audit-decision count changed unexpectedly.")
    return installed


__all__ = [
    "build_release_v2_dq_pairs_filtered",
    "RELEASE_V2_SCHEMA_VERSION",
    "RELEASE_V2_SUMMARY_SCHEMA_VERSION",
]
