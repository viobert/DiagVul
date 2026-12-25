from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any


SOURCE_PROVENANCE_SCHEMA_VERSION = "diagvul.source-provenance.v1"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
GIT_OBJECT_PATTERN = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")


def _canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _git(project_root: Path, *arguments: str) -> bytes:
    environment = dict(os.environ)
    environment.update(
        {
            "LC_ALL": "C",
            "GIT_CONFIG_NOSYSTEM": "1",
        }
    )
    completed = subprocess.run(
        ("git", "-C", str(project_root), *arguments),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        env=environment,
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"git {' '.join(arguments)} failed for {project_root}: {detail}"
        )
    return completed.stdout


def _git_text(project_root: Path, *arguments: str) -> str:
    try:
        value = _git(project_root, *arguments).decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise ValueError("git returned a non-UTF-8 identity") from exc
    if not value:
        raise ValueError(f"git {' '.join(arguments)} returned an empty identity")
    return value


def _file_record(project_root: Path, relative: str) -> dict[str, Any]:
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"unsafe untracked path returned by git: {relative!r}")
    path = project_root / relative_path

    before = path.lstat()
    if stat.S_ISREG(before.st_mode):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        kind = "file"
        size = before.st_size
    elif stat.S_ISLNK(before.st_mode):
        target = os.readlink(path).encode("utf-8")
        digest = hashlib.sha256(target)
        kind = "symlink"
        size = len(target)
    else:
        raise ValueError(
            f"untracked repository entry is not a regular file or symlink: {relative}"
        )
    after = path.lstat()
    identity_before = (
        before.st_mode,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )
    identity_after = (
        after.st_mode,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    )
    if identity_before != identity_after:
        raise RuntimeError(
            f"untracked repository entry changed while hashing: {relative}"
        )
    return {
        "path": relative_path.as_posix(),
        "kind": kind,
        "size": size,
        "sha256": digest.hexdigest(),
    }


def collect_source_provenance(project_root: Path) -> dict[str, Any]:
    """Capture one deterministic identity for the checked-out source tree."""

    project_root = project_root.resolve()
    if not project_root.is_dir():
        raise NotADirectoryError(f"project root not found: {project_root}")
    git_root = Path(_git_text(project_root, "rev-parse", "--show-toplevel")).resolve()
    if git_root != project_root:
        raise ValueError(
            "project root must equal the Git worktree root: "
            f"project={project_root}, git={git_root}"
        )
    head = _git_text(project_root, "rev-parse", "HEAD")
    tree = _git_text(project_root, "rev-parse", "HEAD^{tree}")
    if GIT_OBJECT_PATTERN.fullmatch(head) is None:
        raise ValueError("Git HEAD is not a canonical object ID")
    if GIT_OBJECT_PATTERN.fullmatch(tree) is None:
        raise ValueError("Git HEAD tree is not a canonical object ID")

    tracked_diff = _git(
        project_root,
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--binary",
        "--full-index",
        "HEAD",
        "--",
    )
    raw_untracked = _git(
        project_root,
        "ls-files",
        "--others",
        "--exclude-standard",
        "-z",
        "--",
    )
    try:
        relative_paths = [
            item.decode("utf-8") for item in raw_untracked.split(b"\0") if item
        ]
    except UnicodeDecodeError as exc:
        raise ValueError("untracked repository path is not UTF-8") from exc
    if len(relative_paths) != len(set(relative_paths)):
        raise ValueError("git returned duplicate untracked paths")
    entries = sorted(
        (_file_record(project_root, relative) for relative in relative_paths),
        key=lambda item: item["path"],
    )
    core = {
        "schema_version": SOURCE_PROVENANCE_SCHEMA_VERSION,
        "git_head": head,
        "git_head_tree": tree,
        "dirty": bool(tracked_diff or entries),
        "tracked_diff_bytes": len(tracked_diff),
        "tracked_diff_sha256": hashlib.sha256(tracked_diff).hexdigest(),
        "untracked_source_manifest": entries,
        "untracked_source_manifest_sha256": _canonical_json_sha256(entries),
    }
    return core | {"snapshot_sha256": _canonical_json_sha256(core)}


def validate_source_provenance(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("source provenance must be an object")
    expected_fields = {
        "schema_version",
        "git_head",
        "git_head_tree",
        "dirty",
        "tracked_diff_bytes",
        "tracked_diff_sha256",
        "untracked_source_manifest",
        "untracked_source_manifest_sha256",
        "snapshot_sha256",
    }
    if set(value) != expected_fields:
        raise ValueError(
            "source provenance fields changed: "
            f"missing={sorted(expected_fields - set(value))}, "
            f"unknown={sorted(set(value) - expected_fields)}"
        )
    if value["schema_version"] != SOURCE_PROVENANCE_SCHEMA_VERSION:
        raise ValueError("source provenance schema changed")
    for field in ("git_head", "git_head_tree"):
        if not isinstance(value[field], str) or GIT_OBJECT_PATTERN.fullmatch(
            value[field]
        ) is None:
            raise ValueError(f"source provenance {field} is invalid")
    if type(value["dirty"]) is not bool:
        raise TypeError("source provenance dirty must be a boolean")
    diff_bytes = value["tracked_diff_bytes"]
    if isinstance(diff_bytes, bool) or not isinstance(diff_bytes, int) or diff_bytes < 0:
        raise TypeError("source provenance tracked_diff_bytes must be non-negative")
    for field in (
        "tracked_diff_sha256",
        "untracked_source_manifest_sha256",
        "snapshot_sha256",
    ):
        if not isinstance(value[field], str) or SHA256_PATTERN.fullmatch(
            value[field]
        ) is None:
            raise ValueError(f"source provenance {field} is invalid")

    raw_entries = value["untracked_source_manifest"]
    if not isinstance(raw_entries, list):
        raise TypeError("untracked source manifest must be an array")
    entries: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_entries):
        if not isinstance(raw, Mapping) or set(raw) != {
            "path",
            "kind",
            "size",
            "sha256",
        }:
            raise ValueError(f"untracked source manifest entry {index} changed")
        path = raw["path"]
        if (
            not isinstance(path, str)
            or not path
            or Path(path).is_absolute()
            or ".." in Path(path).parts
        ):
            raise ValueError(f"untracked source manifest path {index} is unsafe")
        if raw["kind"] not in {"file", "symlink"}:
            raise ValueError(f"untracked source manifest kind {index} is invalid")
        size = raw["size"]
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise TypeError(f"untracked source manifest size {index} is invalid")
        sha256 = raw["sha256"]
        if not isinstance(sha256, str) or SHA256_PATTERN.fullmatch(sha256) is None:
            raise ValueError(f"untracked source manifest SHA {index} is invalid")
        entries.append(dict(raw))
    if [entry["path"] for entry in entries] != sorted(
        entry["path"] for entry in entries
    ) or len({entry["path"] for entry in entries}) != len(entries):
        raise ValueError("untracked source manifest must be sorted and unique")
    if _canonical_json_sha256(entries) != value["untracked_source_manifest_sha256"]:
        raise ValueError("untracked source manifest SHA-256 mismatch")
    if value["dirty"] is not bool(diff_bytes or entries):
        raise ValueError("source provenance dirty state is inconsistent")

    normalized = dict(value)
    normalized["untracked_source_manifest"] = entries
    snapshot_sha256 = normalized.pop("snapshot_sha256")
    if _canonical_json_sha256(normalized) != snapshot_sha256:
        raise ValueError("source provenance snapshot SHA-256 mismatch")
    normalized["snapshot_sha256"] = snapshot_sha256
    return normalized


def assert_source_provenance_current(
    project_root: Path,
    expected: Mapping[str, Any],
) -> dict[str, Any]:
    frozen = validate_source_provenance(expected)
    current = collect_source_provenance(project_root)
    if current != frozen:
        raise ValueError(
            "source worktree changed after runtime resolution: "
            f"expected={frozen['snapshot_sha256']}, "
            f"actual={current['snapshot_sha256']}"
        )
    return frozen


__all__ = [
    "SOURCE_PROVENANCE_SCHEMA_VERSION",
    "assert_source_provenance_current",
    "collect_source_provenance",
    "validate_source_provenance",
]
