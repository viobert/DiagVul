"""Deterministic advisory clustering for vulnerability repair candidates."""

from __future__ import annotations

from difflib import SequenceMatcher
import hashlib
import json
import re
from typing import Iterable


_WHITESPACE = re.compile(r"\s+")


def _normalized_lines(source: str) -> list[str]:
    return [_WHITESPACE.sub(" ", line.strip()) for line in source.splitlines()]


def edit_signature_sha256(code: str, fixed_code: str) -> str:
    """Hash only normalized, non-equal line-edit chunks of a before/after pair."""

    before = _normalized_lines(code)
    after = _normalized_lines(fixed_code)
    edits: list[dict[str, object]] = []
    for operation, before_start, before_end, after_start, after_end in SequenceMatcher(
        None,
        before,
        after,
        autojunk=False,
    ).get_opcodes():
        if operation == "equal":
            continue
        edits.append(
            {
                "operation": operation,
                "before": before[before_start:before_end],
                "after": after[after_start:after_end],
            }
        )
    payload = json.dumps(
        edits,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def repair_cluster_id(edit_signature: str) -> str:
    return f"repair_{edit_signature}"


def lineage_cluster_ids(
    edit_signature: str,
    repositories: Iterable[str],
) -> list[str]:
    """Return one repository-scoped lineage id per distinct repository."""

    return [
        "lineage_"
        + hashlib.sha256(f"{repository}\0{edit_signature}".encode("utf-8")).hexdigest()
        for repository in sorted(set(repositories))
    ]
