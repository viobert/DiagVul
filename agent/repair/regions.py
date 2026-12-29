from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ChangedRegion:
    old_start_line: int
    old_end_line: int
    new_start_line: int
    new_end_line: int
    old_code: str
    new_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "old_start_line": self.old_start_line,
            "old_end_line": self.old_end_line,
            "new_start_line": self.new_start_line,
            "new_end_line": self.new_end_line,
            "old_code": self.old_code,
            "new_code": self.new_code,
        }


@dataclass(frozen=True)
class RegionApplyResult:
    code: str
    patch_diff: str
    changed_regions: list[dict[str, Any]]


def _line_range_text(lines: list[str], start_line: int, end_line: int) -> str:
    if start_line > end_line:
        return ""
    return "\n".join(lines[start_line - 1 : end_line])


def _normalize_region(raw: Any, *, line_count: int) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Every patched region must be an object.")
    try:
        start_line = int(raw.get("replace_start_line"))
        end_line = int(raw.get("replace_end_line"))
    except (TypeError, ValueError) as exc:
        raise ValueError("Region line numbers must be integers.") from exc
    if start_line < 1 or end_line < 1:
        raise ValueError("Region line numbers must be one-based.")
    if start_line > end_line:
        raise ValueError("Region replace_start_line must be <= replace_end_line.")
    if end_line > line_count:
        raise ValueError(
            f"Region line range {start_line}-{end_line} exceeds code line count "
            f"{line_count}."
        )
    code_lines = raw.get("code")
    if not isinstance(code_lines, list) or any(
        not isinstance(item, str) for item in code_lines
    ):
        raise ValueError("Region code must be a list of strings.")
    if any("\n" in item or "\r" in item for item in code_lines):
        raise ValueError("Region code items must be single source-code lines.")
    return {
        "replace_start_line": start_line,
        "replace_end_line": end_line,
        "code": list(code_lines),
    }


def normalize_regions(regions: Any, *, line_count: int) -> list[dict[str, Any]]:
    if not isinstance(regions, list) or not regions:
        raise ValueError("regions must be a non-empty list.")
    normalized = [_normalize_region(region, line_count=line_count) for region in regions]
    ordered = sorted(normalized, key=lambda item: item["replace_start_line"])
    previous_end = 0
    for region in ordered:
        start_line = int(region["replace_start_line"])
        end_line = int(region["replace_end_line"])
        if start_line <= previous_end:
            raise ValueError("regions must not overlap.")
        previous_end = end_line
    return ordered


def apply_regions(code: str, regions: Any) -> RegionApplyResult:
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Cannot apply regions to empty code.")
    trailing_newline = code.endswith("\n")
    original_lines = code.splitlines()
    normalized = normalize_regions(regions, line_count=len(original_lines))
    new_lines = list(original_lines)
    changed: list[ChangedRegion] = []
    line_delta = 0
    for region in normalized:
        start_line = int(region["replace_start_line"])
        end_line = int(region["replace_end_line"])
        replacement = list(region["code"])
        new_start = start_line + line_delta
        new_end = new_start + len(replacement) - 1
        changed.append(
            ChangedRegion(
                old_start_line=start_line,
                old_end_line=end_line,
                new_start_line=new_start,
                new_end_line=new_end,
                old_code=_line_range_text(original_lines, start_line, end_line),
                new_code="\n".join(replacement),
            )
        )
        line_delta += len(replacement) - (end_line - start_line + 1)

    for region in sorted(
        normalized,
        key=lambda item: item["replace_start_line"],
        reverse=True,
    ):
        start_line = int(region["replace_start_line"])
        end_line = int(region["replace_end_line"])
        replacement = list(region["code"])
        new_lines[start_line - 1 : end_line] = replacement
    candidate = "\n".join(new_lines)
    if trailing_newline and candidate:
        candidate += "\n"
    if not candidate.strip():
        raise ValueError("Applying patched regions produced empty code.")
    diff_lines = list(
        difflib.unified_diff(
            original_lines,
            candidate.splitlines(),
            fromfile="current_code",
            tofile="candidate_code",
            lineterm="",
        )
    )
    patch_diff = "\n".join(diff_lines)
    if patch_diff:
        patch_diff += "\n"
    return RegionApplyResult(
        code=candidate,
        patch_diff=patch_diff,
        changed_regions=[
            item.to_dict()
            for item in sorted(changed, key=lambda region: region.old_start_line)
        ],
    )
