from __future__ import annotations

import json
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from diagvul.clean.defaults import CLANG_FORMAT_STYLE, DEFAULT_MAX_FORMAT_BYTES
from diagvul.clean.lexical import find_raw_string_end


@dataclass(frozen=True)
class Token:
    text: str
    start_line: int
    end_line: int


@dataclass(frozen=True)
class StripResult:
    text: str
    output_to_original_line: list[int]
    dropped_blank_or_comment_lines: list[int]
    issues: list[str]


@dataclass(frozen=True)
class PreparedText:
    guarded_text: str
    before_tokens: list[Token]
    before_issues: list[str]
    strip_issues: list[str]
    output_to_original_line: list[int]
    dropped_blank_or_comment_lines: list[int]
    protected_ranges: list[tuple[int, int]]
    skip_clang_format: bool
    skip_reasons: list[str]

def remove_comments_keep_layout(code: str) -> tuple[str, list[str]]:
    issues: list[str] = []
    out: list[str] = []
    i = 0
    n = len(code)

    def append_separator() -> None:
        if out and out[-1] not in {" ", "\n", "\r", "\t"}:
            out.append(" ")

    while i < n:
        ch = code[i]

        if ch == "/" and i + 1 < n:
            nxt = code[i + 1]
            if nxt == "/":
                append_separator()
                i += 2
                while i < n and code[i] not in "\r\n":
                    i += 1
                continue
            if nxt == "*":
                end = code.find("*/", i + 2)
                if end == -1:
                    issues.append("unterminated_block_comment")
                    append_separator()
                    i += 2
                    continue
                append_separator()
                comment = code[i : end + 2]
                for item in comment:
                    if item in "\r\n":
                        out.append(item)
                append_separator()
                i = end + 2
                continue

        try:
            raw_end = find_raw_string_end(code, i)
        except ValueError as exc:
            issues.append(str(exc))
            raw_end = None
        if raw_end is not None:
            out.append(code[i:raw_end])
            i = raw_end
            continue

        if ch in {"'", '"'}:
            quote = ch
            start = i
            closed = False
            i += 1
            while i < n:
                if code[i] in "\r\n":
                    issues.append(
                        "malformed_char_literal" if quote == "'" else "malformed_string_literal"
                    )
                    break
                if code[i] == "\\":
                    i += 2
                    continue
                if code[i] == quote:
                    i += 1
                    out.append(code[start:i])
                    closed = True
                    break
                i += 1
            else:
                issues.append(
                    "unterminated_char_literal" if quote == "'" else "unterminated_string_literal"
                )
            if not closed and i < n and code[i] in "\r\n":
                out.append(code[start:i])
            continue

        out.append(ch)
        i += 1

    return "".join(out), list(dict.fromkeys(issues))


def strip_comments_for_format(code: str) -> StripResult:
    layout_text, issues = remove_comments_keep_layout(code)
    layout_lines = layout_text.splitlines()
    original_lines = code.splitlines()
    if len(layout_lines) < len(original_lines):
        layout_lines.extend("" for _ in range(len(original_lines) - len(layout_lines)))

    output_lines: list[str] = []
    output_to_original_line: list[int] = []
    dropped_blank_or_comment_lines: list[int] = []
    previous_blank = False
    for idx, line in enumerate(layout_lines[: len(original_lines)], start=1):
        if line.strip():
            output_lines.append(line.rstrip())
            output_to_original_line.append(idx)
            previous_blank = False
            continue
        dropped_blank_or_comment_lines.append(idx)
        if output_lines and not previous_blank:
            output_lines.append("")
            output_to_original_line.append(idx)
            previous_blank = True

    while output_lines and not output_lines[-1].strip():
        output_lines.pop()
        output_to_original_line.pop()
    return StripResult(
        text="\n".join(output_lines) + ("\n" if output_lines else ""),
        output_to_original_line=output_to_original_line,
        dropped_blank_or_comment_lines=dropped_blank_or_comment_lines,
        issues=issues,
    )


def lex_tokens(code: str) -> tuple[list[Token], list[str]]:
    tokens: list[Token] = []
    issues: list[str] = []
    i = 0
    n = len(code)
    current_line = 1

    def add(text: str, start: int, end: int) -> None:
        nonlocal current_line
        newline_count = code.count("\n", start, end)
        tokens.append(Token(text=text, start_line=current_line, end_line=current_line + newline_count))
        current_line += newline_count

    while i < n:
        ch = code[i]
        if ch.isspace():
            if ch == "\n":
                current_line += 1
            i += 1
            continue

        if ch == "/" and i + 1 < n:
            nxt = code[i + 1]
            if nxt == "/":
                i += 2
                while i < n and code[i] not in "\r\n":
                    i += 1
                continue
            if nxt == "*":
                end = code.find("*/", i + 2)
                if end == -1:
                    issues.append("unterminated_block_comment")
                    add("/", i, i + 1)
                    i += 1
                    continue
                current_line += code.count("\n", i, end + 2)
                i = end + 2
                continue

        try:
            raw_end = find_raw_string_end(code, i)
        except ValueError as exc:
            issues.append(str(exc))
            raw_end = None
        if raw_end is not None:
            add(code[i:raw_end], i, raw_end)
            i = raw_end
            continue

        if ch in {"'", '"'}:
            quote = ch
            start = i
            closed = False
            i += 1
            while i < n:
                if code[i] in "\r\n":
                    issues.append(
                        "malformed_char_literal" if quote == "'" else "malformed_string_literal"
                    )
                    break
                if code[i] == "\\":
                    i += 2
                    continue
                if code[i] == quote:
                    i += 1
                    add(code[start:i], start, i)
                    closed = True
                    break
                i += 1
            else:
                issues.append(
                    "unterminated_char_literal" if quote == "'" else "unterminated_string_literal"
                )
            if not closed and i < n and code[i] in "\r\n":
                add(code[start:i], start, i)
            continue

        if ch.isalpha() or ch == "_" or ch == "$":
            start = i
            i += 1
            while i < n and (code[i].isalnum() or code[i] in {"_", "$"}):
                i += 1
            add(code[start:i], start, i)
            continue

        if ch.isdigit():
            start = i
            i += 1
            while i < n and (code[i].isalnum() or code[i] in {"_", ".", "+", "-"}):
                if code[i] in {"+", "-"} and code[i - 1] not in {"e", "E", "p", "P"}:
                    break
                i += 1
            add(code[start:i], start, i)
            continue

        add(ch, i, i + 1)
        i += 1

    return tokens, list(dict.fromkeys(issues))


def token_lines(tokens: list[Token]) -> set[int]:
    lines: set[int] = set()
    for token in tokens:
        lines.update(range(token.start_line, token.end_line + 1))
    return lines


def _is_macro_start(line: str) -> bool:
    return line.lstrip().startswith("#define")


def _is_preprocessor_directive(line: str) -> bool:
    return line.lstrip().startswith("#")


def _is_large_initializer_start(line: str) -> bool:
    stripped = line.strip()
    return "[]" in stripped and "=" in stripped and "{" in stripped


def _has_line_continuation(line: str) -> bool:
    return line.rstrip().endswith("\\")


def _merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if not merged or start > merged[-1][1] + 1:
            merged.append((start, end))
            continue
        prev_start, prev_end = merged[-1]
        merged[-1] = (prev_start, max(prev_end, end))
    return merged


def protected_ranges(lines: list[str]) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if _is_macro_start(line) or _is_preprocessor_directive(line):
            start = i
            has_continuation = lines[i].rstrip().endswith("\\")
            while has_continuation and i + 1 < len(lines):
                i += 1
                if not lines[i].strip():
                    continue
                has_continuation = lines[i].rstrip().endswith("\\")
            ranges.append((start, i))
            i += 1
            continue

        if _has_line_continuation(line):
            start = i
            while i + 1 < len(lines) and _has_line_continuation(lines[i]):
                i += 1
            ranges.append((start, i))
            i += 1
            continue

        if _is_large_initializer_start(line):
            start = i
            brace_depth = line.count("{") - line.count("}")
            comma_count = line.count(",")
            j = i + 1
            while j < len(lines) and brace_depth > 0:
                brace_depth += lines[j].count("{") - lines[j].count("}")
                comma_count += lines[j].count(",")
                if brace_depth <= 0 and ";" in lines[j]:
                    break
                j += 1
            if j > start and comma_count >= 20:
                ranges.append((start, min(j, len(lines) - 1)))
                i = min(j + 1, len(lines))
                continue
        i += 1
    return _merge_ranges(ranges)


def add_clang_format_guards(code: str) -> str:
    lines = code.splitlines()
    ranges = protected_ranges(lines)
    if not ranges:
        return code

    range_by_start = {start: end for start, end in ranges}
    guarded: list[str] = []
    i = 0
    while i < len(lines):
        if i in range_by_start:
            guarded.append("// clang-format off")
            end = range_by_start[i]
            guarded.extend(lines[i : end + 1])
            guarded.append("// clang-format on")
            i = end + 1
            continue
        guarded.append(lines[i])
        i += 1
    return "\n".join(guarded) + ("\n" if guarded else "")


def remove_clang_format_guards(code: str) -> str:
    lines = [
        line
        for line in code.splitlines()
        if line.strip() not in {"// clang-format off", "// clang-format on"}
    ]
    return "\n".join(lines) + ("\n" if lines else "")


class ClangFormatter:
    def __init__(self, clang_format_path: Path) -> None:
        self.path = Path(clang_format_path)
        self.version = self._read_version()
        self.style = dict(CLANG_FORMAT_STYLE)

    def _read_version(self) -> str:
        proc = subprocess.run(
            [str(self.path), "--version"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or "Failed to run clang-format --version")
        return proc.stdout.strip()

    def format(self, code: str) -> str:
        style = json.dumps(self.style, separators=(",", ":"))
        proc = subprocess.run(
            [str(self.path), f"--style={style}", "--assume-filename=sample.cpp"],
            input=code,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or f"clang-format failed with code {proc.returncode}")
        return proc.stdout

    def format_files(self, paths: list[Path], file_list_path: Path) -> None:
        style = json.dumps(self.style, separators=(",", ":"))
        file_list_path.write_text("\n".join(str(path) for path in paths) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [str(self.path), "-i", f"--style={style}", f"--files={file_list_path}"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or f"clang-format batch failed with code {proc.returncode}")


def _chunk_paths(paths: list[Path], workers: int) -> list[list[Path]]:
    if not paths:
        return []
    worker_count = max(1, min(workers, len(paths)))
    chunk_size = (len(paths) + worker_count - 1) // worker_count
    return [paths[index : index + chunk_size] for index in range(0, len(paths), chunk_size)]


def format_files_parallel(
    *,
    formatter: ClangFormatter,
    paths: list[Path],
    file_list_prefix: Path,
    workers: int,
) -> None:
    chunks = _chunk_paths(paths, workers)
    if not chunks:
        return
    if len(chunks) == 1:
        formatter.format_files(chunks[0], file_list_prefix.with_suffix(".txt"))
        return
    with ThreadPoolExecutor(max_workers=len(chunks)) as executor:
        futures = [
            executor.submit(formatter.format_files, chunk, file_list_prefix.with_name(f"{file_list_prefix.name}_{idx}.txt"))
            for idx, chunk in enumerate(chunks)
        ]
        for future in as_completed(futures):
            future.result()


def _token_mismatch(before_tokens: list[Token], after_tokens: list[Token]) -> dict[str, Any] | None:
    before_texts = [item.text for item in before_tokens]
    after_texts = [item.text for item in after_tokens]
    if before_texts == after_texts:
        return None
    for idx, (left, right) in enumerate(zip(before_texts, after_texts)):
        if left != right:
            return {"index": idx, "before": left, "after": right}
    index = min(len(before_texts), len(after_texts))
    return {
        "index": index,
        "before": "<end>" if len(before_texts) <= len(after_texts) else before_texts[index],
        "after": "<end>" if len(after_texts) <= len(before_texts) else after_texts[index],
    }


def prepare_text_for_normalization(
    code: str,
    max_format_bytes: int,
    needs_tokens: bool = False,
) -> PreparedText:
    strip_result = strip_comments_for_format(code)
    stripped_lines = strip_result.text.splitlines()
    skip_reasons: list[str] = []
    if any(_has_line_continuation(line) for line in stripped_lines):
        skip_reasons.append("line_continuation")
    if len(strip_result.text.encode("utf-8", errors="surrogatepass")) > max_format_bytes:
        skip_reasons.append("large_text")
    skip_clang_format = bool(skip_reasons)
    before_tokens, before_issues = (
        lex_tokens(strip_result.text) if needs_tokens or not skip_clang_format else ([], [])
    )
    guarded = strip_result.text if skip_clang_format else add_clang_format_guards(strip_result.text)
    return PreparedText(
        guarded_text=guarded,
        before_tokens=before_tokens,
        before_issues=before_issues,
        strip_issues=strip_result.issues,
        output_to_original_line=strip_result.output_to_original_line,
        dropped_blank_or_comment_lines=strip_result.dropped_blank_or_comment_lines,
        protected_ranges=protected_ranges(stripped_lines),
        skip_clang_format=skip_clang_format,
        skip_reasons=skip_reasons,
    )


def finalize_normalized_text(prepared: PreparedText, formatted_guarded: str) -> dict[str, Any]:
    formatted = remove_clang_format_guards(formatted_guarded)
    if prepared.skip_clang_format and formatted == prepared.guarded_text:
        after_tokens = prepared.before_tokens
        after_issues = prepared.before_issues
        mismatch = None
    else:
        after_tokens, after_issues = lex_tokens(formatted)
        mismatch = _token_mismatch(prepared.before_tokens, after_tokens)
    return {
        "formatted": formatted,
        "before_tokens": prepared.before_tokens,
        "after_tokens": after_tokens,
        "strip_issues": prepared.strip_issues,
        "output_to_original_line": prepared.output_to_original_line,
        "dropped_blank_or_comment_lines": prepared.dropped_blank_or_comment_lines,
        "protected_ranges": prepared.protected_ranges,
        "before_issues": prepared.before_issues,
        "after_issues": after_issues,
        "token_sequence_equal": mismatch is None,
        "mismatch_at": mismatch,
    }


def normalize_text(
    code: str,
    formatter: ClangFormatter,
    max_format_bytes: int = DEFAULT_MAX_FORMAT_BYTES,
) -> dict[str, Any]:
    prepared = prepare_text_for_normalization(code, max_format_bytes)
    formatted_guarded = prepared.guarded_text if prepared.skip_clang_format else formatter.format(prepared.guarded_text)
    return finalize_normalized_text(prepared, formatted_guarded)


def map_lines(
    lines: list[int],
    before_tokens: list[Token],
    after_tokens: list[Token],
    output_to_original_line: list[int],
    original_code_token_lines: set[int],
) -> dict[str, Any]:
    if len(before_tokens) != len(after_tokens):
        raise ValueError("Token length mismatch prevents line mapping.")
    mapped: set[int] = set()
    unmapped_code_lines: list[int] = []
    comment_or_blank_lines: list[int] = []
    original_line_to_token_indexes: dict[int, list[int]] = defaultdict(list)

    for idx, token in enumerate(before_tokens):
        for line in range(token.start_line, token.end_line + 1):
            if 1 <= line <= len(output_to_original_line):
                original_line_to_token_indexes[output_to_original_line[line - 1]].append(idx)

    for line in lines:
        indexes = original_line_to_token_indexes.get(line, [])
        if not indexes:
            if line in original_code_token_lines:
                unmapped_code_lines.append(line)
            else:
                comment_or_blank_lines.append(line)
            continue
        for idx in indexes:
            token = after_tokens[idx]
            mapped.update(range(token.start_line, token.end_line + 1))
    return {
        "mapped_lines": sorted(mapped),
        "unmapped_code_lines": unmapped_code_lines,
        "comment_or_blank_lines": comment_or_blank_lines,
    }
