from __future__ import annotations

import hashlib


def find_raw_string_end(code: str, start: int) -> int | None:
    prefixes = ("u8R", "LR", "uR", "UR", "R")
    for prefix in prefixes:
        if not code.startswith(prefix + '"', start):
            continue
        delim_start = start + len(prefix) + 1
        paren = code.find("(", delim_start)
        if paren == -1:
            return None
        delimiter = code[delim_start:paren]
        if any(ch.isspace() or ch in "\\()" for ch in delimiter):
            return None
        terminator = ")" + delimiter + '"'
        end = code.find(terminator, paren + 1)
        if end == -1:
            raise ValueError("unterminated_raw_string_literal")
        return end + len(terminator)
    return None


def canonical_hash(code: str) -> tuple[str, tuple[str, ...]]:
    """Hash C/C++-like code after removing whitespace and comments.

    Returns ``(digest, issues)``. A non-empty ``issues`` tuple means the code
    should be treated as lexically invalid for clean/dedup stages.
    """

    if not code.strip():
        return "", ("empty_code",)

    hasher = hashlib.blake2b(digest_size=16)
    i = 0
    n = len(code)
    token_count = 0
    issues: list[str] = []

    def add_token(token: str) -> None:
        nonlocal token_count
        token_count += 1
        hasher.update(token.encode("utf-8", errors="surrogatepass"))
        hasher.update(b"\x1f")

    while i < n:
        ch = code[i]

        if ch.isspace():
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
                    add_token("/")
                    add_token("*")
                    i += 2
                    continue
                i = end + 2
                continue

        try:
            raw_end = find_raw_string_end(code, i)
        except ValueError as exc:
            issues.append(str(exc))
            add_token(code[i])
            i += 1
            continue
        if raw_end is not None:
            add_token(code[i:raw_end])
            i = raw_end
            continue

        if ch in {"'", '"'}:
            quote = ch
            start = i
            i += 1
            while i < n:
                if code[i] in "\r\n":
                    issue = "malformed_char_literal" if quote == "'" else "malformed_string_literal"
                    issues.append(issue)
                    i = start + 1
                    add_token(quote)
                    break
                if code[i] == "\\":
                    i += 2
                    continue
                if code[i] == quote:
                    i += 1
                    add_token(code[start:i])
                    break
                i += 1
            else:
                issue = "unterminated_char_literal" if quote == "'" else "unterminated_string_literal"
                issues.append(issue)
                i = start + 1
                add_token(quote)
            continue

        if ch.isalpha() or ch == "_" or ch == "$":
            start = i
            i += 1
            while i < n and (code[i].isalnum() or code[i] in {"_", "$"}):
                i += 1
            add_token(code[start:i])
            continue

        if ch.isdigit():
            start = i
            i += 1
            while i < n and (code[i].isalnum() or code[i] in {"_", ".", "+", "-"}):
                if code[i] in {"+", "-"} and code[i - 1] not in {"e", "E", "p", "P"}:
                    break
                i += 1
            add_token(code[start:i])
            continue

        add_token(ch)
        i += 1

    if token_count == 0:
        issues.append("no_canonical_tokens")
        return "", tuple(dict.fromkeys(issues))
    return hasher.hexdigest(), tuple(dict.fromkeys(issues))
