from __future__ import annotations


_INCOMPLETE_TERMINAL_TOKENS = (
    "||",
    "&&",
    "<<",
    ">>",
    "->",
    ",",
    "|",
    "&",
    "^",
    "+",
    "-",
    "*",
    "/",
    "%",
    "=",
    "?",
    ":",
    "(",
    "[",
    "{",
    "\\",
)


def _code_without_comments(code: str) -> tuple[str, str | None]:
    """Remove comments while preserving literals and report unterminated constructs."""
    output: list[str] = []
    state = "code"
    quote = ""
    index = 0
    while index < len(code):
        char = code[index]
        next_char = code[index + 1] if index + 1 < len(code) else ""
        if state == "line_comment":
            if char == "\n":
                output.append(char)
                state = "code"
            index += 1
            continue
        if state == "block_comment":
            if char == "*" and next_char == "/":
                state = "code"
                index += 2
            else:
                index += 1
            continue
        if state == "literal":
            output.append(char)
            if char == "\\" and next_char:
                output.append(next_char)
                index += 2
                continue
            if char == quote:
                state = "code"
            index += 1
            continue
        if char == "/" and next_char == "/":
            state = "line_comment"
            index += 2
            continue
        if char == "/" and next_char == "*":
            state = "block_comment"
            index += 2
            continue
        output.append(char)
        if char in {'"', "'"}:
            state = "literal"
            quote = char
        index += 1

    if state == "block_comment":
        return "".join(output), "The code ends inside an unterminated block comment."
    if state == "literal":
        kind = "string" if quote == '"' else "character"
        return "".join(output), f"The code ends inside an unterminated {kind} literal."
    return "".join(output), None


def definite_code_input_defect(code: str) -> str | None:
    """Return only high-confidence lexical truncation defects.

    This intentionally does not reject every parser error: real C/C++ snippets often
    contain project macros that a standalone parser cannot expand.
    """
    if not str(code).strip():
        return "The code input is empty."
    uncommented, lexical_error = _code_without_comments(str(code))
    if lexical_error:
        return lexical_error
    stripped = uncommented.rstrip()
    for token in _INCOMPLETE_TERMINAL_TOKENS:
        if stripped.endswith(token):
            return (
                f"The code ends with terminal token {token!r}, which requires a "
                "following expression, declarator, statement, or closing construct."
            )
    return None
