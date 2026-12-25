from __future__ import annotations

DEFAULT_TOKENIZER = "gpt2"
DEFAULT_MIN_CODE_TOKENS = 100
DEFAULT_MAX_CODE_TOKENS = 100_000
DEFAULT_MAX_FORMAT_BYTES = 100_000

TOKEN_BUCKETS = [
    ("[0, 100)", 0, 100),
    ("[100, 1,000)", 100, 1_000),
    ("[1,000, 10,000)", 1_000, 10_000),
    ("[10,000, 50,000)", 10_000, 50_000),
    ("[50,000, 100,000)", 50_000, 100_000),
    ("[100,000, +inf)", 100_000, None),
]

CLANG_FORMAT_STYLE = {
    "BasedOnStyle": "LLVM",
    "IndentWidth": 4,
    "TabWidth": 4,
    "BreakBeforeBraces": "Attach",
    "ColumnLimit": 0,
    "SortIncludes": "Never",
    "SortUsingDeclarations": "Never",
    "QualifierAlignment": "Leave",
    "SkipMacroDefinitionBody": True,
}
