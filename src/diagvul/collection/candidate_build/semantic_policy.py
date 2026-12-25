"""Deterministic advisory-to-source relevance policy for candidate building.

The helpers in this module intentionally use only high-confidence lexical
evidence.  They do not decide whether a candidate is vulnerable; they provide
stable exclusion/review signals and a canonical preference when one exact code
pair has more than one CVE association.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import difflib
from pathlib import PurePosixPath
import re
from typing import Any


_CPP_SUFFIXES = frozenset(
    {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}
)
_NONPRODUCTION_POLICY = "nonproduction_c_cpp_path_v2"
_NONREPAIR_COMMIT_POLICY = "nonrepair_commit_message_v1"
_NONEXECUTABLE_VUL_POLICY = "nonexecutable_vul_change_v3"
_NEUTRAL_ALIGNMENT_CALLSITE_POLICY = "neutral_alignment_callsite_vul_v1"
_NEGATIVE_ADVISORY_SCOPE_POLICY = "explicit_advisory_negative_scope_v1"
_OPAQUE_DEPENDENCY_UPDATE_POLICY = "opaque_dependency_version_update_v1"

_DOCUMENTATION_SUBJECT = re.compile(
    r"^(?:doc|docs|documentation)(?:\([^()\r\n]+\))?:",
    re.IGNORECASE,
)
_NO_FUNCTIONAL_CHANGE = re.compile(
    r"(?<![A-Za-z0-9_])no[ \t]+functional[ \t]+change[ \t]+intended"
    r"(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_SOURCE_BLOCK_KINDS = frozenset(
    {"function", "method", "type", "global", "macro", "preprocessor"}
)
_CPP_PUNCTUATORS = tuple(
    sorted(
        {
            "%:%:",
            "<=>",
            ">>=",
            "<<=",
            "...",
            "->*",
            "::",
            ".*",
            "->",
            "++",
            "--",
            "<<",
            ">>",
            "<=",
            ">=",
            "==",
            "!=",
            "&&",
            "||",
            "*=",
            "/=",
            "%=",
            "+=",
            "-=",
            "&=",
            "^=",
            "|=",
            "##",
            "<:",
            ":>",
            "<%",
            "%>",
            "%:",
        },
        key=lambda value: (-len(value), value),
    )
)
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DECLARATION_CONTROL_WORDS = frozenset(
    {
        "alignof",
        "decltype",
        "for",
        "if",
        "return",
        "sizeof",
        "static_assert",
        "switch",
        "while",
    }
)
_DECLARATION_QUALIFIERS = frozenset(
    {
        "const",
        "constexpr",
        "consteval",
        "constinit",
        "extern",
        "friend",
        "inline",
        "mutable",
        "register",
        "static",
        "thread_local",
        "typedef",
        "virtual",
        "volatile",
    }
)
_BUILTIN_TYPES = frozenset(
    {
        "bool",
        "char",
        "char8_t",
        "char16_t",
        "char32_t",
        "double",
        "float",
        "int",
        "long",
        "short",
        "signed",
        "unsigned",
        "void",
        "wchar_t",
    }
)
_RESERVE_NAMES = frozenset({"reserveCache", "reserve_cache"})
_CALL_WRAPPER_WORDS = frozenset(
    {"alignof", "decltype", "if", "noexcept", "sizeof", "switch", "while"}
)

_CATEGORY_COMPONENTS: Mapping[str, frozenset[str]] = {
    "test": frozenset(
        {
            "test",
            "tests",
            "testing",
            "testdata",
            "unittest",
            "unittests",
            "unit-test",
            "unit-tests",
            "integration-test",
            "integration-tests",
            "libtest",
            "libtests",
            "t",
        }
    ),
    "benchmark": frozenset(
        {"bench", "benches", "benchmark", "benchmarks", "microbenchmark"}
    ),
    "fuzz": frozenset(
        {
            "fuzz",
            "fuzzer",
            "fuzzers",
            "fuzzing",
            "fuzztest",
            "fuzztests",
            "oss-fuzz",
            "corpus",
            "corpora",
        }
    ),
    "demo": frozenset({"demo", "demos", "tutorial", "tutorials"}),
    "example": frozenset({"example", "examples", "sample", "samples"}),
}
_BUNDLED_DEPENDENCY_COMPONENTS = frozenset(
    {
        "vendor",
        "vendors",
        "third_party",
        "third-party",
        "3rdparty",
        "3rd-party",
        "external",
        "extern",
        "deps",
        "dependencies",
        "submodule",
        "submodules",
        "bundled",
    }
)
_DEPENDENCY_UPDATE_VERB = re.compile(
    r"(?<![A-Za-z0-9_])(?:bump(?:ed|ing)?|roll(?:ed|ing)?|sync(?:ed|ing)?|"
    r"updat(?:e|ed|ing)|upgrad(?:e|ed|ing))(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_MERGE_SUBJECT = re.compile(r"^merge(?:\s+pull\s+request|\s+commit)?\b", re.IGNORECASE)
_UPDATE_LINE = re.compile(
    r"^(?:bump|roll|sync|update|upgrade)(?:d|ing)?(?:\b|[-_:])",
    re.IGNORECASE,
)
_CONVENTIONAL_DEPENDENCY_SUBJECT = re.compile(
    r"^(?:(?:deps?|vendor):|(?:build|chore)\([^()]*(?:deps?|vendor)[^()]*\):)",
    re.IGNORECASE,
)
_DEPENDENCY_UPDATE_SUBJECT = re.compile(
    r"^(?:(?:bump(?:ed|ing)?|roll(?:ed|ing)?|sync(?:ed|ing)?|"
    r"updat(?:e|ed|ing)|upgrad(?:e|ed|ing))\s+(?:(?:the|our)\s+)?"
    r"(?:dependenc(?:y|ies)|deps?|submodules?|third[-_ ]party|vendors?|"
    r"vendored|bundled)|(?:dependenc(?:y|ies)|deps?|submodules?|"
    r"third[-_ ]party|vendors?|vendored|bundled)\s*[:\-]\s*"
    r"(?:bump(?:ed|ing)?|roll(?:ed|ing)?|sync(?:ed|ing)?|"
    r"updat(?:e|ed|ing)|upgrad(?:e|ed|ing)))\b",
    re.IGNORECASE,
)
_CAMEL_FILENAME_MARKERS: Mapping[str, re.Pattern[str]] = {
    "test": re.compile(r"(?:^Test(?=[A-Z0-9_]|$)|Tests?$)"),
    "benchmark": re.compile(r"(?:^Benchmark(?=[A-Z0-9_]|$)|Benchmarks?$)"),
    "fuzz": re.compile(r"(?:^Fuzz(?=[A-Z0-9_]|$)|Fuzzer$|FuzzTests?$)"),
    "demo": re.compile(r"(?:^Demo(?=[A-Z0-9_]|$)|Demos?$)"),
    "example": re.compile(
        r"(?:^Example(?=[A-Z0-9_]|$)|Examples?$|"
        r"^Sample(?=[A-Z0-9_]|$)|Samples?$)"
    ),
}

_SYMBOL_ATOM = r"~?[A-Za-z_][A-Za-z0-9_]*"
_QUALIFIED_SYMBOL = rf"{_SYMBOL_ATOM}(?:::{_SYMBOL_ATOM})*"
_VERB_QUALIFIED_SYMBOL = (
    rf"(?:(?=[A-Za-z0-9_:~]*[_:])|(?=[A-Za-z0-9_:~]*[a-z][A-Z]))"
    rf"{_QUALIFIED_SYMBOL}"
)
_FUNCTION_PATTERNS = (
    re.compile(
        rf"\b(?:function|method)\s+(?:named\s+)?[`'\"]?"
        rf"(?P<symbol>{_QUALIFIED_SYMBOL})(?:\s*\(\s*\))?[`'\"]?",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?<![A-Za-z0-9_])\b[`'\"]?(?P<symbol>{_QUALIFIED_SYMBOL})"
        rf"(?:\s*\(\s*\))?[`'\"]?\s+(?:function|method)\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?<![A-Za-z0-9_:])(?P<symbol>{_QUALIFIED_SYMBOL})\s*\(\s*\)"
        rf"(?![A-Za-z0-9_])"
    ),
    re.compile(
        rf"\b(?i:calling)\s+[`'\"]?(?P<symbol>{_VERB_QUALIFIED_SYMBOL})"
        rf"(?:\s*\(\s*\))?[`'\"]?(?![A-Za-z0-9_])"
    ),
    re.compile(
        rf"(?<![A-Za-z0-9_:])(?P<symbol>{_VERB_QUALIFIED_SYMBOL})"
        rf"(?:\s*\(\s*\))?\s+(?i:searches)\b"
    ),
)
_FUNCTION_NAME_STOPWORDS = frozenset(
    {
        "a",
        "allows",
        "an",
        "and",
        "called",
        "calls",
        "can",
        "causes",
        "handles",
        "has",
        "in",
        "is",
        "may",
        "of",
        "reads",
        "returns",
        "that",
        "the",
        "this",
        "to",
        "uses",
        "was",
        "when",
        "where",
        "which",
        "with",
        "writes",
    }
)
_SOURCE_PATH = re.compile(
    r"(?<![A-Za-z0-9_.+-])"
    r"(?P<path>/?(?:[A-Za-z0-9_][A-Za-z0-9_.+-]*/)*"
    r"[A-Za-z0-9_][A-Za-z0-9_.+-]*\.(?:c|cc|cpp|cxx|h|hh|hpp|hxx))"
    r"(?=$|[\s`'\"()\[\]{}<>:,;.!?])",
    re.IGNORECASE,
)
_PROGRAM_SOURCE_PATH = re.compile(
    r"(?<![A-Za-z0-9_.+-])"
    r"(?P<path>/?(?:[A-Za-z0-9_][A-Za-z0-9_.+-]*/)*"
    r"[A-Za-z0-9_][A-Za-z0-9_.+-]*\."
    r"(?:c|cc|cpp|cxx|h|hh|hpp|hxx|erl|ex|exs|java|kt|kts|go|rs|py|rb|"
    r"php|js|jsx|ts|tsx|cs|swift|scala|clj|cljs|lua|pl|pm|sh|m|mm|pas|"
    r"fs|fsx|vb))"
    r"(?=$|[\s`'\"()\[\]{}<>:,;.!?])",
    re.IGNORECASE,
)
_EXPLICIT_PATH_CONTEXT = re.compile(
    r"\b(?:file|filename|module|path|source)\s+(?:named\s+)?[`'\"]?$",
    re.IGNORECASE,
)
_TEMPLATE_ARGUMENTS = re.compile(r"<[^<>]*>")
_DESCRIPTION_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_HYPHENATED_COMPONENT = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Za-z0-9]+-){1,4}[A-Za-z0-9]+"
)
_CAMEL_PART = re.compile(
    r"[A-Z]+(?=[A-Z][a-z]|[0-9]|$)|[A-Z]?[a-z]+|[A-Z]+|[0-9]+"
)
_TOKEN_STOPWORDS = frozenset(
    {
        "and",
        "before",
        "cause",
        "causes",
        "class",
        "code",
        "cpp",
        "data",
        "file",
        "function",
        "get",
        "include",
        "init",
        "lib",
        "method",
        "process",
        "read",
        "return",
        "set",
        "source",
        "src",
        "the",
        "this",
        "use",
        "via",
        "with",
        "write",
    }
)
_GENERIC_HYPHENATED_SECURITY_TERMS = frozenset(
    {
        "buffer-overflow",
        "denial-of-service",
        "double-free",
        "heap-corruption",
        "null-pointer",
        "out-of-bounds",
        "path-traversal",
        "request-smuggling",
        "use-after-free",
    }
)
_NEGATIVE_SCOPE_NAME = re.compile(
    r"(?<![A-Za-z0-9_])[`'\"]?"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)[`'\"]?"
    r"\s+(?:is|are)\s+not\s+affected"
    r"(?!\s+by\b)",
    re.IGNORECASE,
)
_METADATA_IDENTIFIER = re.compile(
    r"(?:^|_)(?:VERSION|REVISION|COPYRIGHT|PATCHES|PATCHLEVEL)(?:_|$)",
    re.IGNORECASE,
)
_AGGREGATE_VULNERABILITY_WORDING = re.compile(
    r"\b(?:several|multiple)\s+(?:known\s+)?vulnerabilit(?:y|ies)\b",
    re.IGNORECASE,
)
_DECLARED_DEPENDENCY_WORDING = re.compile(
    r"\b(?:bundled|vendored)\b",
    re.IGNORECASE,
)
_DECLARED_DEPENDENCY_VERSION_UPDATE = re.compile(
    r"\b(?:bundled|vendored)\b[\s\S]{0,320}"
    r"\bupdat(?:e|ed|ing)\s+to\s+(?:version\s+)?v?\d",
    re.IGNORECASE,
)
_VERSION_UPDATE_SUBJECT = re.compile(
    r"\b(?:updat(?:e|ed|ing)|upgrad(?:e|ed|ing))\s+to\s+"
    r"(?:version\s+)?v?\d",
    re.IGNORECASE,
)
_CVE_ID = re.compile(r"\bCVE-\d{4}-\d{4,}\b", re.IGNORECASE)


def _require_description(description: Any) -> str:
    if not isinstance(description, str) or not description.strip():
        raise ValueError("description must be a non-empty string.")
    if "\x00" in description:
        raise ValueError("description must not contain NUL bytes.")
    return description


def _require_nonempty_text(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string.")
    if "\x00" in value:
        raise ValueError(f"{field} must not contain NUL bytes.")
    return value


def nonrepair_commit_message_issue(message: str) -> dict[str, Any] | None:
    """Exclude only commit messages that explicitly describe no repair."""

    text = _require_nonempty_text(message, field="message")
    lines = text.splitlines()
    subject = lines[0].strip()
    reason: str | None = None
    if _DOCUMENTATION_SUBJECT.match(subject):
        reason = "documentation_subject"
    elif _NO_FUNCTIONAL_CHANGE.search("\n".join(lines[1:])):
        reason = "no_functional_change_intended"
    if reason is None:
        return None
    return {
        "code": "nonrepair_commit_message",
        "message": "Commit message explicitly identifies a non-repair change.",
        "review": False,
        "context": {
            "reason": reason,
            "subject": subject,
            "policy": _NONREPAIR_COMMIT_POLICY,
        },
    }


def _require_source_path(path: Any, *, field: str = "path") -> str:
    if not isinstance(path, str) or not path or path != path.strip():
        raise ValueError(f"{field} must be a non-empty normalized string.")
    if "\x00" in path or "\\" in path or "\n" in path or "\r" in path:
        raise ValueError(f"{field} must be a POSIX path.")
    if PurePosixPath(path).suffix.lower() not in _CPP_SUFFIXES:
        raise ValueError(f"{field} must identify a supported C/C++ source path.")
    return path


def _path_components(path: str) -> tuple[str, ...]:
    return tuple(
        part.casefold()
        for part in PurePosixPath(path).parts
        if part not in {"", "/", ".", ".."}
    )


def _component_tokens(component: str) -> frozenset[str]:
    return frozenset(token for token in re.split(r"[_.-]+", component) if token)


def source_path_risk_categories(path: str) -> tuple[str, ...]:
    """Return explicit non-production categories for one POSIX C/C++ path.

    Components and filename tokens are matched exactly, so a production name
    such as ``contest.c`` is not classified merely because it contains
    ``test`` as a substring.
    """

    normalized = _require_source_path(path)
    components = _path_components(normalized)
    if not components:
        raise ValueError("path must contain a source filename.")
    filename_stem = PurePosixPath(components[-1]).stem
    original_filename_stem = PurePosixPath(normalized).stem
    tokens: set[str] = set()
    for component in (*components[:-1], filename_stem):
        tokens.add(component)
        tokens.update(_component_tokens(component))
    categories = {
        category
        for category, markers in _CATEGORY_COMPONENTS.items()
        if tokens & markers
    }
    categories.update(
        category
        for category, marker in _CAMEL_FILENAME_MARKERS.items()
        if marker.search(original_filename_stem)
    )
    return tuple(sorted(categories))


def nonproduction_source_issue(
    old_path: str | None,
    new_path: str | None,
) -> dict[str, Any] | None:
    """Return a stable fail-closed issue for explicit non-production paths."""

    matched_paths: set[str] = set()
    categories: set[str] = set()
    for field, path in (("old_path", old_path), ("new_path", new_path)):
        if path is None:
            continue
        normalized = _require_source_path(path, field=field)
        path_categories = source_path_risk_categories(normalized)
        if path_categories:
            matched_paths.add(normalized)
            categories.update(path_categories)
    if not categories:
        return None
    return {
        "code": "nonproduction_source_path",
        "message": "C/C++ source is in an explicit non-production path category.",
        "review": False,
        "context": {
            "policy": _NONPRODUCTION_POLICY,
            "categories": sorted(categories),
            "paths": sorted(matched_paths),
        },
    }


def source_path_is_bundled_dependency(path: str) -> bool:
    """Return whether a path is under an explicit bundled-dependency root.

    ``contrib`` is intentionally absent: projects such as ProFTPD place first-
    party production modules there.  Test/demo policy remains a separate gate.
    """

    normalized = _require_source_path(path)
    return bool(set(_path_components(normalized)) & _BUNDLED_DEPENDENCY_COMPONENTS)


def dependency_bundle_commit_message(message: str) -> bool:
    """Recognize update/roll commits, not ordinary fixes inside dependency code."""

    text = _require_nonempty_text(message, field="message")
    lines = tuple(line.strip() for line in text.splitlines() if line.strip())
    subject = lines[0]
    if _CONVENTIONAL_DEPENDENCY_SUBJECT.search(
        subject
    ) and _DEPENDENCY_UPDATE_VERB.search(subject):
        return True
    if _DEPENDENCY_UPDATE_SUBJECT.search(subject):
        return True
    return bool(
        _MERGE_SUBJECT.search(subject)
        and any(_UPDATE_LINE.search(line) for line in lines[1:])
    )


def generic_fork_merge_commit_message(message: str) -> bool:
    """Recognize the producer's low-information generic fork-merge subject."""

    text = _require_nonempty_text(message, field="message")
    subject = text.splitlines()[0].strip()
    return subject.casefold() == "merge commit from fork"


def vul_association_is_dependency_bundle(
    association: Mapping[str, Any],
) -> bool:
    """Identify a vul association inherited from a bundled dependency update."""

    _, paths, _ = _require_vul_association(association)
    message = _require_nonempty_text(
        association.get("commit_message"), field="association.commit_message"
    )
    return any(source_path_is_bundled_dependency(path) for path in paths) and (
        dependency_bundle_commit_message(message)
    )


def extract_explicit_function_names(description: str) -> tuple[str, ...]:
    """Extract only noun-qualified names or explicit zero-argument spellings."""

    text = _require_description(description)
    matches: list[tuple[int, int, str]] = []
    for pattern in _FUNCTION_PATTERNS:
        for match in pattern.finditer(text):
            matches.append((match.start("symbol"), match.end("symbol"), match["symbol"]))
    result: list[str] = []
    seen: set[str] = set()
    for _, _, symbol in sorted(matches):
        if symbol.casefold() in _FUNCTION_NAME_STOPWORDS:
            continue
        if symbol not in seen:
            seen.add(symbol)
            result.append(symbol)
    return tuple(result)


def extract_strong_explicit_function_names(description: str) -> tuple[str, ...]:
    """Return source-specific function spellings suitable for fail-close routing."""

    return tuple(
        name
        for name in extract_explicit_function_names(description)
        if (
            "_" in name
            or "::" in name
            or (
                any(char.islower() for char in name)
                and any(char.isupper() for char in name[1:])
            )
        )
    )


def _compact_component(value: str) -> str:
    compact = "".join(char.casefold() for char in value if char.isalnum())
    return compact.replace("imaging", "image")


def extract_explicit_component_names(description: str) -> tuple[str, ...]:
    """Extract identifier-like API/module names, excluding generic weakness terms."""

    text = _require_description(description)
    matches: list[tuple[int, str]] = []
    for match in _DESCRIPTION_WORD.finditer(text):
        word = match.group(0)
        if "_" in word or (
            any(char.islower() for char in word)
            and any(char.isupper() for char in word[1:])
        ):
            matches.append((match.start(), word))
    for match in _HYPHENATED_COMPONENT.finditer(text):
        value = match.group(0)
        if value.casefold() not in _GENERIC_HYPHENATED_SECURITY_TERMS:
            matches.append((match.start(), value))

    result: list[str] = []
    seen: set[str] = set()
    for _, value in sorted(matches):
        compact = _compact_component(value)
        if len(compact) < 5 or compact in seen:
            continue
        seen.add(compact)
        result.append(value)
    return tuple(result)


def vul_association_explicit_component_matches(
    association: Mapping[str, Any],
) -> tuple[str, ...]:
    """Return advisory API/module components matched by path or group symbol."""

    description, paths, symbols = _require_vul_association(association)
    components = extract_explicit_component_names(description)
    targets = tuple(_compact_component(value) for value in (*paths, *symbols))
    matches: list[str] = []
    for component in components:
        compact = _compact_component(component)
        if any(
            compact == target
            or (len(compact) >= 6 and compact in target)
            or (len(target) >= 6 and target in compact)
            for target in targets
        ):
            matches.append(component)
    return tuple(matches)


def vul_association_strong_function_matches(
    association: Mapping[str, Any],
) -> tuple[str, ...]:
    """Return strongly named advisory functions present in the selected group."""

    description, _, symbols = _require_vul_association(association)
    names = extract_strong_explicit_function_names(description)
    result: list[str] = []
    for name in names:
        aliases = set(_symbol_aliases(name))
        if any(aliases & set(_symbol_aliases(symbol)) for symbol in symbols):
            result.append(name)
    return tuple(result)


def extract_explicit_source_paths(description: str) -> tuple[str, ...]:
    """Extract explicit supported C/C++ paths or basenames from prose."""

    text = _require_description(description)
    result: list[str] = []
    seen: set[str] = set()
    for match in _SOURCE_PATH.finditer(text):
        path = _require_source_path(match["path"], field="description path")
        if path not in seen:
            seen.add(path)
            result.append(path)
    return tuple(result)


def extract_explicit_program_paths(description: str) -> tuple[str, ...]:
    """Extract explicit paths for common source languages from advisory prose."""

    text = _require_description(description)
    result: list[str] = []
    seen: set[str] = set()
    for match in _PROGRAM_SOURCE_PATH.finditer(text):
        path = match["path"]
        if "\x00" in path or "\\" in path:
            raise ValueError("description program path must be POSIX text.")
        suffix = PurePosixPath(path).suffix.casefold()
        if suffix not in _CPP_SUFFIXES and "/" not in path:
            prefix = text[max(0, match.start() - 48) : match.start()]
            quoted = bool(prefix) and prefix[-1] in "`'\""
            if not quoted and _EXPLICIT_PATH_CONTEXT.search(prefix) is None:
                continue
        if path not in seen:
            seen.add(path)
            result.append(path)
    return tuple(result)


def _strip_templates(value: str) -> str:
    previous = value
    while True:
        current = _TEMPLATE_ARGUMENTS.sub("", previous)
        if current == previous:
            return current
        previous = current


def _symbol_aliases(symbol: Any) -> tuple[str, ...]:
    if not isinstance(symbol, str) or not symbol.strip() or symbol != symbol.strip():
        raise ValueError("symbol must be a non-empty normalized string.")
    if "\x00" in symbol:
        raise ValueError("symbol must not contain NUL bytes.")
    without_templates = _strip_templates(symbol)
    aliases = (symbol, symbol.rsplit("::", 1)[-1], without_templates)
    if "::" in without_templates:
        aliases += (without_templates.rsplit("::", 1)[-1],)
    return tuple(dict.fromkeys(alias for alias in aliases if alias))


def symbol_is_explicitly_named(description: str, symbol: str) -> bool:
    """Return whether a source symbol equals an explicitly named function."""

    names = extract_explicit_function_names(description)
    aliases = set(_symbol_aliases(symbol))
    return any(aliases & set(_symbol_aliases(name)) for name in names)


def unchanged_block_symbol_is_named(
    description: str,
    block: Mapping[str, Any],
) -> bool:
    """Check an unchanged function/method ``SourceBlock`` mapping."""

    _require_description(description)
    if not isinstance(block, Mapping):
        raise ValueError("block must be a mapping.")
    kind = block.get("kind")
    if kind not in {"function", "method"}:
        raise ValueError("block.kind must be function or method.")
    if block.get("patch_seeded") is not False:
        raise ValueError("block must be explicitly unchanged and not patch-seeded.")
    before_code = block.get("before_code")
    after_code = block.get("after_code")
    if (
        not isinstance(before_code, str)
        or not before_code
        or not isinstance(after_code, str)
        or before_code != after_code
    ):
        raise ValueError("block must contain equal non-empty before/after source.")
    symbol = block.get("symbol")
    if symbol is None:
        return False
    return symbol_is_explicitly_named(description, symbol)


def _normalized_comparison_path(path: str) -> tuple[str, ...]:
    normalized = _require_source_path(path)
    return tuple(
        part for part in PurePosixPath(normalized).parts if part not in {"", "/", "."}
    )


def _paths_correspond(description_path: str, actual_path: str) -> bool:
    described = _normalized_comparison_path(description_path)
    actual = _normalized_comparison_path(actual_path)
    if not described or not actual:
        return False
    if len(described) == 1:
        return described[0] == actual[-1]
    return (
        len(actual) >= len(described)
        and actual[-len(described) :] == described
    ) or (
        len(described) >= len(actual)
        and described[-len(actual) :] == actual
    )


def _program_paths_correspond(description_path: str, actual_path: str) -> bool:
    described = tuple(
        part
        for part in PurePosixPath(description_path).parts
        if part not in {"", "/", "."}
    )
    actual = _normalized_comparison_path(actual_path)
    if not described or not actual:
        return False
    if len(described) == 1:
        return described[0] == actual[-1]
    return (
        len(actual) >= len(described)
        and actual[-len(described) :] == described
    ) or (
        len(described) >= len(actual)
        and described[-len(actual) :] == actual
    )


def _require_actual_paths(actual_paths: Iterable[str]) -> tuple[str, ...]:
    if isinstance(actual_paths, (str, bytes)) or not isinstance(actual_paths, Iterable):
        raise ValueError("actual_paths must be an iterable of source paths.")
    result: list[str] = []
    for index, path in enumerate(actual_paths):
        result.append(_require_source_path(path, field=f"actual_paths[{index}]"))
    if not result:
        raise ValueError("actual_paths must not be empty.")
    return tuple(dict.fromkeys(result))


def description_path_mismatch(
    description: str,
    actual_paths: Iterable[str],
) -> bool:
    """Flag only a positive mismatch; silence in an advisory is not mismatch."""

    described = extract_explicit_program_paths(description)
    actual = _require_actual_paths(actual_paths)
    if not described:
        return False
    return not any(
        _program_paths_correspond(description_path, actual_path)
        for description_path in described
        for actual_path in actual
    )


def _require_vul_association(
    association: Mapping[str, Any],
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    if not isinstance(association, Mapping):
        raise ValueError("association must be a mapping.")
    if association.get("candidate_kind") != "vul":
        raise ValueError("association.candidate_kind must be vul.")
    metadata = association.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("association.metadata must be a mapping.")
    description = _require_description(metadata.get("description"))

    paths: list[str] = []
    for field in ("old_path", "new_path"):
        path = association.get(field)
        if path is None:
            continue
        paths.append(_require_source_path(path, field=f"association.{field}"))
    if not paths:
        raise ValueError("association must contain an old_path or new_path.")

    blocks = association.get("blocks")
    if not isinstance(blocks, Sequence) or isinstance(blocks, (str, bytes)) or not blocks:
        raise ValueError("association.blocks must be a non-empty sequence.")
    symbols: list[str] = []
    for index, block in enumerate(blocks):
        if not isinstance(block, Mapping):
            raise ValueError(f"association.blocks[{index}] must be a mapping.")
        symbol = block.get("symbol")
        if symbol is None:
            continue
        _symbol_aliases(symbol)
        symbols.append(symbol)
    return description, tuple(dict.fromkeys(paths)), tuple(dict.fromkeys(symbols))


def _is_identifier_like_scope_name(name: str) -> bool:
    """Keep negative-scope names source-specific, not ordinary prose nouns."""

    return bool(
        len(name) >= 2
        and (
            any(char.isdigit() for char in name)
            or "_" in name
            or name.isupper()
            or (
                any(char.islower() for char in name)
                and any(char.isupper() for char in name)
            )
        )
    )


def extract_explicit_negative_scope_names(description: str) -> tuple[str, ...]:
    """Extract identifier-like subjects explicitly stated as not affected.

    The explicit ``is/are not affected`` grammar deliberately rejects
    ``not affected by``.  Lowercase prose nouns are also ignored so a sentence
    such as ``the parser is not affected`` cannot remove a source candidate.
    """

    text = _require_description(description)
    result: list[str] = []
    seen: set[str] = set()
    for match in _NEGATIVE_SCOPE_NAME.finditer(text):
        name = match["name"]
        normalized = name.casefold()
        if _is_identifier_like_scope_name(name) and normalized not in seen:
            seen.add(normalized)
            result.append(name)
    return tuple(result)


def _source_scope_tokens(values: Iterable[str]) -> frozenset[str]:
    tokens: set[str] = set()
    for value in values:
        for token in re.findall(r"[A-Za-z0-9]+", value):
            tokens.add(token.casefold())
    return frozenset(tokens)


def vul_association_negative_scope_issue(
    association: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Exclude a group explicitly named by the advisory as not affected."""

    description, paths, symbols = _require_vul_association(association)
    names = extract_explicit_negative_scope_names(description)
    if not names:
        return None
    target_tokens = _source_scope_tokens((*paths, *symbols))
    matched = tuple(name for name in names if name.casefold() in target_tokens)
    if not matched:
        return None
    return {
        "code": "advisory_negative_scope_vul",
        "message": (
            "The CVE description explicitly states that this source scope "
            "is not affected."
        ),
        "review": False,
        "context": {
            "policy": _NEGATIVE_ADVISORY_SCOPE_POLICY,
            "negative_scope_names": list(names),
            "matched_scope_names": list(matched),
            "paths": list(paths),
            "symbols": list(symbols),
        },
    }


def _path_matches_declared_dependency(description: str, path: str) -> bool:
    if source_path_is_bundled_dependency(path):
        return True
    description_tokens = _source_scope_tokens((description,))
    for component in _path_components(path):
        match = re.fullmatch(r"(?P<name>[a-z0-9][a-z0-9_.-]*)[-_]src", component)
        if match is None:
            continue
        dependency_tokens = _source_scope_tokens((match["name"],))
        if dependency_tokens and dependency_tokens <= description_tokens:
            return True
    return False


def vul_association_opaque_dependency_update_issue(
    association: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Exclude an advisory-declared aggregate vendored dependency refresh.

    This intentionally requires redundant evidence: bundled/vendored wording,
    an aggregate vulnerability statement, at least two distinct CVE names, an
    advisory-declared version update, a matching version-update commit subject,
    a dependency-shaped path, and no explicit function or source path.  It is
    not a general rule for ordinary dependency fixes.
    """

    description, paths, _ = _require_vul_association(association)
    message = _require_nonempty_text(
        association.get("commit_message"), field="association.commit_message"
    )
    subject = message.splitlines()[0].strip()
    cve_ids = tuple(sorted({value.upper() for value in _CVE_ID.findall(description)}))
    if not (
        _DECLARED_DEPENDENCY_WORDING.search(description)
        and _AGGREGATE_VULNERABILITY_WORDING.search(description)
        and len(cve_ids) >= 2
        and _DECLARED_DEPENDENCY_VERSION_UPDATE.search(description)
        and _VERSION_UPDATE_SUBJECT.search(subject)
        and not extract_strong_explicit_function_names(description)
        and not extract_explicit_program_paths(description)
        and any(_path_matches_declared_dependency(description, path) for path in paths)
    ):
        return None
    return {
        "code": "opaque_dependency_version_update_vul",
        "message": (
            "The association comes from an aggregate vendored dependency "
            "version refresh without an advisory-named source unit."
        ),
        "review": False,
        "context": {
            "policy": _OPAQUE_DEPENDENCY_UPDATE_POLICY,
            "subject": subject,
            "advisory_cve_ids": list(cve_ids),
            "paths": list(paths),
        },
    }


def _require_vul_change_blocks(
    association: Mapping[str, Any],
) -> tuple[tuple[str, bool, str | None, str | None, str | None], ...]:
    if not isinstance(association, Mapping):
        raise ValueError("association must be a mapping.")
    if association.get("candidate_kind") != "vul":
        raise ValueError("association.candidate_kind must be vul.")
    blocks = association.get("blocks")
    if not isinstance(blocks, Sequence) or isinstance(blocks, (str, bytes)) or not blocks:
        raise ValueError("association.blocks must be a non-empty sequence.")

    result: list[tuple[str, bool, str | None, str | None, str | None]] = []
    changed_count = 0
    for index, block in enumerate(blocks):
        field = f"association.blocks[{index}]"
        if not isinstance(block, Mapping):
            raise ValueError(f"{field} must be a mapping.")
        kind = block.get("kind")
        if not isinstance(kind, str) or kind not in _SOURCE_BLOCK_KINDS:
            raise ValueError(f"{field}.kind is invalid.")
        patch_seeded = block.get("patch_seeded")
        if type(patch_seeded) is not bool:
            raise ValueError(f"{field}.patch_seeded must be boolean.")
        codes: list[str | None] = []
        for side in ("before_code", "after_code"):
            code = block.get(side)
            if code is not None:
                code = _require_nonempty_text(code, field=f"{field}.{side}")
            codes.append(code)
        before_code, after_code = codes
        if before_code is None and after_code is None:
            raise ValueError(f"{field} must exist on at least one side.")
        changed = before_code != after_code
        if changed != patch_seeded:
            raise ValueError(
                f"{field}.patch_seeded must exactly identify a changed block."
            )
        symbol = block.get("symbol")
        if symbol is not None:
            _symbol_aliases(symbol)
        if changed:
            changed_count += 1
        result.append((kind, patch_seeded, before_code, after_code, symbol))
    if not changed_count:
        raise ValueError("association.blocks must contain a patch-seeded change.")
    return tuple(result)


def _raw_string_end(source: str, index: int) -> int | None:
    prefix = next(
        (
            item
            for item in ("u8R\"", "uR\"", "UR\"", "LR\"", "R\"")
            if source.startswith(item, index)
        ),
        None,
    )
    if prefix is None:
        return None
    delimiter_start = index + len(prefix)
    delimiter_end = source.find("(", delimiter_start, delimiter_start + 17)
    if delimiter_end < 0:
        return None
    delimiter = source[delimiter_start:delimiter_end]
    if any(char.isspace() or char in "\\)" for char in delimiter):
        return None
    terminator = ")" + delimiter + '"'
    content_end = source.find(terminator, delimiter_end + 1)
    if content_end < 0:
        return -1
    return content_end + len(terminator)


def _cpp_scan(
    source: str,
) -> tuple[str, tuple[str, ...], tuple[str, ...]] | None:
    """Strip comments and lex enough C/C++ to compare executable tokens safely."""

    stripped: list[str] = []
    tokens: list[str] = []
    comments: list[str] = []
    index = 0
    while index < len(source):
        char = source[index]
        if char.isspace():
            stripped.append(char)
            index += 1
            continue
        if source.startswith("//", index):
            end = source.find("\n", index + 2)
            if end < 0:
                end = len(source)
            comment = source[index:end]
            comments.append(comment)
            stripped.append("".join(c if c in "\r\n" else " " for c in comment))
            index = end
            continue
        if source.startswith("/*", index):
            end = source.find("*/", index + 2)
            if end < 0:
                return None
            end += 2
            comment = source[index:end]
            comments.append(comment)
            stripped.append("".join(c if c in "\r\n" else " " for c in comment))
            index = end
            continue

        raw_end = _raw_string_end(source, index)
        if raw_end == -1:
            return None
        if raw_end is not None:
            literal = source[index:raw_end]
            stripped.append(literal)
            tokens.append(literal)
            index = raw_end
            continue
        if char in {'"', "'"}:
            quote = char
            end = index + 1
            while end < len(source):
                if source[end] == "\\":
                    end += 2
                    continue
                if source[end] == quote:
                    end += 1
                    break
                end += 1
            else:
                return None
            literal = source[index:end]
            stripped.append(literal)
            tokens.append(literal)
            index = end
            continue
        if char.isalpha() or char == "_":
            end = index + 1
            while end < len(source) and (
                source[end].isalnum() or source[end] == "_"
            ):
                end += 1
            token = source[index:end]
            stripped.append(token)
            tokens.append(token)
            index = end
            continue
        if char.isdigit() or (
            char == "." and index + 1 < len(source) and source[index + 1].isdigit()
        ):
            end = index + 1
            while end < len(source):
                current = source[end]
                if current.isalnum() or current in "_.'":
                    end += 1
                    continue
                if current in "+-" and source[end - 1] in "eEpP":
                    end += 1
                    continue
                break
            token = source[index:end]
            stripped.append(token)
            tokens.append(token)
            index = end
            continue
        punctuator = next(
            (item for item in _CPP_PUNCTUATORS if source.startswith(item, index)),
            char,
        )
        stripped.append(punctuator)
        tokens.append(punctuator)
        index += len(punctuator)
    return "".join(stripped), tuple(tokens), tuple(comments)


def _matching_token(tokens: Sequence[str], start: int) -> int | None:
    if tokens[start] != "(":
        raise ValueError("start must identify an opening parenthesis.")
    depth = 0
    for index in range(start, len(tokens)):
        if tokens[index] == "(":
            depth += 1
        elif tokens[index] == ")":
            depth -= 1
            if depth == 0:
                return index
    return None


def _split_token_arguments(tokens: Sequence[str]) -> tuple[tuple[str, ...], ...]:
    if not tokens:
        return ()
    result: list[tuple[str, ...]] = []
    start = 0
    round_depth = square_depth = brace_depth = 0
    for index, token in enumerate(tokens):
        if token == "(":
            round_depth += 1
        elif token == ")":
            round_depth -= 1
        elif token == "[":
            square_depth += 1
        elif token == "]":
            square_depth -= 1
        elif token == "{":
            brace_depth += 1
        elif token == "}":
            brace_depth -= 1
        elif token == "," and not (round_depth or square_depth or brace_depth):
            result.append(tuple(tokens[start:index]))
            start = index + 1
    result.append(tuple(tokens[start:]))
    return tuple(result)


def _parameter_looks_declared(tokens: Sequence[str]) -> bool:
    if tuple(tokens) in {("void",), ("...",)}:
        return True
    if not tokens or any(token in {"(", ")", "{", "}", ";"} for token in tokens):
        return False
    declaration = tuple(tokens[: tokens.index("=")]) if "=" in tokens else tuple(tokens)
    identifiers = [
        token
        for token in declaration
        if _IDENTIFIER.fullmatch(token) and token not in _DECLARATION_QUALIFIERS
    ]
    single_identifier_type = bool(
        len(identifiers) == 1
        and (
            identifiers[0].endswith("_t")
            or identifiers[0][0].isupper()
        )
    )
    return bool(
        set(identifiers) & _BUILTIN_TYPES
        or len(identifiers) >= 2
        or (len(identifiers) == 1 and set(declaration) & {"*", "&", "&&"})
        or single_identifier_type
    )


def _is_function_declaration(code: str) -> bool:
    scan = _cpp_scan(code)
    if scan is None:
        return False
    tokens = scan[1]
    if (
        len(tokens) < 4
        or tokens[-1] != ";"
        or tokens.count(";") != 1
        or set(tokens) & {"{", "}", "#"}
        or tokens[0] == "using"
    ):
        return False
    try:
        open_index = tokens.index("(")
    except ValueError:
        return False
    prefix = tokens[:open_index]
    if (
        len(prefix) < 2
        or not _IDENTIFIER.fullmatch(prefix[-1])
        or prefix[-1] in _DECLARATION_CONTROL_WORDS
        or set(prefix) & {"=", ","}
    ):
        return False
    type_identifiers = {
        token
        for token in prefix[:-1]
        if _IDENTIFIER.fullmatch(token) and token not in _DECLARATION_QUALIFIERS
    }
    if not type_identifiers:
        return False
    close_index = _matching_token(tokens, open_index)
    if close_index is None or any(
        token in {";", "{", "}"} for token in tokens[close_index + 1 : -1]
    ):
        return False
    return all(
        _parameter_looks_declared(argument)
        for argument in _split_token_arguments(tokens[open_index + 1 : close_index])
    )


def _changed_nonempty_lines(
    before_code: str | None,
    after_code: str | None,
) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    before_scan = _cpp_scan(before_code or "")
    after_scan = _cpp_scan(after_code or "")
    if before_scan is None or after_scan is None:
        return None
    before_lines = before_scan[0].splitlines()
    after_lines = after_scan[0].splitlines()
    old: list[str] = []
    new: list[str] = []
    matcher = difflib.SequenceMatcher(a=before_lines, b=after_lines, autojunk=False)
    for tag, old_start, old_end, new_start, new_end in matcher.get_opcodes():
        if tag == "equal":
            continue
        old.extend(line.strip() for line in before_lines[old_start:old_end] if line.strip())
        new.extend(line.strip() for line in after_lines[new_start:new_end] if line.strip())
    return tuple(old), tuple(new)


def _is_using_declaration(line: str) -> bool:
    scan = _cpp_scan(line)
    if scan is None:
        return False
    tokens = scan[1]
    return bool(
        len(tokens) >= 3
        and tokens[0] == "using"
        and tokens[-1] == ";"
        and tokens.count(";") == 1
        and not set(tokens) & {"{", "}"}
    )


def _metadata_identifier_only(
    changed: Sequence[tuple[str, bool, str | None, str | None, str | None]],
) -> bool:
    return bool(changed) and all(
        kind in {"macro", "global"}
        and isinstance(symbol, str)
        and _METADATA_IDENTIFIER.search(symbol) is not None
        for kind, _, _, _, symbol in changed
    )


def _token_identical_formatting_is_safe(
    scans: Sequence[
        tuple[
            tuple[str, tuple[str, ...], tuple[str, ...]],
            tuple[str, tuple[str, ...], tuple[str, ...]],
        ]
    ],
) -> bool:
    """Preserve directive line boundaries when classifying whitespace edits."""

    for before, after in scans:
        if before[1] != after[1] or before[2] != after[2]:
            return False
        if not (set(before[1]) & {"#", "\\"}):
            continue

        def normalized_lines(source: str) -> tuple[str, ...]:
            return tuple(
                re.sub(r"[ \t\f\v]+", " ", line).strip()
                for line in source.splitlines()
            )

        if normalized_lines(before[0]) != normalized_lines(after[0]):
            return False
    return True


def _signature_parameter_name_only(before_code: str, after_code: str) -> bool:
    before_scan = _cpp_scan(before_code)
    after_scan = _cpp_scan(after_code)
    if before_scan is None or after_scan is None:
        return False
    before = before_scan[1]
    after = after_scan[1]
    if "{" not in before or "{" not in after:
        return False
    before_body = before.index("{")
    after_body = after.index("{")
    if before[before_body:] != after[after_body:]:
        return False
    try:
        before_open = before.index("(")
        after_open = after.index("(")
    except ValueError:
        return False
    before_close = _matching_token(before, before_open)
    after_close = _matching_token(after, after_open)
    if before_close is None or after_close is None:
        return False
    if (
        before[: before_open + 1] != after[: after_open + 1]
        or before[before_close:before_body] != after[after_close:after_body]
    ):
        return False
    before_params = _split_token_arguments(before[before_open + 1 : before_close])
    after_params = _split_token_arguments(after[after_open + 1 : after_close])
    if len(before_params) != len(after_params):
        return False

    def without_optional_name(tokens: tuple[str, ...]) -> tuple[str, ...] | None:
        declaration = tokens[: tokens.index("=")] if "=" in tokens else tokens
        identifier_indices = [
            index
            for index, token in enumerate(declaration)
            if _IDENTIFIER.fullmatch(token)
            and token not in _DECLARATION_QUALIFIERS
        ]
        if len(identifier_indices) < 2:
            return None
        index = identifier_indices[-1]
        token = declaration[index]
        if token in _BUILTIN_TYPES or (index > 0 and declaration[index - 1] == "::"):
            return None
        return tokens[:index] + tokens[index + 1 :]

    changed = False
    for old, new in zip(before_params, after_params, strict=True):
        if old == new:
            continue
        old_without_name = without_optional_name(old)
        new_without_name = without_optional_name(new)
        if not (
            (old_without_name is not None and old_without_name == new)
            or (new_without_name is not None and old == new_without_name)
            or (
                old_without_name is not None
                and new_without_name is not None
                and old_without_name == new_without_name
            )
        ):
            return False
        changed = True
    return changed


def vul_association_nonexecutable_issue(
    association: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Exclude high-confidence comment, prototype, or using-only changes."""

    blocks = _require_vul_change_blocks(association)
    changed = tuple(block for block in blocks if block[1])

    scans: list[
        tuple[
            tuple[str, tuple[str, ...], tuple[str, ...]],
            tuple[str, tuple[str, ...], tuple[str, ...]],
        ]
    ] = []
    for _, _, before_code, after_code, _ in changed:
        if before_code is None or after_code is None:
            scans = []
            break
        before_scan = _cpp_scan(before_code)
        after_scan = _cpp_scan(after_code)
        if before_scan is None or after_scan is None:
            scans = []
            break
        scans.append((before_scan, after_scan))
    category: str | None = None
    if scans and all(before[1] == after[1] for before, after in scans):
        if any(before[2] != after[2] for before, after in scans):
            category = "comment_only"
        elif _token_identical_formatting_is_safe(scans):
            category = "formatting_only"
    elif _metadata_identifier_only(changed):
        category = "metadata_identifier_only"
    elif all(
        kind == "global"
        and all(
            _is_function_declaration(code)
            for code in (before_code, after_code)
            if code is not None
        )
        for kind, _, before_code, after_code, _ in changed
    ):
        category = "function_declaration_only"
    elif all(
        kind in {"function", "method"}
        and before_code is not None
        and after_code is not None
        and _signature_parameter_name_only(before_code, after_code)
        for kind, _, before_code, after_code, _ in changed
    ):
        category = "signature_parameter_name_only"
    else:
        changed_lines = [
            _changed_nonempty_lines(before_code, after_code)
            for _, _, before_code, after_code, _ in changed
        ]
        if all(lines is not None for lines in changed_lines):
            lines = tuple(
                line
                for pair in changed_lines
                if pair is not None
                for side in pair
                for line in side
            )
            if lines and all(_is_using_declaration(line) for line in lines):
                category = "using_declaration_only"
    if category is None:
        return None
    return {
        "code": "nonexecutable_vul_change",
        "message": "Vulnerability association contains only non-executable changes.",
        "review": False,
        "context": {
            "category": category,
            "policy": _NONEXECUTABLE_VUL_POLICY,
        },
    }


def _reserve_call(
    line: str,
) -> tuple[str, tuple[tuple[str, ...], ...]] | None:
    scan = _cpp_scan(line)
    if scan is None:
        return None
    tokens = scan[1]
    matches = [
        index
        for index in range(len(tokens) - 1)
        if tokens[index] in _RESERVE_NAMES and tokens[index + 1] == "("
    ]
    if len(matches) != 1 or set(tokens) & {"{", "}"} or tokens.count(";") > 1:
        return None
    call_index = matches[0]
    close_index = _matching_token(tokens, call_index + 1)
    if close_index is None:
        return None
    for index in range(len(tokens) - 1):
        if (
            index != call_index
            and _IDENTIFIER.fullmatch(tokens[index])
            and tokens[index + 1] == "("
            and tokens[index] not in _CALL_WRAPPER_WORDS
        ):
            return None
    return (
        tokens[call_index],
        _split_token_arguments(tokens[call_index + 2 : close_index]),
    )


def _contains_reserve_definition(code: str) -> bool:
    scan = _cpp_scan(code)
    if scan is None:
        return True
    tokens = scan[1]
    for index in range(len(tokens) - 1):
        if tokens[index] not in _RESERVE_NAMES or tokens[index + 1] != "(":
            continue
        close_index = _matching_token(tokens, index + 1)
        if close_index is None:
            return True
        tail = list(tokens[close_index + 1 :])
        while tail and tail[0] in {"const", "constexpr", "final", "override"}:
            tail.pop(0)
        if tail and tail[0] == "noexcept":
            tail.pop(0)
            if tail and tail[0] == "(":
                end = _matching_token(tail, 0)
                if end is None:
                    return True
                tail = tail[end + 1 :]
        if tail and tail[0] == "{":
            return True
    return False


def vul_association_neutral_alignment_callsite_issue(
    association: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Exclude reserve-cache call-site migrations with explicit zero alignment."""

    blocks = _require_vul_change_blocks(association)
    old_lines: list[str] = []
    new_lines: list[str] = []
    for kind, patch_seeded, before_code, after_code, symbol in blocks:
        if not patch_seeded:
            continue
        if (
            kind in {"function", "method"}
            and symbol is not None
            and symbol.rsplit("::", 1)[-1] in _RESERVE_NAMES
        ):
            return None
        if any(
            _contains_reserve_definition(code)
            for code in (before_code, after_code)
            if code is not None
        ):
            return None
        changed_lines = _changed_nonempty_lines(before_code, after_code)
        if changed_lines is None:
            return None
        old_lines.extend(changed_lines[0])
        new_lines.extend(changed_lines[1])
    if not old_lines or not new_lines:
        return None
    old_calls = [_reserve_call(line) for line in old_lines]
    new_calls = [_reserve_call(line) for line in new_lines]
    if any(call is None for call in old_calls + new_calls):
        return None
    if any(
        call is None
        or call[0] != "reserve_cache"
        or ("0",) not in call[1]
        for call in new_calls
    ):
        return None
    return {
        "code": "neutral_alignment_callsite_vul",
        "message": (
            "Vulnerability association only migrates reserve-cache call sites "
            "to explicit zero alignment."
        ),
        "review": False,
        "context": {"policy": _NEUTRAL_ALIGNMENT_CALLSITE_POLICY},
    }


def association_description_path_mismatch(
    association: Mapping[str, Any],
) -> bool:
    description, paths, _ = _require_vul_association(association)
    return description_path_mismatch(description, paths)


def _symbol_is_mentioned(description: str, symbol: str) -> bool:
    for alias in _symbol_aliases(symbol):
        if re.search(
            rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])",
            description,
        ):
            return True
    return False


def _lexical_tokens(value: str) -> set[str]:
    result: set[str] = set()
    for word in _DESCRIPTION_WORD.findall(value):
        normalized_word = word.casefold()
        if len(normalized_word) > 2 and normalized_word not in _TOKEN_STOPWORDS:
            result.add(normalized_word)
        parts = _CAMEL_PART.findall(word.replace("_", " "))
        if not parts:
            parts = [word]
        for part in parts:
            token = part.casefold()
            if len(token) > 2 and token not in _TOKEN_STOPWORDS:
                result.add(token)
    return result


def vul_association_metadata_relevance_score(
    association: Mapping[str, Any],
) -> int:
    """Score how specifically advisory metadata describes this source group.

    Explicit matching paths dominate; explicit function names dominate ordinary
    identifier mentions; lexical overlap is only a bounded tie-break signal.
    A positive explicit path mismatch is penalized because it often identifies
    an ancillary file in a broad security commit.
    """

    description, paths, symbols = _require_vul_association(association)
    described_paths = extract_explicit_source_paths(description)
    path_match = any(
        _paths_correspond(description_path, actual_path)
        for description_path in described_paths
        for actual_path in paths
    )
    path_mismatch = bool(described_paths) and not path_match

    explicit_names = extract_explicit_function_names(description)
    explicit_matches = sum(
        any(
            set(_symbol_aliases(symbol)) & set(_symbol_aliases(name))
            for name in explicit_names
        )
        for symbol in symbols
    )
    mentioned_symbols = sum(
        _symbol_is_mentioned(description, symbol) for symbol in symbols
    )
    actual_tokens = _lexical_tokens(" ".join((*paths, *symbols)))
    token_overlap = len(actual_tokens & _lexical_tokens(description))

    return (
        (1_200 if path_match else 0)
        - (1_200 if path_mismatch else 0)
        + 500 * min(explicit_matches, 4)
        + 200 * min(mentioned_symbols, 6)
        + 10 * min(token_overlap, 20)
    )


def _required_identity_text(association: Mapping[str, Any], field: str) -> str:
    value = association.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"association.{field} must be a non-empty string.")
    return value


def vul_association_metadata_sort_key(
    association: Mapping[str, Any],
) -> tuple[Any, ...]:
    """Return a total, canonical key with the most relevant association first."""

    score = vul_association_metadata_relevance_score(association)
    mismatch = association_description_path_mismatch(association)
    group_index = association.get("group_index")
    if type(group_index) is not int or group_index < 0:
        raise ValueError("association.group_index must be a non-negative integer.")
    old_path = association.get("old_path") or ""
    new_path = association.get("new_path") or ""
    return (
        -score,
        mismatch,
        _required_identity_text(association, "cve_id"),
        _required_identity_text(association, "repository"),
        _required_identity_text(association, "fix_commit"),
        old_path,
        new_path,
        group_index,
        _required_identity_text(association, "evidence_id"),
        _required_identity_text(association, "logical_task_id"),
    )


__all__ = [
    "association_description_path_mismatch",
    "description_path_mismatch",
    "dependency_bundle_commit_message",
    "extract_explicit_negative_scope_names",
    "extract_explicit_function_names",
    "extract_explicit_component_names",
    "extract_explicit_program_paths",
    "extract_explicit_source_paths",
    "extract_strong_explicit_function_names",
    "generic_fork_merge_commit_message",
    "nonrepair_commit_message_issue",
    "nonproduction_source_issue",
    "source_path_risk_categories",
    "source_path_is_bundled_dependency",
    "symbol_is_explicitly_named",
    "unchanged_block_symbol_is_named",
    "vul_association_neutral_alignment_callsite_issue",
    "vul_association_negative_scope_issue",
    "vul_association_nonexecutable_issue",
    "vul_association_opaque_dependency_update_issue",
    "vul_association_metadata_relevance_score",
    "vul_association_metadata_sort_key",
    "vul_association_is_dependency_bundle",
    "vul_association_explicit_component_matches",
    "vul_association_strong_function_matches",
]
