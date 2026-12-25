"""Deterministic same-file C/C++ source-block extraction.

The extractor uses a unified patch only to locate source changes.  Returned code is
always sliced verbatim from the before/after blobs.  Patch-seeded structural blocks
are augmented with one (and only one) layer of same-file symbol definitions so that
an LLM can later choose the smallest causally useful subset without generating code.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Iterable, Literal, Mapping

from tree_sitter import Language, Parser
import tree_sitter_c
import tree_sitter_cpp


from .schema import LineRange, SourceSchemaError, SourceBlock


class ExtractionError(RuntimeError):
    """A typed file/function extraction rejection."""

    def __init__(self, code: str, message: str, **context: object) -> None:
        super().__init__(message)
        self.code = code
        self.context = context


_HUNK_HEADER = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?$"
)
_IDENTIFIER_TYPES = frozenset(
    {
        "identifier",
        "field_identifier",
        "namespace_identifier",
        "type_identifier",
    }
)
_REFERENCE_IDENTIFIER_TYPES = _IDENTIFIER_TYPES - frozenset({"field_identifier"})
_DECLARATOR_NAME_TYPES = _IDENTIFIER_TYPES | frozenset(
    {"destructor_name", "operator_name", "qualified_identifier"}
)
_TYPE_TYPES = frozenset(
    {
        "alias_declaration",
        "class_specifier",
        "concept_definition",
        "enum_specifier",
        "struct_specifier",
        "type_definition",
        "union_specifier",
    }
)
_TYPE_CONTAINERS = frozenset(
    {"class_specifier", "enum_specifier", "struct_specifier", "union_specifier"}
)
_SEMANTIC_CONTEXT_CONTAINERS = frozenset(
    {"linkage_specification", "namespace_definition"}
)
_CALLABLE_DEPENDENCY_KINDS = frozenset({"function", "method", "macro"})
_NONCALL_DEPENDENCY_KINDS = frozenset({"type", "global", "macro"})
_PREPROCESSOR_TYPES = frozenset(
    {
        "preproc_call",
        "preproc_elif",
        "preproc_else",
        "preproc_if",
        "preproc_ifdef",
        "preproc_include",
    }
)
_DECLARATOR_TYPES = frozenset(
    {
        "abstract_array_declarator",
        "abstract_function_declarator",
        "abstract_parenthesized_declarator",
        "abstract_pointer_declarator",
        "array_declarator",
        "attributed_declarator",
        "function_declarator",
        "init_declarator",
        "parenthesized_declarator",
        "pointer_declarator",
        "reference_declarator",
    }
)
_LANGUAGE_ALIASES = {
    "c": "c",
    "C": "c",
    "cpp": "cpp",
    "c++": "cpp",
    "C++": "cpp",
    "auto": "auto",
    "header": "auto",
}

# Tree-sitter's C/C++ grammars do not know a small set of Windows calling
# convention and SAL annotation macros when their definitions are unavailable.
# They are parser decorations, not source transformations: a retry replaces
# only whole-token occurrences with the same number of ASCII spaces, preserving
# every byte offset and line number.  SourceBlock.code is always sliced from the
# untouched source bytes.
_WINDOWS_SIGNATURE_MACROS = (
    "STDMETHODCALLTYPE",
    "_Inout_opt_",
    "_In_opt_",
    "_Out_opt_",
    "_Inout_",
    "_Out_",
    "_In_",
)
_WINDOWS_SIGNATURE_MACRO_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])(" + "|".join(
        re.escape(item) for item in _WINDOWS_SIGNATURE_MACROS
    )
    + r")(?![A-Za-z0-9_])"
)


@dataclass(frozen=True, slots=True)
class VulnerabilityGroup:
    """One same-file connected patch-seed group plus its direct definitions."""

    blocks: tuple[SourceBlock, ...]
    before_changed_lines: tuple[int, ...]
    after_changed_lines: tuple[int, ...]


@dataclass(frozen=True, order=True, slots=True)
class SourceCallEdge:
    """One statically resolved direct call between unchanged source blocks."""

    caller_block_id: str
    caller_symbol: str
    callee_block_id: str
    callee_symbol: str
    call_spelling: str

    def to_dict(self) -> dict[str, str]:
        return {
            "caller_block_id": self.caller_block_id,
            "caller_symbol": self.caller_symbol,
            "callee_block_id": self.callee_block_id,
            "callee_symbol": self.callee_symbol,
            "call_spelling": self.call_spelling,
        }


@dataclass(frozen=True, slots=True)
class SourceDirectCalls:
    """AST-resolved direct call spellings for one unchanged source block.

    This deliberately preserves unresolved spellings as well as calls to
    functions in other files.  ``SourceCallEdge`` remains the stricter
    same-file projection whose callee can be resolved unambiguously.
    """

    caller_block_id: str
    caller_symbol: str | None
    direct_call_spellings: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "caller_block_id": self.caller_block_id,
            "caller_symbol": self.caller_symbol,
            "direct_call_spellings": list(self.direct_call_spellings),
        }


@dataclass(frozen=True, slots=True)
class CandidateInventory:
    """Complete deterministic inventory for vul and non-vul candidate building.

    ``parser_compatibility`` lists only Windows signature tokens whose
    equal-length shadow was actually selected on at least one source side.
    """

    language: Literal["c", "cpp"]
    vulnerability_groups: tuple[VulnerabilityGroup, ...]
    nonvul_blocks: tuple[SourceBlock, ...]
    parser_compatibility: tuple[str, ...]
    nonvul_call_edges: tuple[SourceCallEdge, ...] = ()
    nonvul_direct_calls: tuple[SourceDirectCalls, ...] = ()


@dataclass(frozen=True, slots=True)
class CandidateIsolationIssue:
    """One explicitly quarantined hunk or connected source component."""

    code: str
    message: str
    scope: Literal["hunk", "component"]
    hunk_indices: tuple[int, ...]
    before_changed_lines: tuple[int, ...]
    after_changed_lines: tuple[int, ...]
    cause_context: Mapping[str, object]

    def to_review_dict(self) -> dict[str, object]:
        """Project the issue onto candidate-build's existing review contract."""

        return {
            "code": self.code,
            "message": self.message,
            "review": True,
            "context": {
                "scope": self.scope,
                "hunk_indices": list(self.hunk_indices),
                "before_changed_lines": list(self.before_changed_lines),
                "after_changed_lines": list(self.after_changed_lines),
                "cause_context": dict(self.cause_context),
            },
        }


@dataclass(frozen=True, slots=True)
class CandidateInventoryOutcome:
    """Opt-in partial inventory whose omissions are explicit and auditable."""

    inventory: CandidateInventory
    issues: tuple[CandidateIsolationIssue, ...]


@dataclass(frozen=True, slots=True)
class _PatchHunk:
    index: int
    before_start: int
    after_start: int
    before_count: int
    after_count: int
    before_source_lines: tuple[str, ...]
    after_source_lines: tuple[str, ...]
    before_changed: tuple[int, ...]
    after_changed: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _ParsedPatch:
    hunks: tuple[_PatchHunk, ...]
    before_changed: tuple[int, ...]
    after_changed: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _SyntaxIssue:
    kind: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int


@dataclass(frozen=True, slots=True)
class _Unit:
    node: Any
    kind: str
    symbol: str | None
    aliases: tuple[str, ...]
    references: tuple[str, ...]
    direct_calls: tuple[str, ...]
    dependency_calls: tuple[str, ...]
    code: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    identity: tuple[str, str, str]
    parse_errors: int
    missing_nodes: int

    @property
    def location_key(self) -> tuple[int, int]:
        return self.start_byte, self.end_byte


@dataclass(frozen=True, slots=True)
class _ParsedSide:
    language: Literal["c", "cpp"]
    units: tuple[_Unit, ...]
    issues: tuple[_SyntaxIssue, ...]
    parse_errors: int
    missing_nodes: int
    semantic_lines: frozenset[int]
    compatibility_tokens: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _AcceptedComponent:
    group: VulnerabilityGroup
    included_indices: frozenset[int]
    seed_indices: frozenset[int]
    hunks: tuple[_PatchHunk, ...]


@dataclass(slots=True)
class _UnitPair:
    before: _Unit | None
    after: _Unit | None
    patch_seeded: bool = False

    @property
    def kind(self) -> str:
        return (self.after or self.before).kind  # type: ignore[union-attr]

    @property
    def symbol(self) -> str | None:
        after_symbol = self.after.symbol if self.after is not None else None
        before_symbol = self.before.symbol if self.before is not None else None
        return after_symbol or before_symbol

    @property
    def aliases(self) -> tuple[str, ...]:
        values: list[str] = []
        for unit in (self.before, self.after):
            if unit is not None:
                values.extend(unit.aliases)
        return tuple(dict.fromkeys(values))

    @property
    def references(self) -> tuple[str, ...]:
        values: list[str] = []
        for unit in (self.before, self.after):
            if unit is not None:
                values.extend(unit.references)
        return tuple(dict.fromkeys(values))

    @property
    def sort_key(self) -> tuple[int, int, str, str]:
        starts = [
            unit.start_line for unit in (self.before, self.after) if unit is not None
        ]
        ends = [unit.end_line for unit in (self.before, self.after) if unit is not None]
        return min(starts), min(ends), self.kind, self.symbol or ""


def _parse_unified_patch(patch: str) -> _ParsedPatch:
    """Strictly parse changed line numbers while allowing one-sided hunks."""

    if not isinstance(patch, str) or not patch.strip():
        raise ExtractionError("empty_patch", "Unified patch must be a non-empty string.")

    hunks: list[_PatchHunk] = []
    before_lines: list[int] = []
    after_lines: list[int] = []
    current_before: list[int] = []
    current_after: list[int] = []
    current_before_source: list[str] = []
    current_after_source: list[str] = []
    before_line = after_line = 0
    before_remaining = after_remaining = 0
    before_start = after_start = 0
    before_count = after_count = 0
    active = False

    def finish_hunk(*, patch_line: int | None = None) -> None:
        nonlocal active, current_before, current_after
        nonlocal current_before_source, current_after_source
        if not active:
            return
        if before_remaining or after_remaining:
            raise ExtractionError(
                "malformed_patch",
                "Unified diff hunk counts were not satisfied.",
                patch_line=patch_line,
                before_remaining=before_remaining,
                after_remaining=after_remaining,
            )
        if not current_before and not current_after:
            raise ExtractionError(
                "no_changed_line", "Unified diff hunk contains no added or deleted line."
            )
        hunks.append(
            _PatchHunk(
                index=len(hunks),
                before_start=before_start,
                after_start=after_start,
                before_count=before_count,
                after_count=after_count,
                before_source_lines=tuple(current_before_source),
                after_source_lines=tuple(current_after_source),
                before_changed=tuple(dict.fromkeys(current_before)),
                after_changed=tuple(dict.fromkeys(current_after)),
            )
        )
        before_lines.extend(current_before)
        after_lines.extend(current_after)
        current_before = []
        current_after = []
        current_before_source = []
        current_after_source = []
        active = False

    for patch_line, line in enumerate(patch.splitlines(), start=1):
        match = _HUNK_HEADER.match(line)
        if match:
            finish_hunk(patch_line=patch_line)
            before_start = before_line = int(match.group(1))
            after_start = after_line = int(match.group(3))
            before_count = before_remaining = int(match.group(2) or "1")
            after_count = after_remaining = int(match.group(4) or "1")
            if before_remaining == 0 and after_remaining == 0:
                raise ExtractionError(
                    "malformed_patch",
                    "A unified diff hunk cannot have zero lines on both sides.",
                    patch_line=patch_line,
                )
            active = True
            continue

        if not active:
            continue
        if before_remaining == 0 and after_remaining == 0:
            finish_hunk(patch_line=patch_line)
            continue
        if line == r"\ No newline at end of file":
            continue
        if not line:
            raise ExtractionError(
                "malformed_patch",
                "An unprefixed empty line appeared inside a unified diff hunk.",
                patch_line=patch_line,
            )
        prefix = line[0]
        if prefix == "-" and before_remaining > 0:
            current_before_source.append(line[1:])
            current_before.append(before_line)
            before_line += 1
            before_remaining -= 1
        elif prefix == "+" and after_remaining > 0:
            current_after_source.append(line[1:])
            current_after.append(after_line)
            after_line += 1
            after_remaining -= 1
        elif prefix == " " and before_remaining > 0 and after_remaining > 0:
            current_before_source.append(line[1:])
            current_after_source.append(line[1:])
            before_line += 1
            after_line += 1
            before_remaining -= 1
            after_remaining -= 1
        else:
            raise ExtractionError(
                "malformed_patch",
                "Unexpected line or exhausted side inside a unified diff hunk.",
                patch_line=patch_line,
                prefix=prefix,
                before_remaining=before_remaining,
                after_remaining=after_remaining,
            )

    finish_hunk()
    if not hunks:
        raise ExtractionError("no_diff_hunk", "Patch contains no unified diff hunk.")
    return _ParsedPatch(
        hunks=tuple(hunks),
        before_changed=tuple(dict.fromkeys(before_lines)),
        after_changed=tuple(dict.fromkeys(after_lines)),
    )


def _semantic_patch(
    patch: _ParsedPatch,
    *,
    before_semantic_lines: frozenset[int],
    after_semantic_lines: frozenset[int],
) -> _ParsedPatch:
    """Remove whitespace/comment-only changes from AST seeding.

    The original parsed patch is still used for exact patch/source validation.
    This projection only controls which changed lines may seed source units and
    appear as candidate line claims.
    """

    hunks: list[_PatchHunk] = []
    before_changed: list[int] = []
    after_changed: list[int] = []
    for hunk in patch.hunks:
        semantic_before = tuple(
            line for line in hunk.before_changed if line in before_semantic_lines
        )
        semantic_after = tuple(
            line for line in hunk.after_changed if line in after_semantic_lines
        )
        if not semantic_before and not semantic_after:
            continue
        hunks.append(
            _PatchHunk(
                index=hunk.index,
                before_start=hunk.before_start,
                after_start=hunk.after_start,
                before_count=hunk.before_count,
                after_count=hunk.after_count,
                before_source_lines=hunk.before_source_lines,
                after_source_lines=hunk.after_source_lines,
                before_changed=semantic_before,
                after_changed=semantic_after,
            )
        )
        before_changed.extend(semantic_before)
        after_changed.extend(semantic_after)
    return _ParsedPatch(
        hunks=tuple(hunks),
        before_changed=tuple(dict.fromkeys(before_changed)),
        after_changed=tuple(dict.fromkeys(after_changed)),
    )


def _parser(language: Literal["c", "cpp"]) -> Parser:
    grammar = tree_sitter_c if language == "c" else tree_sitter_cpp
    return Parser(Language(grammar.language()))


def _count_parse_errors(root: Any) -> tuple[int, int]:
    errors = missing = 0
    stack = [root]
    while stack:
        node = stack.pop()
        if node.is_error or node.type == "ERROR":
            errors += 1
        if node.is_missing:
            missing += 1
        stack.extend(reversed(node.children))
    return errors, missing


def _inclusive_node_lines(node: Any) -> tuple[int, int]:
    start_line = node.start_point.row + 1
    end_line = node.end_point.row + (1 if node.end_point.column else 0)
    return start_line, max(start_line, end_line)


def _collect_syntax_issues(root: Any) -> tuple[_SyntaxIssue, ...]:
    issues: list[_SyntaxIssue] = []
    stack = [root]
    while stack:
        node = stack.pop()
        kind = None
        if node.is_error or node.type == "ERROR":
            kind = "error"
        elif node.is_missing:
            kind = "missing"
        if kind is not None:
            start_line, end_line = _inclusive_node_lines(node)
            issues.append(
                _SyntaxIssue(
                    kind=kind,
                    start_line=start_line,
                    end_line=end_line,
                    start_byte=node.start_byte,
                    end_byte=node.end_byte,
                )
            )
        stack.extend(reversed(node.children))
    return tuple(
        sorted(
            issues,
            key=lambda item: (
                item.start_byte,
                item.end_byte,
                item.kind,
            ),
        )
    )


def _unit_parse_counts(node: Any, end_node: Any) -> tuple[int, int]:
    errors, missing = _count_parse_errors(node)
    if end_node is not node:
        if end_node.is_error or end_node.type == "ERROR":
            errors += 1
        if end_node.is_missing:
            missing += 1
    current = node.parent
    while current is not None:
        if current.is_error or current.type == "ERROR":
            errors += 1
        if current.is_missing:
            missing += 1
        current = current.parent
    return errors, missing


def _node_text(node: Any, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="strict")


def _walk(node: Any) -> Iterable[Any]:
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.named_children))


def _semantic_line_numbers(source: bytes, root: Any) -> frozenset[int]:
    """Return lines containing something other than whitespace or comments.

    Tree-sitter supplies exact byte ranges for both line and block comments.  We
    mask only those ranges, preserving newlines and byte offsets, then inspect
    the untouched source.  String/character literals containing comment-like
    text remain code because they are not comment nodes.
    """

    masked = bytearray(source)
    for node in _walk(root):
        if node.type != "comment":
            continue
        for index in range(node.start_byte, node.end_byte):
            if masked[index] not in {ord("\n"), ord("\r")}:
                masked[index] = ord(" ")
    text = bytes(masked).decode("utf-8", errors="strict")
    return frozenset(
        line_number
        for line_number, line in enumerate(text.splitlines(), start=1)
        if line.strip()
    )


def _text_identifier(node: Any, source: bytes) -> str:
    return re.sub(r"\s+", "", _node_text(node, source).strip())


def _declarator_name(node: Any, source: bytes) -> str | None:
    current = node
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if current.type in _DECLARATOR_NAME_TYPES:
            return _text_identifier(current, source)
        nested = current.child_by_field_name("declarator")
        if nested is None:
            nested = current.child_by_field_name("name")
        if nested is None:
            break
        current = nested
    identifiers = [
        item for item in _walk(node) if item.type in _DECLARATOR_NAME_TYPES
    ]
    return _text_identifier(identifiers[0], source) if identifiers else None


def _function_declarator(node: Any) -> Any | None:
    declarator = node.child_by_field_name("declarator")
    if declarator is None:
        return None
    for item in _walk(declarator):
        if item.type == "function_declarator":
            return item
    return None


def _enclosing_type_name(node: Any, source: bytes) -> str | None:
    current = node.parent
    while current is not None:
        if current.type in _TYPE_CONTAINERS:
            name = current.child_by_field_name("name")
            if name is not None:
                return _text_identifier(name, source)
        current = current.parent
    return None


def _function_metadata(node: Any, source: bytes) -> tuple[str, tuple[str, ...], str]:
    declarator = _function_declarator(node)
    body = node.child_by_field_name("body")
    if declarator is None or body is None:
        raise ExtractionError(
            "invalid_function_definition",
            "Function definition lacks a declarator or body.",
            line=node.start_point.row + 1,
        )
    name_node = declarator.child_by_field_name("declarator")
    if name_node is None:
        raise ExtractionError(
            "missing_function_name", "Function declarator has no name field."
        )
    symbol = _declarator_name(name_node, source) or ""
    if not symbol:
        raise ExtractionError("missing_function_name", "Function name is empty.")
    enclosing = _enclosing_type_name(node, source)
    if enclosing is not None and "::" not in symbol:
        symbol = f"{enclosing}::{symbol}"
    base = symbol.rsplit("::", maxsplit=1)[-1]
    aliases = tuple(dict.fromkeys((symbol, base)))
    header = source[node.start_byte : body.start_byte].decode("utf-8", errors="strict")
    discriminator = re.sub(r"\s+", " ", header).strip()
    return symbol, aliases, discriminator


def _declarator_names(node: Any, source: bytes) -> tuple[str, ...]:
    names: list[str] = []
    for child in node.named_children:
        target = None
        if child.type == "init_declarator":
            target = child.child_by_field_name("declarator")
        elif child.type in _DECLARATOR_TYPES or child.type in _IDENTIFIER_TYPES:
            target = child
        if target is not None:
            name = _declarator_name(target, source)
            if name:
                names.append(name)
    return tuple(dict.fromkeys(names))


def _type_names(node: Any, source: bytes) -> tuple[str, ...]:
    names: list[str] = []
    name = node.child_by_field_name("name")
    if name is not None:
        names.append(_text_identifier(name, source))
    declarator = node.child_by_field_name("declarator")
    if declarator is not None:
        declared = _declarator_name(declarator, source)
        if declared:
            names.append(declared)
    if node.type == "type_definition":
        for child in node.named_children:
            if child.type in {"type_identifier", "identifier"}:
                names.append(_text_identifier(child, source))
    if node.type == "alias_declaration":
        for child in node.named_children[:1]:
            if child.type in _IDENTIFIER_TYPES:
                names.append(_text_identifier(child, source))
    return tuple(dict.fromkeys(value for value in names if value))


def _macro_name(node: Any, source: bytes) -> str | None:
    name = node.child_by_field_name("name")
    if name is not None:
        return _text_identifier(name, source)
    for child in node.named_children:
        if child.type == "identifier":
            return _text_identifier(child, source)
    return None


def _defined_names(node: Any, source: bytes) -> set[str]:
    """Names introduced anywhere in a unit, used to remove local references."""

    defined: set[str] = set()
    for current in _walk(node):
        if current.type == "function_definition":
            try:
                symbol, aliases, _ = _function_metadata(current, source)
            except ExtractionError:
                continue
            defined.update(aliases)
            defined.add(symbol)
        elif current.type in {"declaration", "field_declaration", "parameter_declaration"}:
            defined.update(_declarator_names(current, source))
        elif current.type in _TYPE_TYPES and _is_concrete_type_definition(current):
            defined.update(_type_names(current, source))
        elif current.type in {"preproc_def", "preproc_function_def"}:
            name = _macro_name(current, source)
            if name:
                defined.add(name)
    return defined


def _references(node: Any, source: bytes, aliases: tuple[str, ...]) -> tuple[str, ...]:
    identifiers: set[str] = set()
    for current in _walk(node):
        if current.type not in _REFERENCE_IDENTIFIER_TYPES:
            continue
        ancestor = current.parent
        nested_qualified_fragment = False
        while ancestor is not None and ancestor is not node:
            if ancestor.type == "qualified_identifier":
                nested_qualified_fragment = True
                break
            ancestor = ancestor.parent
        if nested_qualified_fragment:
            continue
        identifiers.add(_text_identifier(current, source))
    identifiers.difference_update(_defined_names(node, source))
    identifiers.difference_update(aliases)
    identifiers.discard("")
    return tuple(sorted(identifiers))


def _direct_callee_spelling(node: Any, source: bytes) -> str | None:
    """Return a statically named call target, never a computed expression."""

    if node.type in {
        "identifier",
        "field_identifier",
        "qualified_identifier",
        "namespace_identifier",
    }:
        return _text_identifier(node, source)
    if node.type in {"template_function", "template_method"}:
        name = node.child_by_field_name("name")
        if name is not None:
            return _direct_callee_spelling(name, source)
    if node.type in {"field_expression", "pointer_expression"}:
        field = node.child_by_field_name("field")
        if field is not None:
            return _direct_callee_spelling(field, source)
    return None


def _direct_calls(node: Any, source: bytes, aliases: tuple[str, ...]) -> tuple[str, ...]:
    """Collect direct call spellings while rejecting locally shadowed names."""

    local_names = _defined_names(node, source)
    local_names.difference_update(aliases)
    calls: set[str] = set()
    for current in _walk(node):
        if current.type != "call_expression":
            continue
        function = current.child_by_field_name("function")
        if function is None:
            continue
        spelling = _direct_callee_spelling(function, source)
        if not spelling:
            continue
        basename = spelling.rsplit("::", 1)[-1]
        if spelling in local_names or basename in local_names:
            continue
        calls.add(spelling)
    return tuple(sorted(calls))


def _dependency_callee_spelling(node: Any, source: bytes) -> str | None:
    """Return only call spellings safe for same-file definition lookup.

    Member expressions such as ``object->handler()`` expose only the field name;
    without receiver-type resolution that basename must not be matched to an
    unrelated free function or method elsewhere in the file.
    """

    if node.type in {
        "identifier",
        "qualified_identifier",
        "namespace_identifier",
    }:
        return _text_identifier(node, source)
    if node.type == "template_function":
        name = node.child_by_field_name("name")
        if name is not None:
            return _dependency_callee_spelling(name, source)
    return None


def _dependency_calls(
    node: Any, source: bytes, aliases: tuple[str, ...]
) -> tuple[str, ...]:
    """Collect direct calls whose same-file target spelling is unambiguous."""

    local_names = _defined_names(node, source)
    local_names.difference_update(aliases)
    calls: set[str] = set()
    for current in _walk(node):
        if current.type != "call_expression":
            continue
        function = current.child_by_field_name("function")
        if function is None:
            continue
        spelling = _dependency_callee_spelling(function, source)
        if not spelling:
            continue
        basename = spelling.rsplit("::", 1)[-1]
        if spelling in local_names or basename in local_names:
            continue
        calls.add(spelling)
    return tuple(sorted(calls))


def _has_ancestor(node: Any, types: frozenset[str]) -> bool:
    current = node.parent
    while current is not None:
        if current.type in types:
            return True
        current = current.parent
    return False


def _expand_template(node: Any) -> Any:
    current = node
    while current.parent is not None and current.parent.type == "template_declaration":
        current = current.parent
    return current


def _is_concrete_type_definition(node: Any) -> bool:
    """Return whether a type node introduces a definition in this file.

    Tree-sitter represents both ``struct item { ... }`` and the ``struct item``
    portion of an ordinary declaration as ``struct_specifier``.  Only the
    former owns a body.  Treating the latter as a definition gives every
    parameter or global that merely *uses* the type the same alias and can pull
    hundreds of unrelated one-line fragments into a candidate.
    """

    if node.type in {"alias_declaration", "concept_definition", "type_definition"}:
        return True
    return (
        node.type in _TYPE_CONTAINERS
        and node.child_by_field_name("body") is not None
    )


def _candidate_kind(node: Any) -> tuple[str, Any] | None:
    if node.type == "function_definition":
        kind = "method" if _has_ancestor(node, _TYPE_CONTAINERS) else "function"
        return kind, _expand_template(node)
    if node.type in _TYPE_TYPES:
        if _has_ancestor(node, frozenset({"declaration", "type_definition"})):
            return None
        if not _is_concrete_type_definition(node):
            return None
        return "type", _expand_template(node)
    if node.type == "declaration":
        if _has_ancestor(node, frozenset({"function_definition"}) | _TYPE_CONTAINERS):
            return None
        if any(
            _is_concrete_type_definition(item) for item in node.named_children
        ):
            return "type", _expand_template(node)
        return "global", node
    if node.type in {"preproc_def", "preproc_function_def"}:
        if _has_ancestor(node, frozenset({"function_definition"}) | _TYPE_CONTAINERS):
            return None
        return "macro", node
    if node.type in _PREPROCESSOR_TYPES:
        if _has_ancestor(node, frozenset({"function_definition"}) | _TYPE_CONTAINERS):
            return None
        if _has_ancestor(node, frozenset({"preproc_if", "preproc_ifdef"})):
            return None
        return "preprocessor", node
    return None


def _make_unit(
    kind: str,
    node: Any,
    parser_source: bytes,
    *,
    original_source: bytes,
) -> _Unit:
    if kind in {"function", "method"}:
        identity_node = next(
            (item for item in _walk(node) if item.type == "function_definition"), None
        )
        if identity_node is None:
            raise ExtractionError(
                "invalid_function_definition", "Expanded function wrapper has no definition."
            )
        symbol, aliases, discriminator = _function_metadata(
            identity_node, parser_source
        )
        if "::" in symbol:
            kind = "method"
    elif kind == "type":
        identity_node = next(
            (item for item in _walk(node) if item.type in _TYPE_TYPES), node
        )
        aliases = _type_names(identity_node, parser_source)
        symbol = aliases[0] if aliases else None
        discriminator = symbol or re.sub(
            r"\s+", " ", _node_text(node, parser_source)
        ).strip()
    elif kind == "global":
        aliases = _declarator_names(node, parser_source)
        symbol = aliases[0] if aliases else None
        discriminator = "|".join(aliases) or re.sub(
            r"\s+", " ", _node_text(node, parser_source)
        ).strip()
    elif kind == "macro":
        symbol = _macro_name(node, parser_source)
        aliases = (symbol,) if symbol else ()
        discriminator = symbol or re.sub(
            r"\s+", " ", _node_text(node, parser_source)
        ).strip()
    else:
        symbol = None
        aliases = ()
        discriminator = re.sub(
            r"\s+", " ", _node_text(node, parser_source)
        ).strip()

    end_node = node
    if kind == "type" and node.next_sibling is not None and node.next_sibling.type == ";":
        # C/C++ grammars sometimes expose a top-level class/struct specifier and
        # its required semicolon as siblings rather than a declaration wrapper.
        end_node = node.next_sibling
    start_line = node.start_point.row + 1
    _, end_line = _inclusive_node_lines(end_node)
    end_byte = end_node.end_byte
    code = original_source[node.start_byte:end_byte].decode(
        "utf-8", errors="strict"
    )
    if not code:
        raise ExtractionError(
            "empty_source_block", "Tree-sitter returned an empty structural source block."
        )
    references = _references(node, parser_source, aliases)
    direct_calls = _direct_calls(node, parser_source, aliases)
    dependency_calls = _dependency_calls(node, parser_source, aliases)
    parse_errors, missing_nodes = _unit_parse_counts(node, end_node)
    return _Unit(
        node=node,
        kind=kind,
        symbol=symbol,
        aliases=aliases,
        references=references,
        direct_calls=direct_calls,
        dependency_calls=dependency_calls,
        code=code,
        start_line=start_line,
        end_line=end_line,
        start_byte=node.start_byte,
        end_byte=end_byte,
        identity=(kind, symbol or "", discriminator),
        parse_errors=parse_errors,
        missing_nodes=missing_nodes,
    )


def _signature_macro_shadow(source_text: str) -> tuple[str, tuple[str, ...]]:
    """Return an equal-byte-length parser shadow and the tokens it replaced."""

    used: set[str] = set()

    def replace(match: re.Match[str]) -> str:
        token = match.group(1)
        used.add(token)
        return " " * len(token)

    shadow = _WINDOWS_SIGNATURE_MACRO_PATTERN.sub(replace, source_text)
    if len(shadow.encode("utf-8")) != len(source_text.encode("utf-8")):
        raise AssertionError("Windows signature macro shadow changed byte offsets.")
    return shadow, tuple(token for token in _WINDOWS_SIGNATURE_MACROS if token in used)


def _parse_side_once(
    source_text: str,
    parser_text: str,
    language: Literal["c", "cpp"],
    *,
    max_code_bytes: int,
    compatibility_tokens: tuple[str, ...] = (),
) -> _ParsedSide:
    if not isinstance(source_text, str) or not source_text:
        raise ExtractionError("empty_source_blob", "Source blob must be non-empty.")
    if "\x00" in source_text:
        raise ExtractionError("source_contains_nul", "Source blob contains a NUL byte.")
    original_source = source_text.encode("utf-8", errors="strict")
    parser_source = parser_text.encode("utf-8", errors="strict")
    if len(original_source) != len(parser_source):
        raise AssertionError("Parser shadow must preserve source byte length.")
    if len(original_source) > max_code_bytes:
        raise ExtractionError(
            "source_too_large",
            "Source blob exceeds the Tree-sitter parsing limit.",
            size=len(original_source),
            limit=max_code_bytes,
        )
    tree = _parser(language).parse(parser_source)
    if tree is None:
        raise ExtractionError("tree_sitter_timeout", "Tree-sitter returned no syntax tree.")
    errors, missing = _count_parse_errors(tree.root_node)
    issues = list(_collect_syntax_issues(tree.root_node))

    by_range: dict[tuple[int, int], _Unit] = {}
    priority = {
        "function": 0,
        "method": 0,
        "type": 1,
        "global": 2,
        "macro": 3,
        "preprocessor": 4,
    }
    for node in _walk(tree.root_node):
        candidate = _candidate_kind(node)
        if candidate is None:
            continue
        kind, expanded = candidate
        try:
            unit = _make_unit(
                kind,
                expanded,
                parser_source,
                original_source=original_source,
            )
        except ExtractionError as exc:
            start_line, end_line = _inclusive_node_lines(expanded)
            issues.append(
                _SyntaxIssue(
                    kind=f"unreliable_{exc.code}",
                    start_line=start_line,
                    end_line=end_line,
                    start_byte=expanded.start_byte,
                    end_byte=expanded.end_byte,
                )
            )
            continue
        key = unit.location_key
        existing = by_range.get(key)
        if existing is None or priority[unit.kind] < priority[existing.kind]:
            by_range[key] = unit
    return _ParsedSide(
        language=language,
        units=tuple(
            sorted(by_range.values(), key=lambda unit: (unit.start_byte, unit.end_byte))
        ),
        issues=tuple(
            sorted(
                issues,
                key=lambda item: (item.start_byte, item.end_byte, item.kind),
            )
        ),
        parse_errors=errors,
        missing_nodes=missing,
        semantic_lines=_semantic_line_numbers(original_source, tree.root_node),
        compatibility_tokens=compatibility_tokens,
    )


def _parse_side(
    source_text: str,
    language: Literal["c", "cpp"],
    *,
    max_code_bytes: int,
) -> _ParsedSide:
    """Parse original source, retrying with a constrained offset-safe shadow."""

    original = _parse_side_once(
        source_text,
        source_text,
        language,
        max_code_bytes=max_code_bytes,
    )
    if not (original.parse_errors or original.missing_nodes):
        return original
    shadow_text, tokens = _signature_macro_shadow(source_text)
    if not tokens:
        return original
    shadow = _parse_side_once(
        source_text,
        shadow_text,
        language,
        max_code_bytes=max_code_bytes,
        compatibility_tokens=tokens,
    )
    original_score = (
        original.parse_errors + original.missing_nodes,
        original.parse_errors,
        original.missing_nodes,
    )
    shadow_score = (
        shadow.parse_errors + shadow.missing_nodes,
        shadow.parse_errors,
        shadow.missing_nodes,
    )
    return shadow if shadow_score < original_score else original


def _parse_both_sides(
    before_source: str,
    after_source: str,
    language: str,
    *,
    max_code_bytes: int,
) -> tuple[_ParsedSide, _ParsedSide]:
    normalized = _LANGUAGE_ALIASES.get(language)
    if normalized is None:
        raise ExtractionError(
            "unsupported_language",
            "Language must be one of c, cpp, C, C++, header, or auto.",
            language=language,
        )
    if normalized != "auto":
        selected = normalized
        return (
            _parse_side(before_source, selected, max_code_bytes=max_code_bytes),
            _parse_side(after_source, selected, max_code_bytes=max_code_bytes),
        )

    successes: list[tuple[_ParsedSide, _ParsedSide]] = []
    failures: dict[str, str] = {}
    for candidate_language in ("c", "cpp"):
        try:
            parsed_pair = (
                _parse_side(
                    before_source,
                    candidate_language,
                    max_code_bytes=max_code_bytes,
                ),
                _parse_side(
                    after_source,
                    candidate_language,
                    max_code_bytes=max_code_bytes,
                ),
            )
            total_errors = sum(item.parse_errors for item in parsed_pair)
            total_missing = sum(item.missing_nodes for item in parsed_pair)
            if total_errors or total_missing:
                failures[candidate_language] = (
                    f"parse_errors={total_errors},missing_nodes={total_missing}"
                )
            else:
                successes.append(parsed_pair)
        except ExtractionError as exc:
            failures[candidate_language] = exc.code
    if len(successes) == 1:
        return successes[0]
    if not successes:
        raise ExtractionError(
            "header_parse_failed",
            "Header source did not parse cleanly as either C or C++.",
            failures=failures,
        )
    raise ExtractionError(
        "ambiguous_header_language",
        "Header source parses cleanly as both C and C++; language must be explicit.",
    )


def _validate_patch_against_sources(
    parsed_patch: _ParsedPatch, before_source: str, after_source: str
) -> None:
    before_lines = before_source.splitlines()
    after_lines = after_source.splitlines()
    if any(line < 1 or line > len(before_lines) for line in parsed_patch.before_changed):
        raise ExtractionError(
            "diff_line_out_of_range",
            "Deleted diff line lies outside the before source blob.",
            side="before",
            line_count=len(before_lines),
            lines=parsed_patch.before_changed,
        )
    if any(line < 1 or line > len(after_lines) for line in parsed_patch.after_changed):
        raise ExtractionError(
            "diff_line_out_of_range",
            "Added diff line lies outside the after source blob.",
            side="after",
            line_count=len(after_lines),
            lines=parsed_patch.after_changed,
        )

    before_cursor = after_cursor = 0
    for hunk in parsed_patch.hunks:
        # A zero-length unified-diff range names the preceding line; non-empty
        # ranges name their first line.
        before_index = hunk.before_start - (1 if hunk.before_count else 0)
        after_index = hunk.after_start - (1 if hunk.after_count else 0)
        if before_index < before_cursor or after_index < after_cursor:
            raise ExtractionError(
                "malformed_patch",
                "Unified diff hunks overlap or are out of source order.",
                hunk=hunk.index,
            )
        if before_lines[before_cursor:before_index] != after_lines[after_cursor:after_index]:
            raise ExtractionError(
                "patch_source_mismatch",
                "Unchanged source between diff hunks differs across revisions.",
                hunk=hunk.index,
            )
        if tuple(before_lines[before_index : before_index + hunk.before_count]) != (
            hunk.before_source_lines
        ):
            raise ExtractionError(
                "patch_source_mismatch",
                "Before-source text does not match the unified diff hunk.",
                side="before",
                hunk=hunk.index,
            )
        if tuple(after_lines[after_index : after_index + hunk.after_count]) != (
            hunk.after_source_lines
        ):
            raise ExtractionError(
                "patch_source_mismatch",
                "After-source text does not match the unified diff hunk.",
                side="after",
                hunk=hunk.index,
            )
        before_cursor = before_index + hunk.before_count
        after_cursor = after_index + hunk.after_count

    if before_lines[before_cursor:] != after_lines[after_cursor:]:
        raise ExtractionError(
            "patch_source_mismatch",
            "Source outside the unified diff hunks differs across revisions.",
        )


def _smallest_unit_for_line(parsed: _ParsedSide, line: int) -> _Unit | None:
    matches = [
        unit
        for unit in parsed.units
        if unit.start_line <= line <= unit.end_line
    ]
    if not matches:
        return None
    return min(
        matches,
        key=lambda unit: (
            unit.end_line - unit.start_line,
            unit.end_byte - unit.start_byte,
            unit.start_byte,
        ),
    )


def _unit_for_line(parsed: _ParsedSide, line: int, *, side: str) -> _Unit:
    line_issues = [
        issue
        for issue in parsed.issues
        if issue.start_line <= line <= issue.end_line
    ]
    if line_issues:
        raise ExtractionError(
            "changed_line_parse_error",
            "Changed line intersects a Tree-sitter error or missing node.",
            side=side,
            line=line,
            issue_kinds=tuple(dict.fromkeys(issue.kind for issue in line_issues)),
        )
    selected = _smallest_unit_for_line(parsed, line)
    if selected is None:
        raise ExtractionError(
            "unmapped_changed_line",
            "Changed line is not contained by a supported structural source block.",
            side=side,
            line=line,
        )
    if selected.parse_errors or selected.missing_nodes:
        raise ExtractionError(
            "changed_block_parse_error",
            "Patch-seeded structural block contains a parse error or missing node.",
            side=side,
            line=line,
            kind=selected.kind,
            symbol=selected.symbol,
            start_line=selected.start_line,
            end_line=selected.end_line,
            errors=selected.parse_errors,
            missing=selected.missing_nodes,
        )
    return selected


def _touched_units(
    parsed: _ParsedSide, lines: tuple[int, ...], *, side: str
) -> dict[int, _Unit]:
    result: dict[int, _Unit] = {}
    for line in lines:
        unit = _unit_for_line(parsed, line, side=side)
        result[id(unit)] = unit
    return result


def _pair_units(
    before_units: tuple[_Unit, ...], after_units: tuple[_Unit, ...]
) -> tuple[list[_UnitPair], dict[int, int], dict[int, int]]:
    """Pair exact identities, then equal-size same-kind/symbol groups by source order."""

    pairs: list[_UnitPair] = []
    before_to_pair: dict[int, int] = {}
    after_to_pair: dict[int, int] = {}
    used_before: set[int] = set()
    used_after: set[int] = set()

    def add(before: _Unit | None, after: _Unit | None) -> None:
        index = len(pairs)
        pairs.append(_UnitPair(before=before, after=after))
        if before is not None:
            used_before.add(id(before))
            before_to_pair[id(before)] = index
        if after is not None:
            used_after.add(id(after))
            after_to_pair[id(after)] = index

    before_exact: dict[tuple[str, str, str], list[_Unit]] = defaultdict(list)
    after_exact: dict[tuple[str, str, str], list[_Unit]] = defaultdict(list)
    for unit in before_units:
        before_exact[unit.identity].append(unit)
    for unit in after_units:
        after_exact[unit.identity].append(unit)
    for identity in sorted(set(before_exact) & set(after_exact)):
        old_group = before_exact[identity]
        new_group = after_exact[identity]
        for before, after in zip(old_group, new_group, strict=False):
            add(before, after)

    loose_before: dict[tuple[str, str], list[_Unit]] = defaultdict(list)
    loose_after: dict[tuple[str, str], list[_Unit]] = defaultdict(list)
    for unit in before_units:
        if id(unit) not in used_before:
            loose_before[(unit.kind, unit.symbol or "")].append(unit)
    for unit in after_units:
        if id(unit) not in used_after:
            loose_after[(unit.kind, unit.symbol or "")].append(unit)
    for key in sorted(set(loose_before) & set(loose_after)):
        old_group = loose_before[key]
        new_group = loose_after[key]
        if len(old_group) == len(new_group):
            for before, after in zip(old_group, new_group, strict=True):
                add(before, after)

    for unit in before_units:
        if id(unit) not in used_before:
            add(unit, None)
    for unit in after_units:
        if id(unit) not in used_after:
            add(None, unit)
    return pairs, before_to_pair, after_to_pair


def _seed_pair_indices(
    before_map: dict[int, int],
    after_map: dict[int, int],
    before_touched: dict[int, _Unit],
    after_touched: dict[int, _Unit],
) -> set[int]:
    seeds = {
        before_map[unit_id] for unit_id in before_touched if unit_id in before_map
    }
    seeds.update(after_map[unit_id] for unit_id in after_touched if unit_id in after_map)
    expected = len(set(before_touched) | set(after_touched))
    mapped = len(before_touched) + len(after_touched)
    if mapped < expected:  # pragma: no cover - defensive invariant
        raise AssertionError("a touched unit was lost while pairing blocks")
    if not seeds:
        raise ExtractionError(
            "no_candidate_block",
            "Changed lines did not map to a paired structural source block.",
        )
    return seeds


def _seed_pairs(
    pairs: list[_UnitPair],
    before_map: dict[int, int],
    after_map: dict[int, int],
    before_touched: dict[int, _Unit],
    after_touched: dict[int, _Unit],
) -> set[int]:
    seeds = _seed_pair_indices(
        before_map,
        after_map,
        before_touched,
        after_touched,
    )
    for index in seeds:
        pairs[index].patch_seeded = True
    return seeds


def _unit_contains(outer: _Unit, inner: _Unit) -> bool:
    return (
        outer.start_byte <= inner.start_byte
        and outer.end_byte >= inner.end_byte
    )


def _pair_contains(outer: _UnitPair, inner: _UnitPair) -> bool:
    present = False
    for outer_unit, inner_unit in (
        (outer.before, inner.before),
        (outer.after, inner.after),
    ):
        if inner_unit is None:
            continue
        present = True
        if outer_unit is None or not _unit_contains(outer_unit, inner_unit):
            return False
    return present


def _pair_overlaps(left: _UnitPair, right: _UnitPair) -> bool:
    for left_unit, right_unit in (
        (left.before, right.before),
        (left.after, right.after),
    ):
        if left_unit is None or right_unit is None:
            continue
        if (
            left_unit.start_byte < right_unit.end_byte
            and right_unit.start_byte < left_unit.end_byte
        ):
            return True
    return False


def _coalesce_overlapping_pairs(
    pairs: list[_UnitPair],
    seeds: set[int],
    dependencies: dict[int, set[int]],
) -> tuple[set[int], dict[int, set[int]]]:
    """Keep containing AST units and remap all seed/dependency relationships."""

    selected = set(seeds) | set(dependencies)
    representative = {index: index for index in selected}
    active = set(selected)

    while True:
        merged = False
        ordered = sorted(active, key=lambda item: (pairs[item].sort_key, item))
        for position, left_index in enumerate(ordered):
            for right_index in ordered[position + 1 :]:
                left = pairs[left_index]
                right = pairs[right_index]
                if not _pair_overlaps(left, right):
                    continue
                left_contains = _pair_contains(left, right)
                right_contains = _pair_contains(right, left)
                if not left_contains and not right_contains:
                    raise ExtractionError(
                        "ambiguous_overlapping_blocks",
                        "Selected source blocks overlap without a consistent containing "
                        "AST unit across revisions.",
                        left_kind=left.kind,
                        left_symbol=left.symbol,
                        right_kind=right.kind,
                        right_symbol=right.symbol,
                    )
                if left_contains and right_contains:
                    keep, remove = min(left_index, right_index), max(
                        left_index, right_index
                    )
                elif left_contains:
                    keep, remove = left_index, right_index
                else:
                    keep, remove = right_index, left_index
                representative[remove] = keep
                active.remove(remove)
                merged = True
                break
            if merged:
                break
        if not merged:
            break

    def resolve(index: int) -> int:
        trail: list[int] = []
        while representative[index] != index:
            trail.append(index)
            index = representative[index]
        for item in trail:
            representative[item] = index
        return index

    remapped_seeds = {resolve(index) for index in seeds}
    for index in remapped_seeds:
        pairs[index].patch_seeded = True

    remapped_dependencies: dict[int, set[int]] = defaultdict(set)
    for dependency, dependency_seeds in dependencies.items():
        target = resolve(dependency)
        for seed in dependency_seeds:
            source = resolve(seed)
            if target != source and target not in remapped_seeds:
                remapped_dependencies[target].add(source)
    return remapped_seeds, dict(remapped_dependencies)


def _non_overlapping_selection(
    pairs: list[_UnitPair], seeds: set[int]
) -> tuple[set[int], dict[int, set[int]]]:
    seeds, _ = _coalesce_overlapping_pairs(pairs, seeds, {})
    for _ in range(len(pairs) + 1):
        dependencies = _dependency_pairs(pairs, seeds)
        remapped_seeds, remapped_dependencies = _coalesce_overlapping_pairs(
            pairs, seeds, dependencies
        )
        if remapped_seeds == seeds:
            return remapped_seeds, remapped_dependencies
        seeds = remapped_seeds
    raise AssertionError("overlap coalescing did not reach a fixed point")


def _validate_pair_parse_safety(
    pairs: list[_UnitPair], indices: Iterable[int], *, dependency: bool
) -> None:
    for index in sorted(indices, key=lambda item: pairs[item].sort_key):
        pair = pairs[index]
        for side, unit in (("before", pair.before), ("after", pair.after)):
            if unit is None or not (unit.parse_errors or unit.missing_nodes):
                continue
            code = (
                "dependency_block_parse_error"
                if dependency
                else "changed_block_parse_error"
            )
            role = "dependency" if dependency else "patch-seeded"
            raise ExtractionError(
                code,
                f"Selected {role} structural block contains a parse error or "
                "missing node.",
                side=side,
                kind=unit.kind,
                symbol=unit.symbol,
                start_line=unit.start_line,
                end_line=unit.end_line,
                errors=unit.parse_errors,
                missing=unit.missing_nodes,
            )


def _validate_pair_change_semantics(
    pairs: list[_UnitPair], indices: Iterable[int]
) -> None:
    for index in sorted(indices, key=lambda item: pairs[item].sort_key):
        pair = pairs[index]
        before_code = pair.before.code if pair.before is not None else None
        after_code = pair.after.code if pair.after is not None else None
        changed = before_code != after_code
        if pair.patch_seeded and not changed:
            raise ExtractionError(
                "unchanged_patch_seeded_block",
                "Patch maps to a structurally identical block; movement or reorder "
                "cannot form a before/after source change.",
                kind=pair.kind,
                symbol=pair.symbol,
                before_start_line=(
                    pair.before.start_line if pair.before is not None else None
                ),
                after_start_line=(
                    pair.after.start_line if pair.after is not None else None
                ),
            )
        if changed and not pair.patch_seeded:
            raise ExtractionError(
                "unseeded_changed_block",
                "A selected dependency differs across revisions without a patch seed.",
                kind=pair.kind,
                symbol=pair.symbol,
            )


def _dependency_pairs(
    pairs: list[_UnitPair], seeds: set[int]
) -> dict[int, set[int]]:
    before_definitions: dict[str, set[int]] = defaultdict(set)
    after_definitions: dict[str, set[int]] = defaultdict(set)
    for index, pair in enumerate(pairs):
        if pair.before is not None:
            for name in pair.before.aliases:
                before_definitions[name].add(index)
        if pair.after is not None:
            for name in pair.after.aliases:
                after_definitions[name].add(index)

    dependencies: dict[int, set[int]] = defaultdict(set)

    def unique_definition(
        definitions: dict[str, set[int]],
        reference: str,
        *,
        kinds: frozenset[str],
    ) -> int | None:
        candidates = {
            index
            for index in definitions.get(reference, set())
            if pairs[index].kind in kinds
        }
        # A name alone cannot distinguish overloads, conditional duplicate
        # definitions, or unrelated declarations that share an alias.  Extra
        # context is optional, so ambiguity must result in no dependency rather
        # than an arbitrary or many-to-one expansion.
        return next(iter(candidates)) if len(candidates) == 1 else None

    def add_side(
        unit: _Unit,
        definitions: dict[str, set[int]],
        *,
        seed: int,
    ) -> None:
        call_names = {
            name
            for spelling in unit.dependency_calls
            for name in (spelling, spelling.rsplit("::", 1)[-1])
        }
        for spelling in unit.dependency_calls:
            dependency = unique_definition(
                definitions,
                spelling,
                kinds=_CALLABLE_DEPENDENCY_KINDS,
            )
            if (
                dependency is not None
                and dependency not in seeds
                and dependency != seed
                and not pairs[dependency].patch_seeded
            ):
                dependencies[dependency].add(seed)
        for reference in unit.references:
            if reference in call_names or reference.rsplit("::", 1)[-1] in call_names:
                continue
            dependency = unique_definition(
                definitions,
                reference,
                kinds=_NONCALL_DEPENDENCY_KINDS,
            )
            if (
                dependency is not None
                and dependency not in seeds
                and dependency != seed
                and not pairs[dependency].patch_seeded
            ):
                dependencies[dependency].add(seed)

    for seed in seeds:
        pair = pairs[seed]
        if pair.before is not None:
            add_side(pair.before, before_definitions, seed=seed)
        if pair.after is not None:
            add_side(pair.after, after_definitions, seed=seed)
    return dependencies


def _block_id(pair: _UnitPair) -> str:
    payload = {
        "kind": pair.kind,
        "symbol": pair.symbol,
        "before": None
        if pair.before is None
        else {
            "range": [pair.before.start_line, pair.before.end_line],
            "byte_range": [pair.before.start_byte, pair.before.end_byte],
            "sha256": hashlib.sha256(pair.before.code.encode("utf-8")).hexdigest(),
        },
        "after": None
        if pair.after is None
        else {
            "range": [pair.after.start_line, pair.after.end_line],
            "byte_range": [pair.after.start_byte, pair.after.end_byte],
            "sha256": hashlib.sha256(pair.after.code.encode("utf-8")).hexdigest(),
        },
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return f"block_{digest[:16]}"


def _source_range(unit: _Unit | None) -> LineRange | None:
    if unit is None:
        return None
    return LineRange(start_line=unit.start_line, end_line=unit.end_line)


def _pair_touches_hunk(pair: _UnitPair, hunk: _PatchHunk) -> bool:
    return any(
        unit is not None
        and any(unit.start_line <= line <= unit.end_line for line in lines)
        for unit, lines in (
            (pair.before, hunk.before_changed),
            (pair.after, hunk.after_changed),
        )
    )


def _smallest_pairs_for_hunk(
    before: _ParsedSide,
    after: _ParsedSide,
    before_map: Mapping[int, int],
    after_map: Mapping[int, int],
    hunk: _PatchHunk,
) -> set[int]:
    """Map bad lines to their narrowest available units without trusting them."""

    result: set[int] = set()
    for parsed, lines, pair_map in (
        (before, hunk.before_changed, before_map),
        (after, hunk.after_changed, after_map),
    ):
        for line in lines:
            unit = _smallest_unit_for_line(parsed, line)
            if unit is not None:
                pair_index = pair_map.get(id(unit))
                if pair_index is None:  # pragma: no cover - pairing invariant
                    raise AssertionError("A parsed unit was lost while pairing blocks.")
                result.add(pair_index)
    return result


def _pair_context_contains_hunk(pair: _UnitPair, hunk: _PatchHunk) -> bool:
    """Whether a rejected hunk changes a semantic wrapper of this pair.

    Translation units and header guards are deliberately not treated as
    dependencies.  Namespace/linkage wrappers, however, change the meaning and
    fully-qualified identity of every contained definition and must prevent a
    child function from being retained as an apparently independent group.
    """

    for unit, lines in (
        (pair.before, hunk.before_changed),
        (pair.after, hunk.after_changed),
    ):
        if unit is None or not lines:
            continue
        current = unit.node.parent
        while current is not None:
            if current.type in _SEMANTIC_CONTEXT_CONTAINERS:
                body = current.child_by_field_name("body")
                if body is None:
                    current = current.parent
                    continue
                # A sibling change inside the wrapper body is independent.  Only
                # wrapper-owned header/footer lines (namespace name, linkage
                # literal, braces) change the context of every child.  Line-level
                # patch coordinates make a shared header/body line deliberately
                # conservative.
                header_end_line = body.start_point.row + 1
                footer_start_line = body.end_point.row + 1
                if any(
                    line <= header_end_line or line >= footer_start_line
                    for line in lines
                ):
                    return True
            current = current.parent
    return False


def _pair_aliases(pair: _UnitPair) -> set[str]:
    aliases: set[str] = set()
    for unit in (pair.before, pair.after):
        if unit is not None:
            aliases.update(unit.aliases)
    return aliases


def _pair_references(pair: _UnitPair) -> set[str]:
    references: set[str] = set()
    for unit in (pair.before, pair.after):
        if unit is not None:
            references.update(unit.references)
    return references


def _pair_dependency_calls(pair: _UnitPair) -> set[str]:
    calls: set[str] = set()
    for unit in (pair.before, pair.after):
        if unit is not None:
            calls.update(unit.dependency_calls)
    return calls


def _seed_components(
    pairs: list[_UnitPair],
    seeds: set[int],
    dependencies: dict[int, set[int]],
    patch: _ParsedPatch,
) -> tuple[tuple[int, ...], ...]:
    """Connect seeds by hunk, uniquely resolved direct calls, and AST overlap."""

    parent = {seed: seed for seed in seeds}

    def find(seed: int) -> int:
        trail: list[int] = []
        while parent[seed] != seed:
            trail.append(seed)
            seed = parent[seed]
        for item in trail:
            parent[item] = seed
        return seed

    def connect(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return
        keep, remove = sorted(
            (left_root, right_root), key=lambda item: (pairs[item].sort_key, item)
        )
        parent[remove] = keep

    def connect_all(values: Iterable[int]) -> None:
        ordered = sorted(set(values), key=lambda item: (pairs[item].sort_key, item))
        for item in ordered[1:]:
            connect(ordered[0], item)

    for hunk in patch.hunks:
        connect_all(seed for seed in seeds if _pair_touches_hunk(pairs[seed], hunk))

    ordered_seeds = sorted(seeds, key=lambda item: (pairs[item].sort_key, item))
    callable_targets: dict[str, set[int]] = defaultdict(set)
    for index, pair in enumerate(pairs):
        if pair.kind not in _CALLABLE_DEPENDENCY_KINDS:
            continue
        for alias in _pair_aliases(pair):
            callable_targets[alias].add(index)
    for seed in ordered_seeds:
        for spelling in sorted(_pair_dependency_calls(pairs[seed])):
            targets = callable_targets.get(spelling, set())
            if len(targets) == 1:
                target = next(iter(targets))
                if target in seeds and target != seed:
                    connect(seed, target)

    noncall_targets: dict[str, set[int]] = defaultdict(set)
    for index, pair in enumerate(pairs):
        if pair.kind not in _NONCALL_DEPENDENCY_KINDS:
            continue
        for alias in _pair_aliases(pair):
            noncall_targets[alias].add(index)
    for seed in ordered_seeds:
        call_spellings = _pair_dependency_calls(pairs[seed])
        for reference in sorted(_pair_references(pairs[seed]) - call_spellings):
            targets = noncall_targets.get(reference, set())
            if len(targets) == 1:
                target = next(iter(targets))
                if target in seeds and target != seed:
                    connect(seed, target)

    # Before overlap coalescing, a containing type/preprocessor unit can be a
    # dependency of one seed and overlap a seed or dependency owned by another.
    # Those selections are not independent and must be validated as one
    # component; otherwise a failure in one half could leave a partial group.
    owners: dict[int, set[int]] = {seed: {seed} for seed in seeds}
    for dependency, dependency_seeds in dependencies.items():
        owners.setdefault(dependency, set()).update(dependency_seeds)
    selected = sorted(owners, key=lambda item: (pairs[item].sort_key, item))
    for position, left in enumerate(selected):
        for right in selected[position + 1 :]:
            if _pair_overlaps(pairs[left], pairs[right]):
                connect_all(owners[left] | owners[right])

    groups: dict[int, list[int]] = defaultdict(list)
    for seed in ordered_seeds:
        groups[find(seed)].append(seed)
    return tuple(
        tuple(sorted(group, key=lambda item: (pairs[item].sort_key, item)))
        for group in sorted(
            groups.values(),
            key=lambda group: min((pairs[item].sort_key, item) for item in group),
        )
    )


def _source_block(
    pair: _UnitPair,
    *,
    block_id: str,
    dependency_of: tuple[str, ...] = (),
) -> SourceBlock:
    try:
        return SourceBlock(
            block_id=block_id,
            kind=pair.kind,
            symbol=pair.symbol,
            patch_seeded=pair.patch_seeded,
            dependency_of=dependency_of,
            before_code=pair.before.code if pair.before is not None else None,
            after_code=pair.after.code if pair.after is not None else None,
            before_range=_source_range(pair.before),
            after_range=_source_range(pair.after),
        )
    except SourceSchemaError as exc:
        raise ExtractionError(
            "invalid_extracted_block",
            "Extracted source block violates the preparation schema.",
            block_id=block_id,
            kind=pair.kind,
            symbol=pair.symbol,
            schema_error=str(exc),
        ) from exc


def _block_sort_key(block: SourceBlock) -> tuple[int, int, str, str]:
    ranges = [
        line_range
        for line_range in (block.before_range, block.after_range)
        if line_range is not None
    ]
    return (
        min(item.start_line for item in ranges),
        min(item.end_line for item in ranges),
        block.kind.value,
        block.symbol or "",
    )


def _validate_group_blocks_renderable(blocks: Iterable[SourceBlock]) -> None:
    """Fail closed when line-addressed output cannot represent AST slices.

    AST nodes can be byte-disjoint while sharing one physical source line.  The
    downstream annotation contract maps code by inclusive line ranges, so such
    selections cannot be rendered without losing provenance.  Detect them at
    extraction time, where isolated mode can quarantine the owning component.
    """

    materialized = tuple(blocks)
    block_ids = [block.block_id for block in materialized]
    if len(block_ids) != len(set(block_ids)):
        raise ExtractionError(
            "duplicate_source_block_id",
            "Selected source blocks do not have unique structural identities.",
            block_ids=tuple(block_ids),
        )
    for side in ("before", "after"):
        range_field = "before_range" if side == "before" else "after_range"
        ordered = sorted(
            (
                (getattr(block, range_field), block.block_id)
                for block in materialized
                if getattr(block, range_field) is not None
            ),
            key=lambda item: (item[0].start_line, item[0].end_line, item[1]),
        )
        previous: tuple[LineRange, str] | None = None
        for line_range, block_id in ordered:
            if previous is not None and line_range.start_line <= previous[0].end_line:
                raise ExtractionError(
                    "overlapping_render_ranges",
                    "Selected AST blocks overlap in the line-addressed annotation view.",
                    side=side,
                    previous_block_id=previous[1],
                    previous_range=(
                        previous[0].start_line,
                        previous[0].end_line,
                    ),
                    block_id=block_id,
                    line_range=(line_range.start_line, line_range.end_line),
                )
            previous = (line_range, block_id)


def _patch_subset(hunks: Iterable[_PatchHunk]) -> _ParsedPatch:
    selected = tuple(sorted(hunks, key=lambda item: item.index))
    return _ParsedPatch(
        hunks=selected,
        before_changed=tuple(
            dict.fromkeys(line for hunk in selected for line in hunk.before_changed)
        ),
        after_changed=tuple(
            dict.fromkeys(line for hunk in selected for line in hunk.after_changed)
        ),
    )


def _isolation_issue(
    exc: ExtractionError,
    *,
    scope: Literal["hunk", "component"],
    hunks: Iterable[_PatchHunk],
) -> CandidateIsolationIssue:
    selected = tuple(sorted(hunks, key=lambda item: item.index))
    if not selected:
        raise AssertionError("An isolated extraction issue must identify a hunk.")
    return CandidateIsolationIssue(
        code=exc.code,
        message=str(exc),
        scope=scope,
        hunk_indices=tuple(item.index for item in selected),
        before_changed_lines=tuple(
            sorted({line for item in selected for line in item.before_changed})
        ),
        after_changed_lines=tuple(
            sorted({line for item in selected for line in item.after_changed})
        ),
        cause_context=dict(exc.context),
    )


def _pairs_symbol_connected(left: _UnitPair, right: _UnitPair) -> bool:
    return bool(
        _pair_references(left).intersection(_pair_aliases(right))
        or _pair_references(right).intersection(_pair_aliases(left))
    )


def _pair_direct_calls(pair: _UnitPair) -> set[str]:
    calls: set[str] = set()
    for unit in (pair.before, pair.after):
        if unit is not None:
            calls.update(unit.direct_calls)
    return calls


def _eligible_nonvul_pair_indices(
    pairs: list[_UnitPair], *, reserved_indices: set[int]
) -> tuple[int, ...]:
    """Return unchanged function indices disconnected from patch-related pairs.

    Exact source equality alone is not enough evidence for a non-vulnerability
    candidate.  An unchanged caller of a changed helper, for example, still
    participates in the vulnerable execution path.  Keep this deliberately
    one-hop and symmetric: references in either direction between a candidate
    and any reserved pair disqualify the candidate without expanding the vul
    group itself.
    """

    eligible: list[int] = []
    for index, pair in enumerate(pairs):
        if pair.kind not in {"function", "method"}:
            continue
        if pair.before is None or pair.after is None:
            continue
        if pair.before.code != pair.after.code:
            continue
        if any(
            unit.parse_errors or unit.missing_nodes
            for unit in (pair.before, pair.after)
        ):
            continue
        if any(
            _pair_overlaps(pair, pairs[selected])
            or _pairs_symbol_connected(pair, pairs[selected])
            for selected in reserved_indices
        ):
            continue
        eligible.append(index)
    return tuple(eligible)


def _nonvul_inventory(
    pairs: list[_UnitPair], *, reserved_indices: set[int]
) -> tuple[SourceBlock, ...]:
    eligible = _eligible_nonvul_pair_indices(
        pairs,
        reserved_indices=reserved_indices,
    )
    blocks = [
        _source_block(pairs[index], block_id=_block_id(pairs[index]))
        for index in eligible
    ]
    return tuple(sorted(blocks, key=_block_sort_key))


def _nonvul_call_edges(
    pairs: list[_UnitPair], *, reserved_indices: set[int]
) -> tuple[SourceCallEdge, ...]:
    """Resolve direct calls only when one same-file callee is unambiguous."""

    eligible = _eligible_nonvul_pair_indices(
        pairs,
        reserved_indices=reserved_indices,
    )
    alias_targets: dict[str, set[int]] = defaultdict(set)
    for index in eligible:
        for alias in _pair_aliases(pairs[index]):
            alias_targets[alias].add(index)
            alias_targets[alias.rsplit("::", 1)[-1]].add(index)

    edges: set[SourceCallEdge] = set()
    for caller_index in eligible:
        caller = pairs[caller_index]
        if caller.symbol is None:
            continue
        for spelling in sorted(_pair_direct_calls(caller)):
            candidates = set(alias_targets.get(spelling, ()))
            candidates.discard(caller_index)
            if len(candidates) != 1:
                continue
            callee_index = next(iter(candidates))
            callee = pairs[callee_index]
            if callee.symbol is None:
                continue
            edges.add(
                SourceCallEdge(
                    caller_block_id=_block_id(caller),
                    caller_symbol=caller.symbol,
                    callee_block_id=_block_id(callee),
                    callee_symbol=callee.symbol,
                    call_spelling=spelling,
                )
            )
    return tuple(sorted(edges))


def _nonvul_direct_calls(
    pairs: list[_UnitPair], *, reserved_indices: set[int]
) -> tuple[SourceDirectCalls, ...]:
    """Expose every eligible block's AST direct-call spellings verbatim."""

    eligible = _eligible_nonvul_pair_indices(
        pairs,
        reserved_indices=reserved_indices,
    )
    result = [
        SourceDirectCalls(
            caller_block_id=_block_id(pairs[index]),
            caller_symbol=pairs[index].symbol,
            direct_call_spellings=tuple(sorted(_pair_direct_calls(pairs[index]))),
        )
        for index in eligible
    ]
    return tuple(sorted(result, key=lambda item: item.caller_block_id))


def extract_candidate_inventory(
    *,
    before_source: str,
    after_source: str,
    language: str,
    patch: str,
    max_code_bytes: int = 8 * 1024 * 1024,
) -> CandidateInventory:
    """Extract grouped vul context and conservative same-file non-vul functions.

    ``language`` accepts ``c``/``cpp`` (plus display aliases ``C``/``C++``).  A
    caller handling a header may pass ``auto`` or ``header``; if both grammars parse
    successfully, the function fails with ``ambiguous_header_language`` instead of
    silently choosing a grammar.
    """

    if type(max_code_bytes) is not int or max_code_bytes < 1:
        raise ValueError("max_code_bytes must be a positive integer")
    parsed_patch = _parse_unified_patch(patch)
    _validate_patch_against_sources(parsed_patch, before_source, after_source)
    before, after = _parse_both_sides(
        before_source,
        after_source,
        language,
        max_code_bytes=max_code_bytes,
    )
    if before.language != after.language:  # pragma: no cover - construction invariant
        raise AssertionError("before and after source used different parsers")
    parsed_patch = _semantic_patch(
        parsed_patch,
        before_semantic_lines=before.semantic_lines,
        after_semantic_lines=after.semantic_lines,
    )
    if not parsed_patch.hunks:
        raise ExtractionError(
            "no_semantic_changed_line",
            "Patch changes only whitespace or comments and cannot seed source code.",
        )

    before_touched = _touched_units(
        before, parsed_patch.before_changed, side="before"
    )
    after_touched = _touched_units(after, parsed_patch.after_changed, side="after")
    if not before_touched and not after_touched:
        raise ExtractionError(
            "no_candidate_block", "Patch did not seed any supported structural source block."
        )

    pairs, before_map, after_map = _pair_units(before.units, after.units)
    seeds = _seed_pairs(
        pairs, before_map, after_map, before_touched, after_touched
    )
    _validate_pair_parse_safety(pairs, seeds, dependency=False)
    seeds, dependencies = _non_overlapping_selection(pairs, seeds)
    _validate_pair_parse_safety(pairs, seeds, dependency=False)
    _validate_pair_parse_safety(pairs, dependencies, dependency=True)
    included = seeds | set(dependencies)
    if not included:
        raise ExtractionError(
            "no_candidate_block", "No structural source block survived extraction."
        )
    _validate_pair_change_semantics(pairs, included)

    ids = {index: _block_id(pairs[index]) for index in included}
    components = _seed_components(pairs, seeds, dependencies, parsed_patch)
    seed_to_component = {
        seed: component_index
        for component_index, component in enumerate(components)
        for seed in component
    }
    group_before_lines: list[set[int]] = [set() for _ in components]
    group_after_lines: list[set[int]] = [set() for _ in components]
    for hunk in parsed_patch.hunks:
        touched = {
            seed_to_component[seed]
            for seed in seeds
            if _pair_touches_hunk(pairs[seed], hunk)
        }
        if len(touched) != 1:
            raise ExtractionError(
                "unmapped_changed_hunk",
                "A patch hunk did not map to exactly one vulnerability group.",
                hunk_index=hunk.index,
                group_count=len(touched),
            )
        component_index = next(iter(touched))
        group_before_lines[component_index].update(hunk.before_changed)
        group_after_lines[component_index].update(hunk.after_changed)

    vulnerability_groups: list[VulnerabilityGroup] = []
    for component_index, component in enumerate(components):
        component_set = set(component)
        dependency_indices = {
            dependency
            for dependency, dependency_seeds in dependencies.items()
            if component_set.intersection(dependency_seeds)
        }
        group_blocks: list[SourceBlock] = []
        for index in sorted(
            component_set | dependency_indices,
            key=lambda item: (pairs[item].sort_key, item),
        ):
            dependency_of = tuple(
                ids[seed]
                for seed in sorted(
                    dependencies.get(index, set()).intersection(component_set),
                    key=lambda item: (pairs[item].sort_key, item),
                )
            )
            group_blocks.append(
                _source_block(
                    pairs[index],
                    block_id=ids[index],
                    dependency_of=dependency_of,
                )
            )
        _validate_group_blocks_renderable(group_blocks)
        vulnerability_groups.append(
            VulnerabilityGroup(
                blocks=tuple(group_blocks),
                before_changed_lines=tuple(sorted(group_before_lines[component_index])),
                after_changed_lines=tuple(sorted(group_after_lines[component_index])),
            )
        )

    compatibility = tuple(
        token
        for token in _WINDOWS_SIGNATURE_MACROS
        if token
        in set(before.compatibility_tokens).union(after.compatibility_tokens)
    )
    return CandidateInventory(
        language=before.language,
        vulnerability_groups=tuple(vulnerability_groups),
        nonvul_blocks=_nonvul_inventory(
            pairs,
            reserved_indices=included,
        ),
        parser_compatibility=compatibility,
        nonvul_call_edges=_nonvul_call_edges(
            pairs,
            reserved_indices=included,
        ),
        nonvul_direct_calls=_nonvul_direct_calls(
            pairs,
            reserved_indices=included,
        ),
    )


def extract_candidate_inventory_isolated(
    *,
    before_source: str,
    after_source: str,
    language: str,
    patch: str,
    max_code_bytes: int = 8 * 1024 * 1024,
) -> CandidateInventoryOutcome:
    """Keep only independently valid hunk components and report every omission.

    Patch/source validation, decoding, parser selection, and whole-file parsing
    remain fail-closed.  Isolation starts only after those global invariants are
    established.  A hunk is accepted only when all of its semantic changed lines
    map cleanly on both source sides; downstream validation is then performed per
    connected seed/dependency/overlap component.
    """

    if type(max_code_bytes) is not int or max_code_bytes < 1:
        raise ValueError("max_code_bytes must be a positive integer")
    full_patch = _parse_unified_patch(patch)
    _validate_patch_against_sources(full_patch, before_source, after_source)
    before, after = _parse_both_sides(
        before_source,
        after_source,
        language,
        max_code_bytes=max_code_bytes,
    )
    if before.language != after.language:  # pragma: no cover - construction invariant
        raise AssertionError("before and after source used different parsers")
    semantic_patch = _semantic_patch(
        full_patch,
        before_semantic_lines=before.semantic_lines,
        after_semantic_lines=after.semantic_lines,
    )
    if not semantic_patch.hunks:
        raise ExtractionError(
            "no_semantic_changed_line",
            "Patch changes only whitespace or comments and cannot seed source code.",
        )

    pairs, before_map, after_map = _pair_units(before.units, after.units)
    issues: list[CandidateIsolationIssue] = []
    accepted_hunks: list[_PatchHunk] = []
    rejected_hunks: dict[int, _PatchHunk] = {}
    hunk_seeds: dict[int, set[int]] = {}

    for hunk in semantic_patch.hunks:
        try:
            before_touched = _touched_units(
                before, hunk.before_changed, side="before"
            )
            after_touched = _touched_units(
                after, hunk.after_changed, side="after"
            )
            seeds = _seed_pair_indices(
                before_map,
                after_map,
                before_touched,
                after_touched,
            )
            _validate_pair_parse_safety(pairs, seeds, dependency=False)
        except ExtractionError as exc:
            rejected_hunks[hunk.index] = hunk
            issues.append(_isolation_issue(exc, scope="hunk", hunks=(hunk,)))
            continue
        accepted_hunks.append(hunk)
        hunk_seeds[hunk.index] = seeds

    all_seeds = {
        seed for seeds_for_hunk in hunk_seeds.values() for seed in seeds_for_hunk
    }
    for seed in all_seeds:
        pairs[seed].patch_seeded = True

    rejected_pairs: dict[int, set[int]] = {}
    for hunk_index, hunk in rejected_hunks.items():
        narrowest = _smallest_pairs_for_hunk(
            before,
            after,
            before_map,
            after_map,
            hunk,
        )
        wrapper_children = {
            index
            for index, pair in enumerate(pairs)
            if _pair_context_contains_hunk(pair, hunk)
        }
        rejected_pairs[hunk_index] = narrowest | wrapper_children
    rejected_dependencies: dict[int, set[int]] = {
        hunk_index: set(_dependency_pairs(pairs, pair_indices))
        for hunk_index, pair_indices in rejected_pairs.items()
        if pair_indices
    }

    raw_dependencies = _dependency_pairs(pairs, all_seeds) if all_seeds else {}
    reserved_indices = set(all_seeds) | set(raw_dependencies)
    for values in rejected_pairs.values():
        reserved_indices.update(values)
    for values in rejected_dependencies.values():
        reserved_indices.update(values)

    component_results: list[_AcceptedComponent] = []
    accepted_patch = _patch_subset(accepted_hunks)
    if all_seeds:
        raw_components = _seed_components(
            pairs,
            all_seeds,
            raw_dependencies,
            accepted_patch,
        )
        for raw_component in raw_components:
            raw_component_set = set(raw_component)
            component_hunks = tuple(
                hunk
                for hunk in accepted_hunks
                if raw_component_set.intersection(hunk_seeds[hunk.index])
            )
            if not component_hunks:  # pragma: no cover - defensive invariant
                raise AssertionError("A seed component has no owning patch hunk.")
            try:
                seeds, dependencies = _non_overlapping_selection(
                    pairs, raw_component_set
                )
                reserved_indices.update(seeds)
                reserved_indices.update(dependencies)
                _validate_pair_parse_safety(pairs, seeds, dependency=False)
                _validate_pair_parse_safety(
                    pairs, dependencies, dependency=True
                )
                included = seeds | set(dependencies)
                if not included:
                    raise ExtractionError(
                        "no_candidate_block",
                        "No structural source block survived component extraction.",
                    )

                conflicting_hunks: list[int] = []
                for hunk_index, bad_indices in rejected_pairs.items():
                    bad_dependencies = rejected_dependencies.get(hunk_index, set())
                    conflict = bool(included.intersection(bad_indices))
                    if not conflict:
                        conflict = any(
                            _pair_overlaps(pairs[selected], pairs[bad])
                            or _pairs_symbol_connected(
                                pairs[selected], pairs[bad]
                            )
                            for selected in included
                            for bad in bad_indices
                        )
                    if not conflict and bad_dependencies:
                        conflict = bool(
                            set(dependencies).intersection(bad_dependencies)
                        )
                    if conflict:
                        conflicting_hunks.append(hunk_index)
                if conflicting_hunks:
                    raise ExtractionError(
                        "component_intersects_rejected_hunk",
                        "A valid-looking component overlaps or depends on a rejected "
                        "patch hunk and cannot be retained partially.",
                        rejected_hunk_indices=tuple(sorted(conflicting_hunks)),
                    )

                for hunk in component_hunks:
                    touched = {
                        seed
                        for seed in seeds
                        if _pair_touches_hunk(pairs[seed], hunk)
                    }
                    if not touched:
                        raise ExtractionError(
                            "unmapped_changed_hunk",
                            "A component hunk was lost during overlap coalescing.",
                            hunk_index=hunk.index,
                        )
                _validate_pair_change_semantics(pairs, included)
                reserved_indices.update(included)

                ids = {index: _block_id(pairs[index]) for index in included}
                blocks: list[SourceBlock] = []
                for index in sorted(
                    included,
                    key=lambda item: (pairs[item].sort_key, item),
                ):
                    dependency_of = tuple(
                        ids[seed]
                        for seed in sorted(
                            dependencies.get(index, set()).intersection(seeds),
                            key=lambda item: (pairs[item].sort_key, item),
                        )
                    )
                    blocks.append(
                        _source_block(
                            pairs[index],
                            block_id=ids[index],
                            dependency_of=dependency_of,
                        )
                    )
                _validate_group_blocks_renderable(blocks)
                group = VulnerabilityGroup(
                    blocks=tuple(blocks),
                    before_changed_lines=tuple(
                        sorted(
                            {
                                line
                                for hunk in component_hunks
                                for line in hunk.before_changed
                            }
                        )
                    ),
                    after_changed_lines=tuple(
                        sorted(
                            {
                                line
                                for hunk in component_hunks
                                for line in hunk.after_changed
                            }
                        )
                    ),
                )
            except ExtractionError as exc:
                issues.append(
                    _isolation_issue(
                        exc,
                        scope="component",
                        hunks=component_hunks,
                    )
                )
                continue
            component_results.append(
                _AcceptedComponent(
                    group=group,
                    included_indices=frozenset(included),
                    seed_indices=frozenset(seeds),
                    hunks=component_hunks,
                )
            )

    # Defensive closure check.  Independent groups may intentionally reuse the
    # same unchanged helper as optional context.  Only a patch seed shared with
    # or overlapped by another group's selection makes their changed boundaries
    # ambiguous and requires both groups to be quarantined.
    conflicting_components: set[int] = set()
    for left_index, left in enumerate(component_results):
        for right_index in range(left_index + 1, len(component_results)):
            right = component_results[right_index]
            seed_selection_conflict = bool(
                left.seed_indices.intersection(right.included_indices)
                or right.seed_indices.intersection(left.included_indices)
            )
            seed_overlap_conflict = any(
                _pair_overlaps(pairs[left_pair], pairs[right_pair])
                for left_pair in left.seed_indices
                for right_pair in right.included_indices
            ) or any(
                _pair_overlaps(pairs[right_pair], pairs[left_pair])
                for right_pair in right.seed_indices
                for left_pair in left.included_indices
            )
            if seed_selection_conflict or seed_overlap_conflict:
                conflicting_components.update((left_index, right_index))
    if conflicting_components:
        for component_index in sorted(conflicting_components):
            result = component_results[component_index]
            exc = ExtractionError(
                "ambiguous_component_boundary",
                "Independent extraction components overlap after dependency closure.",
            )
            issues.append(
                _isolation_issue(exc, scope="component", hunks=result.hunks)
            )
        component_results = [
            result
            for index, result in enumerate(component_results)
            if index not in conflicting_components
        ]

    successful_hunks = {
        hunk.index for result in component_results for hunk in result.hunks
    }
    issue_hunks = {
        hunk_index for issue in issues for hunk_index in issue.hunk_indices
    }
    semantic_hunks = {hunk.index for hunk in semantic_patch.hunks}
    if successful_hunks.intersection(issue_hunks):  # pragma: no cover - invariant
        raise AssertionError("A semantic hunk was both retained and quarantined.")
    if successful_hunks | issue_hunks != semantic_hunks:  # pragma: no cover
        raise AssertionError("A semantic hunk was neither retained nor quarantined.")

    compatibility = tuple(
        token
        for token in _WINDOWS_SIGNATURE_MACROS
        if token
        in set(before.compatibility_tokens).union(after.compatibility_tokens)
    )
    inventory = CandidateInventory(
        language=before.language,
        vulnerability_groups=tuple(result.group for result in component_results),
        nonvul_blocks=_nonvul_inventory(
            pairs,
            reserved_indices=reserved_indices,
        ),
        parser_compatibility=compatibility,
        nonvul_call_edges=_nonvul_call_edges(
            pairs,
            reserved_indices=reserved_indices,
        ),
        nonvul_direct_calls=_nonvul_direct_calls(
            pairs,
            reserved_indices=reserved_indices,
        ),
    )
    return CandidateInventoryOutcome(
        inventory=inventory,
        issues=tuple(
            sorted(
                issues,
                key=lambda item: (
                    item.hunk_indices,
                    item.scope,
                    item.code,
                    item.message,
                ),
            )
        ),
    )


__all__ = [
    "CandidateInventory",
    "CandidateInventoryOutcome",
    "CandidateIsolationIssue",
    "SourceCallEdge",
    "SourceDirectCalls",
    "VulnerabilityGroup",
    "extract_candidate_inventory",
    "extract_candidate_inventory_isolated",
]
