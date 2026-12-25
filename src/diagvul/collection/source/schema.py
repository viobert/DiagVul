"""Source blocks and rendered line origins shared by candidate construction."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
import re
from typing import Any, Mapping


_BLOCK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


class SourceSchemaError(ValueError):
    """Raised when source blocks or line origins violate their contract."""


class SourceBlockKind(str, Enum):
    FUNCTION = "function"
    METHOD = "method"
    TYPE = "type"
    GLOBAL = "global"
    MACRO = "macro"
    PREPROCESSOR = "preprocessor"


def _require_mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SourceSchemaError(f"`{field}` must be a JSON object.")
    return value


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], field: str
) -> None:
    missing = sorted(expected - set(value))
    extra = sorted(set(value) - expected)
    if missing or extra:
        raise SourceSchemaError(
            f"`{field}` has an invalid shape; missing={missing}, extra={extra}."
        )


def _record_mapping(
    value: Any, record_type: type[Any], field: str
) -> Mapping[str, Any]:
    raw = _require_mapping(value, field)
    _require_exact_keys(raw, {item.name for item in fields(record_type)}, field)
    return raw


def _json_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _json_value(getattr(value, item.name))
            for item in fields(value)
        }
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    return value


def _record_dict(value: Any) -> dict[str, Any]:
    result = _json_value(value)
    if not isinstance(result, dict):  # pragma: no cover - internal invariant
        raise AssertionError("Expected a dataclass record.")
    return result


def _require_text(value: Any, field: str, *, maximum: int | None = None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SourceSchemaError(f"`{field}` must be a non-empty string.")
    if "\x00" in value:
        raise SourceSchemaError(f"`{field}` must not contain NUL bytes.")
    if maximum is not None and len(value) > maximum:
        raise SourceSchemaError(
            f"`{field}` exceeds the {maximum}-character limit."
        )
    return value


def _require_id(value: Any, field: str) -> str:
    text = _require_text(value, field)
    if not _BLOCK_ID.fullmatch(text):
        raise SourceSchemaError(f"Invalid `{field}`: {value!r}.")
    return text


def _enum_value(value: Any, enum_type: type[Enum], field: str) -> Enum:
    try:
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        allowed = [item.value for item in enum_type]
        raise SourceSchemaError(
            f"Unsupported `{field}` {value!r}; expected one of {allowed}."
        ) from exc


def _tuple(value: Any, field: str) -> tuple[Any, ...]:
    if not isinstance(value, (list, tuple)):
        raise SourceSchemaError(f"`{field}` must be an array.")
    return tuple(value)


@dataclass(frozen=True, slots=True)
class LineRange:
    """Inclusive, 1-based original-file line range."""

    start_line: int
    end_line: int

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if type(self.start_line) is not int or self.start_line < 1:
            raise SourceSchemaError("`start_line` must be a positive integer.")
        if type(self.end_line) is not int or self.end_line < self.start_line:
            raise SourceSchemaError("`end_line` must be >= `start_line`.")

    def to_dict(self) -> dict[str, int]:
        self.validate()
        return _record_dict(self)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> LineRange:
        raw = _record_mapping(value, cls, "line_range")
        return cls(start_line=raw["start_line"], end_line=raw["end_line"])


@dataclass(frozen=True, slots=True)
class SourceBlock:
    """One exact AST-backed source unit, optionally paired across revisions."""

    block_id: str
    kind: SourceBlockKind
    symbol: str | None
    patch_seeded: bool
    dependency_of: tuple[str, ...]
    before_code: str | None
    after_code: str | None
    before_range: LineRange | None
    after_range: LineRange | None

    def __post_init__(self) -> None:
        if isinstance(self.kind, str):
            object.__setattr__(
                self,
                "kind",
                _enum_value(self.kind, SourceBlockKind, "block.kind"),
            )
        if isinstance(self.dependency_of, list):
            object.__setattr__(self, "dependency_of", tuple(self.dependency_of))
        self.validate()

    def validate(self) -> None:
        _require_id(self.block_id, "block.block_id")
        if not isinstance(self.kind, SourceBlockKind):
            raise SourceSchemaError("`block.kind` must be SourceBlockKind.")
        if self.symbol is not None:
            _require_text(self.symbol, "block.symbol", maximum=512)
        if type(self.patch_seeded) is not bool:
            raise SourceSchemaError("`block.patch_seeded` must be boolean.")
        if not isinstance(self.dependency_of, tuple):
            raise SourceSchemaError("`block.dependency_of` must be an array.")
        for item in self.dependency_of:
            _require_id(item, "block.dependency_of[]")
        if len(set(self.dependency_of)) != len(self.dependency_of):
            raise SourceSchemaError("`block.dependency_of` contains duplicates.")
        if self.block_id in self.dependency_of:
            raise SourceSchemaError("A source block cannot depend on itself.")

        for side, code, line_range in (
            ("before", self.before_code, self.before_range),
            ("after", self.after_code, self.after_range),
        ):
            if (code is None) != (line_range is None):
                raise SourceSchemaError(
                    f"`block.{side}_code` and `{side}_range` must be present together."
                )
            if code is None:
                continue
            _require_text(code, f"block.{side}_code")
            if not isinstance(line_range, LineRange):
                raise SourceSchemaError(
                    f"`block.{side}_range` must be LineRange or null."
                )
            line_range.validate()
            if len(code.splitlines()) != line_range.end_line - line_range.start_line + 1:
                raise SourceSchemaError(
                    f"`block.{side}_code` line count does not match `{side}_range`."
                )
        if self.before_code is None and self.after_code is None:
            raise SourceSchemaError("A source block must exist on at least one side.")
        changed = self.before_code != self.after_code
        if self.patch_seeded and not changed:
            raise SourceSchemaError("A patch-seeded block must differ across revisions.")
        if changed and not self.patch_seeded:
            raise SourceSchemaError(
                "A changed source block must be marked `patch_seeded`."
            )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return _record_dict(self)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> SourceBlock:
        raw = _record_mapping(value, cls, "source_block")
        before_range = raw["before_range"]
        after_range = raw["after_range"]
        return cls(
            block_id=raw["block_id"],
            kind=raw["kind"],
            symbol=raw["symbol"],
            patch_seeded=raw["patch_seeded"],
            dependency_of=_tuple(raw["dependency_of"], "block.dependency_of"),
            before_code=raw["before_code"],
            after_code=raw["after_code"],
            before_range=(
                None if before_range is None else LineRange.from_mapping(before_range)
            ),
            after_range=(
                None if after_range is None else LineRange.from_mapping(after_range)
            ),
        )


@dataclass(frozen=True, slots=True)
class RenderedLineOrigin:
    """Mapping for every rendered line, including explicit separators."""

    rendered_line: int
    block_id: str | None
    original_line: int | None
    separator: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if type(self.rendered_line) is not int or self.rendered_line < 1:
            raise SourceSchemaError("`rendered_line` must be a positive integer.")
        if type(self.separator) is not bool:
            raise SourceSchemaError("`separator` must be boolean.")
        if self.separator:
            if self.block_id is not None or self.original_line is not None:
                raise SourceSchemaError(
                    "A separator line cannot claim an original source location."
                )
            return
        _require_id(self.block_id, "line_origin.block_id")
        if type(self.original_line) is not int or self.original_line < 1:
            raise SourceSchemaError(
                "`original_line` must be positive for a source line."
            )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return _record_dict(self)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> RenderedLineOrigin:
        raw = _record_mapping(value, cls, "line_origin")
        return cls(
            rendered_line=raw["rendered_line"],
            block_id=raw["block_id"],
            original_line=raw["original_line"],
            separator=raw["separator"],
        )
