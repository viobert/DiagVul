from __future__ import annotations

import pytest

from diagvul.collection.source.schema import (
    LineRange,
    RenderedLineOrigin,
    SourceSchemaError,
    SourceBlock,
    SourceBlockKind,
)


def _changed_block() -> SourceBlock:
    return SourceBlock(
        block_id="block-0001",
        kind=SourceBlockKind.FUNCTION,
        symbol="read_value",
        patch_seeded=True,
        dependency_of=(),
        before_code="int read_value() {\n    return *ptr;\n}",
        after_code="int read_value() {\n    return ptr ? *ptr : -1;\n}",
        before_range=LineRange(10, 12),
        after_range=LineRange(11, 13),
    )


def test_source_block_requires_exact_paired_source_and_ranges() -> None:
    with pytest.raises(SourceSchemaError, match="present together"):
        SourceBlock(
            block_id="block-0001",
            kind="function",
            symbol=None,
            patch_seeded=True,
            dependency_of=(),
            before_code="int f(void);",
            after_code="int f(int x);",
            before_range=None,
            after_range=LineRange(2, 2),
        )

    raw = _changed_block().to_dict()
    raw["unexpected"] = True
    with pytest.raises(SourceSchemaError, match="invalid shape"):
        SourceBlock.from_mapping(raw)


def test_source_block_round_trip_preserves_paired_code_and_ranges() -> None:
    block = _changed_block()
    assert SourceBlock.from_mapping(block.to_dict()) == block


def test_line_origins_preserve_source_locations_and_separator_identity() -> None:
    for origin in (RenderedLineOrigin(1, "block-0001", 10),
                   RenderedLineOrigin(2, None, None, separator=True)):
        assert RenderedLineOrigin.from_mapping(origin.to_dict()) == origin
    with pytest.raises(SourceSchemaError, match="cannot claim an original source"):
        RenderedLineOrigin(2, "block-0001", 11, separator=True)
