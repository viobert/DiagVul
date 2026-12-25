"""Pinned tokenization and verbatim source rendering for candidate construction."""
from __future__ import annotations
from typing import Any, Sequence
from .extract import ExtractionError
from .schema import RenderedLineOrigin, SourceBlock

GPT2_TOKENIZER_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"

def build_tokenizer(tokenizer_name: str) -> Any:
    """Load the pinned GPT-2 tokenizer strictly from the local HF cache."""

    if tokenizer_name != "gpt2":
        raise ValueError("candidate construction only supports the GPT-2 tokenizer.")
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name,
            revision=GPT2_TOKENIZER_REVISION,
            use_fast=True,
            local_files_only=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "Pinned GPT-2 tokenizer is unavailable in the local HF cache; "
            f"cache revision {GPT2_TOKENIZER_REVISION} before running candidate construction."
        ) from exc
    if hasattr(tokenizer, "model_max_length"):
        tokenizer.model_max_length = max(
            int(getattr(tokenizer, "model_max_length", 0) or 0), 10**12
        )
    return tokenizer

def _render_side(
    blocks: Sequence[SourceBlock], *, side: str
) -> tuple[str, tuple[RenderedLineOrigin, ...]]:
    code_field = "before_code" if side == "before" else "after_code"
    range_field = "before_range" if side == "before" else "after_range"
    rendered = ""
    origins: list[RenderedLineOrigin] = []
    rendered_line = 1
    previous_end_line: int | None = None
    ordered_blocks = sorted(
        (block for block in blocks if getattr(block, code_field) is not None),
        key=lambda block: (
            getattr(block, range_field).start_line,
            getattr(block, range_field).end_line,
            block.block_id,
        ),
    )
    for block in ordered_blocks:
        code = getattr(block, code_field)
        line_range = getattr(block, range_field)
        if code is None:  # pragma: no cover - filtered above
            raise AssertionError("Rendered block unexpectedly lacks source code.")
        if line_range is None:
            raise ValueError(f"Block {block.block_id} lacks its {side} line range.")
        lines = code.splitlines()
        if not lines:
            raise ExtractionError(
                "empty_source_block", "An extracted block contains no source line."
            )
        if rendered:
            if previous_end_line is None or line_range.start_line <= previous_end_line:
                raise ValueError(f"Rendered {side} blocks overlap or are out of order.")
            if line_range.start_line == previous_end_line + 1:
                if not rendered.endswith(("\n", "\r")):
                    rendered += "\n"
            else:
                # Preserve every AST slice byte-for-byte and represent any omitted
                # source span with exactly one explicit blank separator line.
                rendered += "\n" if rendered.endswith(("\n", "\r")) else "\n\n"
                origins.append(
                    RenderedLineOrigin(
                        rendered_line=rendered_line,
                        block_id=None,
                        original_line=None,
                        separator=True,
                    )
                )
                rendered_line += 1
        rendered += code
        for offset in range(len(lines)):
            origins.append(
                RenderedLineOrigin(
                    rendered_line=rendered_line,
                    block_id=block.block_id,
                    original_line=line_range.start_line + offset,
                )
            )
            rendered_line += 1
        previous_end_line = line_range.end_line
    return rendered, tuple(origins)
