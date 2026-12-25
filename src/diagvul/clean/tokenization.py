from __future__ import annotations

from typing import Protocol


class CodeTokenizer(Protocol):
    def encode(self, text: str, *args: object, **kwargs: object) -> list[int] | list[str]:
        ...


class WhitespaceTokenizer:
    def encode(self, text: str, *args: object, **kwargs: object) -> list[str]:
        return [item for item in str(text).split() if item]


def build_tokenizer(tokenizer_name: str) -> CodeTokenizer:
    name = tokenizer_name.strip() if tokenizer_name else ""
    if not name:
        raise ValueError("Tokenizer name must not be empty.")
    if name.lower() == "whitespace":
        return WhitespaceTokenizer()

    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "The clean module needs `transformers` for tokenizer-based length filtering. "
            "Install it or pass `--tokenizer whitespace` explicitly."
        ) from exc

    try:
        tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True)
    except Exception as exc:
        raise RuntimeError(f"Failed to load tokenizer `{name}` for clean length filtering.") from exc
    if hasattr(tokenizer, "model_max_length"):
        tokenizer.model_max_length = max(int(getattr(tokenizer, "model_max_length", 0) or 0), 10**12)
    return tokenizer


def count_code_tokens(tokenizer: CodeTokenizer, code: str) -> int:
    try:
        return len(tokenizer.encode(code, add_special_tokens=False))
    except TypeError:
        return len(tokenizer.encode(code))
