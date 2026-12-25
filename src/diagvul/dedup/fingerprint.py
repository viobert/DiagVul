from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence


IDENTIFIER_TYPES = {
    "identifier",
    "field_identifier",
    "namespace_identifier",
    "type_identifier",
}

NUMBER_TYPES = {
    "number_literal",
}

STRING_TYPES = {
    "string_literal",
    "raw_string_literal",
    "system_lib_string",
}

CHAR_TYPES = {
    "char_literal",
}

LITERAL_TYPES = NUMBER_TYPES | STRING_TYPES | CHAR_TYPES | {"true", "false", "nullptr", "NULL"}


def stable_hash_tokens(tokens: Iterable[str]) -> str:
    hasher = hashlib.blake2b(digest_size=16)
    count = 0
    for token in tokens:
        count += 1
        hasher.update(str(token).encode("utf-8", errors="surrogatepass"))
        hasher.update(b"\x1f")
    if count == 0:
        return ""
    return hasher.hexdigest()


def is_identifier_type(token_type: str) -> bool:
    return token_type in IDENTIFIER_TYPES


def literal_placeholder(token_type: str) -> str | None:
    if token_type in NUMBER_TYPES:
        return "NUM"
    if token_type in STRING_TYPES:
        return "STR"
    if token_type in CHAR_TYPES:
        return "CHAR"
    if token_type in {"true", "false"}:
        return "BOOL"
    if token_type in {"nullptr", "NULL"}:
        return "NULL"
    return None


def exact_token_hash(tokens: Sequence[str]) -> str:
    return stable_hash_tokens(tokens)


def type2_consistent_tokens(tokens: Sequence[str], token_types: Sequence[str]) -> list[str]:
    if len(tokens) != len(token_types):
        raise ValueError(f"Token/type length mismatch: {len(tokens)} != {len(token_types)}")

    identifiers: dict[str, str] = {}
    normalized: list[str] = []
    for token, token_type in zip(tokens, token_types, strict=True):
        literal = literal_placeholder(token_type)
        if literal is not None:
            normalized.append(literal)
            continue
        if is_identifier_type(token_type):
            key = str(token)
            mapped = identifiers.get(key)
            if mapped is None:
                mapped = f"ID_{len(identifiers) + 1}"
                identifiers[key] = mapped
            normalized.append(mapped)
            continue
        normalized.append(str(token))
    return normalized


def type2_blind_tokens(tokens: Sequence[str], token_types: Sequence[str]) -> list[str]:
    if len(tokens) != len(token_types):
        raise ValueError(f"Token/type length mismatch: {len(tokens)} != {len(token_types)}")

    normalized: list[str] = []
    for token, token_type in zip(tokens, token_types, strict=True):
        literal = literal_placeholder(token_type)
        if literal is not None:
            normalized.append(literal)
        elif is_identifier_type(token_type):
            normalized.append("ID")
        else:
            normalized.append(str(token))
    return normalized


def type2_consistent_hash(tokens: Sequence[str], token_types: Sequence[str]) -> str:
    return stable_hash_tokens(type2_consistent_tokens(tokens, token_types))


def type2_blind_hash(tokens: Sequence[str], token_types: Sequence[str]) -> str:
    return stable_hash_tokens(type2_blind_tokens(tokens, token_types))


def shingles(tokens: Sequence[str], size: int) -> set[str]:
    if size <= 0:
        raise ValueError(f"Shingle size must be positive: {size}")
    if len(tokens) < size:
        return {"\x1f".join(tokens)} if tokens else set()
    return {"\x1f".join(tokens[idx : idx + size]) for idx in range(len(tokens) - size + 1)}


def approximate_jaccard_from_signatures(left: Sequence[int], right: Sequence[int]) -> float:
    if len(left) != len(right):
        raise ValueError(f"Signature length mismatch: {len(left)} != {len(right)}")
    if not left:
        return 0.0
    matches = sum(1 for a, b in zip(left, right, strict=True) if int(a) == int(b))
    return matches / len(left)
