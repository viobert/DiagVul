from __future__ import annotations

from diagvul.dedup.steps.hash import apply_hash_dedup
from diagvul.clean.lexical import canonical_hash
from diagvul.dedup.policy import keep_key, source_name
from diagvul.dedup.steps.syntax import build_syntax_index
from diagvul.dedup.steps.type2 import analyze_type2_dedup, apply_type2_dedup
from diagvul.dedup.steps.type3 import analyze_type3_candidates, score_type3_candidates

__all__ = [
    "analyze_type2_dedup",
    "analyze_type3_candidates",
    "apply_hash_dedup",
    "apply_type2_dedup",
    "build_syntax_index",
    "canonical_hash",
    "keep_key",
    "score_type3_candidates",
    "source_name",
]
