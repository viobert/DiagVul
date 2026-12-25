from __future__ import annotations

from diagvul.dedup.steps.hash import (
    apply_hash_dedup,
    default_hash_output_path,
    default_hash_summary_path,
    default_hash_work_dir,
)
from diagvul.dedup.steps.quality import (
    apply_parse_quality_filter,
    default_quality_output_path,
    default_quality_work_dir,
)
from diagvul.dedup.steps.syntax import build_syntax_index, default_syntax_work_dir, filter_syntax_index
from diagvul.dedup.steps.type2 import (
    analyze_type2_dedup,
    apply_type2_blind_same_label_dedup,
    apply_type2_dedup,
    default_type2_output_path,
    default_type2_work_dir,
)
from diagvul.dedup.steps.type3 import (
    analyze_type3_candidates,
    apply_type3_same_label_dedup,
    default_type3_output_path,
    default_type3_work_dir,
    score_type3_candidates,
)

__all__ = [
    "analyze_type2_dedup",
    "analyze_type3_candidates",
    "apply_hash_dedup",
    "apply_parse_quality_filter",
    "apply_type2_blind_same_label_dedup",
    "apply_type2_dedup",
    "apply_type3_same_label_dedup",
    "build_syntax_index",
    "default_hash_output_path",
    "default_hash_summary_path",
    "default_hash_work_dir",
    "default_quality_output_path",
    "default_quality_work_dir",
    "default_syntax_work_dir",
    "default_type2_output_path",
    "default_type2_work_dir",
    "default_type3_output_path",
    "default_type3_work_dir",
    "filter_syntax_index",
    "score_type3_candidates",
]
