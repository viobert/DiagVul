"""Stable identifiers shared by task configuration and strategy registries.

Keeping identifiers in this dependency-free module lets configuration expose
its selected strategy without importing tokenizer or serving implementation
code. Every active task stores an explicit ID in its versioned contract.
"""

SINGLE_TOKEN_LOGPROB_STRATEGY_ID = "diagvul.binary_single_token_logprob.v1"
SCORE_AUTHORITATIVE_SINGLE_TOKEN_LOGPROB_STRATEGY_ID = (
    "diagvul.binary_single_token_logprob.v2"
)
TERMINAL_BRANCH_CLASS_MASS_STRATEGY_ID = (
    "diagvul.binary_terminal_branch_class_mass.v1"
)
LOCALIZATION_JSON_GENERATION_STRATEGY_ID = "diagvul.localization_json_generation.v1"
STRUCTURED_VULNERABILITY_SINGLE_JSON_GENERATION_STRATEGY_ID = (
    "diagvul.structured_vulnerability_single_json_generation.v1"
)
STRUCTURED_VULNERABILITY_MULTI_JSON_GENERATION_STRATEGY_ID = (
    "diagvul.structured_vulnerability_multi_json_generation.v1"
)

__all__ = [
    "LOCALIZATION_JSON_GENERATION_STRATEGY_ID",
    "SCORE_AUTHORITATIVE_SINGLE_TOKEN_LOGPROB_STRATEGY_ID",
    "SINGLE_TOKEN_LOGPROB_STRATEGY_ID",
    "STRUCTURED_VULNERABILITY_MULTI_JSON_GENERATION_STRATEGY_ID",
    "STRUCTURED_VULNERABILITY_SINGLE_JSON_GENERATION_STRATEGY_ID",
    "TERMINAL_BRANCH_CLASS_MASS_STRATEGY_ID",
]
