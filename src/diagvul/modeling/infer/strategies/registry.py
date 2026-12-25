from __future__ import annotations

from types import MappingProxyType
from typing import Final

from diagvul.modeling.infer.protocols import (
    LOCALIZATION_JSON_PROTOCOL_ID,
    STRUCTURED_VULNERABILITY_MULTI_JSON_PROTOCOL_ID,
    STRUCTURED_VULNERABILITY_SINGLE_JSON_PROTOCOL_ID,
    get_output_protocol,
)
from diagvul.modeling.infer.strategy_ids import (
    LOCALIZATION_JSON_GENERATION_STRATEGY_ID,
    SCORE_AUTHORITATIVE_SINGLE_TOKEN_LOGPROB_STRATEGY_ID,
    SINGLE_TOKEN_LOGPROB_STRATEGY_ID,
    STRUCTURED_VULNERABILITY_MULTI_JSON_GENERATION_STRATEGY_ID,
    STRUCTURED_VULNERABILITY_SINGLE_JSON_GENERATION_STRATEGY_ID,
    TERMINAL_BRANCH_CLASS_MASS_STRATEGY_ID,
)

from .base import (
    ProtocolGenerationStrategy,
    ScoringStrategy,
)
from .binary import (
    ScoreAuthoritativeSingleTokenLogprobStrategy,
    SingleTokenLogprobStrategy,
    TerminalBranchClassMassStrategy,
)


_STRATEGIES: Final = MappingProxyType(
    {
        SINGLE_TOKEN_LOGPROB_STRATEGY_ID: SingleTokenLogprobStrategy(),
        SCORE_AUTHORITATIVE_SINGLE_TOKEN_LOGPROB_STRATEGY_ID: (
            ScoreAuthoritativeSingleTokenLogprobStrategy()
        ),
        TERMINAL_BRANCH_CLASS_MASS_STRATEGY_ID: TerminalBranchClassMassStrategy(),
        LOCALIZATION_JSON_GENERATION_STRATEGY_ID: ProtocolGenerationStrategy(
            strategy_id=LOCALIZATION_JSON_GENERATION_STRATEGY_ID,
            output_protocol=get_output_protocol(LOCALIZATION_JSON_PROTOCOL_ID),
        ),
        STRUCTURED_VULNERABILITY_SINGLE_JSON_GENERATION_STRATEGY_ID: (
            ProtocolGenerationStrategy(
                strategy_id=STRUCTURED_VULNERABILITY_SINGLE_JSON_GENERATION_STRATEGY_ID,
                output_protocol=get_output_protocol(
                    STRUCTURED_VULNERABILITY_SINGLE_JSON_PROTOCOL_ID
                ),
                generation_length_is_invalid_prediction=True,
            )
        ),
        STRUCTURED_VULNERABILITY_MULTI_JSON_GENERATION_STRATEGY_ID: (
            ProtocolGenerationStrategy(
                strategy_id=STRUCTURED_VULNERABILITY_MULTI_JSON_GENERATION_STRATEGY_ID,
                output_protocol=get_output_protocol(
                    STRUCTURED_VULNERABILITY_MULTI_JSON_PROTOCOL_ID
                ),
                generation_length_is_invalid_prediction=True,
            )
        ),
    }
)


def scoring_strategy_ids() -> tuple[str, ...]:
    """Return deterministic IDs from the closed built-in registry."""

    return tuple(sorted(_STRATEGIES))


def get_scoring_strategy(strategy_id: str) -> ScoringStrategy:
    """Resolve a strategy; unknown IDs are configuration errors."""

    if not isinstance(strategy_id, str):
        raise TypeError("strategy_id must be a string")
    if not strategy_id or strategy_id != strategy_id.strip():
        raise ValueError("strategy_id must be a non-empty stripped string")
    try:
        return _STRATEGIES[strategy_id]
    except KeyError as exc:
        raise KeyError(
            f"unknown scoring strategy {strategy_id!r}; "
            f"available={scoring_strategy_ids()!r}"
        ) from exc
