from diagvul.modeling.infer.strategy_ids import (
    LOCALIZATION_JSON_GENERATION_STRATEGY_ID,
    SCORE_AUTHORITATIVE_SINGLE_TOKEN_LOGPROB_STRATEGY_ID,
    SINGLE_TOKEN_LOGPROB_STRATEGY_ID,
    STRUCTURED_VULNERABILITY_MULTI_JSON_GENERATION_STRATEGY_ID,
    STRUCTURED_VULNERABILITY_SINGLE_JSON_GENERATION_STRATEGY_ID,
    TERMINAL_BRANCH_CLASS_MASS_STRATEGY_ID,
)

from .base import (
    ChatPreparationContext,
    InfrastructureResponseError,
    PreparedStrategy,
    ProtocolGenerationStrategy,
    RequestPlan,
    ScoringStrategy,
    StrategyConfigurationError,
    StrategyRequest,
    StrategyResponse,
    StrategyResult,
    correlate_responses,
)
from .binary import (
    CLASS_MASS_LOGSUMEXP_TOLERANCE,
    TERMINAL_BRANCH_CLASS_MASS_SCORING,
    ScoreAuthoritativeSingleTokenLogprobStrategy,
    SingleTokenLogprobStrategy,
    TerminalBranchClassMassStrategy,
)
from .registry import get_scoring_strategy, scoring_strategy_ids

__all__ = [
    "CLASS_MASS_LOGSUMEXP_TOLERANCE",
    "TERMINAL_BRANCH_CLASS_MASS_SCORING",
    "LOCALIZATION_JSON_GENERATION_STRATEGY_ID",
    "SCORE_AUTHORITATIVE_SINGLE_TOKEN_LOGPROB_STRATEGY_ID",
    "SINGLE_TOKEN_LOGPROB_STRATEGY_ID",
    "STRUCTURED_VULNERABILITY_MULTI_JSON_GENERATION_STRATEGY_ID",
    "STRUCTURED_VULNERABILITY_SINGLE_JSON_GENERATION_STRATEGY_ID",
    "TERMINAL_BRANCH_CLASS_MASS_STRATEGY_ID",
    "ChatPreparationContext",
    "InfrastructureResponseError",
    "PreparedStrategy",
    "ProtocolGenerationStrategy",
    "RequestPlan",
    "ScoreAuthoritativeSingleTokenLogprobStrategy",
    "ScoringStrategy",
    "SingleTokenLogprobStrategy",
    "TerminalBranchClassMassStrategy",
    "StrategyConfigurationError",
    "StrategyRequest",
    "StrategyResponse",
    "StrategyResult",
    "correlate_responses",
    "get_scoring_strategy",
    "scoring_strategy_ids",
]
