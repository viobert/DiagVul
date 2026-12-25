"""Build scoped vul/nonvul candidates from an immutable acquisition rollup."""

from __future__ import annotations

from typing import Any

from .config import CandidateBuildConfig, load_candidate_build_config


def run_candidate_build(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Load the production pipeline only when the CLI executes this command."""

    from .pipeline import run_candidate_build as implementation

    return implementation(*args, **kwargs)


__all__ = [
    "CandidateBuildConfig",
    "load_candidate_build_config",
    "run_candidate_build",
]
