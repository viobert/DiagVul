from __future__ import annotations

from diagvul.common.config import AppConfig
from diagvul.datasets.pipeline import _build_preflight, build_sources, merge_sources
from diagvul.workflow.state import WorkflowState


def run_dataset_build_workflow(config: AppConfig) -> WorkflowState:
    # Validate the final destination before building any intermediate sources.
    _build_preflight(config, list(config.datasets), merge=True)
    state = WorkflowState()
    build_sources(config)
    state.built_sources = list(config.datasets)
    merge_sources(config)
    state.merged = True
    return state
