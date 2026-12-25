from __future__ import annotations

__all__ = [
    "render_annotate_workflow_graph",
    "run_annotate_run",
    "run_annotate_workflow",
    "run_annotate_config_check",
    "run_annotate_context_check",
    "run_annotate_export_dataset",
    "run_annotate_merge_runs",
]


def __getattr__(name: str) -> object:
    if name not in __all__:
        raise AttributeError(name)
    from diagvul.annotate.runs import pipeline

    return getattr(pipeline, name)
