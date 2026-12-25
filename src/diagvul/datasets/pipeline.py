"""Import immutable benchmark sources, then merge without changing source lineage.

Cleaning/deduplication operate on the merged dataset through their own entrypoints.
Annotation/export precedes the release split; this module never assigns new splits.
"""
from __future__ import annotations

import importlib
from typing import Iterator

from datasets import Dataset

from diagvul.common.config import AppConfig
from diagvul.common.io import load_hf_dataset, require_new_outputs, save_dataset, validate_sequential_id


def _selected_names(config: AppConfig, names: list[str] | None) -> list[str]:
    selected = list(config.datasets) if names is None else list(names)
    if not selected:
        raise ValueError("Select at least one dataset; an empty selection does not mean all datasets.")
    if len(selected) != len(set(selected)):
        raise ValueError(f"Duplicate dataset selection: {selected}")
    unknown = set(selected) - config.datasets.keys()
    if unknown:
        raise ValueError(f"Unknown datasets {sorted(unknown)}. Available: {sorted(config.datasets)}")
    return selected


def _build_preflight(config: AppConfig, names: list[str], *, merge: bool = False) -> None:
    raw_paths = [item.raw_path for item in config.datasets.values()]
    for name in names:
        if not config.datasets[name].raw_path.exists():
            raise FileNotFoundError(config.datasets[name].raw_path)
    outputs = [config.datasets[name].output_path for name in names]
    if merge:
        outputs.append(config.final_output)
    artifacts = [path for output in outputs for path in (output, output.parent / "hf_dataset_summary.json")]
    require_new_outputs(*artifacts, input_paths=raw_paths)


def build_source(config: AppConfig, name: str) -> Dataset:
    names = _selected_names(config, [name])
    _build_preflight(config, names)
    module = importlib.import_module(f"diagvul.datasets.sources.{name}")
    return module.build(config.datasets[name])


def build_sources(config: AppConfig, names: list[str] | None = None) -> dict[str, Dataset]:
    selected = _selected_names(config, names)
    _build_preflight(config, selected)
    # Resolve every adapter before publishing the first source.
    builders = {name: importlib.import_module(f"diagvul.datasets.sources.{name}").build for name in selected}
    return {name: builders[name](config.datasets[name]) for name in selected}


def merge_sources(config: AppConfig, names: list[str] | None = None) -> Dataset:
    selected = _selected_names(config, names)
    input_paths = [config.datasets[name].output_path for name in selected]
    require_new_outputs(config.final_output, config.final_output.parent / "hf_dataset_summary.json",
                        input_paths=[*input_paths, *(item.raw_path for item in config.datasets.values())])
    for path in input_paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing source HF dataset: {path}")

    def records() -> Iterator[dict]:
        source_ids: set[str] = set()
        for path in input_paths:
            for idx, row in enumerate(load_hf_dataset(path)):
                validate_sequential_id(row, idx)
                source_id = row["source_id"]
                if not isinstance(source_id, str) or not source_id.strip() or source_id in source_ids:
                    raise ValueError(f"Invalid or duplicate source_id in {path}: {source_id!r}")
                source_ids.add(source_id)
                yield row

    return save_dataset(records(), config.final_output)


__all__ = ["build_source", "build_sources", "merge_sources"]
