from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import yaml

from .resources import resource_path


@dataclass(frozen=True)
class DatasetConfig:
    key: str
    name: str
    raw_path: Path
    output_path: Path


@dataclass(frozen=True)
class AppConfig:
    data_root: Path
    final_output: Path
    datasets: dict[str, DatasetConfig]


def expand_path(value: str) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    if "$" in expanded:
        raise ValueError(f"Unresolved environment variable in path: {value}")
    return Path(expanded)


def load_config(path: Path) -> AppConfig:
    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found: {path}. "
            "Restore the tracked configs tree or pass --config explicitly."
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping.")

    datasets_raw = raw.get("datasets") or {}
    if not isinstance(datasets_raw, dict) or not datasets_raw:
        raise ValueError("Missing `datasets` mapping.")

    datasets: dict[str, DatasetConfig] = {}
    for key, value in datasets_raw.items():
        if not isinstance(value, dict):
            raise ValueError(f"Dataset `{key}` must be a mapping.")
        datasets[key] = DatasetConfig(
            key=str(key),
            name=str(value["name"]),
            raw_path=expand_path(str(value["raw_path"])),
            output_path=expand_path(str(value["output_path"])),
        )

    return AppConfig(
        data_root=expand_path(str(raw["data_root"])),
        final_output=expand_path(str(raw["final_output"])),
        datasets=datasets,
    )


def resolve_default_config() -> Path:
    return resource_path("configs/datasets/datasets.yaml")
