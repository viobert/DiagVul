from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from diagvul.collection.candidate_build.config import (
    CANDIDATE_BUILD_CONFIG_SCHEMA_VERSION,
    CandidateBuildConfig,
    load_candidate_build_config,
)


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "candidate_build.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _minimal(root: str = "${CANDIDATE_DATA_ROOT}") -> str:
    return (
        f"data_root: {root}\n"
        "rollup_collection_id: cve_20250101_20260801_logical\n"
        'date_start: "2026-02-01T00:00:00Z"\n'
        'date_end: "2026-08-01T00:00:00Z"\n'
    )


def test_load_candidate_build_config_expands_path_defaults_and_round_trips(
    tmp_path: Path,
) -> None:
    root = (tmp_path / "fresh-cve").resolve()
    config = load_candidate_build_config(
        _write(tmp_path, _minimal()), env={"CANDIDATE_DATA_ROOT": str(root)}
    )

    assert config.schema_version == CANDIDATE_BUILD_CONFIG_SCHEMA_VERSION
    assert config.data_root == root
    assert config.date_start == datetime(2026, 2, 1, tzinfo=timezone.utc)
    assert config.date_end == datetime(2026, 8, 1, tzinfo=timezone.utc)
    assert config.date_range.contains(datetime(2026, 2, 1, tzinfo=timezone.utc))
    assert not config.date_range.contains(datetime(2026, 8, 1, tzinfo=timezone.utc))
    assert config.nonvul_per_cve == 7
    assert config.nonvul_target_min == 5
    assert config.rollup_dir == root / "processed/cve_20250101_20260801_logical"
    assert CandidateBuildConfig.from_mapping(config.to_dict(), env={}) == config


def test_candidate_build_config_supports_data_root_override(tmp_path: Path) -> None:
    original = (tmp_path / "original").resolve()
    override = (tmp_path / "override").resolve()
    config = load_candidate_build_config(
        _write(tmp_path, _minimal(str(original))),
        overrides={"data_root": str(override)},
        env={},
    )

    assert config.data_root == override


@pytest.mark.parametrize(
    "date_value",
    [
        "2026-02-01",
        "2026-02-01T00:00:00",
        "2026-02-01T08:00:00+08:00",
    ],
)
def test_candidate_build_dates_require_strict_utc_iso(
    tmp_path: Path, date_value: str
) -> None:
    text = _minimal(str(tmp_path.resolve())).replace(
        '"2026-02-01T00:00:00Z"', f'"{date_value}"'
    )

    with pytest.raises(ValueError, match="strict UTC ISO"):
        load_candidate_build_config(_write(tmp_path, text), env={})


@pytest.mark.parametrize(
    "suffix, message",
    [
        ("unknown: true\n", "Unknown keys"),
        ("tokenizer_name: whitespace\n", "must remain `gpt2`"),
        ("max_src_tokens: 12001\n", "must not exceed 12000"),
        ("nonvul_per_cve: 6\n", "must remain 7"),
        ("nonvul_target_min: 4\n", "must remain 5"),
        ("max_workers: false\n", "positive integer"),
    ],
)
def test_candidate_build_config_rejects_policy_drift(
    tmp_path: Path, suffix: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load_candidate_build_config(
            _write(tmp_path, _minimal(str(tmp_path.resolve())) + suffix), env={}
        )


def test_candidate_build_config_rejects_empty_or_relative_scope(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Missing candidate-build config keys"):
        load_candidate_build_config(
            _write(tmp_path, "data_root: /tmp/data\n"), env={}
        )

    with pytest.raises(ValueError, match="must resolve to an absolute path"):
        load_candidate_build_config(
            _write(tmp_path, _minimal("relative/data")), env={}
        )


def test_candidate_build_config_rejects_empty_half_open_interval(
    tmp_path: Path,
) -> None:
    text = _minimal(str(tmp_path.resolve())).replace(
        '"2026-08-01T00:00:00Z"', '"2026-02-01T00:00:00Z"'
    )
    with pytest.raises(ValueError, match="non-empty and half-open"):
        load_candidate_build_config(_write(tmp_path, text), env={})
