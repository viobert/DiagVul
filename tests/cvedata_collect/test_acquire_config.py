from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from diagvul.collection.acquire_config import load_acquire_config


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "acquire.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_acquire_defaults_exclude_2026_06_01_and_separate_contract(
    tmp_path: Path,
) -> None:
    config = load_acquire_config(
        _write(tmp_path, "data_root: ${ACQUIRE_ROOT}\n"),
        env={"ACQUIRE_ROOT": str((tmp_path / "data").resolve())},
    )

    assert not config.date_range.contains(
        datetime(2026, 6, 1, tzinfo=timezone.utc)
    )
    assert config.git.request_interval_seconds == 1.5
    assert config.git.github_api_token_env == "GITHUB_TOKEN"
    assert config.git.github_api_request_interval_seconds == 61.0
    assert config.git.batch_size == 16
    assert "request_interval_seconds" not in config.contract_dict()["git"]
    assert config.contract_fingerprint().startswith("sha256:")


def test_acquire_rejects_unsafe_git_interval(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        f"data_root: {(tmp_path / 'data').resolve()}\n"
        "git:\n"
        "  request_interval_seconds: 0.5\n",
    )
    with pytest.raises(ValueError, match=">= 1 second"):
        load_acquire_config(path, env={})


def test_execution_policy_does_not_change_contract_fingerprint(tmp_path: Path) -> None:
    root = (tmp_path / "data").resolve()
    first = load_acquire_config(
        _write(
            tmp_path,
            f"data_root: {root}\n"
            "git:\n"
            "  request_interval_seconds: 1.5\n",
        ),
        env={},
    )
    second_path = tmp_path / "second.yaml"
    second_path.write_text(
        f"data_root: {root}\n"
        "git:\n"
        "  request_interval_seconds: 3\n",
        encoding="utf-8",
    )
    second = load_acquire_config(second_path, env={})
    assert first.contract_fingerprint() == second.contract_fingerprint()


def test_github_api_interval_requires_public_or_authenticated_floor(
    tmp_path: Path,
) -> None:
    root = (tmp_path / "data").resolve()
    path = _write(
        tmp_path,
        f"data_root: {root}\n"
        "git:\n"
        "  github_api_request_interval_seconds: 1.5\n",
    )
    with pytest.raises(ValueError, match="without a GitHub token"):
        load_acquire_config(path, env={})

    authenticated = load_acquire_config(
        path,
        env={"GITHUB_TOKEN": "test-only-token"},
    )
    assert authenticated.github_api_token({"GITHUB_TOKEN": "secret"}) == "secret"
    assert authenticated.github_api_token({}) is None


def test_github_api_interval_rejects_client_incompatible_authenticated_value(
    tmp_path: Path,
) -> None:
    path = _write(
        tmp_path,
        f"data_root: {(tmp_path / 'data').resolve()}\n"
        "git:\n"
        "  github_api_request_interval_seconds: 1.0\n",
    )

    with pytest.raises(ValueError, match=">= 1.5 seconds"):
        load_acquire_config(path, env={"GITHUB_TOKEN": "test-only-token"})
