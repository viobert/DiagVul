from __future__ import annotations

from pathlib import Path

import diagvul.collection.cli as cli
import diagvul.collection.candidate_build as candidate_build
import diagvul.common.env as common_env


def test_acquire_forwards_config_overrides_and_execution_limits(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "acquire.yaml"
    data_root = tmp_path / "evidence"
    loaded_config = object()
    calls: dict[str, object] = {}

    def fake_load(path: Path, *, overrides: dict[str, object]) -> object:
        calls["load"] = (path, overrides)
        return loaded_config

    def fake_run(config: object, **kwargs: object) -> dict[str, object]:
        calls["run"] = (config, kwargs)
        return {"status": "limited", "run_id": "pilot-001"}

    monkeypatch.setattr(cli, "load_acquire_config", fake_load)
    monkeypatch.setattr(cli, "run_acquisition", fake_run)

    result = cli.main(
        [
            "acquire",
            "--config",
            str(config_path),
            "--run-id",
            "pilot-001",
            "--data-root",
            str(data_root),
            "--resume",
            "--max-git-tasks",
            "20",
            "--max-nvd-batches",
            "1",
        ]
    )

    assert result == 0
    assert calls["load"] == (config_path, {"data_root": str(data_root.resolve())})
    config, kwargs = calls["run"]
    assert config is loaded_config
    assert kwargs == {
        "run_id": "pilot-001",
        "resume": True,
        "refresh_cvelist": False,
        "max_git_tasks": 20,
        "max_nvd_batches": 1,
        "progress": cli._progress,
    }
    assert '"status": "limited"' in capsys.readouterr().out


def test_acquire_forwards_refresh_and_uses_config_data_root(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = tmp_path / "acquire.yaml"
    loaded_config = object()
    calls: dict[str, object] = {}

    def fake_load(path: Path, *, overrides: dict[str, object]) -> object:
        calls["load"] = (path, overrides)
        return loaded_config

    def fake_run(config: object, **kwargs: object) -> dict[str, object]:
        calls["run"] = (config, kwargs)
        return {"status": "completed"}

    monkeypatch.setattr(cli, "load_acquire_config", fake_load)
    monkeypatch.setattr(cli, "run_acquisition", fake_run)

    result = cli.main(
        [
            "acquire",
            "--config",
            str(config_path),
            "--run-id",
            "full-001",
            "--refresh-cvelist",
        ]
    )

    assert result == 0
    assert calls["load"] == (config_path, {})
    assert calls["run"][1]["refresh_cvelist"] is True


def test_acquire_retryable_incomplete_has_nonzero_exit(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(cli, "load_acquire_config", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        cli,
        "run_acquisition",
        lambda *_args, **_kwargs: {"status": "incomplete_retryable"},
    )

    result = cli.main(
        [
            "acquire",
            "--config",
            str(tmp_path / "acquire.yaml"),
            "--run-id",
            "retry-001",
        ]
    )

    assert result == 3
    assert '"status": "incomplete_retryable"' in capsys.readouterr().out


def test_acquire_validation_error_is_reported_without_traceback(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    def fail_load(*_args: object, **_kwargs: object) -> object:
        raise ValueError("invalid acquisition config")

    monkeypatch.setattr(cli, "load_acquire_config", fail_load)

    result = cli.main(
        [
            "acquire",
            "--config",
            str(tmp_path / "acquire.yaml"),
            "--run-id",
            "bad-001",
        ]
    )

    assert result == 2
    assert capsys.readouterr().err == "error: invalid acquisition config\n"






def test_build_candidates_loads_env_and_forwards_scoped_options(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "candidate_build.yaml"
    data_root = tmp_path / "fresh-cve"
    loaded_config = object()
    calls: dict[str, object] = {}

    monkeypatch.setattr(
        common_env, "load_project_env", lambda: calls.setdefault("env", True)
    )

    def fake_load(path: Path, *, overrides: dict[str, object]) -> object:
        calls["load"] = (path, overrides)
        return loaded_config

    def fake_run(config: object, **kwargs: object) -> dict[str, object]:
        calls["run"] = (config, kwargs)
        return {"status": "completed_limited", "dataset": {"samples": 12}}

    monkeypatch.setattr(candidate_build, "load_candidate_build_config", fake_load)
    monkeypatch.setattr(candidate_build, "run_candidate_build", fake_run)

    result = cli.main(
        [
            "build-candidates",
            "--config",
            str(config_path),
            "--run-id",
            "candidate-canary",
            "--data-root",
            str(data_root),
            "--resume",
            "--max-items",
            "50",
        ]
    )

    assert result == 0
    assert calls["env"] is True
    assert calls["load"] == (
        config_path,
        {"data_root": str(data_root.resolve())},
    )
    config, kwargs = calls["run"]
    assert config is loaded_config
    assert kwargs == {
        "run_id": "candidate-canary",
        "resume": True,
        "max_items": 50,
        "progress": cli._progress,
    }
    assert '"completed_limited"' in capsys.readouterr().out
