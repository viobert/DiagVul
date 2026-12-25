"""Annotation entry-point execution and credential boundaries."""
import pytest

from diagvul.annotate import cli as annotation
from diagvul.entry import main as entry


def test_failed_annotation_keeps_exit_status_and_execution_controls(monkeypatch):
    calls = []
    def run(**kwargs):
        calls.append(kwargs)
        return {"ok": False}
    monkeypatch.setattr(annotation, "run_annotate_run", run)
    monkeypatch.setattr(annotation, "load_project_env", lambda: None)
    assert entry([
        "annotate", "run-batch", "--resume", "--only-vul", "--max-workers", "3",
        "--no-progress", "--no-run-log",
    ]) == 2
    assert len(calls) == 1
    assert calls[0]["resume"] is True
    assert calls[0]["label_filter"] == "vul"
    assert calls[0]["max_workers"] == 3
    assert calls[0]["progress_enabled"] is False
    assert calls[0]["run_log_enabled"] is False


def test_annotation_help_does_not_load_local_credentials(monkeypatch):
    def unexpected():
        raise AssertionError("help must not read private environment files")
    monkeypatch.setattr(annotation, "load_project_env", unexpected)
    with pytest.raises(SystemExit) as stopped:
        annotation.main(["--help"])
    assert stopped.value.code == 0
