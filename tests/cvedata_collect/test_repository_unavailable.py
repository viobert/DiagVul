from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pytest

import diagvul.collection.acquire as acquire_module
from diagvul.collection.acquire_config import AcquireConfig, GitAcquireConfig
from diagvul.collection.evidence import AcquisitionFailure, ArtifactRef
from diagvul.collection.repository import RepositoryError


def _config(tmp_path: Path) -> AcquireConfig:
    return AcquireConfig(
        data_root=(tmp_path / "data").resolve(),
        git=GitAcquireConfig(
            request_interval_seconds=1.0,
            batch_size=1,
            max_attempts=3,
            backoff_initial_seconds=2.0,
            backoff_max_seconds=10.0,
        ),
    )


def _task() -> acquire_module.GitAcquisitionTask:
    commit = "a" * 40
    repo_url = "https://github.com/example/project.git"
    association = acquire_module.ReferenceAssociation(
        cve_id="CVE-2025-0001",
        date_published="2025-01-01T00:00:00Z",
        record_path="cves/2025/0xxx/CVE-2025-0001.json",
        cve_record_artifact=ArtifactRef(
            sha256="b" * 64,
            size=1,
            media_type="application/json",
            encoding="utf-8",
        ),
        original_url=f"https://github.com/example/project/commit/{commit}",
        provider="github",
        repo_url=repo_url,
        commit=commit,
        containers=("cna",),
        tags=("Patch",),
    )
    return acquire_module.GitAcquisitionTask(
        task_id=acquire_module._git_task_id(repo_url, commit),
        provider="github",
        repo_url=repo_url,
        requested_commit=commit,
        associations=(association,),
    )


@pytest.mark.parametrize(
    ("stderr", "expected_reason"),
    [
        (
            "remote: Repository not found.\nfatal: repository unavailable",
            "repository_not_found",
        ),
        (
            "fatal: could not read Username for 'https://github.com': "
            "terminal prompts disabled",
            "credentials_required",
        ),
    ],
)
def test_explicitly_unavailable_repository_is_terminal_without_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stderr: str,
    expected_reason: str,
) -> None:
    class UnavailableRepository:
        def __init__(self) -> None:
            self.calls: list[tuple[str, ...]] = []

        def prefetch_commits(self, revisions: Iterable[str]) -> None:
            self.calls.append(tuple(revisions))
            raise RepositoryError(
                "repo_fetch_failed",
                "Git repository fetch failed.",
                stderr=stderr,
            )

    repository = UnavailableRepository()
    sleeps: list[float] = []
    monkeypatch.setattr(acquire_module.time, "sleep", sleeps.append)
    task = _task()

    successes, failures = acquire_module._prefetch_git_batch(
        repository,  # type: ignore[arg-type]
        [task],
        config=_config(tmp_path),
        progress=lambda _message: None,
    )

    assert successes == set()
    assert repository.calls == [(task.requested_commit,)]
    assert sleeps == []
    failure = failures[task.task_id]
    assert failure.code == "repository_unavailable"
    assert failure.retryable is False
    assert failure.context["original_error_code"] == "repo_fetch_failed"
    assert failure.context["repository_unavailable_reason"] == expected_reason


def test_git_timeout_still_retries_with_backoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class EventuallyAvailableRepository:
        def __init__(self) -> None:
            self.calls = 0

        def prefetch_commits(self, revisions: Iterable[str]) -> None:
            tuple(revisions)
            self.calls += 1
            if self.calls < 3:
                raise RepositoryError("git_timeout", "Git fetch timed out.")

    repository = EventuallyAvailableRepository()
    sleeps: list[float] = []
    progress: list[str] = []
    monkeypatch.setattr(acquire_module.time, "sleep", sleeps.append)
    task = _task()

    successes, failures = acquire_module._prefetch_git_batch(
        repository,  # type: ignore[arg-type]
        [task],
        config=_config(tmp_path),
        progress=progress.append,
    )

    assert repository.calls == 3
    assert sleeps == [2.0, 4.0]
    assert len(progress) == 2
    assert successes == {task.task_id}
    assert failures == {}


def test_failure_state_verifier_rejects_retryable_repository_unavailable() -> None:
    task = _task()
    failure = AcquisitionFailure(
        stage="git_fetch",
        code="repository_unavailable",
        message="Repository requires credentials.",
        retryable=True,
        context={
            "original_error_code": "repo_fetch_failed",
            "repository_unavailable_reason": "credentials_required",
        },
    )
    state = acquire_module._git_failure_state(
        task,
        failure,
        attempt=1,
        acquired_at="2026-08-08T00:00:00Z",
    )

    with pytest.raises(
        ValueError,
        match="Repository-unavailable Git state must be permanent",
    ):
        acquire_module._verify_git_failure_state(task, state)
