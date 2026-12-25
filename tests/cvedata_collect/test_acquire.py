from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Any, Iterable

import pytest

import diagvul.collection.acquire as acquire_module
from diagvul.collection.acquire import AcquisitionPaths, run_acquisition
from diagvul.collection.acquire_config import AcquireConfig, GitAcquireConfig
from diagvul.collection.evidence import ArtifactRef, EvidenceObjectError, EvidenceStore
from diagvul.collection.repository import CommitInspection, GitRepository, RawFileStatus
from diagvul.collection.sources.cvelist import CVEListSource
from diagvul.collection.sources.github import GithubResolutionError
from diagvul.collection.storage import atomic_write_json, read_json_object, read_jsonl


def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _init_repository(path: Path) -> None:
    path.mkdir(parents=True)
    _git(path, "init", "-q", "-b", "main")
    _git(path, "config", "user.name", "Acquisition Tests")
    _git(path, "config", "user.email", "acquire-tests@example.invalid")


def _make_target_repository(tmp_path: Path) -> tuple[Path, str, str, dict[str, bytes]]:
    repo = tmp_path / "target"
    _init_repository(repo)
    (repo / "src").mkdir()
    (repo / "include").mkdir()
    (repo / "docs").mkdir()
    old_c = b"int answer(void) {\n    return 0;\n}\n"
    deleted_h = b"int answer(void);\n"
    (repo / "src" / "changed.c").write_bytes(old_c)
    (repo / "include" / "removed.h").write_bytes(deleted_h)
    (repo / "docs" / "note.txt").write_text("before\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "initial vulnerable tree")
    parent = _git(repo, "rev-parse", "HEAD")

    new_c = b"int answer(void) {\n    return 42;\n}\n"
    added_cpp = b"int helper() { return 7; }\n"
    (repo / "src" / "changed.c").write_bytes(new_c)
    (repo / "include" / "removed.h").unlink()
    (repo / "src" / "added.cpp").write_bytes(added_cpp)
    (repo / "docs" / "note.txt").write_text("after\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "fix all affected source files")
    commit = _git(repo, "rev-parse", "HEAD")
    return repo, parent, commit, {
        "old_c": old_c,
        "new_c": new_c,
        "deleted_h": deleted_h,
        "added_cpp": added_cpp,
    }


def _cve_record(
    cve_id: str,
    published: str,
    references: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "dataType": "CVE_RECORD",
        "dataVersion": "5.1",
        "cveMetadata": {
            "cveId": cve_id,
            "state": "PUBLISHED",
            "datePublished": published,
        },
        "containers": {
            "cna": {
                "descriptions": [{"lang": "en", "value": "test vulnerability"}],
                "references": list(references),
            }
        },
    }


def _make_cvelist_snapshot(
    tmp_path: Path,
    commit: str,
    *,
    duplicate_github_cve: bool = False,
    github_commit: str | None = None,
    extra_github_commits: tuple[str, ...] = (),
) -> CVEListSource:
    repo = tmp_path / "cvelist"
    _init_repository(repo)
    records = {
        "CVE-2025-0001": _cve_record(
            "CVE-2025-0001",
            "2025-01-01T00:00:00Z",
            [
                {
                    "url": (
                        "https://github.com/example/project/commit/"
                        f"{github_commit or commit}"
                    ),
                    "tags": ["Patch"],
                },
                *[
                    {
                        "url": (
                            "https://github.com/example/project/commit/"
                            f"{extra_commit}"
                        ),
                        "tags": ["Patch"],
                    }
                    for extra_commit in extra_github_commits
                ],
                {
                    "url": f"https://gitlab.com/example/project/-/commit/{commit}",
                    "tags": ["Patch"],
                },
                {
                    "url": f"https://git.kernel.org/stable/c/{commit}",
                    "tags": ["Patch"],
                },
                {"url": "https://example.invalid/advisory"},
            ],
        ),
        "CVE-2026-0002": _cve_record(
            "CVE-2026-0002",
            "2026-06-01T00:00:00Z",
            [
                {
                    "url": f"https://github.com/example/project/commit/{commit}",
                    "tags": ["Patch"],
                }
            ],
        ),
    }
    if duplicate_github_cve:
        records["CVE-2025-0003"] = _cve_record(
            "CVE-2025-0003",
            "2025-02-01T00:00:00Z",
            [
                {
                    "url": f"https://github.com/example/project/commit/{commit}",
                    "tags": ["Patch"],
                }
            ],
        )
    for cve_id, record in records.items():
        year = cve_id.split("-")[1]
        path = repo / "cves" / year / "0xxx" / f"{cve_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "fixed test snapshot")
    repo_url = repo.resolve().as_uri()
    _git(repo, "remote", "add", "origin", repo_url)
    source = CVEListSource(repo, repo_url=repo_url)
    source.prepare()
    return source


class _FakeNVDClient:
    calls: list[tuple[str, ...]] = []
    cache_dirs: list[Path] = []

    def __init__(self, *args: Any, **_kwargs: Any) -> None:
        if not args:
            raise AssertionError("NVDClient test double requires a cache directory")
        type(self).cache_dirs.append(Path(args[0]))
        self.last_response: dict[str, Any] | None = None
        self.last_request_info: dict[str, Any] | None = None

    def fetch_by_ids(self, cve_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        batch = tuple(cve_ids)
        type(self).calls.append(batch)
        records = {cve_id: {"id": cve_id, "sourceIdentifier": "test"} for cve_id in batch}
        self.last_response = {
            "format": "NVD_CVE",
            "version": "2.0",
            "vulnerabilities": [{"cve": records[cve_id]} for cve_id in batch],
        }
        self.last_request_info = {"cache_hit": False, "test_double": True}
        return records

    @property
    def effective_request_interval_seconds(self) -> float:
        return 6.5


class _FailIfFetchedNVDClient(_FakeNVDClient):
    def fetch_by_ids(self, cve_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        raise AssertionError(f"resume unexpectedly fetched NVD data: {tuple(cve_ids)}")


def _install_local_sources(
    monkeypatch: pytest.MonkeyPatch,
    *,
    source: CVEListSource,
    target_repo: Path,
    nvd_client: type[_FakeNVDClient] = _FakeNVDClient,
) -> None:
    monkeypatch.setattr(
        acquire_module,
        "_prepare_cvelist",
        lambda _config, *, refresh: source,
    )
    real_repository = GitRepository

    def repository_factory(
        _repo_url: str,
        cache_root: Path,
        **kwargs: Any,
    ) -> GitRepository:
        kwargs.pop("allow_network", None)
        return real_repository(
            target_repo.resolve().as_uri(),
            cache_root,
            allow_local=True,
            **kwargs,
        )

    monkeypatch.setattr(acquire_module, "GitRepository", repository_factory)
    monkeypatch.setattr(acquire_module, "NVDClient", nvd_client)
    monkeypatch.setattr(
        acquire_module,
        "ensure_kernel_stable_repository",
        lambda *_args, **_kwargs: SimpleNamespace(
            bundle_path=target_repo / "test-kernel.bundle",
            bundle_metadata_path=target_repo / "test-kernel.bundle.json",
            repository_path=target_repo,
            sha256="0" * 64,
            content_length_bytes=0,
            reused_bundle=True,
            reused_repository=True,
        ),
    )
    # The production policy is tested separately. Local transports in this
    # integration test must not add wall-clock sleeps.
    monkeypatch.setattr(acquire_module, "configure_git_fetch_interval", lambda _: None)
    monkeypatch.setattr(
        "diagvul.collection.repository._GIT_FETCH_MIN_INTERVAL_SECONDS", 0.0
    )


def _config(tmp_path: Path) -> AcquireConfig:
    return AcquireConfig(
        data_root=(tmp_path / "data").resolve(),
        git=GitAcquireConfig(request_interval_seconds=1.0, batch_size=1),
    )


def _object_state(store: EvidenceStore) -> dict[Path, tuple[int, int, bytes]]:
    return {
        path: (path.stat().st_size, path.stat().st_mtime_ns, path.read_bytes())
        for path in sorted(store.objects_root.glob("*/*"))
    }


def test_acquisition_uses_half_open_dates_and_preserves_all_raw_cpp_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target_repo, parent, commit, payloads = _make_target_repository(tmp_path)
    source = _make_cvelist_snapshot(tmp_path, commit)
    _FakeNVDClient.calls = []
    _FakeNVDClient.cache_dirs = []
    _install_local_sources(
        monkeypatch, source=source, target_repo=target_repo
    )
    config = _config(tmp_path)

    summary = run_acquisition(config, run_id="raw-evidence")
    paths = AcquisitionPaths(config.data_root, "raw-evidence")
    discovery = read_json_object(paths.discovery_summary)
    discovery_rows = read_jsonl(paths.discovery_jsonl)
    tasks = read_jsonl(paths.git_tasks_jsonl)

    assert summary["status"] == "completed"
    assert discovery["date_range"] == {
        "start": "2025-01-01T00:00:00Z",
        "end": "2026-06-01T00:00:00Z",
    }
    assert discovery["published_records"] == 1
    assert discovery["records_with_supported_commit"] == 1
    assert discovery["supported_commit_reference_count"] == 3
    assert discovery["provider_reference_counts"] == {
        "github": 1,
        "gitlab": 1,
        "kernel": 1,
    }
    assert [row["cve_id"] for row in discovery_rows] == ["CVE-2025-0001"]
    assert {row["provider"] for row in tasks} == {"github", "gitlab", "kernel"}
    assert {row["requested_commit"] for row in tasks} == {commit}
    assert _FakeNVDClient.calls == [("CVE-2025-0001",)]
    assert _FakeNVDClient.cache_dirs == [
        config.data_root
        / "cache"
        / "nvd_api"
        / "snapshots"
        / source.snapshot_sha
    ]
    assert summary["nvd"]["cache_namespace"] == {
        "kind": "cvelist_snapshot",
        "value": source.snapshot_sha,
        "path": str(_FakeNVDClient.cache_dirs[0]),
    }
    assert summary["git"]["complete_tasks"] == 3
    assert summary["git"]["evidence_manifest_count"] == 3
    evidence_index = read_jsonl(paths.git_evidence_index_jsonl)
    assert len(evidence_index) == 3
    assert {row["cve_id"] for row in evidence_index} == {"CVE-2025-0001"}
    run_manifest = read_json_object(paths.run_manifest)
    assert run_manifest["latest_indexes"]["git"] == summary["git"][
        "evidence_index"
    ]
    assert run_manifest["latest_indexes"]["nvd"] == summary["nvd"][
        "record_index"
    ]

    store = EvidenceStore(paths.evidence_store_root)
    manifests = list(store.iter_manifests())
    assert len(manifests) == 3
    assert {row["evidence_id"] for row in evidence_index} == {
        manifest.evidence_id for manifest in manifests
    }
    for manifest in manifests:
        assert manifest.acquisition_run_id == "raw-evidence"
        assert manifest.cve_id == "CVE-2025-0001"
        assert manifest.requested_commit == commit
        assert manifest.resolved_commit == commit
        assert manifest.parents == (parent,)
        assert manifest.reference_containers == ("cna",)
        assert manifest.reference_tags == ("Patch",)
        assert manifest.patch_scope == "c_cpp_changed_paths"
        assert {
            (item.status, item.old_path, item.new_path)
            for item in manifest.source_files
        } == {
            ("D", "include/removed.h", None),
            ("M", "src/changed.c", "src/changed.c"),
            ("A", None, "src/added.cpp"),
        }
        by_path = {
            item.old_path or item.new_path: item for item in manifest.source_files
        }
        changed = by_path["src/changed.c"]
        removed = by_path["include/removed.h"]
        added = by_path["src/added.cpp"]
        assert store.read_bytes(changed.old_blob) == payloads["old_c"]
        assert store.read_bytes(changed.new_blob) == payloads["new_c"]
        assert store.read_bytes(removed.old_blob) == payloads["deleted_h"]
        assert removed.new_blob is None
        assert added.old_blob is None
        assert store.read_bytes(added.new_blob) == payloads["added_cpp"]
        patch = store.read_bytes(manifest.patch_artifact)
        assert b"docs/note.txt" not in patch
        assert b"include/removed.h" in patch
        assert b"src/added.cpp" in patch
        assert b"src/changed.c" in patch

    record_ref = manifests[0].cve_record_artifact
    record_path = source.repo_path / discovery_rows[0]["record_path"]
    assert store.read_bytes(record_ref) == record_path.read_bytes()


def test_limited_run_resumes_without_refetch_and_cas_detects_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target_repo, _parent, commit, _payloads = _make_target_repository(tmp_path)
    source = _make_cvelist_snapshot(tmp_path, commit)
    _FakeNVDClient.calls = []
    _install_local_sources(
        monkeypatch, source=source, target_repo=target_repo
    )
    config = _config(tmp_path)
    paths = AcquisitionPaths(config.data_root, "resumable")

    limited = run_acquisition(
        config,
        run_id="resumable",
        max_git_tasks=1,
        max_nvd_batches=1,
    )
    assert limited["status"] == "limited"
    with pytest.raises(FileExistsError, match="already exists"):
        run_acquisition(config, run_id="resumable")
    assert limited["git"]["complete_tasks"] == 1
    assert limited["git"]["unprocessed_tasks"] == 2
    assert _FakeNVDClient.calls == [("CVE-2025-0001",)]

    store = EvidenceStore(paths.evidence_store_root)
    objects_after_partial = _object_state(store)
    assert objects_after_partial
    completed = run_acquisition(config, run_id="resumable", resume=True)
    assert completed["status"] == "completed"
    assert completed["git"]["complete_tasks"] == 3
    assert completed["git"]["unprocessed_tasks"] == 0
    assert _FakeNVDClient.calls == [("CVE-2025-0001",)]
    # All three references point to the same immutable commit/CVE payloads, so
    # finishing the remaining associations must reuse rather than rewrite CAS.
    assert _object_state(store) == objects_after_partial

    manifest_state = {
        path: (path.stat().st_mtime_ns, path.read_bytes())
        for path in sorted(store.manifests_root.glob("*/*.json"))
    }
    monkeypatch.setattr(acquire_module, "NVDClient", _FailIfFetchedNVDClient)
    repeated = run_acquisition(config, run_id="resumable", resume=True)
    assert repeated["status"] == "completed"
    assert _object_state(store) == objects_after_partial
    assert {
        path: (path.stat().st_mtime_ns, path.read_bytes())
        for path in sorted(store.manifests_root.glob("*/*.json"))
    } == manifest_state

    run_metadata = read_json_object(paths.run_manifest)
    damaged_run_metadata = dict(run_metadata)
    damaged_run_metadata["contract"] = {
        **run_metadata["contract"],
        "allowed_suffixes": [".c"],
    }
    atomic_write_json(paths.run_manifest, damaged_run_metadata)
    with pytest.raises(ValueError, match="contract payload differs"):
        run_acquisition(config, run_id="resumable", resume=True)
    atomic_write_json(paths.run_manifest, run_metadata)

    complete_state_path = next(paths.git_state_root.glob("*/*.json"))
    complete_state = read_json_object(complete_state_path)
    damaged_state = dict(complete_state)
    damaged_state["source_file_evidence_count"] += 1
    atomic_write_json(complete_state_path, damaged_state)
    with pytest.raises(ValueError, match="differs from its Git task"):
        run_acquisition(config, run_id="resumable", resume=True)
    atomic_write_json(complete_state_path, complete_state)

    with monkeypatch.context() as fingerprint_patch:
        fingerprint_patch.setattr(
            acquire_module,
            "_implementation_fingerprint",
            lambda: f"sha256:{'f' * 64}",
        )
        with pytest.raises(ValueError, match="Collector source changed"):
            run_acquisition(config, run_id="resumable", resume=True)

    manifest = next(iter(store.iter_manifests()))
    damaged_ref = manifest.patch_artifact
    assert damaged_ref is not None
    store.object_path(damaged_ref.sha256).write_bytes(b"tampered")
    with pytest.raises(EvidenceObjectError, match="size mismatch|hash mismatch"):
        run_acquisition(config, run_id="resumable", resume=True)


def test_github_short_sha_uses_official_resolution_and_preserves_requested_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_repo, _parent, commit, _payloads = _make_target_repository(tmp_path)
    short = commit[:10]
    source = _make_cvelist_snapshot(
        tmp_path,
        commit,
        github_commit=short,
    )
    _install_local_sources(monkeypatch, source=source, target_repo=target_repo)
    calls: list[tuple[str, str]] = []

    class _FakeGitHubClient:
        def __init__(self, **_kwargs: Any) -> None:
            self.last_response = None

        @property
        def effective_request_interval_seconds(self) -> float:
            return 61.0

        def resolve(self, repository_url: str, requested: str) -> SimpleNamespace:
            calls.append((repository_url, requested))
            return SimpleNamespace(
                resolved_sha=commit,
                raw_response=f"{commit}\n".encode("ascii"),
                request_url=(
                    "https://api.github.com/repos/example/project/commits/"
                    f"{requested}"
                ),
                request_info={
                    "cache_hit": False,
                    "network_attempts": 1,
                    "recorded_at": "2026-08-08T00:00:00Z",
                    "status_code": 200,
                    "authenticated": False,
                    "rate_limit_headers": {"x-ratelimit-remaining": "59"},
                },
            )

    monkeypatch.setattr(acquire_module, "GitHubCommitClient", _FakeGitHubClient)
    config = _config(tmp_path)
    paths = AcquisitionPaths(config.data_root, "short-sha")

    summary = run_acquisition(config, run_id=paths.run_id)

    assert summary["status"] == "completed"
    assert calls == [("https://github.com/example/project.git", short)]
    assert summary["git"]["github_short_sha"]["complete_tasks"] == 1
    assert summary["git"]["github_short_sha"]["permanent_failure_tasks"] == 0
    resolution_rows = read_jsonl(paths.github_resolution_index_jsonl)
    assert len(resolution_rows) == 1
    assert resolution_rows[0]["requested_commit"] == short
    assert resolution_rows[0]["resolved_commit"] == commit
    store = EvidenceStore(paths.evidence_store_root)
    github_manifests = [
        item for item in store.iter_manifests() if item.reference_provider == "github"
    ]
    assert len(github_manifests) == 1
    assert github_manifests[0].requested_commit == short
    assert github_manifests[0].resolved_commit == commit

    resumed = run_acquisition(config, run_id=paths.run_id, resume=True)
    assert resumed["status"] == "completed"
    assert calls == [("https://github.com/example/project.git", short)]
    assert resumed["git"]["kernel_bundle"] is not None

    resolution_path = next(
        paths.github_resolution_state_root.glob("*/*.json")
    )
    resolution_state = read_json_object(resolution_path)
    resolution_path.unlink()
    with pytest.raises(ValueError, match="has no resolution state"):
        run_acquisition(config, run_id=paths.run_id, resume=True)
    atomic_write_json(resolution_path, resolution_state)

    alternate = commit[:-1] + ("0" if commit[-1] != "0" else "1")
    assert alternate != commit and alternate.startswith(short)
    alternate_response = store.put_bytes(
        f"{alternate}\n".encode("ascii"),
        media_type="application/vnd.github.sha",
        encoding="utf-8",
    )
    damaged_resolution = {
        **resolution_state,
        "resolved_commit": alternate,
        "response_artifact": alternate_response.to_dict(),
    }
    atomic_write_json(resolution_path, damaged_resolution)
    with pytest.raises(ValueError, match="differs from REST resolution"):
        run_acquisition(config, run_id=paths.run_id, resume=True)


def test_github_rate_limit_opens_persisted_short_sha_circuit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_repo, _parent, commit, _payloads = _make_target_repository(tmp_path)
    shorts = (commit[:7], commit[:8])
    source = _make_cvelist_snapshot(
        tmp_path,
        commit,
        github_commit=shorts[0],
        extra_github_commits=(shorts[1],),
    )
    _install_local_sources(monkeypatch, source=source, target_repo=target_repo)
    calls: list[tuple[str, str]] = []

    class _RateLimitedGitHubClient:
        def __init__(self, **_kwargs: Any) -> None:
            self.last_response = None

        @property
        def effective_request_interval_seconds(self) -> float:
            return 61.0

        def resolve(self, repository_url: str, requested: str) -> None:
            calls.append((repository_url, requested))
            self.last_response = SimpleNamespace(
                raw_bytes=b'{"message":"rate limit exceeded"}',
                request_url=(
                    "https://api.github.com/repos/example/project/commits/"
                    f"{requested}"
                ),
                network_attempt=1,
                recorded_at="2026-08-08T00:00:00Z",
                status_code=429,
                rate_limit_headers={
                    "retry-after": "120",
                    "x-ratelimit-remaining": "0",
                },
            )
            raise GithubResolutionError(
                "rate_limited",
                "test rate limit",
                retryable=True,
                status_code=429,
                retry_after_seconds=120,
                context={"network_attempts": 1},
            )

    monkeypatch.setattr(
        acquire_module,
        "GitHubCommitClient",
        _RateLimitedGitHubClient,
    )
    config = _config(tmp_path)
    paths = AcquisitionPaths(config.data_root, "short-sha-rate-limit")

    summary = run_acquisition(config, run_id=paths.run_id)

    assert summary["status"] == "incomplete_retryable"
    assert len(calls) == 1
    short_summary = summary["git"]["github_short_sha"]
    assert short_summary["total_tasks"] == 2
    assert short_summary["complete_tasks"] == 0
    assert short_summary["retryable_tasks"] == 1
    assert short_summary["permanent_failure_tasks"] == 0
    assert short_summary["unprocessed_tasks"] == 1
    state = read_json_object(
        next(paths.github_resolution_state_root.glob("*/*.json"))
    )
    assert state["retry_not_before"] is not None

    resumed = run_acquisition(config, run_id=paths.run_id, resume=True)
    assert resumed["status"] == "incomplete_retryable"
    assert len(calls) == 1


def test_prepare_git_batch_prefetches_all_cpp_blobs_in_one_repository_call(
    tmp_path: Path,
) -> None:
    parent = "1" * 40
    commits = ("2" * 40, "3" * 40)
    record_artifact = ArtifactRef(
        sha256="4" * 64,
        size=1,
        media_type="application/json",
        encoding="utf-8",
    )
    tasks = []
    for index, commit in enumerate(commits, start=1):
        repo_url = "https://github.com/example/project.git"
        association = acquire_module.ReferenceAssociation(
            cve_id=f"CVE-2025-{index:04d}",
            date_published="2025-01-01T00:00:00Z",
            record_path=f"cves/2025/0xxx/CVE-2025-{index:04d}.json",
            cve_record_artifact=record_artifact,
            original_url=f"https://github.com/example/project/commit/{commit}",
            provider="github",
            repo_url=repo_url,
            commit=commit,
            containers=("cna",),
            tags=("Patch",),
        )
        tasks.append(
            acquire_module.GitAcquisitionTask(
                task_id=acquire_module._git_task_id(repo_url, commit),
                provider="github",
                repo_url=repo_url,
                requested_commit=commit,
                associations=(association,),
            )
        )

    class _BatchRepository:
        def __init__(self) -> None:
            self.blob_calls: list[tuple[str, ...]] = []
            self.allow_network = True

        def inspect_commit(self, revision: str) -> CommitInspection:
            return CommitInspection(
                requested_commit=revision,
                commit=revision,
                parents=(parent,),
                message="fix",
                file_statuses=(
                    RawFileStatus(
                        parent=parent,
                        status="M",
                        old_path="src/a.c",
                        new_path="src/a.c",
                    ),
                    RawFileStatus(
                        parent=parent,
                        status="M",
                        old_path="docs/readme.txt",
                        new_path="docs/readme.txt",
                    ),
                ),
            )

        def prefetch_blobs(self, specs: Iterable[str]) -> dict[str, str]:
            requested = tuple(specs)
            self.blob_calls.append(requested)
            return {spec: "5" * 40 for spec in requested}

    repository = _BatchRepository()
    prepared, failures = acquire_module._prepare_git_batch(
        repository,  # type: ignore[arg-type]
        tasks,
        config=_config(tmp_path),
        progress=lambda _message: None,
    )

    assert failures == {}
    assert set(prepared) == {task.task_id for task in tasks}
    assert repository.blob_calls == [
        (
            f"{parent}:src/a.c",
            f"{commits[0]}:src/a.c",
            f"{parent}:src/a.c",
            f"{commits[1]}:src/a.c",
        )
    ]
    with pytest.raises(ValueError, match="association differs"):
        replace(
            tasks[0],
            associations=(replace(tasks[0].associations[0], provider="kernel"),),
        ).to_dict()


def test_resume_recovers_acquired_at_from_partial_multi_association_manifests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_repo, _parent, commit, _payloads = _make_target_repository(tmp_path)
    source = _make_cvelist_snapshot(
        tmp_path,
        commit,
        duplicate_github_cve=True,
    )
    _install_local_sources(
        monkeypatch,
        source=source,
        target_repo=target_repo,
    )
    config = _config(tmp_path)
    paths = AcquisitionPaths(config.data_root, "partial-manifest-resume")

    first = run_acquisition(
        config,
        run_id=paths.run_id,
        max_git_tasks=1,
        max_nvd_batches=1,
    )
    assert first["git"]["complete_tasks"] == 1
    state_path = next(paths.git_state_root.glob("*/*.json"))
    original_state = read_json_object(state_path)
    assert len(original_state["evidence_ids"]) == 2
    acquired_at = original_state["acquired_at"]
    store = EvidenceStore(paths.evidence_store_root)
    retained_id, removed_id = original_state["evidence_ids"]
    store.manifest_path(removed_id).unlink()
    state_path.unlink()

    resumed = run_acquisition(
        config,
        run_id=paths.run_id,
        resume=True,
        max_git_tasks=1,
        max_nvd_batches=1,
    )

    assert resumed["git"]["complete_tasks"] == 1
    recovered_state = read_json_object(state_path)
    assert recovered_state["acquired_at"] == acquired_at
    assert recovered_state["evidence_ids"] == [retained_id, removed_id]
    assert {
        store.read_manifest(evidence_id).acquired_at
        for evidence_id in recovered_state["evidence_ids"]
    } == {acquired_at}


def test_local_evidence_store_failure_stops_instead_of_becoming_coverage_gap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_repo, _parent, commit, _payloads = _make_target_repository(tmp_path)
    source = _make_cvelist_snapshot(tmp_path, commit)
    _install_local_sources(
        monkeypatch,
        source=source,
        target_repo=target_repo,
    )
    config = _config(tmp_path)

    def fail_message_write(
        _store: EvidenceStore,
        _text: str,
        *,
        media_type: str,
    ) -> ArtifactRef:
        raise EvidenceObjectError(f"simulated CAS failure for {media_type}")

    monkeypatch.setattr(EvidenceStore, "put_text", fail_message_write)

    with pytest.raises(EvidenceObjectError, match="simulated CAS failure"):
        run_acquisition(
            config,
            run_id="fail-fast-cas",
            max_git_tasks=1,
            max_nvd_batches=1,
        )
    state_paths = list(
        AcquisitionPaths(config.data_root, "fail-fast-cas")
        .git_state_root.glob("*/*.json")
    )
    assert all(
        read_json_object(state_path).get("status") != "permanent_failure"
        for state_path in state_paths
    )


def test_summary_reports_permanent_failures_as_completed_coverage_gaps(
    tmp_path: Path,
) -> None:
    summary = acquire_module._build_summary(
        config=_config(tmp_path),
        run_id="gap-test",
        snapshot_sha="a" * 40,
        discovery={},
        nvd={
            "retryable_batches": 0,
            "unprocessed_batches": 0,
        },
        git={
            "retryable_tasks": 0,
            "unprocessed_tasks": 0,
            "permanent_failure_tasks": 2,
        },
        limited=False,
    )

    assert summary["status"] == "completed_with_gaps"
