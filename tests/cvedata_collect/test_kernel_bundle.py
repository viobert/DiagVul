from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from typing import Sequence

import pytest

import diagvul.collection.kernel_bundle as kernel_bundle
from diagvul.collection.repository import GitRepository
from diagvul.collection.kernel_bundle import (
    KERNEL_STABLE_BUNDLE_URL,
    KERNEL_STABLE_HEADS_REFSPEC,
    KERNEL_STABLE_REPO_URL,
    KernelBundleError,
    KernelBundlePolicy,
    ensure_kernel_stable_repository,
    refresh_kernel_stable_repository,
)


def _git(repo: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _make_bundle(tmp_path: Path) -> tuple[Path, str]:
    source = tmp_path / "source"
    source.mkdir()
    _git(source, "init", "-q", "-b", "main")
    _git(source, "config", "user.name", "Kernel Bundle Tests")
    _git(source, "config", "user.email", "kernel-bundle@example.invalid")
    (source / "sample.c").write_text("int main(void) { return 0; }\n", encoding="utf-8")
    _git(source, "add", "sample.c")
    _git(source, "commit", "-q", "-m", "initial")
    commit = _git(source, "rev-parse", "HEAD")
    bundle = tmp_path / "official.bundle"
    _git(source, "bundle", "create", str(bundle), "--all")
    return bundle, commit


def _option(command: Sequence[str], name: str) -> str:
    index = command.index(name)
    return command[index + 1]


class _CurlFixture:
    def __init__(self, source: Path) -> None:
        self.source = source
        self.commands: list[tuple[str, ...]] = []
        self.fail_first = False

    def __call__(
        self, command: Sequence[str], *, timeout_seconds: int
    ) -> subprocess.CompletedProcess[bytes]:
        assert timeout_seconds < 86_500
        command = tuple(command)
        self.commands.append(command)
        destination = Path(_option(command, "--output"))
        headers = Path(_option(command, "--dump-header"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = self.source.read_bytes()
        offset = destination.stat().st_size if destination.exists() else 0

        if self.fail_first and len(self.commands) == 1:
            destination.write_bytes(payload[: max(1, len(payload) // 2)])
            return subprocess.CompletedProcess(
                command,
                18,
                stdout=b"",
                stderr=b"curl: (18) transfer closed with bytes remaining\n",
            )

        if offset:
            with destination.open("ab") as handle:
                handle.write(payload[offset:])
            status = 206
            response_length = len(payload) - offset
            content_range = f"content-range: bytes {offset}-{len(payload) - 1}/{len(payload)}\r\n"
        else:
            destination.write_bytes(payload)
            status = 200
            response_length = len(payload)
            content_range = ""
        headers.write_text(
            "HTTP/1.1 301 Moved Permanently\r\n"
            "location: https://mirrors.edge.kernel.org/example\r\n\r\n"
            f"HTTP/2 {status}\r\n"
            f"content-length: {response_length}\r\n"
            f"{content_range}"
            "last-modified: Mon, 20 Jul 2026 02:03:04 GMT\r\n"
            'etag: "fixture"\r\n\r\n',
            encoding="iso-8859-1",
        )
        write_out = json.dumps(
            {
                "response_code": status,
                "url_effective": (
                    "https://mirrors.edge.kernel.org/pub/scm/.bundles/"
                    "pub/scm/linux/kernel/git/stable/linux/clone.bundle"
                ),
            }
        ).encode("utf-8")
        return subprocess.CompletedProcess(command, 0, stdout=write_out, stderr=b"")


class _OfflineFetchFixture:
    """Run the asserted official fetch command against a local Git fixture."""

    def __init__(self, source: Path) -> None:
        self.source = source
        self.commands: list[tuple[str, ...]] = []

    def __call__(
        self,
        command: Sequence[str],
        *,
        timeout_seconds: int,
        environment: dict[str, str],
    ) -> subprocess.CompletedProcess[bytes]:
        assert timeout_seconds == 60
        assert environment["GIT_ALLOW_PROTOCOL"] == "https"
        command = tuple(command)
        self.commands.append(command)
        assert command.count(KERNEL_STABLE_REPO_URL) == 1
        translated = list(command)
        translated[translated.index(KERNEL_STABLE_REPO_URL)] = str(self.source)
        local_environment = dict(environment)
        local_environment["GIT_ALLOW_PROTOCOL"] = "file"
        return subprocess.run(
            translated,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=timeout_seconds,
            env=local_environment,
        )


def _fast_policy() -> KernelBundlePolicy:
    return KernelBundlePolicy(
        connect_timeout_seconds=1,
        transfer_timeout_seconds=60,
        max_attempts=3,
        retry_delay_seconds=1,
        git_timeout_seconds=60,
    )


def test_policy_rejects_unbounded_values_and_header_injection() -> None:
    with pytest.raises(ValueError, match="user agent"):
        KernelBundlePolicy(user_agent="research\r\nInjected: yes").validate()
    with pytest.raises(ValueError, match="max_attempts"):
        KernelBundlePolicy(max_attempts=11).validate()
    with pytest.raises(ValueError, match="transfer_timeout_seconds"):
        KernelBundlePolicy(transfer_timeout_seconds=0).validate()


def test_download_verifies_bundle_and_atomically_bootstraps_bare_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_bundle, commit = _make_bundle(tmp_path)
    fake_curl = _CurlFixture(source_bundle)
    monkeypatch.setattr(kernel_bundle, "_invoke_curl", fake_curl)
    cache = tmp_path / "cache"

    result = ensure_kernel_stable_repository(cache, policy=_fast_policy())

    assert result.bundle_path.read_bytes() == source_bundle.read_bytes()
    assert result.content_length_bytes == source_bundle.stat().st_size
    assert result.sha256 == hashlib.sha256(source_bundle.read_bytes()).hexdigest()
    assert result.reused_bundle is False
    assert result.reused_repository is False
    assert _git(result.repository_path, "rev-parse", "--is-bare-repository") == "true"
    assert _git(result.repository_path, "remote", "get-url", "origin") == KERNEL_STABLE_REPO_URL
    assert _git(result.repository_path, "rev-parse", "HEAD") == commit
    repository = GitRepository(KERNEL_STABLE_REPO_URL, cache, allow_network=False)
    assert repository.repo_dir == result.repository_path
    assert repository.ensure_commit(commit) == commit

    metadata = json.loads(result.bundle_metadata_path.read_text(encoding="utf-8"))
    assert metadata["source_url"] == KERNEL_STABLE_BUNDLE_URL
    assert metadata["effective_url"].startswith("https://mirrors.edge.kernel.org/")
    assert metadata["content_length_bytes"] == source_bundle.stat().st_size
    assert metadata["last_modified"] == "Mon, 20 Jul 2026 02:03:04 GMT"
    assert metadata["sha256"] == result.sha256

    command = fake_curl.commands[0]
    assert command[-1] == KERNEL_STABLE_BUNDLE_URL
    assert _option(command, "--proto") == "=https"
    assert _option(command, "--proto-redir") == "=https"
    assert _option(command, "--continue-at") == "-"
    assert _option(command, "--retry") == "2"
    assert "--retry-all-errors" in command
    assert _option(command, "--user-agent") == _fast_policy().user_agent
    assert int(_option(command, "--max-time")) == 60


def test_complete_bundle_and_repository_are_strictly_reused_without_curl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_bundle, _ = _make_bundle(tmp_path)
    fake_curl = _CurlFixture(source_bundle)
    monkeypatch.setattr(kernel_bundle, "_invoke_curl", fake_curl)
    cache = tmp_path / "cache"
    first = ensure_kernel_stable_repository(cache, policy=_fast_policy())

    def no_network(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("a complete verified cache must not call curl")

    monkeypatch.setattr(kernel_bundle, "_invoke_curl", no_network)
    second = ensure_kernel_stable_repository(cache, policy=_fast_policy())

    assert second.bundle_path == first.bundle_path
    assert second.repository_path == first.repository_path
    assert second.sha256 == first.sha256
    assert second.reused_bundle is True
    assert second.reused_repository is True


def test_failed_download_preserves_partial_and_next_call_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_bundle, _ = _make_bundle(tmp_path)
    fake_curl = _CurlFixture(source_bundle)
    fake_curl.fail_first = True
    monkeypatch.setattr(kernel_bundle, "_invoke_curl", fake_curl)
    cache = tmp_path / "cache"
    partial = cache / "bundles" / "kernel-stable" / "clone.bundle.part"

    with pytest.raises(KernelBundleError) as caught:
        ensure_kernel_stable_repository(cache, policy=_fast_policy())
    assert caught.value.code == "curl_download_failed"
    first_size = partial.stat().st_size
    assert 0 < first_size < source_bundle.stat().st_size

    result = ensure_kernel_stable_repository(cache, policy=_fast_policy())

    assert not partial.exists()
    assert result.bundle_path.read_bytes() == source_bundle.read_bytes()
    assert len(fake_curl.commands) == 2
    assert _option(fake_curl.commands[1], "--continue-at") == "-"
    metadata = json.loads(result.bundle_metadata_path.read_text(encoding="utf-8"))
    assert metadata["response_code"] == 206
    assert metadata["content_range"].endswith(f"/{source_bundle.stat().st_size}")


def test_bundle_verification_failure_keeps_completed_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    invalid = tmp_path / "not-a-bundle"
    invalid.write_bytes(b"not a Git bundle\n")
    fake_curl = _CurlFixture(invalid)
    monkeypatch.setattr(kernel_bundle, "_invoke_curl", fake_curl)
    cache = tmp_path / "cache"

    with pytest.raises(KernelBundleError) as caught:
        ensure_kernel_stable_repository(cache, policy=_fast_policy())

    assert caught.value.code == "git_command_failed"
    assert (cache / "bundles/kernel-stable/clone.bundle.part").read_bytes() == invalid.read_bytes()
    assert not (cache / "bundles/kernel-stable/clone.bundle").exists()


def test_tampered_bundle_and_repository_origin_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_bundle, _ = _make_bundle(tmp_path)
    fake_curl = _CurlFixture(source_bundle)
    monkeypatch.setattr(kernel_bundle, "_invoke_curl", fake_curl)
    cache = tmp_path / "cache"
    result = ensure_kernel_stable_repository(cache, policy=_fast_policy())

    _git(result.repository_path, "remote", "set-url", "origin", "https://example.invalid/linux.git")
    with pytest.raises(KernelBundleError) as caught:
        ensure_kernel_stable_repository(cache, policy=_fast_policy())
    assert caught.value.code == "kernel_origin_mismatch"

    _git(result.repository_path, "remote", "set-url", "origin", KERNEL_STABLE_REPO_URL)
    with result.bundle_path.open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(KernelBundleError) as caught:
        ensure_kernel_stable_repository(cache, policy=_fast_policy())
    assert caught.value.code == "bundle_size_mismatch"


def test_single_official_heads_refresh_is_incremental_non_destructive_and_json_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_bundle, bundle_commit = _make_bundle(tmp_path)
    fake_curl = _CurlFixture(source_bundle)
    monkeypatch.setattr(kernel_bundle, "_invoke_curl", fake_curl)
    result = ensure_kernel_stable_repository(
        tmp_path / "cache", policy=_fast_policy()
    )
    source = tmp_path / "source"
    (source / "sample.c").write_text(
        "int main(void) { return 1; }\n", encoding="utf-8"
    )
    _git(source, "add", "sample.c")
    _git(source, "commit", "-q", "-m", "post-bundle update")
    new_commit = _git(source, "rev-parse", "HEAD")
    _git(source, "tag", "must-not-be-fetched")

    stale_ref = "refs/remotes/cvedata-collect-kernel-stable/retired"
    _git(result.repository_path, "update-ref", stale_ref, bundle_commit)
    fake_fetch = _OfflineFetchFixture(source)
    monkeypatch.setattr(kernel_bundle, "_invoke_kernel_fetch", fake_fetch)
    monkeypatch.setenv("DIAGVUL_TEST_SECRET", "must-never-appear-in-provenance")

    provenance = refresh_kernel_stable_repository(
        result.repository_path, policy=_fast_policy()
    )

    serialized = json.dumps(provenance, sort_keys=True)
    assert "must-never-appear-in-provenance" not in serialized
    assert provenance["source_url"] == KERNEL_STABLE_REPO_URL
    assert provenance["refspec"] == KERNEL_STABLE_HEADS_REFSPEC
    assert provenance["started_at"].endswith("Z")
    assert provenance["completed_at"].endswith("Z")
    assert provenance["fetch"]["operation"] == "git fetch"
    assert provenance["fetch"]["atomic"] is True
    assert provenance["fetch"]["jobs"] == 1
    assert provenance["fetch"]["tags"] is False
    assert provenance["fetch"]["recurse_submodules"] is False
    assert provenance["fetch"]["prune"] is False
    assert provenance["fetch"]["returncode"] == 0
    assert len(provenance["fetch"]["stdout_sha256"]) == 64
    assert len(fake_fetch.commands) == 1

    command = fake_fetch.commands[0]
    assert command.count("fetch") == 1
    assert "--atomic" in command
    assert "--no-tags" in command
    assert "--no-recurse-submodules" in command
    assert "--no-prune" in command
    assert "--no-prune-tags" in command
    assert "--jobs=1" in command
    assert command[-2:] == (KERNEL_STABLE_REPO_URL, KERNEL_STABLE_HEADS_REFSPEC)

    main_ref = "refs/remotes/cvedata-collect-kernel-stable/main"
    assert _git(result.repository_path, "rev-parse", main_ref) == new_commit
    assert _git(result.repository_path, "rev-parse", stale_ref) == bundle_commit
    assert _git(result.repository_path, "rev-parse", "HEAD") == bundle_commit
    tag = subprocess.run(
        [
            "git",
            "--git-dir",
            str(result.repository_path),
            "show-ref",
            "--verify",
            "--quiet",
            "refs/tags/must-not-be-fetched",
        ],
        check=False,
    )
    assert tag.returncode == 1
    assert provenance["before"]["fetched_heads"] == {stale_ref: bundle_commit}
    assert provenance["after"]["fetched_heads"][main_ref] == new_commit
    assert provenance["changes"]["created_refs"] == [main_ref]
    assert provenance["changes"]["updated_refs"] == []
    assert provenance["after"]["object_store"]["total_object_count"] > (
        provenance["before"]["object_store"]["total_object_count"]
    )


def test_refresh_failure_is_explicit_single_attempt_and_does_not_record_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_bundle, _ = _make_bundle(tmp_path)
    monkeypatch.setattr(kernel_bundle, "_invoke_curl", _CurlFixture(source_bundle))
    result = ensure_kernel_stable_repository(
        tmp_path / "cache", policy=_fast_policy()
    )
    calls: list[tuple[str, ...]] = []

    def fail_fetch(
        command: Sequence[str],
        *,
        timeout_seconds: int,
        environment: dict[str, str],
    ) -> subprocess.CompletedProcess[bytes]:
        del timeout_seconds, environment
        calls.append(tuple(command))
        return subprocess.CompletedProcess(
            command,
            128,
            stdout=b"",
            stderr=b"fatal: Authorization: Bearer fixture-secret",
        )

    monkeypatch.setattr(kernel_bundle, "_invoke_kernel_fetch", fail_fetch)

    with pytest.raises(KernelBundleError) as caught:
        refresh_kernel_stable_repository(
            result.repository_path, policy=_fast_policy()
        )

    assert caught.value.code == "kernel_refresh_failed"
    assert len(calls) == 1
    assert caught.value.context["source_url"] == KERNEL_STABLE_REPO_URL
    assert caught.value.context["refspec"] == KERNEL_STABLE_HEADS_REFSPEC
    assert caught.value.context["returncode"] == 128
    assert "fixture-secret" not in json.dumps(caught.value.context)


def test_refresh_rejects_nonofficial_origin_before_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_bundle, _ = _make_bundle(tmp_path)
    monkeypatch.setattr(kernel_bundle, "_invoke_curl", _CurlFixture(source_bundle))
    result = ensure_kernel_stable_repository(
        tmp_path / "cache", policy=_fast_policy()
    )
    _git(
        result.repository_path,
        "remote",
        "set-url",
        "origin",
        "https://example.invalid/not-official.git",
    )

    def unexpected_fetch(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("invalid repositories must not reach the network seam")

    monkeypatch.setattr(kernel_bundle, "_invoke_kernel_fetch", unexpected_fetch)
    with pytest.raises(KernelBundleError) as caught:
        refresh_kernel_stable_repository(
            result.repository_path, policy=_fast_policy()
        )
    assert caught.value.code == "kernel_origin_mismatch"
