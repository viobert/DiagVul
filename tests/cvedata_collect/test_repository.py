from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

from diagvul.collection.repository import (
    FileChangeSummary,
    GitRepository,
    RepositoryError,
    canonical_trailer_from_message,
    configure_git_fetch_interval,
    parse_commit_url,
)


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _local_repository(tmp_path: Path) -> tuple[Path, str, str]:
    repo = tmp_path / "source"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Collector Tests")
    _git(repo, "config", "user.email", "collector-tests@example.invalid")
    source = repo / "sample.c"
    source.write_text("int value(void) {\n    return 0;\n}\n", encoding="utf-8")
    _git(repo, "add", "sample.c")
    _git(repo, "commit", "-q", "-m", "initial")
    parent = _git(repo, "rev-parse", "HEAD")
    source.write_text("int value(void) {\n    return 1;\n}\n", encoding="utf-8")
    _git(repo, "commit", "-qam", "fix return value")
    fix = _git(repo, "rev-parse", "HEAD")
    return repo, parent, fix


def _merge_repository(tmp_path: Path) -> tuple[Path, str, str, str]:
    repo = tmp_path / "merge-source"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "Collector Tests")
    _git(repo, "config", "user.email", "collector-tests@example.invalid")
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-q", "-m", "base")

    _git(repo, "checkout", "-q", "-b", "feature")
    (repo / "feature.txt").write_text("feature\n", encoding="utf-8")
    _git(repo, "add", "feature.txt")
    _git(repo, "commit", "-q", "-m", "feature work")
    feature = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "-q", "main")
    (repo / "main.txt").write_text("main\n", encoding="utf-8")
    _git(repo, "add", "main.txt")
    _git(repo, "commit", "-q", "-m", "main work")
    main = _git(repo, "rev-parse", "HEAD")
    _git(
        repo,
        "merge",
        "-q",
        "--no-ff",
        "feature",
        "-m",
        "merge feature\n\nPreserve the complete merge message.",
    )
    merge = _git(repo, "rev-parse", "HEAD")
    return repo, main, feature, merge


@pytest.mark.parametrize(
    "url, provider, repo_url",
    [
        (
            f"https://github.com/org/repo/commit/{'a' * 40}",
            "github",
            "https://github.com/org/repo.git",
        ),
        (
            f"https://gitlab.com/group/sub/repo/-/commit/{'b' * 40}",
            "gitlab",
            "https://gitlab.com/group/sub/repo.git",
        ),
        (
            f"https://git.kernel.org/stable/c/{'c' * 40}",
            "kernel",
            "https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git",
        ),
    ],
)
def test_parse_supported_commit_urls(url: str, provider: str, repo_url: str) -> None:
    reference = parse_commit_url(url)
    assert reference.provider == provider
    assert reference.repo_url == repo_url


@pytest.mark.parametrize(
    "url, code",
    [
        (f"http://github.com/org/repo/commit/{'a' * 40}", "unsupported_commit_url"),
        (f"https://example.com/org/repo/commit/{'a' * 40}", "unsupported_host"),
        (f"https://github.com/org/repo/commit/{'a' * 40}?x=1", "unsupported_commit_url"),
        ("https://github.com/org/repo/commit/not-a-sha", "invalid_commit_sha"),
    ],
)
def test_parse_commit_url_fails_closed(url: str, code: str) -> None:
    with pytest.raises(RepositoryError) as caught:
        parse_commit_url(url)
    assert caught.value.code == code


def test_canonical_trailer_requires_unambiguous_explicit_evidence() -> None:
    sha = "a" * 40
    trailer = canonical_trailer_from_message(f"Fix issue\n\n[ Upstream commit {sha} ]\n")
    assert trailer is not None
    assert trailer.kind == "upstream_commit"
    assert trailer.target == sha
    with pytest.raises(RepositoryError) as caught:
        canonical_trailer_from_message(
            f"Upstream commit {'a' * 40}\nUpstream commit {'b' * 40}\n"
        )
    assert caught.value.code == "ambiguous_canonical_commit"


def test_local_git_evidence_reads_parent_blobs_and_patch_without_network(
    tmp_path: Path,
) -> None:
    repo, parent, fix = _local_repository(tmp_path)
    accessor = GitRepository(
        repo.resolve().as_uri(),
        tmp_path / "cache",
        allow_local=True,
    )
    evidence = accessor.load_commit_evidence(fix, include_suffixes={".c"})

    assert evidence.info.commit == fix
    assert evidence.info.parent == parent
    assert len(evidence.changes) == 1
    assert evidence.changes[0].path == "sample.c"
    assert len(evidence.files) == 1
    assert "return 0" in evidence.files[0].old_blob
    assert "return 1" in evidence.files[0].new_blob
    assert "@@" in evidence.files[0].patch
    assert accessor.ensure_commit(fix[:12]) == fix


def test_prefetch_commits_deduplicates_and_resolves_full_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, parent, fix = _local_repository(tmp_path)
    monkeypatch.setattr(
        "diagvul.collection.repository._GIT_FETCH_MIN_INTERVAL_SECONDS", 0.0
    )
    accessor = GitRepository(
        repo.resolve().as_uri(),
        tmp_path / "cache",
        allow_local=True,
    )

    resolved = accessor.prefetch_commits([fix[:12], parent, fix[:12]])

    assert resolved == {fix[:12]: fix, parent: parent}
    assert accessor.prefetch_commits([fix[:12], parent]) == resolved


def test_repository_instance_caches_validated_initialization_and_resolutions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _, fix = _local_repository(tmp_path)
    cache = tmp_path / "cache"
    accessor = GitRepository(repo.resolve().as_uri(), cache, allow_local=True)
    accessor.ensure_commit(fix)
    original_run = accessor._run
    initialization_probes = 0
    resolution_probes = 0

    def counted_run(
        args: object, **kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        nonlocal initialization_probes, resolution_probes
        arguments = tuple(str(item) for item in args)  # type: ignore[arg-type]
        if arguments[:2] == ("rev-parse", "--is-bare-repository") or arguments[
            :3
        ] == ("remote", "get-url", "origin"):
            initialization_probes += 1
        if arguments[:2] == ("rev-parse", "--verify"):
            resolution_probes += 1
        return original_run(arguments, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(accessor, "_run", counted_run)

    assert accessor.ensure_commit(fix) == fix
    assert accessor.ensure_commit(fix[:12]) == fix
    assert accessor.ensure_commit(fix[:12]) == fix
    assert accessor.prefetch_commits([fix, fix[:12]]) == {
        fix: fix,
        fix[:12]: fix,
    }
    assert initialization_probes == 0
    assert resolution_probes == 1

    # Caches are deliberately instance-local.  A new accessor revalidates the
    # existing bare repository and origin before trusting it.
    second = GitRepository(repo.resolve().as_uri(), cache, allow_local=True)
    second_original_run = second._run
    second_initialization_probes = 0

    def count_second_initialization(
        args: object, **kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        nonlocal second_initialization_probes
        arguments = tuple(str(item) for item in args)  # type: ignore[arg-type]
        if arguments[:2] == ("rev-parse", "--is-bare-repository") or arguments[
            :3
        ] == ("remote", "get-url", "origin"):
            second_initialization_probes += 1
        return second_original_run(arguments, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(second, "_run", count_second_initialization)
    assert second.ensure_commit(fix) == fix
    assert second_initialization_probes == 2


def test_network_disabled_repository_reads_only_prepopulated_objects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, parent, fix = _local_repository(tmp_path)
    cache = tmp_path / "cache"
    online = GitRepository(repo.resolve().as_uri(), cache, allow_local=True)
    online.prefetch_commits([fix])
    blob_specs = [f"{parent}:sample.c", f"{fix}:sample.c"]
    online.prefetch_blobs(blob_specs)
    offline = GitRepository(
        repo.resolve().as_uri(),
        cache,
        allow_local=True,
        allow_network=False,
    )

    def forbidden_network_slot() -> None:
        raise AssertionError("offline reads must not enter the network rate gate")

    monkeypatch.setattr(
        "diagvul.collection.repository._git_fetch_slot", forbidden_network_slot
    )

    assert offline.prefetch_commits([fix[:12], parent]) == {
        fix[:12]: fix,
        parent: parent,
    }
    resolved_blobs = offline.prefetch_blobs(blob_specs)
    assert set(resolved_blobs) == {f"{parent}:sample.c", f"{fix}:sample.c"}
    inspection = offline.inspect_commit(fix)
    assert inspection.commit == fix
    assert offline.read_blob_bytes(fix, "sample.c") == (
        b"int value(void) {\n    return 1;\n}\n"
    )
    patch = offline.read_commit_patch_bytes(fix, paths=["sample.c"])
    assert b"return 0" in patch
    assert b"return 1" in patch


def test_network_disabled_repository_fails_closed_for_missing_objects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _, fix = _local_repository(tmp_path)
    cache = tmp_path / "cache"
    online = GitRepository(repo.resolve().as_uri(), cache, allow_local=True)
    online.prefetch_commits([fix])
    offline = GitRepository(
        repo.resolve().as_uri(),
        cache,
        allow_local=True,
        allow_network=False,
    )

    def forbidden_network_slot() -> None:
        raise AssertionError("missing offline objects must not enter the network rate gate")

    monkeypatch.setattr(
        "diagvul.collection.repository._git_fetch_slot", forbidden_network_slot
    )

    with pytest.raises(RepositoryError) as missing_commit:
        offline.prefetch_commits(["f" * 40])
    assert missing_commit.value.code == "commit_missing_local"

    with pytest.raises(RepositoryError) as missing_blob:
        offline.prefetch_blobs(["e" * 40])
    assert missing_blob.value.code == "blob_missing_local"

    with pytest.raises(RepositoryError) as unreadable_blob:
        offline.read_blob_bytes(fix, "absent.c")
    assert unreadable_blob.value.code == "blob_missing_local"

    with pytest.raises(RepositoryError) as explicit_fetch:
        offline._run(
            ["-c", "fetch.negotiationAlgorithm=noop", "fetch", "origin"],
            check=False,
        )
    assert explicit_fetch.value.code == "network_disabled"


def test_network_disabled_repository_requires_an_existing_cache(
    tmp_path: Path,
) -> None:
    repo, _, fix = _local_repository(tmp_path)
    accessor = GitRepository(
        repo.resolve().as_uri(),
        tmp_path / "empty-cache",
        allow_local=True,
        allow_network=False,
    )

    with pytest.raises(RepositoryError) as caught:
        accessor.ensure_commit(fix)

    assert caught.value.code == "repository_cache_missing"
    assert not accessor.repo_dir.exists()


def test_prefetch_blobs_resolves_path_specs_and_cached_object_ids_without_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _, fix = _local_repository(tmp_path)
    accessor = GitRepository(
        repo.resolve().as_uri(),
        tmp_path / "cache",
        allow_local=True,
    )
    accessor.ensure_commit(fix)
    blob = _git(repo, "rev-parse", f"{fix}:sample.c")
    original_run = accessor._run
    local_checks: list[tuple[str, ...]] = []

    def guarded_run(args: object, **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        arguments = tuple(str(item) for item in args)  # type: ignore[arg-type]
        assert "fetch" not in arguments
        if arguments[0] == "cat-file" or (
            arguments[0] == "rev-parse" and "--verify" in arguments
        ):
            assert kwargs.get("disable_lazy_fetch") is True
            local_checks.append(arguments)
        return original_run(arguments, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(accessor, "_run", guarded_run)
    resolved = accessor.prefetch_blobs(
        [f"{fix[:12]}:sample.c", blob, f"{fix[:12]}:sample.c"]
    )

    assert resolved == {f"{fix}:sample.c": blob, blob: blob}
    assert any(args[:2] == ("cat-file", "-t") for args in local_checks)


def test_prefetch_blobs_uses_one_explicit_filtered_fetch_with_oid_stdin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _, fix = _local_repository(tmp_path)
    payload = b"unreferenced blob fetched explicitly\n"
    untracked = repo / "untracked.bin"
    untracked.write_bytes(payload)
    blob = _git(repo, "hash-object", "-w", "untracked.bin")
    accessor = GitRepository(
        repo.resolve().as_uri(),
        tmp_path / "cache",
        allow_local=True,
    )
    accessor.ensure_commit(fix)
    original_run = accessor._run
    fetch_calls: list[tuple[tuple[str, ...], dict[str, object]]] = []

    def simulated_run(
        args: object, **kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        arguments = tuple(str(item) for item in args)  # type: ignore[arg-type]
        if "fetch" in arguments:
            fetch_calls.append((arguments, dict(kwargs)))
            written = original_run(
                ["hash-object", "-w", "--stdin"],
                input_bytes=payload,
            ).stdout.decode("ascii").strip()
            assert written == blob
            return subprocess.CompletedProcess(arguments, 0, b"", b"")
        return original_run(arguments, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(accessor, "_run", simulated_run)
    resolved = accessor.prefetch_blobs([blob, blob])

    assert resolved == {blob: blob}
    assert len(fetch_calls) == 1
    arguments, kwargs = fetch_calls[0]
    assert arguments == (
        "-c",
        "fetch.negotiationAlgorithm=noop",
        "fetch",
        "origin",
        "--no-tags",
        "--no-write-fetch-head",
        "--recurse-submodules=no",
        "--filter=blob:none",
        "--stdin",
    )
    assert kwargs["input_bytes"] == f"{blob}\n".encode("ascii")
    assert kwargs["disable_lazy_fetch"] is True


def test_prefetch_blobs_rejects_remote_that_ignores_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _, fix = _local_repository(tmp_path)
    blob = "f" * 40
    accessor = GitRepository(
        repo.resolve().as_uri(),
        tmp_path / "cache",
        allow_local=True,
    )
    accessor.ensure_commit(fix)
    original_run = accessor._run

    def unsupported_filter_run(
        args: object, **kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        arguments = tuple(str(item) for item in args)  # type: ignore[arg-type]
        if "fetch" in arguments:
            return subprocess.CompletedProcess(
                arguments,
                0,
                b"",
                b"warning: filtering not recognized by server, ignoring\n",
            )
        return original_run(arguments, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(accessor, "_run", unsupported_filter_run)
    with pytest.raises(RepositoryError) as caught:
        accessor.prefetch_blobs([blob])
    assert caught.value.code == "blob_filter_unsupported"


def test_prefetch_blobs_verifies_fetched_objects_and_blob_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _, fix = _local_repository(tmp_path)
    accessor = GitRepository(
        repo.resolve().as_uri(),
        tmp_path / "cache",
        allow_local=True,
    )
    accessor.ensure_commit(fix)

    with pytest.raises(RepositoryError) as non_blob:
        accessor.prefetch_blobs([fix])
    assert non_blob.value.code == "object_not_blob"

    missing_blob = "e" * 40
    original_run = accessor._run

    def successful_but_empty_fetch(
        args: object, **kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        arguments = tuple(str(item) for item in args)  # type: ignore[arg-type]
        if "fetch" in arguments:
            return subprocess.CompletedProcess(arguments, 0, b"", b"")
        return original_run(arguments, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(accessor, "_run", successful_but_empty_fetch)
    with pytest.raises(RepositoryError) as missing:
        accessor.prefetch_blobs([missing_blob])
    assert missing.value.code == "blob_missing_after_fetch"


def test_git_run_accepts_bytes_stdin(tmp_path: Path) -> None:
    repo, _, fix = _local_repository(tmp_path)
    accessor = GitRepository(
        repo.resolve().as_uri(),
        tmp_path / "cache",
        allow_local=True,
    )
    accessor.ensure_commit(fix)
    payload = b"payload\n"
    (repo / "stdin-payload.bin").write_bytes(payload)

    result = accessor._run(["hash-object", "--stdin"], input_bytes=payload)

    expected = _git(repo, "hash-object", "stdin-payload.bin")
    assert result.stdout.decode("ascii").strip() == expected


def test_git_fetch_interval_configuration_fails_closed() -> None:
    with pytest.raises(ValueError, match="between 1 and 3600"):
        configure_git_fetch_interval(0.5)
    configure_git_fetch_interval(1.5)


def test_local_repository_requires_explicit_test_opt_in(tmp_path: Path) -> None:
    repo, _, _ = _local_repository(tmp_path)
    with pytest.raises(RepositoryError) as caught:
        GitRepository(repo.resolve().as_uri(), tmp_path / "cache")
    assert caught.value.code == "unsupported_repository_url"


def test_added_file_has_no_single_modified_path() -> None:
    summary = FileChangeSummary(status="A", old_path=None, new_path="new.c")
    with pytest.raises(RepositoryError) as caught:
        _ = summary.path
    assert caught.value.code == "non_modified_file"


def test_raw_inspection_accepts_root_and_preserves_requested_commit(
    tmp_path: Path,
) -> None:
    repo, root, _ = _local_repository(tmp_path)
    accessor = GitRepository(
        repo.resolve().as_uri(), tmp_path / "cache", allow_local=True
    )

    inspection = accessor.inspect_commit(root)
    abbreviated = accessor.inspect_commit(root[:12])

    assert inspection.requested_commit == root
    assert inspection.commit == root
    assert abbreviated.requested_commit == root[:12]
    assert abbreviated.commit == root
    assert inspection.parents == ()
    assert inspection.message == "initial\n"
    assert [
        (item.parent, item.status, item.old_path, item.new_path)
        for item in inspection.file_statuses
    ] == [(None, "A", None, "sample.c")]
    patch = accessor.read_commit_patch_bytes(root)
    assert b"diff --git a/sample.c b/sample.c" in patch
    assert b"+int value(void)" in patch


def test_raw_inspection_accepts_merge_and_reports_each_parent_status(
    tmp_path: Path,
) -> None:
    repo, main, feature, merge = _merge_repository(tmp_path)
    accessor = GitRepository(
        repo.resolve().as_uri(), tmp_path / "cache", allow_local=True
    )

    first = accessor.inspect_commit(merge)
    second = accessor.inspect_commit(merge)

    assert first == second
    assert first.commit == merge
    assert first.parents == (main, feature)
    assert first.message == "merge feature\n\nPreserve the complete merge message.\n"
    statuses = {
        (item.parent, item.status, item.old_path, item.new_path)
        for item in first.file_statuses
    }
    assert statuses == {
        (main, "A", None, "feature.txt"),
        (feature, "A", None, "main.txt"),
    }
    patch = accessor.read_commit_patch_bytes(merge)
    assert b"feature.txt" in patch
    assert b"main.txt" in patch

    # The original pair-building API remains intentionally strict.
    with pytest.raises(RepositoryError) as caught:
        accessor.read_commit(merge)
    assert caught.value.code == "merge_commit"


def test_raw_inspection_preserves_non_utf8_commit_message_bytes(
    tmp_path: Path,
) -> None:
    repo, _parent, fix = _local_repository(tmp_path)
    tree = _git(repo, "rev-parse", f"{fix}^{{tree}}")
    raw_commit = (
        f"tree {tree}\n"
        f"parent {fix}\n"
        "author Raw Bytes <raw@example.invalid> 1700000000 +0000\n"
        "committer Raw Bytes <raw@example.invalid> 1700000000 +0000\n"
        "\n"
    ).encode("ascii") + b"raw \xff message\n"
    created = subprocess.run(
        ["git", "-C", str(repo), "hash-object", "-t", "commit", "-w", "--stdin"],
        input=raw_commit,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    ).stdout.decode("ascii").strip()
    _git(repo, "update-ref", "refs/heads/non-utf8-message", created)
    accessor = GitRepository(
        repo.resolve().as_uri(), tmp_path / "cache", allow_local=True
    )

    inspection = accessor.inspect_commit(created)

    assert inspection.commit == created
    assert inspection.message == b"raw \xff message\n"


def test_raw_blob_reader_is_binary_safe_and_validates_tree_paths(
    tmp_path: Path,
) -> None:
    repo, _, _ = _local_repository(tmp_path)
    payload = b"\x00\xff\x10binary\n"
    (repo / "payload.bin").write_bytes(payload)
    _git(repo, "add", "payload.bin")
    _git(repo, "commit", "-q", "-m", "add binary evidence")
    commit = _git(repo, "rev-parse", "HEAD")
    accessor = GitRepository(
        repo.resolve().as_uri(), tmp_path / "cache", allow_local=True
    )

    assert accessor.read_blob_bytes(commit, "payload.bin") == payload
    assert accessor.read_blob_bytes(commit, "payload.bin") == payload
    with pytest.raises(RepositoryError) as caught:
        accessor.read_blob_bytes(commit, "../payload.bin")
    assert caught.value.code == "invalid_repository_path"


def test_raw_blob_and_full_patch_keep_configured_size_limits(
    tmp_path: Path,
) -> None:
    repo, _, fix = _local_repository(tmp_path)
    blob_limited = GitRepository(
        repo.resolve().as_uri(),
        tmp_path / "blob-cache",
        allow_local=True,
        max_blob_bytes=1,
    )
    with pytest.raises(RepositoryError) as caught_blob:
        blob_limited.read_blob_bytes(fix, "sample.c")
    assert caught_blob.value.code == "blob_too_large"

    patch_limited = GitRepository(
        repo.resolve().as_uri(),
        tmp_path / "patch-cache",
        allow_local=True,
        max_patch_bytes=1,
    )
    with pytest.raises(RepositoryError) as caught_patch:
        patch_limited.read_commit_patch_bytes(fix)
    assert caught_patch.value.code == "patch_too_large"


def test_patch_reader_uses_only_literal_selected_paths(tmp_path: Path) -> None:
    repo, _, _ = _local_repository(tmp_path)
    literal = repo / "literal[1].c"
    wildcard_match = repo / "literal1.c"
    notes = repo / "notes.txt"
    literal.write_text("int literal = 0;\n", encoding="utf-8")
    wildcard_match.write_text("int wildcard = 0;\n", encoding="utf-8")
    notes.write_text("old note\n", encoding="utf-8")
    _git(repo, "add", "literal[1].c", "literal1.c", "notes.txt")
    _git(repo, "commit", "-q", "-m", "add path fixtures")
    literal.write_text("int literal = 1;\n", encoding="utf-8")
    wildcard_match.write_text("int wildcard = 1;\n", encoding="utf-8")
    notes.write_text("new note\n", encoding="utf-8")
    _git(repo, "commit", "-qam", "change all path fixtures")
    commit = _git(repo, "rev-parse", "HEAD")
    accessor = GitRepository(
        repo.resolve().as_uri(), tmp_path / "cache", allow_local=True
    )

    patch = accessor.read_commit_patch_bytes(commit, paths=["literal[1].c"])

    assert b"literal[1].c" in patch
    assert b"literal1.c" not in patch
    assert b"notes.txt" not in patch


@pytest.mark.parametrize(
    "path",
    ["src//file.c", "./file.c", "src/file.c/", "src/../file.c", "bad\0path.c"],
)
def test_patch_reader_rejects_noncanonical_paths_before_repository_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    repo, _, fix = _local_repository(tmp_path)
    accessor = GitRepository(
        repo.resolve().as_uri(), tmp_path / "cache", allow_local=True
    )

    def unexpected_repository_access(_revision: str) -> str:
        raise AssertionError("invalid paths must fail before repository access")

    monkeypatch.setattr(accessor, "_ensure_commit_unlocked", unexpected_repository_access)
    with pytest.raises(RepositoryError) as caught:
        accessor.read_commit_patch_bytes(fix, paths=[path])
    assert caught.value.code == "invalid_repository_path"


def test_patch_reader_rejects_a_single_string_as_the_paths_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _, fix = _local_repository(tmp_path)
    accessor = GitRepository(
        repo.resolve().as_uri(), tmp_path / "cache", allow_local=True
    )

    def unexpected_repository_access(_revision: str) -> str:
        raise AssertionError("invalid paths must fail before repository access")

    monkeypatch.setattr(accessor, "_ensure_commit_unlocked", unexpected_repository_access)
    with pytest.raises(RepositoryError) as caught:
        accessor.read_commit_patch_bytes(fix, paths="sample.c")
    assert caught.value.code == "invalid_repository_paths"


def test_bounded_git_stdout_stops_after_the_first_overflow_byte(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    fake_git = fake_bin / "git"
    fake_git.write_text(
        "#!/usr/bin/env python3\n"
        "import os\n"
        "while True:\n"
        "    os.write(1, b'x' * 65536)\n",
        encoding="utf-8",
    )
    fake_git.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ['PATH']}")
    accessor = GitRepository(
        (tmp_path / "unused-source").resolve().as_uri(),
        tmp_path / "cache",
        allow_local=True,
    )

    with pytest.raises(RepositoryError) as caught:
        accessor._run_bounded_stdout(
            ["emit"],
            max_bytes=17,
            overflow_code="test_overflow",
            overflow_message="test output is too large",
        )

    assert caught.value.code == "test_overflow"
    assert caught.value.context == {"size_at_least": 18, "limit": 17}


def test_bounded_git_stdout_deadline_survives_an_inherited_open_pipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    fake_git = fake_bin / "git"
    fake_git.write_text(
        "#!/usr/bin/env python3\n"
        "import os\n"
        "import time\n"
        "if os.fork() == 0:\n"
        "    time.sleep(2)\n"
        "    os._exit(0)\n"
        "os._exit(0)\n",
        encoding="utf-8",
    )
    fake_git.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ['PATH']}")
    accessor = GitRepository(
        (tmp_path / "unused-source").resolve().as_uri(),
        tmp_path / "cache",
        allow_local=True,
        timeout_seconds=1,
    )

    with pytest.raises(RepositoryError) as caught:
        accessor._run_bounded_stdout(
            ["hold-stdout-open"],
            max_bytes=1,
            overflow_code="test_overflow",
            overflow_message="test output is too large",
        )

    assert caught.value.code == "git_timeout"


def test_raw_inspection_keeps_non_c_files_and_does_not_follow_trailers(
    tmp_path: Path,
) -> None:
    repo, _, upstream = _local_repository(tmp_path)
    (repo / "notes.txt").write_text("evidence\n", encoding="utf-8")
    _git(repo, "add", "notes.txt")
    _git(
        repo,
        "commit",
        "-q",
        "-m",
        f"backport metadata\n\n[ Upstream commit {upstream} ]",
    )
    requested = _git(repo, "rev-parse", "HEAD")
    accessor = GitRepository(
        repo.resolve().as_uri(), tmp_path / "cache", allow_local=True
    )

    inspection = accessor.inspect_commit(requested)

    assert inspection.commit == requested
    assert inspection.commit != upstream
    assert f"[ Upstream commit {upstream} ]" in inspection.message
    assert any(item.new_path == "notes.txt" for item in inspection.file_statuses)
