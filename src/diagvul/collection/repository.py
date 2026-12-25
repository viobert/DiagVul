"""Strict commit-reference parsing and read-only Git evidence collection.

This module intentionally uses the Git transport instead of scraping forge HTML.
Only commit URLs from the explicitly supported official forge hosts are accepted.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import os
import re
import selectors
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable, Iterator
from urllib.parse import parse_qs, unquote, urlsplit


_GIT_SHA = re.compile(r"(?:[0-9a-fA-F]{7,40}|[0-9a-fA-F]{64})")
_UPSTREAM_TRAILER = re.compile(
    r"(?im)^[ \t]*\[?[ \t]*upstream[ \t]+commit[ \t]+"
    r"(?P<sha>[0-9a-f]{7,40}|[0-9a-f]{64})"
    r"(?:[ \t]*\])?[ \t]*\.?[ \t]*$"
)
_CHERRY_PICK_TRAILER = re.compile(
    r"(?im)^[ \t]*\(?[ \t]*cherry[ -]picked[ \t]+from[ \t]+commit[ \t]+"
    r"(?P<sha>[0-9a-f]{7,40}|[0-9a-f]{64})"
    r"[ \t]*\)?[ \t]*$"
)
_REMOTE_REPO_PATHS = {
    "github.com": re.compile(r"/[^/]+/[^/]+\.git"),
    "gitlab.com": re.compile(r"/(?:[^/]+/)+[^/]+\.git"),
    "git.kernel.org": re.compile(r"/pub/scm/(?:[^/]+/)+[^/]+\.git"),
}
_GIT_FETCH_MIN_INTERVAL_SECONDS = 1.0
_GIT_FETCH_LOCK = threading.Lock()
_LAST_GIT_FETCH_COMPLETED_AT: float | None = None
_EXPLICIT_NETWORK_GIT_COMMANDS = frozenset(
    {"clone", "fetch", "ls-remote", "pull", "push"}
)


def configure_git_fetch_interval(seconds: float) -> None:
    """Configure the process-wide minimum gap between remote Git operations.

    Acquisition is intentionally single-process.  A process-wide gate prevents
    separate repository accessors from accidentally multiplying request rate.
    The value may be changed only while no fetch slot is active.
    """

    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise ValueError("Git fetch interval must be a number.")
    value = float(seconds)
    if not 1.0 <= value <= 3_600.0:
        raise ValueError("Git fetch interval must be between 1 and 3600 seconds.")
    global _GIT_FETCH_MIN_INTERVAL_SECONDS
    with _GIT_FETCH_LOCK:
        _GIT_FETCH_MIN_INTERVAL_SECONDS = value


@contextlib.contextmanager
def _git_fetch_slot() -> Iterator[None]:
    """Serialize remote Git fetches and leave a small host-friendly gap."""

    global _LAST_GIT_FETCH_COMPLETED_AT
    with _GIT_FETCH_LOCK:
        if _LAST_GIT_FETCH_COMPLETED_AT is not None:
            remaining = _GIT_FETCH_MIN_INTERVAL_SECONDS - (
                time.monotonic() - _LAST_GIT_FETCH_COMPLETED_AT
            )
            if remaining > 0:
                time.sleep(remaining)
        try:
            yield
        finally:
            _LAST_GIT_FETCH_COMPLETED_AT = time.monotonic()


class RepositoryError(RuntimeError):
    """A typed, auditable repository rejection or retrieval failure."""

    def __init__(self, code: str, message: str, **context: object) -> None:
        super().__init__(message)
        self.code = code
        self.context = context


@dataclass(frozen=True)
class CommitReference:
    original_url: str
    provider: str
    repo_url: str
    commit: str


@dataclass(frozen=True)
class CommitInfo:
    commit: str
    parent: str
    message: str


@dataclass(frozen=True)
class FileChangeSummary:
    status: str
    old_path: str | None
    new_path: str | None

    @property
    def path(self) -> str:
        if self.old_path != self.new_path or self.old_path is None:
            raise RepositoryError(
                "non_modified_file",
                "A single path is available only for an in-place modification.",
                status=self.status,
                old_path=self.old_path,
                new_path=self.new_path,
            )
        return self.old_path


@dataclass(frozen=True)
class GitFileChange:
    status: str
    old_path: str
    new_path: str
    old_blob: str
    new_blob: str
    patch: str


@dataclass(frozen=True)
class CommitEvidence:
    info: CommitInfo
    changes: tuple[FileChangeSummary, ...]
    files: tuple[GitFileChange, ...]


@dataclass(frozen=True)
class RawFileStatus:
    """One path status relative to a specific parent, or to the empty root."""

    parent: str | None
    status: str
    old_path: str | None
    new_path: str | None


@dataclass(frozen=True)
class CommitInspection:
    """Uninterpreted commit metadata fixed to the caller's requested object id."""

    requested_commit: str
    commit: str
    parents: tuple[str, ...]
    message: str | bytes
    file_statuses: tuple[RawFileStatus, ...]


@dataclass(frozen=True)
class CanonicalTrailer:
    kind: str
    target: str
    evidence: str


@dataclass(frozen=True)
class CanonicalHop:
    source: str
    target: str
    kind: str
    evidence: str


@dataclass(frozen=True)
class CanonicalResolution:
    requested_commit: str
    canonical_commit: str
    hops: tuple[CanonicalHop, ...]

    @property
    def is_backport(self) -> bool:
        return bool(self.hops)


def _validated_sha(value: str, *, field: str = "commit") -> str:
    normalized = str(value).strip().lower()
    if _GIT_SHA.fullmatch(normalized) is None:
        raise RepositoryError(
            "invalid_commit_sha",
            f"{field} must be a 7-40 or 64 character hexadecimal Git object id.",
            value=value,
        )
    return normalized


def _strict_https_url(url: str) -> tuple[str, str, str]:
    parsed = urlsplit(str(url).strip())
    if parsed.scheme != "https" or not parsed.hostname:
        raise RepositoryError(
            "unsupported_commit_url",
            "Commit references must be absolute HTTPS URLs.",
            url=url,
        )
    try:
        port = parsed.port
    except ValueError as exc:
        raise RepositoryError(
            "unsupported_commit_url",
            "Commit URL contains an invalid port.",
            url=url,
        ) from exc
    if parsed.username or parsed.password or port not in (None, 443):
        raise RepositoryError(
            "unsupported_commit_url",
            "Credentials and non-default ports are not accepted in commit URLs.",
            url=url,
        )
    if parsed.fragment:
        raise RepositoryError(
            "unsupported_commit_url",
            "Commit URL fragments are not accepted.",
            url=url,
        )
    if unquote(parsed.path) != parsed.path:
        raise RepositoryError(
            "unsupported_commit_url",
            "Percent-encoded commit URL paths are not accepted.",
            url=url,
        )
    return parsed.hostname.lower(), parsed.path.rstrip("/"), parsed.query


def parse_commit_url(url: str) -> CommitReference:
    """Parse one supported forge commit URL without following redirects.

    Supported forms are GitHub ``/owner/repo/commit/SHA``, GitLab
    ``/namespace/repo/-/commit/SHA``, kernel.org cgit ``...git/commit/?id=SHA``,
    and the Linux CNA shorthand ``https://git.kernel.org/stable/c/SHA``.
    """

    host, path, query = _strict_https_url(url)
    parts = [part for part in path.split("/") if part]

    if host == "github.com":
        if query:
            raise RepositoryError(
                "unsupported_commit_url",
                "GitHub commit URLs may not contain query parameters.",
                url=url,
            )
        if len(parts) != 4 or parts[2] != "commit":
            raise RepositoryError(
                "unsupported_commit_url",
                "Unsupported GitHub commit URL shape.",
                url=url,
            )
        owner, repo, _, raw_sha = parts
        if repo.endswith(".git"):
            repo = repo[:-4]
        if not owner or not repo:
            raise RepositoryError("unsupported_commit_url", "Empty GitHub repository path.", url=url)
        raw_sha = re.sub(r"\.(?:patch|diff)$", "", raw_sha, flags=re.IGNORECASE)
        sha = _validated_sha(raw_sha)
        return CommitReference(
            original_url=url,
            provider="github",
            repo_url=f"https://github.com/{owner}/{repo}.git",
            commit=sha,
        )

    if host == "gitlab.com":
        if query:
            raise RepositoryError(
                "unsupported_commit_url",
                "GitLab commit URLs may not contain query parameters.",
                url=url,
            )
        try:
            marker = len(parts) - 3
            valid_shape = parts[marker : marker + 2] == ["-", "commit"]
        except (IndexError, ValueError):
            valid_shape = False
            marker = -1
        if not valid_shape or marker < 2 or len(parts) != marker + 3:
            raise RepositoryError(
                "unsupported_commit_url",
                "Unsupported GitLab commit URL shape.",
                url=url,
            )
        repo_parts = parts[:marker]
        repo_parts[-1] = repo_parts[-1].removesuffix(".git")
        if any(not part for part in repo_parts):
            raise RepositoryError("unsupported_commit_url", "Empty GitLab repository path.", url=url)
        raw_sha = re.sub(r"\.(?:patch|diff)$", "", parts[-1], flags=re.IGNORECASE)
        sha = _validated_sha(raw_sha)
        return CommitReference(
            original_url=url,
            provider="gitlab",
            repo_url=f"https://gitlab.com/{'/'.join(repo_parts)}.git",
            commit=sha,
        )

    if host == "git.kernel.org":
        if len(parts) == 3 and parts[:2] == ["stable", "c"]:
            if query:
                raise RepositoryError(
                    "unsupported_commit_url",
                    "Linux stable shorthand URLs may not contain query parameters.",
                    url=url,
                )
            sha = _validated_sha(parts[2])
            return CommitReference(
                original_url=url,
                provider="kernel",
                repo_url=(
                    "https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git"
                ),
                commit=sha,
            )

        if "commit" not in parts:
            raise RepositoryError(
                "unsupported_commit_url",
                "Unsupported kernel.org commit URL shape.",
                url=url,
            )
        marker = len(parts) - 1
        if parts[marker] != "commit" or marker < 1:
            raise RepositoryError(
                "unsupported_commit_url",
                "Unsupported kernel.org commit URL shape.",
                url=url,
            )
        repo_path = "/" + "/".join(parts[:marker])
        if not repo_path.startswith("/pub/scm/") or not repo_path.endswith(".git"):
            raise RepositoryError(
                "unsupported_commit_url",
                "kernel.org commit URL does not identify a public cgit repository.",
                url=url,
            )
        params = parse_qs(query, keep_blank_values=True)
        ids = params.get("id") or []
        if len(ids) != 1:
            raise RepositoryError(
                "unsupported_commit_url",
                "kernel.org cgit commit URLs must contain exactly one id parameter.",
                url=url,
            )
        sha = _validated_sha(ids[0])
        return CommitReference(
            original_url=url,
            provider="kernel",
            repo_url=f"https://git.kernel.org{repo_path}",
            commit=sha,
        )

    raise RepositoryError(
        "unsupported_host",
        "Commit URL host is not supported.",
        url=url,
        host=host,
    )


def canonical_trailer_from_message(message: str) -> CanonicalTrailer | None:
    """Return an explicit upstream/cherry-pick target, never a date-based guess."""

    matches: list[CanonicalTrailer] = []
    for kind, pattern in (
        ("upstream_commit", _UPSTREAM_TRAILER),
        ("cherry_pick", _CHERRY_PICK_TRAILER),
    ):
        for match in pattern.finditer(message):
            matches.append(
                CanonicalTrailer(
                    kind=kind,
                    target=_validated_sha(match.group("sha"), field="canonical target"),
                    evidence=match.group(0).strip(),
                )
            )
    targets = {item.target for item in matches}
    if len(targets) > 1:
        raise RepositoryError(
            "ambiguous_canonical_commit",
            "Commit message names multiple distinct upstream commits.",
            targets=sorted(targets),
        )
    if not matches:
        return None
    # Prefer the semantically stronger explicit upstream marker when both agree.
    return next((item for item in matches if item.kind == "upstream_commit"), matches[0])


def _validate_tree_path(path: str) -> str:
    value = str(path)
    parsed = PurePosixPath(value)
    if (
        not value
        or "\0" in value
        or parsed.is_absolute()
        or parsed.as_posix() != value
        or any(part in {"", ".", ".."} for part in parsed.parts)
    ):
        raise RepositoryError(
            "invalid_repository_path",
            "Git tree paths must be non-empty canonical relative POSIX paths.",
            path=path,
        )
    return value


class GitRepository:
    """A bounded, prompt-free, serial accessor for one cached bare repository."""

    def __init__(
        self,
        repo_url: str,
        cache_root: Path,
        *,
        timeout_seconds: int = 120,
        max_blob_bytes: int = 8 * 1024 * 1024,
        max_patch_bytes: int = 16 * 1024 * 1024,
        allow_local: bool = False,
        allow_network: bool = True,
    ) -> None:
        if not 1 <= int(timeout_seconds) <= 600:
            raise ValueError("timeout_seconds must be between 1 and 600")
        if max_blob_bytes <= 0 or max_patch_bytes <= 0:
            raise ValueError("Git output size limits must be positive")
        if not isinstance(allow_network, bool):
            raise ValueError("allow_network must be a boolean")
        self.repo_url = self._validate_repo_url(repo_url, allow_local=allow_local)
        self.cache_root = Path(cache_root).resolve()
        self.timeout_seconds = int(timeout_seconds)
        self.max_blob_bytes = int(max_blob_bytes)
        self.max_patch_bytes = int(max_patch_bytes)
        self.allow_network = allow_network
        self._initialized = False
        self._resolved_commits: dict[str, str] = {}
        digest = hashlib.sha256(self.repo_url.encode("utf-8")).hexdigest()
        basename = Path(urlsplit(self.repo_url).path).name.removesuffix(".git") or "repo"
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", basename)[:48]
        self.repo_dir = self.cache_root / "repositories" / f"{safe_name}-{digest[:16]}.git"
        self.lock_path = self.cache_root / "locks" / f"{digest}.lock"

    @staticmethod
    def _validate_repo_url(repo_url: str, *, allow_local: bool) -> str:
        parsed = urlsplit(str(repo_url).strip())
        if allow_local and parsed.scheme == "file" and parsed.path and not parsed.netloc:
            return parsed.geturl()
        if parsed.scheme != "https" or parsed.hostname not in _REMOTE_REPO_PATHS:
            raise RepositoryError(
                "unsupported_repository_url",
                "Repository URL is not an allowed HTTPS forge repository.",
                repo_url=repo_url,
            )
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise RepositoryError(
                "unsupported_repository_url",
                "Repository URLs may not contain credentials, query, or fragment components.",
                repo_url=repo_url,
            )
        host = parsed.hostname.lower()
        path = parsed.path.rstrip("/")
        if _REMOTE_REPO_PATHS[host].fullmatch(path) is None:
            raise RepositoryError(
                "unsupported_repository_url",
                "Repository URL path does not match the supported forge shape.",
                repo_url=repo_url,
            )
        return f"https://{host}{path}"

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _run(
        self,
        args: Iterable[str],
        *,
        use_repo: bool = True,
        check: bool = True,
        disable_lazy_fetch: bool = False,
        input_bytes: bytes | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        if input_bytes is not None and not isinstance(input_bytes, bytes):
            raise TypeError("input_bytes must be bytes or None")
        arguments = tuple(str(item) for item in args)
        operation = self._git_operation(arguments)
        if not self.allow_network and operation in _EXPLICIT_NETWORK_GIT_COMMANDS:
            raise RepositoryError(
                "network_disabled",
                "Explicit Git network operations are disabled for this repository.",
                operation=operation,
                repo_url=self.repo_url,
            )
        command = ["git"]
        if use_repo:
            command.extend(["--git-dir", str(self.repo_dir)])
        command.extend(arguments)
        env = os.environ.copy()
        env.update(
            {
                "GIT_TERMINAL_PROMPT": "0",
                "GIT_ASKPASS": "/bin/false",
                "GIT_LITERAL_PATHSPECS": "1",
                "LC_ALL": "C",
            }
        )
        if disable_lazy_fetch or not self.allow_network:
            env["GIT_NO_LAZY_FETCH"] = "1"
        if not self.allow_network:
            # ``GIT_NO_LAZY_FETCH`` is the precise control on newer Git
            # versions.  An empty protocol allowlist is an independent,
            # older-version-compatible backstop: even if a promisor lookup is
            # attempted, no transport helper is permitted to leave the host.
            env["GIT_ALLOW_PROTOCOL"] = ""
        try:
            result = subprocess.run(
                command,
                stdin=subprocess.DEVNULL if input_bytes is None else None,
                input=input_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout_seconds,
                check=False,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            raise RepositoryError(
                "git_timeout",
                f"Git command exceeded {self.timeout_seconds} seconds.",
                operation=arguments[0] if arguments else "unknown",
            ) from exc
        if check and result.returncode != 0:
            error = result.stderr.decode("utf-8", errors="replace")[-4000:].strip()
            raise RepositoryError(
                "git_command_failed",
                "Git command failed without interactive fallback.",
                operation=arguments[0] if arguments else "unknown",
                returncode=result.returncode,
                stderr=error,
            )
        return result

    @staticmethod
    def _git_operation(arguments: tuple[str, ...]) -> str:
        """Return the Git subcommand after the small global-option set we use."""

        index = 0
        while index < len(arguments):
            argument = arguments[index]
            if argument == "-c":
                index += 2
                continue
            if argument.startswith("-c") and len(argument) > 2:
                index += 1
                continue
            if argument.startswith("-"):
                index += 1
                continue
            return argument
        return "unknown"

    def _run_bounded_stdout(
        self,
        args: Iterable[str],
        *,
        max_bytes: int,
        overflow_code: str,
        overflow_message: str,
        disable_lazy_fetch: bool = True,
    ) -> bytes:
        """Run Git while enforcing the stdout bound during production."""

        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("max_bytes must be a non-negative integer")
        arguments = tuple(str(item) for item in args)
        operation = self._git_operation(arguments)
        if not self.allow_network and operation in _EXPLICIT_NETWORK_GIT_COMMANDS:
            raise RepositoryError(
                "network_disabled",
                "Explicit Git network operations are disabled for this repository.",
                operation=operation,
                repo_url=self.repo_url,
            )
        command = ["git", "--git-dir", str(self.repo_dir), *arguments]
        env = os.environ.copy()
        env.update(
            {
                "GIT_TERMINAL_PROMPT": "0",
                "GIT_ASKPASS": "/bin/false",
                "GIT_LITERAL_PATHSPECS": "1",
                "LC_ALL": "C",
            }
        )
        if disable_lazy_fetch or not self.allow_network:
            env["GIT_NO_LAZY_FETCH"] = "1"
        if not self.allow_network:
            env["GIT_ALLOW_PROTOCOL"] = ""
        # Keep at most ``max_bytes`` of retained output.  Each read asks for at
        # most the remaining capacity plus one byte, so detecting overflow
        # cannot transiently allocate an unrelated 1 MiB chunk on top of a
        # nearly-full (potentially very large) result buffer.
        output = bytearray()
        deadline = time.monotonic() + self.timeout_seconds
        with tempfile.TemporaryFile() as stderr_handle:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=stderr_handle,
                env=env,
            )
            if process.stdout is None:
                process.kill()
                process.wait()
                raise AssertionError("Git stdout pipe was not created.")
            selector = selectors.DefaultSelector()
            try:
                selector.register(process.stdout, selectors.EVENT_READ)
                reached_stdout_eof = False
                while not reached_stdout_eof:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        process.kill()
                        process.wait()
                        raise RepositoryError(
                            "git_timeout",
                            f"Git command exceeded {self.timeout_seconds} seconds.",
                            operation=arguments[0] if arguments else "unknown",
                        )
                    events = selector.select(timeout=min(remaining, 1.0))
                    if not events:
                        # Do not call a blocking read merely because the Git
                        # parent exited: a descendant may still hold stdout
                        # open.  The deadline must remain effective in that
                        # case as well.
                        continue
                    for _key, _mask in events:
                        available = max_bytes - len(output)
                        read_size = min(64 * 1024, available + 1)
                        chunk = os.read(process.stdout.fileno(), read_size)
                        if not chunk:
                            reached_stdout_eof = True
                            break
                        observed_size = len(output) + len(chunk)
                        if observed_size > max_bytes:
                            process.kill()
                            process.wait()
                            raise RepositoryError(
                                overflow_code,
                                overflow_message,
                                size_at_least=observed_size,
                                limit=max_bytes,
                            )
                        output.extend(chunk)
                remaining = max(0.001, deadline - time.monotonic())
                try:
                    returncode = process.wait(timeout=remaining)
                except subprocess.TimeoutExpired as exc:
                    process.kill()
                    process.wait()
                    raise RepositoryError(
                        "git_timeout",
                        f"Git command exceeded {self.timeout_seconds} seconds.",
                        operation=arguments[0] if arguments else "unknown",
                    ) from exc
            finally:
                selector.close()
                process.stdout.close()
                if process.poll() is None:
                    process.kill()
                    process.wait()
            if returncode != 0:
                # stderr is spooled to disk to avoid a pipe deadlock.  Seek to
                # its tail instead of reading an unbounded diagnostic stream
                # back into memory when reporting a failure.
                stderr_handle.seek(0, os.SEEK_END)
                stderr_size = stderr_handle.tell()
                stderr_handle.seek(max(0, stderr_size - 4000), os.SEEK_SET)
                error = stderr_handle.read(4000).decode("utf-8", errors="replace").strip()
                raise RepositoryError(
                    "git_command_failed",
                    "Git command failed without interactive fallback.",
                    operation=arguments[0] if arguments else "unknown",
                    returncode=returncode,
                    stderr=error,
                )
        return bytes(output)

    def _ensure_initialized_unlocked(self) -> None:
        if self._initialized:
            return
        if not self.repo_dir.exists():
            if not self.allow_network:
                raise RepositoryError(
                    "repository_cache_missing",
                    "Network-disabled repository cache does not exist.",
                    path=str(self.repo_dir),
                    repo_url=self.repo_url,
                )
            self.repo_dir.parent.mkdir(parents=True, exist_ok=True)
            self._run(["init", "--bare", str(self.repo_dir)], use_repo=False)
            self._run(["remote", "add", "origin", self.repo_url])
            self._initialized = True
            return
        probe = self._run(["rev-parse", "--is-bare-repository"], check=False)
        if probe.returncode != 0 or probe.stdout.strip() != b"true":
            raise RepositoryError(
                "invalid_repository_cache",
                "Existing repository cache is not a bare Git repository.",
                path=str(self.repo_dir),
            )
        origin = self._run(["remote", "get-url", "origin"])
        actual = origin.stdout.decode("utf-8", errors="strict").strip()
        if actual != self.repo_url:
            raise RepositoryError(
                "repository_cache_mismatch",
                "Cached origin does not match the requested repository.",
                expected=self.repo_url,
                actual=actual,
            )
        self._initialized = True

    def _resolve_local_unlocked(self, revision: str) -> str | None:
        cache_key = str(revision).strip().lower()
        if _GIT_SHA.fullmatch(cache_key) is not None:
            cached = self._resolved_commits.get(cache_key)
            if cached is not None:
                return cached
        result = self._run(
            ["rev-parse", "--verify", f"{revision}^{{commit}}"],
            check=False,
            disable_lazy_fetch=True,
        )
        if result.returncode != 0:
            return None
        full = result.stdout.decode("ascii", errors="strict").strip().lower()
        resolved = _validated_sha(full, field="resolved commit")
        self._resolved_commits[resolved] = resolved
        if _GIT_SHA.fullmatch(cache_key) is not None:
            self._resolved_commits[cache_key] = resolved
        return resolved

    def _ensure_commit_unlocked(self, revision: str) -> str:
        revision = _validated_sha(revision)
        self._ensure_initialized_unlocked()
        resolved = self._resolve_local_unlocked(revision)
        if resolved is not None:
            return resolved
        if not self.allow_network:
            raise RepositoryError(
                "commit_missing_local",
                "Commit is absent from the network-disabled repository cache.",
                repo_url=self.repo_url,
                revision=revision,
            )
        with _git_fetch_slot():
            fetch = self._run(
                [
                    "fetch",
                    "--no-tags",
                    "--force",
                    "--depth=2",
                    "--filter=blob:none",
                    "origin",
                    revision,
                ],
                check=False,
            )
        if fetch.returncode != 0:
            error = fetch.stderr.decode("utf-8", errors="replace")[-4000:].strip()
            raise RepositoryError(
                "repo_fetch_failed",
                "Unable to fetch the referenced commit from its repository.",
                repo_url=self.repo_url,
                revision=revision,
                stderr=error,
            )
        resolved = self._resolve_local_unlocked(revision)
        if resolved is None:
            # A fetch by object id normally leaves the object at FETCH_HEAD.
            resolved = self._resolve_local_unlocked("FETCH_HEAD")
        if resolved is None or not resolved.startswith(revision):
            raise RepositoryError(
                "commit_missing",
                "Fetched data did not resolve to the requested commit.",
                revision=revision,
                resolved=resolved,
            )
        return resolved

    def ensure_commit(self, revision: str) -> str:
        with self._locked():
            return self._ensure_commit_unlocked(revision)

    def _resolve_local_commits_batch_unlocked(
        self, revisions: Iterable[str]
    ) -> dict[str, str]:
        """Resolve local commits in one Git process without lazy fetching."""

        requested = tuple(dict.fromkeys(_validated_sha(item) for item in revisions))
        resolved: dict[str, str] = {}
        missing: list[str] = []
        for revision in requested:
            cached = self._resolved_commits.get(revision)
            if cached is None:
                missing.append(revision)
            else:
                resolved[revision] = cached
        if missing:
            payload = b"".join(
                f"{revision}^{{commit}}".encode("ascii") + b"\0"
                for revision in missing
            )
            result = self._run(
                [
                    "cat-file",
                    "--batch-check=%(objectname) %(objecttype)",
                    "-Z",
                ],
                check=False,
                disable_lazy_fetch=True,
                input_bytes=payload,
            )
            if result.returncode != 0:
                raise RepositoryError(
                    "git_command_failed",
                    "Git failed while resolving a local commit batch.",
                    repo_url=self.repo_url,
                    returncode=result.returncode,
                    stderr=result.stderr.decode("utf-8", errors="replace")[-4000:].strip(),
                )
            records = result.stdout.split(b"\0")
            if records and records[-1] == b"":
                records.pop()
            if len(records) != len(missing):
                raise RepositoryError(
                    "invalid_commit_metadata",
                    "Git returned an unexpected number of local batch records.",
                    expected=len(missing),
                    actual=len(records),
                )
            unresolved: list[str] = []
            for revision, record in zip(missing, records, strict=True):
                try:
                    fields = record.decode("ascii", errors="strict").split()
                except UnicodeDecodeError as exc:
                    raise RepositoryError(
                        "invalid_commit_metadata",
                        "Git returned non-ASCII local commit metadata.",
                        revision=revision,
                    ) from exc
                if len(fields) != 2 or fields[1] != "commit":
                    unresolved.append(revision)
                    continue
                full = _validated_sha(fields[0], field="resolved commit")
                if len(full) not in {40, 64} or not full.startswith(revision):
                    raise RepositoryError(
                        "invalid_commit_metadata",
                        "Local batch resolution did not match the requested commit.",
                        revision=revision,
                        resolved=full,
                    )
                self._resolved_commits[revision] = full
                self._resolved_commits[full] = full
                resolved[revision] = full
            if unresolved:
                raise RepositoryError(
                    "commit_missing_local",
                    "One or more commits are absent from the network-disabled "
                    "repository cache.",
                    repo_url=self.repo_url,
                    revisions=unresolved,
                )
        return {revision: resolved[revision] for revision in requested}

    def prefetch_commits(self, revisions: Iterable[str]) -> dict[str, str]:
        """Fetch several explicit commit ids in one conservative Git operation.

        The method performs no semantic interpretation.  Callers should use
        bounded batches and split a failed batch to isolate bad references.
        Already cached revisions cause no remote request.
        """

        requested: list[str] = []
        seen: set[str] = set()
        for revision in revisions:
            normalized = _validated_sha(revision)
            if normalized not in seen:
                seen.add(normalized)
                requested.append(normalized)
        if not requested:
            return {}
        with self._locked():
            self._ensure_initialized_unlocked()
            if not self.allow_network:
                return self._resolve_local_commits_batch_unlocked(requested)
            resolved = {
                revision: local
                for revision in requested
                if (local := self._resolve_local_unlocked(revision)) is not None
            }
            missing = [revision for revision in requested if revision not in resolved]
            if missing:
                if not self.allow_network:
                    raise RepositoryError(
                        "commit_missing_local",
                        "One or more commits are absent from the "
                        "network-disabled repository cache.",
                        repo_url=self.repo_url,
                        revisions=missing,
                    )
                fetch_targets = {revision: revision for revision in missing}
                abbreviated = [revision for revision in missing if len(revision) < 40]
                if abbreviated:
                    # Git's upload-pack protocol accepts full object ids, not
                    # arbitrary hexadecimal prefixes.  Resolve an abbreviated
                    # id only when it uniquely matches an advertised ref; do
                    # not guess or silently fetch a similarly named branch.
                    with _git_fetch_slot():
                        advertised = self._run(
                            ["ls-remote", "origin"],
                            check=False,
                        )
                    if advertised.returncode != 0:
                        error = advertised.stderr.decode(
                            "utf-8", errors="replace"
                        )[-4000:].strip()
                        raise RepositoryError(
                            "repo_fetch_failed",
                            "Unable to inspect advertised repository refs.",
                            repo_url=self.repo_url,
                            revisions=abbreviated,
                            stderr=error,
                        )
                    advertised_ids: set[str] = set()
                    for line in advertised.stdout.splitlines():
                        raw_id = line.split(b"\t", 1)[0]
                        try:
                            object_id = raw_id.decode("ascii", errors="strict").lower()
                        except UnicodeDecodeError:
                            continue
                        if len(object_id) in {40, 64} and all(
                            character in "0123456789abcdef" for character in object_id
                        ):
                            advertised_ids.add(object_id)
                    for revision in abbreviated:
                        matches = sorted(
                            object_id
                            for object_id in advertised_ids
                            if object_id.startswith(revision)
                        )
                        if len(matches) != 1:
                            raise RepositoryError(
                                "commit_unavailable",
                                "Abbreviated commit is not a unique advertised ref.",
                                repo_url=self.repo_url,
                                revision=revision,
                                advertised_match_count=len(matches),
                            )
                        fetch_targets[revision] = matches[0]
                # Fetch each object into a stable private ref.  Supplying several
                # bare object ids after ``origin`` is interpreted as a list of
                # remote ref names by Git and fails even for locally advertised
                # commits.  Explicit refspecs make a bounded multi-object fetch
                # deterministic and keep the shallow objects reachable for
                # later resume/verification runs.
                refspecs = [
                    f"+{target}:refs/cvedata_collect/{target}"
                    for target in dict.fromkeys(fetch_targets.values())
                ]
                with _git_fetch_slot():
                    fetch = self._run(
                        [
                            "fetch",
                            "--no-tags",
                            "--force",
                            "--depth=2",
                            "--filter=blob:none",
                            "origin",
                            *refspecs,
                        ],
                        check=False,
                    )
                if fetch.returncode != 0:
                    error = fetch.stderr.decode(
                        "utf-8", errors="replace"
                    )[-4000:].strip()
                    terminal_markers = (
                        "couldn't find remote ref",
                        "not our ref",
                        "unadvertised object",
                        "repository not found",
                        "authentication failed",
                        "access denied",
                    )
                    code = (
                        "commit_unavailable"
                        if any(marker in error.lower() for marker in terminal_markers)
                        else "repo_fetch_failed"
                    )
                    raise RepositoryError(
                        code,
                        "Unable to prefetch one or more referenced commits.",
                        repo_url=self.repo_url,
                        revisions=missing,
                        stderr=error,
                    )
                for revision in missing:
                    local = self._resolve_local_unlocked(revision)
                    if local is None:
                        raise RepositoryError(
                            "commit_missing",
                            "Fetched batch did not make every requested commit readable.",
                            repo_url=self.repo_url,
                            revision=revision,
                        )
                    resolved[revision] = local
            return {revision: resolved[revision] for revision in requested}

    @staticmethod
    def _validated_full_object_id(value: str) -> str:
        normalized = str(value).strip().lower()
        if len(normalized) not in {40, 64} or _GIT_SHA.fullmatch(normalized) is None:
            raise RepositoryError(
                "invalid_blob_object_id",
                "A direct blob object id must be a complete 40 or 64 character hexadecimal id.",
                value=value,
            )
        return normalized

    def _resolve_blob_spec_unlocked(self, spec: str) -> tuple[str, str]:
        """Resolve one caller-facing blob spec without allowing a lazy fetch."""

        value = str(spec)
        if ":" not in value:
            object_id = self._validated_full_object_id(value)
            return object_id, object_id

        revision_value, path_value = value.split(":", 1)
        revision = _validated_sha(revision_value)
        path = _validate_tree_path(path_value)
        commit = self._resolve_local_unlocked(revision)
        if commit is None:
            raise RepositoryError(
                "blob_spec_commit_missing",
                "The commit for a commit:path blob spec must already exist locally.",
                repo_url=self.repo_url,
                revision=revision,
                path=path,
            )
        normalized_spec = f"{commit}:{path}"
        resolved = self._run(
            ["rev-parse", "--verify", normalized_spec],
            check=False,
            disable_lazy_fetch=True,
        )
        if resolved.returncode != 0:
            error = resolved.stderr.decode("utf-8", errors="replace")[-4000:].strip()
            raise RepositoryError(
                "blob_spec_unresolvable",
                "The commit:path spec does not resolve to a Git object locally.",
                repo_url=self.repo_url,
                spec=normalized_spec,
                stderr=error,
            )
        try:
            object_id = self._validated_full_object_id(
                resolved.stdout.decode("ascii", errors="strict").strip()
            )
        except UnicodeDecodeError as exc:
            raise RepositoryError(
                "invalid_blob_object_id",
                "Git returned a non-ASCII object id for a commit:path spec.",
                repo_url=self.repo_url,
                spec=normalized_spec,
            ) from exc
        return normalized_spec, object_id

    def _local_blob_exists_unlocked(self, object_id: str) -> bool:
        """Check an object locally and reject present non-blob objects."""

        probe = self._run(
            ["cat-file", "-t", object_id],
            check=False,
            disable_lazy_fetch=True,
        )
        if probe.returncode != 0:
            return False
        try:
            object_type = probe.stdout.decode("ascii", errors="strict").strip()
        except UnicodeDecodeError as exc:
            raise RepositoryError(
                "invalid_git_object_type",
                "Git returned a non-ASCII object type.",
                object_id=object_id,
            ) from exc
        if object_type != "blob":
            raise RepositoryError(
                "object_not_blob",
                "The requested Git object exists but is not a blob.",
                object_id=object_id,
                object_type=object_type,
            )
        verify = self._run(
            ["cat-file", "-e", object_id],
            check=False,
            disable_lazy_fetch=True,
        )
        if verify.returncode != 0:
            raise RepositoryError(
                "blob_object_invalid",
                "Git reported a blob type but could not verify the local object.",
                object_id=object_id,
            )
        return True

    def prefetch_blobs(self, specs: Iterable[str]) -> dict[str, str]:
        """Explicitly fetch a batch of blobs without implicit lazy retrieval.

        Each item is either ``commit:path`` (the commit and its trees must
        already be local) or a complete SHA-1/SHA-256 object id.  Returned keys
        are normalized to a full commit for path specs and lowercase for direct
        object ids; values are the corresponding full blob ids.
        """

        requested: list[tuple[str, str]] = []
        seen_specs: set[str] = set()
        with self._locked():
            self._ensure_initialized_unlocked()
            for spec in specs:
                normalized_spec, object_id = self._resolve_blob_spec_unlocked(spec)
                if normalized_spec not in seen_specs:
                    seen_specs.add(normalized_spec)
                    requested.append((normalized_spec, object_id))
            if not requested:
                return {}

            unique_ids = tuple(dict.fromkeys(object_id for _, object_id in requested))
            missing_ids = tuple(
                object_id
                for object_id in unique_ids
                if not self._local_blob_exists_unlocked(object_id)
            )
            if missing_ids:
                if not self.allow_network:
                    raise RepositoryError(
                        "blob_missing_local",
                        "One or more blobs are absent from the network-disabled repository cache.",
                        repo_url=self.repo_url,
                        object_ids=missing_ids,
                    )
                stdin = b"".join(
                    object_id.encode("ascii") + b"\n" for object_id in missing_ids
                )
                with _git_fetch_slot():
                    fetch = self._run(
                        [
                            "-c",
                            "fetch.negotiationAlgorithm=noop",
                            "fetch",
                            "origin",
                            "--no-tags",
                            "--no-write-fetch-head",
                            "--recurse-submodules=no",
                            "--filter=blob:none",
                            "--stdin",
                        ],
                        check=False,
                        disable_lazy_fetch=True,
                        input_bytes=stdin,
                    )
                stderr = fetch.stderr.decode("utf-8", errors="replace")[-4000:].strip()
                lowered_error = stderr.lower()
                unsupported_filter_markers = (
                    "filtering not recognized by server",
                    "server does not support filter",
                    "filtering is not supported by the server",
                )
                if any(marker in lowered_error for marker in unsupported_filter_markers):
                    raise RepositoryError(
                        "blob_filter_unsupported",
                        "The repository server ignored or rejected filtered object fetching.",
                        repo_url=self.repo_url,
                        object_ids=missing_ids,
                        stderr=stderr,
                    )
                if fetch.returncode != 0:
                    raise RepositoryError(
                        "blob_fetch_failed",
                        "Unable to explicitly fetch one or more Git blobs.",
                        repo_url=self.repo_url,
                        object_ids=missing_ids,
                        returncode=fetch.returncode,
                        stderr=stderr,
                    )
                unavailable = [
                    object_id
                    for object_id in missing_ids
                    if not self._local_blob_exists_unlocked(object_id)
                ]
                if unavailable:
                    raise RepositoryError(
                        "blob_missing_after_fetch",
                        "The filtered fetch succeeded but did not provide every requested blob.",
                        repo_url=self.repo_url,
                        object_ids=unavailable,
                    )
            return {spec: object_id for spec, object_id in requested}

    def _read_commit_unlocked(self, revision: str) -> CommitInfo:
        commit = self._ensure_commit_unlocked(revision)
        parent_line = self._run(["rev-list", "--parents", "-n", "1", commit])
        values = parent_line.stdout.decode("ascii", errors="strict").strip().split()
        if not values or values[0] != commit:
            raise RepositoryError("invalid_commit_metadata", "Git returned malformed parent metadata.")
        parents = values[1:]
        if not parents:
            raise RepositoryError("root_commit", "Root commits cannot produce a vulnerable parent.", commit=commit)
        if len(parents) != 1:
            raise RepositoryError(
                "merge_commit",
                "Merge commits are rejected because the vulnerable parent is ambiguous.",
                commit=commit,
                parents=parents,
            )
        parent = self._resolve_local_unlocked(parents[0])
        if parent is None:
            raise RepositoryError(
                "parent_commit_missing",
                "The depth-two fetch did not make the vulnerable parent readable.",
                commit=commit,
                parent=parents[0],
            )
        message_bytes = self._run(["show", "-s", "--format=%B", commit]).stdout
        try:
            message = message_bytes.decode("utf-8", errors="strict").rstrip("\n")
        except UnicodeDecodeError as exc:
            raise RepositoryError(
                "commit_message_decode_error",
                "Commit message is not valid UTF-8.",
                commit=commit,
            ) from exc
        return CommitInfo(commit=commit, parent=parent, message=message)

    def _read_raw_commit_unlocked(
        self,
        revision: str,
    ) -> tuple[str, tuple[str, ...], str | bytes]:
        """Read parent headers and the full message without walking Git history."""

        commit = self._ensure_commit_unlocked(revision)
        raw = self._run(["cat-file", "commit", commit]).stdout
        header, separator, message_bytes = raw.partition(b"\n\n")
        if not separator:
            raise RepositoryError(
                "invalid_commit_metadata",
                "Raw Git commit object has no header/message separator.",
                commit=commit,
            )
        parents: list[str] = []
        for line in header.splitlines():
            if not line.startswith(b"parent "):
                continue
            try:
                parent = line.removeprefix(b"parent ").decode(
                    "ascii", errors="strict"
                )
            except UnicodeDecodeError as exc:
                raise RepositoryError(
                    "invalid_commit_metadata",
                    "Raw Git commit parent is not ASCII.",
                    commit=commit,
                ) from exc
            parents.append(_validated_sha(parent, field="parent commit"))
        try:
            message: str | bytes = message_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            # Git commit messages are byte sequences with an optional encoding
            # header, not guaranteed UTF-8 text. Raw acquisition must retain
            # those exact bytes rather than discard an otherwise valid commit.
            message = message_bytes
        return commit, tuple(parents), message

    @staticmethod
    def _parse_name_status(
        output: bytes,
        *,
        commit: str,
    ) -> tuple[FileChangeSummary, ...]:
        fields = output.split(b"\0")
        if fields and fields[-1] == b"":
            fields.pop()
        changes: list[FileChangeSummary] = []
        index = 0
        try:
            while index < len(fields):
                status = fields[index].decode("ascii", errors="strict")
                index += 1
                kind = status[:1]
                if kind in {"R", "C"}:
                    old_path = _validate_tree_path(
                        fields[index].decode("utf-8", errors="strict")
                    )
                    new_path = _validate_tree_path(
                        fields[index + 1].decode("utf-8", errors="strict")
                    )
                    index += 2
                else:
                    path = _validate_tree_path(
                        fields[index].decode("utf-8", errors="strict")
                    )
                    index += 1
                    old_path = None if kind == "A" else path
                    new_path = None if kind == "D" else path
                changes.append(
                    FileChangeSummary(
                        status=status,
                        old_path=old_path,
                        new_path=new_path,
                    )
                )
        except (IndexError, UnicodeDecodeError) as exc:
            raise RepositoryError(
                "invalid_diff_metadata",
                "Git returned malformed name-status output.",
                commit=commit,
            ) from exc
        return tuple(changes)

    def _inspect_commit_unlocked(self, revision: str) -> CommitInspection:
        requested = _validated_sha(revision)
        commit, parents, message = self._read_raw_commit_unlocked(requested)
        statuses: list[RawFileStatus] = []
        if parents:
            for parent in parents:
                # For a network-disabled, bundle-verified object store, the
                # parent identifier comes from the raw commit object itself.
                # The diff command verifies that object while avoiding one
                # extra rev-parse process for every kernel task.
                resolved_parent = (
                    parent
                    if not self.allow_network
                    else self._ensure_commit_unlocked(parent)
                )
                try:
                    output = self._run(
                        [
                            "diff",
                            "--name-status",
                            "-z",
                            "--no-renames",
                            resolved_parent,
                            commit,
                            "--",
                        ]
                    ).stdout
                except RepositoryError:
                    if (
                        not self.allow_network
                        and self._resolve_local_unlocked(parent) is None
                    ):
                        raise RepositoryError(
                            "parent_commit_missing",
                            "Commit parent is absent from the network-disabled "
                            "repository cache.",
                            commit=commit,
                            parent=parent,
                        )
                    raise
                self._resolved_commits[parent] = parent
                statuses.extend(
                    RawFileStatus(
                        parent=resolved_parent,
                        status=change.status,
                        old_path=change.old_path,
                        new_path=change.new_path,
                    )
                    for change in self._parse_name_status(output, commit=commit)
                )
        else:
            output = self._run(
                [
                    "diff-tree",
                    "--root",
                    "--no-commit-id",
                    "--name-status",
                    "-z",
                    "-r",
                    "--no-renames",
                    commit,
                    "--",
                ]
            ).stdout
            statuses.extend(
                RawFileStatus(
                    parent=None,
                    status=change.status,
                    old_path=change.old_path,
                    new_path=change.new_path,
                )
                for change in self._parse_name_status(output, commit=commit)
            )
        return CommitInspection(
            requested_commit=requested,
            commit=commit,
            parents=parents,
            message=message,
            file_statuses=tuple(statuses),
        )

    def inspect_commit(self, revision: str) -> CommitInspection:
        """Inspect root, ordinary, or merge commits without interpreting them."""

        with self._locked():
            return self._inspect_commit_unlocked(revision)

    def read_commit(self, revision: str) -> CommitInfo:
        with self._locked():
            return self._read_commit_unlocked(revision)

    def resolve_canonical(self, revision: str, *, max_hops: int = 8) -> CanonicalResolution:
        if not 1 <= max_hops <= 32:
            raise ValueError("max_hops must be between 1 and 32")
        with self._locked():
            requested = self._ensure_commit_unlocked(revision)
            current = requested
            seen = {current}
            hops: list[CanonicalHop] = []
            for _ in range(max_hops):
                info = self._read_commit_unlocked(current)
                trailer = canonical_trailer_from_message(info.message)
                if trailer is None:
                    return CanonicalResolution(
                        requested_commit=requested,
                        canonical_commit=current,
                        hops=tuple(hops),
                    )
                target = self._ensure_commit_unlocked(trailer.target)
                if target in seen:
                    raise RepositoryError(
                        "canonical_commit_cycle",
                        "Upstream/cherry-pick trailers form a commit cycle.",
                        commits=sorted(seen | {target}),
                    )
                hops.append(
                    CanonicalHop(
                        source=current,
                        target=target,
                        kind=trailer.kind,
                        evidence=trailer.evidence,
                    )
                )
                seen.add(target)
                current = target
        raise RepositoryError(
            "canonical_chain_too_deep",
            "Canonical commit chain exceeds the configured bound.",
            requested_commit=requested,
            max_hops=max_hops,
        )

    def _list_changes_unlocked(self, info: CommitInfo) -> tuple[FileChangeSummary, ...]:
        output = self._run(
            ["diff", "--name-status", "-z", "--no-renames", info.parent, info.commit, "--"]
        ).stdout
        return self._parse_name_status(output, commit=info.commit)

    def list_changes(self, revision: str) -> tuple[FileChangeSummary, ...]:
        with self._locked():
            info = self._read_commit_unlocked(revision)
            return self._list_changes_unlocked(info)

    def _read_blob_bytes_unlocked(self, revision: str, path: str) -> bytes:
        path = _validate_tree_path(path)
        commit = self._ensure_commit_unlocked(revision)
        spec = f"{commit}:{path}"
        size_args = ["cat-file", "-s", spec]
        size_result = self._run(
            size_args,
            check=False,
            disable_lazy_fetch=True,
        )
        if size_result.returncode != 0:
            if not self.allow_network:
                error = size_result.stderr.decode(
                    "utf-8", errors="replace"
                )[-4000:].strip()
                raise RepositoryError(
                    "blob_missing_local",
                    "Blob is unreadable from the network-disabled repository cache.",
                    repo_url=self.repo_url,
                    spec=spec,
                    stderr=error,
                )
            # A blob-filtered repository may need one on-demand object fetch.
            # Keep that transport operation inside the same global rate gate as
            # explicit fetches; the retry then leaves the blob in the cache.
            with _git_fetch_slot():
                size_result = self._run(size_args)
        try:
            size = int(size_result.stdout.strip())
        except ValueError as exc:
            raise RepositoryError("invalid_blob_size", "Git returned a non-integer blob size.", spec=spec) from exc
        if size > self.max_blob_bytes:
            raise RepositoryError(
                "blob_too_large",
                "Source blob exceeds the configured collection limit.",
                spec=spec,
                size=size,
                limit=self.max_blob_bytes,
            )
        content_args = ["cat-file", "blob", spec]
        content_result = self._run(
            content_args,
            check=False,
            disable_lazy_fetch=True,
        )
        if content_result.returncode != 0:
            if not self.allow_network:
                error = content_result.stderr.decode(
                    "utf-8", errors="replace"
                )[-4000:].strip()
                raise RepositoryError(
                    "blob_missing_local",
                    "Blob content is unreadable from the network-disabled repository cache.",
                    repo_url=self.repo_url,
                    spec=spec,
                    stderr=error,
                )
            with _git_fetch_slot():
                content_result = self._run(content_args)
        content = content_result.stdout
        if len(content) != size:
            raise RepositoryError(
                "blob_size_mismatch",
                "Git blob length differs from its declared size.",
                spec=spec,
                expected=size,
                actual=len(content),
            )
        return content

    def read_blob_bytes(self, revision: str, path: str) -> bytes:
        """Return an arbitrary commit:path blob exactly, including binary data."""

        with self._locked():
            return self._read_blob_bytes_unlocked(revision, path)

    def _read_blob_unlocked(self, revision: str, path: str) -> str:
        content = self._read_blob_bytes_unlocked(revision, path)
        commit = self._resolve_local_unlocked(revision) or revision
        spec = f"{commit}:{path}"
        try:
            return content.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise RepositoryError(
                "blob_decode_error",
                "Source blob is not valid UTF-8.",
                spec=spec,
            ) from exc

    def _read_commit_patch_bytes_unlocked(
        self,
        revision: str,
        *,
        paths: Iterable[str] | None = None,
    ) -> bytes:
        requested_commit = _validated_sha(revision)
        selected_paths: tuple[str, ...] | None = None
        if paths is not None:
            if isinstance(paths, (str, bytes)):
                raise RepositoryError(
                    "invalid_repository_paths",
                    "paths must be an iterable of complete Git tree paths, not one string.",
                )
            selected_paths = tuple(
                dict.fromkeys(_validate_tree_path(path) for path in paths)
            )
        # Validate every caller-controlled value before an operation that may
        # access the remote repository.  An explicitly empty selection still
        # verifies the commit, preserving the public method's evidence
        # semantics without running a needless diff.
        commit = self._ensure_commit_unlocked(requested_commit)
        if selected_paths == ():
            return b""
        arguments = [
            "show",
            "--format=",
            "--binary",
            "--full-index",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            "--no-renames",
            "--root",
            "-m",
            commit,
            "--",
        ]
        if selected_paths is not None:
            arguments.extend(selected_paths)
        patch = self._run_bounded_stdout(
            arguments,
            max_bytes=self.max_patch_bytes,
            overflow_code="patch_too_large",
            overflow_message=(
                "Selected commit patch exceeds the configured collection limit."
            ),
            disable_lazy_fetch=True,
        )
        return patch

    def read_commit_patch_bytes(
        self,
        revision: str,
        *,
        paths: Iterable[str] | None = None,
    ) -> bytes:
        """Return a bounded binary-safe patch without implicit network access."""

        with self._locked():
            return self._read_commit_patch_bytes_unlocked(revision, paths=paths)

    def _load_file_change_unlocked(
        self,
        info: CommitInfo,
        summary: FileChangeSummary,
    ) -> GitFileChange:
        if summary.status != "M" or summary.old_path is None or summary.new_path is None:
            raise RepositoryError(
                "non_modified_file",
                "Only in-place modified files can form before/after function pairs.",
                status=summary.status,
                old_path=summary.old_path,
                new_path=summary.new_path,
            )
        if summary.old_path != summary.new_path:
            raise RepositoryError(
                "renamed_file",
                "Renamed files are not supported in the strict initial collector.",
                old_path=summary.old_path,
                new_path=summary.new_path,
            )
        path = summary.old_path
        old_blob = self._read_blob_unlocked(info.parent, path)
        new_blob = self._read_blob_unlocked(info.commit, path)
        patch_bytes = self._run(
            [
                "diff",
                "--unified=0",
                "--no-color",
                "--no-ext-diff",
                "--no-renames",
                info.parent,
                info.commit,
                "--",
                path,
            ]
        ).stdout
        if len(patch_bytes) > self.max_patch_bytes:
            raise RepositoryError(
                "patch_too_large",
                "Per-file patch exceeds the configured collection limit.",
                path=path,
                size=len(patch_bytes),
                limit=self.max_patch_bytes,
            )
        try:
            patch = patch_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise RepositoryError(
                "patch_decode_error",
                "Per-file patch is not valid UTF-8.",
                path=path,
            ) from exc
        return GitFileChange(
            status=summary.status,
            old_path=path,
            new_path=path,
            old_blob=old_blob,
            new_blob=new_blob,
            patch=patch,
        )

    def load_file_change(self, revision: str, summary: FileChangeSummary) -> GitFileChange:
        with self._locked():
            info = self._read_commit_unlocked(revision)
            return self._load_file_change_unlocked(info, summary)

    def load_commit_evidence(
        self,
        revision: str,
        *,
        include_suffixes: Iterable[str] | None = None,
    ) -> CommitEvidence:
        """Load a single-parent commit and selected in-place modified text blobs.

        ``changes`` always reports every file status. ``files`` contains only
        in-place modifications matching ``include_suffixes`` (all when omitted).
        No unsupported status is silently converted into a function pair.
        """

        suffixes = None
        if include_suffixes is not None:
            suffixes = {str(item).lower() for item in include_suffixes}
            if any(not item.startswith(".") for item in suffixes):
                raise ValueError("include_suffixes entries must begin with '.'")
        with self._locked():
            info = self._read_commit_unlocked(revision)
            changes = self._list_changes_unlocked(info)
            selected: list[GitFileChange] = []
            for summary in changes:
                if summary.status != "M" or summary.new_path is None:
                    continue
                if suffixes is not None and Path(summary.new_path).suffix.lower() not in suffixes:
                    continue
                selected.append(self._load_file_change_unlocked(info, summary))
            return CommitEvidence(info=info, changes=changes, files=tuple(selected))
