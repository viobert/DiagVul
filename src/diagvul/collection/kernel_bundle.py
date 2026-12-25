"""Verified bootstrap of the official Linux stable repository clone bundle.

The Linux stable repository is unusually large.  Fetching tens of thousands of
individual commits from an empty cache is both slow and unfriendly to the
public service.  This module downloads kernel.org's official ``clone.bundle``
once, verifies it, and atomically creates the exact bare repository cache used
by :class:`diagvul.collection.repository.GitRepository`.

Only the fixed kernel.org source below is supported.  Redirects are restricted
to HTTPS and their effective URL is retained as acquisition provenance.
"""

from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Iterator, Mapping, Sequence
from urllib.parse import urlsplit
import uuid


KERNEL_STABLE_REPO_URL = (
    "https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git"
)
KERNEL_STABLE_BUNDLE_URL = f"{KERNEL_STABLE_REPO_URL}/clone.bundle"
KERNEL_BUNDLE_SCHEMA_VERSION = "cvedata_collect.kernel_bundle.v1"
KERNEL_REFRESH_SCHEMA_VERSION = "cvedata_collect.kernel_refresh.v1"
KERNEL_REPOSITORY_MARKER = "diagvul.collection.kernel_bundle.json"
KERNEL_STABLE_HEADS_REFSPEC = (
    "+refs/heads/*:refs/remotes/cvedata-collect-kernel-stable/*"
)
DEFAULT_KERNEL_BUNDLE_USER_AGENT = (
    "DiagVul-CVEDataCollect/0.2 (academic research)"
)

_SHA256 = re.compile(r"[0-9a-f]{64}")
_CONTENT_RANGE = re.compile(
    r"bytes\s+(?P<start>\d+)-(?P<end>\d+)/(?P<total>\d+)", re.IGNORECASE
)
_CURL_EXECUTABLE = "curl"
_GIT_EXECUTABLE = "git"


class KernelBundleError(RuntimeError):
    """A typed failure that never silently replaces questionable cache data."""

    def __init__(self, code: str, message: str, **context: object) -> None:
        super().__init__(message)
        self.code = code
        self.context = context


@dataclass(frozen=True, slots=True)
class KernelBundlePolicy:
    """Finite, deliberately conservative transport and verification limits."""

    user_agent: str = DEFAULT_KERNEL_BUNDLE_USER_AGENT
    connect_timeout_seconds: int = 60
    transfer_timeout_seconds: int = 21_600
    max_attempts: int = 4
    retry_delay_seconds: int = 15
    git_timeout_seconds: int = 21_600

    def validate(self) -> None:
        if (
            not isinstance(self.user_agent, str)
            or not self.user_agent.strip()
            or len(self.user_agent) > 512
            or "\r" in self.user_agent
            or "\n" in self.user_agent
        ):
            raise ValueError("Kernel bundle user agent must be a safe non-empty string.")
        _bounded_int(
            self.connect_timeout_seconds,
            "connect_timeout_seconds",
            minimum=1,
            maximum=600,
        )
        _bounded_int(
            self.transfer_timeout_seconds,
            "transfer_timeout_seconds",
            minimum=60,
            maximum=86_400,
        )
        _bounded_int(self.max_attempts, "max_attempts", minimum=1, maximum=10)
        _bounded_int(
            self.retry_delay_seconds,
            "retry_delay_seconds",
            minimum=1,
            maximum=300,
        )
        _bounded_int(
            self.git_timeout_seconds,
            "git_timeout_seconds",
            minimum=60,
            maximum=86_400,
        )


@dataclass(frozen=True, slots=True)
class KernelBundleMetadata:
    """Auditable identity and response metadata for one complete bundle."""

    schema_version: str
    source_url: str
    effective_url: str
    response_code: int
    content_length_bytes: int
    response_content_length_bytes: int | None
    content_range: str | None
    last_modified: str
    etag: str | None
    sha256: str
    downloaded_at: str

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "KernelBundleMetadata":
        expected = {
            "schema_version",
            "source_url",
            "effective_url",
            "response_code",
            "content_length_bytes",
            "response_content_length_bytes",
            "content_range",
            "last_modified",
            "etag",
            "sha256",
            "downloaded_at",
        }
        unknown = sorted(set(raw) - expected)
        missing = sorted(expected - set(raw))
        if unknown or missing:
            raise KernelBundleError(
                "invalid_bundle_metadata",
                "Kernel bundle metadata has an unexpected shape.",
                unknown=unknown,
                missing=missing,
            )
        metadata = cls(**{key: raw[key] for key in expected})
        metadata.validate()
        return metadata

    def validate(self) -> None:
        if self.schema_version != KERNEL_BUNDLE_SCHEMA_VERSION:
            raise KernelBundleError(
                "invalid_bundle_metadata",
                "Unsupported kernel bundle metadata schema.",
                actual=self.schema_version,
                expected=KERNEL_BUNDLE_SCHEMA_VERSION,
            )
        if self.source_url != KERNEL_STABLE_BUNDLE_URL:
            raise KernelBundleError(
                "bundle_source_mismatch",
                "Bundle metadata does not name the fixed official source.",
                actual=self.source_url,
                expected=KERNEL_STABLE_BUNDLE_URL,
            )
        _validate_effective_url(self.effective_url)
        if type(self.response_code) is not int or self.response_code not in {200, 206}:
            raise KernelBundleError(
                "invalid_bundle_metadata",
                "Successful bundle response code must be 200 or 206.",
                response_code=self.response_code,
            )
        if type(self.content_length_bytes) is not int or self.content_length_bytes <= 0:
            raise KernelBundleError(
                "invalid_bundle_metadata",
                "Bundle content length must be a positive integer.",
            )
        if self.response_content_length_bytes is not None and (
            type(self.response_content_length_bytes) is not int
            or self.response_content_length_bytes < 0
        ):
            raise KernelBundleError(
                "invalid_bundle_metadata",
                "HTTP response content length must be null or a non-negative integer.",
            )
        for field, value in (
            ("content_range", self.content_range),
            ("etag", self.etag),
        ):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise KernelBundleError(
                    "invalid_bundle_metadata", f"`{field}` must be null or non-empty."
                )
        if not isinstance(self.last_modified, str) or not self.last_modified.strip():
            raise KernelBundleError(
                "missing_last_modified",
                "The official bundle response did not include Last-Modified.",
            )
        if not isinstance(self.sha256, str) or _SHA256.fullmatch(self.sha256) is None:
            raise KernelBundleError(
                "invalid_bundle_metadata", "Bundle SHA256 is malformed."
            )
        if not isinstance(self.downloaded_at, str):
            raise KernelBundleError(
                "invalid_bundle_metadata", "Bundle acquisition time is malformed."
            )
        try:
            parsed = datetime.fromisoformat(self.downloaded_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise KernelBundleError(
                "invalid_bundle_metadata", "Bundle acquisition time is not ISO-8601."
            ) from exc
        if parsed.tzinfo is None:
            raise KernelBundleError(
                "invalid_bundle_metadata", "Bundle acquisition time lacks a timezone."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class KernelBundleResult:
    """Paths and immutable identity returned to the acquisition orchestrator."""

    bundle_path: Path
    bundle_metadata_path: Path
    repository_path: Path
    sha256: str
    content_length_bytes: int
    reused_bundle: bool
    reused_repository: bool


@dataclass(frozen=True, slots=True)
class _BundlePaths:
    root: Path
    bundle: Path
    partial: Path
    headers_partial: Path
    metadata: Path


def _bounded_int(value: object, field: str, *, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"`{field}` must be an integer in [{minimum}, {maximum}].")
    return value


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def _require_regular_file(path: Path, *, code: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise KernelBundleError(code, "Expected a regular cache file.", path=str(path))


def _validate_effective_url(value: str) -> None:
    if not isinstance(value, str):
        raise KernelBundleError(
            "invalid_effective_url", "Effective bundle URL must be a string."
        )
    parsed = urlsplit(value)
    try:
        port = parsed.port
    except ValueError as exc:
        raise KernelBundleError(
            "invalid_effective_url", "Effective bundle URL has an invalid port."
        ) from exc
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or port not in {None, 443}
        or parsed.fragment
    ):
        raise KernelBundleError(
            "invalid_effective_url",
            "The official bundle may redirect only to a credential-free HTTPS URL.",
            effective_url=value,
        )


def _cache_root(path: Path | str) -> Path:
    value = Path(path).expanduser().resolve()
    if value.exists() and (value.is_symlink() or not value.is_dir()):
        raise KernelBundleError(
            "invalid_cache_root",
            "Kernel bundle cache root must be a directory.",
            path=str(value),
        )
    return value


def kernel_stable_repository_path(cache_root: Path | str) -> Path:
    """Return the same deterministic cache path used by ``GitRepository``."""

    root = _cache_root(cache_root)
    digest = hashlib.sha256(KERNEL_STABLE_REPO_URL.encode("utf-8")).hexdigest()
    return root / "repositories" / f"linux-{digest[:16]}.git"


def _bundle_paths(cache_root: Path) -> _BundlePaths:
    root = cache_root / "bundles" / "kernel-stable"
    return _BundlePaths(
        root=root,
        bundle=root / "clone.bundle",
        partial=root / "clone.bundle.part",
        headers_partial=root / "clone.bundle.headers.part",
        metadata=root / "clone.bundle.metadata.json",
    )


@contextlib.contextmanager
def _cache_lock(cache_root: Path) -> Iterator[None]:
    digest = hashlib.sha256(KERNEL_STABLE_REPO_URL.encode("utf-8")).hexdigest()
    lock_path = cache_root / "locks" / f"{digest}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _git_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(
        {
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_ASKPASS": "/bin/false",
            "LC_ALL": "C",
        }
    )
    return environment


def _run_git(
    arguments: Sequence[str],
    *,
    timeout_seconds: int,
    check: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    command = [_GIT_EXECUTABLE, *(str(item) for item in arguments)]
    try:
        completed = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=timeout_seconds,
            env=_git_environment(),
        )
    except subprocess.TimeoutExpired as exc:
        raise KernelBundleError(
            "git_timeout",
            "Git exceeded the finite kernel bundle timeout.",
            operation=arguments[0] if arguments else "unknown",
            timeout_seconds=timeout_seconds,
        ) from exc
    if check and completed.returncode != 0:
        raise KernelBundleError(
            "git_command_failed",
            "Git failed while verifying or bootstrapping the kernel bundle.",
            operation=arguments[0] if arguments else "unknown",
            returncode=completed.returncode,
            stderr=completed.stderr.decode("utf-8", errors="replace")[-4000:].strip(),
        )
    return completed


def _invoke_curl(
    command: Sequence[str], *, timeout_seconds: int
) -> subprocess.CompletedProcess[bytes]:
    """Small seam kept private so tests can replace curl without network I/O."""

    try:
        return subprocess.run(
            list(command),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=timeout_seconds,
            env={**os.environ, "LC_ALL": "C"},
        )
    except subprocess.TimeoutExpired as exc:
        raise KernelBundleError(
            "curl_timeout",
            "curl exceeded the finite kernel bundle timeout.",
            timeout_seconds=timeout_seconds,
        ) from exc


def _invoke_kernel_fetch(
    command: Sequence[str],
    *,
    timeout_seconds: int,
    environment: Mapping[str, str],
) -> subprocess.CompletedProcess[bytes]:
    """Execute the single bounded network operation used by kernel refreshes."""

    return subprocess.run(
        list(command),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=timeout_seconds,
        env=dict(environment),
    )


def _curl_command(paths: _BundlePaths, policy: KernelBundlePolicy) -> list[str]:
    return [
        _CURL_EXECUTABLE,
        "--location",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--fail",
        "--silent",
        "--show-error",
        "--continue-at",
        "-",
        "--retry",
        str(policy.max_attempts - 1),
        "--retry-all-errors",
        "--retry-delay",
        str(policy.retry_delay_seconds),
        "--retry-max-time",
        str(policy.transfer_timeout_seconds),
        "--connect-timeout",
        str(policy.connect_timeout_seconds),
        "--max-time",
        str(policy.transfer_timeout_seconds),
        "--user-agent",
        policy.user_agent,
        "--dump-header",
        str(paths.headers_partial),
        "--output",
        str(paths.partial),
        "--write-out",
        "%{json}",
        KERNEL_STABLE_BUNDLE_URL,
    ]


def _last_http_headers(path: Path) -> tuple[int, dict[str, str]]:
    _require_regular_file(path, code="missing_response_headers")
    text = path.read_text(encoding="iso-8859-1")
    responses: list[tuple[int, dict[str, str]]] = []
    for block in re.split(r"\r?\n\r?\n", text):
        lines = block.splitlines()
        if not lines or not lines[0].startswith("HTTP/"):
            continue
        status_parts = lines[0].split()
        if len(status_parts) < 2 or not status_parts[1].isdigit():
            continue
        headers: dict[str, str] = {}
        for line in lines[1:]:
            if ":" not in line:
                continue
            name, value = line.split(":", 1)
            headers[name.strip().lower()] = value.strip()
        responses.append((int(status_parts[1]), headers))
    if not responses:
        raise KernelBundleError(
            "invalid_response_headers",
            "curl did not record a parseable HTTP response.",
            path=str(path),
        )
    return responses[-1]


def _parse_curl_json(raw: bytes) -> Mapping[str, Any]:
    try:
        decoded = json.loads(raw.decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise KernelBundleError(
            "invalid_curl_metadata", "curl write-out metadata is not valid JSON."
        ) from exc
    if not isinstance(decoded, Mapping):
        raise KernelBundleError(
            "invalid_curl_metadata", "curl write-out metadata must be an object."
        )
    return decoded


def _metadata_from_download(
    paths: _BundlePaths,
    *,
    curl_info: Mapping[str, Any],
) -> KernelBundleMetadata:
    _require_regular_file(paths.partial, code="missing_bundle_partial")
    response_code, headers = _last_http_headers(paths.headers_partial)
    curl_code = curl_info.get("response_code", curl_info.get("http_code"))
    if type(curl_code) not in {int, float} or int(curl_code) != response_code:
        raise KernelBundleError(
            "response_metadata_mismatch",
            "curl write-out and response headers disagree on the HTTP status.",
            curl_response_code=curl_code,
            header_response_code=response_code,
        )
    if response_code not in {200, 206}:
        raise KernelBundleError(
            "unexpected_http_status",
            "Official kernel bundle download did not finish with HTTP 200/206.",
            response_code=response_code,
        )
    effective_url = curl_info.get("url_effective")
    _validate_effective_url(effective_url)

    response_length: int | None = None
    raw_response_length = headers.get("content-length")
    if raw_response_length is not None:
        try:
            response_length = int(raw_response_length)
        except ValueError as exc:
            raise KernelBundleError(
                "invalid_content_length",
                "Official bundle Content-Length is not an integer.",
                value=raw_response_length,
            ) from exc
        if response_length < 0:
            raise KernelBundleError(
                "invalid_content_length", "Official bundle Content-Length is negative."
            )

    content_range = headers.get("content-range")
    if content_range is not None:
        match = _CONTENT_RANGE.fullmatch(content_range.strip())
        if match is None:
            raise KernelBundleError(
                "invalid_content_range",
                "Official bundle Content-Range is malformed.",
                value=content_range,
            )
        range_start = int(match.group("start"))
        range_end = int(match.group("end"))
        expected_total = int(match.group("total"))
        if (
            response_code != 206
            or range_start > range_end
            or range_end >= expected_total
            or (
                response_length is not None
                and response_length != range_end - range_start + 1
            )
        ):
            raise KernelBundleError(
                "invalid_content_range",
                "Official bundle byte range is inconsistent with its response.",
                value=content_range,
                response_code=response_code,
                response_content_length=response_length,
            )
    elif response_code == 200 and response_length is not None:
        expected_total = response_length
    else:
        raise KernelBundleError(
            "missing_content_length",
            "The completed response does not establish the bundle's total length.",
        )

    actual_size = paths.partial.stat().st_size
    if actual_size != expected_total:
        raise KernelBundleError(
            "bundle_size_mismatch",
            "Downloaded bundle size does not match the official response.",
            expected=expected_total,
            actual=actual_size,
        )
    last_modified = headers.get("last-modified")
    metadata = KernelBundleMetadata(
        schema_version=KERNEL_BUNDLE_SCHEMA_VERSION,
        source_url=KERNEL_STABLE_BUNDLE_URL,
        effective_url=str(effective_url),
        response_code=response_code,
        content_length_bytes=actual_size,
        response_content_length_bytes=response_length,
        content_range=content_range,
        last_modified=last_modified or "",
        etag=headers.get("etag"),
        sha256=_sha256_file(paths.partial),
        downloaded_at=_utc_now(),
    )
    metadata.validate()
    return metadata


def _load_metadata(path: Path) -> KernelBundleMetadata:
    _require_regular_file(path, code="missing_bundle_metadata")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise KernelBundleError(
            "invalid_bundle_metadata", "Kernel bundle metadata is not valid JSON."
        ) from exc
    if not isinstance(raw, Mapping):
        raise KernelBundleError(
            "invalid_bundle_metadata", "Kernel bundle metadata must be an object."
        )
    return KernelBundleMetadata.from_mapping(raw)


def _verify_file_identity(path: Path, metadata: KernelBundleMetadata) -> None:
    _require_regular_file(path, code="missing_bundle")
    actual_size = path.stat().st_size
    if actual_size != metadata.content_length_bytes:
        raise KernelBundleError(
            "bundle_size_mismatch",
            "Cached bundle size differs from its immutable metadata.",
            expected=metadata.content_length_bytes,
            actual=actual_size,
        )
    actual_sha256 = _sha256_file(path)
    if actual_sha256 != metadata.sha256:
        raise KernelBundleError(
            "bundle_digest_mismatch",
            "Cached bundle SHA256 differs from its immutable metadata.",
            expected=metadata.sha256,
            actual=actual_sha256,
        )


def _verify_bundle(bundle_path: Path, *, policy: KernelBundlePolicy) -> None:
    """Run ``git bundle verify`` against an empty bare repository."""

    with tempfile.TemporaryDirectory(
        prefix=".kernel-bundle-verify-", dir=bundle_path.parent
    ) as temporary:
        verify_repo = Path(temporary) / "verify.git"
        _run_git(
            ["init", "--bare", str(verify_repo)],
            timeout_seconds=policy.git_timeout_seconds,
        )
        _run_git(
            ["--git-dir", str(verify_repo), "bundle", "verify", str(bundle_path)],
            timeout_seconds=policy.git_timeout_seconds,
        )


def _ensure_bundle(
    paths: _BundlePaths, *, policy: KernelBundlePolicy
) -> tuple[KernelBundleMetadata, bool]:
    paths.root.mkdir(parents=True, exist_ok=True)
    for candidate in (
        paths.bundle,
        paths.partial,
        paths.headers_partial,
        paths.metadata,
    ):
        if candidate.is_symlink():
            raise KernelBundleError(
                "unsafe_bundle_cache",
                "Kernel bundle cache artifacts may not be symbolic links.",
                path=str(candidate),
            )
    if paths.bundle.exists() or paths.metadata.exists():
        if not paths.bundle.exists():
            if not paths.partial.exists():
                raise KernelBundleError(
                    "incomplete_bundle_cache",
                    "Bundle metadata exists but neither complete nor partial data exists.",
                )
            metadata = _load_metadata(paths.metadata)
            _verify_file_identity(paths.partial, metadata)
            _verify_bundle(paths.partial, policy=policy)
            os.replace(paths.partial, paths.bundle)
            _fsync_directory(paths.root)
            return metadata, False
        if paths.partial.exists():
            raise KernelBundleError(
                "ambiguous_bundle_cache",
                "Complete and partial kernel bundles both exist; refusing to guess.",
            )
        metadata = _load_metadata(paths.metadata)
        _verify_file_identity(paths.bundle, metadata)
        _verify_bundle(paths.bundle, policy=policy)
        return metadata, True

    if paths.partial.exists():
        _require_regular_file(paths.partial, code="invalid_bundle_partial")
    resume_offset = paths.partial.stat().st_size if paths.partial.exists() else 0
    command = _curl_command(paths, policy)
    completed = _invoke_curl(
        command,
        timeout_seconds=policy.transfer_timeout_seconds + 60,
    )
    if completed.returncode != 0:
        raise KernelBundleError(
            "curl_download_failed",
            "Official kernel bundle download failed; the partial file was retained.",
            returncode=completed.returncode,
            resume_offset_bytes=resume_offset,
            partial_path=str(paths.partial),
            stderr=completed.stderr.decode("utf-8", errors="replace")[-4000:].strip(),
        )
    curl_info = _parse_curl_json(completed.stdout)
    metadata = _metadata_from_download(paths, curl_info=curl_info)
    _verify_bundle(paths.partial, policy=policy)

    # Metadata is committed first.  If the process stops before the following
    # rename, the next run strictly validates and promotes the complete partial.
    _atomic_write_json(paths.metadata, metadata.to_dict())
    os.replace(paths.partial, paths.bundle)
    _fsync_directory(paths.root)
    return metadata, False


def _bundle_heads(
    bundle_path: Path, *, policy: KernelBundlePolicy
) -> dict[str, str]:
    result = _run_git(
        ["bundle", "list-heads", str(bundle_path)],
        timeout_seconds=policy.git_timeout_seconds,
    )
    heads: dict[str, str] = {}
    for raw_line in result.stdout.splitlines():
        parts = raw_line.decode("utf-8", errors="strict").split(maxsplit=1)
        if len(parts) != 2 or not re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", parts[0]):
            raise KernelBundleError(
                "invalid_bundle_heads", "git returned a malformed bundle head."
            )
        name = parts[1]
        object_id = parts[0].lower()
        if name in heads and heads[name] != object_id:
            raise KernelBundleError(
                "invalid_bundle_heads", "Bundle contains a duplicate conflicting head."
            )
        heads[name] = object_id
    if not heads:
        raise KernelBundleError("empty_bundle", "Verified bundle has no advertised heads.")
    return heads


def _repository_marker(metadata: KernelBundleMetadata) -> dict[str, Any]:
    return {
        "schema_version": KERNEL_BUNDLE_SCHEMA_VERSION,
        "repository_url": KERNEL_STABLE_REPO_URL,
        "bundle_source_url": KERNEL_STABLE_BUNDLE_URL,
        "bundle_sha256": metadata.sha256,
        "bundle_content_length_bytes": metadata.content_length_bytes,
    }


def _validate_repository(
    repository: Path,
    *,
    bundle_path: Path,
    metadata: KernelBundleMetadata,
    policy: KernelBundlePolicy,
) -> None:
    if repository.is_symlink() or not repository.is_dir():
        raise KernelBundleError(
            "invalid_kernel_repository",
            "Kernel cache is not a regular bare repository directory.",
            path=str(repository),
        )
    bare = _run_git(
        ["--git-dir", str(repository), "rev-parse", "--is-bare-repository"],
        timeout_seconds=policy.git_timeout_seconds,
        check=False,
    )
    if bare.returncode != 0 or bare.stdout.strip() != b"true":
        raise KernelBundleError(
            "invalid_kernel_repository", "Kernel cache is not a bare repository."
        )
    origin = _run_git(
        ["--git-dir", str(repository), "remote", "get-url", "--all", "origin"],
        timeout_seconds=policy.git_timeout_seconds,
    )
    origin_urls = origin.stdout.decode("utf-8", errors="strict").splitlines()
    if origin_urls != [KERNEL_STABLE_REPO_URL]:
        raise KernelBundleError(
            "kernel_origin_mismatch",
            "Kernel bundle cache origin is not the fixed official repository.",
            expected=KERNEL_STABLE_REPO_URL,
            actual=origin_urls,
        )

    marker_path = repository / KERNEL_REPOSITORY_MARKER
    _require_regular_file(marker_path, code="missing_kernel_repository_marker")
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise KernelBundleError(
            "invalid_kernel_repository_marker",
            "Kernel repository marker is not valid JSON.",
        ) from exc
    expected_marker = _repository_marker(metadata)
    if marker != expected_marker:
        raise KernelBundleError(
            "kernel_repository_marker_mismatch",
            "Kernel repository marker does not match the verified bundle.",
            expected=expected_marker,
            actual=marker,
        )

    fsck = _run_git(
        [
            "--git-dir",
            str(repository),
            "fsck",
            "--strict",
            "--connectivity-only",
        ],
        timeout_seconds=policy.git_timeout_seconds,
        check=False,
    )
    if fsck.returncode != 0:
        raise KernelBundleError(
            "kernel_repository_fsck_failed",
            "Cached kernel repository failed strict connectivity verification.",
            stderr=fsck.stderr.decode("utf-8", errors="replace")[-4000:].strip(),
        )

    references = _run_git(
        [
            "--git-dir",
            str(repository),
            "for-each-ref",
            "--format=%(objectname) %(refname)",
        ],
        timeout_seconds=policy.git_timeout_seconds,
    )
    repository_heads: dict[str, str] = {}
    for raw_line in references.stdout.splitlines():
        object_id, separator, reference = raw_line.partition(b" ")
        if not separator:
            raise KernelBundleError(
                "invalid_kernel_repository", "Git returned a malformed repository ref."
            )
        repository_heads[reference.decode("utf-8", errors="strict")] = object_id.decode(
            "ascii", errors="strict"
        ).lower()
    head = _run_git(
        ["--git-dir", str(repository), "rev-parse", "--verify", "HEAD^{object}"],
        timeout_seconds=policy.git_timeout_seconds,
        check=False,
    )
    if head.returncode == 0:
        repository_heads["HEAD"] = head.stdout.decode(
            "ascii", errors="strict"
        ).strip().lower()

    for reference, expected_object in _bundle_heads(bundle_path, policy=policy).items():
        actual = repository_heads.get(reference)
        if actual != expected_object:
            raise KernelBundleError(
                "kernel_repository_head_mismatch",
                "Cached kernel repository does not preserve a bundle head.",
                reference=reference,
                expected=expected_object,
                actual=actual or None,
            )


def _create_repository(
    repository: Path,
    *,
    bundle_path: Path,
    metadata: KernelBundleMetadata,
    policy: KernelBundlePolicy,
) -> None:
    repository.parent.mkdir(parents=True, exist_ok=True)
    temporary = repository.parent / f".{repository.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    try:
        _run_git(
            ["clone", "--bare", "--no-local", str(bundle_path), str(temporary)],
            timeout_seconds=policy.git_timeout_seconds,
        )
        _run_git(
            [
                "--git-dir",
                str(temporary),
                "remote",
                "set-url",
                "origin",
                KERNEL_STABLE_REPO_URL,
            ],
            timeout_seconds=policy.git_timeout_seconds,
        )
        _atomic_write_json(
            temporary / KERNEL_REPOSITORY_MARKER,
            _repository_marker(metadata),
        )
        _validate_repository(
            temporary,
            bundle_path=bundle_path,
            metadata=metadata,
            policy=policy,
        )
        if repository.exists() or repository.is_symlink():
            raise KernelBundleError(
                "kernel_repository_race",
                "Kernel cache appeared while its atomic bootstrap was in progress.",
            )
        os.replace(temporary, repository)
        _fsync_directory(repository.parent)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def ensure_kernel_stable_repository(
    cache_root: Path | str,
    *,
    policy: KernelBundlePolicy | None = None,
) -> KernelBundleResult:
    """Download, verify, and atomically bootstrap the Linux stable bare cache.

    The complete bundle and repository are strictly revalidated on every reuse.
    A failed transfer or bundle verification leaves ``clone.bundle.part`` in
    place, so a later call can resume without discarding downloaded bytes.
    """

    active_policy = policy or KernelBundlePolicy()
    active_policy.validate()
    root = _cache_root(cache_root)
    root.mkdir(parents=True, exist_ok=True)
    paths = _bundle_paths(root)
    repository = kernel_stable_repository_path(root)
    with _cache_lock(root):
        metadata, reused_bundle = _ensure_bundle(paths, policy=active_policy)
        if repository.exists() or repository.is_symlink():
            _validate_repository(
                repository,
                bundle_path=paths.bundle,
                metadata=metadata,
                policy=active_policy,
            )
            reused_repository = True
        else:
            _create_repository(
                repository,
                bundle_path=paths.bundle,
                metadata=metadata,
                policy=active_policy,
            )
            reused_repository = False
    return KernelBundleResult(
        bundle_path=paths.bundle,
        bundle_metadata_path=paths.metadata,
        repository_path=repository,
        sha256=metadata.sha256,
        content_length_bytes=metadata.content_length_bytes,
        reused_bundle=reused_bundle,
        reused_repository=reused_repository,
    )


def _validate_refresh_repository(
    repository: Path,
    *,
    policy: KernelBundlePolicy,
) -> None:
    """Fail closed unless this is a marked, official bundle-bootstrap cache."""

    if repository.is_symlink() or not repository.is_dir():
        raise KernelBundleError(
            "invalid_kernel_repository",
            "Kernel refresh target must be an existing bare repository directory.",
            path=str(repository),
        )
    bare = _run_git(
        ["--git-dir", str(repository), "rev-parse", "--is-bare-repository"],
        timeout_seconds=policy.git_timeout_seconds,
        check=False,
    )
    if bare.returncode != 0 or bare.stdout.strip() != b"true":
        raise KernelBundleError(
            "invalid_kernel_repository", "Kernel refresh target is not bare."
        )

    origin = _run_git(
        ["--git-dir", str(repository), "remote", "get-url", "--all", "origin"],
        timeout_seconds=policy.git_timeout_seconds,
    )
    origin_urls = origin.stdout.decode("utf-8", errors="strict").splitlines()
    if origin_urls != [KERNEL_STABLE_REPO_URL]:
        raise KernelBundleError(
            "kernel_origin_mismatch",
            "Kernel refresh target does not have the fixed official origin.",
            expected=KERNEL_STABLE_REPO_URL,
            actual=origin_urls,
        )

    marker_path = repository / KERNEL_REPOSITORY_MARKER
    _require_regular_file(marker_path, code="missing_kernel_repository_marker")
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise KernelBundleError(
            "invalid_kernel_repository_marker",
            "Kernel repository marker is not valid JSON.",
        ) from exc
    expected_fields = {
        "schema_version",
        "repository_url",
        "bundle_source_url",
        "bundle_sha256",
        "bundle_content_length_bytes",
    }
    if not isinstance(marker, Mapping) or set(marker) != expected_fields:
        raise KernelBundleError(
            "invalid_kernel_repository_marker",
            "Kernel repository marker has an unexpected shape.",
        )
    if (
        marker["schema_version"] != KERNEL_BUNDLE_SCHEMA_VERSION
        or marker["repository_url"] != KERNEL_STABLE_REPO_URL
        or marker["bundle_source_url"] != KERNEL_STABLE_BUNDLE_URL
        or not isinstance(marker["bundle_sha256"], str)
        or _SHA256.fullmatch(marker["bundle_sha256"]) is None
        or type(marker["bundle_content_length_bytes"]) is not int
        or marker["bundle_content_length_bytes"] <= 0
    ):
        raise KernelBundleError(
            "invalid_kernel_repository_marker",
            "Kernel repository marker does not identify a verified official bundle.",
        )


def _repository_head(
    repository: Path, *, policy: KernelBundlePolicy
) -> dict[str, str | None]:
    symbolic = _run_git(
        ["--git-dir", str(repository), "symbolic-ref", "-q", "HEAD"],
        timeout_seconds=policy.git_timeout_seconds,
        check=False,
    )
    if symbolic.returncode not in {0, 1}:
        raise KernelBundleError(
            "invalid_kernel_repository",
            "Git could not inspect the kernel repository HEAD.",
            returncode=symbolic.returncode,
        )
    object_id = _run_git(
        ["--git-dir", str(repository), "rev-parse", "--verify", "HEAD^{commit}"],
        timeout_seconds=policy.git_timeout_seconds,
        check=False,
    )
    if object_id.returncode not in {0, 1, 128}:
        raise KernelBundleError(
            "invalid_kernel_repository",
            "Git could not resolve the kernel repository HEAD.",
            returncode=object_id.returncode,
        )
    decoded_object = (
        object_id.stdout.decode("ascii", errors="strict").strip().lower()
        if object_id.returncode == 0
        else None
    )
    if decoded_object is not None and re.fullmatch(
        r"[0-9a-f]{40}|[0-9a-f]{64}", decoded_object
    ) is None:
        raise KernelBundleError(
            "invalid_kernel_repository", "Git returned a malformed HEAD object ID."
        )
    return {
        "symbolic_ref": (
            symbolic.stdout.decode("utf-8", errors="strict").strip()
            if symbolic.returncode == 0
            else None
        ),
        "object_id": decoded_object,
    }


def _refresh_head_refs(
    repository: Path, *, policy: KernelBundlePolicy
) -> dict[str, str]:
    namespace = "refs/remotes/cvedata-collect-kernel-stable/"
    result = _run_git(
        [
            "--git-dir",
            str(repository),
            "for-each-ref",
            "--format=%(refname) %(objectname)",
            namespace,
        ],
        timeout_seconds=policy.git_timeout_seconds,
    )
    references: dict[str, str] = {}
    for raw_line in result.stdout.splitlines():
        reference_raw, separator, object_raw = raw_line.partition(b" ")
        if not separator:
            raise KernelBundleError(
                "invalid_kernel_repository",
                "Git returned a malformed refreshed-head record.",
            )
        reference = reference_raw.decode("utf-8", errors="strict")
        object_id = object_raw.decode("ascii", errors="strict").lower()
        if not reference.startswith(namespace) or re.fullmatch(
            r"[0-9a-f]{40}|[0-9a-f]{64}", object_id
        ) is None:
            raise KernelBundleError(
                "invalid_kernel_repository",
                "Git returned an invalid refreshed-head record.",
            )
        references[reference] = object_id
    return dict(sorted(references.items()))


def _object_store_summary(
    repository: Path, *, policy: KernelBundlePolicy
) -> dict[str, int]:
    result = _run_git(
        ["--git-dir", str(repository), "count-objects", "-v"],
        timeout_seconds=policy.git_timeout_seconds,
    )
    parsed: dict[str, int] = {}
    for raw_line in result.stdout.decode("ascii", errors="strict").splitlines():
        key, separator, raw_value = raw_line.partition(": ")
        if not separator or not raw_value.isdigit():
            continue
        parsed[key] = int(raw_value)
    required = {"count", "size", "in-pack", "packs", "size-pack"}
    if not required.issubset(parsed):
        raise KernelBundleError(
            "invalid_kernel_repository",
            "Git returned an incomplete object-store summary.",
            missing=sorted(required - set(parsed)),
        )
    return {
        "loose_object_count": parsed["count"],
        "loose_size_kib": parsed["size"],
        "packed_object_count": parsed["in-pack"],
        "pack_count": parsed["packs"],
        "packed_size_kib": parsed["size-pack"],
        "total_object_count": parsed["count"] + parsed["in-pack"],
    }


def _refresh_snapshot(
    repository: Path, *, policy: KernelBundlePolicy
) -> dict[str, Any]:
    return {
        "head": _repository_head(repository, policy=policy),
        "fetched_heads": _refresh_head_refs(repository, policy=policy),
        "object_store": _object_store_summary(repository, policy=policy),
    }


def _kernel_fetch_command(repository: Path) -> list[str]:
    return [
        _GIT_EXECUTABLE,
        "-c",
        "credential.helper=",
        "-c",
        "credential.interactive=false",
        "-c",
        "core.askPass=/bin/false",
        "-c",
        "http.extraHeader=",
        "-c",
        "protocol.version=2",
        "-c",
        "fetch.fsckObjects=true",
        "--git-dir",
        str(repository),
        "fetch",
        "--atomic",
        "--no-tags",
        "--no-recurse-submodules",
        "--no-prune",
        "--no-prune-tags",
        "--no-auto-maintenance",
        "--no-write-commit-graph",
        "--no-show-forced-updates",
        "--no-write-fetch-head",
        "--porcelain",
        "--jobs=1",
        "--",
        KERNEL_STABLE_REPO_URL,
        KERNEL_STABLE_HEADS_REFSPEC,
    ]


def refresh_kernel_stable_repository(
    repository_path: Path | str,
    *,
    policy: KernelBundlePolicy | None = None,
) -> dict[str, Any]:
    """Fetch official stable heads once into a non-destructive ref namespace.

    The caller must pass a bare cache originally built by
    :func:`ensure_kernel_stable_repository`.  One synchronous, atomic fetch is
    issued directly to the fixed official HTTPS URL.  It never fetches tags,
    recurses into submodules, prunes refs, retries by commit ID, or records
    credentials.  The returned mapping can be passed directly to
    :func:`json.dumps` as acquisition provenance.
    """

    active_policy = policy or KernelBundlePolicy()
    active_policy.validate()
    repository = Path(repository_path).expanduser().resolve()
    _validate_refresh_repository(repository, policy=active_policy)

    before = _refresh_snapshot(repository, policy=active_policy)
    started_at = _utc_now()
    command = _kernel_fetch_command(repository)
    environment = _git_environment()
    environment.update(
        {
            "GIT_ALLOW_PROTOCOL": "https",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
        }
    )
    try:
        completed = _invoke_kernel_fetch(
            command,
            timeout_seconds=active_policy.git_timeout_seconds,
            environment=environment,
        )
    except subprocess.TimeoutExpired as exc:
        raise KernelBundleError(
            "kernel_refresh_timeout",
            "The single official kernel heads fetch exceeded its finite timeout.",
            started_at=started_at,
            failed_at=_utc_now(),
            source_url=KERNEL_STABLE_REPO_URL,
            refspec=KERNEL_STABLE_HEADS_REFSPEC,
            timeout_seconds=active_policy.git_timeout_seconds,
        ) from exc
    if completed.returncode != 0:
        raise KernelBundleError(
            "kernel_refresh_failed",
            "The single official kernel heads fetch failed.",
            started_at=started_at,
            failed_at=_utc_now(),
            source_url=KERNEL_STABLE_REPO_URL,
            refspec=KERNEL_STABLE_HEADS_REFSPEC,
            returncode=completed.returncode,
            stderr_length_bytes=len(completed.stderr),
            stderr_sha256=hashlib.sha256(completed.stderr).hexdigest(),
        )

    completed_at = _utc_now()
    after = _refresh_snapshot(repository, policy=active_policy)
    before_heads = before["fetched_heads"]
    after_heads = after["fetched_heads"]
    assert isinstance(before_heads, dict) and isinstance(after_heads, dict)
    created = sorted(set(after_heads) - set(before_heads))
    updated = sorted(
        reference
        for reference in set(after_heads) & set(before_heads)
        if after_heads[reference] != before_heads[reference]
    )
    retained = sorted(set(before_heads) & set(after_heads))
    return {
        "schema_version": KERNEL_REFRESH_SCHEMA_VERSION,
        "started_at": started_at,
        "completed_at": completed_at,
        "source_url": KERNEL_STABLE_REPO_URL,
        "refspec": KERNEL_STABLE_HEADS_REFSPEC,
        "before": before,
        "after": after,
        "changes": {
            "created_ref_count": len(created),
            "updated_ref_count": len(updated),
            "retained_ref_count": len(retained),
            "created_refs": created,
            "updated_refs": updated,
        },
        "fetch": {
            "operation": "git fetch",
            "atomic": True,
            "jobs": 1,
            "tags": False,
            "recurse_submodules": False,
            "prune": False,
            "returncode": completed.returncode,
            "stdout_length_bytes": len(completed.stdout),
            "stdout_sha256": hashlib.sha256(completed.stdout).hexdigest(),
            "stderr_length_bytes": len(completed.stderr),
            "stderr_sha256": hashlib.sha256(completed.stderr).hexdigest(),
        },
    }


__all__ = [
    "DEFAULT_KERNEL_BUNDLE_USER_AGENT",
    "KERNEL_STABLE_BUNDLE_URL",
    "KERNEL_STABLE_HEADS_REFSPEC",
    "KERNEL_STABLE_REPO_URL",
    "KERNEL_REFRESH_SCHEMA_VERSION",
    "KernelBundleError",
    "KernelBundlePolicy",
    "KernelBundleResult",
    "ensure_kernel_stable_repository",
    "kernel_stable_repository_path",
    "refresh_kernel_stable_repository",
]
