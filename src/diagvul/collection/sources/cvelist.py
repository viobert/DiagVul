"""Read published CVE records from the official CVE List V5 repository."""

from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterator, Mapping
from urllib.parse import urlsplit, urlunsplit


OFFICIAL_CVELIST_REPOSITORY = "https://github.com/CVEProject/cvelistV5.git"
_CVE_ID_PATTERN = re.compile(r"^CVE-\d{4}-\d{4,}$")
_DATA_VERSION_PATTERN = re.compile(r"^5\.(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*))?$")


class CVEListError(RuntimeError):
    """Raised when the official CVE List snapshot cannot be used safely."""


class CVEListFormatError(CVEListError):
    """Raised when a CVE List record violates required consumer assumptions."""


class CVEListSource:
    """Maintain one shallow CVE List checkout and scan its records locally.

    ``prepare`` is the only operation that accesses the upstream repository. It
    clones or fetches once, checks out the fetched ``main`` commit in detached
    mode, and returns that immutable snapshot SHA. ``iter_published`` performs no
    network access.
    """

    def __init__(
        self,
        repo_path: str | Path,
        *,
        repo_url: str = OFFICIAL_CVELIST_REPOSITORY,
        git_timeout_seconds: float = 1_200.0,
    ) -> None:
        if not str(repo_url).strip():
            raise ValueError("repo_url must not be empty")
        if git_timeout_seconds <= 0:
            raise ValueError("git_timeout_seconds must be positive")
        self.repo_path = Path(repo_path)
        self.repo_url = str(repo_url).strip()
        self.git_timeout_seconds = float(git_timeout_seconds)
        self._snapshot_sha: str | None = None

    @property
    def snapshot_sha(self) -> str:
        """Return the prepared snapshot SHA, failing if ``prepare`` was omitted."""

        if self._snapshot_sha is None:
            raise CVEListError("CVE List source has not been prepared")
        return self._snapshot_sha

    def prepare(self, *, refresh: bool = False) -> str:
        """Prepare the official checkout and return its fixed snapshot SHA.

        An existing clean checkout is reused without network access by default.
        Callers must opt into ``refresh=True`` before starting a new run; a
        resumed run can therefore keep the snapshot recorded in its manifest.
        """

        if self._snapshot_sha is not None:
            self._assert_snapshot_unchanged()
            return self._snapshot_sha

        git_dir = self.repo_path / ".git"
        if self.repo_path.exists() and not git_dir.is_dir():
            raise CVEListError(
                f"CVE List path exists but is not a Git checkout: {self.repo_path}"
            )

        if not self.repo_path.exists():
            self.repo_path.parent.mkdir(parents=True, exist_ok=True)
            self._run_git(
                "clone",
                "--depth",
                "1",
                "--single-branch",
                "--branch",
                "main",
                "--no-tags",
                "--",
                self.repo_url,
                str(self.repo_path),
            )
            self._run_git("checkout", "--detach", "HEAD", cwd=self.repo_path)
        else:
            status = self._run_git(
                "status",
                "--porcelain",
                "--untracked-files=all",
                cwd=self.repo_path,
            )
            if status:
                raise CVEListError(
                    "Refusing to update a dirty CVE List cache: "
                    f"{self.repo_path}"
                )
            actual_remote = self._run_git(
                "remote", "get-url", "origin", cwd=self.repo_path
            )
            if actual_remote != self.repo_url:
                raise CVEListError(
                    "CVE List cache origin does not match configured repo_url: "
                    f"{actual_remote!r} != {self.repo_url!r}"
                )
            if refresh:
                self._run_git(
                    "fetch",
                    "--depth",
                    "1",
                    "--no-tags",
                    "origin",
                    "main",
                    cwd=self.repo_path,
                )
                self._run_git(
                    "checkout", "--detach", "FETCH_HEAD", cwd=self.repo_path
                )

        snapshot_sha = self._run_git("rev-parse", "HEAD", cwd=self.repo_path)
        if not re.fullmatch(r"[0-9a-f]{40}", snapshot_sha):
            raise CVEListError(f"Unexpected CVE List snapshot SHA: {snapshot_sha!r}")
        cves_dir = self.repo_path / "cves"
        if not cves_dir.is_dir():
            raise CVEListError(f"CVE List snapshot has no cves directory: {cves_dir}")
        self._snapshot_sha = snapshot_sha
        return snapshot_sha

    def iter_published(
        self,
        start: datetime,
        end: datetime,
    ) -> Iterator[dict[str, Any]]:
        """Yield published records in the half-open UTC interval ``[start, end)``.

        Each item contains ``raw_record``, ``cve_id``, ``date_published``,
        ``description``, ``references``, ``data_version``, and ``snapshot_sha``.
        References from the CNA, CVE Program, and all other ADP containers are
        combined and deduplicated by normalized URL while retaining provenance.
        """

        start_utc = _require_aware_datetime(start, "start")
        end_utc = _require_aware_datetime(end, "end")
        if start_utc >= end_utc:
            raise ValueError("start must be earlier than end")
        self._assert_snapshot_unchanged()

        cve_paths = sorted((self.repo_path / "cves").rglob("CVE-*.json"))
        for record_path in cve_paths:
            record = self._load_record(record_path)
            metadata = _require_mapping(record.get("cveMetadata"), record_path, "cveMetadata")
            state = metadata.get("state")
            if not isinstance(state, str):
                raise CVEListFormatError(
                    f"{record_path}: cveMetadata.state must be a string"
                )
            if state.upper() != "PUBLISHED":
                continue

            date_published = _parse_cve_datetime(
                metadata.get("datePublished"), record_path
            )
            if not (start_utc <= date_published < end_utc):
                continue

            cve_id = metadata.get("cveId")
            if not isinstance(cve_id, str) or not _CVE_ID_PATTERN.fullmatch(cve_id):
                raise CVEListFormatError(
                    f"{record_path}: invalid cveMetadata.cveId {cve_id!r}"
                )
            data_version = record.get("dataVersion")
            if not isinstance(data_version, str) or not _DATA_VERSION_PATTERN.fullmatch(
                data_version
            ):
                raise CVEListFormatError(
                    f"{record_path}: unsupported dataVersion {data_version!r}"
                )
            if record.get("dataType") != "CVE_RECORD":
                raise CVEListFormatError(
                    f"{record_path}: expected dataType='CVE_RECORD'"
                )

            containers = _require_mapping(
                record.get("containers"), record_path, "containers"
            )
            cna = _require_mapping(containers.get("cna"), record_path, "containers.cna")
            description = _select_description(cna, record_path)
            references = _collect_references(containers, record_path)
            if not references:
                raise CVEListFormatError(
                    f"{record_path}: published record has no usable references"
                )

            yield {
                "raw_record": record,
                "record_path": record_path.relative_to(self.repo_path).as_posix(),
                "cve_id": cve_id,
                "date_published": date_published.isoformat().replace("+00:00", "Z"),
                "description": description,
                "references": references,
                "data_version": data_version,
                "snapshot_sha": self.snapshot_sha,
            }
        # Detect a concurrent checkout/refresh instead of accepting a scan that
        # may have observed files from two working-tree states.
        self._assert_snapshot_unchanged()

    def read_snapshot_file(self, relative_path: str) -> bytes:
        """Read one file from the prepared immutable Git object, not the worktree."""

        path = PurePosixPath(relative_path)
        if path.is_absolute() or not path.parts or ".." in path.parts:
            raise CVEListError(f"Unsafe CVE List snapshot path: {relative_path!r}")
        snapshot = self.snapshot_sha
        command = [
            "git",
            "show",
            f"{snapshot}:{path.as_posix()}",
        ]
        try:
            completed = subprocess.run(
                command,
                cwd=self.repo_path,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.git_timeout_seconds,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise CVEListError(
                f"Unable to read {relative_path!r} from fixed snapshot {snapshot}."
            ) from error
        return completed.stdout

    def _assert_snapshot_unchanged(self) -> None:
        expected = self.snapshot_sha
        current = self._run_git("rev-parse", "HEAD", cwd=self.repo_path)
        if current != expected:
            raise CVEListError(
                f"CVE List checkout changed after prepare: {expected} -> {current}"
            )
        status = self._run_git(
            "status",
            "--porcelain",
            "--untracked-files=all",
            cwd=self.repo_path,
        )
        if status:
            raise CVEListError(
                f"CVE List checkout became dirty after prepare: {self.repo_path}"
            )

    @staticmethod
    def _load_record(path: Path) -> dict[str, Any]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise CVEListFormatError(f"Unable to parse CVE record: {path}") from error
        if not isinstance(payload, dict):
            raise CVEListFormatError(f"{path}: CVE record must be a JSON object")
        return payload

    def _run_git(self, *arguments: str, cwd: Path | None = None) -> str:
        command = ["git", *arguments]
        try:
            completed = subprocess.run(
                command,
                cwd=cwd,
                check=True,
                capture_output=True,
                text=True,
                timeout=self.git_timeout_seconds,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            )
        except FileNotFoundError as error:
            raise CVEListError("git executable was not found") from error
        except subprocess.TimeoutExpired as error:
            raise CVEListError(
                f"Git command timed out after {self.git_timeout_seconds:g}s: "
                f"{' '.join(command)}"
            ) from error
        except subprocess.CalledProcessError as error:
            stderr = (error.stderr or "").strip()
            detail = f": {stderr}" if stderr else ""
            raise CVEListError(f"Git command failed: {' '.join(command)}{detail}") from error
        return completed.stdout.strip()


def _require_aware_datetime(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must include a timezone")
    return value.astimezone(timezone.utc)


def _parse_cve_datetime(value: object, path: Path) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise CVEListFormatError(
            f"{path}: cveMetadata.datePublished must be a non-empty string"
        )
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = f"{normalized[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as error:
        raise CVEListFormatError(
            f"{path}: invalid cveMetadata.datePublished {value!r}"
        ) from error
    # CVE JSON 5 records in the official list may use a timezone-less timestamp;
    # CVE release timestamps are UTC, so normalize that schema-supported form
    # explicitly instead of interpreting it in the host's local timezone.
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _require_mapping(value: object, path: Path, field: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise CVEListFormatError(f"{path}: {field} must be an object")
    return value


def _select_description(cna: Mapping[str, Any], path: Path) -> str:
    descriptions = cna.get("descriptions")
    if not isinstance(descriptions, list) or not descriptions:
        raise CVEListFormatError(f"{path}: containers.cna.descriptions must be a list")
    usable: list[tuple[str, str]] = []
    for item in descriptions:
        if not isinstance(item, dict):
            raise CVEListFormatError(f"{path}: description entry must be an object")
        language = item.get("lang")
        value = item.get("value")
        if not isinstance(language, str) or not isinstance(value, str) or not value.strip():
            raise CVEListFormatError(
                f"{path}: description entries require non-empty lang and value"
            )
        usable.append((language.lower(), value.strip()))
    for language, value in usable:
        if language == "en" or language.startswith("en-"):
            return value
    return usable[0][1]


def _collect_references(
    containers: Mapping[str, Any],
    path: Path,
) -> list[dict[str, Any]]:
    candidates: list[tuple[str, Mapping[str, Any]]] = []
    cna = _require_mapping(containers.get("cna"), path, "containers.cna")
    candidates.append(("cna", cna))

    adp_containers = containers.get("adp", [])
    if not isinstance(adp_containers, list):
        raise CVEListFormatError(f"{path}: containers.adp must be a list")
    for index, item in enumerate(adp_containers):
        container = _require_mapping(item, path, f"containers.adp[{index}]")
        candidates.append((_adp_container_name(container, index), container))

    merged: dict[str, dict[str, Any]] = {}
    for container_name, container in candidates:
        references = container.get("references", [])
        if not isinstance(references, list):
            raise CVEListFormatError(
                f"{path}: {container_name}.references must be a list"
            )
        for item in references:
            if not isinstance(item, dict):
                raise CVEListFormatError(
                    f"{path}: {container_name} reference must be an object"
                )
            url = item.get("url")
            if not isinstance(url, str) or not url.strip():
                raise CVEListFormatError(
                    f"{path}: {container_name} reference requires a URL"
                )
            tags = item.get("tags", [])
            if not isinstance(tags, list) or not all(
                isinstance(tag, str) and tag for tag in tags
            ):
                raise CVEListFormatError(
                    f"{path}: {container_name} reference tags must be strings"
                )
            stripped_url = url.strip()
            key = _normalized_reference_url(stripped_url)
            existing = merged.get(key)
            if existing is None:
                merged[key] = {
                    "url": stripped_url,
                    "container": container_name,
                    "containers": [container_name],
                    "tags": list(dict.fromkeys(tags)),
                }
                continue
            if container_name not in existing["containers"]:
                existing["containers"].append(container_name)
            for tag in tags:
                if tag not in existing["tags"]:
                    existing["tags"].append(tag)
    return list(merged.values())


def _adp_container_name(container: Mapping[str, Any], index: int) -> str:
    provider = container.get("providerMetadata")
    if not isinstance(provider, dict):
        provider = {}
    title = container.get("title")
    short_name = provider.get("shortName")
    if title == "CVE Program Container" or short_name == "CVE":
        return "cve_program"
    identifier = short_name or provider.get("orgId") or str(index)
    return f"adp:{identifier}"


def _normalized_reference_url(url: str) -> str:
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    if parts.scheme.lower() not in {"http", "https"} or not parts.netloc:
        return url
    hostname = (parts.hostname or "").lower()
    port = parts.port
    if port is not None and not (
        (parts.scheme.lower() == "http" and port == 80)
        or (parts.scheme.lower() == "https" and port == 443)
    ):
        hostname = f"{hostname}:{port}"
    return urlunsplit(
        (parts.scheme.lower(), hostname, parts.path or "/", parts.query, "")
    )
