"""Read and verify immutable acquisition evidence for source preparation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit

from diagvul.collection.evidence import (
    ArtifactRef,
    EvidenceManifest,
    EvidenceStore,
    SourceBlobEvidence,
)
from diagvul.collection.storage import read_json_object


_GIT_INDEX_SCHEMA = "cvedata_collect.git_evidence_index.v1"
_NVD_INDEX_FIELDS = frozenset(
    {"cve_id", "batch_index", "record_artifact", "response_artifact"}
)
_GIT_INDEX_FIELDS = frozenset(
    {
        "schema_version",
        "task_id",
        "evidence_id",
        "cve_id",
        "reference_url",
        "provider",
        "repository_url",
        "requested_commit",
        "resolved_commit",
        "has_cpp_change",
        "source_file_evidence_count",
    }
)
_HUNK_HEADER = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?$"
)


class SourceReadError(RuntimeError):
    """Expected per-source insufficiency which must be recorded, not skipped."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        review: bool = False,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.review = review
        self.context = dict(context or {})


def _read_utf8_source_blob(
    store: EvidenceStore,
    reference: ArtifactRef,
    *,
    side: str,
) -> str:
    if reference.encoding != "utf-8":
        raise SourceReadError(
            "source_decode_error",
            "Source blob does not explicitly declare UTF-8 encoding.",
            review=True,
            context={
                "side": side,
                "encoding": reference.encoding,
                "sha256": reference.sha256,
            },
        )
    payload = store.read_bytes(reference)
    try:
        return payload.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise SourceReadError(
            "source_decode_error",
            "Source blob declares UTF-8 but contains invalid byte sequences.",
            review=True,
            context={
                "side": side,
                "encoding": reference.encoding,
                "sha256": reference.sha256,
                "decode_start": exc.start,
                "decode_end": exc.end,
            },
        ) from exc


@dataclass(frozen=True, slots=True)
class SourceTask:
    task_id: str
    evidence_id: str
    cve_id: str
    repository: str
    fix_commit: str
    source_file_index: int

    @property
    def sort_key(self) -> tuple[str, str, str, str, int]:
        return (
            self.cve_id,
            self.repository,
            self.fix_commit,
            self.evidence_id,
            self.source_file_index,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "evidence_id": self.evidence_id,
            "cve_id": self.cve_id,
            "repository": self.repository,
            "fix_commit": self.fix_commit,
            "source_file_index": self.source_file_index,
        }


@dataclass(frozen=True, slots=True)
class SourceMaterial:
    task: SourceTask
    manifest: EvidenceManifest
    source: SourceBlobEvidence
    project: str
    parent_commit: str
    language: str
    description: str
    description_source: str
    commit_message: str
    before_code: str
    after_code: str
    file_patch: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _strict_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"Blank JSONL row at {path}:{line_number}.")
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at {path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise ValueError(
                    f"JSONL row is not an object at {path}:{line_number}."
                )
            yield line_number, value


def _validated_index(
    raw_root: Path,
    descriptor: Mapping[str, Any],
    *,
    expected_name: str,
) -> Path:
    if not isinstance(descriptor, Mapping):
        raise ValueError(f"Missing acquisition index descriptor: {expected_name}.")
    if set(descriptor) != {"path", "rows", "sha256"}:
        raise ValueError(f"Invalid acquisition index descriptor: {expected_name}.")
    if descriptor["path"] != expected_name:
        raise ValueError(
            f"Acquisition index path changed: expected {expected_name!r}, "
            f"got {descriptor['path']!r}."
        )
    path = raw_root / expected_name
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = _sha256_file(path)
    if actual != descriptor["sha256"]:
        raise ValueError(
            f"Frozen acquisition index hash mismatch for {path}: "
            f"expected {descriptor['sha256']}, got {actual}."
        )
    if type(descriptor["rows"]) is not int or descriptor["rows"] < 0:
        raise ValueError(f"Invalid row count for acquisition index {path}.")
    return path


def _project_from_repository(repository: str) -> str:
    parsed = urlsplit(repository)
    if parsed.scheme != "https" or not parsed.hostname or parsed.query or parsed.fragment:
        raise ValueError(f"Invalid evidence repository URL: {repository!r}.")
    path = parsed.path.strip("/")
    if path.endswith(".git"):
        path = path[:-4]
    if not path:
        raise ValueError(f"Repository URL has no project path: {repository!r}.")
    if parsed.hostname.lower() == "git.kernel.org" and path.startswith("pub/scm/"):
        path = path.removeprefix("pub/scm/")
    return path


def _english_description(items: Any, *, field: str) -> str | None:
    if items is None:
        return None
    if not isinstance(items, list):
        raise ValueError(f"{field} must be a JSON array.")
    exact: list[str] = []
    regional: list[str] = []
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"{field}[{index}] must be an object.")
        language = item.get("lang")
        value = item.get("value")
        if not isinstance(language, str) or not isinstance(value, str):
            raise ValueError(f"{field}[{index}] has invalid lang/value fields.")
        normalized = value.strip()
        if not normalized:
            continue
        if language.lower() == "en":
            exact.append(normalized)
        elif language.lower().startswith("en-"):
            regional.append(normalized)
    selected = exact or regional
    if not selected:
        return None
    unique = list(dict.fromkeys(selected))
    if len(unique) != 1:
        raise ValueError(f"{field} contains multiple distinct English descriptions.")
    return unique[0]


def _description_from_cve(record: Mapping[str, Any], cve_id: str) -> str | None:
    metadata = record.get("cveMetadata")
    if not isinstance(metadata, Mapping) or metadata.get("cveId") != cve_id:
        raise ValueError(f"CVE record identity mismatch for {cve_id}.")
    containers = record.get("containers")
    if not isinstance(containers, Mapping):
        raise ValueError(f"CVE record has no containers object: {cve_id}.")
    cna = containers.get("cna")
    if not isinstance(cna, Mapping):
        raise ValueError(f"CVE record has no CNA container: {cve_id}.")
    return _english_description(
        cna.get("descriptions"), field=f"{cve_id}.containers.cna.descriptions"
    )


def _description_from_nvd(record: Mapping[str, Any], cve_id: str) -> str | None:
    if record.get("id") != cve_id:
        raise ValueError(f"NVD record identity mismatch for {cve_id}.")
    return _english_description(record.get("descriptions"), field=f"{cve_id}.descriptions")


def _patch_sections(patch: str) -> tuple[str, ...]:
    lines = patch.splitlines(keepends=True)
    starts = [index for index, line in enumerate(lines) if line.startswith("diff --git ")]
    if not starts:
        raise ValueError("Complete source evidence patch contains no file section.")
    starts.append(len(lines))
    return tuple("".join(lines[start:end]) for start, end in zip(starts, starts[1:]))


def _patch_byte_sections(patch: bytes) -> tuple[bytes, ...]:
    """Split a multi-file patch without decoding unrelated file contents."""

    lines = patch.splitlines(keepends=True)
    starts = [index for index, line in enumerate(lines) if line.startswith(b"diff --git ")]
    if not starts:
        raise ValueError("Complete source evidence patch contains no file section.")
    starts.append(len(lines))
    return tuple(b"".join(lines[start:end]) for start, end in zip(starts, starts[1:]))


def _header_path_bytes(section: bytes, prefix: bytes) -> bytes | None:
    for line in section.splitlines():
        if line.startswith(prefix):
            return line[len(prefix) :].split(b"\t", 1)[0]
        if line.startswith(b"@@ "):
            break
    return None


def _header_path(section: str, prefix: str) -> str | None:
    for line in section.splitlines():
        if line.startswith(prefix):
            value = line[len(prefix) :]
            return value.split("\t", 1)[0]
        if line.startswith("@@ "):
            break
    return None


def _path_matches(section: str, old_path: str, new_path: str) -> bool:
    old_header = _header_path(section, "--- ")
    new_header = _header_path(section, "+++ ")
    return old_header == f"a/{old_path}" and new_header == f"b/{new_path}"


def _patch_matches_sources(section: str, before: str, after: str) -> bool:
    old_lines = before.split("\n")
    new_lines = after.split("\n")
    in_hunk = False
    hunk_count = 0
    old_line = new_line = 0
    old_remaining = new_remaining = 0
    for raw_line in section.split("\n"):
        match = _HUNK_HEADER.match(raw_line)
        if match:
            if in_hunk and (old_remaining or new_remaining):
                return False
            old_line = int(match.group(1))
            new_line = int(match.group(3))
            old_remaining = int(match.group(2) or "1")
            new_remaining = int(match.group(4) or "1")
            in_hunk = True
            hunk_count += 1
            continue
        if not in_hunk:
            continue
        if old_remaining == 0 and new_remaining == 0:
            in_hunk = False
            continue
        if raw_line == r"\ No newline at end of file":
            continue
        if not raw_line:
            return False
        prefix, content = raw_line[0], raw_line[1:]
        if prefix == " " and old_remaining > 0 and new_remaining > 0:
            if old_line < 1 or new_line < 1:
                return False
            if old_line > len(old_lines) or new_line > len(new_lines):
                return False
            if old_lines[old_line - 1] != content or new_lines[new_line - 1] != content:
                return False
            old_line += 1
            new_line += 1
            old_remaining -= 1
            new_remaining -= 1
        elif prefix == "-" and old_remaining > 0:
            if old_line < 1 or old_line > len(old_lines):
                return False
            if old_lines[old_line - 1] != content:
                return False
            old_line += 1
            old_remaining -= 1
        elif prefix == "+" and new_remaining > 0:
            if new_line < 1 or new_line > len(new_lines):
                return False
            if new_lines[new_line - 1] != content:
                return False
            new_line += 1
            new_remaining -= 1
        else:
            return False
    return hunk_count > 0 and old_remaining == 0 and new_remaining == 0


def select_file_patch(
    patch: str,
    *,
    old_path: str,
    new_path: str,
    before: str,
    after: str,
) -> str:
    """Select the unique patch section matching both path and exact blobs."""

    sections = _patch_sections(patch)
    path_matches = [
        section for section in sections if _path_matches(section, old_path, new_path)
    ]
    if not path_matches:
        raise SourceReadError(
            "patch_path_unresolved",
            "No patch section matches the frozen source path exactly.",
            review=True,
            context={"path_match_count": 0},
        )
    matches = [
        section
        for section in path_matches
        if _patch_matches_sources(section, before, after)
    ]
    if not matches:
        raise ValueError(
            "Frozen patch content does not match the before/after source blobs "
            f"(path_matches={len(path_matches)})."
        )
    if len(matches) != 1:
        raise SourceReadError(
            "patch_section_ambiguous",
            "Multiple patch sections match the same path and source blobs.",
            review=True,
            context={
                "path_match_count": len(path_matches),
                "content_match_count": len(matches),
            },
        )
    return matches[0]


def select_file_patch_bytes(
    patch: bytes,
    *,
    old_path: str,
    new_path: str,
    before: str,
    after: str,
) -> str:
    """Select and then strictly decode only the target file patch section.

    A commit patch may contain non-UTF-8 bytes in an unrelated file.  Those bytes
    must not hide an otherwise exact UTF-8 C/C++ source section.
    """

    if not isinstance(patch, bytes) or not patch:
        raise ValueError("Complete source evidence patch must be non-empty bytes.")
    old_header = f"a/{old_path}".encode("utf-8", errors="strict")
    new_header = f"b/{new_path}".encode("utf-8", errors="strict")
    path_matches = [
        section
        for section in _patch_byte_sections(patch)
        if _header_path_bytes(section, b"--- ") == old_header
        and _header_path_bytes(section, b"+++ ") == new_header
    ]
    if not path_matches:
        raise SourceReadError(
            "patch_path_unresolved",
            "No patch section matches the frozen source path exactly.",
            review=True,
            context={"path_match_count": 0},
        )
    decoded: list[str] = []
    for section in path_matches:
        try:
            decoded.append(section.decode("utf-8", errors="strict"))
        except UnicodeDecodeError as exc:
            raise SourceReadError(
                "patch_decode_error",
                "The target source-file patch section is not valid UTF-8.",
                review=True,
                context={"decode_start": exc.start, "decode_end": exc.end},
            ) from exc
    matches = [
        section
        for section in decoded
        if _patch_matches_sources(section, before, after)
    ]
    if not matches:
        raise ValueError(
            "Frozen patch content does not match the before/after source blobs "
            f"(path_matches={len(path_matches)})."
        )
    if len(matches) != 1:
        raise SourceReadError(
            "patch_section_ambiguous",
            "Multiple patch sections match the same path and source blobs.",
            review=True,
            context={
                "path_match_count": len(path_matches),
                "content_match_count": len(matches),
            },
        )
    return matches[0]


def _validate_index_manifest(
    value: Mapping[str, Any],
    manifest: EvidenceManifest,
    *,
    acquisition_run_id: str,
    line_number: int,
) -> None:
    if (
        manifest.acquisition_status != "complete"
        or manifest.acquisition_run_id != acquisition_run_id
        or manifest.evidence_id != value["evidence_id"]
        or manifest.cve_id != value["cve_id"]
        or manifest.repository_url != value["repository_url"]
        or manifest.resolved_commit != value["resolved_commit"]
    ):
        raise ValueError(
            f"Git evidence index/manifest identity mismatch at line {line_number}."
        )
    count = value["source_file_evidence_count"]
    if len(manifest.source_files) != count:
        raise ValueError(
            "Git evidence index/manifest source-file count mismatch at line "
            f"{line_number}: index={count}, manifest={len(manifest.source_files)}."
        )


class AcquisitionReader:
    """Strict, read-only view over one terminal acquisition run."""

    def __init__(self, data_root: Path, acquisition_run_id: str) -> None:
        self.data_root = Path(data_root)
        self.acquisition_run_id = acquisition_run_id
        self.raw_root = (
            self.data_root / "raw" / "acquisitions" / acquisition_run_id
        )
        self.run_root = self.data_root / "runs" / acquisition_run_id
        self.store = EvidenceStore(self.data_root / "raw" / "evidence")
        self.summary = self._validate_run()
        self._nvd_artifacts = self._load_nvd_index()

    def _validate_run(self) -> dict[str, Any]:
        summary_path = self.raw_root / "summary.json"
        manifest_path = self.run_root / "acquire_manifest.json"
        if not summary_path.is_file():
            raise FileNotFoundError(summary_path)
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        summary = read_json_object(summary_path)
        manifest = read_json_object(manifest_path)
        if summary.get("status") not in {"completed", "completed_with_gaps"}:
            raise ValueError(
                "Reading source evidence requires a terminal acquisition run; got "
                f"{summary.get('status')!r}."
            )
        if summary.get("run_id") != self.acquisition_run_id:
            raise ValueError("Acquisition summary run id mismatch.")
        if manifest.get("schema_version") != "cvedata_collect.acquire_run.v3":
            raise ValueError(
                f"Unsupported acquisition run schema: {manifest.get('schema_version')!r}."
            )
        if manifest.get("run_id") != self.acquisition_run_id:
            raise ValueError("Acquisition manifest run id mismatch.")
        if summary.get("contract_fingerprint") != manifest.get("contract_fingerprint"):
            raise ValueError("Acquisition summary/manifest contract mismatch.")
        git = summary.get("git")
        if not isinstance(git, Mapping):
            raise ValueError("Acquisition summary has no Git result.")
        index = git.get("evidence_index")
        self.git_index_path = _validated_index(
            self.raw_root, index, expected_name="git_evidence_index.jsonl"
        )
        return summary

    def _load_nvd_index(self) -> dict[str, ArtifactRef]:
        nvd = self.summary.get("nvd")
        if not isinstance(nvd, Mapping) or not nvd.get("enabled"):
            return {}
        path = _validated_index(
            self.raw_root, nvd.get("record_index"), expected_name="nvd_index.jsonl"
        )
        artifacts: dict[str, ArtifactRef] = {}
        rows = 0
        for line_number, value in _strict_jsonl(path):
            rows += 1
            if set(value) != _NVD_INDEX_FIELDS:
                raise ValueError(f"Invalid NVD index row shape at {path}:{line_number}.")
            cve_id = value["cve_id"]
            if not isinstance(cve_id, str) or cve_id in artifacts:
                raise ValueError(f"Duplicate or invalid NVD id at {path}:{line_number}.")
            artifacts[cve_id] = ArtifactRef.from_mapping(value["record_artifact"])
        expected_rows = nvd["record_index"]["rows"]
        if rows != expected_rows:
            raise ValueError(
                f"NVD index row count mismatch: expected {expected_rows}, got {rows}."
            )
        return artifacts

    def tasks(self, *, max_items: int | None = None) -> tuple[SourceTask, ...]:
        if max_items is not None and (type(max_items) is not int or max_items < 1):
            raise ValueError("max_items must be a positive integer when provided.")
        tasks: list[SourceTask] = []
        seen_evidence: set[str] = set()
        rows = 0
        for line_number, value in _strict_jsonl(self.git_index_path):
            rows += 1
            if set(value) != _GIT_INDEX_FIELDS:
                raise ValueError(
                    f"Invalid Git evidence index row at "
                    f"{self.git_index_path}:{line_number}."
                )
            if value["schema_version"] != _GIT_INDEX_SCHEMA:
                raise ValueError(
                    f"Unsupported Git evidence index schema at line {line_number}."
                )
            evidence_id = value["evidence_id"]
            if not isinstance(evidence_id, str) or evidence_id in seen_evidence:
                raise ValueError(
                    f"Duplicate or invalid evidence id at line {line_number}."
                )
            seen_evidence.add(evidence_id)
            count = value["source_file_evidence_count"]
            if type(count) is not int or count < 0:
                raise ValueError(f"Invalid source-file count at line {line_number}.")
            has_cpp = value["has_cpp_change"]
            if type(has_cpp) is not bool or has_cpp != (count > 0):
                raise ValueError(f"Inconsistent C/C++ index flags at line {line_number}.")
            if not has_cpp:
                continue
            manifest = self.store.read_manifest(evidence_id, verify_objects=False)
            _validate_index_manifest(
                value,
                manifest,
                acquisition_run_id=self.acquisition_run_id,
                line_number=line_number,
            )
            for source_file_index in range(count):
                identity = f"{evidence_id}\0{source_file_index}"
                digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
                tasks.append(
                    SourceTask(
                        task_id=digest,
                        evidence_id=evidence_id,
                        cve_id=value["cve_id"],
                        repository=value["repository_url"],
                        fix_commit=value["resolved_commit"],
                        source_file_index=source_file_index,
                    )
                )
        expected_rows = self.summary["git"]["evidence_index"]["rows"]
        if rows != expected_rows:
            raise ValueError(
                f"Git evidence index row count mismatch: expected {expected_rows}, got {rows}."
            )
        ordered = tuple(sorted(tasks, key=lambda item: item.sort_key))
        return ordered if max_items is None else ordered[:max_items]

    def load(self, task: SourceTask) -> SourceMaterial:
        manifest = self.store.read_manifest(task.evidence_id, verify_objects=True)
        if (
            manifest.acquisition_status != "complete"
            or manifest.acquisition_run_id != self.acquisition_run_id
            or manifest.cve_id != task.cve_id
            or manifest.repository_url != task.repository
            or manifest.resolved_commit != task.fix_commit
        ):
            raise ValueError(f"Evidence index/manifest mismatch: {task.evidence_id}.")
        if not 0 <= task.source_file_index < len(manifest.source_files):
            raise ValueError(f"Source-file index is out of range: {task.task_id}.")
        source = manifest.source_files[task.source_file_index]
        if source.status != "M" or source.old_blob is None or source.new_blob is None:
            raise SourceReadError(
                "missing_before_or_after_source",
                "Only modified files with complete before/after blobs can form a slice.",
                context={"status": source.status},
            )
        if source.old_path is None or source.new_path is None:
            raise ValueError(f"Modified evidence lacks a path: {task.task_id}.")
        if source.parent is None:
            raise SourceReadError(
                "missing_parent_commit",
                "Root-commit evidence has no vulnerable-side parent source.",
            )
        before = _read_utf8_source_blob(
            self.store, source.old_blob, side="before"
        )
        after = _read_utf8_source_blob(
            self.store, source.new_blob, side="after"
        )
        if not before.strip() or not after.strip():
            raise SourceReadError(
                "empty_before_or_after_source",
                "Source blobs must both contain non-whitespace code.",
            )
        if before == after:
            raise ValueError(f"Modified source blobs are byte-identical: {task.task_id}.")
        if manifest.message_artifact is None or manifest.patch_artifact is None:
            raise ValueError(f"Complete evidence lacks message or patch: {task.evidence_id}.")
        message = self.store.read_text(manifest.message_artifact).strip()
        if not message:
            raise SourceReadError(
                "missing_commit_message", "Commit message is empty after whitespace trim."
            )
        cve_payload = self.store.read_text(manifest.cve_record_artifact)
        try:
            cve_record = json.loads(cve_payload)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid CVE JSON for {task.cve_id}.") from exc
        if not isinstance(cve_record, Mapping):
            raise ValueError(f"CVE record is not an object: {task.cve_id}.")
        description = _description_from_cve(cve_record, task.cve_id)
        description_source = "cna"
        if description is None:
            nvd_ref = self._nvd_artifacts.get(task.cve_id)
            if nvd_ref is not None:
                try:
                    nvd_record = json.loads(self.store.read_text(nvd_ref))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid NVD JSON for {task.cve_id}.") from exc
                if not isinstance(nvd_record, Mapping):
                    raise ValueError(f"NVD record is not an object: {task.cve_id}.")
                description = _description_from_nvd(nvd_record, task.cve_id)
                description_source = "nvd"
        if description is None:
            raise SourceReadError(
                "missing_english_description",
                "Neither CNA nor NVD provides a non-empty English description.",
            )
        patch = self.store.read_bytes(manifest.patch_artifact)
        file_patch = select_file_patch_bytes(
            patch,
            old_path=source.old_path,
            new_path=source.new_path,
            before=before,
            after=after,
        )
        return SourceMaterial(
            task=task,
            manifest=manifest,
            source=source,
            project=_project_from_repository(manifest.repository_url),
            parent_commit=source.parent,
            language=source.language,
            description=description,
            description_source=description_source,
            commit_message=message,
            before_code=before,
            after_code=after,
            file_patch=file_patch,
        )
