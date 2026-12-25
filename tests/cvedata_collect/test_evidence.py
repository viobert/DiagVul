from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path

import pytest

from diagvul.collection.evidence import (
    AcquisitionFailure,
    ArtifactRef,
    EvidenceManifest,
    EvidenceManifestConflict,
    EvidenceObjectError,
    EvidenceSchemaError,
    EvidenceStore,
    FileStatus,
    SourceBlobEvidence,
)


def _complete_manifest(store: EvidenceStore, *, evidence_id: str = "CVE-2025-1234:ref-1") -> EvidenceManifest:
    cve_record = store.put_text('{"cveMetadata":{"cveId":"CVE-2025-1234"}}', media_type="application/json")
    message = store.put_text("Fix bounds check\n", media_type="text/plain")
    patch = store.put_text(
        "diff --git a/src/a.c b/src/a.c\n@@ -2 +2 @@\n- return p[1];\n+ return p[0];\n",
        media_type="text/x-diff",
    )
    old_blob = store.put_text("int f(int *p) { return p[1]; }\n", media_type="text/x-c")
    new_blob = store.put_text("int f(int *p) { return p[0]; }\n", media_type="text/x-c")
    return EvidenceManifest(
        evidence_id=evidence_id,
        acquisition_run_id="test-run",
        cve_id="CVE-2025-1234",
        cvelist_snapshot_sha="c" * 40,
        cve_record_artifact=cve_record,
        reference_url=f"https://github.com/acme/widget/commit/{'a' * 40}",
        reference_provider="github",
        reference_containers=("cna", "cve_program"),
        reference_tags=("Patch", "vendor-advisory"),
        repository_url="https://github.com/acme/widget.git",
        requested_commit="a" * 40,
        resolved_commit="a" * 40,
        parents=("b" * 40,),
        message_artifact=message,
        patch_artifact=patch,
        patch_scope="c_cpp_changed_paths",
        file_statuses=(
            FileStatus(
                parent="b" * 40,
                status="M",
                old_path="src/a.c",
                new_path="src/a.c",
            ),
        ),
        source_files=(
            SourceBlobEvidence(
                parent="b" * 40,
                status="M",
                old_path="src/a.c",
                new_path="src/a.c",
                language="c",
                old_blob=old_blob,
                new_blob=new_blob,
            ),
        ),
        acquisition_status="complete",
        error=None,
        acquired_at="2026-08-08T01:02:03Z",
    )


def test_cas_path_write_and_read_are_content_addressed_and_idempotent(
    tmp_path: Path,
) -> None:
    store = EvidenceStore(tmp_path / "evidence")
    first = store.put_bytes(
        b"same bytes", media_type="application/octet-stream"
    )
    second = store.put_bytes(
        b"same bytes", media_type="application/octet-stream"
    )

    assert first == second
    assert store.object_path(first.sha256) == (
        tmp_path
        / "evidence"
        / "objects"
        / "sha256"
        / first.sha256[:2]
        / first.sha256
    )
    assert store.read_bytes(first) == b"same bytes"
    assert list((store.objects_root / first.sha256[:2]).glob(f".{first.sha256}.*.tmp")) == []


def test_existing_or_read_corruption_fails_instead_of_being_overwritten(
    tmp_path: Path,
) -> None:
    store = EvidenceStore(tmp_path / "evidence")
    reference = store.put_bytes(b"original", media_type="application/octet-stream")
    object_path = store.object_path(reference.sha256)
    original_stat = object_path.stat()
    object_path.write_bytes(b"corrupt!")
    os.utime(
        object_path,
        ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
    )
    assert object_path.stat().st_size == original_stat.st_size
    assert object_path.stat().st_mtime_ns == original_stat.st_mtime_ns

    with pytest.raises(EvidenceObjectError, match="hash mismatch"):
        store.read_bytes(reference)
    with pytest.raises(EvidenceObjectError, match="hash mismatch"):
        store.put_bytes(b"original", media_type="application/octet-stream")
    assert object_path.read_bytes() == b"corrupt!"


def test_unchanged_verified_objects_skip_rehash_but_read_still_returns_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = EvidenceStore(tmp_path / "evidence")
    manifest = _complete_manifest(store)
    reference = manifest.source_files[0].new_blob
    assert reference is not None

    def unexpected_hash(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("unchanged cached evidence was rehashed")

    monkeypatch.setattr("diagvul.collection.evidence.hashlib.sha256", unexpected_hash)
    store.verify_manifest_objects(manifest)
    assert store.read_bytes(reference) == b"int f(int *p) { return p[0]; }\n"


def test_manifest_round_trip_verifies_every_artifact_and_is_idempotent(
    tmp_path: Path,
) -> None:
    store = EvidenceStore(tmp_path / "evidence")
    manifest = _complete_manifest(store)

    first_path = store.write_manifest(manifest)
    second_path = store.write_manifest(manifest)
    restored = store.read_manifest(manifest.evidence_id)

    assert first_path == second_path == store.manifest_path(manifest.evidence_id)
    assert restored == manifest
    assert restored.to_dict() == manifest.to_dict()
    assert len(restored.artifact_refs()) == 5
    assert list(first_path.parent.glob(f".{first_path.name}.*.tmp")) == []


def test_manifest_publish_requires_all_objects_and_read_rechecks_them(
    tmp_path: Path,
) -> None:
    store = EvidenceStore(tmp_path / "evidence")
    manifest = _complete_manifest(store)
    missing = ArtifactRef(
        sha256="d" * 64,
        size=10,
        media_type="text/x-c",
        encoding="utf-8",
    )
    broken_source = replace(manifest.source_files[0], old_blob=missing)
    broken = replace(manifest, source_files=(broken_source,))

    with pytest.raises(EvidenceObjectError, match="missing"):
        store.write_manifest(broken)

    path = store.write_manifest(broken, verify_objects=False)
    assert path.is_file()
    with pytest.raises(EvidenceObjectError, match="missing"):
        store.read_manifest(broken.evidence_id)
    assert store.read_manifest(broken.evidence_id, verify_objects=False) == broken


def test_same_evidence_id_cannot_be_republished_with_different_content(
    tmp_path: Path,
) -> None:
    store = EvidenceStore(tmp_path / "evidence")
    manifest = _complete_manifest(store)
    store.write_manifest(manifest)
    changed = replace(manifest, acquired_at="2026-08-08T01:02:04Z")

    with pytest.raises(EvidenceManifestConflict, match="different immutable manifest"):
        store.write_manifest(changed)
    assert store.read_manifest(manifest.evidence_id) == manifest


def test_strict_manifest_json_rejects_unknown_and_missing_fields(
    tmp_path: Path,
) -> None:
    manifest = _complete_manifest(EvidenceStore(tmp_path / "evidence"))
    raw = manifest.to_dict()
    raw["unexpected"] = True
    with pytest.raises(EvidenceSchemaError, match="invalid shape"):
        EvidenceManifest.from_mapping(raw)

    raw = manifest.to_dict()
    raw["reference_tags"] = "Patch"
    with pytest.raises(EvidenceSchemaError, match="JSON array"):
        EvidenceManifest.from_mapping(raw)

    raw = manifest.to_dict()
    del raw["parents"]
    with pytest.raises(EvidenceSchemaError, match="invalid shape"):
        EvidenceManifest.from_mapping(raw)

    raw = json.loads(json.dumps(manifest.to_dict()))
    raw["source_files"][0]["old_blob"]["extra"] = "not allowed"
    with pytest.raises(EvidenceSchemaError, match="invalid shape"):
        EvidenceManifest.from_mapping(raw)


def test_reference_provenance_requires_sorted_unique_sequences(tmp_path: Path) -> None:
    manifest = _complete_manifest(EvidenceStore(tmp_path / "evidence"))

    with pytest.raises(EvidenceSchemaError, match="deterministic order"):
        replace(manifest, reference_containers=("cve_program", "cna"))
    with pytest.raises(EvidenceSchemaError, match="duplicate values"):
        replace(manifest, reference_tags=("Patch", "Patch"))
    with pytest.raises(EvidenceSchemaError, match="must be a sequence"):
        replace(manifest, reference_tags=["Patch"])  # type: ignore[arg-type]


def test_source_blob_must_match_an_unfiltered_file_status(tmp_path: Path) -> None:
    manifest = _complete_manifest(EvidenceStore(tmp_path / "evidence"))
    with pytest.raises(EvidenceSchemaError, match="no matching file status"):
        replace(
            manifest,
            file_statuses=(
                FileStatus(
                    parent="b" * 40,
                    status="M",
                    old_path="src/other.c",
                    new_path="src/other.c",
                ),
            ),
        )

    # The same status and paths under a different parent are different evidence.
    with pytest.raises(EvidenceSchemaError, match="no matching file status"):
        replace(
            manifest,
            parents=("b" * 40, "d" * 40),
            file_statuses=(
                FileStatus(
                    parent="d" * 40,
                    status="M",
                    old_path="src/a.c",
                    new_path="src/a.c",
                ),
            ),
        )


def test_root_commit_added_non_utf8_source_has_only_new_blob(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path / "evidence")
    base = _complete_manifest(store)
    source_payload = b"int added(void) { return 1; } /* \xff */\n"
    new_blob = store.put_bytes(source_payload, media_type="text/x-c", encoding=None)
    manifest = replace(
        base,
        evidence_id="CVE-2025-1234:root-added",
        parents=(),
        file_statuses=(
            FileStatus(
                parent=None,
                status="A",
                old_path=None,
                new_path="src/added.c",
            ),
        ),
        source_files=(
            SourceBlobEvidence(
                parent=None,
                status="A",
                old_path=None,
                new_path="src/added.c",
                language="c",
                old_blob=None,
                new_blob=new_blob,
            ),
        ),
    )

    store.write_manifest(manifest)
    restored = store.read_manifest(manifest.evidence_id)

    assert restored == manifest
    assert restored.source_files[0].old_blob is None
    assert restored.source_files[0].new_blob == new_blob
    assert restored.source_files[0].new_blob.encoding is None
    assert store.read_bytes(restored.source_files[0].new_blob) == source_payload


def test_deleted_source_has_only_old_blob(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path / "evidence")
    base = _complete_manifest(store)
    old_blob = base.source_files[0].old_blob
    manifest = replace(
        base,
        evidence_id="CVE-2025-1234:deleted",
        file_statuses=(
            FileStatus(
                parent="b" * 40,
                status="D",
                old_path="src/a.c",
                new_path=None,
            ),
        ),
        source_files=(
            SourceBlobEvidence(
                parent="b" * 40,
                status="D",
                old_path="src/a.c",
                new_path=None,
                language="c",
                old_blob=old_blob,
                new_blob=None,
            ),
        ),
    )

    store.write_manifest(manifest)
    restored = store.read_manifest(manifest.evidence_id)

    assert restored == manifest
    assert restored.source_files[0].old_blob == old_blob
    assert restored.source_files[0].new_blob is None


def test_merge_preserves_each_parent_old_blob_and_shared_new_blob(
    tmp_path: Path,
) -> None:
    store = EvidenceStore(tmp_path / "evidence")
    base = _complete_manifest(store)
    second_old_blob = store.put_text(
        "int f(int *p) { return p[2]; }\n", media_type="text/x-c"
    )
    first_source = base.source_files[0]
    second_parent = "d" * 40
    second_source = SourceBlobEvidence(
        parent=second_parent,
        status="M",
        old_path="src/a.c",
        new_path="src/a.c",
        language="c",
        old_blob=second_old_blob,
        new_blob=first_source.new_blob,
    )
    manifest = replace(
        base,
        evidence_id="CVE-2025-1234:merge",
        parents=("b" * 40, second_parent),
        file_statuses=(
            base.file_statuses[0],
            FileStatus(
                parent=second_parent,
                status="M",
                old_path="src/a.c",
                new_path="src/a.c",
            ),
        ),
        source_files=(first_source, second_source),
    )

    store.write_manifest(manifest)
    restored = store.read_manifest(manifest.evidence_id)

    assert restored == manifest
    assert [item.parent for item in restored.source_files] == ["b" * 40, second_parent]
    assert restored.source_files[0].old_blob != restored.source_files[1].old_blob
    assert restored.source_files[0].new_blob == restored.source_files[1].new_blob
    assert len(restored.artifact_refs()) == 6
    with pytest.raises(EvidenceSchemaError, match="deterministic parent and path order"):
        replace(manifest, file_statuses=tuple(reversed(manifest.file_statuses)))


def test_patch_artifact_is_binary_safe_and_need_not_declare_encoding(
    tmp_path: Path,
) -> None:
    store = EvidenceStore(tmp_path / "evidence")
    base = _complete_manifest(store)
    payload = b"diff --git a/image.bin b/image.bin\n\x00\xff\x80binary\n"
    patch = store.put_bytes(
        payload,
        media_type="application/octet-stream",
        encoding=None,
    )
    manifest = replace(
        base,
        evidence_id="CVE-2025-1234:binary-patch",
        patch_artifact=patch,
    )

    store.write_manifest(manifest)
    restored = store.read_manifest(manifest.evidence_id)

    assert restored.patch_artifact == patch
    assert restored.patch_artifact.encoding is None
    assert store.read_bytes(restored.patch_artifact) == payload


def test_commit_message_artifact_preserves_non_utf8_bytes(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path / "evidence")
    base = _complete_manifest(store)
    payload = b"legacy encoded message: \xff\n"
    message = store.put_bytes(payload, media_type="text/plain", encoding=None)
    manifest = replace(
        base,
        evidence_id="CVE-2025-1234:binary-message",
        message_artifact=message,
    )

    store.write_manifest(manifest)
    restored = store.read_manifest(manifest.evidence_id)

    assert restored.message_artifact == message
    assert restored.message_artifact.encoding is None
    assert store.read_bytes(restored.message_artifact) == payload


def test_manifest_rejects_invalid_run_id_and_inconsistent_patch_scope(
    tmp_path: Path,
) -> None:
    store = EvidenceStore(tmp_path / "evidence")
    manifest = _complete_manifest(store)

    with pytest.raises(EvidenceSchemaError, match="Invalid acquisition run id"):
        replace(manifest, acquisition_run_id="../another-run")
    with pytest.raises(EvidenceSchemaError, match="patch scope are inconsistent"):
        replace(manifest, patch_scope="none")


def test_metadata_only_and_failed_statuses_have_strict_artifact_error_contracts(
    tmp_path: Path,
) -> None:
    store = EvidenceStore(tmp_path / "evidence")
    complete = _complete_manifest(store)
    metadata_only = EvidenceManifest(
        evidence_id="CVE-2025-1234:metadata",
        acquisition_run_id=complete.acquisition_run_id,
        cve_id=complete.cve_id,
        cvelist_snapshot_sha=complete.cvelist_snapshot_sha,
        cve_record_artifact=complete.cve_record_artifact,
        reference_url=complete.reference_url,
        reference_provider=complete.reference_provider,
        reference_containers=complete.reference_containers,
        reference_tags=complete.reference_tags,
        repository_url=complete.repository_url,
        requested_commit=complete.requested_commit,
        resolved_commit=complete.resolved_commit,
        parents=("b" * 40, "d" * 40),
        message_artifact=complete.message_artifact,
        patch_artifact=None,
        patch_scope="none",
        file_statuses=(),
        source_files=(),
        acquisition_status="metadata_only",
        error=None,
        acquired_at=complete.acquired_at,
    )
    store.write_manifest(metadata_only)
    assert store.read_manifest(metadata_only.evidence_id) == metadata_only

    retry_error = AcquisitionFailure(
        stage="repository",
        code="repo_fetch_failed",
        message="temporary transport failure",
        retryable=True,
        context={"attempt": 2, "details": ["timeout"]},
    )
    retryable = replace(
        metadata_only,
        evidence_id="CVE-2025-1234:retryable",
        resolved_commit=None,
        parents=(),
        message_artifact=None,
        acquisition_status="retryable_incomplete",
        error=retry_error,
    )
    store.write_manifest(retryable)

    with pytest.raises(EvidenceSchemaError, match="retryability"):
        replace(
            retryable,
            acquisition_status="permanent_failure",
        )
    with pytest.raises(EvidenceSchemaError, match="require an error"):
        replace(metadata_only, acquisition_status="permanent_failure")


def test_orphan_objects_make_manifest_publish_recoverable(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path / "evidence")
    manifest = _complete_manifest(store)
    # Simulate a crash after every object was persisted but before publication.
    assert not store.manifest_path(manifest.evidence_id).exists()

    path = store.write_manifest(manifest)
    assert path.is_file()
    assert list(store.iter_manifests()) == [manifest]
