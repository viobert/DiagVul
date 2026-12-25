from __future__ import annotations

import pytest

from types import SimpleNamespace

from diagvul.collection.evidence import ArtifactRef
from diagvul.collection.source.loader import (
    AcquisitionReader,
    SourceReadError,
    SourceTask,
    _validate_index_manifest,
    select_file_patch,
    select_file_patch_bytes,
)


def test_select_file_patch_uses_path_and_exact_source() -> None:
    before = "int f(void) {\n    return 1;\n}\n"
    after = "int f(void) {\n    return 0;\n}\n"
    patch = """diff --git a/other.c b/other.c
--- a/other.c
+++ b/other.c
@@ -1 +1 @@
-int value = 1;
+int value = 0;
diff --git a/src/a.c b/src/a.c
--- a/src/a.c
+++ b/src/a.c
@@ -1,3 +1,3 @@
 int f(void) {
-    return 1;
+    return 0;
 }
"""

    selected = select_file_patch(
        patch,
        old_path="src/a.c",
        new_path="src/a.c",
        before=before,
        after=after,
    )

    assert selected.startswith("diff --git a/src/a.c")
    assert "other.c" not in selected


def test_select_file_patch_rejects_content_mismatch() -> None:
    patch = """diff --git a/src/a.c b/src/a.c
--- a/src/a.c
+++ b/src/a.c
@@ -1 +1 @@
-int value = 1;
+int value = 0;
"""

    with pytest.raises(ValueError, match="Frozen patch content"):
        select_file_patch(
            patch,
            old_path="src/a.c",
            new_path="src/a.c",
            before="int value = 2;\n",
            after="int value = 0;\n",
        )

def test_select_file_patch_rejects_wrong_path_even_when_content_matches() -> None:
    patch = """diff --git a/other.c b/other.c
--- a/other.c
+++ b/other.c
@@ -1 +1 @@
-int value = 1;
+int value = 2;
"""

    with pytest.raises(SourceReadError) as caught:
        select_file_patch(
            patch,
            old_path="src/value.c",
            new_path="src/value.c",
            before="int value = 1;\n",
            after="int value = 2;\n",
        )
    assert caught.value.code == "patch_path_unresolved"
    assert caught.value.review is True


@pytest.mark.parametrize("actual_count", [1, 3])
def test_index_manifest_source_file_count_must_match(actual_count: int) -> None:
    row = {
        "evidence_id": "run:CVE-2025-1234:evidence",
        "cve_id": "CVE-2025-1234",
        "repository_url": "https://github.com/acme/widget.git",
        "resolved_commit": "a" * 40,
        "source_file_evidence_count": 2,
    }
    manifest = SimpleNamespace(
        acquisition_status="complete",
        acquisition_run_id="acquire-run",
        evidence_id=row["evidence_id"],
        cve_id=row["cve_id"],
        repository_url=row["repository_url"],
        resolved_commit=row["resolved_commit"],
        source_files=tuple(object() for _ in range(actual_count)),
    )

    with pytest.raises(ValueError, match="source-file count mismatch"):
        _validate_index_manifest(
            row,
            manifest,
            acquisition_run_id="acquire-run",
            line_number=7,
        )

def test_select_file_patch_handles_pure_addition_hunk() -> None:
    before = "int f(void) {\n    return 1;\n}\n"
    after = "int f(void) {\n    if (ready) return 0;\n    return 1;\n}\n"
    patch = """diff --git a/a.c b/a.c
--- a/a.c
+++ b/a.c
@@ -1,3 +1,4 @@
 int f(void) {
+    if (ready) return 0;
     return 1;
 }
"""

    assert select_file_patch(
        patch,
        old_path="a.c",
        new_path="a.c",
        before=before,
        after=after,
    ) == patch


def test_select_file_patch_bytes_ignores_non_utf8_in_unrelated_file() -> None:
    before = "int f(void) {\n    return 1;\n}\n"
    after = "int f(void) {\n    return 0;\n}\n"
    patch = (
        b"diff --git a/binary.dat b/binary.dat\n"
        b"--- a/binary.dat\n+++ b/binary.dat\n@@ -1 +1 @@\n-\xff\n+\xfe\n"
        b"diff --git a/src/a.c b/src/a.c\n"
        b"--- a/src/a.c\n+++ b/src/a.c\n@@ -1,3 +1,3 @@\n"
        b" int f(void) {\n-    return 1;\n+    return 0;\n }\n"
    )

    selected = select_file_patch_bytes(
        patch,
        old_path="src/a.c",
        new_path="src/a.c",
        before=before,
        after=after,
    )

    assert selected.startswith("diff --git a/src/a.c")
    assert "binary.dat" not in selected


def _reader_for_source(old_blob: ArtifactRef, new_blob: ArtifactRef, payloads: dict[str, bytes]):
    source = SimpleNamespace(
        status="M",
        old_blob=old_blob,
        new_blob=new_blob,
        old_path="src/value.c",
        new_path="src/value.c",
        parent="b" * 40,
        language="c",
    )
    manifest = SimpleNamespace(
        acquisition_status="complete",
        acquisition_run_id="acquire-run",
        cve_id="CVE-2025-1234",
        repository_url="https://github.com/acme/widget.git",
        resolved_commit="a" * 40,
        source_files=(source,),
    )

    class Store:
        def __init__(self) -> None:
            self.verified = False
            self.byte_reads: list[str] = []

        def read_manifest(self, evidence_id: str, *, verify_objects: bool):
            assert evidence_id == "evidence-1"
            self.verified = verify_objects
            return manifest

        def read_bytes(self, reference: ArtifactRef) -> bytes:
            assert self.verified is True
            self.byte_reads.append(reference.sha256)
            return payloads[reference.sha256]

    reader = AcquisitionReader.__new__(AcquisitionReader)
    reader.acquisition_run_id = "acquire-run"
    reader.store = Store()
    reader._nvd_artifacts = {}
    task = SourceTask(
        task_id="task-1",
        evidence_id="evidence-1",
        cve_id="CVE-2025-1234",
        repository="https://github.com/acme/widget.git",
        fix_commit="a" * 40,
        source_file_index=0,
    )
    return reader, task


@pytest.mark.parametrize("invalid_side", ["before", "after"])
def test_load_routes_undeclared_source_encoding_to_review(invalid_side: str) -> None:
    old_blob = ArtifactRef(
        sha256="1" * 64,
        size=2,
        media_type="text/x-csrc",
        encoding=None if invalid_side == "before" else "utf-8",
    )
    new_blob = ArtifactRef(
        sha256="2" * 64,
        size=2,
        media_type="text/x-csrc",
        encoding=None if invalid_side == "after" else "utf-8",
    )
    reader, task = _reader_for_source(
        old_blob,
        new_blob,
        {old_blob.sha256: b"x\n", new_blob.sha256: b"y\n"},
    )

    with pytest.raises(SourceReadError) as caught:
        reader.load(task)

    assert caught.value.code == "source_decode_error"
    assert caught.value.review is True
    assert caught.value.context == {
        "side": invalid_side,
        "encoding": None,
        "sha256": (
            old_blob.sha256 if invalid_side == "before" else new_blob.sha256
        ),
    }
    assert reader.store.verified is True
    assert reader.store.byte_reads == (
        [] if invalid_side == "before" else [old_blob.sha256]
    )


def test_load_routes_invalid_declared_utf8_source_to_review() -> None:
    old_blob = ArtifactRef(
        sha256="3" * 64,
        size=2,
        media_type="text/x-csrc",
        encoding="utf-8",
    )
    new_blob = ArtifactRef(
        sha256="4" * 64,
        size=2,
        media_type="text/x-csrc",
        encoding="utf-8",
    )
    reader, task = _reader_for_source(
        old_blob,
        new_blob,
        {old_blob.sha256: b"\xff\n", new_blob.sha256: b"x\n"},
    )

    with pytest.raises(SourceReadError) as caught:
        reader.load(task)

    assert caught.value.code == "source_decode_error"
    assert caught.value.review is True
    assert caught.value.context["side"] == "before"
    assert caught.value.context["decode_start"] == 0
    assert reader.store.byte_reads == [old_blob.sha256]
