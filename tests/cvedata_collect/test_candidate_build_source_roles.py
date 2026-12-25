from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pytest

from diagvul.collection.candidate_build.logical_loader import LogicalSourceTask
from diagvul.collection.candidate_build.source_roles import (
    SOURCE_ROLE_ISSUE_CODE,
    SourceRoleError,
    build_source_role_decisions,
    fixes_trailer_prefixes,
    source_role_context,
    source_role_review_issue,
)
from diagvul.collection.evidence import (
    EvidenceManifest,
    EvidenceStore,
    FileStatus,
    SourceBlobEvidence,
)
from diagvul.collection.source.loader import AcquisitionReader, SourceTask


FFMPEG_REPOSITORY = "https://github.com/FFmpeg/FFmpeg.git"
FFMPEG_FIX = "a25462482c02c004d685a8fcf2fa63955aaa0931"
FFMPEG_INTRODUCING = "d3be186ed1bcdcf2c093d6b13a0e66dc5132be2a"
DEFAULT_CVE = "CVE-2025-10256"


class _Fixture:
    def __init__(self, root: Path) -> None:
        self.store = EvidenceStore(root / "evidence")
        self.readers: dict[str, AcquisitionReader] = {}
        self._serial = 0

    def _reader(self, run_id: str) -> AcquisitionReader:
        reader = self.readers.get(run_id)
        if reader is None:
            reader = object.__new__(AcquisitionReader)
            reader.acquisition_run_id = run_id
            reader.store = self.store
            self.readers[run_id] = reader
        return reader

    def add_commit(
        self,
        commit: str,
        message: str,
        *,
        cve_id: str = DEFAULT_CVE,
        repository: str = FFMPEG_REPOSITORY,
        run_id: str = "run-a",
        evidence_name: str | None = None,
        source_count: int = 1,
    ) -> tuple[LogicalSourceTask, ...]:
        self._reader(run_id)
        self._serial += 1
        suffix = evidence_name or f"evidence-{self._serial}"
        evidence_id = f"{run_id}:{cve_id}:{suffix}"
        cve_record = self.store.put_text(
            f'{{"cveMetadata":{{"cveId":"{cve_id}"}}}}',
            media_type="application/json",
        )
        message_ref = self.store.put_text(message, media_type="text/plain")
        patch = self.store.put_text(
            "diff --git a/src/a.c b/src/a.c\n",
            media_type="text/x-diff",
        )
        parent = "f" * 40
        statuses: list[FileStatus] = []
        sources: list[SourceBlobEvidence] = []
        for index in range(source_count):
            path = f"libavfilter/source_{self._serial}_{index}.c"
            before = self.store.put_text(
                f"int before_{self._serial}_{index}(void) {{ return 0; }}\n",
                media_type="text/x-c",
            )
            after = self.store.put_text(
                f"int before_{self._serial}_{index}(void) {{ return 1; }}\n",
                media_type="text/x-c",
            )
            statuses.append(
                FileStatus(
                    parent=parent,
                    status="M",
                    old_path=path,
                    new_path=path,
                )
            )
            sources.append(
                SourceBlobEvidence(
                    parent=parent,
                    status="M",
                    old_path=path,
                    new_path=path,
                    language="c",
                    old_blob=before,
                    new_blob=after,
                )
            )
        manifest = EvidenceManifest(
            evidence_id=evidence_id,
            acquisition_run_id=run_id,
            cve_id=cve_id,
            cvelist_snapshot_sha="c" * 40,
            cve_record_artifact=cve_record,
            reference_url=f"https://github.com/FFmpeg/FFmpeg/commit/{commit}",
            reference_provider="github",
            reference_containers=("cna",),
            reference_tags=("Patch",),
            repository_url=repository,
            requested_commit=commit,
            resolved_commit=commit,
            parents=(parent,),
            message_artifact=message_ref,
            patch_artifact=patch,
            patch_scope="c_cpp_changed_paths",
            file_statuses=tuple(statuses),
            source_files=tuple(sources),
            acquisition_status="complete",
            error=None,
            acquired_at="2026-08-08T01:02:03Z",
        )
        self.store.write_manifest(manifest)

        tasks: list[LogicalSourceTask] = []
        for index, source in enumerate(sources):
            logical_id = f"logical-{self._serial}-{index}"
            source_task = SourceTask(
                task_id=logical_id,
                evidence_id=evidence_id,
                cve_id=cve_id,
                repository=repository,
                fix_commit=commit,
                source_file_index=index,
            )
            tasks.append(
                LogicalSourceTask(
                    logical_task_id=logical_id,
                    cve_id=cve_id,
                    date_published="2026-02-18T20:26:46.867000Z",
                    source_run_id=run_id,
                    source_task=source_task,
                    status="M",
                    old_path=source.old_path,
                    new_path=source.new_path,
                    reconciliation_snapshot_sha="d" * 40,
                    reconciliation_record_path=f"cves/2025/10xxx/{cve_id}.json",
                )
            )
        return tuple(tasks)


def _all(*groups: Iterable[LogicalSourceTask]) -> tuple[LogicalSourceTask, ...]:
    return tuple(item for group in groups for item in group)


def test_ffmpeg_fixes_relation_excludes_introducing_commit_and_deduplicates(
    tmp_path: Path,
) -> None:
    fixture = _Fixture(tmp_path)
    fixing = fixture.add_commit(
        FFMPEG_FIX,
        "libavfilter/af_firequalizer: Add check for av_malloc_array()\n\n"
        "Add check for the return value of av_malloc_array().\n\n"
        'Fixes: d3be186ed1 ("avfilter/firequalizer: add dumpfile")\n'
        "Signed-off-by: Example <example@example.invalid>\n",
        evidence_name="ffmpeg-fix",
    )
    introducing = fixture.add_commit(
        FFMPEG_INTRODUCING,
        "avfilter/firequalizer: add dumpfile and dumpscale option\n",
        evidence_name="ffmpeg-introducing",
        source_count=2,
    )

    # Missing source CAS objects do not affect this manifest+message-only gate.
    introducing_manifest = fixture.store.read_manifest(
        introducing[0].source_task.evidence_id, verify_objects=False
    )
    fixture.store.object_path(
        introducing_manifest.source_files[0].old_blob.sha256  # type: ignore[union-attr]
    ).unlink()

    result = build_source_role_decisions(
        (introducing[1], fixing[0], introducing[0], introducing[0]),
        fixture.readers,
    )

    assert tuple(result.decisions_by_logical_task_id) == tuple(
        sorted((introducing[0].logical_task_id, introducing[1].logical_task_id))
    )
    assert fixing[0].logical_task_id not in result.decisions_by_logical_task_id
    assert result.stats.to_dict() == {
        "scanned_unique_evidence": 2,
        "excluded_commits": 1,
        "excluded_logical_tasks": 2,
    }
    decision = result.decisions_by_logical_task_id[introducing[0].logical_task_id]
    assert decision is result.decisions_by_logical_task_id[
        introducing[1].logical_task_id
    ]
    assert decision.introducing_commit == FFMPEG_INTRODUCING
    assert decision.fixing_commits == (FFMPEG_FIX,)
    assert decision.relations[0].fixes_prefixes == ("d3be186ed1",)

    context = source_role_context(decision)
    assert context["role"] == "introducing_non_repair"
    assert context["introducing_commit"] == FFMPEG_INTRODUCING
    assert context["fixing_commits"] == [FFMPEG_FIX]
    issue = source_role_review_issue(decision)
    assert set(issue) == {"code", "message", "review", "context"}
    assert issue["code"] == SOURCE_ROLE_ISSUE_CODE
    assert issue["review"] is False
    assert issue["context"] == context


def test_unmatched_fixes_prefix_produces_no_decision(tmp_path: Path) -> None:
    fixture = _Fixture(tmp_path)
    fixing = fixture.add_commit("a" * 40, "Fixes: ccccccc\n")
    other = fixture.add_commit("b" * 40, "ordinary referenced commit\n")

    result = build_source_role_decisions(_all(fixing, other), fixture.readers)

    assert dict(result.decisions_by_logical_task_id) == {}
    assert result.stats.scanned_unique_evidence == 2
    assert result.stats.excluded_commits == 0
    assert result.stats.excluded_logical_tasks == 0


def test_ambiguous_prefix_fails_closed(tmp_path: Path) -> None:
    fixture = _Fixture(tmp_path)
    fixing = fixture.add_commit("a" * 40, "Fixes: d3be186\n")
    first = fixture.add_commit("d3be186" + "1" * 33, "first\n")
    second = fixture.add_commit("d3be186" + "2" * 33, "second\n")

    with pytest.raises(SourceRoleError) as caught:
        build_source_role_decisions(_all(fixing, first, second), fixture.readers)

    assert caught.value.code == "source_role_ambiguous_prefix"
    assert caught.value.context["matching_commits"] == sorted(
        (first[0].source_task.fix_commit, second[0].source_task.fix_commit)
    )


def test_fixes_matching_is_partitioned_by_cve_and_repository(tmp_path: Path) -> None:
    fixture = _Fixture(tmp_path)
    fixing = fixture.add_commit("a" * 40, "Fixes: bbbbbbb\n")
    other_cve = fixture.add_commit(
        "b" * 40,
        "other CVE\n",
        cve_id="CVE-2026-12345",
    )
    other_repository = fixture.add_commit(
        "b" * 40,
        "other repository\n",
        repository="https://github.com/example/other.git",
    )

    result = build_source_role_decisions(
        _all(fixing, other_cve, other_repository), fixture.readers
    )

    assert dict(result.decisions_by_logical_task_id) == {}


def test_multiple_evidence_for_same_commit_is_merged_in_stable_order(
    tmp_path: Path,
) -> None:
    fixture = _Fixture(tmp_path)
    fixing = fixture.add_commit("a" * 40, "Fixes: bbbbbbb\n", run_id="run-m")
    introducing_late = fixture.add_commit(
        "b" * 40,
        "introducing\n",
        run_id="run-z",
        evidence_name="z-evidence",
    )
    introducing_early = fixture.add_commit(
        "b" * 40,
        "introducing\n",
        run_id="run-a",
        evidence_name="a-evidence",
    )

    result = build_source_role_decisions(
        _all(introducing_late, fixing, introducing_early), fixture.readers
    )

    decision = result.decisions_by_logical_task_id[
        introducing_late[0].logical_task_id
    ]
    assert decision.introducing_evidence == tuple(
        sorted(decision.introducing_evidence)
    )
    assert [item.source_run_id for item in decision.introducing_evidence] == [
        "run-a",
        "run-z",
    ]
    assert result.stats.to_dict() == {
        "scanned_unique_evidence": 3,
        "excluded_commits": 1,
        "excluded_logical_tasks": 2,
    }


def test_cycle_and_self_reference_fail_closed(tmp_path: Path) -> None:
    self_fixture = _Fixture(tmp_path / "self")
    self_task = self_fixture.add_commit("a" * 40, "Fixes: aaaaaaa\n")
    with pytest.raises(SourceRoleError) as self_error:
        build_source_role_decisions(self_task, self_fixture.readers)
    assert self_error.value.code == "source_role_self_reference"

    cycle_fixture = _Fixture(tmp_path / "cycle")
    first = cycle_fixture.add_commit("a" * 40, "Fixes: bbbbbbb\n")
    second = cycle_fixture.add_commit("b" * 40, "Fixes: aaaaaaa\n")
    with pytest.raises(SourceRoleError) as cycle_error:
        build_source_role_decisions(_all(first, second), cycle_fixture.readers)
    assert cycle_error.value.code == "source_role_cycle"
    assert cycle_error.value.context["cycle"] == ["a" * 40, "b" * 40, "a" * 40]


def test_only_exact_line_start_fixes_sha_form_is_recognized() -> None:
    overlong = "f" * 65
    message = (
        b"subject Fixes: aaaaaaa\n"
        b" Fixes: bbbbbbb\n"
        b"Fixes: cccccc\n"
        b"Fixes: DDDDDDD (accepted subject)\n"
        b"Fixes: eeeeeee\n"
        + f"Fixes: {overlong}\n".encode("ascii")
        + b"Fixes: 0123456oops\n"
    )

    assert fixes_trailer_prefixes(message) == ("ddddddd", "eeeeeee")


def test_conflicting_duplicate_logical_id_fails_closed(tmp_path: Path) -> None:
    fixture = _Fixture(tmp_path)
    first = fixture.add_commit("a" * 40, "ordinary\n")[0]
    second_original = fixture.add_commit("b" * 40, "ordinary\n")[0]
    second = LogicalSourceTask(
        logical_task_id=first.logical_task_id,
        cve_id=second_original.cve_id,
        date_published=second_original.date_published,
        source_run_id=second_original.source_run_id,
        source_task=SourceTask(
            task_id=first.logical_task_id,
            evidence_id=second_original.source_task.evidence_id,
            cve_id=second_original.source_task.cve_id,
            repository=second_original.source_task.repository,
            fix_commit=second_original.source_task.fix_commit,
            source_file_index=second_original.source_task.source_file_index,
        ),
        status=second_original.status,
        old_path=second_original.old_path,
        new_path=second_original.new_path,
        reconciliation_snapshot_sha=second_original.reconciliation_snapshot_sha,
        reconciliation_record_path=second_original.reconciliation_record_path,
    )

    with pytest.raises(SourceRoleError) as caught:
        build_source_role_decisions((first, second), fixture.readers)

    assert caught.value.code == "source_role_duplicate_logical_task"
