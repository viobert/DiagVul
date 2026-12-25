from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from diagvul.collection.candidate_build.audit import (
    AUDIT_SCHEMA_VERSION,
    REVIEW_SCHEMA_VERSION,
    SAMPLE_SCHEMA_VERSION,
    audit_implementation_sha256,
)
from diagvul.collection.candidate_build.human_review import (
    HUMAN_REVIEW_QUEUE_SCHEMA_VERSION,
    HUMAN_REVIEW_VERDICT_SCHEMA_VERSION,
    HumanReviewError,
    _same_file_retained_vul_context,
    _select_kind,
    build_human_review_queue,
    validate_human_review_verdicts,
)
from diagvul.collection.candidate_build.pipeline import (
    PIPELINE_SCHEMA_VERSION,
    PROVENANCE_SCHEMA_VERSION,
)


def _json_hash(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )


def _fixture(
    tmp_path: Path,
    *,
    vul_count: int = 5,
    nonvul_count: int = 5,
) -> tuple[Path, str, Path, list[dict], list[dict]]:
    data_root = (tmp_path / "data").resolve()
    run_id = "formal_candidate_run"
    processed = data_root / "processed" / run_id
    audit_dir = (tmp_path / "audit").resolve()
    records: list[dict] = []
    provenance: list[dict] = []
    risks: dict[str, list[str]] = {}
    total = vul_count + nonvul_count
    for index in range(total):
        label = index < vul_count
        kind = "vul" if label else "nonvul"
        pair_index = index if label else index - vul_count
        source_id = f"source-{index:04d}"
        record = {
            "id": index,
            "source_id": source_id,
            "split": "all",
            "project": f"owner/project-{index % 4}",
            "cwe_id": [f"CWE-{79 + index % 3}"] if label and index % 2 else [],
            "code": f"int function_{index}(void) {{ return {index}; }}",
            "fixed_code": (
                f"int function_{index}(void) {{ return {index + 1}; }}"
                if label
                else ""
            ),
            "lines": [1] if label else [],
            "description": f"CVE description {index}" if label else "",
            "label": label,
        }
        association = {
            "logical_task_id": f"logical-task-{pair_index:04d}",
            "cve_id": f"CVE-2026-{10000 + pair_index:05d}",
            "date_published": "2026-03-01T00:00:00Z",
            "provider": "github",
            "reference_url": "https://github.com/owner/project/commit/abc",
            "repository": "https://github.com/owner/project.git",
            "project": record["project"],
            "fix_commit": "a" * 40,
            "parent_commit": "b" * 40,
            "commit_message": "fix bounds check",
            "evidence_changed_file_count": 1,
            "evidence_source_file_count": 1,
            "language": "c",
            "old_path": f"src/value_{pair_index}.c",
            "new_path": f"src/value_{pair_index}.c",
            "parser_compatibility": [],
            "isolation_issues": [],
        }
        if label:
            association.update(
                {
                    "selected_block_ids": [f"block-{index}"],
                    "blocks": [
                        {
                            "block_id": f"block-{index}",
                            "kind": "function",
                            "symbol": f"function_{index}",
                            "patch_seeded": True,
                            "before_range": {"start_line": 1, "end_line": 1},
                            "after_range": {"start_line": 1, "end_line": 1},
                        }
                    ],
                    "before_changed_original_lines": [1],
                    "after_changed_original_lines": [1],
                    "rendered_lines": [1],
                    "metadata": {
                        "description": record["description"],
                        "cwe_ids": record["cwe_id"],
                    },
                }
            )
        else:
            association.update(
                {
                    "block_id": f"block-{index}",
                    "kind": "function",
                    "symbol": f"function_{index}",
                    "direct_call_spellings": [],
                    "before_range": {"start_line": 1, "end_line": 1},
                    "after_range": {"start_line": 1, "end_line": 1},
                }
            )
        sidecar = {
            "schema_version": PROVENANCE_SCHEMA_VERSION,
            "source_id": source_id,
            "candidate_kind": kind,
            "content_key_sha256": f"{index:064x}",
            "code_sha256": f"{index + 1:064x}",
            "fixed_code_sha256": f"{index + 2:064x}" if label else None,
            "token_count": 64 + index * 200,
            "primary_association_index": 0,
            "associations": [association],
        }
        if label:
            sidecar.update(
                {
                    "edit_signature_sha256": f"{index + 3:064x}",
                    # Deliberately share one pair to test cluster diversity priority.
                    "repair_cluster_id": f"repair-{index // 2}",
                    "lineage_cluster_ids": [f"lineage-{index}"],
                }
            )
        records.append(record)
        provenance.append(sidecar)
        risks[source_id] = []
    risks[records[0]["source_id"]] = ["macro_shadow"]
    risks[records[vul_count]["source_id"]] = ["path_vendor"]
    if vul_count > 2:
        risks[records[2]["source_id"]] = ["multi_block"]

    records_path = processed / "records.jsonl"
    provenance_path = processed / "provenance.jsonl"
    _write_jsonl(records_path, records)
    _write_jsonl(provenance_path, provenance)
    candidate_summary = {
        "schema_version": PIPELINE_SCHEMA_VERSION,
        "status": "completed_with_gaps",
        "run_id": run_id,
        "annotation_complete": False,
        "identity": {"max_items": None},
        "scope": {"limited": False},
        "dataset": {
            "samples": total,
            "label": {
                "vul_candidate": vul_count,
                "nonvul_candidate": nonvul_count,
            },
        },
        "outputs": {
            "root": str(processed),
            "records_jsonl": str(records_path),
            "records_jsonl_sha256": _file_hash(records_path),
            "provenance_jsonl": str(provenance_path),
            "provenance_jsonl_sha256": _file_hash(provenance_path),
        },
    }
    summary_path = processed / "summary.json"
    _write_json(summary_path, candidate_summary)

    samples: list[dict] = []
    automatic: list[dict] = []
    for record, sidecar in zip(records, provenance, strict=True):
        risk = risks[record["source_id"]]
        sampled = bool(risk)
        if sampled:
            samples.append(
                {
                    "schema_version": SAMPLE_SCHEMA_VERSION,
                    "sample_index": len(samples),
                    "record_id": record["id"],
                    "source_id": record["source_id"],
                    "candidate_kind": sidecar["candidate_kind"],
                    "label": record["label"],
                    "cve_ids": [sidecar["associations"][0]["cve_id"]],
                    "association_count": 1,
                    "risk_reasons": risk,
                    "inclusion_reasons": [f"risk:{item}" for item in risk],
                    "selection_score_sha256": f"{record['id'] + 10:064x}",
                    "record_sha256": _json_hash(record),
                    "provenance_sha256": _json_hash(sidecar),
                }
            )
        automatic.append(
            {
                "schema_version": REVIEW_SCHEMA_VERSION,
                "record_id": record["id"],
                "source_id": record["source_id"],
                "candidate_kind": sidecar["candidate_kind"],
                "hard_gate_status": "passed",
                "risk_reasons": risk,
                "sampled": sampled,
                "sample_inclusion_reasons": (
                    [f"risk:{item}" for item in risk] if sampled else []
                ),
            }
        )
    sample_path = audit_dir / "sample_manifest.jsonl"
    automatic_path = audit_dir / "automatic_review.jsonl"
    _write_jsonl(sample_path, samples)
    _write_jsonl(automatic_path, automatic)
    audit_summary = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "status": "passed",
        "run_id": run_id,
        "offline": True,
        "canonical_summary_modified": False,
        "implementation_sha256": audit_implementation_sha256(),
        "input": {
            "processed_root": str(processed),
            "summary_sha256": _file_hash(summary_path),
            "records_sha256": _file_hash(records_path),
            "provenance_sha256": _file_hash(provenance_path),
        },
        "automatic_gate": {
            "records": total,
            "vul_candidates": vul_count,
            "nonvul_candidates": nonvul_count,
            "hard_gate_failures": 0,
        },
        "sample": {"samples": len(samples)},
        "outputs": {
            "root": str(audit_dir),
            "audit_summary": str(audit_dir / "audit_summary.json"),
            "sample_manifest": str(sample_path),
            "sample_manifest_sha256": _file_hash(sample_path),
            "automatic_review": str(automatic_path),
            "automatic_review_sha256": _file_hash(automatic_path),
        },
    }
    _write_json(audit_dir / "audit_summary.json", audit_summary)
    return data_root, run_id, audit_dir, records, provenance


def test_build_queue_is_deterministic_stratified_and_keeps_mandatory_risks(
    tmp_path: Path,
) -> None:
    data_root, run_id, audit_dir, records, _ = _fixture(tmp_path)
    first_dir = (tmp_path / "queue-a").resolve()
    second_dir = (tmp_path / "queue-b").resolve()
    first = build_human_review_queue(
        data_root=data_root,
        run_id=run_id,
        audit_dir=audit_dir,
        output_dir=first_dir,
        vul_target=3,
        nonvul_target=3,
    )
    second = build_human_review_queue(
        data_root=data_root,
        run_id=run_id,
        audit_dir=audit_dir,
        output_dir=second_dir,
        vul_target=3,
        nonvul_target=3,
    )
    assert (first_dir / "review_queue.jsonl").read_bytes() == (
        second_dir / "review_queue.jsonl"
    ).read_bytes()
    queue = [
        json.loads(line)
        for line in (first_dir / "review_queue.jsonl").read_text().splitlines()
    ]
    assert len(queue) == 6
    assert all(row["schema_version"] == HUMAN_REVIEW_QUEUE_SCHEMA_VERSION for row in queue)
    assert HUMAN_REVIEW_QUEUE_SCHEMA_VERSION.endswith(".v2")
    assert HUMAN_REVIEW_VERDICT_SCHEMA_VERSION.endswith(".v2")
    assert {row["candidate_kind"] for row in queue} == {"vul", "nonvul"}
    assert records[0]["source_id"] in {row["source_id"] for row in queue}
    assert records[5]["source_id"] in {row["source_id"] for row in queue}
    mandatory = [row for row in queue if row["risk_reasons"]]
    assert all(row["enhanced_review"] for row in mandatory)
    assert "double_review" not in queue[0]
    assert {row["assigned_batch"] for row in queue} <= {0, 1, 2}
    assert first["selection"]["mandatory_risk_population"] == 2
    assert second["selection"]["selected"] == {"nonvul": 3, "vul": 3}
    vul_clusters = {
        row["provenance"]["repair_cluster_id"]
        for row in queue
        if row["candidate_kind"] == "vul"
    }
    assert len(vul_clusters) == 3
    nonvul_rows = [row for row in queue if row["candidate_kind"] == "nonvul"]
    assert all(len(row["same_file_retained_vul_context"]) == 1 for row in nonvul_rows)
    for row in nonvul_rows:
        context = row["same_file_retained_vul_context"][0]
        association = row["provenance"]["associations"][0]
        pair_index = int(association["logical_task_id"].rsplit("-", 1)[1])
        assert context == {
            "logical_task_id": association["logical_task_id"],
            "cve_id": f"CVE-2026-{10000 + pair_index:05d}",
            "description": f"CVE description {pair_index}",
            "cwe_id": records[pair_index]["cwe_id"],
            "path": {
                "old_path": f"src/value_{pair_index}.c",
                "new_path": f"src/value_{pair_index}.c",
            },
            "retained_vul_candidates": [
                {
                    "source_id": f"source-{pair_index:04d}",
                    "changed_blocks": [
                        {
                            "block_id": f"block-{pair_index}",
                            "kind": "function",
                            "symbol": f"function_{pair_index}",
                            "before_range": {"start_line": 1, "end_line": 1},
                            "after_range": {"start_line": 1, "end_line": 1},
                        }
                    ],
                    "changed_symbols": [f"function_{pair_index}"],
                    "changed_lines": {
                        "before_original": [{"start_line": 1, "end_line": 1}],
                        "after_original": [{"start_line": 1, "end_line": 1}],
                        "rendered": [{"start_line": 1, "end_line": 1}],
                    },
                }
            ],
        }
    assert first["selection"]["enhanced_review"] == len(mandatory)
    assert (
        first["selection"]["enhanced_review_rule"]
        == "risk_reasons_nonempty_requires_one_deeper_review"
    )


def test_build_queue_rejects_tampered_sample_manifest(tmp_path: Path) -> None:
    data_root, run_id, audit_dir, _, _ = _fixture(tmp_path)
    sample_path = audit_dir / "sample_manifest.jsonl"
    sample_path.write_text(sample_path.read_text() + "{}\n", encoding="utf-8")
    with pytest.raises(HumanReviewError, match="output hash differs"):
        build_human_review_queue(
            data_root=data_root,
            run_id=run_id,
            audit_dir=audit_dir,
            output_dir=(tmp_path / "queue").resolve(),
            vul_target=3,
            nonvul_target=3,
        )


def test_retained_vul_context_is_bound_by_queue_hash(tmp_path: Path) -> None:
    data_root, run_id, audit_dir, _, _ = _fixture(tmp_path)
    queue_dir = (tmp_path / "queue").resolve()
    build_human_review_queue(
        data_root=data_root,
        run_id=run_id,
        audit_dir=audit_dir,
        output_dir=queue_dir,
        vul_target=3,
        nonvul_target=3,
    )
    queue_path = queue_dir / "review_queue.jsonl"
    queue = [json.loads(line) for line in queue_path.read_text().splitlines()]
    nonvul = next(row for row in queue if row["candidate_kind"] == "nonvul")
    nonvul["same_file_retained_vul_context"][0]["description"] = (
        "tampered description"
    )
    _write_jsonl(queue_path, queue)
    verdicts = (tmp_path / "verdicts.jsonl").resolve()
    verdicts.write_bytes((queue_dir / "verdict_template.jsonl").read_bytes())
    with pytest.raises(HumanReviewError, match="output binding differs"):
        validate_human_review_verdicts(
            queue_dir=queue_dir,
            verdicts_path=verdicts,
        )


def test_mandatory_risks_cannot_be_silently_dropped() -> None:
    descriptors = [
        {
            "source_id": f"source-{index}",
            "kind": "vul",
            "risks": ("macro_shadow",),
            "risk_tier": "mandatory",
            "project": "owner/project",
            "cwe_bucket": "CWE-79",
            "size_bucket": "small_129_512",
            "diversity_keys": (f"repair_cluster:{index}",),
            "selection_hash": f"{index:064x}",
            "stratum": (
                "mandatory",
                "owner/project",
                "CWE-79",
                "small_129_512",
            ),
        }
        for index in range(3)
    ]
    with pytest.raises(HumanReviewError, match="above the review target"):
        _select_kind(descriptors, target=2, kind="vul")


def test_nonvul_context_fails_closed_without_same_file_retained_vul() -> None:
    with pytest.raises(HumanReviewError, match="has no retained vul"):
        _same_file_retained_vul_context(
            nonvul_source_id="nonvul-source",
            nonvul_sidecar={
                "associations": [
                    {
                        "logical_task_id": "logical-task",
                        "cve_id": "CVE-2026-12345",
                        "old_path": "src/value.c",
                        "new_path": "src/value.c",
                    }
                ]
            },
            retained_index={},
        )


def test_verdict_gate_requires_complete_valid_rows_and_zero_serious(
    tmp_path: Path,
) -> None:
    data_root, run_id, audit_dir, _, _ = _fixture(tmp_path)
    queue_dir = (tmp_path / "queue").resolve()
    build_human_review_queue(
        data_root=data_root,
        run_id=run_id,
        audit_dir=audit_dir,
        output_dir=queue_dir,
        vul_target=3,
        nonvul_target=3,
    )
    template = [
        json.loads(line)
        for line in (queue_dir / "verdict_template.jsonl").read_text().splitlines()
    ]
    assert all("enhanced_review" in row for row in template)
    assert all("double_review" not in row for row in template)
    for row in template:
        row["reviewer_id"] = "reviewer-a"
        row["verdict"] = "PASS"
    verdicts = (tmp_path / "verdicts.jsonl").resolve()
    _write_jsonl(verdicts, template)
    output = (tmp_path / "verdict_result.json").resolve()
    result = validate_human_review_verdicts(
        queue_dir=queue_dir,
        verdicts_path=verdicts,
        output_path=output,
    )
    assert result["status"] == "passed"
    assert result["verdict"] == {"LOOSE": 0, "PASS": 6, "SERIOUS": 0}
    assert json.loads(output.read_text(encoding="utf-8")) == result
    with pytest.raises(FileExistsError, match="already exists"):
        validate_human_review_verdicts(
            queue_dir=queue_dir,
            verdicts_path=verdicts,
            output_path=output,
        )

    template[0]["verdict"] = "SERIOUS"
    template[0]["notes"] = "Wrong route; must block release."
    _write_jsonl(verdicts, template)
    result = validate_human_review_verdicts(
        queue_dir=queue_dir, verdicts_path=verdicts
    )
    assert result["status"] == "failed"
    assert result["verdict"]["SERIOUS"] == 1

    template[0]["verdict"] = ""
    with pytest.raises(HumanReviewError, match="must be PASS"):
        _write_jsonl(verdicts, template)
        validate_human_review_verdicts(queue_dir=queue_dir, verdicts_path=verdicts)

    template[0]["verdict"] = "PASS"
    template[0]["notes"] = ""
    template[0]["enhanced_review"] = not template[0]["enhanced_review"]
    _write_jsonl(verdicts, template)
    with pytest.raises(HumanReviewError, match="Verdict identity differs"):
        validate_human_review_verdicts(queue_dir=queue_dir, verdicts_path=verdicts)


def test_verdict_gate_rejects_stale_canonical_candidate_inputs(
    tmp_path: Path,
) -> None:
    data_root, run_id, audit_dir, _, _ = _fixture(tmp_path)
    queue_dir = (tmp_path / "queue").resolve()
    build_human_review_queue(
        data_root=data_root,
        run_id=run_id,
        audit_dir=audit_dir,
        output_dir=queue_dir,
        vul_target=3,
        nonvul_target=3,
    )
    verdicts = (tmp_path / "verdicts.jsonl").resolve()
    template = [
        json.loads(line)
        for line in (queue_dir / "verdict_template.jsonl").read_text().splitlines()
    ]
    for row in template:
        row["reviewer_id"] = "reviewer-a"
        row["verdict"] = "PASS"
    _write_jsonl(verdicts, template)

    records_path = data_root / "processed" / run_id / "records.jsonl"
    records_path.write_bytes(records_path.read_bytes() + b"\n")

    with pytest.raises(HumanReviewError, match="queue input hash differs: records_jsonl"):
        validate_human_review_verdicts(
            queue_dir=queue_dir,
            verdicts_path=verdicts,
        )
