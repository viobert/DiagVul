from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from diagvul.collection.candidate_build.audit import (
    CandidateAuditError,
    FIXED_SAMPLE_SEED,
    NONVUL_ASSOCIATION_FIELDS,
    _block_matches_source,
    _build_sample_manifest,
    _changed_symbol_call_aliases,
    _expected_vul_scope_gate_identities,
    _load_scoped_interim_state_inventory,
    _logical_source_descriptor,
    _path_risks,
    _reject_non_first_parent_merge_delta,
    _validate_nonvul_association_internal,
    _validate_record,
    _verify_changed_symbol_direct_callers,
    _verify_nonvul_selection_replay,
    _verify_nonvul_sample_association,
    _verify_scoped_vul_gate_replay,
    _verify_vul_sample_association,
)
from diagvul.collection.candidate_build.pipeline import ITEM_SCHEMA_VERSION
from diagvul.collection.source.extract import (
    CandidateInventory,
    CandidateInventoryOutcome,
    SourceDirectCalls,
    VulnerabilityGroup,
)
from diagvul.collection.source.rendering import _render_side
from diagvul.collection.source.schema import LineRange, SourceBlock


def _record(index: int, *, label: bool) -> dict:
    suffix = f"{index:064x}"
    return {
        "id": index,
        "source_id": (
            f"fresh_cve_vul_{suffix}" if label else f"fresh_cve_nonvul_{suffix}"
        ),
        "split": "all",
        "project": "owner/project",
        "cwe_id": ["CWE-79"] if label else [],
        "code": f"int function_{index}(void) {{ return {index}; }}",
        "fixed_code": (
            f"int function_{index}(void) {{ return {index + 1}; }}" if label else ""
        ),
        "lines": [1] if label else [],
        "description": "description" if label else "",
        "label": label,
    }


def _provenance(record: dict, *, association: dict) -> dict:
    association = dict(association)
    association["candidate_kind"] = "vul" if record["label"] else "nonvul"
    if record["label"]:
        association["metadata"] = {"description": record["description"]}
    return {
        "source_id": record["source_id"],
        "token_count": 100,
        "associations": [association],
    }


def _association(cve_id: str, *, risk: str | None = None) -> dict:
    result = {
        "cve_id": cve_id,
        "old_path": "src/value.c",
        "new_path": "src/value.c",
        "parser_compatibility": [],
        "isolation_issues": [],
        "blocks": [{}],
    }
    if risk == "macro":
        result["parser_compatibility"] = ["_In_"]
    elif risk == "multi_block":
        result["blocks"] = [{}, {}]
    elif risk == "test_path":
        result["old_path"] = result["new_path"] = "tests/value_test.c"
    return result


def test_sample_manifest_routes_all_risk_and_uses_fixed_fractions() -> None:
    records: list[dict] = []
    provenance: list[dict] = []
    validated: list[dict] = []
    for index in range(8):
        record = _record(index, label=True)
        risk = "macro" if index == 0 else None
        records.append(record)
        provenance.append(
            _provenance(record, association=_association("CVE-2026-10000", risk=risk))
        )
        validated.append(
            {
                "candidate_kind": "vul",
                "association_count": 1,
                "cve_ids": ["CVE-2026-10000"],
            }
        )
    for offset in range(12):
        index = len(records)
        record = _record(index, label=False)
        cve_id = "CVE-2026-20000" if offset < 6 else "CVE-2026-20001"
        risk = "test_path" if offset == 0 else None
        records.append(record)
        provenance.append(_provenance(record, association=_association(cve_id, risk=risk)))
        validated.append(
            {
                "candidate_kind": "nonvul",
                "association_count": 1,
                "cve_ids": [cve_id],
            }
        )

    first, statistics = _build_sample_manifest(records, provenance, validated)
    second, repeated_statistics = _build_sample_manifest(records, provenance, validated)

    assert first == second
    assert statistics == repeated_statistics
    assert statistics["seed"] == FIXED_SAMPLE_SEED
    by_id = {row["record_id"]: row for row in first}
    assert "risk:macro_shadow" in by_id[0]["inclusion_reasons"]
    assert "risk:path_test" in by_id[8]["inclusion_reasons"]
    assert statistics["ordinary_vul_population"] == 7
    assert statistics["ordinary_vul_selected"] == math.ceil(7 * 0.25)
    assert statistics["nonvul_cves_covered"] == 2
    covered = {
        reason.removeprefix("coverage:nonvul_cve:")
        for row in first
        for reason in row["inclusion_reasons"]
        if reason.startswith("coverage:nonvul_cve:")
    }
    assert covered == {"CVE-2026-20000", "CVE-2026-20001"}


def test_path_routing_is_specific_and_composable() -> None:
    assert _path_risks("tests/generated/example_test.c") == {
        "path_test",
        "path_demo",
        "path_generated",
    }
    assert _path_risks("third_party/library/value.cc") == {"path_vendor"}
    assert _path_risks("deps/picotls/t/picotls.c") == {
        "path_test",
        "path_vendor",
    }
    assert _path_risks("contrib/libtests/pnggetset.c") == {"path_test"}
    assert _path_risks("contrib/mod_sftp/fxp.c") == set()
    assert _path_risks("src/value.c") == set()


def test_audit_independently_rejects_non_first_parent_merge_delta() -> None:
    first_parent = "a" * 40
    second_parent = "b" * 40
    merge_manifest = SimpleNamespace(parents=(first_parent, second_parent))

    _reject_non_first_parent_merge_delta(merge_manifest, first_parent)
    with pytest.raises(CandidateAuditError, match="non-first-parent merge delta"):
        _reject_non_first_parent_merge_delta(merge_manifest, second_parent)

    single_parent_manifest = SimpleNamespace(parents=(first_parent,))
    _reject_non_first_parent_merge_delta(single_parent_manifest, first_parent)


def test_scope_gate_replay_ranks_bundle_only_after_explicit_and_token_gates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from diagvul.collection.candidate_build import audit

    scope = (
        "CVE-2026-10000",
        "https://example.test/owner/repo.git",
        "a" * 40,
    )

    def candidate(
        index: int,
        *,
        strong: bool,
        component: bool,
        bundle: bool,
        score: int,
        tokens: int,
    ) -> dict:
        return {
            "code": f"TOKENS_{tokens}:before:{index}",
            "fixed_code": f"TOKENS_{tokens}:after:{index}",
            "association": {
                "logical_task_id": f"{index + 1:064x}",
                "group_index": index,
                "cve_id": scope[0],
                "repository": scope[1],
                "fix_commit": scope[2],
                "commit_message": "Fix vulnerability",
                "evidence_changed_file_count": 1,
                "evidence_source_file_count": 1,
                "metadata": {"description": "named_fn in named_component"},
                "test_strong": strong,
                "test_component": component,
                "test_bundle": bundle,
                "test_score": score,
            },
        }

    raw = [
        # A larger score cannot dominate because explicit function scope rejects it.
        candidate(0, strong=False, component=True, bundle=True, score=100, tokens=10),
        # A larger score cannot dominate because the token gate rejects it.
        candidate(1, strong=True, component=True, bundle=True, score=90, tokens=100),
        candidate(2, strong=True, component=True, bundle=True, score=20, tokens=10),
        candidate(3, strong=True, component=True, bundle=True, score=10, tokens=10),
        candidate(4, strong=True, component=True, bundle=False, score=0, tokens=10),
        candidate(5, strong=True, component=False, bundle=False, score=0, tokens=10),
    ]
    monkeypatch.setattr(
        audit,
        "extract_strong_explicit_function_names",
        lambda _description: ("named_fn",),
    )
    monkeypatch.setattr(
        audit,
        "extract_explicit_component_names",
        lambda _description: ("named_component",),
    )
    monkeypatch.setattr(
        audit,
        "extract_explicit_source_paths",
        lambda _description: (),
    )
    monkeypatch.setattr(
        audit,
        "vul_association_strong_function_matches",
        lambda association: ("named_fn",) if association["test_strong"] else (),
    )
    monkeypatch.setattr(
        audit,
        "vul_association_explicit_component_matches",
        lambda association: (
            ("named_component",) if association["test_component"] else ()
        ),
    )
    monkeypatch.setattr(
        audit,
        "vul_association_is_dependency_bundle",
        lambda association: association["test_bundle"],
    )
    monkeypatch.setattr(
        audit,
        "vul_association_metadata_relevance_score",
        lambda association: association["test_score"],
    )
    monkeypatch.setattr(
        audit,
        "count_code_tokens",
        lambda _tokenizer, text: int(text.split("TOKENS_", 1)[1].split(":", 1)[0]),
    )

    semantic_side_hashes: set[str] = set()
    expected, statistics = _expected_vul_scope_gate_identities(
        raw,
        tokenizer=object(),
        max_src_tokens=50,
        semantic_vul_side_hashes=semantic_side_hashes,
    )

    assert expected == {
        (f"{3:064x}", 2),
        (f"{5:064x}", 4),
    }
    assert statistics == {
        "raw_vul_candidates": 6,
        "explicit_scope_eligible": 4,
        "token_eligible": 3,
        "accepted_vul_associations": 2,
        "scope_gate_replay_failures": 0,
    }
    assert semantic_side_hashes == {
        hashlib.sha256(raw[index][field].encode()).hexdigest()
        for index in (1, 2, 3, 4)
        for field in ("code", "fixed_code")
    }

    monkeypatch.setattr(
        audit,
        "_read_bound_interim_state",
        lambda _entry: {"vul_candidates": raw},
    )
    final = [
        {
            "candidate_kind": "vul",
            "associations": [
                raw[2]["association"],
                raw[4]["association"],
            ],
        }
    ]
    assert _verify_scoped_vul_gate_replay(
        [SimpleNamespace()],
        final,
        tokenizer=object(),
        max_src_tokens=50,
    ) == statistics

    final[0]["associations"] = [raw[2]["association"]]
    with pytest.raises(CandidateAuditError, match="independently replayed"):
        _verify_scoped_vul_gate_replay(
            [SimpleNamespace()],
            final,
            tokenizer=object(),
            max_src_tokens=50,
        )

    # A named symbol may describe another-language detail while an explicit
    # C/C++ path already disambiguates this source scope.  With no raw symbol
    # match, the producer deliberately keeps the path-matched candidates.
    monkeypatch.setattr(
        audit,
        "extract_explicit_source_paths",
        lambda _description: ("src/value.c",),
    )
    path_scoped = [
        candidate(6, strong=False, component=True, bundle=False, score=0, tokens=10),
        candidate(7, strong=False, component=True, bundle=False, score=0, tokens=10),
    ]
    expected_with_path, _ = _expected_vul_scope_gate_identities(
        path_scoped,
        tokenizer=object(),
        max_src_tokens=50,
    )
    assert expected_with_path == {
        (f"{7:064x}", 6),
        (f"{8:064x}", 7),
    }
    path_scoped[1]["association"]["test_strong"] = True
    expected_with_one_match, _ = _expected_vul_scope_gate_identities(
        path_scoped,
        tokenizer=object(),
        max_src_tokens=50,
    )
    assert expected_with_one_match == {(f"{8:064x}", 7)}

    component_scoped = [
        candidate(8, strong=False, component=False, bundle=False, score=0, tokens=10),
        candidate(9, strong=False, component=True, bundle=False, score=0, tokens=10),
    ]
    expected_with_component_match, _ = _expected_vul_scope_gate_identities(
        component_scoped,
        tokenizer=object(),
        max_src_tokens=50,
    )
    assert expected_with_component_match == {(f"{10:064x}", 9)}


def test_scope_gate_replay_excludes_generic_merge_after_oversized_anchor_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from diagvul.collection.candidate_build import audit

    raw = []
    for index, tokens in enumerate((10, 10, 10, 100)):
        raw.append(
            {
                "code": f"TOKENS_{tokens}:before:{index}",
                "fixed_code": f"TOKENS_{tokens}:after:{index}",
                "association": {
                    "logical_task_id": f"{index + 1:064x}",
                    "group_index": index,
                    "cve_id": "CVE-2026-44453",
                    "repository": "https://example.test/h2o/h2o.git",
                    "fix_commit": "b" * 40,
                    "commit_message": "Merge commit from fork\n\nFix static files",
                    "evidence_changed_file_count": 10,
                    "evidence_source_file_count": 6,
                    "metadata": {"description": "Static files can exhaust stack."},
                },
            }
        )

    monkeypatch.setattr(
        audit,
        "extract_strong_explicit_function_names",
        lambda _description: (),
    )
    monkeypatch.setattr(
        audit, "extract_explicit_component_names", lambda _description: ()
    )
    monkeypatch.setattr(
        audit, "extract_explicit_source_paths", lambda _description: ()
    )
    monkeypatch.setattr(
        audit, "vul_association_strong_function_matches", lambda _association: ()
    )
    monkeypatch.setattr(
        audit, "vul_association_explicit_component_matches", lambda _association: ()
    )
    monkeypatch.setattr(
        audit, "vul_association_is_dependency_bundle", lambda _association: False
    )
    monkeypatch.setattr(
        audit,
        "count_code_tokens",
        lambda _tokenizer, text: int(text.split("TOKENS_", 1)[1].split(":", 1)[0]),
    )

    expected, statistics = _expected_vul_scope_gate_identities(
        raw,
        tokenizer=object(),
        max_src_tokens=50,
    )

    assert expected == set()
    assert statistics == {
        "raw_vul_candidates": 4,
        "explicit_scope_eligible": 1,
        "token_eligible": 0,
        "accepted_vul_associations": 0,
        "scope_gate_replay_failures": 0,
    }


def test_scope_gate_replay_applies_human_audited_positive_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from diagvul.collection.candidate_build import audit

    raw = [
        {
            "code": f"before:{index}",
            "fixed_code": f"after:{index}",
            "association": {
                "logical_task_id": f"{index + 1:064x}",
                "group_index": index,
                "cve_id": "CVE-2026-33996",
                "repository": "https://example.test/owner/repo.git",
                "fix_commit": "a" * 40,
                "commit_message": "Fix vulnerability",
                "evidence_changed_file_count": 1,
                "evidence_source_file_count": 1,
                "metadata": {"description": "A vulnerability is fixed."},
                "test_audited_scope": decision,
            },
        }
        for index, decision in enumerate((False, True, None))
    ]
    monkeypatch.setattr(
        audit,
        "extract_strong_explicit_function_names",
        lambda _description: ("named_sink",),
    )
    monkeypatch.setattr(
        audit, "extract_explicit_component_names", lambda _description: ()
    )
    monkeypatch.setattr(
        audit, "extract_explicit_source_paths", lambda _description: ()
    )
    monkeypatch.setattr(
        audit, "vul_association_strong_function_matches", lambda _association: ()
    )
    monkeypatch.setattr(
        audit, "vul_association_explicit_component_matches", lambda _association: ()
    )
    monkeypatch.setattr(
        audit, "vul_association_is_dependency_bundle", lambda _association: False
    )
    monkeypatch.setattr(audit, "count_code_tokens", lambda _tokenizer, _text: 10)
    monkeypatch.setattr(
        audit,
        "audited_vul_scope_decision",
        lambda association: (
            None
            if association["test_audited_scope"] is None
            else {"allowed": association["test_audited_scope"]}
        ),
    )

    expected, statistics = _expected_vul_scope_gate_identities(
        raw,
        tokenizer=object(),
        max_src_tokens=50,
    )

    # The audited-positive row is authoritative even though the generic name
    # heuristic would reject it.  With no audited rule, the same mismatch is
    # still excluded.
    assert expected == {(f"{2:064x}", 1)}
    assert statistics == {
        "raw_vul_candidates": 3,
        "explicit_scope_eligible": 1,
        "token_eligible": 1,
        "accepted_vul_associations": 1,
        "scope_gate_replay_failures": 0,
    }


def test_nonvul_replay_closes_insufficient_pool_global_dedup_and_missing_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from diagvul.collection.candidate_build import audit

    repository = "https://example.test/owner/repo.git"
    fix_commit = "a" * 40
    cves = ("CVE-2026-10000", "CVE-2026-10001")
    task_ids = ("1" * 64, "2" * 64)

    def association(cve_id: str, logical_task_id: str, block: str) -> dict:
        return {
            "candidate_kind": "nonvul",
            "logical_task_id": logical_task_id,
            "cve_id": cve_id,
            "repository": repository,
            "fix_commit": fix_commit,
            "old_path": f"src/{block}.c",
            "new_path": f"src/{block}.c",
            "before_range": {"start_line": 1, "end_line": 1},
            "evidence_id": f"evidence-{block}",
            "direct_call_spellings": [],
        }

    shared_code = "int shared(void) { return 0; }"
    unique_code = "int unique(void) { return 1; }"
    shared_a = {
        "code": shared_code,
        "association": association(cves[0], task_ids[0], "shared-a"),
    }
    unique_a = {
        "code": unique_code,
        "association": association(cves[0], task_ids[0], "unique-a"),
    }
    shared_b = {
        "code": shared_code,
        "association": association(cves[1], task_ids[1], "shared-b"),
    }
    states = {
        "a": {
            "logical_task_id": task_ids[0],
            "source": {"cve_id": cves[0]},
            "nonvul_pool_total": 2,
            "nonvul_candidates": [shared_a, unique_a],
        },
        "b": {
            "logical_task_id": task_ids[1],
            "source": {"cve_id": cves[1]},
            "nonvul_pool_total": 1,
            "nonvul_candidates": [shared_b],
        },
    }
    monkeypatch.setattr(
        audit,
        "_read_bound_interim_state",
        lambda entry: states[entry.key],
    )
    monkeypatch.setattr(audit, "count_code_tokens", lambda _tokenizer, _code: 10)

    vul_associations = [
        {
            "logical_task_id": task_id,
            "cve_id": cve_id,
            "repository": repository,
            "fix_commit": fix_commit,
            "blocks": [
                {
                    "patch_seeded": True,
                    "kind": "function",
                    "symbol": f"changed_{index}",
                }
            ],
        }
        for index, (cve_id, task_id) in enumerate(zip(cves, task_ids, strict=True))
    ]
    shared_sha = hashlib.sha256(shared_code.encode()).hexdigest()
    unique_sha = hashlib.sha256(unique_code.encode()).hexdigest()
    provenance = [
        {"candidate_kind": "vul", "associations": vul_associations},
        {
            "candidate_kind": "nonvul",
            "code_sha256": shared_sha,
            "token_count": 10,
            "associations": [shared_a["association"], shared_b["association"]],
        },
        {
            "candidate_kind": "nonvul",
            "code_sha256": unique_sha,
            "token_count": 10,
            "associations": [unique_a["association"]],
        },
    ]
    producer_statistics = {
        "raw_nonvul_file_pool_candidates": 3,
        "retained_nonvul_file_pool_candidates": 3,
        "no_retained_vul_same_file_nonvul_removed": 0,
        "nonvul_state_pool_truncated_sources": 0,
        "nonvul_state_pool_truncated_cves": 0,
        "eligible_nonvul_state_pool_truncated_cves": 0,
        "nonvul_candidates": 2,
        "cross_label_nonvul_removed": 0,
        "changed_symbol_direct_caller_nonvul_removed": 0,
        "oversized_nonvul_removed": 0,
        "source_cves": 2,
        "nonvul_cves": 2,
        "nonvul_cves_zero_selected": 0,
        "nonvul_cves_below_target_min": 2,
        "nonvul_per_cve_before_global_dedup": {"1": 1, "2": 1},
    }
    entries = [
        SimpleNamespace(key="a", logical_task_id=task_ids[0]),
        SimpleNamespace(key="b", logical_task_id=task_ids[1]),
    ]

    replay = _verify_nonvul_selection_replay(
        entries,
        provenance,
        tokenizer=object(),
        max_src_tokens=100,
        scoped_cves=cves,
        nonvul_per_cve=7,
        nonvul_target_min=5,
        semantic_vul_side_hashes=(),
        producer_statistics=producer_statistics,
    )
    assert replay["status"] == "passed"
    assert replay["nonvul_candidates"] == 2
    assert replay["nonvul_per_cve_before_global_dedup"] == {"1": 1, "2": 1}

    with pytest.raises(CandidateAuditError, match="Final nonvul candidates differ"):
        _verify_nonvul_selection_replay(
            entries,
            provenance[:-1],
            tokenizer=object(),
            max_src_tokens=100,
            scoped_cves=cves,
            nonvul_per_cve=7,
            nonvul_target_min=5,
            semantic_vul_side_hashes=(),
            producer_statistics=producer_statistics,
        )

    states["a"]["nonvul_pool_total"] = 3
    with pytest.raises(CandidateAuditError, match="truncated retained state pool"):
        _verify_nonvul_selection_replay(
            entries,
            provenance,
            tokenizer=object(),
            max_src_tokens=100,
            scoped_cves=cves,
            nonvul_per_cve=7,
            nonvul_target_min=5,
            semantic_vul_side_hashes=(),
            producer_statistics=producer_statistics,
        )


def _interim_task(index: int) -> SimpleNamespace:
    logical_task_id = f"{index:064x}"
    return SimpleNamespace(
        logical_task_id=logical_task_id,
        cve_id=f"CVE-2026-{10000 + index}",
        date_published="2026-02-01T00:00:00Z",
        source_run_id="source_run",
        source_task=SimpleNamespace(
            task_id=f"source-task-{index}",
            evidence_id=f"evidence-{index}",
            repository="https://example.test/owner/repo.git",
            fix_commit="a" * 40,
            source_file_index=index,
        ),
        status="M",
        old_path=f"src/value_{index}.c",
        new_path=f"src/value_{index}.c",
        reconciliation_snapshot_sha="b" * 40,
        reconciliation_record_path=f"records/{index}.json",
    )


def _sealed_empty_interim_state(task: SimpleNamespace) -> dict:
    value = {
        "schema_version": ITEM_SCHEMA_VERSION,
        "logical_task_id": task.logical_task_id,
        "source": _logical_source_descriptor(task),
        "status": "excluded",
        "vul_candidates": [],
        "nonvul_candidates": [],
        "nonvul_pool_total": 0,
        "issues": [
            {
                "code": "test_exclusion",
                "message": "Excluded for the audit inventory test.",
                "review": False,
                "context": {},
            }
        ],
    }
    value["content_sha256"] = hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return value


def _write_interim_state(items_root: Path, task: SimpleNamespace, value: dict) -> Path:
    path = items_root / task.logical_task_id[:2] / f"{task.logical_task_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _expected_state_inventory(tasks: list[SimpleNamespace], states: list[dict]) -> dict:
    rows = sorted(
        [task.logical_task_id, state["content_sha256"]]
        for task, state in zip(tasks, states, strict=True)
    )
    identity = hashlib.sha256(
        json.dumps(
            rows,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": "cvedata_collect.candidate_build.state_inventory.v1",
        "items": len(rows),
        "identity_sha256": f"sha256:{identity}",
    }


def test_interim_state_inventory_is_exact_schema_bound_and_symlink_free(
    tmp_path: Path,
) -> None:
    tasks = [_interim_task(1), _interim_task(2)]
    states = [_sealed_empty_interim_state(task) for task in tasks]
    items_root = tmp_path / "valid" / "items"
    for task, state in zip(tasks, states, strict=True):
        _write_interim_state(items_root, task, state)
    expected = _expected_state_inventory(tasks, states)

    files, inventory = _load_scoped_interim_state_inventory(
        items_root,
        tasks=tasks,
        expected_inventory=expected,
    )

    assert [entry.logical_task_id for entry in files] == sorted(
        task.logical_task_id for task in tasks
    )
    assert inventory == expected

    missing_root = tmp_path / "missing" / "items"
    _write_interim_state(missing_root, tasks[0], states[0])
    with pytest.raises(CandidateAuditError, match="differs from scoped tasks"):
        _load_scoped_interim_state_inventory(
            missing_root,
            tasks=tasks,
            expected_inventory=expected,
        )

    extra_root = tmp_path / "extra" / "items"
    for task, state in zip(tasks, states, strict=True):
        _write_interim_state(extra_root, task, state)
    (extra_root / "ff").mkdir()
    (extra_root / "ff" / f"{'f' * 64}.json").write_text("{}", encoding="utf-8")
    with pytest.raises(CandidateAuditError, match="differs from scoped tasks"):
        _load_scoped_interim_state_inventory(
            extra_root,
            tasks=tasks,
            expected_inventory=expected,
        )

    symlink_root = tmp_path / "symlink" / "items"
    for task, state in zip(tasks, states, strict=True):
        _write_interim_state(symlink_root, task, state)
    target = symlink_root / tasks[0].logical_task_id[:2] / f"{tasks[0].logical_task_id}.json"
    link = symlink_root / "ff"
    link.symlink_to(target.parent, target_is_directory=True)
    with pytest.raises(CandidateAuditError, match="symlink"):
        _load_scoped_interim_state_inventory(
            symlink_root,
            tasks=tasks,
            expected_inventory=expected,
        )


@pytest.mark.parametrize("corruption", ["schema", "content_sha256", "logical_task_id"])
def test_interim_state_inventory_rejects_resealed_schema_and_identity_corruption(
    tmp_path: Path,
    corruption: str,
) -> None:
    task = _interim_task(3)
    state = _sealed_empty_interim_state(task)
    if corruption == "schema":
        state["unexpected"] = True
    elif corruption == "content_sha256":
        state["content_sha256"] = "0" * 64
    else:
        state["logical_task_id"] = "f" * 64
    if corruption != "content_sha256":
        unhashed = dict(state)
        unhashed.pop("content_sha256")
        state["content_sha256"] = hashlib.sha256(
            json.dumps(
                unhashed,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
    items_root = tmp_path / "items"
    _write_interim_state(items_root, task, state)
    expected = _expected_state_inventory([task], [state])

    with pytest.raises(CandidateAuditError):
        _load_scoped_interim_state_inventory(
            items_root,
            tasks=[task],
            expected_inventory=expected,
        )


def test_record_gate_rejects_nonvul_metadata_and_out_of_range_lines() -> None:
    nonvul = _record(0, label=False)
    nonvul["description"] = "metadata leak"
    with pytest.raises(CandidateAuditError, match="nonvul invariants"):
        _validate_record(nonvul, 0)

    vul = _record(0, label=True)
    vul["lines"] = [2]
    with pytest.raises(CandidateAuditError, match="outside code"):
        _validate_record(vul, 0)


def test_nonvul_association_requires_canonical_direct_call_spellings() -> None:
    code = "int safe(void) { return helper(); }"
    association = {
        "block_id": "block_safe",
        "kind": "function",
        "symbol": "safe",
        "direct_call_spellings": ["helper"],
        "before_range": {"start_line": 1, "end_line": 1},
        "after_range": {"start_line": 1, "end_line": 1},
        "unchanged_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
    }

    assert "direct_call_spellings" in NONVUL_ASSOCIATION_FIELDS
    _validate_nonvul_association_internal(association, {"code": code})

    for invalid in (["helper", "helper"], ["zeta", "alpha"], [""], "helper"):
        malformed = dict(association)
        malformed["direct_call_spellings"] = invalid
        with pytest.raises(CandidateAuditError, match="sorted unique"):
            _validate_nonvul_association_internal(malformed, {"code": code})


def _call_gate_sidecars(
    *,
    symbols: tuple[str, ...],
    calls: tuple[str, ...],
    nonvul_scope: tuple[str, str, str] = (
        "CVE-2026-10000",
        "https://example.test/owner/repo.git",
        "a" * 40,
    ),
) -> list[dict]:
    vul_scope = (
        "CVE-2026-10000",
        "https://example.test/owner/repo.git",
        "a" * 40,
    )
    return [
        {
            "candidate_kind": "vul",
            "source_id": "fresh_cve_vul_" + "1" * 64,
            "associations": [
                {
                    "cve_id": vul_scope[0],
                    "repository": vul_scope[1],
                    "fix_commit": vul_scope[2],
                    "blocks": [
                        {
                            "kind": "method",
                            "symbol": symbol,
                            "patch_seeded": True,
                        }
                        for symbol in symbols
                    ],
                }
            ],
        },
        {
            "candidate_kind": "nonvul",
            "source_id": "fresh_cve_nonvul_" + "2" * 64,
            "associations": [
                {
                    "cve_id": nonvul_scope[0],
                    "repository": nonvul_scope[1],
                    "fix_commit": nonvul_scope[2],
                    "direct_call_spellings": list(calls),
                }
            ],
        },
    ]


def test_changed_symbol_aliases_keep_exact_suffixes_and_all_basenames() -> None:
    qualified, basenames = _changed_symbol_call_aliases(
        ("outer::first::parse", "other::first::parse", "outer::write")
    )

    assert "outer::first::parse" in qualified
    assert "other::first::parse" in qualified
    assert "outer::write" in qualified
    assert "first::parse" not in qualified
    assert basenames == {"parse", "write"}


def test_changed_symbol_direct_caller_gate_is_scope_bound_and_fail_closed() -> None:
    _verify_changed_symbol_direct_callers(
        _call_gate_sidecars(
            symbols=("outer::first::parse",),
            calls=("first::parse",),
            nonvul_scope=(
                "CVE-2026-10001",
                "https://example.test/owner/repo.git",
                "a" * 40,
            ),
        )
    )

    with pytest.raises(CandidateAuditError, match="directly call patch-seeded"):
        _verify_changed_symbol_direct_callers(
            _call_gate_sidecars(
                symbols=("outer::first::parse", "other::first::parse"),
                calls=("parse",),
            )
        )

    with pytest.raises(CandidateAuditError, match="directly call patch-seeded"):
        _verify_changed_symbol_direct_callers(
            _call_gate_sidecars(
                symbols=("outer::first::parse",),
                calls=("::first::parse",),
            )
        )

    with pytest.raises(CandidateAuditError, match="directly call patch-seeded"):
        _verify_changed_symbol_direct_callers(
            _call_gate_sidecars(
                symbols=("parse",),
                calls=("namespace_name::parse",),
            )
        )


def test_block_source_match_allows_only_terminal_line_ending_difference() -> None:
    source = "int first(void) {\n    return 1;\n}\n\nint second(void) {\n    return 2;\n}\n"
    code = "int first(void) {\n    return 1;\n}"

    assert _block_matches_source(code, source, start_line=1, end_line=3)
    assert not _block_matches_source(
        code.replace("return 1", "return 9"),
        source,
        start_line=1,
        end_line=3,
    )
    assert not _block_matches_source(code, source, start_line=2, end_line=4)


def test_sample_vul_and_nonvul_share_isolated_reextraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from diagvul.collection.candidate_build import audit

    before = (
        "int vulnerable(void) { return 0; }\n\n"
        "int safe(void) { return 7; }\n"
    )
    after = before.replace("return 0", "return 1")
    vul_block = SourceBlock(
        block_id="block_vul",
        kind="function",
        symbol="vulnerable",
        patch_seeded=True,
        dependency_of=(),
        before_code="int vulnerable(void) { return 0; }",
        after_code="int vulnerable(void) { return 1; }",
        before_range=LineRange(1, 1),
        after_range=LineRange(1, 1),
    )
    safe_block = SourceBlock(
        block_id="block_safe",
        kind="function",
        symbol="safe",
        patch_seeded=False,
        dependency_of=(),
        before_code="int safe(void) { return 7; }",
        after_code="int safe(void) { return 7; }",
        before_range=LineRange(3, 3),
        after_range=LineRange(3, 3),
    )
    outcome = CandidateInventoryOutcome(
        inventory=CandidateInventory(
            language="c",
            vulnerability_groups=(
                VulnerabilityGroup(
                    blocks=(vul_block,),
                    before_changed_lines=(1,),
                    after_changed_lines=(1,),
                ),
            ),
            nonvul_blocks=(safe_block,),
            parser_compatibility=(),
            nonvul_direct_calls=(
                SourceDirectCalls(
                    caller_block_id=safe_block.block_id,
                    caller_symbol=safe_block.symbol,
                    direct_call_spellings=(),
                ),
            ),
        ),
        issues=(),
    )
    calls = 0

    def fake_isolated(**kwargs: object) -> CandidateInventoryOutcome:
        nonlocal calls
        calls += 1
        return outcome

    monkeypatch.setattr(audit, "extract_candidate_inventory_isolated", fake_isolated)
    material = SimpleNamespace(
        before_code=before,
        after_code=after,
        language="C",
        file_patch="patch",
    )
    rendered_before, before_map = _render_side((vul_block,), side="before")
    rendered_after, after_map = _render_side((vul_block,), side="after")
    vul_record = {"code": rendered_before, "fixed_code": rendered_after}
    vul_association = {
        "parser_compatibility": [],
        "isolation_issues": [],
        "selected_block_ids": [vul_block.block_id],
        "before_changed_original_lines": [1],
        "after_changed_original_lines": [1],
        "blocks": [vul_block.to_dict()],
        "rendered_lines": [1],
        "before_line_map": [item.to_dict() for item in before_map],
        "after_line_map": [item.to_dict() for item in after_map],
    }
    nonvul_record = {"code": safe_block.before_code}
    nonvul_association = {
        "parser_compatibility": [],
        "isolation_issues": [],
        "block_id": safe_block.block_id,
        "symbol": safe_block.symbol,
        "direct_call_spellings": [],
        "before_range": safe_block.before_range.to_dict(),
        "after_range": safe_block.after_range.to_dict(),
    }
    cache: dict[int, object] = {}

    _verify_vul_sample_association(
        vul_record,
        vul_association,
        material,
        inventory_cache=cache,
    )
    _verify_nonvul_sample_association(
        nonvul_record,
        nonvul_association,
        material,
        inventory_cache=cache,
    )

    assert calls == 1


def test_sample_nonvul_replay_rejects_changed_direct_call_spellings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from diagvul.collection.candidate_build import audit

    code = "int safe(void) { return changed(); }"
    block = SourceBlock(
        block_id="block_safe",
        kind="function",
        symbol="safe",
        patch_seeded=False,
        dependency_of=(),
        before_code=code,
        after_code=code,
        before_range=LineRange(1, 1),
        after_range=LineRange(1, 1),
    )
    outcome = CandidateInventoryOutcome(
        inventory=CandidateInventory(
            language="c",
            vulnerability_groups=(),
            nonvul_blocks=(block,),
            parser_compatibility=(),
            nonvul_direct_calls=(
                SourceDirectCalls(
                    caller_block_id=block.block_id,
                    caller_symbol=block.symbol,
                    direct_call_spellings=("changed",),
                ),
            ),
        ),
        issues=(),
    )
    monkeypatch.setattr(
        audit,
        "extract_candidate_inventory_isolated",
        lambda **_: outcome,
    )
    association = {
        "parser_compatibility": [],
        "isolation_issues": [],
        "block_id": block.block_id,
        "symbol": block.symbol,
        "direct_call_spellings": [],
        "before_range": block.before_range.to_dict(),
        "after_range": block.after_range.to_dict(),
    }

    with pytest.raises(CandidateAuditError, match="differs from extracted inventory"):
        _verify_nonvul_sample_association(
            {"code": code},
            association,
            SimpleNamespace(
                before_code=code,
                after_code=code,
                language="C",
                file_patch="patch",
            ),
            inventory_cache={},
        )

    association["direct_call_spellings"] = ["changed"]
    _verify_nonvul_sample_association(
        {"code": code},
        association,
        SimpleNamespace(
            before_code=code,
            after_code=code,
            language="C",
            file_patch="patch",
        ),
        inventory_cache={},
    )
