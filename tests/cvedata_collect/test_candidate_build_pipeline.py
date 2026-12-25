from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from diagvul.collection.candidate_build.config import CandidateBuildConfig
from diagvul.collection.candidate_build.pipeline import (
    _advisory_nonvul_reach,
    _deduplicate,
    _validate_record,
)
from diagvul.collection.candidate_build.semantic_policy import (
    vul_association_metadata_relevance_score,
)
from diagvul.collection.source.extract import (
    CandidateInventory,
    CandidateInventoryOutcome,
    CandidateIsolationIssue,
    SourceCallEdge,
)
from diagvul.collection.source.schema import LineRange, SourceBlock
from diagvul.clean.tokenization import WhitespaceTokenizer


def _config(tmp_path: Path, *, max_src_tokens: int = 12_000) -> CandidateBuildConfig:
    root = tmp_path.resolve()
    config = CandidateBuildConfig(
        data_root=root,
        rollup_collection_id="cve_20250101_20260801_logical",
        date_start=datetime(2026, 2, 1, tzinfo=timezone.utc),
        date_end=datetime(2026, 8, 1, tzinfo=timezone.utc),
        max_src_tokens=max_src_tokens,
    )
    config.validate()
    return config


def _association(
    cve_id: str,
    logical_task_id: str,
    *,
    group_index: int = 0,
) -> dict[str, Any]:
    suffix = logical_task_id.replace("_", "")
    return {
        "logical_task_id": logical_task_id,
        "cve_id": cve_id,
        "repository": "https://example.com/owner/project.git",
        "fix_commit": (suffix + "a" * 40)[:40],
        "commit_message": "Fix vulnerability",
        "old_path": "src/example.c",
        "group_index": group_index,
        "selected_block_ids": [f"block:{logical_task_id}:{group_index}"],
        "evidence_id": f"evidence:{logical_task_id}",
        "evidence_changed_file_count": 1,
        "evidence_source_file_count": 1,
    }


def _vul_candidate(
    *,
    cve_id: str,
    logical_task_id: str,
    code: str,
    fixed_code: str,
    cwe_id: list[str] | None = None,
    lines: list[int] | None = None,
    description: str | None = None,
    symbol: str | None = None,
) -> dict[str, Any]:
    candidate_description = description or f"Description for {cve_id}"
    association = _association(cve_id, logical_task_id)
    association.update(
        {
            "candidate_kind": "vul",
            "new_path": association["old_path"],
            "metadata": {"description": candidate_description},
            "blocks": [
                {
                    "kind": "function",
                    "symbol": symbol or f"candidate_{logical_task_id}",
                    "patch_seeded": True,
                    "before_code": code,
                    "after_code": fixed_code,
                }
            ],
        }
    )
    return {
        "code": code,
        "fixed_code": fixed_code,
        "lines": [1] if lines is None else lines,
        "description": candidate_description,
        "cwe_id": ["CWE-20"] if cwe_id is None else cwe_id,
        "project": "owner/project",
        "association": association,
    }


def _nonvul_candidate(
    *,
    cve_id: str,
    logical_task_id: str,
    code: str,
    direct_call_spellings: list[str] | None = None,
) -> dict[str, Any]:
    association = _association(cve_id, logical_task_id)
    association["before_range"] = {"start_line": 1, "end_line": 1}
    association["block_id"] = f"block:{logical_task_id}:nonvul"
    association["symbol"] = f"nonvul_{logical_task_id}"
    association["direct_call_spellings"] = sorted(
        set(direct_call_spellings or [])
    )
    return {
        "code": code,
        "project": "owner/project",
        "association": association,
    }


def _state(
    tmp_path: Path,
    logical_task_id: str,
    *,
    vul: list[dict[str, Any]] | None = None,
    nonvul: list[dict[str, Any]] | None = None,
    nonvul_pool_total: int | None = None,
) -> Path:
    vul_rows = vul or []
    nonvul_rows = nonvul or []
    candidates = [*vul_rows, *nonvul_rows]
    cve_id = (
        candidates[0]["association"]["cve_id"]
        if candidates
        else "CVE-2026-9999"
    )
    path = tmp_path / f"{logical_task_id}.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "cvedata_collect.candidate_build.item.v1",
                "logical_task_id": logical_task_id,
                "source": {
                    "logical_task_id": logical_task_id,
                    "cve_id": cve_id,
                },
                "status": "processed",
                "vul_candidates": vul_rows,
                "nonvul_candidates": nonvul_rows,
                "nonvul_pool_total": (
                    len(nonvul_rows)
                    if nonvul_pool_total is None
                    else nonvul_pool_total
                ),
                "issues": [],
            }
        ),
        encoding="utf-8",
    )
    return path


def _dedup(
    paths: list[Path],
    config: CandidateBuildConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    return _deduplicate(
        paths,
        tokenizer=WhitespaceTokenizer(),
        config=config,
    )


def test_human_audited_scope_excludes_cross_cve_multi_fix_groups(
    tmp_path: Path,
) -> None:
    repository = "https://github.com/open-iscsi/open-iscsi.git"
    fix_commit = "668ca1df9c9a1e9bdd5c999ae1d67c9c8909237e"
    candidates: list[dict[str, Any]] = []
    cases = (
        (
            "CVE-2026-44943",
            "task_iqn_valid",
            "usr/discovery.c",
            "add_target_record",
            True,
        ),
        (
            "CVE-2026-44943",
            "task_iqn_wrong_socket",
            "iscsiuio/src/unix/iscsid_ipc.c",
            "iscsid_loop",
            False,
        ),
        (
            "CVE-2026-44944",
            "task_socket_valid",
            "iscsiuio/src/unix/iscsid_ipc.c",
            "iscsid_loop",
            True,
        ),
        (
            "CVE-2026-44944",
            "task_socket_wrong_iqn",
            "usr/discovery.c",
            "discovery_isns_query",
            False,
        ),
    )
    expected_codes: set[str] = set()
    state_paths: list[Path] = []
    for cve_id, task_id, path, symbol, allowed in cases:
        code = f"int {symbol}_{task_id}(void) {{ return 0; }}"
        fixed_code = f"int {symbol}_{task_id}(void) {{ return 1; }}"
        candidate = _vul_candidate(
            cve_id=cve_id,
            logical_task_id=task_id,
            code=code,
            fixed_code=fixed_code,
            description="A security repair in one section of a multi-fix commit.",
            symbol=symbol,
        )
        candidate["association"].update(
            {
                "repository": repository,
                "fix_commit": fix_commit,
                "old_path": path,
                "new_path": path,
            }
        )
        state_paths.append(_state(tmp_path, task_id, vul=[candidate]))
        candidates.append(candidate)
        if allowed:
            expected_codes.add(code)

    records, _, reviews, statistics = _dedup(state_paths, _config(tmp_path))

    assert {record["code"] for record in records if record["label"]} == expected_codes
    scope_reviews = [
        review
        for review in reviews
        if review["code"] == "audited_scope_mismatched_vul_excluded"
    ]
    assert len(scope_reviews) == 2
    assert all(
        review["context"]["audited_scope"]["allowed"] is False
        and review["context"]["audited_scope"]["rule_id"]
        in {
            "open_iscsi_cve_2026_44943_iqn_path_scope_v1",
            "open_iscsi_cve_2026_44944_control_socket_scope_v1",
        }
        for review in scope_reviews
    )
    assert statistics["raw_vul_candidates"] == 4
    assert statistics["vul_candidates"] == 2


def test_human_audited_positive_scope_overrides_sink_name_heuristic(
    tmp_path: Path,
) -> None:
    cve_id = "CVE-2026-25532"
    repository = "https://github.com/espressif/esp-idf.git"
    fix_commit = "6f6766f917bc940ffbcc97eac4765a6ab15d5f79"
    description = (
        "A truncated EAP-WSC packet underflows frag_len before it is passed "
        "to wpabuf_put_data()."
    )
    wps = _vul_candidate(
        cve_id=cve_id,
        logical_task_id="task_wps",
        code="int wps_enrollee_process_msg_frag(void) { return 0; }",
        fixed_code="int wps_enrollee_process_msg_frag(void) { return 1; }",
        description=description,
        symbol="wps_enrollee_process_msg_frag",
    )
    wps["association"]["blocks"].append(
        {
            "kind": "function",
            "symbol": "wps_process_wps_mX_req",
            "patch_seeded": True,
            "before_code": "int wps_process_wps_mX_req(void) { return 0; }",
            "after_code": "int wps_process_wps_mX_req(void) { return 1; }",
        }
    )
    dpp = _vul_candidate(
        cve_id=cve_id,
        logical_task_id="task_dpp",
        code="int gas_query_resp_rx(void) { return 0; }",
        fixed_code="int gas_query_resp_rx(void) { return 1; }",
        description=description,
        symbol="gas_query_resp_rx",
    )
    for candidate, path in (
        (
            wps,
            "components/wpa_supplicant/esp_supplicant/src/esp_wps.c",
        ),
        (
            dpp,
            "components/wpa_supplicant/esp_supplicant/src/esp_dpp.c",
        ),
    ):
        candidate["association"].update(
            {
                "repository": repository,
                "fix_commit": fix_commit,
                "old_path": path,
                "new_path": path,
                "selected_block_ids": [
                    f"block:{candidate['association']['logical_task_id']}:{index}"
                    for index, _block in enumerate(
                        candidate["association"]["blocks"]
                    )
                ],
            }
        )

    records, _, reviews, statistics = _dedup(
        [
            _state(tmp_path, "task_wps", vul=[wps]),
            _state(tmp_path, "task_dpp", vul=[dpp]),
        ],
        _config(tmp_path),
    )

    assert [record["code"] for record in records if record["label"]] == [
        wps["code"]
    ]
    assert any(
        review["code"] == "audited_scope_mismatched_vul_excluded"
        and review["logical_task_id"] == "task_dpp"
        for review in reviews
    )
    assert statistics["vul_candidates"] == 1


def test_advisory_nonvul_reach_is_bounded_to_two_undirected_call_hops() -> None:
    def block(index: int, symbol: str, body: str) -> SourceBlock:
        source_range = LineRange(index, index)
        return SourceBlock(
            block_id=f"block_{index}",
            kind="function",
            symbol=symbol,
            patch_seeded=False,
            dependency_of=(),
            before_code=body,
            after_code=body,
            before_range=source_range,
            after_range=source_range,
        )

    blocks = (
        block(1, "named_vulnerable", "int named_vulnerable(void) { return 0; }"),
        block(2, "direct", "int direct(void) { return named_vulnerable(); }"),
        block(3, "sibling", "int sibling(void) { return 0; }"),
        block(4, "second", "int second(void) { return direct(); }"),
        block(5, "third", "int third(void) { return second(); }"),
    )
    edges = (
        SourceCallEdge("block_2", "direct", "block_1", "named_vulnerable", "named_vulnerable"),
        SourceCallEdge("block_2", "direct", "block_3", "sibling", "sibling"),
        SourceCallEdge("block_4", "second", "block_2", "direct", "direct"),
        SourceCallEdge("block_5", "third", "block_4", "second", "second"),
    )

    reach = _advisory_nonvul_reach(
        "A flaw in the named_vulnerable function.", blocks, edges
    )

    assert {key: value["distance"] for key, value in reach.items()} == {
        "block_1": 0,
        "block_2": 1,
        "block_3": 2,
        "block_4": 2,
    }
    assert "block_5" not in reach


def test_process_task_keeps_isolated_group_and_routes_issue(monkeypatch: Any) -> None:
    from diagvul.collection.candidate_build import pipeline

    source_task = SimpleNamespace(
        task_id="task-id",
        evidence_id="evidence-id",
        repository="https://example.com/owner/project.git",
        fix_commit="a" * 40,
        source_file_index=0,
    )
    logical = SimpleNamespace(
        logical_task_id="logical-id",
        cve_id="CVE-2026-4242",
        date_published="2026-04-02T00:00:00Z",
        source_run_id="source-run",
        source_task=source_task,
        status="M",
        old_path="src/value.c",
        new_path="src/value.c",
        reconciliation_snapshot_sha="b" * 40,
        reconciliation_record_path="cves/2026/4xxx/CVE-2026-4242.json",
    )
    material = SimpleNamespace(
        before_code="int good(void) { return 1; }",
        after_code="int good(void) { return 2; }",
        language="C",
        file_patch="patch",
        manifest=SimpleNamespace(
            parents=("c" * 40, "d" * 40),
            resolved_commit="a" * 40,
        ),
        parent_commit="c" * 40,
    )
    reconciliation = SimpleNamespace(
        cve_id=logical.cve_id,
        snapshot_sha=logical.reconciliation_snapshot_sha,
        record_path=logical.reconciliation_record_path,
    )
    reader = SimpleNamespace(
        readers={
            "source-run": SimpleNamespace(load=lambda task: material),
        },
        read_reconciliation_cve=lambda cve_id: reconciliation,
    )
    issue = CandidateIsolationIssue(
        code="unmapped_changed_line",
        message="unsupported independent hunk",
        scope="hunk",
        hunk_indices=(0,),
        before_changed_lines=(1,),
        after_changed_lines=(1,),
        cause_context={"side": "before", "line": 1},
    )
    outcome = CandidateInventoryOutcome(
        inventory=CandidateInventory(
            language="c",
            vulnerability_groups=(object(),),  # type: ignore[arg-type]
            nonvul_blocks=(),
            parser_compatibility=(),
        ),
        issues=(issue,),
    )
    monkeypatch.setattr(
        pipeline,
        "extract_candidate_inventory_isolated",
        lambda **kwargs: outcome,
    )
    metadata = SimpleNamespace(
        description="official description",
        description_source="cna",
        description_artifact_sha256="c" * 64,
    )
    monkeypatch.setattr(
        pipeline,
        "extract_metadata_claims",
        lambda material, acquisition, **kwargs: metadata,
    )
    monkeypatch.setattr(
        pipeline,
        "_group_candidate",
        lambda *args, **kwargs: {
            "code": material.before_code,
            "fixed_code": material.after_code,
            "lines": [1],
            "description": kwargs["metadata"].description,
            "cwe_id": ["CWE-20"],
            "project": "owner/project",
            "association": {
                "candidate_kind": "vul",
                "group_index": 0,
                "commit_message": "Fix vulnerability",
                "old_path": logical.old_path,
                "new_path": logical.new_path,
                "metadata": {"description": kwargs["metadata"].description},
                "selected_block_ids": ["block_good"],
                "blocks": [
                    {
                        "kind": "function",
                        "symbol": "good",
                        "patch_seeded": True,
                        "before_code": material.before_code,
                        "after_code": material.after_code,
                    }
                ],
            },
        },
    )

    state = pipeline._process_task(logical, reader, nonvul_per_cve=7)

    assert state["status"] == "processed_with_review"
    assert len(state["vul_candidates"]) == 1
    assert state["issues"] == [issue.to_review_dict()]
    assert state["content_sha256"]

    metadata.description = (
        "The vulnerability is in lib/ssh/src/ssh_transport.erl."
    )
    excluded = pipeline._process_task(logical, reader, nonvul_per_cve=7)

    assert excluded["status"] == "review"
    assert excluded["vul_candidates"] == []
    assert [item["code"] for item in excluded["issues"]] == [
        "unmapped_changed_line",
        "advisory_path_mismatched_vul_excluded",
    ]
    path_issue = excluded["issues"][1]
    assert path_issue["review"] is False
    assert path_issue["context"]["explicit_source_paths"] == [
        "lib/ssh/src/ssh_transport.erl"
    ]
    assert path_issue["context"]["actual_source_paths"] == ["src/value.c"]


def test_process_task_excludes_non_first_parent_merge_delta_before_extraction(
    monkeypatch: Any,
) -> None:
    from diagvul.collection.candidate_build import pipeline

    first_parent = "b" * 40
    second_parent = "c" * 40
    fix_commit = "a" * 40
    source_task = SimpleNamespace(
        task_id="task-id",
        evidence_id="evidence-id",
        repository="https://example.com/owner/project.git",
        fix_commit=fix_commit,
        source_file_index=3,
    )
    logical = SimpleNamespace(
        logical_task_id="logical-id",
        cve_id="CVE-2026-4242",
        date_published="2026-04-02T00:00:00Z",
        source_run_id="source-run",
        source_task=source_task,
        status="M",
        old_path="src/value.c",
        new_path="src/value.c",
        reconciliation_snapshot_sha="d" * 40,
        reconciliation_record_path="cves/2026/4xxx/CVE-2026-4242.json",
    )
    material = SimpleNamespace(
        manifest=SimpleNamespace(
            parents=(first_parent, second_parent),
            resolved_commit=fix_commit,
        ),
        parent_commit=second_parent,
    )
    reader = SimpleNamespace(
        readers={"source-run": SimpleNamespace(load=lambda task: material)},
        read_reconciliation_cve=lambda _cve_id: pytest.fail(
            "metadata must not be read for an excluded merge-parent delta"
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "extract_candidate_inventory_isolated",
        lambda **_kwargs: pytest.fail(
            "source extraction must not run for an excluded merge-parent delta"
        ),
    )

    state = pipeline._process_task(logical, reader, nonvul_per_cve=7)

    assert state["status"] == "excluded"
    assert state["vul_candidates"] == []
    assert state["nonvul_candidates"] == []
    assert state["issues"] == [
        {
            "code": "non_first_parent_merge_delta_excluded",
            "message": (
                "A merge-commit source delta against a non-first parent is "
                "excluded from candidate construction."
            ),
            "review": False,
            "context": {
                "policy": "merge_first_parent_delta_only_v1",
                "fix_commit": fix_commit,
                "parent_count": 2,
                "parent_index": 1,
                "first_parent_commit": first_parent,
                "parent_commit": second_parent,
            },
        }
    ]
    assert state["content_sha256"]


def test_deduplicate_merges_exact_vul_pair_without_synthesizing_metadata(
    tmp_path: Path,
) -> None:
    code = "int vulnerable(void)\n{ return 0; }"
    fixed_code = "int vulnerable(void)\n{ return 1; }"
    first = _state(
        tmp_path,
        "task_b",
        vul=[
            _vul_candidate(
                cve_id="CVE-2026-0002",
                logical_task_id="task_b",
                code=code,
                fixed_code=fixed_code,
                cwe_id=["CWE-89"],
                lines=[2],
                description="Second association",
            )
        ],
    )
    second = _state(
        tmp_path,
        "task_a",
        vul=[
            _vul_candidate(
                cve_id="CVE-2026-0001",
                logical_task_id="task_a",
                code=code,
                fixed_code=fixed_code,
                cwe_id=["CWE-79"],
                lines=[1],
                description="Primary association",
            )
        ],
    )

    records, provenance, reviews, statistics = _dedup(
        [first, second], _config(tmp_path)
    )

    assert reviews == []
    assert len(records) == len(provenance) == 1
    assert records[0]["label"] is True
    assert records[0]["cwe_id"] == ["CWE-79"]
    assert records[0]["lines"] == [1]
    assert records[0]["description"] == "Primary association"
    assert [
        item["cve_id"] for item in provenance[0]["associations"]
    ] == ["CVE-2026-0001", "CVE-2026-0002"]
    assert statistics["raw_vul_candidates"] == 2
    assert statistics["exact_vul_pair_duplicate_excess"] == 1
    assert statistics["vul_candidates"] == 1


def test_deduplicate_excludes_zero_relevance_group_when_named_scope_has_match(
    tmp_path: Path,
) -> None:
    description = "A stack overflow in the vulnerable_reader function."
    relevant = _vul_candidate(
        cve_id="CVE-2026-0042",
        logical_task_id="task_relevant",
        code="int vulnerable_reader(void) { return 0; }",
        fixed_code="int vulnerable_reader(void) { return 1; }",
        description=description,
    )
    irrelevant = _vul_candidate(
        cve_id="CVE-2026-0042",
        logical_task_id="task_irrelevant",
        code="int unrelated_writer(void) { return 0; }",
        fixed_code="int unrelated_writer(void) { return 1; }",
        description=description,
    )
    fix_commit = "d" * 40
    for candidate, symbol in (
        (relevant, "vulnerable_reader"),
        (irrelevant, "unrelated_writer"),
    ):
        candidate["association"]["fix_commit"] = fix_commit
        candidate["association"]["blocks"][0]["symbol"] = symbol
    paths = [
        _state(tmp_path, "task_relevant", vul=[relevant]),
        _state(tmp_path, "task_irrelevant", vul=[irrelevant]),
    ]

    records, _, reviews, statistics = _dedup(paths, _config(tmp_path))

    assert [record["code"] for record in records if record["label"]] == [
        relevant["code"]
    ]
    assert [review["code"] for review in reviews] == [
        "advisory_named_function_mismatched_vul_excluded"
    ]
    assert reviews[0]["review"] is False
    assert statistics["raw_vul_candidates"] == 2
    assert statistics["vul_candidates"] == 1


def test_deduplicate_excludes_scope_when_explicit_function_is_entirely_missing(
    tmp_path: Path,
) -> None:
    description = "A flaw in cryptodev_op() can corrupt kernel memory."
    candidates = [
        _vul_candidate(
            cve_id="CVE-2026-21600",
            logical_task_id=f"task_netbsd_{index}",
            code=f"int before_{index}(void) {{ return 0; }}",
            fixed_code=f"int after_{index}(void) {{ return 1; }}",
            description=description,
            symbol=symbol,
        )
        for index, symbol in enumerate(("crypt_op", "crypto_dispatch"))
    ]
    for candidate in candidates:
        candidate["association"]["fix_commit"] = "b" * 40

    records, _, reviews, statistics = _dedup(
        [
            _state(
                tmp_path,
                candidate["association"]["logical_task_id"],
                vul=[candidate],
            )
            for candidate in candidates
        ],
        _config(tmp_path),
    )

    assert not [record for record in records if record["label"]]
    assert [review["code"] for review in reviews] == [
        "advisory_named_function_missing_vul_excluded",
        "advisory_named_function_missing_vul_excluded",
    ]
    assert all(
        review["context"]["strong_function_names"] == ["cryptodev_op"]
        and review["context"]["scope_strong_match_count"] == 0
        for review in reviews
    )
    assert statistics["raw_vul_candidates"] == 2
    assert statistics["vul_candidates"] == 0


def test_explicit_cpp_path_prevents_exploit_sink_name_from_emptying_scope(
    tmp_path: Path,
) -> None:
    description = (
        "A heap overflow in the mod_sftp module occurs in the fxp.c component; "
        "an attacker can redirect pr_fsio_stat() during exploitation."
    )
    candidate = _vul_candidate(
        cve_id="CVE-2026-63090",
        logical_task_id="task_proftpd_fxp",
        code="int fxp_packet_add_cache_data(void) { return 0; }",
        fixed_code="int fxp_packet_add_cache_data(void) { return 1; }",
        description=description,
        symbol="fxp_packet_add_cache_data",
    )
    candidate["association"].update(
        {
            "old_path": "contrib/mod_sftp/fxp.c",
            "new_path": "contrib/mod_sftp/fxp.c",
        }
    )

    records, _, reviews, statistics = _dedup(
        [_state(tmp_path, "task_proftpd_fxp", vul=[candidate])],
        _config(tmp_path),
    )

    assert [record["code"] for record in records if record["label"]] == [
        candidate["code"]
    ]
    assert reviews == []
    assert statistics["vul_candidates"] == 1


def test_deduplicate_keeps_only_advisory_matching_component_in_broad_commit(
    tmp_path: Path,
) -> None:
    description = "Pillow ImageCms can access memory outside an image buffer."
    candidates: list[dict[str, Any]] = []
    for logical_task_id, path, symbol in (
        ("task_imagingcms", "src/_imagingcms.c", "imagecms_transform"),
        ("task_imagingft", "src/_imagingft.c", "font_render"),
        ("task_avif", "src/_avif.c", "avif_decode"),
    ):
        candidate = _vul_candidate(
            cve_id="CVE-2026-45109",
            logical_task_id=logical_task_id,
            code=f"int {symbol}(void) {{ return 0; }}",
            fixed_code=f"int {symbol}(void) {{ return 1; }}",
            description=description,
            symbol=symbol,
        )
        candidate["association"].update(
            {
                "fix_commit": "c" * 40,
                "old_path": path,
                "new_path": path,
            }
        )
        candidates.append(candidate)

    records, _, reviews, statistics = _dedup(
        [
            _state(
                tmp_path,
                candidate["association"]["logical_task_id"],
                vul=[candidate],
            )
            for candidate in candidates
        ],
        _config(tmp_path),
    )

    assert [record["code"] for record in records if record["label"]] == [
        candidates[0]["code"]
    ]
    assert [review["code"] for review in reviews] == [
        "advisory_component_mismatched_vul_excluded",
        "advisory_component_mismatched_vul_excluded",
    ]
    assert all(
        review["context"]["explicit_components"] == ["ImageCms"]
        and review["context"]["scope_component_match_count"] == 1
        for review in reviews
    )
    assert statistics["vul_candidates"] == 1


def test_deduplicate_excludes_broad_merge_without_positive_scope_evidence(
    tmp_path: Path,
) -> None:
    description = (
        "The dns.interface configuration field accepts newline characters, "
        "allowing directive injection into generated configuration."
    )
    candidates: list[dict[str, Any]] = []
    for index in range(10):
        path = f"src/collateral_{index}.c"
        symbol = f"collateral_{index}"
        logical_task_id = f"task_pihole_{index}"
        candidate = _vul_candidate(
            cve_id="CVE-2026-39849",
            logical_task_id=logical_task_id,
            code=f"int {symbol}(void) {{ return 0; }}",
            fixed_code=f"int {symbol}(void) {{ return 1; }}",
            description=description,
            symbol=symbol,
        )
        candidate["association"].update(
            {
                "fix_commit": "f" * 40,
                "commit_message": (
                    "Merge commit from fork\n\n"
                    "Update DNS interface validation to prevent newlines"
                ),
                "old_path": path,
                "new_path": path,
                "evidence_changed_file_count": 58,
                "evidence_source_file_count": 29,
            }
        )
        candidates.append(candidate)

    records, _, reviews, statistics = _dedup(
        [
            _state(
                tmp_path,
                candidate["association"]["logical_task_id"],
                vul=[candidate],
            )
            for candidate in candidates
        ],
        _config(tmp_path),
    )

    assert not [record for record in records if record["label"]]
    assert [review["code"] for review in reviews] == [
        "generic_fork_merge_no_positive_scope_evidence_excluded"
    ] * 10
    assert all(
        review["context"]["scope_candidate_count"] == 10
        and review["context"]["generic_fork_merge"] is True
        and review["context"]["max_changed_file_count"] == 58
        and review["context"]["max_cpp_file_count"] == 29
        and review["context"]["token_eligible_exact_pair_count"] == 10
        and review["context"]["oversized_candidate_count"] == 0
        and review["context"]["policy"] == "generic_fork_merge_scope_v1"
        and "generic fork merge" in review["message"].lower()
        for review in reviews
    )
    assert statistics["raw_vul_candidates"] == 10
    assert statistics["vul_candidates"] == 0


def test_generic_fork_merge_excludes_survivors_when_relevant_anchor_is_oversized(
    tmp_path: Path,
) -> None:
    description = (
        "h2o is an HTTP server. When serving static files, h2o builds the file "
        "path on stack by calling alloca. The allocation can exceed the pthread "
        "stack size and crash the server."
    )
    candidates: list[dict[str, Any]] = []
    for index, (path, symbol) in enumerate(
        (
            ("lib/core/middleware.c", "parse_hostport"),
            ("lib/http3/qpack.c", "decode_header"),
            ("lib/http3/qpack.c", "encode_header"),
            ("lib/handler/file.c", "serve_static_file"),
        )
    ):
        logical_task_id = f"task_h2o_{index}"
        if index == 3:
            code = " ".join(["anchor_before"] * 40)
            fixed_code = " ".join(["anchor_after"] * 40)
        else:
            code = f"int {symbol}(void) {{ return 0; }}"
            fixed_code = f"int {symbol}(void) {{ return 1; }}"
        candidate = _vul_candidate(
            cve_id="CVE-2026-44453",
            logical_task_id=logical_task_id,
            code=code,
            fixed_code=fixed_code,
            description=description,
            symbol=symbol,
        )
        candidate["association"].update(
            {
                "fix_commit": "d" * 40,
                "commit_message": "Merge commit from fork\n\nFix static files",
                "old_path": path,
                "new_path": path,
                "evidence_changed_file_count": 10,
                "evidence_source_file_count": 6,
            }
        )
        candidates.append(candidate)

    records, _, reviews, statistics = _dedup(
        [
            _state(
                tmp_path,
                candidate["association"]["logical_task_id"],
                vul=[candidate],
            )
            for candidate in candidates
        ],
        _config(tmp_path, max_src_tokens=20),
    )

    assert not [record for record in records if record["label"]]
    review_codes = [review["code"] for review in reviews]
    assert review_codes.count(
        "generic_fork_merge_no_positive_scope_evidence_excluded"
    ) == 3
    assert review_codes.count("context_too_large") == 1
    assert statistics["oversized_vul_removed"] == 1
    assert statistics["vul_candidates"] == 0


def test_generic_fork_merge_keeps_small_coherent_zero_hit_scope(
    tmp_path: Path,
) -> None:
    candidates = [
        _vul_candidate(
            cve_id="CVE-2026-34155",
            logical_task_id=f"task_rauc_{index}",
            code=f"int signature_{index}(void) {{ return 0; }}",
            fixed_code=f"int signature_{index}(void) {{ return 1; }}",
            description="Malformed signatures can cause an integer range error.",
            symbol=f"signature_{index}",
        )
        for index in range(2)
    ]
    for candidate in candidates:
        candidate["association"].update(
            {
                "fix_commit": "c" * 40,
                "commit_message": "Merge commit from fork\n\nRepair signatures",
                "old_path": "src/signature.c",
                "new_path": "src/signature.c",
                "evidence_changed_file_count": 2,
                "evidence_source_file_count": 1,
            }
        )

    records, _, reviews, statistics = _dedup(
        [
            _state(
                tmp_path,
                candidate["association"]["logical_task_id"],
                vul=[candidate],
            )
            for candidate in candidates
        ],
        _config(tmp_path),
    )

    assert {record["code"] for record in records if record["label"]} == {
        candidate["code"] for candidate in candidates
    }
    assert reviews == []
    assert statistics["vul_candidates"] == 2


def test_generic_fork_merge_keeps_positive_component_match(
    tmp_path: Path,
) -> None:
    description = "Pillow ImageCms can access memory outside an image buffer."
    candidates: list[dict[str, Any]] = []
    for index in range(10):
        path = "src/_imagingcms.c" if index == 0 else f"src/collateral_{index}.c"
        symbol = "imagecms_transform" if index == 0 else f"collateral_{index}"
        logical_task_id = f"task_broad_component_{index}"
        candidate = _vul_candidate(
            cve_id="CVE-2026-45109",
            logical_task_id=logical_task_id,
            code=f"int {symbol}(void) {{ return 0; }}",
            fixed_code=f"int {symbol}(void) {{ return 1; }}",
            description=description,
            symbol=symbol,
        )
        candidate["association"].update(
            {
                "fix_commit": "e" * 40,
                "commit_message": "Merge commit from fork\n\nFix ImageCms",
                "old_path": path,
                "new_path": path,
                "evidence_changed_file_count": 40,
                "evidence_source_file_count": 20,
            }
        )
        candidates.append(candidate)

    records, _, reviews, statistics = _dedup(
        [
            _state(
                tmp_path,
                candidate["association"]["logical_task_id"],
                vul=[candidate],
            )
            for candidate in candidates
        ],
        _config(tmp_path),
    )

    assert [record["code"] for record in records if record["label"]] == [
        candidates[0]["code"]
    ]
    assert [review["code"] for review in reviews] == [
        "advisory_component_mismatched_vul_excluded"
    ] * 9
    assert statistics["vul_candidates"] == 1


def test_deduplicate_dependency_bundle_keeps_only_scope_max_relevance(
    tmp_path: Path,
) -> None:
    description = "A vulnerability in quicly stream processing permits a crash."
    candidates: list[dict[str, Any]] = []
    for logical_task_id, path, symbol in (
        ("task_quicly", "deps/quicly/lib/quicly.c", "quicly_decode"),
        ("task_picotls", "deps/picotls/lib/picotls.c", "ptls_decode"),
    ):
        candidate = _vul_candidate(
            cve_id="CVE-2026-44452",
            logical_task_id=logical_task_id,
            code=f"int {symbol}(void) {{ return 0; }}",
            fixed_code=f"int {symbol}(void) {{ return 1; }}",
            description=description,
            symbol=symbol,
        )
        candidate["association"].update(
            {
                "fix_commit": "d" * 40,
                "commit_message": (
                    "Merge pull request #123\n\nUpdate picotls and quicly"
                ),
                "old_path": path,
                "new_path": path,
            }
        )
        candidates.append(candidate)

    records, _, reviews, statistics = _dedup(
        [
            _state(
                tmp_path,
                candidate["association"]["logical_task_id"],
                vul=[candidate],
            )
            for candidate in candidates
        ],
        _config(tmp_path),
    )

    assert [record["code"] for record in records if record["label"]] == [
        candidates[0]["code"]
    ]
    assert [review["code"] for review in reviews] == [
        "dependency_bundle_dominated_vul_excluded"
    ]
    assert reviews[0]["context"]["relevance_score"] == 0
    assert reviews[0]["context"]["scope_max_relevance_score"] > 0
    assert reviews[0]["context"]["scope_candidate_count"] == 2
    assert statistics["vul_candidates"] == 1


@pytest.mark.parametrize("top_exclusion", ["explicit_scope", "token_limit"])
def test_dependency_bundle_reranks_after_higher_score_candidate_is_ineligible(
    tmp_path: Path,
    top_exclusion: str,
) -> None:
    description = (
        "A quicly issue affects alpha beta gamma delta epsilon zeta and "
        "safe_decode()."
    )

    def bundle_candidate(
        logical_task_id: str,
        *,
        code: str,
        fixed_code: str,
        symbols: tuple[str, ...],
    ) -> dict[str, Any]:
        candidate = _vul_candidate(
            cve_id="CVE-2026-44453",
            logical_task_id=logical_task_id,
            code=code,
            fixed_code=fixed_code,
            description=description,
            symbol=symbols[0],
        )
        path = f"deps/quicly/lib/{logical_task_id}.c"
        candidate["association"].update(
            {
                "fix_commit": "e" * 40,
                "commit_message": (
                    "Merge pull request #124\n\nUpdate bundled quicly dependency"
                ),
                "old_path": path,
                "new_path": path,
                "selected_block_ids": [
                    f"block:{logical_task_id}:{index}"
                    for index in range(len(symbols))
                ],
                "blocks": [
                    {
                        "kind": "function",
                        "symbol": symbol,
                        "patch_seeded": True,
                        "before_code": code,
                        "after_code": fixed_code,
                    }
                    for symbol in symbols
                ],
            }
        )
        return candidate

    low = bundle_candidate(
        "task_lower_eligible",
        code="one",
        fixed_code="two",
        symbols=("safe_decode",),
    )
    if top_exclusion == "explicit_scope":
        top = bundle_candidate(
            "task_higher_ineligible",
            code="int collateral(void) { return 0; }",
            fixed_code="int collateral(void) { return 1; }",
            symbols=("alpha", "beta", "gamma", "delta", "epsilon", "zeta"),
        )
        max_src_tokens = 12_000
        expected_top_review = "advisory_named_function_mismatched_vul_excluded"
    else:
        top = bundle_candidate(
            "task_higher_ineligible",
            code="one two three",
            fixed_code="four five six",
            symbols=(
                "safe_decode",
                "alpha",
                "beta",
                "gamma",
                "delta",
                "epsilon",
                "zeta",
            ),
        )
        max_src_tokens = 3
        expected_top_review = "context_too_large"

    assert vul_association_metadata_relevance_score(
        top["association"]
    ) > vul_association_metadata_relevance_score(low["association"])

    records, _, reviews, statistics = _dedup(
        [
            _state(tmp_path, "task_higher_ineligible", vul=[top]),
            _state(tmp_path, "task_lower_eligible", vul=[low]),
        ],
        _config(tmp_path, max_src_tokens=max_src_tokens),
    )

    assert [record["code"] for record in records if record["label"]] == [
        low["code"]
    ]
    assert any(
        review["logical_task_id"] == "task_higher_ineligible"
        and review["code"] == expected_top_review
        for review in reviews
    )
    assert not any(
        review["logical_task_id"] == "task_lower_eligible"
        for review in reviews
    )
    assert statistics["vul_candidates"] == 1


def test_vul_edit_signature_clusters_same_normalized_edit_without_dedup(
    tmp_path: Path,
) -> None:
    first = _state(
        tmp_path,
        "task_first",
        vul=[
            _vul_candidate(
                cve_id="CVE-2026-0401",
                logical_task_id="task_first",
                code="int first(void)\n{\n    int context = 1;\n    return Indices[i];\n}",
                fixed_code="int first(void)\n{\n    int context = 1;\n    return ActualFileIndex;\n}",
            )
        ],
    )
    second_candidate = _vul_candidate(
        cve_id="CVE-2026-0402",
        logical_task_id="task_second",
        code="int second(void)\n{\n\tint other = 9;\n\treturn   Indices[i];\n}",
        fixed_code="int second(void)\n{\n\tint other = 9;\n return ActualFileIndex;\n}",
    )
    second_candidate["association"]["repository"] = (
        "https://example.com/fork/project.git"
    )
    second = _state(tmp_path, "task_second", vul=[second_candidate])

    records, provenance, reviews, statistics = _dedup(
        [first, second], _config(tmp_path)
    )

    assert reviews == []
    assert len(records) == len(provenance) == 2
    assert len({item["content_key_sha256"] for item in provenance}) == 2
    assert len({item["edit_signature_sha256"] for item in provenance}) == 1
    assert len({item["repair_cluster_id"] for item in provenance}) == 1
    assert all(
        item["repair_cluster_id"]
        == f"repair_{item['edit_signature_sha256']}"
        for item in provenance
    )
    assert all(len(item["lineage_cluster_ids"]) == 1 for item in provenance)
    assert len({item["lineage_cluster_ids"][0] for item in provenance}) == 2
    assert statistics["repair_clusters"] == 1
    assert statistics["lineage_clusters"] == 2


def test_deduplicate_caps_nonvul_at_seven_per_cve(tmp_path: Path) -> None:
    retained_vul = _vul_candidate(
        cve_id="CVE-2026-0100",
        logical_task_id="task_pool",
        code="int changed(void) { return 0; }",
        fixed_code="int changed(void) { return 1; }",
    )
    candidates = [
        _nonvul_candidate(
            cve_id="CVE-2026-0100",
            logical_task_id="task_pool",
            code=f"int safe_{index}(void) {{ return {index}; }}",
        )
        for index in range(9)
    ]
    state = _state(tmp_path, "task_pool", vul=[retained_vul], nonvul=candidates)

    records, provenance, reviews, statistics = _dedup(
        [state], _config(tmp_path)
    )

    assert reviews == []
    assert len(records) == len(provenance) == 8
    selected = [record for record in records if not record["label"]]
    assert len(selected) == 7
    assert len({record["code"] for record in selected}) == 7
    assert statistics["nonvul_per_cve_before_global_dedup"] == {7: 1}
    assert statistics["nonvul_candidates"] == 7


def test_deduplicate_excludes_nonvul_without_retained_same_file_vul(
    tmp_path: Path,
) -> None:
    state = _state(
        tmp_path,
        "task_unpaired_nonvul",
        nonvul=[
            _nonvul_candidate(
                cve_id="CVE-2026-0101",
                logical_task_id="task_unpaired_nonvul",
                code="int unrelated(void) { return 0; }",
            )
        ],
    )

    records, provenance, reviews, statistics = _dedup(
        [state], _config(tmp_path)
    )

    assert records == provenance == []
    assert [review["code"] for review in reviews] == [
        "no_retained_vul_same_file_nonvul_excluded"
    ]
    assert reviews[0]["review"] is False
    assert reviews[0]["context"] == {
        "policy": "retained_vul_same_file_nonvul_v1",
        "candidate_count": 1,
    }
    assert statistics["no_retained_vul_same_file_nonvul_removed"] == 1
    assert statistics["nonvul_candidates"] == 0


def test_deduplicate_globally_merges_same_nonvul_code_and_provenance(
    tmp_path: Path,
) -> None:
    code = "int shared_safe(void) { return 0; }"
    states = [
        _state(
            tmp_path,
            f"task_{index}",
            vul=[
                _vul_candidate(
                    cve_id=f"CVE-2026-000{index}",
                    logical_task_id=f"task_{index}",
                    code=f"int changed_{index}(void) {{ return 0; }}",
                    fixed_code=f"int changed_{index}(void) {{ return 1; }}",
                )
            ],
            nonvul=[
                _nonvul_candidate(
                    cve_id=f"CVE-2026-000{index}",
                    logical_task_id=f"task_{index}",
                    code=code,
                )
            ],
        )
        for index in (1, 2)
    ]

    records, provenance, reviews, statistics = _dedup(
        states, _config(tmp_path)
    )

    assert reviews == []
    assert len(records) == len(provenance) == 3
    nonvul_record = next(record for record in records if not record["label"])
    nonvul_provenance = next(
        item for item in provenance if item["candidate_kind"] == "nonvul"
    )
    assert nonvul_record["code"] == code
    assert [
        item["cve_id"] for item in nonvul_provenance["associations"]
    ] == ["CVE-2026-0001", "CVE-2026-0002"]
    assert statistics["raw_nonvul_file_pool_candidates"] == 2
    assert statistics["nonvul_candidates"] == 1


def test_deduplicate_removes_nonvul_equal_to_vul_before_or_fixed_code(
    tmp_path: Path,
) -> None:
    vulnerable = "int target(void) { return 0; }"
    fixed = "int target(void) { return 1; }"
    safe = "int independent(void) { return 2; }"
    state = _state(
        tmp_path,
        "task_cross_label",
        vul=[
            _vul_candidate(
                cve_id="CVE-2026-0200",
                logical_task_id="task_cross_label",
                code=vulnerable,
                fixed_code=fixed,
            )
        ],
        nonvul=[
            _nonvul_candidate(
                cve_id="CVE-2026-0200",
                logical_task_id="task_cross_label",
                code=code,
            )
            for code in (vulnerable, fixed, safe)
        ],
    )

    records, _, reviews, statistics = _dedup([state], _config(tmp_path))

    assert reviews == []
    assert {record["code"] for record in records if not record["label"]} == {safe}
    assert statistics["cross_label_nonvul_removed"] == 2


def test_deduplicate_refills_nonvul_after_cross_label_filter(tmp_path: Path) -> None:
    cve_id = "CVE-2026-0250"
    codes = [f"int safe_{index}(void) {{ return {index}; }}" for index in range(9)]
    ranked = sorted(
        codes,
        key=lambda code: hashlib.sha256(f"{cve_id}\0{code}".encode()).hexdigest(),
    )
    filtered = ranked[0]
    state = _state(
        tmp_path,
        "task_refill",
        vul=[
            _vul_candidate(
                cve_id=cve_id,
                logical_task_id="task_refill",
                code=filtered,
                fixed_code="int fixed_target(void) { return 99; }",
            )
        ],
        nonvul=[
            _nonvul_candidate(
                cve_id=cve_id,
                logical_task_id="task_refill",
                code=code,
            )
            for code in codes
        ],
    )

    records, _, reviews, statistics = _dedup([state], _config(tmp_path))

    selected = [record["code"] for record in records if not record["label"]]
    assert reviews == []
    assert len(selected) == 7
    assert filtered not in selected
    assert statistics["cross_label_nonvul_removed"] == 1
    assert statistics["nonvul_per_cve_before_global_dedup"] == {7: 1}


def test_deduplicate_excludes_cross_file_direct_caller_and_refills(
    tmp_path: Path,
) -> None:
    cve_id = "CVE-2026-0260"
    repository = "https://example.com/owner/project.git"
    fix_commit = "f" * 40
    codes = [f"int safe_{index}(void) {{ return {index}; }}" for index in range(9)]
    ranked = sorted(
        codes,
        key=lambda code: hashlib.sha256(f"{cve_id}\0{code}".encode()).hexdigest(),
    )
    caller_code = ranked[0]
    vul = _vul_candidate(
        cve_id=cve_id,
        logical_task_id="task_changed_file",
        code="int read_item(void) { return 0; }",
        fixed_code="int read_item(void) { return 1; }",
        symbol="Parser::read_item",
    )
    vul["association"].update(
        {"repository": repository, "fix_commit": fix_commit}
    )
    same_file_vul = _vul_candidate(
        cve_id=cve_id,
        logical_task_id="task_caller_file",
        code="int local_changed(void) { return 0; }",
        fixed_code="int local_changed(void) { return 1; }",
        symbol="local_changed",
    )
    same_file_vul["association"].update(
        {"repository": repository, "fix_commit": fix_commit}
    )
    nonvul = [
        _nonvul_candidate(
            cve_id=cve_id,
            logical_task_id="task_caller_file",
            code=code,
            direct_call_spellings=["read_item"] if code == caller_code else [],
        )
        for code in codes
    ]
    for candidate in nonvul:
        candidate["association"].update(
            {"repository": repository, "fix_commit": fix_commit}
        )

    records, _, reviews, statistics = _dedup(
        [
            _state(tmp_path, "task_changed_file", vul=[vul]),
            _state(
                tmp_path,
                "task_caller_file",
                vul=[same_file_vul],
                nonvul=nonvul,
            ),
        ],
        _config(tmp_path),
    )

    selected = [record["code"] for record in records if not record["label"]]
    assert len(selected) == 7
    assert caller_code not in selected
    assert statistics["changed_symbol_direct_caller_nonvul_removed"] == 1
    exclusion = next(
        review
        for review in reviews
        if review["code"] == "changed_symbol_direct_caller_nonvul_excluded"
    )
    assert exclusion["review"] is False
    assert exclusion["context"]["caller_symbol"] == "nonvul_task_caller_file"
    assert exclusion["context"]["call_spelling"] == "read_item"
    assert exclusion["context"]["matched_changed_symbol"] == "Parser::read_item"
    assert exclusion["context"]["match_kind"] == "unique_basename"
    assert statistics["nonvul_per_cve_before_global_dedup"] == {7: 1}


def test_deduplicate_conservatively_excludes_ambiguous_and_qualified_callers(
    tmp_path: Path,
) -> None:
    cve_id = "CVE-2026-0261"
    repository = "https://example.com/owner/project.git"
    fix_commit = "e" * 40
    vul = [
        _vul_candidate(
            cve_id=cve_id,
            logical_task_id="task_changed",
            code=f"int before_{index}(void) {{ return 0; }}",
            fixed_code=f"int after_{index}(void) {{ return 1; }}",
            symbol=symbol,
        )
        for index, symbol in enumerate(
            ("company::alpha::read_item", "company::beta::read_item")
        )
    ]
    for group_index, candidate in enumerate(vul):
        candidate["association"].update(
            {
                "repository": repository,
                "fix_commit": fix_commit,
                "group_index": group_index,
                "selected_block_ids": [f"block:task_changed:{group_index}"],
            }
        )
    same_file_vul = _vul_candidate(
        cve_id=cve_id,
        logical_task_id="task_callers",
        code="int local_changed(void) { return 0; }",
        fixed_code="int local_changed(void) { return 1; }",
        symbol="local_changed",
    )
    same_file_vul["association"].update(
        {"repository": repository, "fix_commit": fix_commit}
    )
    nonvul = [
        _nonvul_candidate(
            cve_id=cve_id,
            logical_task_id="task_callers",
            code="int bare_caller(void) { return read_item(); }",
            direct_call_spellings=["read_item"],
        ),
        _nonvul_candidate(
            cve_id=cve_id,
            logical_task_id="task_callers",
            code="int qualified_caller(void) { return alpha::read_item(); }",
            direct_call_spellings=["alpha::read_item"],
        ),
    ]
    for candidate in nonvul:
        candidate["association"].update(
            {"repository": repository, "fix_commit": fix_commit}
        )

    records, _, reviews, statistics = _dedup(
        [
            _state(tmp_path, "task_changed", vul=vul),
            _state(
                tmp_path,
                "task_callers",
                vul=[same_file_vul],
                nonvul=nonvul,
            ),
        ],
        _config(tmp_path),
    )

    selected = {record["code"] for record in records if not record["label"]}
    assert selected == set()
    assert statistics["changed_symbol_direct_caller_nonvul_removed"] == 2
    exclusions = [
        review
        for review in reviews
        if review["code"] == "changed_symbol_direct_caller_nonvul_excluded"
    ]
    assert {review["context"]["match_kind"] for review in exclusions} == {
        "conservative_ambiguous_basename",
        "qualified_alias",
    }
    qualified = next(
        review
        for review in exclusions
        if review["context"]["match_kind"] == "qualified_alias"
    )
    assert qualified["context"]["matched_changed_symbol"] == (
        "company::alpha::read_item"
    )


def test_direct_caller_gate_uses_only_retained_vul_symbols(tmp_path: Path) -> None:
    cve_id = "CVE-2026-0262"
    repository = "https://example.com/owner/project.git"
    fix_commit = "d" * 40
    retained = _vul_candidate(
        cve_id=cve_id,
        logical_task_id="task_retained",
        code="one",
        fixed_code="two",
        symbol="alpha::read_item",
    )
    oversized = _vul_candidate(
        cve_id=cve_id,
        logical_task_id="task_oversized_symbol",
        code="one two three",
        fixed_code="four five six",
        symbol="beta::read_item",
    )
    caller = _nonvul_candidate(
        cve_id=cve_id,
        logical_task_id="task_retained",
        code="safe",
        direct_call_spellings=["read_item"],
    )
    for candidate in (retained, oversized, caller):
        candidate["association"].update(
            {"repository": repository, "fix_commit": fix_commit}
        )

    records, _, reviews, statistics = _dedup(
        [
            _state(
                tmp_path,
                "task_retained",
                vul=[retained],
                nonvul=[caller],
            ),
            _state(tmp_path, "task_oversized_symbol", vul=[oversized]),
        ],
        _config(tmp_path, max_src_tokens=3),
    )

    assert [record["code"] for record in records if record["label"]] == ["one"]
    assert not [record for record in records if not record["label"]]
    assert statistics["oversized_vul_removed"] == 1
    assert statistics["changed_symbol_direct_caller_nonvul_removed"] == 1
    exclusion = next(
        review
        for review in reviews
        if review["code"] == "changed_symbol_direct_caller_nonvul_excluded"
    )
    assert exclusion["context"]["scope_changed_symbols"] == [
        "alpha::read_item"
    ]
    assert exclusion["context"]["match_kind"] == "unique_basename"


def test_direct_caller_gate_conservatively_matches_qualified_basename(
    tmp_path: Path,
) -> None:
    cve_id = "CVE-2026-0263"
    repository = "https://example.com/owner/project.git"
    fix_commit = "c" * 40
    vul = _vul_candidate(
        cve_id=cve_id,
        logical_task_id="task_namespace_changed",
        code="before",
        fixed_code="after",
        symbol="read_item",
    )
    caller = _nonvul_candidate(
        cve_id=cve_id,
        logical_task_id="task_namespace_changed",
        code="safe",
        direct_call_spellings=["parser::read_item"],
    )
    for candidate in (vul, caller):
        candidate["association"].update(
            {"repository": repository, "fix_commit": fix_commit}
        )

    records, _, reviews, statistics = _dedup(
        [
            _state(
                tmp_path,
                "task_namespace_changed",
                vul=[vul],
                nonvul=[caller],
            ),
        ],
        _config(tmp_path),
    )

    assert not [record for record in records if not record["label"]]
    assert statistics["changed_symbol_direct_caller_nonvul_removed"] == 1
    exclusion = next(
        review
        for review in reviews
        if review["code"] == "changed_symbol_direct_caller_nonvul_excluded"
    )
    assert exclusion["context"]["match_kind"] == (
        "conservative_qualified_basename"
    )


def test_deduplicate_routes_oversized_vul_and_nonvul_to_review(
    tmp_path: Path,
) -> None:
    state = _state(
        tmp_path,
        "task_oversized",
        vul=[
            _vul_candidate(
                cve_id="CVE-2026-0300",
                logical_task_id="task_oversized",
                code="one two",
                fixed_code="three four",
            )
        ],
        nonvul=[
            _nonvul_candidate(
                cve_id="CVE-2026-0300",
                logical_task_id="task_oversized",
                code="five six seven eight",
            )
        ],
    )

    records, provenance, reviews, statistics = _dedup(
        [state], _config(tmp_path, max_src_tokens=3)
    )

    assert records == provenance == []
    assert [review["code"] for review in reviews] == [
        "context_too_large",
        "no_retained_vul_same_file_nonvul_excluded",
    ]
    assert reviews[0]["context"]["candidate_kind"] == "vul"
    assert reviews[0]["review"] is True
    assert reviews[1]["review"] is False
    assert reviews[1]["context"]["candidate_count"] == 1
    assert statistics["oversized_nonvul_removed"] == 0
    assert statistics["no_retained_vul_same_file_nonvul_removed"] == 1
    assert statistics["review_items"] == 2


def _record(*, label: bool) -> dict[str, Any]:
    return {
        "id": 0,
        "source_id": "fresh_cve_candidate",
        "split": "all",
        "project": "owner/project",
        "cwe_id": ["CWE-20"] if label else [],
        "code": "int example(void)\n{ return 0; }",
        "fixed_code": "int example(void)\n{ return 1; }" if label else "",
        "lines": [2] if label else [],
        "description": "Official CVE description" if label else "",
        "label": label,
    }


def test_validate_record_accepts_both_route_contracts() -> None:
    _validate_record(_record(label=True), 0)
    _validate_record(_record(label=False), 0)


def test_validate_record_requires_a_real_boolean_label() -> None:
    record = _record(label=True)
    record["label"] = 1

    with pytest.raises(ValueError, match="label must be boolean"):
        _validate_record(record, 0)


@pytest.mark.parametrize(
    "label,field,value,error",
    [
        (True, "fixed_code", "", "Vul candidate fields"),
        (True, "description", "", "Vul candidate fields"),
        (False, "cwe_id", ["CWE-20"], "code-only"),
        (False, "fixed_code", "unexpected", "code-only"),
    ],
)
def test_validate_record_enforces_label_specific_invariants(
    label: bool,
    field: str,
    value: Any,
    error: str,
) -> None:
    record = _record(label=label)
    record[field] = value

    with pytest.raises(ValueError, match=error):
        _validate_record(record, 0)


def test_validate_record_rejects_line_outside_rendered_code() -> None:
    record = _record(label=True)
    record["lines"] = [3]

    with pytest.raises(ValueError, match="outside rendered code"):
        _validate_record(record, 0)
