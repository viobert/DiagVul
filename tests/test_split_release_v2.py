from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from datasets import Dataset, DatasetDict, load_from_disk
import pyarrow as pa
import pyarrow.parquet as pq

import diagvul.split.release_v2 as release_v2
from diagvul.cli import build_parser
from diagvul.split.pipeline import ConstraintEdge
from diagvul.split.release_v2 import build_release_v2_dq_pairs_filtered


SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
SHA_D = "d" * 64


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _id_hash(ids: set[int]) -> str:
    return hashlib.sha256("\n".join(map(str, sorted(ids))).encode()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


class SyntheticRelease:
    def __init__(self, root: Path, *, valid_label_mismatch: bool = False) -> None:
        self.root = root
        self.input_path = root / "release_v1"
        self.output_path = root / "release_v2"
        self.audit_root = root / "audit"
        self.audit_root.mkdir()
        self.secvuleval_raw = root / "SecVulEval"
        self.secvuleval_raw.mkdir()
        self.crossvul_raw = root / "CrossVul"
        cross_pair = self.crossvul_raw / "project" / "c"
        cross_pair.mkdir(parents=True)
        (cross_pair / "bad_unit.c").write_text("bad", encoding="utf-8")
        (cross_pair / "good_unit.c").write_text("good", encoding="utf-8")
        self.lineage_path = root / "type2_consistent" / "lineage.jsonl"
        self.lineage_path.parent.mkdir()
        _write_jsonl(
            self.lineage_path,
            [
                {
                    "source_id": "SecVulEval/synthetic.parquet#20",
                    "kept_source_id": "SVEN/current-vul-7",
                },
                {
                    "source_id": "SecVulEval/synthetic.parquet#21",
                    "kept_source_id": "SVEN/current-nonvul-9",
                },
            ],
        )
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {
                        "idx": 10,
                        "commit_id": "c1",
                        "is_vulnerable": True,
                        "fixed_func_idx": 11,
                        "func_name": "f1",
                    },
                    {
                        "idx": 11,
                        "commit_id": "c1",
                        "is_vulnerable": False,
                        "fixed_func_idx": None,
                        "func_name": "f1",
                    },
                    {
                        "idx": 20,
                        "commit_id": "c2",
                        "is_vulnerable": True,
                        "fixed_func_idx": 21,
                        "func_name": "f2",
                    },
                    {
                        "idx": 21,
                        "commit_id": "c2",
                        "is_vulnerable": False,
                        "fixed_func_idx": None,
                        "func_name": "f2",
                    },
                    {
                        "idx": 30,
                        "commit_id": "c3",
                        "is_vulnerable": True,
                        "fixed_func_idx": 31,
                        "func_name": "f3",
                    },
                    {
                        "idx": 31,
                        "commit_id": "c3",
                        "is_vulnerable": False,
                        "fixed_func_idx": None,
                        "func_name": "f3",
                    },
                ]
            ),
            self.secvuleval_raw / "synthetic.parquet",
        )
        DatasetDict(
            {
                "train": Dataset.from_dict(
                    {
                        "id": [1, 2, 3, 11],
                        "source_id": [
                            "SecVulEval/synthetic.parquet#10",
                            "SecVulEval/synthetic.parquet#30",
                            "SecVulEval/synthetic.parquet#11",
                            "SecVulEval/synthetic.parquet#31",
                        ],
                        "split": ["train"] * 4,
                        "label": [True, True, False, False],
                        "code": ["v1", "v2", "safe1", "safe2"],
                        "fixed_code": ["safe1", "safe2", "", ""],
                        "payload": ["drop-d", "keep-a", "paired-drop", "non-dq-pair-keep"],
                    }
                ),
                "valid": Dataset.from_dict(
                    {
                        "id": [4, 5, 6],
                        "source_id": ["S/4", "S/5", "S/6"],
                        "split": ["valid"] * 3,
                        "label": [False, True, False],
                        "code": ["n4", "v5", "fixed-only-safe"],
                        "fixed_code": ["", "fixed-only-safe", ""],
                        "payload": ["drop-q", "keep-b", "untouched"],
                    }
                ),
                "test": Dataset.from_dict(
                    {
                        "id": [7, 8, 9, 10],
                        "source_id": [
                            "SVEN/current-vul-7",
                            "CrossVul/project/c/bad_unit.c",
                            "SVEN/current-nonvul-9",
                            "CrossVul/project/c/good_unit.c",
                        ],
                        "split": ["test"] * 4,
                        "label": [True, True, False, False],
                        "code": ["v7", "v8", "safe7", "fixed-only-safe"],
                        "fixed_code": ["fixed-only-safe", "cross-safe", "", ""],
                        "payload": [
                            "drop-terminal-q",
                            "keep-c",
                            "paired-lineage-drop",
                            "non-dq-pair-keep",
                        ],
                    }
                ),
            }
        ).save_to_disk(str(self.input_path))
        _write_json(
            self.input_path / "summary.json",
            {
                "inputs": {
                    "secvuleval_raw_metadata": str(self.secvuleval_raw),
                    "crossvul_raw_data": str(self.crossvul_raw),
                    "dedup_lineage": [str(self.lineage_path)],
                },
                "policy": {
                    "whole_commit_atomic": False,
                    "atomic_constraints": {
                        "secvuleval_fixed_pair": "explicit",
                        "crossvul_bad_good_pair": "explicit",
                        "pair_lineage_leakage": "resolved",
                    },
                },
            },
        )
        pair_records = [
            {
                "pair_type": "secvuleval_fixed_pair",
                "raw_vul_source_id": "SecVulEval/synthetic.parquet#10",
                "raw_nonvul_source_id": "SecVulEval/synthetic.parquet#11",
                "resolved_vul_id": 1,
                "resolved_nonvul_id": 3,
            },
            {
                "pair_type": "secvuleval_fixed_pair",
                "raw_vul_source_id": "SecVulEval/synthetic.parquet#20",
                "raw_nonvul_source_id": "SecVulEval/synthetic.parquet#21",
                "resolved_vul_id": 7,
                "resolved_nonvul_id": 9,
            },
        ]
        self.contract = {
            "secvuleval_raw_path": self.secvuleval_raw,
            "crossvul_raw_path": self.crossvul_raw,
            "lineage_paths": [self.lineage_path],
            "expected_input_dataset_sha256": release_v2._tree_fingerprint(
                self.input_path
            )["sha256"],
            "expected_audit_dq_count": 3,
            "expected_audit_dq_ids_sha256": _id_hash({1, 4, 7}),
            "expected_paired_nonvul_count": 2,
            "expected_paired_nonvul_ids_sha256": _id_hash({3, 9}),
            "expected_triggered_pair_record_count": 2,
            "expected_triggered_pair_records_sha256": release_v2._pair_record_digest(pair_records),
            "expected_final_deleted_count": 5,
            "expected_final_deleted_ids_sha256": _id_hash({1, 3, 4, 7, 9}),
        }

        rows = {
            "test": [
                {
                    "id": 7,
                    "revealed_label": True,
                    "release_disposition": "Q",
                    "terminal_quarantine": True,
                    "quality_metric_eligible": False,
                },
                {"id": 8, "revealed_label": True, "release_disposition": "C"},
                {"id": 9, "revealed_label": False, "release_disposition": "A"},
            ],
            "valid": [
                {
                    "id": 4,
                    "revealed_label": valid_label_mismatch,
                    "release_disposition": "Q",
                },
                {"id": 5, "revealed_label": True, "release_disposition": "B"},
            ],
            "train": [
                {"id": 1, "split": "train", "release_disposition": "D"},
                {"id": 2, "split": "train", "release_disposition": "A"},
            ],
        }
        transaction_id = "synthetic-transaction"
        manual_integrity = {"authorship": "manual"}
        raw_train_preflight = {"synthetic": True}
        output_entries: dict[str, dict[str, str]] = {}
        for split in ("test", "valid", "train"):
            directory = self.audit_root / split
            directory.mkdir()
            if split in {"test", "valid"}:
                result_name = "current_adjudicated_results.jsonl"
                artifact_names = {
                    result_name,
                    "targeted_snippet_reaudit_results.jsonl",
                    "current_sample_index.jsonl",
                    "current_audit_summary.json",
                }
            else:
                result_name = "final_adjudicated_results.jsonl"
                artifact_names = {
                    result_name,
                    "usable_candidates.jsonl",
                    "sample_index.jsonl",
                    "audit_summary.json",
                }
            for name in artifact_names:
                path = directory / name
                if name == result_name:
                    _write_jsonl(path, rows[split])
                elif name.endswith(".jsonl"):
                    _write_jsonl(path, [])
                else:
                    _write_json(path, {})

            terminal_ids = {
                row["id"] for row in rows[split] if row.get("terminal_quarantine")
            }
            common = {
                "schema_version": "diagvul.manual_audit.release_manifest.v2",
                "split": split,
                "terminal_quarantine": {
                    "count": len(terminal_ids),
                    "ids_sha256_sorted": _id_hash(terminal_ids),
                    "terminal_cutoff_policy_sha256": SHA_D,
                    "release_disposition": "Q",
                    "quality_metric_eligible": False,
                },
                "publish_transaction_id": transaction_id,
                "adjudication_manifest_sha256": SHA_A,
                "campaign_input_seal_sha256": SHA_B,
                "terminal_cutoff_policy_sha256": SHA_D,
                "terminal_route_claim_sha256": SHA_C,
                "manual_review_integrity": manual_integrity,
                "artifact_sha256": {
                    name: _sha256(directory / name) for name in artifact_names
                },
            }
            ids = {row["id"] for row in rows[split]}
            if split in {"test", "valid"}:
                q_ids = {
                    row["id"]
                    for row in rows[split]
                    if row["release_disposition"] == "Q"
                }
                retained_ids = ids - q_ids
                release = {
                    **common,
                    "current_view": "synthetic",
                    "current_count": len(rows[split]),
                    "current_ids_sha256_sorted": _id_hash(ids),
                    "target_count": 0,
                    "target_ids_sha256_sorted": _id_hash(set()),
                    "v2_inherited_count": len(rows[split]),
                    "v2_inherited_ids_sha256_sorted": _id_hash(ids),
                    "release_partitions": {
                        "retained": {
                            "count": len(retained_ids),
                            "ids_sha256_sorted": _id_hash(retained_ids),
                        },
                        "deleted": {
                            "count": 0,
                            "ids_sha256_sorted": _id_hash(set()),
                        },
                        "quarantined": {
                            "count": len(q_ids),
                            "ids_sha256_sorted": _id_hash(q_ids),
                        },
                    },
                }
            else:
                release = {
                    **common,
                    "sample_count": len(rows[split]),
                    "usable_candidate_count": 1,
                    "sample_ids_sha256_sorted": _id_hash(ids),
                    "raw_train_preflight": raw_train_preflight,
                }
            release_path = directory / "release_manifest.json"
            _write_json(release_path, release)
            output_entries[split] = {
                "directory": str(directory),
                "release_manifest_sha256": _sha256(release_path),
            }

        terminal_ids = {7}
        self.completion_path = self.audit_root / "completion.json"
        _write_json(
            self.completion_path,
            {
                "schema_version": "diagvul.manual_audit.snippet_v3.publish_completion.v2",
                "status": "complete",
                "publish_transaction_id": transaction_id,
                "adjudication_manifest_sha256": SHA_A,
                "campaign_input_seal_sha256": SHA_B,
                "terminal_route_claim_sha256": SHA_C,
                "outputs": output_entries,
                "raw_train_preflight": raw_train_preflight,
                "terminal_quarantine": {
                    "count": len(terminal_ids),
                    "ids_sha256_sorted": _id_hash(terminal_ids),
                    "terminal_cutoff_policy_sha256": SHA_D,
                    "status": "cutoff_with_quarantine",
                },
                "publication_rule": "synthetic",
            },
        )


class ReleaseV2DqPairFilterTests(unittest.TestCase):
    def test_only_dq_and_strict_paired_nonvul_are_deleted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = SyntheticRelease(Path(temporary))
            summary = build_release_v2_dq_pairs_filtered(
                input_path=fixture.input_path,
                output_path=fixture.output_path,
                audit_completion_manifest_path=fixture.completion_path,
                **fixture.contract,
                max_shard_size="1MB",
            )

            output = load_from_disk(str(fixture.output_path))
            self.assertEqual(output["train"]["id"], [2, 11])
            self.assertEqual(output["valid"]["id"], [5, 6])
            self.assertEqual(output["test"]["id"], [8, 10])
            self.assertEqual(output["train"]["payload"], ["keep-a", "non-dq-pair-keep"])
            self.assertEqual(output["valid"]["payload"], ["keep-b", "untouched"])
            self.assertEqual(output["test"]["payload"], ["keep-c", "non-dq-pair-keep"])
            self.assertEqual(summary["changes"]["rows"], 5)
            self.assertEqual(
                summary["changes"]["release_disposition"], {"D": 1, "Q": 2}
            )
            self.assertEqual(
                summary["changes"]["removal_reason"],
                {"dq_decision": 3, "paired_commit_nonvul": 2},
            )
            ledger = [
                json.loads(line)
                for line in (fixture.output_path / "change_ledger.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual({row["id"] for row in ledger}, {1, 3, 4, 7, 9})
            paired = [row for row in ledger if row["removal_reason"] == "paired_commit_nonvul"]
            self.assertEqual({row["paired_vul_id"] for row in paired}, {1, 7})
            self.assertTrue(any(row["lineage_representative"] for row in paired))
            self.assertTrue((fixture.output_path / "release_manifest.json").is_file())
            manifest = json.loads(
                (fixture.output_path / "release_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                manifest["explicit_pair_evidence"]["triggered_pair_records"]["sha256"],
                fixture.contract["expected_triggered_pair_records_sha256"],
            )

    def test_strict_pair_boundary_rejects_cross_split_reverse_and_ambiguous_edges(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = SyntheticRelease(Path(temporary))
            dataset = load_from_disk(str(fixture.input_path))
            dq = {1: {"label": "vul"}}
            base = {
                "origin": "SecVulEval",
                "provenance_type": "secvuleval_fixed_pair",
                "raw_left_source_id": "SecVulEval/synthetic.parquet#10",
                "raw_right_source_id": "SecVulEval/synthetic.parquet#11",
                "resolved_left_source_id": "SecVulEval/synthetic.parquet#10",
                "resolved_right_source_id": "SecVulEval/synthetic.parquet#11",
            }
            same_label = ConstraintEdge(
                "same-label", "pair_lineage_leakage", 1, 2,
                lineage_representative=True,
                label_conflict=True,
                left_lineage_stages=("type2_consistent",),
                **base,
            )
            paired, records = release_v2._derive_paired_nonvul_rows(
                dataset=dataset, audit_dq_rows=dq, edges=[same_label]
            )
            self.assertEqual((paired, records), ({}, []))

            cross_split = ConstraintEdge(
                "cross-split", "secvuleval_fixed_pair", 1, 6, **base
            )
            with self.assertRaisesRegex(ValueError, "crosses release splits"):
                release_v2._derive_paired_nonvul_rows(
                    dataset=dataset, audit_dq_rows=dq, edges=[cross_split]
                )

            reversed_edge = ConstraintEdge(
                "reversed", "secvuleval_fixed_pair", 3, 2, **base
            )
            with self.assertRaisesRegex(ValueError, "reverses vul/non-vul roles"):
                release_v2._derive_paired_nonvul_rows(
                    dataset=dataset,
                    audit_dq_rows={3: {"label": "vul"}},
                    edges=[reversed_edge],
                )

            first = ConstraintEdge(
                "first", "secvuleval_fixed_pair", 1, 3, **base
            )
            second = ConstraintEdge(
                "second", "secvuleval_fixed_pair", 1, 11, **base
            )
            with self.assertRaisesRegex(ValueError, "ambiguous explicit counterparts"):
                release_v2._derive_paired_nonvul_rows(
                    dataset=dataset, audit_dq_rows=dq, edges=[first, second]
                )
            with self.assertRaisesRegex(ValueError, "Duplicate triggered explicit pair"):
                release_v2._derive_paired_nonvul_rows(
                    dataset=dataset, audit_dq_rows=dq, edges=[first, first]
                )

    def test_tampered_audit_artifact_is_rejected_without_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = SyntheticRelease(Path(temporary))
            result = fixture.audit_root / "test" / "current_adjudicated_results.jsonl"
            result.write_text(result.read_text(encoding="utf-8") + "{}\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
                build_release_v2_dq_pairs_filtered(
                    input_path=fixture.input_path,
                    output_path=fixture.output_path,
                    audit_completion_manifest_path=fixture.completion_path,
                    **fixture.contract,
                )
            self.assertFalse(fixture.output_path.exists())

    def test_pair_source_change_during_resolution_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = SyntheticRelease(Path(temporary))
            original = release_v2.load_explicit_pair_edges_for_release

            def mutate_after_resolution(*args, **kwargs):
                result = original(*args, **kwargs)
                target = fixture.crossvul_raw / "project" / "c" / "good_unit.c"
                target.write_text("changed", encoding="utf-8")
                return result

            with patch.object(
                release_v2,
                "load_explicit_pair_edges_for_release",
                side_effect=mutate_after_resolution,
            ), self.assertRaisesRegex(ValueError, "raw evidence changed"):
                build_release_v2_dq_pairs_filtered(
                    input_path=fixture.input_path,
                    output_path=fixture.output_path,
                    audit_completion_manifest_path=fixture.completion_path,
                    **fixture.contract,
                )
            self.assertFalse(fixture.output_path.exists())

    def test_final_audit_reanchor_change_is_rejected_before_install(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = SyntheticRelease(Path(temporary))
            original = release_v2._load_audit_publication
            calls = 0

            def change_final_snapshot(path: Path):
                nonlocal calls
                calls += 1
                publication = original(path)
                if calls == 3:
                    return replace(
                        publication,
                        publish_transaction_id="changed-at-commit-boundary",
                    )
                return publication

            with patch.object(
                release_v2,
                "_load_audit_publication",
                side_effect=change_final_snapshot,
            ), self.assertRaisesRegex(ValueError, "changed at commit boundary"):
                build_release_v2_dq_pairs_filtered(
                    input_path=fixture.input_path,
                    output_path=fixture.output_path,
                    audit_completion_manifest_path=fixture.completion_path,
                    **fixture.contract,
                )
            self.assertEqual(calls, 3)
            self.assertFalse(fixture.output_path.exists())

    def test_audit_label_identity_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = SyntheticRelease(Path(temporary), valid_label_mismatch=True)
            with self.assertRaisesRegex(ValueError, "Audit identity mismatch"):
                build_release_v2_dq_pairs_filtered(
                    input_path=fixture.input_path,
                    output_path=fixture.output_path,
                    audit_completion_manifest_path=fixture.completion_path,
                    **fixture.contract,
                )
            self.assertFalse(fixture.output_path.exists())

    def test_existing_output_is_never_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = SyntheticRelease(Path(temporary))
            fixture.output_path.mkdir()
            sentinel = fixture.output_path / "sentinel"
            sentinel.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                build_release_v2_dq_pairs_filtered(
                    input_path=fixture.input_path,
                    output_path=fixture.output_path,
                    audit_completion_manifest_path=fixture.completion_path,
                    **fixture.contract,
                )
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_concurrent_empty_target_wins_without_being_clobbered(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = SyntheticRelease(Path(temporary))
            original = release_v2._atomic_rename_no_replace

            def create_racing_target(source: Path, destination: Path) -> None:
                destination.mkdir()
                (destination / "racing-owner").write_text("keep", encoding="utf-8")
                original(source, destination)

            with patch.object(
                release_v2,
                "_atomic_rename_no_replace",
                side_effect=create_racing_target,
            ), self.assertRaises(FileExistsError):
                build_release_v2_dq_pairs_filtered(
                    input_path=fixture.input_path,
                    output_path=fixture.output_path,
                    audit_completion_manifest_path=fixture.completion_path,
                    **fixture.contract,
                )
            self.assertEqual(
                (fixture.output_path / "racing-owner").read_text(encoding="utf-8"),
                "keep",
            )
            self.assertEqual(
                {path.name for path in fixture.output_path.iterdir()}, {"racing-owner"}
            )

    def test_manifest_tamper_at_install_is_detected_and_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = SyntheticRelease(Path(temporary))
            original = release_v2._atomic_rename_no_replace
            first_call = True

            def tamper_before_install(source: Path, destination: Path) -> None:
                nonlocal first_call
                if first_call:
                    first_call = False
                    manifest = source / "release_manifest.json"
                    manifest.write_bytes(manifest.read_bytes() + b" ")
                original(source, destination)

            with patch.object(
                release_v2,
                "_atomic_rename_no_replace",
                side_effect=tamper_before_install,
            ), self.assertRaisesRegex(ValueError, "manifest differs"):
                build_release_v2_dq_pairs_filtered(
                    input_path=fixture.input_path,
                    output_path=fixture.output_path,
                    audit_completion_manifest_path=fixture.completion_path,
                    **fixture.contract,
                )
            self.assertTrue(fixture.output_path.is_dir())
            self.assertTrue(
                (fixture.output_path / "release_manifest.json").read_bytes().endswith(b" ")
            )

    def test_foreign_replacement_after_install_is_never_moved_or_deleted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = SyntheticRelease(Path(temporary))
            original = release_v2._atomic_rename_no_replace
            displaced = fixture.root / "displaced-release-bundle"

            def replace_public_path(source: Path, destination: Path) -> None:
                original(source, destination)
                os.rename(destination, displaced)
                destination.mkdir()
                (destination / "foreign-sentinel").write_text(
                    "foreign-owner", encoding="utf-8"
                )

            with patch.object(
                release_v2,
                "_atomic_rename_no_replace",
                side_effect=replace_public_path,
            ), self.assertRaisesRegex(ValueError, "release_v2 manifest"):
                build_release_v2_dq_pairs_filtered(
                    input_path=fixture.input_path,
                    output_path=fixture.output_path,
                    audit_completion_manifest_path=fixture.completion_path,
                    **fixture.contract,
                )
            self.assertEqual(
                (fixture.output_path / "foreign-sentinel").read_text(encoding="utf-8"),
                "foreign-owner",
            )
            self.assertTrue(displaced.is_dir())

    def test_audit_snapshot_replacement_is_caught_by_reanchor(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = SyntheticRelease(Path(temporary))
            original = release_v2._read_regular_snapshot
            changed = False

            def replace_after_snapshot(path: Path, label: str):
                nonlocal changed
                snapshot = original(path, label)
                if (
                    not changed
                    and path.name == "current_adjudicated_results.jsonl"
                    and path.parent.name == "test"
                ):
                    changed = True
                    path.write_bytes(path.read_bytes() + b"{}\n")
                return snapshot

            with patch.object(
                release_v2,
                "_read_regular_snapshot",
                side_effect=replace_after_snapshot,
            ), self.assertRaisesRegex(ValueError, "changed after its validated snapshot"):
                build_release_v2_dq_pairs_filtered(
                    input_path=fixture.input_path,
                    output_path=fixture.output_path,
                    audit_completion_manifest_path=fixture.completion_path,
                    **fixture.contract,
                )
            self.assertFalse(fixture.output_path.exists())

    def test_source_swap_restore_with_changed_payload_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = SyntheticRelease(Path(temporary))
            original_dataset = load_from_disk(str(fixture.input_path))
            changed_train = original_dataset["train"].to_dict()
            changed_train["payload"][1] = "foreign-retained-payload"
            malicious_path = fixture.root / "malicious-release-v1"
            DatasetDict(
                {
                    "train": Dataset.from_dict(
                        changed_train, features=original_dataset["train"].features
                    ),
                    "valid": original_dataset["valid"],
                    "test": original_dataset["test"],
                }
            ).save_to_disk(str(malicious_path))
            original_loader = release_v2._load_input_dataset
            original_parked = fixture.root / "original-release-v1"
            malicious_parked = fixture.root / "parked-malicious-release-v1"
            swapped = False

            def load_from_swapped_path(path: Path):
                nonlocal swapped
                if swapped:
                    return original_loader(path)
                swapped = True
                os.rename(path, original_parked)
                os.rename(malicious_path, path)
                loaded = original_loader(path)
                os.rename(path, malicious_parked)
                os.rename(original_parked, path)
                return loaded

            with patch.object(
                release_v2,
                "_load_input_dataset",
                side_effect=load_from_swapped_path,
            ), self.assertRaisesRegex(ValueError, "retained row changed"):
                build_release_v2_dq_pairs_filtered(
                    input_path=fixture.input_path,
                    output_path=fixture.output_path,
                    audit_completion_manifest_path=fixture.completion_path,
                    **fixture.contract,
                )
            self.assertFalse(fixture.output_path.exists())
            self.assertTrue(fixture.input_path.is_dir())

    def test_wrong_frozen_contract_is_rejected_without_output(self) -> None:
        cases = (
            (
                "input_sha",
                {"expected_input_dataset_sha256": "0" * 64},
                "fingerprint differs",
            ),
            (
                "audit_dq_count",
                {"expected_audit_dq_count": 4},
                "do not close",
            ),
            (
                "paired_ids_sha",
                {"expected_paired_nonvul_ids_sha256": "0" * 64},
                "differs from the frozen contract",
            ),
            (
                "pair_records_sha",
                {"expected_triggered_pair_records_sha256": "0" * 64},
                "differs from the frozen contract",
            ),
            (
                "union_ids_sha",
                {"expected_final_deleted_ids_sha256": "0" * 64},
                "union differs",
            ),
        )
        for name, override, error in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                fixture = SyntheticRelease(Path(temporary))
                contract = {**fixture.contract, **override}
                with self.assertRaisesRegex(ValueError, error):
                    build_release_v2_dq_pairs_filtered(
                        input_path=fixture.input_path,
                        output_path=fixture.output_path,
                        audit_completion_manifest_path=fixture.completion_path,
                        **contract,
                    )
                self.assertFalse(fixture.output_path.exists())

    def test_cli_exposes_explicit_non_resplit_command(self) -> None:
        args = build_parser().parse_args(
            [
                "split-release-v2-filter-dq-pairs",
                "--input",
                "release_v1",
                "--output",
                "release_v2",
                "--audit-completion-manifest",
                "audit.json",
                "--secvuleval-raw",
                "sec",
                "--crossvul-raw",
                "cross",
                "--dedup-lineage",
                "lineage.jsonl",
                "--expected-input-dataset-sha256",
                SHA_A,
                "--expected-audit-dq-count",
                "3",
                "--expected-audit-dq-ids-sha256",
                SHA_B,
                "--expected-paired-nonvul-count",
                "2",
                "--expected-paired-nonvul-ids-sha256",
                SHA_C,
                "--expected-triggered-pair-record-count",
                "2",
                "--expected-triggered-pair-records-sha256",
                SHA_D,
                "--expected-final-deleted-count",
                "5",
                "--expected-final-deleted-ids-sha256",
                SHA_A,
            ]
        )
        self.assertEqual(args.command, "split-release-v2-filter-dq-pairs")
        self.assertEqual(args.expected_audit_dq_count, 3)
        self.assertEqual(args.max_shard_size, "128MB")


if __name__ == "__main__":
    unittest.main()
