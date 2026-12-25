from __future__ import annotations

import copy
import unittest
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from datasets import Dataset, DatasetDict, Features, Value
import pyarrow.parquet as pq
from diagvul.annotate import publication

from diagvul.annotate.publication import COLUMNS, TokenLineMap, public_features, remap_issue, remap_prose, validate_row


class PublicationTests(unittest.TestCase):
    def test_token_mapping_preserves_code_and_rejects_drift(self):
        mapper = TokenLineMap('int f() {\n /* caller contract */\n return 1;\n}', 'int f() { return 1; }')
        self.assertEqual(mapper.required(3), [1])
        self.assertEqual(remap_prose('Evidence is on lines 2-3.', mapper), 'Evidence is on line 1.')
        with self.assertRaisesRegex(ValueError, 'removed comment'):
            mapper.required(2)
        with self.assertRaisesRegex(ValueError, 'Unmappable text'):
            remap_prose('Line 2 documents the caller contract.', mapper)
        with self.assertRaisesRegex(ValueError, 'token drift'):
            TokenLineMap('return 1;', 'return 2;')

    def test_merge_keeps_distinct_roles_and_all_reasons(self):
        item = {
            'primary_lines': [3], 'supporting_lines': [2, 4],
            'line_localization': [
                {'line': 2, 'role': 'context', 'reason': 'condition'},
                {'line': 3, 'role': 'root_cause', 'reason': 'unchecked access'},
                {'line': 4, 'role': 'context', 'reason': 'caller state'},
            ],
        }
        mapped = remap_issue(item, lambda n: [1], prose=False)
        self.assertEqual(mapped['primary_lines'], [1])
        self.assertEqual(mapped['line_localization'], [
            {'line': 1, 'role': 'context', 'reason': 'condition | caller state'},
            {'line': 1, 'role': 'root_cause', 'reason': 'unchecked access'},
        ])
        self.assertEqual(item['primary_lines'], [3])

    def test_public_schema_and_evidence_validation(self):
        row = {
            'id': 1, 'project': None, 'code': 'if (n < capacity)\n\n  copy(n);',
            'label': False, 'info_vul': [],
            'info_nonvul': [{
                'operation_lines': [3], 'protection_lines': [1],
                'risk_surface': 'memory_bounds', 'danger_point': 'Copying n bytes.',
                'safety_basis': 'The capacity guard precedes the copy.',
                'reason_summary': 'The supplied length is bounded.',
            }],
        }
        self.assertEqual(list(public_features()), COLUMNS)
        self.assertNotIn('source_id', public_features())
        self.assertNotIn('fixed_code', public_features())
        validate_row(row, 1, private_markers=["private-workspace"])
        for bad_line, message in [(2, 'Blank'), (4, 'Out-of-bounds')]:
            bad = copy.deepcopy(row)
            bad['info_nonvul'][0]['protection_lines'] = [bad_line]
            with self.assertRaisesRegex(ValueError, message):
                validate_row(bad, 1, private_markers=["private-workspace"])
        with self.assertRaisesRegex(ValueError, 'Nonsequential'):
            validate_row(row, 2, private_markers=["private-workspace"])


def _issue(line):
    return {
        "issue_id": "ISSUE-1", "primary_lines": [line], "supporting_lines": [],
        "cwe_id": ["CWE-787"], "cwe_evidence_summary": f"Line {line} writes beyond the bound.",
        "cwe_rejected_alternatives": [],
        "line_localization": [{"line": line, "role": "root_cause", "reason": f"Line {line} performs the write."}],
        "reason_summary": f"Line {line} has no bounds guard.", "fix_reason_summary": "Check the bound.",
        "keywords": ["bounds", "write", "unchecked index"],
    }


def _safe(line):
    return {"operation_lines": [line], "protection_lines": [line], "risk_surface": "memory_bounds",
            "danger_point": f"Line {line} copies data.", "safety_basis": f"Line {line} checks capacity.",
            "reason_summary": "The operation is guarded."}


class PublicationEndToEndTests(unittest.TestCase):
    """Small synthetic inputs exercise the real Arrow -> Parquet publication path."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.args = SimpleNamespace(**{key: self.root / name for key, name in {
            "mainline": "main", "fresh": "fresh", "fresh_source": "fresh-source",
            "contract": "private-contract.json", "readme": "public-readme.md",
            "output": "public", "audit": "private-audit"}.items()})
        self.features = Features({**dict(public_features()), "source_id": Value("string"),
                                  "fixed_code": Value("string"), "split": Value("string")})
        self.main_rows = {}
        for index, split in enumerate(("train", "valid", "test"), 10):
            vul = split == "test"
            row = self.row(index, f"int function_{split}() {{ return {index}; }}", vul)
            row["split"] = split
            if split == "valid":
                row["project"] = ""
            self.main_rows[split] = [row]
        DatasetDict({split: Dataset.from_list(rows, features=self.features)
                     for split, rows in self.main_rows.items()}).save_to_disk(str(self.args.mainline))
        self.source_rows, self.norm_rows, self.fresh_rows, self.lineage = [], [], [], []
        for i, vul in enumerate((True, False)):
            cleaned = f"int fresh_{i}() {{ return {i}; }}"
            original = f"int fresh_{i}() {{\n /* fixture comment */\n return {i};\n}}"
            source = self.row(100 + i, original, vul, line=3)
            norm = self.row(200 + i, cleaned, vul)
            row = self.row(300 + i, cleaned, vul)
            row["info_vul"] = [remap_issue(item, lambda n: [1], prose=False) for item in source["info_vul"]]
            row["info_nonvul"] = []  # Existing source evidence must be recovered for fresh non-vul.
            link = {"dataset_index": i, "id": row["id"], "source_id": row["source_id"],
                    "original_id": source["id"], "original_source_id": source["source_id"],
                    "normalized_selection_id": norm["id"], "clean_source_id": norm["source_id"],
                    "label": vul, "project": "fixture", "original_code_sha256": self.digest(original.encode()),
                    "code_sha256": self.digest(cleaned.encode())}
            self.source_rows.append(source); self.norm_rows.append(norm)
            self.fresh_rows.append(row); self.lineage.append(link)
        DatasetDict({"test": Dataset.from_list(self.fresh_rows, features=self.features)}).save_to_disk(
            str(self.args.fresh / "structured/dataset"))
        self.jsonl(self.args.fresh / "lineage_mapping.jsonl", self.lineage)
        self.args.fresh_source.mkdir()
        self.jsonl(self.args.fresh_source / "source_records.jsonl", self.source_rows)
        self.jsonl(self.args.fresh_source / "normalized_records.jsonl", self.norm_rows)
        self.write_manifest(self.args.mainline, "release_manifest.json")
        self.write_manifest(self.args.fresh, "artifact_manifest.json")
        publication.write_json(self.args.fresh_source / "selection_summary.json", {"output_sha256": {
            name: publication.sha_file(self.args.fresh_source / name)
            for name in ("source_records.jsonl", "normalized_records.jsonl")}})
        self.args.readme.write_text("Synthetic public dataset used only for offline verification.\n")
        self.config = {"schema_version": "diagvul.publication-contract.v1", "inputs": {
            key: {"manifest": filename, "sha256": publication.sha_file(getattr(self.args, key) / filename)}
            for key, filename in {"mainline": "release_manifest.json", "fresh": "artifact_manifest.json",
                                  "fresh_source": "selection_summary.json"}.items()},
            "patches": [], "publication": {
                "expected_splits": {"train": [1, 0], "validation": [1, 0], "test": [1, 1], "test-fresh": [2, 1]},
                "expected_missing_projects": 1, "private_markers": ["private-fixture"],
                "remove_blank_line_members": True, "missing_project_to_null": True,
                "readme_sha256": publication.sha_file(self.args.readme)}}
        self.save_contract()

    @staticmethod
    def digest(value):
        return hashlib.sha256(value).hexdigest()

    @staticmethod
    def jsonl(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    @staticmethod
    def row(sample_id, code, vul, line=1):
        return {"id": sample_id, "project": "fixture", "code": code, "label": vul,
                "info_vul": [_issue(line)] if vul else [], "info_nonvul": [] if vul else [_safe(line)],
                "source_id": f"private-fixture/{sample_id}", "fixed_code": "private-fixture repair",
                "split": "all"}

    def write_manifest(self, root, name):
        publication.write_json(root / name, {"files": {p.relative_to(root).as_posix(): publication.sha_file(p)
            for p in root.rglob("*") if p.is_file() and p.name != name}})

    def save_contract(self):
        publication.write_json(self.args.contract, self.config)
        self.args.contract_sha256 = publication.sha_file(self.args.contract)

    def rebind_manifest(self, key):
        spec = self.config["inputs"][key]
        spec["sha256"] = publication.sha_file(getattr(self.args, key) / spec["manifest"])
        self.save_contract()

    def snapshot_inputs(self):
        return {str(p): p.read_bytes() for root in (self.args.mainline, self.args.fresh, self.args.fresh_source)
                for p in root.rglob("*") if p.is_file()}

    def rejected(self, message):
        before = self.snapshot_inputs()
        with self.assertRaisesRegex(ValueError, message):
            publication.build(self.args)
        self.assertFalse(self.args.output.exists())
        self.assertEqual(self.snapshot_inputs(), before)

    def test_four_split_roundtrip_is_public_and_sources_immutable(self):
        before = self.snapshot_inputs()
        summary = publication.build(self.args)
        self.assertEqual((summary["rows"], summary["vul"]), (5, 2))
        self.assertEqual(self.snapshot_inputs(), before)
        self.assertFalse(self.args.output.with_name("public.staging").exists())
        for split, original_rows in [("train", self.main_rows["train"]), ("validation", self.main_rows["valid"]),
                                     ("test", self.main_rows["test"]), ("test-fresh", self.fresh_rows)]:
            table = pq.read_table(self.args.output / f"{split}.parquet")
            self.assertEqual(table.column_names, COLUMNS)
            rows = table.to_pylist()
            self.assertEqual(len(rows), len(original_rows))
            for index, (row, original) in enumerate(zip(rows, original_rows), 1):
                validate_row(row, index, private_markers=["private-fixture"])
                self.assertEqual((row["code"], row["label"]), (original["code"], original["label"]))
                self.assertNotIn("private-fixture", json.dumps(row))
            if split == "validation":
                self.assertIsNone(rows[0]["project"])
            if split == "test-fresh":
                self.assertEqual(rows[0]["info_vul"][0]["primary_lines"], [1])
                self.assertIn("Line 1", rows[0]["info_vul"][0]["reason_summary"])
                self.assertEqual(rows[1]["info_nonvul"][0]["operation_lines"], [1])
        for path in self.args.output.iterdir():
            if path.suffix != ".parquet":
                self.assertNotIn("private-fixture", path.read_text())
                self.assertNotIn(str(self.root), path.read_text())
        self.assertIn("private-fixture", (self.args.audit / "id_mapping.jsonl").read_text())
        for line in (self.args.output / "SHA256SUMS").read_text().splitlines():
            expected, filename = line.split("  ")
            self.assertEqual(expected, publication.sha_file(self.args.output / filename))

    def test_wrong_contract_hash_creates_no_output(self):
        self.args.contract_sha256 = "0" * 64
        self.rejected("contract checksum")
        self.assertFalse(self.args.audit.exists())

    def test_wrong_manifest_hash_creates_no_output(self):
        self.config["inputs"]["fresh"]["sha256"] = "0" * 64
        self.save_contract()
        self.rejected("Input checksum")

    def test_unbound_manifest_name_is_rejected(self):
        alternate = self.args.mainline / "other.json"
        alternate.write_text("{}")
        self.config["inputs"]["mainline"] = {"manifest": alternate.name, "sha256": publication.sha_file(alternate)}
        self.save_contract()
        self.rejected("Unexpected input manifest")

    def test_consumed_dataset_shard_must_be_hash_bound(self):
        path = self.args.mainline / "release_manifest.json"
        manifest = publication.read_json(path)
        del manifest["files"][next(name for name in manifest["files"] if name.endswith(".arrow"))]
        publication.write_json(path, manifest)
        self.rebind_manifest("mainline")
        self.rejected("Dataset file missing from manifest")

    def test_consumed_lineage_must_be_hash_bound(self):
        path = self.args.fresh / "artifact_manifest.json"
        manifest = publication.read_json(path)
        del manifest["files"]["lineage_mapping.jsonl"]
        publication.write_json(path, manifest)
        self.rebind_manifest("fresh")
        self.rejected("Fresh lineage missing")

    def test_wrong_counts_leave_no_final_package(self):
        self.config["publication"]["expected_splits"]["train"] = [2, 0]
        self.save_contract()
        self.rejected("Unexpected split counts")

    def test_output_and_audit_cannot_overlap_inputs_or_each_other(self):
        original_output, original_audit = self.args.output, self.args.audit
        before = self.snapshot_inputs()
        for output, audit in [(self.args.mainline / "public", original_audit),
                              (original_output, self.args.fresh / "audit"),
                              (original_output, original_output / "audit"),
                              (original_audit / "public", original_audit)]:
            with self.subTest(output=output, audit=audit):
                self.args.output, self.args.audit = output, audit
                with self.assertRaises((ValueError, FileExistsError)):
                    publication.build(self.args)
                self.assertFalse(output.exists())
                self.assertFalse(audit.exists())
        self.assertEqual(self.snapshot_inputs(), before)
        self.args.output, self.args.audit = original_output, original_audit

    def test_private_marker_in_public_readme_blocks_final_publication(self):
        self.args.readme.write_text("Do not release PRIVATE-FIXTURE credentials.\n")
        self.config["publication"]["readme_sha256"] = publication.sha_file(self.args.readme)
        self.save_contract()
        self.rejected("Nonpublic metadata")

    def test_private_marker_in_annotation_blocks_final_publication(self):
        row = self.main_rows["train"][0]
        self.config["patches"] = [{"origin": "mainline", "input_split": "train", "input_id": row["id"],
            "code_sha256": self.digest(row["code"].encode()), "path": ["info_nonvul", 0, "reason_summary"],
            "before": row["info_nonvul"][0]["reason_summary"], "after": "private-fixture detail",
            "kind": "synthetic_test", "reason": "Synthetic privacy rejection fixture.", "evidence_lines": [1]}]
        self.save_contract()
        self.rejected("Private identity marker")

    def test_input_drift_during_export_blocks_final_publication(self):
        original = publication.validate_row
        changed = False
        def mutate_after_load(*args, **kwargs):
            nonlocal changed
            original(*args, **kwargs)
            if not changed:
                changed = True
                path = self.args.fresh / "lineage_mapping.jsonl"
                path.write_text(path.read_text() + "\n")
        with patch.object(publication, "validate_row", side_effect=mutate_after_load):
            with self.assertRaisesRegex(ValueError, "Input checksum"):
                publication.build(self.args)
        self.assertFalse(self.args.output.exists())


if __name__ == '__main__':
    unittest.main()
