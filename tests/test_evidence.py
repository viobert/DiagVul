from __future__ import annotations

import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from diagvul.annotate.inputs.evidence import build_evidence_profile


class EvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        index_path = Path(directory.name) / "cwe_fixture.json"
        index_path.write_text(json.dumps({
            "CWE-120": {
                "name": "Buffer Copy without Checking Size of Input ('Classic Buffer Overflow')",
                "description": "The product copies an input buffer to an output buffer without verifying that the size of the input buffer is less than the size of the output buffer.",
            },
            "CWE-264": {
                "name": "Permissions, Privileges, and Access Controls",
                "description": "Weaknesses in this category are related to the management of permissions, privileges, and other security features that are used to perform access control.",
            },
        }))
        patcher = patch("diagvul.annotate.inputs.evidence.default_cwe_index_path", return_value=index_path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_builds_numbered_code_text_and_dataset_metadata(self) -> None:
        sample = {
            "id": 1,
            "source_id": "source#1",
            "split": "train",
            "project": "proj",
            "cwe_id": ["120"],
            "code": "void f(char *s) {\n  char b[8];\n  strcpy(b, s);\n}",
            "fixed_code": "void f(char *s) {\n  char b[8];\n  strncpy(b, s, sizeof(b)-1);\n}",
            "lines": [2],
            "description": "buffer copy",
            "label": True,
        }

        evidence = build_evidence_profile(sample)

        self.assertEqual(evidence["sample_id"], "1")
        self.assertNotIn("numbered_code", evidence)
        self.assertIn("1: void f(char *s) {", evidence["numbered_code_text"])
        self.assertIn("2:   char b[8];", evidence["numbered_code_text"])
        self.assertEqual(evidence["metadata_evidence"]["dataset_cwe_id"], ["CWE-120"])
        self.assertEqual(
            evidence["metadata_evidence"]["dataset_cwe_details"],
            [
                {
                    "cwe_id": "CWE-120",
                    "cwe_name": "Buffer Copy without Checking Size of Input ('Classic Buffer Overflow')",
                    "cwe_description": (
                        "The product copies an input buffer to an output buffer without "
                        "verifying that the size of the input buffer is less than the "
                        "size of the output buffer."
                    ),
                }
            ],
        )
        self.assertEqual(evidence["metadata_evidence"]["dataset_labeled_lines"], [2])
        self.assertIn("--- code", evidence["diff_evidence"]["hunks"])
        self.assertNotIn("changed_original_lines", evidence["diff_evidence"])
        self.assertNotIn("quality_flags", evidence)
        self.assertNotIn("line_number_base", evidence)
        self.assertNotIn("code_line_count", evidence)
        self.assertNotIn("static_evidence", evidence)
        self.assertEqual(evidence["audit_sidecar"]["source_id"], "source#1")

    def test_rejects_out_of_range_dataset_lines(self) -> None:
        with self.assertRaisesRegex(ValueError, "Dataset lines out of range"):
            build_evidence_profile(
                {
                    "id": "bad-lines",
                    "source_id": "source#2",
                    "split": "train",
                    "project": "proj",
                    "cwe_id": [],
                    "code": "int f(void) { return 0; }",
                    "fixed_code": "",
                    "lines": [2],
                    "description": "",
                    "label": True,
                }
            )

    def test_builds_cwe_details_for_deprecated_dataset_category(self) -> None:
        evidence = build_evidence_profile(
            {
                "id": "cwe-264",
                "source_id": "source#3",
                "split": "train",
                "project": "proj",
                "cwe_id": ["CWE-264"],
                "code": "int f(void) { return 0; }",
                "fixed_code": "",
                "lines": [],
                "description": "",
                "label": True,
            }
        )

        self.assertEqual(
            evidence["metadata_evidence"]["dataset_cwe_details"],
            [
                {
                    "cwe_id": "CWE-264",
                    "cwe_name": "Permissions, Privileges, and Access Controls",
                    "cwe_description": (
                        "Weaknesses in this category are related to the management of "
                        "permissions, privileges, and other security features that are "
                        "used to perform access control."
                    ),
                }
            ],
        )

    def test_uses_configured_cwe_index_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            index_path = Path(tmp_dir) / "custom_cwe_index.json"
            index_path.write_text(
                json.dumps(
                    {
                        "CWE-9999": {
                            "name": "Configured Test CWE",
                            "description": "Loaded from the configured index path.",
                        }
                    }
                ),
                encoding="utf-8",
            )

            evidence = build_evidence_profile(
                {
                    "id": "configured-cwe",
                    "source_id": "source#configured",
                    "split": "train",
                    "project": "proj",
                    "cwe_id": ["CWE-9999"],
                    "code": "int f(void) { return 0; }",
                    "fixed_code": "",
                    "lines": [],
                    "description": "",
                    "label": True,
                },
                cwe_index_path=index_path,
            )

        self.assertEqual(
            evidence["metadata_evidence"]["dataset_cwe_details"],
            [
                {
                    "cwe_id": "CWE-9999",
                    "cwe_name": "Configured Test CWE",
                    "cwe_description": "Loaded from the configured index path.",
                }
            ],
        )

    def test_directory_cwe_index_keeps_metadata_only_nodes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            index_path = Path(tmp_dir)
            (index_path / "cwe_meta.json").write_text(
                json.dumps(
                    {
                        "nodes": {
                            "CWE-120": {
                                "name": "Buffer Copy without Checking Size of Input",
                                "kind": "Weakness",
                                "status": "Stable",
                                "mapping_usage": "Allowed",
                            },
                            "CWE-264": {
                                "name": "Permissions, Privileges, and Access Controls",
                                "kind": "Category",
                                "status": "Obsolete",
                                "mapping_usage": "",
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            (index_path / "cwe_text.jsonl").write_text(
                json.dumps(
                    {
                        "cwe_id": "CWE-120",
                        "name": "Buffer Copy without Checking Size of Input",
                        "semantic_text": "Classic buffer overflow description.",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            evidence = build_evidence_profile(
                {
                    "id": "metadata-only-cwe",
                    "source_id": "source#metadata-only",
                    "split": "train",
                    "project": "proj",
                    "cwe_id": ["CWE-264"],
                    "code": "int f(void) { return 0; }",
                    "fixed_code": "",
                    "lines": [],
                    "description": "",
                    "label": True,
                },
                cwe_index_path=index_path,
            )

        self.assertEqual(
            evidence["metadata_evidence"]["dataset_cwe_details"],
            [
                {
                    "cwe_id": "CWE-264",
                    "cwe_name": "Permissions, Privileges, and Access Controls",
                    "cwe_description": (
                        "Permissions, Privileges, and Access Controls. "
                        "Metadata-only CWE node (kind=Category; status=Obsolete)."
                    ),
                }
            ],
        )

    def test_keeps_nonstandard_cwe_without_fabricating_details(self) -> None:
        evidence = build_evidence_profile(
            {
                "id": "nvd-noinfo",
                "source_id": "source#4",
                "split": "train",
                "project": "proj",
                "cwe_id": ["NVD-CWE-noinfo"],
                "code": "int f(void) { return 0; }",
                "fixed_code": "",
                "lines": [],
                "description": "",
                "label": True,
            }
        )

        self.assertEqual(evidence["metadata_evidence"]["dataset_cwe_id"], ["NVD-CWE-NOINFO"])
        self.assertNotIn("dataset_cwe_details", evidence["metadata_evidence"])


if __name__ == "__main__":
    unittest.main()
