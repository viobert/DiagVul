from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from diagvul.annotate.offline.prompt_jsonl import _load_security_profile_selection
from diagvul.annotate.cli import build_parser
from diagvul.common.env import load_project_env


def security_profile_row(
    sample_id: int,
    *,
    decision: str = "non_vul",
    confidence: str = "high",
    risk_surface: str = "memory_bounds",
    status: str = "ok",
) -> dict:
    return {
        "id": sample_id,
        "status": status,
        "response": "unused",
        "parsed": {
            "decision": decision,
            "confidence": confidence,
            "risk_surface": risk_surface,
            "reason": "Visible bounds reject the unsafe copy length.",
        },
        "error": None,
        "model": "test-model",
    }


class CliTests(unittest.TestCase):
    def test_annotate_run_runtime_controls_default_to_config(self) -> None:
        args = build_parser().parse_args(["run-batch"])
        self.assertIsNone(args.shard_size)
        self.assertIsNone(args.max_workers)

        overridden = build_parser().parse_args(
            [
                "run-batch",
                "--shard-size",
                "25",
                "--max-workers",
                "10",
            ]
        )
        self.assertEqual(overridden.shard_size, 25)
        self.assertEqual(overridden.max_workers, 10)

    def test_annotate_run_label_shortcuts_set_filter(self) -> None:
        for flag, expected in [
            ("--only-vul", "vul"),
            ("--only-nonvul", "nonvul"),
        ]:
            with self.subTest(flag=flag):
                args = build_parser().parse_args(["run-batch", flag])
                self.assertEqual(args.label_filter, expected)

    def test_annotate_run_label_shortcuts_conflict_with_explicit_filter(self) -> None:
        with self.assertRaises(SystemExit):
            build_parser().parse_args(
                ["run-batch", "--label-filter", "vul", "--only-nonvul"]
            )

    def test_annotate_export_dataset_requires_run_location(self) -> None:
        with self.assertRaises(SystemExit):
            build_parser().parse_args(
                ["export-dataset", "--output", "out/hf_dataset"]
            )


class ProjectEnvTests(unittest.TestCase):
    def test_load_project_env_reads_explicit_file(self) -> None:
        variable = "DIAGVUL_TEST_DOTENV_VALUE"
        with tempfile.TemporaryDirectory() as temp_dir:
            env_file = Path(temp_dir) / ".env"
            env_file.write_text(f"{variable}=from-file\n", encoding="utf-8")
            env_file.chmod(0o600)
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop(variable, None)
                loaded = load_project_env(env_file)
                self.assertEqual(loaded, env_file.resolve())
                self.assertEqual(os.environ[variable], "from-file")
                os.environ.pop(variable, None)

    def test_load_project_env_preserves_exported_value(self) -> None:
        variable = "DIAGVUL_TEST_DOTENV_PRIORITY"
        with tempfile.TemporaryDirectory() as temp_dir:
            env_file = Path(temp_dir) / ".env"
            env_file.write_text(f"{variable}=from-file\n", encoding="utf-8")
            env_file.chmod(0o600)
            with patch.dict(os.environ, {variable: "from-process"}, clear=False):
                load_project_env(env_file)
                self.assertEqual(os.environ[variable], "from-process")

    @unittest.skipUnless(os.name == "posix", "POSIX permission check")
    def test_load_project_env_rejects_public_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            env_file = Path(temp_dir) / ".env"
            env_file.write_text("DIAGVUL_TEST=value\n", encoding="utf-8")
            env_file.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IROTH)
            with self.assertRaises(PermissionError):
                load_project_env(env_file)

    def test_load_project_env_rejects_missing_explicit_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(FileNotFoundError):
                load_project_env(Path(temp_dir) / "missing.env")


class SecurityProfileSelectionTests(unittest.TestCase):
    def _write_rows(self, directory: str, rows: list[dict]) -> Path:
        path = Path(directory) / "profiles.jsonl"
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )
        return path

    def test_nonvul_high_risk_selects_only_strict_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = self._write_rows(
                temp_dir,
                [
                    security_profile_row(1),
                    security_profile_row(2, risk_surface="none"),
                    security_profile_row(3, confidence="medium"),
                    security_profile_row(4, decision="uncertain"),
                    security_profile_row(5, decision="vul"),
                ],
            )

            all_ids, selected_ids, summary = _load_security_profile_selection(
                path,
                selection="nonvul_high_risk",
            )

        self.assertEqual(len(all_ids), 5)
        self.assertEqual(selected_ids, {"1"})
        self.assertEqual(summary["selected_profile_rows"], 1)
        self.assertEqual(
            summary["rule"],
            {
                "decision": "non_vul",
                "confidence": "high",
                "risk_surface_not": "none",
            },
        )

    def test_non_ok_profile_fails_before_selection(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = self._write_rows(
                temp_dir,
                [security_profile_row(1, status="error")],
            )
            with self.assertRaisesRegex(ValueError, "non-ok status"):
                _load_security_profile_selection(
                    path,
                    selection="nonvul_high_risk",
                )

    def test_duplicate_profile_id_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = self._write_rows(
                temp_dir,
                [security_profile_row(1), security_profile_row(1)],
            )
            with self.assertRaisesRegex(ValueError, "duplicate id"):
                _load_security_profile_selection(
                    path,
                    selection="nonvul_high_risk",
                )


if __name__ == "__main__":
    unittest.main()
