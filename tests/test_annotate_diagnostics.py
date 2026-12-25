from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import yaml

from diagvul.annotate.config import RetrievalCweConfig, load_annotate_config
from diagvul.annotate.runs.diagnostics import build_config_report, check_annotate_config
from tests.test_annotate_config import (
    api_profiles_payload,
    flow_payload,
    model_catalog_payload,
    write_yaml,
)


def write_diagnostic_tree(
    root: Path,
    *,
    api_payload: dict | None = None,
) -> Path:
    dataset_dir = root / "dataset"
    cwe_dir = root / "cwe"
    dataset_dir.mkdir()
    cwe_dir.mkdir()
    (cwe_dir / "cwe_model_cards_view_1000.json").write_text(
        '{"cards":[]}',
        encoding="utf-8",
    )
    cwe_index_path = cwe_dir / "cwe_index_4.20.json"
    cwe_index_path.write_text("{}", encoding="utf-8")
    model_path = root / "models.yaml"
    flow_path = root / "annotate.yaml"
    write_yaml(model_path, model_catalog_payload(api_payload=api_payload))
    payload = flow_payload(
        model_catalog_path=model_path,
        dataset_dir=dataset_dir,
        output_root=root / "out",
    )
    payload["cwe"]["artifacts_dir"] = str(cwe_dir)
    payload["cwe"]["index_path"] = str(cwe_index_path)
    write_yaml(flow_path, payload)
    return flow_path


class AnnotateDiagnosticsTests(unittest.TestCase):
    def test_strict_config_report_accepts_no_auth_provider(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            api_payload = api_profiles_payload()
            del api_payload["providers"]["moonshot"]["api_key"]
            config_path = write_diagnostic_tree(root, api_payload=api_payload)

            report = check_annotate_config(
                annotate_config_path=config_path,
                require_api_keys=True,
            )

        self.assertTrue(report["ok"])
        self.assertEqual(
            report["api_profiles"]["moonshot"]["authentication"],
            "none",
        )
        self.assertFalse(report["api_profiles"]["moonshot"]["api_key_present"])

    def test_retrieval_report_omits_traversal_limits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            config = load_annotate_config(write_diagnostic_tree(root))
            retrieval_dir = root / "retrieval"
            retrieval_dir.mkdir()
            config = replace(
                config,
                cwe=RetrievalCweConfig(
                    method="retrieval",
                    artifacts_dir=retrieval_dir,
                    view_id="1000",
                    version="4.20",
                    retrieval={"method": "retrieval"},
                ),
            )
            with patch(
                "diagvul.annotate.runs.diagnostics.check_cwe_index",
                return_value={"ok": True},
            ):
                report = build_config_report(config=config, require_api_keys=False)

        self.assertEqual(report["cwe"]["method"], "retrieval")
        self.assertNotIn("max_tool_calls", report["cwe"])
        self.assertNotIn("max_depth", report["cwe"])

    def test_config_report_warns_without_leaking_base_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            config_path = write_diagnostic_tree(
                root,
                api_payload=api_profiles_payload(
                    base_url="<OPENAI_COMPATIBLE_BASE_URL>",
                    api_key="",
                ),
            )

            config = load_annotate_config(config_path)
            report = build_config_report(config=config, require_api_keys=False)

        self.assertTrue(report["ok"])
        self.assertGreaterEqual(len(report["warnings"]), 4)
        self.assertNotIn("base_url", report["provider_profiles"]["code_evidence_checker"])
        self.assertTrue(report["api_profiles"]["moonshot"]["base_url_placeholder"])
        self.assertNotIn("max_concurrency", report["api_profiles"]["moonshot"])
        self.assertEqual(report["model_profiles"]["kimi-k2.6"]["max_concurrency"], 11)
        self.assertEqual(
            report["model_profiles"]["kimi-k2.6"]["request_timeout_seconds"],
            120,
        )
        self.assertEqual(
            report["model_profiles"]["kimi-k2.6"]["transport_retries"],
            1,
        )
        self.assertEqual(
            report["model_profiles"]["kimi-k2.6"]["structured_output"][
                "max_attempts"
            ],
            3,
        )
        self.assertEqual(
            report["model_profiles"]["MiniMax-M3-thinking"]["api_profile"],
            "minimax",
        )
        self.assertEqual(report["runtime"]["node_timeout_seconds"], 300)

    def test_strict_config_report_returns_errors_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            config_path = write_diagnostic_tree(
                root,
                api_payload=api_profiles_payload(
                    base_url="<OPENAI_COMPATIBLE_BASE_URL>",
                    api_key="",
                ),
            )

            report = check_annotate_config(
                annotate_config_path=config_path,
                require_api_keys=True,
            )

        self.assertFalse(report["ok"])
        self.assertTrue(any(item.startswith("base_url_placeholder:") for item in report["errors"]))
        self.assertTrue(any(item.startswith("api_key_missing:") for item in report["errors"]))

    def test_direct_local_api_key_is_accepted_and_not_reported(self) -> None:
        secret = "local-test-secret"
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            config_path = write_diagnostic_tree(
                root,
                api_payload=api_profiles_payload(api_key=secret),
            )

            report = check_annotate_config(
                annotate_config_path=config_path,
                require_api_keys=True,
            )

        self.assertTrue(report["ok"])
        self.assertEqual(report["api_profiles"]["moonshot"]["api_key_source"], "model_catalog")
        self.assertNotIn(secret, str(report))


if __name__ == "__main__":
    unittest.main()
