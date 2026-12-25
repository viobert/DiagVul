from __future__ import annotations

import tempfile
import os
import unittest
from pathlib import Path
from unittest.mock import patch
import yaml

from diagvul.common.resources import resource_path

from diagvul.annotate.config import (
    RetrievalCweConfig,
    TraversalCweConfig,
    _load_cwe,
    _load_runtime,
    _validate_cwe_retrieval_config,
    load_annotate_config,
)


AGENT_MODELS = {
    "code_evidence_checker": "kimi-k2.6",
    "context_evidence_checker": "MiniMax-M3",
    "line_localizer": "kimi-k2.6",
    "patch_generator": "deepseek-v4-pro",
    "cwe_candidate_validator": "deepseek-v4-pro",
    "security_profiler": "deepseek-v4-pro",
    "security_verifier": "deepseek-v4-pro",
    "evidence_reviewer": "gpt-5.5",
    "repair_reviewer": "gpt-5.5",
}


def api_profiles_payload(*, base_url: str | None = None, api_key: str = "test-api-key") -> dict:
    return {
        "providers": {
            "moonshot": {
                "kind": "openai_compatible",
                "base_url": base_url or "https://example.invalid/moonshot",
                "api_key": api_key,
            },
            "deepseek": {
                "kind": "openai_compatible",
                "base_url": base_url or "https://example.invalid/deepseek",
                "api_key": api_key,
            },
            "minimax": {
                "kind": "openai_compatible",
                "base_url": base_url or "https://example.invalid/minimax",
                "api_key": api_key,
            },
            "gptge": {
                "kind": "openai_compatible",
                "base_url": base_url or "https://example.invalid/gptge",
                "api_key": api_key,
            },
        }
    }


def model_profiles_payload() -> dict:
    common = {
        "request_timeout_seconds": 120,
        "transport_retries": 1,
        "max_concurrency": 7,
        "max_tokens": 1000,
        "tool_calling": True,
        "structured_output": {"strategy": "json_schema", "max_attempts": 3},
    }
    return {
        "models": {
            "kimi-k2.6": {
                **common,
                "kind": "llm",
                "provider": "moonshot",
                "model": "kimi-k2.6",
                "temperature": 0.6,
                "max_concurrency": 11,
                "extra_body": {"thinking": {"type": "disabled"}},
            },
            "deepseek-v4-pro": {
                **common,
                "kind": "llm",
                "provider": "deepseek",
                "model": "deepseek-v4-pro",
                "temperature": 0.0,
                "extra_body": {"thinking": {"type": "disabled"}},
            },
            "MiniMax-M3": {
                **common,
                "kind": "llm",
                "provider": "minimax",
                "model": "MiniMax-M3",
                "temperature": 0.0,
                "extra_body": {
                    "thinking": {"type": "disabled"},
                },
            },
            "MiniMax-M3-thinking": {
                **common,
                "kind": "llm",
                "provider": "minimax",
                "model": "MiniMax-M3",
                "temperature": 0.0,
                "extra_body": {
                    "thinking": {"type": "enabled"},
                },
            },
            "gpt-5.5": {
                **common,
                "kind": "llm",
                "provider": "gptge",
                "model": "gpt-5.5",
                "temperature": 0.0,
            },
        }
    }


def model_catalog_payload(*, api_payload: dict | None = None) -> dict:
    return {**(api_payload or api_profiles_payload()), **model_profiles_payload()}


def flow_payload(
    *,
    model_catalog_path: Path,
    dataset_dir: Path | str = "/tmp/input",
    output_root: Path | str = "/tmp/output",
) -> dict:
    return {
        "dataset": {"input_path": str(dataset_dir), "output_root": str(output_root)},
        "model_catalog_path": str(model_catalog_path),
        "agent_models": AGENT_MODELS,
        "cwe": {
            "method": "traversal",
            "artifacts_dir": "/tmp/cwe",
            "view_id": "1000",
            "version": "4.20",
            "max_tool_calls": 12,
            "max_depth": 5,
            "max_backtrack": 1,
            "max_branch_distance": 1,
            "invalid_tool_call_retries": 1,
        },
        "runtime": {
            "shard_size": 100,
            "max_workers": 4,
            "node_timeout_seconds": 300,
            "circuit_breaker": {
                "min_processed": 500,
                "consecutive_errors": 500,
                "signature_errors": 30,
                "signature_error_rate": 0.25,
                "total_error_rate": 0.30,
            },
        },
        "observability": {
            "enabled": True,
            "log_dir": "logs/annotation",
            "log_progress_seconds": 60,
            "status_update_seconds": 15,
            "rate_window_seconds": 300,
            "eta_min_completed_samples": 20,
            "error_message_max_chars": 300,
            "terminal": {
                "enabled": True,
                "mode": "auto",
                "refresh_per_second": 4,
                "bar_width": 24,
            },
            "files": {
                "text_log_enabled": True,
                "status_json_enabled": True,
                "static_progress_bar_enabled": True,
            },
        },
    }


def write_yaml(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")


def write_config_tree(root: Path) -> Path:
    model_path = root / "models.yaml"
    flow_path = root / "annotate.yaml"
    catalog = {**api_profiles_payload(), **model_profiles_payload()}
    write_yaml(model_path, catalog)
    write_yaml(
        flow_path,
        flow_payload(model_catalog_path=model_path),
    )
    return flow_path


class AnnotateConfigTests(unittest.TestCase):
    def test_provider_and_model_expand_explicit_environment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = write_config_tree(root)
            model_path = root / "models.yaml"
            catalog = yaml.safe_load(model_path.read_text())
            catalog["providers"]["moonshot"]["base_url"] = "${DIAGVUL_TEST_URL}"
            catalog["models"]["kimi-k2.6"]["model"] = "${DIAGVUL_TEST_MODEL}"
            write_yaml(model_path, catalog)
            with patch.dict(os.environ, {"DIAGVUL_TEST_URL": "https://example.invalid/v1",
                                         "DIAGVUL_TEST_MODEL": "fixture-model"}):
                config = load_annotate_config(config_path)
            profile = config.profile_for_role("code_evidence_checker")
            self.assertEqual(profile.base_url, "https://example.invalid/v1")
            self.assertEqual(profile.model, "fixture-model")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(ValueError, "Unresolved environment variable"):
                    load_annotate_config(config_path)

    def test_nonvul_assessment_mode_is_explicit_and_validated(self) -> None:
        raw = flow_payload(model_catalog_path=Path("unused.yaml"))["runtime"]
        self.assertEqual(_load_runtime(raw).nonvul_assessment_mode, "gated")
        raw["nonvul_assessment_mode"] = "independent_full"
        self.assertEqual(_load_runtime(raw).nonvul_assessment_mode, "independent_full")
        for invalid in (None, "", "full", [], True):
            with self.subTest(invalid=invalid):
                raw["nonvul_assessment_mode"] = invalid
                with self.assertRaisesRegex(ValueError, "nonvul_assessment_mode"):
                    _load_runtime(raw)

    def test_packaged_example_binds_every_required_role(self) -> None:
        models = yaml.safe_load(resource_path("configs/annotate/models.yaml").read_text())["models"]
        pipeline = yaml.safe_load(resource_path("configs/annotate/pipeline.yaml").read_text())
        self.assertEqual(set(pipeline["agent_models"]), set(AGENT_MODELS))
        self.assertTrue(set(pipeline["agent_models"].values()) <= set(models))

    def test_paper_example_loads_distinct_models_without_contacting_providers(self) -> None:
        environment = {
            "DIAGVUL_ANNOTATION_INPUT": "/tmp/paper-input",
            "DIAGVUL_ANNOTATION_OUTPUT": "/tmp/paper-output",
            "DIAGVUL_MODEL_ROOT": "/tmp/paper-models",
        }
        for provider in ("KIMI", "MINIMAX", "TERRA"):
            environment[f"DIAGVUL_{provider}_BASE_URL"] = "https://example.invalid/v1"
            environment[f"DIAGVUL_{provider}_MODEL"] = f"fixture-{provider.lower()}"
        with patch.dict(os.environ, environment, clear=True):
            config = load_annotate_config(resource_path("configs/annotate/pipeline.yaml"))
        expected = {
            "code_evidence_checker": "minimax", "line_localizer": "minimax",
            "evidence_reviewer": "terra", "repair_reviewer": "terra",
            "context_evidence_checker": "kimi", "patch_generator": "kimi",
            "cwe_candidate_validator": "kimi", "security_profiler": "kimi",
            "security_verifier": "kimi",
        }
        for role, provider in expected.items():
            with self.subTest(role=role):
                profile = config.profile_for_role(role)
                self.assertEqual(profile.model, f"fixture-{provider}")
                self.assertEqual(profile.api_profile, provider)
                self.assertEqual(profile.max_tokens, 24576)
                self.assertEqual(profile.temperature, None if provider == "kimi" else 0.2)
        self.assertEqual(config.runtime.nonvul_assessment_mode, "independent_full")
        self.assertEqual(config.cwe.method, "retrieval")
        retrieval = config.cwe.retrieval
        self.assertEqual(retrieval["lexical"]["top_k"], 50)
        self.assertEqual(retrieval["embedding"]["top_k"], 50)
        self.assertEqual(retrieval["graph"]["hops"], 1)
        self.assertEqual(retrieval["graph"]["source_top_k"], 20)
        self.assertEqual(retrieval["reranker"]["pool_k"], 80)
        self.assertEqual(retrieval["validator"]["top_k"], 20)

    def test_provider_without_key_is_explicitly_no_auth(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            config_path = write_config_tree(root)
            model_path = root / "models.yaml"
            payload = model_catalog_payload()
            del payload["providers"]["moonshot"]["api_key"]
            write_yaml(model_path, payload)

            config = load_annotate_config(
                config_path,
                require_api_key_values=True,
            )

        provider = config.api_profiles["moonshot"]
        self.assertEqual(provider.api_key_source, "none")
        self.assertIsNone(provider.api_key_value)

    def test_model_profile_can_omit_temperature(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            config_path = write_config_tree(root)
            model_path = root / "models.yaml"
            payload = model_catalog_payload()
            del payload["models"]["kimi-k2.6"]["temperature"]
            write_yaml(model_path, payload)

            config = load_annotate_config(config_path)

        self.assertIsNone(config.model_profiles["kimi-k2.6"].temperature)

    def test_loads_external_traversal_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            config_path = write_config_tree(root)
            flow = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            traversal_path = root / "cwe/traversal.yaml"
            write_yaml(traversal_path, flow["cwe"])
            flow["cwe"] = {"config_path": str(traversal_path)}
            write_yaml(config_path, flow)

            config = load_annotate_config(config_path)

        self.assertEqual(config.cwe.method, "traversal")
        self.assertIsInstance(config.cwe, TraversalCweConfig)
        self.assertEqual(config.cwe.max_tool_calls, 12)

    def test_retrieval_config_has_no_traversal_fields(self) -> None:
        resolved = {
            "method": "retrieval",
            "version": "4.20",
            "view_id": "1000",
            "artifacts_dir": "/tmp/retrieval",
        }
        with patch(
            "diagvul.annotate.config._validate_cwe_retrieval_config",
            return_value=resolved,
        ):
            config = _load_cwe(
                {"method": "retrieval"},
                base_dir=Path("/tmp"),
                model_catalog={},
            )

        self.assertIsInstance(config, RetrievalCweConfig)
        self.assertEqual(config.metadata_path, Path("/tmp/retrieval"))
        for field in ["index_path", "max_tool_calls", "max_depth", "max_backtrack"]:
            self.assertFalse(hasattr(config, field), field)

    def test_retrieval_config_rejects_traversal_keys(self) -> None:
        raw = {
            "method": "retrieval",
            "embedding": {},
            "reranker": {},
            "max_depth": 8,
        }
        with patch("diagvul.annotate.config._resolve_cwe_model", return_value={}):
            with self.assertRaisesRegex(ValueError, "extra keys.*max_depth"):
                _validate_cwe_retrieval_config(raw, model_catalog={"models": {}})

    def test_retrieval_validator_rejected_alternative_bound_is_fixed(self) -> None:
        raw = yaml.safe_load(
            resource_path("configs/annotate/cwe/retrieval.yaml").read_text(
                encoding="utf-8"
            )
        )
        model_catalog = yaml.safe_load(
            resource_path("configs/annotate/models.yaml").read_text(encoding="utf-8")
        )
        raw["validator"]["max_rejected_alternatives"] = 2

        with self.assertRaisesRegex(
            ValueError,
            r"validator\.max_rejected_alternatives must equal 3",
        ):
            _validate_cwe_retrieval_config(raw, model_catalog=model_catalog)

    def test_loads_three_layer_config_and_full_model_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            config_path = write_config_tree(root)

            config = load_annotate_config(config_path)

        code_profile = config.profile_for_role("code_evidence_checker")
        context_profile = config.profile_for_role("context_evidence_checker")
        self.assertEqual(code_profile.model, "kimi-k2.6")
        self.assertEqual(code_profile.api_profile, "moonshot")
        self.assertEqual(code_profile.base_url, "https://example.invalid/moonshot")
        self.assertEqual(code_profile.max_tokens, 1000)
        self.assertEqual(code_profile.structured_output.strategy, "json_schema")
        self.assertEqual(code_profile.structured_output.max_attempts, 3)
        self.assertEqual(code_profile.extra_body, {"thinking": {"type": "disabled"}})
        self.assertEqual(context_profile.name, "MiniMax-M3")
        self.assertEqual(context_profile.request_timeout_seconds, 120)
        self.assertEqual(context_profile.transport_retries, 1)
        self.assertEqual(
            context_profile.extra_body,
            {"thinking": {"type": "disabled"}},
        )
        self.assertEqual(
            config.model_profile_max_concurrency(),
            {
                "MiniMax-M3": 7,
                "MiniMax-M3-thinking": 7,
                "deepseek-v4-pro": 7,
                "gpt-5.5": 7,
                "kimi-k2.6": 11,
            },
        )
        self.assertEqual(config.cwe.version, "4.20")
        self.assertEqual(config.cwe.index_path.name, "cwe_index_4.20.json")
        self.assertEqual(config.cwe.index_path.parent.name, "traversal")
        self.assertEqual(config.runtime.node_timeout_seconds, 300)
        self.assertTrue(config.observability.enabled)
        self.assertEqual(config.observability.log_dir.name, "annotation")
        self.assertEqual(config.observability.log_progress_seconds, 60)
        self.assertEqual(config.observability.terminal.mode, "auto")

    def test_same_model_can_keep_tool_and_prompt_json_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            config_path = write_config_tree(root)
            model_path = root / "models.yaml"
            catalog = model_catalog_payload()
            tool_profile = catalog["models"]["MiniMax-M3"]
            tool_profile["structured_output"] = {
                "strategy": "tool_strategy",
                "max_attempts": 1,
            }
            catalog["models"]["MiniMax-M3-prompt-json"] = {
                **tool_profile,
                "structured_output": {
                    "strategy": "prompt_json",
                    "max_attempts": 3,
                },
            }
            write_yaml(model_path, catalog)
            flow = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            flow["agent_models"]["code_evidence_checker"] = (
                "MiniMax-M3-prompt-json"
            )
            write_yaml(config_path, flow)

            config = load_annotate_config(config_path)

        code_profile = config.profile_for_role("code_evidence_checker")
        context_profile = config.profile_for_role("context_evidence_checker")
        self.assertEqual(code_profile.model, context_profile.model)
        self.assertEqual(code_profile.structured_output.strategy, "prompt_json")
        self.assertEqual(code_profile.structured_output.max_attempts, 3)
        self.assertEqual(context_profile.structured_output.strategy, "tool_strategy")
        self.assertEqual(context_profile.structured_output.max_attempts, 1)

    def test_runtime_requires_explicit_positive_run_controls(self) -> None:
        cases = [
            ("missing shard size", lambda runtime: runtime.pop("shard_size")),
            ("missing max workers", lambda runtime: runtime.pop("max_workers")),
            ("missing node timeout", lambda runtime: runtime.pop("node_timeout_seconds")),
            ("zero node timeout", lambda runtime: runtime.__setitem__("node_timeout_seconds", 0)),
            ("missing circuit breaker", lambda runtime: runtime.pop("circuit_breaker")),
            (
                "invalid circuit breaker rate",
                lambda runtime: runtime["circuit_breaker"].__setitem__(
                    "total_error_rate",
                    1.1,
                ),
            ),
            (
                "sample timeout is not supported",
                lambda runtime: runtime.__setitem__("sample_timeout_seconds", 1800),
            ),
        ]
        for name, mutate in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp_dir:
                config_path = write_config_tree(Path(tmp_dir))
                payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
                mutate(payload["runtime"])
                write_yaml(config_path, payload)
                with self.assertRaises(ValueError):
                    load_annotate_config(config_path)

    def test_active_model_transport_budget_must_fit_node_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            config_path = write_config_tree(root)
            model_path = root / "models.yaml"
            payload = model_catalog_payload()
            payload["models"]["MiniMax-M3"]["request_timeout_seconds"] = 150
            payload["models"]["MiniMax-M3"]["transport_retries"] = 1
            write_yaml(model_path, payload)

            with self.assertRaisesRegex(ValueError, "HTTP transport budget"):
                load_annotate_config(config_path)

    def test_structured_output_requires_positive_unified_attempt_budget(self) -> None:
        for value in [None, 0]:
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp_dir:
                root = Path(tmp_dir)
                config_path = write_config_tree(root)
                model_path = root / "models.yaml"
                payload = model_catalog_payload()
                structured = payload["models"]["MiniMax-M3"]["structured_output"]
                if value is None:
                    structured.pop("max_attempts")
                else:
                    structured["max_attempts"] = value
                write_yaml(model_path, payload)

                with self.assertRaises(ValueError):
                    load_annotate_config(config_path)

    def test_observability_rejects_invalid_contracts(self) -> None:
        cases = [
            (
                "unknown field",
                lambda section: section.__setitem__("progress_interval", 30),
            ),
            (
                "zero status interval",
                lambda section: section.__setitem__("status_update_seconds", 0),
            ),
            (
                "short rate window",
                lambda section: section.__setitem__("rate_window_seconds", 30),
            ),
            (
                "excessive refresh",
                lambda section: section["terminal"].__setitem__(
                    "refresh_per_second", 21
                ),
            ),
            (
                "narrow bar",
                lambda section: section["terminal"].__setitem__("bar_width", 9),
            ),
        ]
        for name, mutate in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp_dir:
                config_path = write_config_tree(Path(tmp_dir))
                payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
                mutate(payload["observability"])
                write_yaml(config_path, payload)
                with self.assertRaises(ValueError):
                    load_annotate_config(config_path)

    def test_context_check_can_skip_profile_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            flow_path = root / "annotate.yaml"
            write_yaml(
                flow_path,
                flow_payload(
                    model_catalog_path=root / "missing-models.yaml",
                ),
            )

            config = load_annotate_config(flow_path, require_profile_files=False)

        self.assertEqual(config.model_profiles, {})
        self.assertEqual(config.api_profiles, {})
        self.assertEqual(config.agent_models["context_evidence_checker"], "MiniMax-M3")

    def test_flow_rejects_invalid_contracts(self) -> None:
        def add_model_defaults(payload: dict) -> None:
            payload["model_defaults"] = {"max_tokens": 4000}

        def remove_cwe_version(payload: dict) -> None:
            del payload["cwe"]["version"]

        def bind_unknown_model(payload: dict) -> None:
            payload["agent_models"]["code_evidence_checker"] = "missing-profile"

        cases = [
            ("model parameters belong in model catalog", add_model_defaults, None),
            (
                "CWE version is required",
                remove_cwe_version,
                "cwe is missing required keys",
            ),
            ("agent binding must reference a model", bind_unknown_model, None),
        ]
        for name, mutate, error in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp_dir:
                flow_path = write_config_tree(Path(tmp_dir))
                payload = yaml.safe_load(flow_path.read_text(encoding="utf-8"))
                mutate(payload)
                write_yaml(flow_path, payload)
                if error:
                    with self.assertRaisesRegex(ValueError, error):
                        load_annotate_config(flow_path)
                else:
                    with self.assertRaises(ValueError):
                        load_annotate_config(flow_path)

    def test_model_profile_rejects_invalid_contracts(self) -> None:
        def add_forbidden_key(key: str, value: object):
            return lambda payload: payload["models"]["kimi-k2.6"].__setitem__(
                key, value
            )

        def remove_max_concurrency(payload: dict) -> None:
            del payload["models"]["kimi-k2.6"]["max_concurrency"]

        def enable_thinking_tool_strategy(payload: dict) -> None:
            profile = payload["models"]["deepseek-v4-pro"]
            profile["structured_output"] = {
                "strategy": "tool_strategy",
                "max_attempts": 3,
            }
            profile["extra_body"] = {"thinking": {"type": "enabled"}}

        def add_legacy_validation_attempts(payload: dict) -> None:
            payload["models"]["deepseek-v4-pro"]["structured_output"] = {
                "strategy": "tool_strategy",
                "validation_attempts": 2,
                "max_attempts": 3,
            }

        def add_legacy_invalid_call_retries(payload: dict) -> None:
            payload["models"]["gpt-5.5"]["structured_output"][
                "invalid_tool_call_retries"
            ] = 2

        cases = [
            ("secret", add_forbidden_key("api_key", "forbidden-test-key"), None),
            ("inheritance", add_forbidden_key("extends", "base"), None),
            ("missing runtime limit", remove_max_concurrency, "max_concurrency"),
            (
                "legacy structured output key",
                add_forbidden_key("structured_output_strategy", "json_object"),
                "extra keys",
            ),
            (
                "tool strategy with thinking",
                enable_thinking_tool_strategy,
                "tool_strategy with thinking",
            ),
            (
                "legacy validation attempts",
                add_legacy_validation_attempts,
                "extra keys",
            ),
            (
                "legacy invalid-call retries",
                add_legacy_invalid_call_retries,
                "extra keys",
            ),
            ("unknown provider", add_forbidden_key("provider", "missing"), None),
        ]
        for name, mutate, error in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp_dir:
                root = Path(tmp_dir)
                config_path = write_config_tree(root)
                payload = model_catalog_payload()
                mutate(payload)
                write_yaml(root / "models.yaml", payload)
                if error:
                    with self.assertRaisesRegex(ValueError, error):
                        load_annotate_config(config_path)
                else:
                    with self.assertRaises(ValueError):
                        load_annotate_config(config_path)

    def test_unused_model_profile_can_keep_known_provider_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            config_path = write_config_tree(root)
            model_path = root / "models.yaml"
            payload = model_catalog_payload()
            payload["models"]["unused-thinking"] = {
                **payload["models"]["deepseek-v4-pro"],
                "structured_output": {
                    "strategy": "tool_strategy",
                    "max_attempts": 3,
                },
                "extra_body": {"thinking": {"type": "enabled"}},
            }
            write_yaml(model_path, payload)

            config = load_annotate_config(config_path)

        self.assertIn("unused-thinking", config.model_profiles)

    def test_cwe_index_path_can_be_overridden(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            config_path = write_config_tree(root)
            custom_index = root / "custom_cwe_index.json"
            payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            payload["cwe"]["index_path"] = str(custom_index)
            write_yaml(config_path, payload)

            config = load_annotate_config(config_path)

        self.assertEqual(config.cwe.index_path, custom_index)

    def test_tool_strategy_loads_unified_attempt_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            config_path = write_config_tree(root)
            model_path = root / "models.yaml"
            payload = model_catalog_payload()
            payload["models"]["deepseek-v4-pro"]["structured_output"] = {
                "strategy": "tool_strategy",
                "max_attempts": 3,
            }
            write_yaml(model_path, payload)

            config = load_annotate_config(config_path)

        self.assertEqual(
            config.model_profiles["deepseek-v4-pro"]
            .structured_output.max_attempts,
            3,
        )

    def test_api_mode_rejects_placeholder_base_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            model_path = root / "models.yaml"
            flow_path = root / "annotate.yaml"
            write_yaml(
                model_path,
                model_catalog_payload(
                    api_payload=api_profiles_payload(base_url="<OPENAI_COMPATIBLE_BASE_URL>")
                ),
            )
            write_yaml(
                flow_path,
                flow_payload(model_catalog_path=model_path),
            )

            with self.assertRaises(ValueError):
                load_annotate_config(flow_path, require_api_key_values=True)

    def test_api_profile_resolves_env_indirection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            model_path = root / "models.yaml"
            flow_path = root / "annotate.yaml"
            payload = model_catalog_payload()
            payload["providers"]["moonshot"].pop("api_key")
            payload["providers"]["moonshot"]["api_key_env"] = "DIAGVUL_TEST_API_KEY"
            write_yaml(model_path, payload)
            write_yaml(flow_path, flow_payload(model_catalog_path=model_path))

            with patch.dict("os.environ", {"DIAGVUL_TEST_API_KEY": "env-test-key"}):
                config = load_annotate_config(flow_path, require_api_key_values=True)
            self.assertEqual(
                config.api_profiles["moonshot"].api_key_value,
                "env-test-key",
            )
            self.assertEqual(
                config.api_profiles["moonshot"].api_key_source,
                "env:DIAGVUL_TEST_API_KEY",
            )


if __name__ == "__main__":
    unittest.main()
