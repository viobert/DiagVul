from __future__ import annotations

import hashlib
import json
import os
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from diagvul.common.resources import resource_path

from .transport import ANTHROPIC_MESSAGES, OPENAI_CHAT_COMPLETIONS


CONFIG_SCHEMA = "diagvul.gptge-inference-run.v1"
MULTI_ISSUE_PROFILE = "structured_vulnerability_multi_issue_v1"
FIXED_REFERENCE_PROFILE = "structured_vulnerability_fixed_reference_v1"
ISSUE_MATCHING_PROFILES = {MULTI_ISSUE_PROFILE, FIXED_REFERENCE_PROFILE}
_ENV_PATTERN = re.compile(r"\$\{([A-Z][A-Z0-9_]*)\}")


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def implementation_sources() -> dict[str, Path]:
    """Keep the runtime contract and its source snapshot bound to the same files."""
    inference_root = Path(__file__).resolve().parent
    sources = {path.name: path for path in sorted(inference_root.glob("*.py"))}
    for name in ("modeling/eval/metrics/__init__.py", "modeling/eval/metrics/binary.py"):
        sources[name] = inference_root.parent / name
    return sources


def _expand_env(value: Any, *, location: str) -> Any:
    if isinstance(value, str):
        missing: set[str] = set()

        def replace(match: re.Match[str]) -> str:
            name = match.group(1)
            resolved = os.environ.get(name)
            if resolved is None:
                missing.add(name)
                return match.group(0)
            return resolved

        result = _ENV_PATTERN.sub(replace, value)
        if missing:
            raise ValueError(
                f"{location}: missing environment variables {sorted(missing)}"
            )
        return result
    if isinstance(value, list):
        return [
            _expand_env(item, location=f"{location}[{index}]")
            for index, item in enumerate(value)
        ]
    if isinstance(value, dict):
        return {
            key: _expand_env(item, location=f"{location}.{key}")
            for key, item in value.items()
        }
    return value


def _mapping(value: Any, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{location}: expected mapping")
    return value


def _require(mapping: dict[str, Any], key: str, location: str) -> Any:
    if key not in mapping:
        raise ValueError(f"{location}: missing required key {key!r}")
    return mapping[key]


@dataclass(frozen=True, slots=True)
class RunConfig:
    source_path: Path
    project_root: Path
    raw: dict[str, Any]

    @property
    def task(self) -> str:
        return str(self.raw["task"])

    @property
    def provider(self) -> dict[str, Any]:
        return self.raw["provider"]

    @property
    def dataset(self) -> dict[str, Any]:
        return self.raw["dataset"]

    @property
    def prompt(self) -> dict[str, Any]:
        return self.raw["prompt"]

    @property
    def protocol(self) -> dict[str, Any]:
        return self.raw["protocol"]

    @property
    def output_root(self) -> Path:
        value = Path(str(self.raw["output_root"]))
        return value if value.is_absolute() else self.project_root / value

    def path(self, value: str) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        if path.parts and path.parts[0] in {"configs", "prompts"}:
            return resource_path(path.as_posix())
        return self.project_root / path

    def effective_contract(
        self,
        *,
        run_id: str,
        smoke_count: int | None,
        concurrency: int | None,
    ) -> dict[str, Any]:
        contract = deepcopy(self.raw)
        contract["run_id"] = run_id
        contract["implementation"] = {
            "runtime": "diagvul.inference.runtime.v1",
            "source_files": {
                name: sha256_file(path) for name, path in implementation_sources().items()
            },
        }
        contract["selection"] = (
            {"kind": "deterministic_smoke", "count": smoke_count}
            if smoke_count is not None
            else {"kind": "configured_formal_scope"}
        )
        if concurrency is not None:
            contract["provider"]["max_concurrency"] = concurrency
        return contract


def load_config(path: Path, *, project_root: Path) -> RunConfig:
    env_path = project_root / "env" / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)
    raw_loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw = _mapping(_expand_env(raw_loaded, location=str(path)), str(path))
    if raw.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError(
            f"{path}: schema_version must equal {CONFIG_SCHEMA!r}"
        )
    allowed_tasks = {"binary_semantic", "structured_vulnerability"}
    if raw.get("task") not in allowed_tasks:
        raise ValueError(f"{path}: task must be one of {sorted(allowed_tasks)}")
    for key in ("run_id", "output_root", "provider", "dataset", "prompt", "protocol"):
        _require(raw, key, str(path))
    provider = _mapping(raw["provider"], f"{path}.provider")
    for key in (
        "base_url",
        "api_key_env",
        "model",
        "wire_protocol",
        "timeout_seconds",
        "max_concurrency",
        "max_attempts",
        "retry_base_seconds",
        "retry_max_seconds",
    ):
        _require(provider, key, f"{path}.provider")
    concurrency = provider["max_concurrency"]
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise ValueError(f"{path}.provider.max_concurrency must be a positive integer")
    if concurrency > 512:
        raise ValueError(f"{path}.provider.max_concurrency must be <= 512")
    wire_protocol = provider["wire_protocol"]
    if wire_protocol not in {OPENAI_CHAT_COMPLETIONS, ANTHROPIC_MESSAGES}:
        raise ValueError(
            f"{path}.provider.wire_protocol must be one of "
            f"{sorted([OPENAI_CHAT_COMPLETIONS, ANTHROPIC_MESSAGES])}"
        )
    if wire_protocol == ANTHROPIC_MESSAGES:
        anthropic_version = _require(
            provider,
            "anthropic_version",
            f"{path}.provider",
        )
        if not isinstance(anthropic_version, str) or re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}", anthropic_version
        ) is None:
            raise ValueError(
                f"{path}.provider.anthropic_version must use YYYY-MM-DD"
            )
    api_key_env = provider["api_key_env"]
    if not isinstance(api_key_env, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", api_key_env):
        raise ValueError(f"{path}.provider.api_key_env is invalid")
    dataset = _mapping(raw["dataset"], f"{path}.dataset")
    for key in ("path", "split", "fingerprint", "rows"):
        _require(dataset, key, f"{path}.dataset")
    prompt = _mapping(raw["prompt"], f"{path}.prompt")
    for key in ("path", "sha256", "transform"):
        _require(prompt, key, f"{path}.prompt")
    if raw["task"] == "structured_vulnerability":
        for key in ("correction_prompt", "cohort_manifest"):
            _require(raw, key, str(path))
    protocol = _mapping(raw["protocol"], f"{path}.protocol")
    if "stop_on_invalid_prediction" in protocol and type(protocol["stop_on_invalid_prediction"]) is not bool:
        raise ValueError(f"{path}.protocol.stop_on_invalid_prediction must be bool")
    generation = _mapping(
        _require(protocol, "generation", f"{path}.protocol"),
        f"{path}.protocol.generation",
    )
    max_completion_tokens = _require(
        generation,
        "max_completion_tokens",
        f"{path}.protocol.generation",
    )
    if (
        isinstance(max_completion_tokens, bool)
        or not isinstance(max_completion_tokens, int)
        or max_completion_tokens < 1
    ):
        raise ValueError(
            f"{path}.protocol.generation.max_completion_tokens must be a positive integer"
        )
    if generation.get("n", 1) != 1:
        raise ValueError(f"{path}.protocol.generation.n must equal 1")
    if wire_protocol == ANTHROPIC_MESSAGES:
        unsupported = sorted(
            key
            for key in (
                "temperature",
                "top_p",
                "presence_penalty",
                "frequency_penalty",
                "reasoning_effort",
                "max_tokens_parameter",
            )
            if key in generation
        )
        if unsupported:
            raise ValueError(
                f"{path}.protocol.generation fields are not valid for "
                f"Anthropic Messages: {unsupported}"
            )
        if generation.get("logprobs") not in {None, False}:
            raise ValueError(
                f"{path}.protocol.generation.logprobs must be false for Anthropic Messages"
            )
        thinking = _mapping(
            _require(
                generation,
                "thinking",
                f"{path}.protocol.generation",
            ),
            f"{path}.protocol.generation.thinking",
        )
        if thinking != {"type": "disabled"}:
            raise ValueError(
                f"{path}.protocol.generation.thinking must equal "
                "{'type': 'disabled'} for the frozen comparable protocol"
            )
        stop_sequences = generation.get("stop_sequences")
        if stop_sequences is not None and raw["task"] != "binary_semantic":
            raise ValueError(
                f"{path}.protocol.generation.stop_sequences is only valid for "
                "the Anthropic binary task"
            )
    return RunConfig(
        source_path=path.resolve(),
        project_root=project_root.resolve(),
        raw=raw,
    )
