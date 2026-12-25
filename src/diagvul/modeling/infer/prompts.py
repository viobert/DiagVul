from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tomllib
import yaml


PROMPT_LOCK_SCHEMA_V1 = "diagvul.prompt-lock.v1"
PROMPT_LOCK_SCHEMA_V2 = "diagvul.prompt-lock.v2"
SUPPORTED_PROMPT_LOCK_SCHEMAS = frozenset(
    {PROMPT_LOCK_SCHEMA_V1, PROMPT_LOCK_SCHEMA_V2}
)
PROMPT_ROLES = frozenset({"system", "user", "assistant"})
PROMPT_TRANSFORMS = frozenset(
    {"raw", "line_numbered", "line_numbered_unpadded"}
)
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
PLACEHOLDER_PATTERN = re.compile(r"\{\{[A-Za-z_][A-Za-z0-9_]*\}\}")


@dataclass(frozen=True)
class PromptMessage:
    role: str
    template_path: Path
    configured_path: str
    sha256: str
    template: str


@dataclass(frozen=True)
class PromptBinding:
    placeholder: str
    input_field: str
    transform: str


@dataclass(frozen=True)
class LineMapping:
    """Map one rendered code line back to its one-based source-code line."""

    rendered_line: int
    source_line: int


@dataclass(frozen=True)
class RenderedPrompt:
    messages: tuple[dict[str, str], ...]
    sha256: str
    source_line_count: int
    line_mapping: tuple[LineMapping, ...]
    binding: PromptBinding

    def as_chat_messages(self) -> list[dict[str, str]]:
        return [dict(message) for message in self.messages]


@dataclass(frozen=True)
class PromptLock:
    config_path: Path
    config_sha256: str
    schema_version: str
    name: str
    messages: tuple[PromptMessage, ...]
    binding: PromptBinding
    identity_sha256: str
    source_path: Path | None = None
    source_sha256: str | None = None

    def render(self, inputs: Mapping[str, str]) -> RenderedPrompt:
        return render_prompt(self, inputs)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _check_keys(
    value: Mapping[str, Any],
    *,
    location: str,
    required: set[str],
) -> None:
    missing = sorted(required - set(value))
    unknown = sorted(set(value) - required)
    if missing or unknown:
        raise ValueError(
            f"{location} keys mismatch: missing={missing}, unknown={unknown}"
        )


def _string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise TypeError(f"{location} must be a non-empty, trimmed string")
    return value


def _sha256(value: Any, location: str) -> str:
    result = _string(value, location)
    if not SHA256_PATTERN.fullmatch(result):
        raise ValueError(f"{location} must be a lowercase SHA-256 digest")
    return result


def _project_file(project_root: Path, raw: Any, location: str) -> tuple[Path, str]:
    configured = _string(raw, location)
    configured_path = Path(configured)
    if configured_path.is_absolute():
        raise ValueError(f"{location} must be project-relative")
    path = (project_root / configured_path).resolve()
    try:
        path.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(f"{location} must stay inside the project root") from exc
    if not path.is_file():
        raise FileNotFoundError(f"{location} does not exist: {path}")
    return path, configured_path.as_posix()


def _require_project_config(path: Path, project_root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(
            "prompt lock config must stay inside the project root"
        ) from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"prompt lock config not found: {resolved}")
    return resolved


def _binding_manifest(binding: PromptBinding) -> dict[str, str]:
    return {
        "placeholder": binding.placeholder,
        "input_field": binding.input_field,
        "transform": binding.transform,
    }


def _legacy_identity_manifest(
    *,
    schema_version: str,
    name: str,
    messages: Sequence[PromptMessage],
    binding: PromptBinding,
) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "name": name,
        "messages": [
            {
                "role": message.role,
                "template_path": message.configured_path,
                "sha256": message.sha256,
            }
            for message in messages
        ],
        "binding": _binding_manifest(binding),
    }


def _content_identity_manifest(
    *,
    schema_version: str,
    messages: Sequence[PromptMessage],
    binding: PromptBinding,
) -> dict[str, Any]:
    """Describe prompt semantics without coupling identity to file locations."""

    return {
        "schema_version": schema_version,
        "messages": [
            {"role": message.role, "sha256": message.sha256} for message in messages
        ],
        "binding": _binding_manifest(binding),
    }


def _load_legacy_messages(
    raw: Mapping[str, Any], project_root: Path
) -> list[PromptMessage]:
    raw_messages = raw["messages"]
    if not isinstance(raw_messages, list) or not raw_messages:
        raise TypeError("messages must be a non-empty array of tables")
    messages: list[PromptMessage] = []
    for index, value in enumerate(raw_messages):
        location = f"messages[{index}]"
        if not isinstance(value, dict):
            raise TypeError(f"{location} must be a table")
        _check_keys(
            value,
            location=location,
            required={"role", "template_path", "sha256"},
        )
        role = _string(value["role"], f"{location}.role")
        if role not in PROMPT_ROLES:
            raise ValueError(f"{location}.role must be one of {sorted(PROMPT_ROLES)!r}")
        template_path, configured_path = _project_file(
            project_root,
            value["template_path"],
            f"{location}.template_path",
        )
        expected_sha256 = _sha256(value["sha256"], f"{location}.sha256")
        actual_sha256 = file_sha256(template_path)
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"{location} template SHA-256 mismatch: "
                f"expected={expected_sha256}, actual={actual_sha256}"
            )
        template = template_path.read_text(encoding="utf-8").strip()
        if not template:
            raise ValueError(f"{location} template must not be empty")
        messages.append(
            PromptMessage(
                role=role,
                template_path=template_path,
                configured_path=configured_path,
                sha256=expected_sha256,
                template=template,
            )
        )
    return messages


def _load_yaml_messages(source_path: Path, configured_path: str) -> list[PromptMessage]:
    try:
        raw_messages = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f"invalid prompt messages YAML: {source_path}: {exc}") from exc
    if not isinstance(raw_messages, list) or not raw_messages:
        raise TypeError("prompt messages YAML must be a non-empty array")

    messages: list[PromptMessage] = []
    for index, value in enumerate(raw_messages):
        location = f"messages[{index}]"
        if not isinstance(value, dict):
            raise TypeError(f"{location} must be a mapping")
        _check_keys(value, location=location, required={"role", "content"})
        role = _string(value["role"], f"{location}.role")
        if role not in PROMPT_ROLES:
            raise ValueError(f"{location}.role must be one of {sorted(PROMPT_ROLES)!r}")
        template = _string(value["content"], f"{location}.content")
        messages.append(
            PromptMessage(
                role=role,
                template_path=source_path,
                configured_path=configured_path,
                sha256=text_sha256(template),
                template=template,
            )
        )
    return messages


def load_prompt_lock(path: Path, project_root: Path) -> PromptLock:
    project_root = project_root.resolve()
    if not project_root.is_dir():
        raise NotADirectoryError(f"project root not found: {project_root}")
    path = _require_project_config(path, project_root)
    try:
        with path.open("rb") as handle:
            raw = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"invalid prompt lock TOML: {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise TypeError("prompt lock must be a TOML table")
    schema_version = _string(raw.get("schema_version"), "schema_version")
    if schema_version not in SUPPORTED_PROMPT_LOCK_SCHEMAS:
        raise ValueError(
            "unsupported prompt lock schema: "
            f"expected one of={sorted(SUPPORTED_PROMPT_LOCK_SCHEMAS)!r}, "
            f"actual={schema_version!r}"
        )
    required_keys = (
        {"schema_version", "name", "messages", "binding"}
        if schema_version == PROMPT_LOCK_SCHEMA_V1
        else {"schema_version", "name", "source", "binding"}
    )
    _check_keys(raw, location="prompt lock", required=required_keys)
    name = _string(raw["name"], "name")

    source_path: Path | None = None
    source_sha256: str | None = None
    if schema_version == PROMPT_LOCK_SCHEMA_V1:
        messages = _load_legacy_messages(raw, project_root)
    else:
        raw_source = raw["source"]
        if not isinstance(raw_source, dict):
            raise TypeError("source must be a table")
        _check_keys(
            raw_source,
            location="source",
            required={"path", "sha256"},
        )
        source_path, configured_path = _project_file(
            project_root,
            raw_source["path"],
            "source.path",
        )
        source_sha256 = _sha256(raw_source["sha256"], "source.sha256")
        actual_sha256 = file_sha256(source_path)
        if actual_sha256 != source_sha256:
            raise ValueError(
                "prompt source SHA-256 mismatch: "
                f"expected={source_sha256}, actual={actual_sha256}"
            )
        messages = _load_yaml_messages(source_path, configured_path)
    if messages[-1].role != "user":
        raise ValueError("the final prompt message must have role='user'")

    raw_binding = raw["binding"]
    if not isinstance(raw_binding, dict):
        raise TypeError("binding must be a table")
    _check_keys(
        raw_binding,
        location="binding",
        required={"placeholder", "input_field", "transform"},
    )
    binding = PromptBinding(
        placeholder=_string(raw_binding["placeholder"], "binding.placeholder"),
        input_field=_string(raw_binding["input_field"], "binding.input_field"),
        transform=_string(raw_binding["transform"], "binding.transform"),
    )
    if not PLACEHOLDER_PATTERN.fullmatch(binding.placeholder):
        raise ValueError("binding.placeholder must use the exact '{{identifier}}' form")
    if binding.transform not in PROMPT_TRANSFORMS:
        raise ValueError(
            f"binding.transform must be one of {sorted(PROMPT_TRANSFORMS)!r}"
        )
    discovered_placeholders = [
        match.group(0)
        for message in messages
        for match in PLACEHOLDER_PATTERN.finditer(message.template)
    ]
    if discovered_placeholders != [binding.placeholder]:
        raise ValueError(
            "prompt templates must contain exactly the configured placeholder once: "
            f"configured={binding.placeholder!r}, found={discovered_placeholders!r}"
        )

    manifest = (
        _legacy_identity_manifest(
            schema_version=schema_version,
            name=name,
            messages=messages,
            binding=binding,
        )
        if schema_version == PROMPT_LOCK_SCHEMA_V1
        else _content_identity_manifest(
            schema_version=schema_version,
            messages=messages,
            binding=binding,
        )
    )
    return PromptLock(
        config_path=path,
        config_sha256=file_sha256(path),
        schema_version=schema_version,
        name=name,
        messages=tuple(messages),
        binding=binding,
        identity_sha256=canonical_json_sha256(manifest),
        source_path=source_path,
        source_sha256=source_sha256,
    )


def _render_bound_value(value: str, transform: str) -> tuple[str, int]:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("bound prompt input must be a non-empty string")
    lines = value.splitlines()
    if not lines:
        raise ValueError("bound prompt input must contain at least one source line")
    if transform == "raw":
        return value, len(lines)
    if transform == "line_numbered_unpadded":
        rendered = "\n".join(
            f"{line_number} | {line}"
            for line_number, line in enumerate(lines, start=1)
        )
        return rendered, len(lines)
    if transform != "line_numbered":
        raise ValueError(f"unsupported prompt transform: {transform!r}")
    width = max(3, len(str(len(lines))))
    rendered = "\n".join(
        f"{line_number:0{width}d} | {line}"
        for line_number, line in enumerate(lines, start=1)
    )
    return rendered, len(lines)


def render_prompt(
    prompt: PromptLock,
    inputs: Mapping[str, str],
) -> RenderedPrompt:
    if not isinstance(inputs, Mapping):
        raise TypeError("prompt inputs must be a mapping")
    if prompt.binding.input_field not in inputs:
        raise KeyError(f"prompt input is missing field {prompt.binding.input_field!r}")
    raw_value = inputs[prompt.binding.input_field]
    rendered_value, source_line_count = _render_bound_value(
        raw_value,
        prompt.binding.transform,
    )
    messages = tuple(
        {
            "role": message.role,
            "content": message.template.replace(
                prompt.binding.placeholder,
                rendered_value,
            ),
        }
        for message in prompt.messages
    )
    message_payload = [dict(message) for message in messages]
    return RenderedPrompt(
        messages=messages,
        sha256=canonical_json_sha256(message_payload),
        source_line_count=source_line_count,
        line_mapping=tuple(
            LineMapping(rendered_line=line_number, source_line=line_number)
            for line_number in range(1, source_line_count + 1)
        ),
        binding=prompt.binding,
    )
