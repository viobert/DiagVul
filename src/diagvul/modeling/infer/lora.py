"""Fail-closed validation for the PEFT LoRA adapters used by diagvul.

The manifest created here is an identity record, not a discovery mechanism.  A
caller must freeze the manifest SHA-256 in its run contract and provide that
digest again when validating an adapter before serving it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


MANIFEST_SCHEMA_VERSION = "diagvul.peft-lora-manifest.v1"
EXPECTED_RANK = 16
EXPECTED_TENSOR_COUNT = 496
EXPECTED_MODULE_COUNT = 248
EXPECTED_TARGET_MODULE_COUNT = 12
EXPECTED_RUNTIME_WRAPPER_COUNT = 152
PACKED_LORA_TARGETS = {
    "q_proj": "qkv_proj",
    "k_proj": "qkv_proj",
    "v_proj": "qkv_proj",
    "gate_proj": "gate_up_proj",
    "up_proj": "gate_up_proj",
    "in_proj_qkv": "in_proj_qkvz",
    "in_proj_z": "in_proj_qkvz",
    "in_proj_b": "in_proj_ba",
    "in_proj_a": "in_proj_ba",
}
EXPECTED_WRAPPER_TARGET_COUNTS = {
    "qkv_proj": 8,
    "o_proj": 8,
    "gate_up_proj": 32,
    "down_proj": 32,
    "in_proj_qkvz": 24,
    "in_proj_ba": 24,
    "out_proj": 24,
}
EXPECTED_WRAPPER_CONSTITUENTS = {
    "qkv_proj": frozenset({"q_proj", "k_proj", "v_proj"}),
    "o_proj": frozenset({"o_proj"}),
    "gate_up_proj": frozenset({"gate_proj", "up_proj"}),
    "down_proj": frozenset({"down_proj"}),
    "in_proj_qkvz": frozenset({"in_proj_qkv", "in_proj_z"}),
    "in_proj_ba": frozenset({"in_proj_a", "in_proj_b"}),
    "out_proj": frozenset({"out_proj"}),
}
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
LORA_TENSOR_PATTERN = re.compile(
    r"^base_model\.model\.(?P<module>.+)\.lora_(?P<side>A|B)\.weight$"
)
SUPPORTED_FLOAT_DTYPES = frozenset({"bfloat16", "float16", "float32"})
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


@dataclass(frozen=True)
class TensorMetadata:
    dtype: str
    shape: tuple[int, ...]
    finite: bool


@dataclass(frozen=True)
class AdapterValidation:
    manifest_sha256: str
    adapter_config_sha256: str
    adapter_model_sha256: str
    base_index_sha256: str
    rank: int
    tensor_count: int
    module_count: int
    target_module_count: int
    matched_base_modules: int
    tensor_dtype: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _load_json(path: Path, location: str) -> Any:
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{location} is not UTF-8: {path}") from exc
    try:
        return json.loads(
            raw,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_json_constant,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{location} is not valid JSON: {path}: {exc}") from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(path: Path, location: str, *, forbid_symlink: bool) -> tuple[int, ...]:
    try:
        info = path.lstat()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{location} not found: {path}") from exc
    if forbid_symlink and stat.S_ISLNK(info.st_mode):
        raise ValueError(f"{location} must not be a symlink: {path}")
    if stat.S_ISLNK(info.st_mode):
        info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{location} must be a regular file: {path}")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def _file_record(path: Path, relative_path: str, location: str) -> dict[str, Any]:
    before = _identity(path, location, forbid_symlink=True)
    digest = _sha256(path)
    after = _identity(path, location, forbid_symlink=True)
    if before != after:
        raise RuntimeError(f"{location} changed while hashing: {path}")
    return {"path": relative_path, "size": before[2], "sha256": digest}


def _require_object(value: Any, fields: set[str], location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{location} must be an object")
    actual = set(value)
    if actual != fields:
        raise ValueError(
            f"{location} fields changed: missing={sorted(fields - actual)}, "
            f"unknown={sorted(actual - fields)}"
        )
    return value


def _require_sha256(value: Any, location: str) -> str:
    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{location} must be a lowercase SHA-256")
    return value


def _require_non_negative_integer(value: Any, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TypeError(f"{location} must be a non-negative integer")
    return value


def _validate_file_record(
    value: Any,
    expected_path: str,
    actual_path: Path,
    location: str,
) -> dict[str, Any]:
    record = _require_object(value, {"path", "size", "sha256"}, location)
    if record["path"] != expected_path:
        raise ValueError(
            f"{location}.path must be {expected_path!r}, got {record['path']!r}"
        )
    expected_size = _require_non_negative_integer(record["size"], f"{location}.size")
    expected_sha = _require_sha256(record["sha256"], f"{location}.sha256")
    actual = _file_record(actual_path, expected_path, location)
    if actual["size"] != expected_size:
        raise ValueError(
            f"{location} size mismatch: expected={expected_size}, "
            f"actual={actual['size']}"
        )
    if actual["sha256"] != expected_sha:
        raise ValueError(
            f"{location} SHA-256 mismatch: expected={expected_sha}, "
            f"actual={actual['sha256']}"
        )
    return actual


def _validate_adapter_config(value: Any) -> tuple[int, tuple[str, ...]]:
    if not isinstance(value, Mapping):
        raise TypeError("adapter_config.json must contain an object")
    if value.get("peft_type") != "LORA":
        raise ValueError("adapter_config.peft_type must be LORA")
    if value.get("task_type") != "CAUSAL_LM":
        raise ValueError("adapter_config.task_type must be CAUSAL_LM")
    rank = value.get("r")
    if isinstance(rank, bool) or not isinstance(rank, int):
        raise TypeError("adapter_config.r must be an integer")
    if rank != EXPECTED_RANK:
        raise ValueError(
            f"adapter_config.r must be {EXPECTED_RANK}, got {rank!r}"
        )
    rank_pattern = value.get("rank_pattern")
    if rank_pattern not in (None, {}):
        raise ValueError(
            "adapter_config.rank_pattern must be empty; rank overrides are forbidden"
        )
    raw_targets = value.get("target_modules")
    if not isinstance(raw_targets, list) or not all(
        isinstance(item, str) and item for item in raw_targets
    ):
        raise TypeError(
            "adapter_config.target_modules must be a list of non-empty strings"
        )
    if len(raw_targets) != EXPECTED_TARGET_MODULE_COUNT:
        raise ValueError(
            "adapter_config.target_modules must contain exactly "
            f"{EXPECTED_TARGET_MODULE_COUNT} entries, got {len(raw_targets)}"
        )
    if len(set(raw_targets)) != len(raw_targets):
        raise ValueError("adapter_config.target_modules must be unique")
    if any("." in target for target in raw_targets):
        raise ValueError(
            "adapter_config.target_modules entries must be leaf module names"
        )
    return rank, tuple(sorted(raw_targets))


def _normalize_dtype(value: Any) -> str:
    result = str(value)
    if result.startswith("torch."):
        result = result.removeprefix("torch.")
    return result


def _load_tensor_metadata(path: Path) -> dict[str, TensorMetadata]:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError(
            "safetensors is required to validate adapter_model.safetensors"
        ) from exc

    result: dict[str, TensorMetadata] = {}
    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            keys = list(handle.keys())
            if len(keys) != len(set(keys)):
                raise ValueError("adapter safetensors contains duplicate tensor names")
            for name in keys:
                tensor = handle.get_tensor(name)
                dtype = _normalize_dtype(tensor.dtype)
                if dtype not in SUPPORTED_FLOAT_DTYPES:
                    raise ValueError(
                        f"adapter tensor {name!r} has unsupported dtype {dtype!r}"
                    )
                shape = tuple(int(dimension) for dimension in tensor.shape)
                if len(shape) != 2 or any(dimension <= 0 for dimension in shape):
                    raise ValueError(
                        f"adapter tensor {name!r} must be a non-empty matrix, "
                        f"got {shape}"
                    )
                finite = bool(tensor.isfinite().all().item())
                result[name] = TensorMetadata(dtype=dtype, shape=shape, finite=finite)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"cannot read adapter safetensors {path}: {exc}") from exc
    return result


def _base_weight_names(value: Any) -> set[str]:
    root = _require_object(value, {"metadata", "weight_map"}, "base model index")
    weight_map = root["weight_map"]
    if not isinstance(weight_map, Mapping) or not weight_map:
        raise TypeError("base model index weight_map must be a non-empty object")
    names: set[str] = set()
    for name, shard in weight_map.items():
        if not isinstance(name, str) or not name:
            raise TypeError("base model index contains an invalid tensor name")
        if not isinstance(shard, str) or not shard:
            raise TypeError(f"base model index shard for {name!r} is invalid")
        names.add(name)
        # The audited text-only view intentionally reuses the original
        # multimodal shard index.  Qwen3.5ForCausalLM removes the
        # ``language_model`` wrapper while keeping the same language tensors.
        if name.startswith("model.language_model."):
            names.add("model." + name.removeprefix("model.language_model."))
    return names


def _validate_tensor_inventory(
    tensors: Mapping[str, TensorMetadata],
    target_modules: Sequence[str],
    base_names: set[str],
    expected_dtype: str | None,
) -> tuple[str, int]:
    if len(tensors) != EXPECTED_TENSOR_COUNT:
        raise ValueError(
            f"adapter must contain {EXPECTED_TENSOR_COUNT} tensors, got {len(tensors)}"
        )
    modules: dict[str, dict[str, TensorMetadata]] = {}
    for name, metadata in tensors.items():
        match = LORA_TENSOR_PATTERN.fullmatch(name)
        if match is None:
            raise ValueError(f"non-standard PEFT LoRA tensor name: {name!r}")
        normalized_module = match.group("module")
        side = match.group("side")
        pair = modules.setdefault(normalized_module, {})
        if side in pair:
            raise ValueError(
                f"duplicate LoRA {side} tensor for normalized module "
                f"{normalized_module!r}"
            )
        pair[side] = metadata

    if len(modules) != EXPECTED_MODULE_COUNT:
        raise ValueError(
            f"adapter must contain {EXPECTED_MODULE_COUNT} A/B modules, "
            f"got {len(modules)}"
        )
    _validate_runtime_wrapper_inventory(set(modules))

    configured_targets = set(target_modules)
    observed_targets: set[str] = set()
    dtypes: set[str] = set()
    matched = 0
    for module, pair in modules.items():
        if set(pair) != {"A", "B"}:
            raise ValueError(
                f"LoRA module {module!r} does not contain exactly one A/B pair"
            )
        leaf = module.rsplit(".", 1)[-1]
        if leaf not in configured_targets:
            raise ValueError(
                f"LoRA module {module!r} is absent from adapter_config.target_modules"
            )
        observed_targets.add(leaf)
        a_tensor = pair["A"]
        b_tensor = pair["B"]
        if not a_tensor.finite or not b_tensor.finite:
            raise ValueError(f"LoRA module {module!r} contains NaN or infinity")
        if a_tensor.shape[0] != EXPECTED_RANK:
            raise ValueError(
                f"LoRA A rank mismatch for {module!r}: shape={a_tensor.shape}"
            )
        if b_tensor.shape[1] != EXPECTED_RANK:
            raise ValueError(
                f"LoRA B rank mismatch for {module!r}: shape={b_tensor.shape}"
            )
        dtypes.update((a_tensor.dtype, b_tensor.dtype))
        base_weight = f"{module}.weight"
        if base_weight not in base_names:
            raise ValueError(
                "normalized LoRA module does not match the text-only base index: "
                f"{base_weight!r}"
            )
        matched += 1

    if observed_targets != configured_targets:
        raise ValueError(
            "adapter target-module coverage mismatch: "
            f"missing={sorted(configured_targets - observed_targets)}, "
            f"unknown={sorted(observed_targets - configured_targets)}"
        )
    if len(dtypes) != 1:
        raise ValueError(f"adapter tensors must use one dtype, got {sorted(dtypes)}")
    dtype = next(iter(dtypes))
    if dtype not in SUPPORTED_FLOAT_DTYPES:
        raise ValueError(f"unsupported adapter tensor dtype: {dtype!r}")
    if expected_dtype is not None and dtype != expected_dtype:
        raise ValueError(
            f"adapter tensor dtype mismatch: expected={expected_dtype}, actual={dtype}"
        )
    if matched != EXPECTED_MODULE_COUNT:
        raise AssertionError("internal base-module match count drift")
    return dtype, matched


def _validate_runtime_wrapper_inventory(modules: set[str]) -> None:
    wrappers: dict[str, set[str]] = {}
    wrapper_target_counts: dict[str, int] = {}
    for module in modules:
        parent, separator, leaf = module.rpartition(".")
        if not separator or not parent or not leaf:
            raise ValueError(f"invalid normalized LoRA module path: {module!r}")
        wrapper_target = PACKED_LORA_TARGETS.get(leaf, leaf)
        if wrapper_target not in EXPECTED_WRAPPER_CONSTITUENTS:
            raise ValueError(
                f"LoRA target {leaf!r} has no audited vLLM runtime wrapper"
            )
        wrapper = f"{parent}.{wrapper_target}"
        wrappers.setdefault(wrapper, set()).add(leaf)

    if len(wrappers) != EXPECTED_RUNTIME_WRAPPER_COUNT:
        raise ValueError(
            "LoRA runtime wrapper count mismatch: "
            f"expected={EXPECTED_RUNTIME_WRAPPER_COUNT}, actual={len(wrappers)}"
        )
    for wrapper, constituents in wrappers.items():
        wrapper_target = wrapper.rsplit(".", 1)[-1]
        expected_constituents = EXPECTED_WRAPPER_CONSTITUENTS[wrapper_target]
        if constituents != expected_constituents:
            raise ValueError(
                "LoRA packed runtime wrapper coverage mismatch: "
                f"wrapper={wrapper!r}, expected={sorted(expected_constituents)}, "
                f"actual={sorted(constituents)}"
            )
        wrapper_target_counts[wrapper_target] = (
            wrapper_target_counts.get(wrapper_target, 0) + 1
        )
    if wrapper_target_counts != EXPECTED_WRAPPER_TARGET_COUNTS:
        raise ValueError(
            "LoRA runtime wrapper target distribution mismatch: "
            f"expected={EXPECTED_WRAPPER_TARGET_COUNTS}, "
            f"actual={wrapper_target_counts}"
        )


def _inspect_adapter(
    adapter_dir: Path,
    base_index_path: Path,
    expected_dtype: str | None,
) -> tuple[str, int, str, str]:
    config_path = adapter_dir / ADAPTER_FILES[0]
    model_path = adapter_dir / ADAPTER_FILES[1]
    config_identity = _identity(config_path, "adapter config", forbid_symlink=True)
    model_identity = _identity(model_path, "adapter model", forbid_symlink=True)
    base_identity = _identity(base_index_path, "base model index", forbid_symlink=False)

    rank, targets = _validate_adapter_config(_load_json(config_path, "adapter config"))
    base_names = _base_weight_names(_load_json(base_index_path, "base model index"))
    tensors = _load_tensor_metadata(model_path)
    dtype, matched = _validate_tensor_inventory(
        tensors, targets, base_names, expected_dtype
    )

    if config_identity != _identity(config_path, "adapter config", forbid_symlink=True):
        raise RuntimeError("adapter config changed during validation")
    if model_identity != _identity(model_path, "adapter model", forbid_symlink=True):
        raise RuntimeError("adapter model changed during validation")
    if base_identity != _identity(
        base_index_path, "base model index", forbid_symlink=False
    ):
        raise RuntimeError("base model index changed during validation")
    return dtype, matched, _sha256(config_path), _sha256(model_path)


def _invariants(dtype: str) -> dict[str, Any]:
    return {
        "rank": EXPECTED_RANK,
        "tensor_count": EXPECTED_TENSOR_COUNT,
        "module_count": EXPECTED_MODULE_COUNT,
        "target_module_count": EXPECTED_TARGET_MODULE_COUNT,
        "tensor_dtype": dtype,
    }


def create_adapter_manifest(
    adapter_dir: Path,
    base_index_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Validate an adapter and create a new identity manifest without overwriting."""

    adapter_dir = adapter_dir.resolve()
    base_index_path = base_index_path.resolve()
    output_path = output_path.resolve()
    if not adapter_dir.is_dir():
        raise NotADirectoryError(f"adapter directory not found: {adapter_dir}")
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"refusing to overwrite adapter manifest: {output_path}")
    if not output_path.parent.is_dir():
        raise NotADirectoryError(
            f"adapter manifest parent directory not found: {output_path.parent}"
        )

    dtype, matched, _, _ = _inspect_adapter(adapter_dir, base_index_path, None)
    if matched != EXPECTED_MODULE_COUNT:
        raise AssertionError("internal base match count drift")
    files = [
        _file_record(adapter_dir / name, name, f"adapter file {name}")
        for name in ADAPTER_FILES
    ]
    base_record = _file_record(
        base_index_path,
        "model.safetensors.index.json",
        "base model index",
    )
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "adapter_type": "PEFT_LORA",
        "base_model_index": base_record,
        "files": files,
        "invariants": _invariants(dtype),
    }
    payload = (
        json.dumps(
            manifest,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(output_path, flags, 0o644)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            output_path.unlink()
        except FileNotFoundError:
            pass
        raise
    return {
        "manifest_path": str(output_path),
        "manifest_sha256": hashlib.sha256(payload).hexdigest(),
        **_invariants(dtype),
        "matched_base_modules": matched,
    }


def validate_peft_adapter(
    adapter_dir: Path,
    manifest_path: Path,
    expected_manifest_sha256: str,
    base_index_path: Path,
) -> AdapterValidation:
    """Validate identity, PEFT structure, tensors, and text-only base matching."""

    expected_manifest_sha256 = _require_sha256(
        expected_manifest_sha256, "expected manifest SHA-256"
    )
    adapter_dir = adapter_dir.resolve()
    manifest_path = manifest_path.resolve()
    base_index_path = base_index_path.resolve()
    if not adapter_dir.is_dir():
        raise NotADirectoryError(f"adapter directory not found: {adapter_dir}")

    manifest_before = _identity(manifest_path, "adapter manifest", forbid_symlink=True)
    manifest_sha = _sha256(manifest_path)
    if manifest_sha != expected_manifest_sha256:
        raise ValueError(
            "adapter manifest SHA-256 mismatch: "
            f"expected={expected_manifest_sha256}, actual={manifest_sha}"
        )
    manifest = _require_object(
        _load_json(manifest_path, "adapter manifest"),
        {
            "schema_version",
            "adapter_type",
            "base_model_index",
            "files",
            "invariants",
        },
        "adapter manifest",
    )
    if manifest["schema_version"] != MANIFEST_SCHEMA_VERSION:
        raise ValueError("adapter manifest schema version changed")
    if manifest["adapter_type"] != "PEFT_LORA":
        raise ValueError("adapter manifest type must be PEFT_LORA")

    raw_files = manifest["files"]
    if not isinstance(raw_files, list) or len(raw_files) != len(ADAPTER_FILES):
        raise ValueError("adapter manifest must contain exactly two file records")
    actual_records = [
        _validate_file_record(
            raw_files[index],
            name,
            adapter_dir / name,
            f"adapter manifest files[{index}]",
        )
        for index, name in enumerate(ADAPTER_FILES)
    ]
    base_record = _validate_file_record(
        manifest["base_model_index"],
        "model.safetensors.index.json",
        base_index_path,
        "adapter manifest base_model_index",
    )

    expected_invariants = _require_object(
        manifest["invariants"],
        {
            "rank",
            "tensor_count",
            "module_count",
            "target_module_count",
            "tensor_dtype",
        },
        "adapter manifest invariants",
    )
    fixed = {
        "rank": EXPECTED_RANK,
        "tensor_count": EXPECTED_TENSOR_COUNT,
        "module_count": EXPECTED_MODULE_COUNT,
        "target_module_count": EXPECTED_TARGET_MODULE_COUNT,
    }
    for field, expected in fixed.items():
        if expected_invariants[field] != expected:
            raise ValueError(
                f"adapter manifest invariant {field} must be {expected}, "
                f"got {expected_invariants[field]!r}"
            )
    expected_dtype = expected_invariants["tensor_dtype"]
    if expected_dtype not in SUPPORTED_FLOAT_DTYPES:
        raise ValueError(
            f"adapter manifest tensor_dtype is unsupported: {expected_dtype!r}"
        )

    dtype, matched, config_sha, model_sha = _inspect_adapter(
        adapter_dir, base_index_path, expected_dtype
    )
    if config_sha != actual_records[0]["sha256"]:
        raise RuntimeError("adapter config changed after manifest identity validation")
    if model_sha != actual_records[1]["sha256"]:
        raise RuntimeError("adapter model changed after manifest identity validation")
    if manifest_before != _identity(
        manifest_path, "adapter manifest", forbid_symlink=True
    ):
        raise RuntimeError("adapter manifest changed during validation")

    return AdapterValidation(
        manifest_sha256=manifest_sha,
        adapter_config_sha256=config_sha,
        adapter_model_sha256=model_sha,
        base_index_sha256=base_record["sha256"],
        rank=EXPECTED_RANK,
        tensor_count=EXPECTED_TENSOR_COUNT,
        module_count=EXPECTED_MODULE_COUNT,
        target_module_count=EXPECTED_TARGET_MODULE_COUNT,
        matched_base_modules=matched,
        tensor_dtype=dtype,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create or validate a frozen DiagVul PEFT LoRA adapter manifest."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser(
        "create-manifest",
        help="validate an adapter, then create a new immutable manifest",
    )
    create.add_argument("--adapter-dir", type=Path, required=True)
    create.add_argument("--base-index", type=Path, required=True)
    create.add_argument("--output", type=Path, required=True)

    validate = subparsers.add_parser(
        "validate", help="validate an adapter against a frozen manifest SHA-256"
    )
    validate.add_argument("--adapter-dir", type=Path, required=True)
    validate.add_argument("--manifest", type=Path, required=True)
    validate.add_argument("--manifest-sha256", required=True)
    validate.add_argument("--base-index", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "create-manifest":
            result = create_adapter_manifest(
                args.adapter_dir, args.base_index, args.output
            )
        else:
            result = validate_peft_adapter(
                args.adapter_dir,
                args.manifest,
                args.manifest_sha256,
                args.base_index,
            ).to_dict()
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"LoRA validation failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "AdapterValidation",
    "TensorMetadata",
    "create_adapter_manifest",
    "validate_peft_adapter",
]
