"""Real-loader synthetic contract fixture; no validators are replaced.

Only synthetic resources and caller-owned temporary paths are written.
"""
from collections.abc import Sequence
import json
from pathlib import Path
import re
import tomllib
from types import SimpleNamespace as NS

from diagvul.common.resources import resource_path
from diagvul.modeling.eval.structured_contracts import (
    canonical_json_sha256,
    file_sha256,
    load_structured_evaluation_contract,
)
from diagvul.modeling.infer.cohorts import load_cohort_manifest
from diagvul.modeling.infer.config import load_task_config
from diagvul.modeling.infer.prompts import load_prompt_lock
from diagvul.modeling.infer.protocols.structured_vulnerability_json import (
    StructuredVulnerabilityJsonProtocol,
)


def write_toml(path, value):
    """Write scalar/nested-table TOML used by the real checked-in contracts."""
    def scalar(item):
        if isinstance(item, bool):
            return "true" if item else "false"
        if isinstance(item, (str, int, float, list)):
            return json.dumps(item, ensure_ascii=False, allow_nan=False)
        raise TypeError(f"Unsupported TOML fixture value: {type(item).__name__}")

    lines = []
    def table(data, prefix=()):
        if prefix:
            lines.append("[" + ".".join(prefix) + "]")
        for key, item in data.items():
            if not isinstance(item, dict):
                lines.append(f"{key} = {scalar(item)}")
        lines.append("")
        for key, item in data.items():
            if isinstance(item, dict):
                table(item, (*prefix, key))

    table(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def build_real_contract(root, dataset_root, fingerprint, rows, indices, cohort_name,
                        *, ids=None, split="test"):
    """Return NS(contract, binding, manifest, cohort, task, raw, files).

    ``root`` is the synthetic project root; ``dataset_root`` must be inside it.
    ``rows`` is the complete split's sequence of dicts, or its integer length
    with explicit ``ids``. ``indices`` is the selected cohort in output order.
    ``fingerprint`` must come from the saved-and-reloaded dataset split.
    Multiple bundles can share root/assets by using distinct cohort names.
    """
    root, dataset_root = Path(root).resolve(), Path(dataset_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    relative_dataset = dataset_root.relative_to(root).as_posix()
    if re.fullmatch(r"[A-Za-z0-9_-]+", cohort_name) is None:
        raise ValueError("Use a safe synthetic cohort name")
    if isinstance(rows, Sequence):
        row_count = len(rows)
        row_ids = [row["id"] for row in rows]
        if ids is not None and list(ids) != row_ids:
            raise ValueError("Explicit IDs disagree with supplied rows")
    elif type(rows) is int:
        row_count, row_ids = rows, list(ids) if ids is not None else None
        if row_ids is None or len(row_ids) != row_count:
            raise ValueError("An integer row count requires all split IDs")
    else:
        raise TypeError("rows must be a sequence of records or an integer")
    indices = list(indices)
    if not indices or any(type(i) is not int or not 0 <= i < row_count for i in indices):
        raise ValueError("Indices must identify existing synthetic split rows")
    selected_ids = [row_ids[index] for index in indices]
    files = {}

    def copy_asset(relative):
        source = resource_path(relative)
        target = root / relative
        content = source.read_bytes()
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() != content:
            raise ValueError(f"Fixture would overwrite modified asset: {relative}")
        if not target.exists():
            target.write_bytes(content)
        files[relative] = target
        return target

    task_relative = "configs/modeling/infer/tasks/structured_vulnerability_single_issue.toml"
    task_path = copy_asset(task_relative)
    task_raw = tomllib.loads(task_path.read_text(encoding="utf-8"))
    prompts = {}
    for role, key in (("initial", "prompt"), ("correction", "correction_prompt")):
        lock_relative = task_raw[key]["lock_path"]
        lock_path = copy_asset(lock_relative)
        source_relative = tomllib.loads(lock_path.read_text(encoding="utf-8"))["source"]["path"]
        source_path = copy_asset(source_relative)
        lock = load_prompt_lock(lock_path, root)
        prompts[role] = {
            "lock_path": lock_relative, "lock_sha256": file_sha256(lock_path),
            "source_path": source_relative, "source_sha256": file_sha256(source_path),
            "identity_sha256": lock.identity_sha256,
            "placeholder": lock.binding.placeholder,
            "input_field": lock.binding.input_field, "transform": lock.binding.transform,
        }
    task = load_task_config(task_path, root)
    manifest_relative = f"synthetic-contracts/{cohort_name}.cohort.json"
    manifest_path = root / manifest_relative
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    index_sha = canonical_json_sha256(indices)
    id_sha = canonical_json_sha256(selected_ids)
    manifest_raw = {
        "schema_version": "diagvul.inference-cohort.v1",
        "name": f"synthetic_{cohort_name}",
        "dataset": {"relative_path": relative_dataset, "split": split,
                    "fingerprint": fingerprint, "row_count": row_count},
        "cohorts": {cohort_name: {"count": len(indices),
            "ordered_dataset_indices": indices, "ordered_ids": selected_ids,
            "index_sequence_sha256": index_sha, "id_sequence_sha256": id_sha}},
    }
    manifest_path.write_text(json.dumps(manifest_raw) + "\n", encoding="utf-8")
    manifest_sha = file_sha256(manifest_path)
    recipe_relative = f"synthetic-contracts/{cohort_name}.recipe.toml"
    recipe_path = root / recipe_relative
    recipe = {
        "schema_version": "diagvul.inference-recipe.v2",
        "name": f"synthetic_{cohort_name}", "task_config_path": task_relative,
        "dataset_relative_path": relative_dataset,
        "expected_dataset_fingerprint": fingerprint,
        "expected_split_rows": row_count, "split": split,
        "cohort_manifest_path": manifest_relative, "cohort_manifest_sha256": manifest_sha,
    }
    write_toml(recipe_path, recipe)
    template = resource_path("configs/modeling/eval/contracts/structured_vulnerability_single_issue.toml")
    raw = tomllib.loads(template.read_text(encoding="utf-8"))
    raw["name"] = f"synthetic_fixed_population_{cohort_name}"
    raw["recipe"] = {"config_path": recipe_relative, "sha256": file_sha256(recipe_path), **recipe}
    raw["task"] = {"config_path": task_relative, "sha256": file_sha256(task_path), **{
        key: getattr(task, key) for key in ("schema_version", "name", "mode", "strategy_id", "max_protocol_corrections")}}
    raw["prompts"] = prompts
    protocol = StructuredVulnerabilityJsonProtocol("single")
    raw["protocol"].update(id=protocol.protocol_id,
        schema_sha256=canonical_json_sha256(protocol.json_schema()))
    raw["generation"] = task.generation.to_dict()
    raw["dataset"].update(relative_path=relative_dataset, fingerprint=fingerprint,
                          split=split, rows=row_count)
    raw["selection"] = {
        "mode": "cohort", "manifest_path": manifest_relative,
        "manifest_sha256": manifest_sha, "manifest_name": manifest_raw["name"],
        "cohort_name": cohort_name, "count": len(indices),
        "index_sequence_sha256": index_sha, "id_sequence_sha256": id_sha,
    }
    for key in ("profile", "cwe_graph"):
        asset = copy_asset(raw["scoring"][f"{key}_path"])
        raw["scoring"][f"{key}_sha256"] = file_sha256(asset)
    path = root / f"synthetic-contracts/{cohort_name}.contract.toml"
    write_toml(path, raw)
    binding = {"path": str(path), "sha256": file_sha256(path)}
    contract = load_structured_evaluation_contract(path, binding["sha256"], root)
    manifest = load_cohort_manifest(manifest_path, manifest_sha)
    for generated in (manifest_path, recipe_path, path):
        files[generated.relative_to(root).as_posix()] = generated
    return NS(contract=contract, binding=binding, manifest=manifest,
              cohort=manifest.select(cohort_name), task=task, raw=raw, files=files)



from pathlib import Path
import hashlib
import json

from diagvul.inference.config import sha256_file, sha256_json
from diagvul.modeling.infer.cohorts import load_cohort_manifest
from diagvul.modeling.infer.protocols import get_output_protocol
from diagvul.modeling.eval.structured_vulnerability import load_and_validate_metadata


def seal_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    return {"path": str(path), "sha256": sha256_file(path)}


def build_metadata(root: Path, contract, *, run_id: str):
    """No loader mocks: output is accepted by the original metadata validator."""
    root.mkdir(parents=True, exist_ok=True)
    provenance = {"schema_version": "diagvul.source-provenance.v1", "git_head": "a" * 40,
        "git_head_tree": "b" * 40, "dirty": False, "tracked_diff_bytes": 0,
        "tracked_diff_sha256": hashlib.sha256(b"").hexdigest(), "untracked_source_manifest": [],
        "untracked_source_manifest_sha256": sha256_json([])}
    provenance["snapshot_sha256"] = sha256_json(provenance)
    model_manifest = {"synthetic_model": True}
    model_file = seal_json(root.parent / "synthetic-model.json", model_manifest)
    run_file = seal_json(root / "run.json", {"synthetic_run": run_id})
    model = {"served_model_name": "fixture-model", "resolved_model_path": str(root.parent / "synthetic-model"),
        "revision": "synthetic-revision", "manifest_path": model_file["path"],
        "manifest_sha256": model_file["sha256"], "manifest_canonical_sha256": sha256_json(model_manifest),
        "manifest_validation": contract.runtime.model_verification,
        "weights_hashed": contract.runtime.model_weights_hashed, "manifest": model_manifest}
    tokenizer = {"resolved_path": model["resolved_model_path"], "revision": "synthetic-revision",
        "effective_chat_protocol": {"identity_sha256": "c" * 64},
        "server_tokenization_canary": {"token_ids_sha256": "4" * 64}}
    serving = {**dict(contract.runtime.serving), "max_model_len": 4096, "data_parallel_size": 2,
        "hf_overrides": {}, "thinking_enabled": contract.runtime.thinking_enabled,
        "structured_outputs_backend": contract.protocol.structured_outputs_backend,
        "return_token_ids": contract.protocol.requires_return_token_ids,
        "sample_return_token_ids": contract.protocol.sample_return_token_ids}
    public = {"current_run": run_file, "model": model_file, "model_manifest": model_file}
    for key, identity in (("recipe", contract.recipe.file), ("task", contract.task.file),
                           ("cohort_manifest", contract.selection.manifest)):
        public[key] = {"path": str(identity.path), "sha256": identity.sha256}
    protocol = {"schema_version": contract.runtime.protocol_schema_version,
        "recipe": dict(contract.recipe.raw), "task_config_sha256": contract.task.file.sha256,
        "model": {"name": "synthetic-model", "served_model_name": model["served_model_name"],
                  "model_revision": model["revision"], "tokenizer_revision": tokenizer["revision"],
                  "manifest_sha256": model["manifest_sha256"], "verification": contract.runtime.model_verification},
        "selection": {"mode": contract.selection.mode, "name": contract.selection.cohort_name},
        "thinking": {"enabled": contract.runtime.thinking_enabled,
                     "reasoning_effort": contract.runtime.reasoning_effort or None,
                     "reasoning_parser": contract.runtime.reasoning_parser or None},
        "generation": dict(contract.generation),
        "serving_semantics": {**dict(contract.runtime.serving), "dtype": "float16", "max_model_len": 4096,
                              "logprobs_mode": "raw_logprobs", "seed": 0, "hf_overrides": {}},
        "purpose": "formal", "artifact_mode": contract.result.artifact_mode, "source_provenance": provenance}
    protocol_sha = sha256_json(protocol)
    execution = {"schema_version": contract.runtime.execution_schema_version, "protocol_sha256": protocol_sha,
        "run_id": run_id, "paths": {}, "software": {}, "resources": {}, "client": {}, "artifacts": {}}
    execution_sha = sha256_json(execution)
    resolved = {"schema_version": contract.runtime.resolved_schema_version, "run_id": run_id,
        "protocol_sha256": protocol_sha, "execution_sha256": execution_sha,
        "sources": {"public": public, "code": provenance}, "protocol": protocol,
        "execution": execution, "environment": {}}
    resolved_file = seal_json(root / "resolved.json", resolved)
    runtime = {**run_file, "resolved_path": resolved_file["path"], "resolved_sha256": resolved_file["sha256"],
               "protocol_sha256": protocol_sha, "execution_sha256": execution_sha}
    prompts = {}
    for key, identity in (("initial", contract.initial_prompt), ("correction", contract.correction_prompt)):
        prompts[key] = {"lock_path": str(identity.lock.path), "lock_sha256": identity.lock.sha256,
                        "identity_sha256": identity.identity_sha256, "source_sha256": identity.source.sha256}
    prompts["initial"]["transform"] = contract.initial_prompt.transform
    prompts["correction"]["max_protocol_corrections"] = contract.task.max_protocol_corrections
    selection = {"mode": contract.selection.mode, "selected_rows": contract.selection.count,
        "dataset_indices_sha256": contract.selection.index_sequence_sha256,
        "cohort_manifest_path": str(contract.selection.manifest.path),
        "cohort_manifest_sha256": contract.selection.manifest.sha256,
        "cohort_manifest_name": contract.selection.manifest_name,
        "cohort_name": contract.selection.cohort_name,
        "cohort_index_sequence_sha256": contract.selection.index_sequence_sha256,
        "cohort_id_sequence_sha256": contract.selection.id_sequence_sha256}
    # This is the actual protocol schema from the packaged implementation.
    protocol_schema = get_output_protocol(contract.protocol.protocol_id).json_schema()
    metadata = {"schema_version": contract.result.metadata_schema_version,
        "artifact_mode": contract.result.artifact_mode, "run_purpose": "formal",
        "source_provenance": provenance, "experiment_version": "synthetic", "run_id": run_id,
        "runtime_config": runtime,
        "task_config": {"path": str(contract.task.file.path), "sha256": contract.task.file.sha256,
            "schema_version": contract.task.schema_version, "name": contract.task.name,
            "strategy_id": contract.task.strategy_id, "mode": contract.task.mode},
        "output_protocol": {"protocol_id": contract.protocol.protocol_id,
                            "schema_sha256": contract.protocol.schema_sha256, "json_schema": protocol_schema},
        "dataset": {"path": contract.dataset.relative_path, "fingerprint": contract.dataset.fingerprint,
            "expected_fingerprint": contract.dataset.fingerprint, "split": contract.dataset.split,
            "split_rows": contract.dataset.rows, "expected_split_rows": contract.dataset.rows,
            "columns": dict(contract.dataset.columns)},
        "selection": selection, "prompts": prompts, "generation": dict(contract.generation),
        "model": model, "tokenizer": tokenizer, "serving": serving,
        "sample_io": {"enabled": True, "selection_position": 0, "schema_version": contract.runtime.sample_io_schema_version},
        "server_environment": {"sha256": "1" * 64, "manifest_canonical_sha256": "2" * 64},
        "client_environment": {"manifest_canonical_sha256": "3" * 64}, "token_preflight": {}, "client": {}}
    binding = seal_json(root / "metadata.json", metadata)
    manifest = load_cohort_manifest(contract.selection.manifest.path, contract.selection.manifest.sha256)
    identity = load_and_validate_metadata(Path(binding["path"]), manifest=manifest,
        main=manifest.select(contract.selection.cohort_name), contract=contract)
    return binding, identity
