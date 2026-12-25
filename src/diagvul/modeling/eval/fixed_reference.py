"""Evaluate sealed GPU prediction bundles against an explicitly fixed population.

This is a separate profile: historical single-issue evaluation is unchanged.
Prediction/model/runtime/cohort seals are checked by the original GPU validators.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import DatasetDict, load_from_disk

from diagvul.common.io import _install_no_replace, require_new_outputs
from diagvul.inference.config import FIXED_REFERENCE_PROFILE, sha256_file, sha256_json
from diagvul.inference.fixed_reference import IDENTITY_FIELDS, MODE, load_bound_reference_population, score_sample
from diagvul.inference.metrics import _CweGraph, _population
from diagvul.inference.multi_issue import aggregate
from diagvul.modeling.infer.cohorts import load_cohort_manifest
from diagvul.modeling.infer.protocols import STRUCTURED_VULNERABILITY_SINGLE_JSON_PROTOCOL_ID
from .structured_contracts import load_structured_evaluation_contract
from . import structured_vulnerability as gpu

SCHEMA = "diagvul.gpu-fixed-reference-evaluation.v1"


def require(condition, message):
    if not condition:
        raise ValueError(f"GPU fixed evaluation: {message}")


def _json(path):
    return gpu._json_bytes(path, "fixed evaluation input")[1]


def _write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Inputs:
    def __init__(self, base):
        self.base = base
        self.files = {}

    def path(self, value):
        require(isinstance(value, str) and bool(value.strip()), "input path must be explicit")
        path = Path(value)
        return (path if path.is_absolute() else self.base / path).resolve()

    def bind(self, spec):
        require(isinstance(spec, dict) and set(spec) == {"path", "sha256"}, "file binding requires path and sha256")
        path = self.path(spec["path"])
        expected = gpu._sha256(spec["sha256"], "input checksum")
        require(sha256_file(path) == expected, f"input checksum mismatch: {path.name}")
        require(path not in self.files or self.files[path] == expected, "conflicting input checksums")
        self.files[path] = expected
        return path

    def verify(self):
        for path, expected in self.files.items():
            require(sha256_file(path) == expected, f"input changed during evaluation: {path.name}")


def _dataset(config, inputs):
    spec = config["dataset"]
    require(isinstance(spec, dict) and set(spec) == {"path", "split", "fingerprint", "rows", "files"}, "incomplete dataset binding")
    root = inputs.path(spec["path"])
    require(root.is_dir(), "dataset directory is missing")
    require(isinstance(spec["files"], dict) and bool(spec["files"]), "dataset file checksums are required")
    for relative, expected in spec["files"].items():
        name = Path(relative)
        require(not name.is_absolute() and ".." not in name.parts, "unsafe dataset artifact path")
        path = root / name
        require(path.resolve().is_relative_to(root), "dataset artifact escapes root")
        inputs.bind({"path": str(path), "sha256": expected})
    def bound(relative):
        require(relative in spec["files"], f"dataset file is not hash-bound: {relative}")
        return root / relative
    descriptor = _json(bound("dataset_dict.json"))
    require(isinstance(descriptor["splits"], list) and spec["split"] in descriptor["splits"], "dataset split is absent")
    for split in descriptor["splits"]:
        require(isinstance(split, str) and Path(split).name == split, "unsafe dataset split")
        state = _json(bound(f"{split}/state.json"))
        bound(f"{split}/dataset_info.json")
        for item in state["_data_files"] + state.get("_indices_data_files", []):
            name = item["filename"]
            require(isinstance(name, str) and Path(name).name == name, "unsafe dataset shard")
            bound(f"{split}/{name}")
    loaded = load_from_disk(str(root))
    require(isinstance(loaded, DatasetDict), "dataset must be a DatasetDict")
    dataset = loaded[spec["split"]]
    require(type(spec["rows"]) is int and spec["rows"] == len(dataset), "dataset row count mismatch")
    require(dataset._fingerprint == spec["fingerprint"], "dataset fingerprint mismatch")
    return root, dataset


def _contract_inputs(contract, metadata, inputs):
    identities = [contract.source, contract.recipe.file, contract.task.file,
                  contract.initial_prompt.lock, contract.initial_prompt.source,
                  contract.correction_prompt.lock, contract.correction_prompt.source,
                  contract.selection.manifest, contract.scoring.profile, contract.scoring.cwe_graph,
                  metadata.resolved_runtime]
    for identity in identities:
        inputs.bind({"path": str(identity.path), "sha256": identity.sha256})


def _bundle(spec, *, inputs, project_root, dataset_root, dataset, config):
    require(isinstance(spec, dict) and set(spec) == {"predictions", "metadata", "contract"}, "incomplete GPU bundle")
    paths = {key: inputs.bind(value) for key, value in spec.items()}
    contract = load_structured_evaluation_contract(paths["contract"], spec["contract"]["sha256"], project_root)
    require(contract.protocol.protocol_id == STRUCTURED_VULNERABILITY_SINGLE_JSON_PROTOCOL_ID,
            "paper fixed-reference scoring requires the single-reported-issue protocol; multi-gold populations are supported")
    manifest = load_cohort_manifest(contract.selection.manifest.path, contract.selection.manifest.sha256)
    cohort = manifest.select(contract.selection.cohort_name)
    # The contract loader checks the complete recipe/task/prompt/cohort cross-links.
    gpu._logical_path(str(dataset_root), contract.dataset.relative_path, "dataset path")
    require((contract.dataset.split, contract.dataset.fingerprint, contract.dataset.rows) ==
            (config["dataset"]["split"], dataset._fingerprint, len(dataset)), "bundle dataset identity mismatch")
    require(contract.scoring.cwe_graph.sha256 == config["cwe_graph"]["sha256"], "bundle CWE graph mismatch")
    metadata = gpu.load_and_validate_metadata(paths["metadata"], manifest=manifest, main=cohort, contract=contract)
    require(metadata.model_id == config["model_id"], "bundle model identity mismatch")
    _contract_inputs(contract, metadata, inputs)
    checksum, rows = gpu.load_prediction_rows(paths["predictions"], contract.selection.count)
    require(checksum == spec["predictions"]["sha256"], "prediction input changed while loading")
    observations = []
    for position, (row, index, sample_id) in enumerate(zip(rows, cohort.ordered_dataset_indices, cohort.ordered_ids, strict=True)):
        source = dataset[index]
        require(type(source["id"]) is type(sample_id) and source["id"] == sample_id, "dataset/cohort sample identity mismatch")
        observation = gpu.validate_prediction_row(row, position=position, dataset_index=index,
            expected_id=sample_id, source=source, metadata=metadata, contract=contract)
        observations.append((index, source, observation.raw))
    require(len({record["system_fingerprint"] for _, _, record in observations}) == 1,
            "bundle contains multiple system fingerprints")
    model_identity = {key: getattr(metadata, key) for key in (
        "model_id", "model_revision", "tokenizer_revision", "model_manifest_sha256",
        "model_manifest_canonical_sha256", "effective_chat_protocol_sha256", "hf_overrides_sha256")}
    model_identity["inference_protocol_sha256"] = sha256_json({
        "task_mode": contract.task.mode, "strategy_id": contract.task.strategy_id,
        "max_protocol_corrections": contract.task.max_protocol_corrections,
        "protocol_id": contract.protocol.protocol_id, "schema_sha256": contract.protocol.schema_sha256,
        "initial_prompt": contract.initial_prompt.identity_sha256,
        "correction_prompt": contract.correction_prompt.identity_sha256,
        "generation": dict(contract.generation),
    })
    return observations, model_identity, {"run_id": metadata.run_id, "rows": len(rows),
        "evaluation_contract_identity_sha256": contract.identity_sha256, **spec}


def evaluate(config_path: Path, config_sha256: str, project_root: Path, output: Path) -> dict:
    config_path, output = config_path.resolve(), output.absolute()
    stage = output.with_name(output.name + ".staging")
    inputs = Inputs(config_path.parent)
    inputs.bind({"path": str(config_path), "sha256": config_sha256})
    config = _json(config_path)
    require(isinstance(config, dict) and set(config) == {"schema_version", "profile", "model_id", "dataset",
        "cwe_graph", "fixed_references", "reviews", "bundles"}, "unexpected evaluation config fields")
    require(config["schema_version"] == SCHEMA and config["profile"] == FIXED_REFERENCE_PROFILE,
            "explicit fixed-reference evaluation profile required")
    gpu._string(config["model_id"], "model_id")
    require(isinstance(config["bundles"], list) and bool(config["bundles"]), "GPU bundles must be nonempty")
    protected = [config_path, inputs.path(config["dataset"]["path"])]
    for bundle in config["bundles"]:
        protected.extend(inputs.path(spec["path"]) for spec in bundle.values())
    reference_binding = dict(config["fixed_references"])
    for prefix in ("ledger", "ground_truth"):
        path = inputs.bind({"path": reference_binding[f"{prefix}_path"], "sha256": reference_binding[f"{prefix}_sha256"]})
        reference_binding[f"{prefix}_path"] = str(path)
    protected.extend(inputs.files)
    graph_path = inputs.bind(config["cwe_graph"])
    protected.append(graph_path)
    reviews = {}
    if config["reviews"] is not None:
        review_path = inputs.bind(config["reviews"])
        protected.append(review_path)
        review_rows = _json(review_path)
        require(isinstance(review_rows, list), "reviews must be an array")
        for review in review_rows:
            require(isinstance(review, dict) and set(review) == {"review_key", "issue_id", "reason", "reviewer"}, "invalid review fields")
            key = gpu._sha256(review["review_key"], "review key")
            require(key not in reviews, "duplicate review key")
            reviews[key] = review
    require_new_outputs(output, stage, input_paths=protected)
    dataset_root, dataset = _dataset(config, inputs)
    bound = load_bound_reference_population(reference_binding, resolve_path=inputs.path)
    for row, _ in bound.values():
        index = row["dataset_index"]
        require(0 <= index < len(dataset), "fixed population dataset index is out of range")
        require(all(dataset[index][key] == row[key] for key in IDENTITY_FIELDS), "fixed population differs from dataset evidence")
    graph_resource = gpu.load_cwe_graph(graph_path, config["cwe_graph"]["sha256"])
    graph = _CweGraph({"nodes": sorted(graph_resource.hierarchy.nodes),
                       "parent_to_child": [list(edge) for edge in sorted(graph_resource.hierarchy.parent_to_child)]})
    for row, _ in bound.values():
        for issue in row["info_vul"]:
            gpu.ground_truth_issue({**row, "info_vul": [issue]}, dataset_index=row["dataset_index"],
                                   hierarchy=graph_resource.hierarchy)
    merged, bundle_records, model_identity = {}, [], None
    seen_runs = set()
    for spec in config["bundles"]:
        observations, identity, provenance = _bundle(spec, inputs=inputs, project_root=project_root.resolve(),
            dataset_root=dataset_root, dataset=dataset, config=config)
        require(model_identity is None or model_identity == identity, "GPU bundles mix model, tokenizer, or inference protocol identities")
        model_identity = identity
        require(provenance["run_id"] not in seen_runs, "duplicate GPU run bundle")
        seen_runs.add(provenance["run_id"])
        bundle_records.append(provenance)
        for index, source, prediction in observations:
            sample_id = source["id"]
            require(sample_id not in merged, "GPU bundles overlap sample identities")
            require(sample_id in bound and bound[sample_id][0]["dataset_index"] == index, "GPU bundle sample is outside fixed population")
            merged[sample_id] = prediction
    require(set(merged) == set(bound), "GPU bundles do not cover the complete fixed population")
    scores, used_reviews = [], set()
    for position, (sample_id, (row, reference)) in enumerate(bound.items()):
        prediction = merged[sample_id]
        score = score_sample(row, prediction, graph, reference=reference)
        key = score["review_key"]
        if key in reviews:
            score = score_sample(row, prediction, graph, reference=reference, review=reviews[key])
            used_reviews.add(key)
        score.update(selection_position=position, predicted_vul=score["gate"],
                     **{key: prediction[key] for key in ("first_pass_valid", "final_valid", "correction_attempted", "correction_succeeded")})
        scores.append(score)
    totals = aggregate(scores)  # Ambiguous eligibility must be reviewed, never zeroed.
    require(used_reviews == set(reviews), "unused or stale prediction review")
    population = _population(scores, "main")
    if totals["conditional_valid_vul"] is None:
        population["conditional_valid_vul"] = None
    population["matching_counts"] = totals["matching_counts"]
    require_new_outputs(output, stage, input_paths=[dataset_root, *inputs.files])
    inputs.verify()
    stage.mkdir(parents=True)
    audit = stage / "sample_scores.jsonl"
    audit.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in scores), encoding="utf-8")
    # The output must be readable before a complete manifest can be installed.
    _, loaded = gpu.load_prediction_rows(audit, len(scores))
    require(sha256_json(list(loaded)) == sha256_json(scores), "sample score roundtrip mismatch")
    metrics = {"schema_version": SCHEMA, "profile": {"name": FIXED_REFERENCE_PROFILE, "mode": MODE},
        "dataset": {k: config["dataset"][k] for k in ("split", "fingerprint", "rows")},
        "model": model_identity, "sample_count": len(scores), "populations": {"main": population},
        "bundles": bundle_records, "fixed_references": reference_binding, "reviews": config["reviews"],
        "config_sha256": config_sha256, "sample_audit": {"path": audit.name, "sha256": sha256_file(audit), "rows": len(scores)}}
    _write(stage / "metrics.json", metrics)
    require(_json(stage / "metrics.json") == metrics, "metrics roundtrip mismatch")
    inputs.verify()
    _write(stage / "manifest.json", {"schema_version": SCHEMA, "status": "complete", "profile": FIXED_REFERENCE_PROFILE,
        "config_sha256": config_sha256, "inputs": {str(p): sha for p, sha in inputs.files.items()},
        "files": {p.name: sha256_file(p) for p in stage.iterdir()}})
    _install_no_replace(stage, output)
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    metrics = evaluate(args.config, args.config_sha256, args.project_root, args.output)
    print(json.dumps({"status": "complete", "profile": FIXED_REFERENCE_PROFILE,
                      "sample_count": metrics["sample_count"], "output": str(args.output.resolve())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
