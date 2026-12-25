from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import sklearn
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .contracts import EvaluationContract, load_evaluation_contract
from .metrics.binary import (
    BinaryBatch,
    curve_fnr_at_fpr,
    equal_frequency_ece,
)
from .profiles import (
    EvaluationProfile,
    evaluate_binary_profile,
    load_evaluation_profile,
)


SCHEMA_VERSION = "diagvul.binary-metrics.v4"
BINARY_PREDICTION_SCHEMA = "diagvul.binary-prediction.v1"
PREFLIGHT_METADATA_SCHEMA = "diagvul.token-preflight-run.v1"
DECISION_THRESHOLD = 0.5
ECE_BIN_COUNT = 15
AUDIT_GRADES = ("A", "B", "C", "D", "Q")
CONSISTENCY_REL_TOL = 1e-9
CONSISTENCY_ABS_TOL = 1e-12
from diagvul.common.resources import resource_path

PROJECT_ROOT = resource_path("configs/modeling").parents[1]
DEFAULT_CONTRACT_PATHS = {
    "binary_vulnerability_ab_label": PROJECT_ROOT
    / "configs/modeling/eval/contracts/binary_vulnerability_ab_label.toml",
    "binary_vulnerability_ab_swap_label": PROJECT_ROOT
    / "configs/modeling/eval/contracts/binary_vulnerability_ab_swap_label.toml",
    "binary_vulnerability_semantic_label": PROJECT_ROOT
    / "configs/modeling/eval/contracts/binary_vulnerability_semantic_label.toml",
}


@dataclass(frozen=True)
class BinaryPredictions:
    ids: tuple[str | int, ...]
    labels: np.ndarray
    scores: np.ndarray
    deltas: np.ndarray
    dataset_indices: tuple[int, ...] = ()
    selection_positions: tuple[int, ...] = ()
    raw_rows: tuple[dict[str, Any], ...] = ()

    @property
    def sample_count(self) -> int:
        return len(self.ids)


@dataclass(frozen=True)
class AuditRecord:
    revealed_label: bool
    disposition: str


def stable_sigmoid(value: float) -> float:
    if value >= 0.0:
        inverse = math.exp(-value)
        return 1.0 / (1.0 + inverse)
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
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


def index_sequence_sha256(indices: Sequence[int]) -> str:
    encoded = json.dumps(tuple(indices), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _project_config_path(path: Path, *, kind: str) -> Path:
    project_root = PROJECT_ROOT.resolve()
    candidate = path if path.is_absolute() else project_root / path
    resolved = candidate.resolve()
    try:
        resolved.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(f"{kind} must stay inside the project root") from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"{kind} not found: {resolved}")
    return resolved


def _finite_number(value: Any, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{location} must be numeric")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{location} must be finite")
    return parsed


def _sha256(value: Any, location: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{location} must be a lowercase SHA-256")
    return value


def _string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{location} must be a non-empty stripped string")
    return value


def _object(value: Any, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be an object")
    return value


def _integer(value: Any, location: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{location} must be an integer >= {minimum}")
    return value


def _validate_prediction_row(
    row: Any,
    location: str,
) -> tuple[str | int, int, int, bool, float, float]:
    if not isinstance(row, dict):
        raise ValueError(f"{location}: prediction row must be an object")
    if row.get("schema_version") != BINARY_PREDICTION_SCHEMA:
        raise ValueError(
            f"{location}: schema_version must be {BINARY_PREDICTION_SCHEMA!r}"
        )
    if row.get("status") != "ok":
        raise ValueError(f"{location}: only status='ok' rows are scoreable")
    obsolete_fields = {
        "prediction",
        "raw_prediction",
        "generated_choice",
        "scored_choice",
        "generated_verbalizer",
        "logp_A",
        "logp_B",
        "p_vul",
    }
    present_obsolete_fields = sorted(obsolete_fields & set(row))
    if present_obsolete_fields:
        raise ValueError(
            f"{location}: obsolete binary fields are not accepted: "
            f"{present_obsolete_fields}"
        )
    if row.get("split") not in ("test", "test-fresh", "test_fresh"):
        raise ValueError(f"{location}: expected a Test or Test-Fresh split")
    sample_id = row.get("id")
    if isinstance(sample_id, bool) or not isinstance(sample_id, (str, int)):
        raise ValueError(f"{location}: id must be a string or integer")
    if isinstance(sample_id, str) and not sample_id:
        raise ValueError(f"{location}: id must not be empty")
    dataset_index = _integer(row.get("dataset_index"), f"{location}.dataset_index")
    selection_position = _integer(
        row.get("selection_position"), f"{location}.selection_position"
    )
    dataset_label = row.get("dataset_label")
    if type(dataset_label) is not bool:
        raise ValueError(f"{location}: dataset_label must be boolean")

    classes = row.get("classes")
    expected_classes = {
        "positive": "vulnerable",
        "negative": "not_vulnerable",
    }
    if classes != expected_classes:
        raise ValueError(f"{location}: canonical classes are invalid")
    output_labels = _object(row.get("output_labels"), f"{location}.output_labels")
    if set(output_labels) != {"positive", "negative"}:
        raise ValueError(f"{location}: output_labels fields changed")
    positive_label = _string(
        output_labels["positive"], f"{location}.output_labels.positive"
    )
    negative_label = _string(
        output_labels["negative"], f"{location}.output_labels.negative"
    )
    if positive_label == negative_label:
        raise ValueError(f"{location}: output labels must be distinct")
    labels_by_class = {
        "vulnerable": positive_label,
        "not_vulnerable": negative_label,
    }
    generated_class = row.get("generated_class")
    scored_class = row.get("scored_class")
    if generated_class not in labels_by_class or scored_class not in labels_by_class:
        raise ValueError(f"{location}: generated/scored class is invalid")
    expected_fields = {
        "generated_label": labels_by_class[generated_class],
        "scored_label": labels_by_class[scored_class],
        "raw_generated_text": labels_by_class[generated_class],
        "generated_scored_class_agreement": generated_class == scored_class,
    }
    for field_name, expected in expected_fields.items():
        if row.get(field_name) != expected:
            raise ValueError(f"{location}: {field_name} is inconsistent")

    logp_positive = _finite_number(
        row.get("logp_positive"), f"{location}.logp_positive"
    )
    logp_negative = _finite_number(
        row.get("logp_negative"), f"{location}.logp_negative"
    )
    log_odds = _finite_number(
        row.get("log_odds_vulnerable"), f"{location}.log_odds_vulnerable"
    )
    probability = _finite_number(
        row.get("probability_vulnerable"),
        f"{location}.probability_vulnerable",
    )
    expected_log_odds = logp_positive - logp_negative
    if not math.isclose(
        log_odds,
        expected_log_odds,
        rel_tol=CONSISTENCY_REL_TOL,
        abs_tol=CONSISTENCY_ABS_TOL,
    ):
        raise ValueError(f"{location}: log_odds_vulnerable is inconsistent")
    if not 0.0 <= probability <= 1.0 or not math.isclose(
        probability,
        stable_sigmoid(log_odds),
        rel_tol=CONSISTENCY_REL_TOL,
        abs_tol=CONSISTENCY_ABS_TOL,
    ):
        raise ValueError(f"{location}: probability_vulnerable is inconsistent")
    expected_scored_class = (
        "vulnerable" if log_odds >= 0.0 else "not_vulnerable"
    )
    if scored_class != expected_scored_class:
        raise ValueError(f"{location}: scored_class disagrees with score")
    if _finite_number(row.get("threshold"), f"{location}.threshold") != 0.5:
        raise ValueError(f"{location}: threshold must be 0.5")
    return (
        sample_id,
        dataset_index,
        selection_position,
        dataset_label,
        log_odds,
        probability,
    )


def load_predictions(
    path: Path,
    *,
    expected_sample_count: int | None = None,
) -> BinaryPredictions:
    if not path.is_file():
        raise FileNotFoundError(f"predictions file not found: {path}")
    ids: list[str | int] = []
    labels: list[bool] = []
    deltas: list[float] = []
    scores: list[float] = []
    dataset_indices: list[int] = []
    selection_positions: list[int] = []
    raw_rows: list[dict[str, Any]] = []
    seen_ids: set[tuple[type[Any], str | int]] = set()
    seen_indices: set[int] = set()
    seen_positions: set[int] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            location = f"{path}:{line_no}"
            if not line.strip():
                raise ValueError(f"{location}: blank lines are not allowed")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{location}: invalid JSON: {exc.msg}") from exc
            parsed = _validate_prediction_row(row, location)
            sample_id, dataset_index, position, label, delta, score = parsed
            typed_id = (type(sample_id), sample_id)
            if typed_id in seen_ids:
                raise ValueError(f"{location}: duplicate id {sample_id!r}")
            if dataset_index in seen_indices:
                raise ValueError(f"{location}: duplicate dataset_index")
            if position in seen_positions:
                raise ValueError(f"{location}: duplicate selection_position")
            seen_ids.add(typed_id)
            seen_indices.add(dataset_index)
            seen_positions.add(position)
            ids.append(sample_id)
            labels.append(label)
            deltas.append(delta)
            scores.append(score)
            dataset_indices.append(dataset_index)
            selection_positions.append(position)
            raw_rows.append(row)
    if not ids:
        raise ValueError(f"predictions file is empty: {path}")
    if expected_sample_count is not None:
        if expected_sample_count <= 0:
            raise ValueError("expected_sample_count must be positive")
        if len(ids) != expected_sample_count:
            raise ValueError(
                "prediction row count mismatch: "
                f"expected={expected_sample_count}, actual={len(ids)}"
            )
    label_array = np.asarray(labels, dtype=np.int8)
    positive_count = int(label_array.sum())
    if positive_count in {0, len(label_array)}:
        raise ValueError(
            "binary metrics require positive and negative labels: "
            f"positive={positive_count}, negative={len(label_array)-positive_count}"
        )
    return BinaryPredictions(
        ids=tuple(ids),
        labels=label_array,
        scores=np.asarray(scores, dtype=np.float64),
        deltas=np.asarray(deltas, dtype=np.float64),
        dataset_indices=tuple(dataset_indices),
        selection_positions=tuple(selection_positions),
        raw_rows=tuple(raw_rows),
    )


def _load_default_contract(task_name: str) -> EvaluationContract:
    try:
        path = DEFAULT_CONTRACT_PATHS[task_name]
    except KeyError as exc:
        raise ValueError(f"no evaluation contract for task {task_name!r}") from exc
    return load_evaluation_contract(path, PROJECT_ROOT)


def _validate_contract(
    contract: EvaluationContract,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    if contract.result.schema_version != BINARY_PREDICTION_SCHEMA:
        raise ValueError("evaluation contract result schema is not semantic binary v1")
    if contract.result.artifact_mode != "formal_inference":
        raise ValueError("evaluation contract artifact mode must be formal_inference")
    if contract.task.schema_version != "diagvul.binary-task.v1":
        raise ValueError("evaluation contract task schema is not binary-task.v1")
    if contract.strategy.outcome_kind != "binary":
        raise ValueError("evaluation contract outcome_kind must be binary")
    allowed_semantics = {
        "semantic_positive_log_odds",
        "semantic_positive_log_odds_conditioned_on_sampled_reasoning",
    }
    if contract.strategy.score_semantics not in allowed_semantics:
        raise ValueError("evaluation contract score semantics are unsupported")
    with contract.task.config_path.open("rb") as handle:
        task = tomllib.load(handle)
    if task.get("classes") != {
        "positive": "vulnerable",
        "negative": "not_vulnerable",
        "threshold": 0.5,
    }:
        raise ValueError("contracted task canonical classes changed")
    output_labels = _object(task.get("output_labels"), "contract.task.output_labels")
    if (
        set(output_labels) != {"positive", "negative"}
        or output_labels["positive"] == output_labels["negative"]
    ):
        raise ValueError("contracted task output labels are invalid")
    if task.get("strategy_id") != contract.strategy.strategy_id:
        raise ValueError("contracted task strategy ID mismatch")
    task_metadata = _object(metadata.get("task_config"), "metadata.task_config")
    if task_metadata.get("name") != contract.task.name:
        raise ValueError("metadata task name differs from evaluation contract")
    if task_metadata.get("schema_version") != contract.task.schema_version:
        raise ValueError("metadata task schema differs from evaluation contract")
    if task_metadata.get("sha256") != contract.task.sha256:
        raise ValueError("metadata task SHA-256 differs from evaluation contract")
    if task_metadata.get("strategy_id") != contract.strategy.strategy_id:
        raise ValueError("metadata strategy differs from evaluation contract")
    return {
        "schema_version": contract.schema_version,
        "name": contract.name,
        "path": str(contract.config_path),
        "config_sha256": contract.config_sha256,
        "identity_sha256": contract.identity_sha256,
        "result_schema_version": contract.result.schema_version,
        "task_name": contract.task.name,
        "strategy": {
            "id": contract.strategy.strategy_id,
            "score_semantics": contract.strategy.score_semantics,
        },
        "output_labels": dict(output_labels),
    }


def _environment_bindings(
    metadata: Mapping[str, Any],
) -> frozenset[tuple[str, str, str, str]]:
    initial = {
        "server_environment": metadata.get("server_environment"),
        "client_environment": metadata.get("client_environment"),
        "server_tokenization_canary": _object(
            metadata.get("tokenizer"), "metadata.tokenizer"
        ).get("server_tokenization_canary"),
    }
    resumes = metadata.get("resume_environments", [])
    if not isinstance(resumes, list) or any(
        not isinstance(item, dict) for item in resumes
    ):
        raise ValueError("metadata.resume_environments must be an object array")
    bindings: set[tuple[str, str, str, str]] = set()
    for index, session in enumerate((initial, *resumes)):
        server = _object(
            session.get("server_environment"),
            f"metadata.environment[{index}].server",
        )
        client = _object(
            session.get("client_environment"),
            f"metadata.environment[{index}].client",
        )
        canary = _object(
            session.get("server_tokenization_canary"),
            f"metadata.environment[{index}].canary",
        )
        bindings.add(
            (
                _sha256(server.get("sha256"), "server_environment.sha256"),
                _sha256(
                    server.get("manifest_canonical_sha256"),
                    "server_environment.manifest_canonical_sha256",
                ),
                _sha256(
                    client.get("manifest_canonical_sha256"),
                    "client_environment.manifest_canonical_sha256",
                ),
                _sha256(canary.get("token_ids_sha256"), "canary.token_ids_sha256"),
            )
        )
    return frozenset(bindings)


def load_and_validate_metadata(
    path: Path,
    *,
    expected_sample_count: int,
    prediction_count: int,
    evaluation_contract: EvaluationContract | None = None,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    if expected_sample_count <= 0:
        raise ValueError("expected_sample_count must be positive")
    if prediction_count != expected_sample_count:
        raise ValueError("prediction count differs from expected sample count")
    if not path.is_file():
        raise FileNotFoundError(f"inference metadata file not found: {path}")
    raw_bytes = path.read_bytes()
    metadata_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        metadata = json.loads(raw_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid inference metadata JSON: {path}: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError("inference metadata must be an object")
    schema = metadata.get("schema_version")
    if schema == PREFLIGHT_METADATA_SCHEMA:
        raise ValueError("preflight-only metadata cannot be scored")
    if schema != BINARY_PREDICTION_SCHEMA:
        raise ValueError(f"unsupported inference metadata schema: {schema!r}")
    if metadata.get("artifact_mode") != "formal_inference":
        raise ValueError("metadata artifact_mode must be formal_inference")
    _string(metadata.get("experiment_version"), "metadata.experiment_version")
    _string(metadata.get("run_id"), "metadata.run_id")
    task_metadata = _object(metadata.get("task_config"), "metadata.task_config")
    task_name = _string(task_metadata.get("name"), "metadata.task_config.name")
    contract = evaluation_contract or _load_default_contract(task_name)
    contract_record = _validate_contract(contract, metadata)

    dataset = _object(metadata.get("dataset"), "metadata.dataset")
    if dataset.get("fingerprint") != contract.dataset.fingerprint:
        raise ValueError("metadata dataset fingerprint differs from contract")
    if dataset.get("expected_fingerprint") != contract.dataset.fingerprint:
        raise ValueError("metadata expected dataset fingerprint differs from contract")
    if dataset.get("split") != contract.dataset.split:
        raise ValueError("metadata split differs from contract")
    if dataset.get("split_rows") != contract.dataset.rows:
        raise ValueError("metadata split row count differs from contract")
    if dataset.get("expected_split_rows") != contract.dataset.rows:
        raise ValueError("metadata expected split rows differ from contract")
    if expected_sample_count > contract.dataset.rows:
        raise ValueError("expected sample count exceeds the contracted dataset")

    selection = _object(metadata.get("selection"), "metadata.selection")
    if selection.get("selected_rows") != expected_sample_count:
        raise ValueError("metadata selected_rows differs from expected sample count")
    selected_indices = selection.get("dataset_indices")
    if selected_indices is not None:
        if (
            not isinstance(selected_indices, list)
            or len(selected_indices) != expected_sample_count
            or any(
                isinstance(index, bool)
                or not isinstance(index, int)
                or not 0 <= index < contract.dataset.rows
                for index in selected_indices
            )
            or len(set(selected_indices)) != len(selected_indices)
        ):
            raise ValueError("metadata selected dataset indices are invalid")
        if selection.get("dataset_indices_sha256") != index_sequence_sha256(
            selected_indices
        ):
            raise ValueError("metadata selected dataset index hash mismatch")
    elif not (
        selection.get("mode") == "all"
        and expected_sample_count == contract.dataset.rows
        and selection.get("dataset_indices_sha256")
        == index_sequence_sha256(range(contract.dataset.rows))
    ):
        raise ValueError("metadata omitted dataset indices for a non-full selection")

    if metadata.get("classes") != {
        "positive": "vulnerable",
        "negative": "not_vulnerable",
    }:
        raise ValueError("metadata canonical classes are invalid")
    output_labels = _object(metadata.get("output_labels"), "metadata.output_labels")
    if output_labels.get("positive") != contract_record["output_labels"]["positive"]:
        raise ValueError("metadata positive output label differs from contract")
    if output_labels.get("negative") != contract_record["output_labels"]["negative"]:
        raise ValueError("metadata negative output label differs from contract")
    by_class = output_labels.get("by_class")
    if by_class != {
        "vulnerable": output_labels["positive"],
        "not_vulnerable": output_labels["negative"],
    }:
        raise ValueError("metadata class/output-label mapping is inconsistent")
    if output_labels.get("threshold") != 0.5:
        raise ValueError("metadata threshold must be 0.5")
    tokenization = _object(
        output_labels.get("tokenization"), "metadata.output_labels.tokenization"
    )
    _sha256(tokenization.get("sha256"), "metadata tokenization SHA-256")
    _environment_bindings(metadata)
    sample_io = _object(metadata.get("sample_io"), "metadata.sample_io")
    if (
        sample_io.get("enabled") is not True
        or sample_io.get("selection_position") != 0
        or sample_io.get("schema_version") != "diagvul.model-io-sample.v1"
        or not isinstance(sample_io.get("path"), str)
    ):
        raise ValueError("metadata sample_io contract is invalid")
    return (
        metadata,
        metadata_sha256,
        {
            "status": "passed",
            "schema_version": BINARY_PREDICTION_SCHEMA,
            "evaluation_contract": contract_record,
            "environment_binding_count": len(_environment_bindings(metadata)),
            "selection_rows": expected_sample_count,
        },
    )


def validate_predictions_against_metadata(
    data: BinaryPredictions,
    metadata: dict[str, Any],
    *,
    expected_sample_count: int,
    evaluation_contract: EvaluationContract | None = None,
) -> dict[str, Any]:
    if data.sample_count != expected_sample_count:
        raise ValueError("prediction count differs from expected sample count")
    task_name = metadata["task_config"]["name"]
    contract = evaluation_contract or _load_default_contract(task_name)
    contract_record = _validate_contract(contract, metadata)
    positions = set(data.selection_positions)
    if positions != set(range(expected_sample_count)):
        raise ValueError("prediction selection positions are not an exact prefix")
    selection = metadata["selection"]
    expected_indices = selection.get("dataset_indices")
    if expected_indices is None:
        expected_indices = list(range(contract.dataset.rows))
    row_by_position = {
        position: row
        for position, row in zip(
            data.selection_positions, data.raw_rows, strict=True
        )
    }
    bindings = _environment_bindings(metadata)
    tokenization = metadata["output_labels"]["tokenization"]
    common_fields = {
        "schema_version": BINARY_PREDICTION_SCHEMA,
        "experiment_version": metadata["experiment_version"],
        "run_id": metadata["run_id"],
        "split": contract.dataset.split,
        "classes": metadata["classes"],
        "output_labels": {
            "positive": metadata["output_labels"]["positive"],
            "negative": metadata["output_labels"]["negative"],
        },
        "threshold": 0.5,
        "candidate_token_ids": tokenization["canonical_token_ids"],
        "candidate_decoded_continuations": tokenization[
            "decoded_continuations"
        ],
        "candidate_first_token_ids": tokenization["first_token_ids"],
        "candidate_first_token_decoded_tokens": tokenization[
            "first_token_decoded_tokens"
        ],
        "candidate_tokenization_sha256": tokenization["sha256"],
        "model_id": metadata["model"]["served_model_name"],
        "model_revision": metadata["model"]["revision"],
        "tokenizer_revision": metadata["tokenizer"]["revision"],
        "model_manifest_sha256": metadata["model"]["manifest_sha256"],
        "model_manifest_canonical_sha256": metadata["model"][
            "manifest_canonical_sha256"
        ],
    }
    fingerprints: set[str] = set()
    for position, dataset_index in enumerate(expected_indices):
        row = row_by_position[position]
        if row.get("selection_position") != position:
            raise ValueError("prediction row selection position mismatch")
        if row.get("dataset_index") != dataset_index:
            raise ValueError("prediction row dataset index mismatch")
        for field_name, expected in common_fields.items():
            if row.get(field_name) != expected:
                raise ValueError(
                    f"prediction row {position}: {field_name} differs from metadata"
                )
        binding = (
            row.get("server_environment_sha256"),
            row.get("server_environment_canonical_sha256"),
            row.get("client_environment_canonical_sha256"),
            row.get("server_tokenization_canary_sha256"),
        )
        if binding not in bindings:
            raise ValueError("prediction row environment binding is undeclared")
        if row.get("expected_prompt_tokens") != row.get("prompt_tokens"):
            raise ValueError("prediction row prompt-token counts disagree")
        _integer(row.get("completion_tokens"), "completion_tokens", minimum=1)
        expected_total = row["prompt_tokens"] + row["completion_tokens"]
        if row.get("total_tokens") != expected_total:
            raise ValueError("prediction row total_tokens is inconsistent")
        fingerprint = _string(row.get("system_fingerprint"), "system_fingerprint")
        fingerprints.add(fingerprint)
    if len(fingerprints) != 1:
        raise ValueError("prediction rows contain multiple system fingerprints")
    if expected_sample_count == contract.dataset.rows:
        positive_count = int(data.labels.sum())
        if (
            positive_count != contract.dataset.positive_count
            or data.sample_count - positive_count != contract.dataset.negative_count
        ):
            raise ValueError("prediction dataset label counts differ from contract")
    return {
        "status": "passed",
        "rows": data.sample_count,
        "selection_positions": "exact_contiguous_prefix",
        "dataset_indices_sha256": index_sequence_sha256(data.dataset_indices),
        "system_fingerprint": next(iter(fingerprints)),
        "environment_binding_count": len(bindings),
        "evaluation_contract_identity_sha256": contract_record["identity_sha256"],
    }


def generation_scoring_diagnostics(data: BinaryPredictions) -> dict[str, Any]:
    classes = ("vulnerable", "not_vulnerable")
    cross_tab = {
        generated: {scored: 0 for scored in classes} for generated in classes
    }
    agreement = 0
    for row in data.raw_rows:
        generated = row["generated_class"]
        scored = row["scored_class"]
        cross_tab[generated][scored] += 1
        agreement += int(generated == scored)
    return {
        "status": "computed",
        "population": "all semantic binary prediction rows",
        "generated_vs_scored_agreement": {
            "count": agreement,
            "rate": float(agreement / data.sample_count),
            "disagreement_count": data.sample_count - agreement,
        },
        "cross_tab_generated_class_by_scored_class": cross_tab,
    }


def load_audit(path: Path) -> dict[tuple[type[Any], str | int], AuditRecord]:
    if not path.is_file():
        raise FileNotFoundError(f"audit file not found: {path}")
    records: dict[tuple[type[Any], str | int], AuditRecord] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            location = f"{path}:{line_no}"
            if not line.strip():
                raise ValueError(f"{location}: blank lines are not allowed")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{location}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{location}: audit row must be an object")
            sample_id = row.get("id")
            if isinstance(sample_id, bool) or not isinstance(sample_id, (str, int)):
                raise ValueError(f"{location}: audit id is invalid")
            revealed = row.get("revealed_label")
            disposition = row.get("disposition")
            if type(revealed) is not bool or disposition not in AUDIT_GRADES:
                raise ValueError(f"{location}: audit fields are invalid")
            key = (type(sample_id), sample_id)
            if key in records:
                raise ValueError(f"{location}: duplicate audit id")
            records[key] = AuditRecord(revealed, disposition)
    if not records:
        raise ValueError(f"audit file is empty: {path}")
    return records


def compute_audit_stratification(
    data: BinaryPredictions,
    audit_records: dict[tuple[type[Any], str | int], AuditRecord],
    audit_path: Path,
) -> dict[str, Any]:
    predicted_positive = data.scores >= DECISION_THRESHOLD
    by_grade: dict[str, list[bool]] = {grade: [] for grade in AUDIT_GRADES}
    missing_ids: list[str | int] = []
    wrong_label_ids: list[str | int] = []
    for index, (sample_id, label) in enumerate(
        zip(data.ids, data.labels, strict=True)
    ):
        if not bool(label):
            continue
        audit = audit_records.get((type(sample_id), sample_id))
        if audit is None:
            missing_ids.append(sample_id)
            continue
        if not audit.revealed_label:
            wrong_label_ids.append(sample_id)
            continue
        by_grade[audit.disposition].append(bool(predicted_positive[index]))

    if missing_ids:
        raise ValueError(
            "audit is missing dataset_label=true prediction ids: "
            f"count={len(missing_ids)}, first={missing_ids[:10]}"
        )
    if wrong_label_ids:
        raise ValueError(
            "dataset_label=true prediction ids must map to revealed_label=true "
            f"audit records: count={len(wrong_label_ids)}, "
            f"first={wrong_label_ids[:10]}"
        )

    per_grade: dict[str, dict[str, Any]] = {}
    for grade, predictions in by_grade.items():
        count = len(predictions)
        predicted_vulnerable = sum(predictions)
        per_grade[grade] = {
            "sample_count": count,
            "predicted_vulnerable_count": predicted_vulnerable,
            "predicted_not_vulnerable_count": count - predicted_vulnerable,
            "predicted_vulnerable_rate": (
                None if count == 0 else float(predicted_vulnerable / count)
            ),
            "predicted_not_vulnerable_rate": (
                None
                if count == 0
                else float((count - predicted_vulnerable) / count)
            ),
        }

    cumulative_recall: dict[str, dict[str, Any]] = {}
    for name, grades in (
        ("A", ("A",)),
        ("A_plus_B", ("A", "B")),
        ("A_plus_B_plus_C", ("A", "B", "C")),
    ):
        count = sum(len(by_grade[grade]) for grade in grades)
        true_positives = sum(sum(by_grade[grade]) for grade in grades)
        cumulative_recall[name] = {
            "grades": list(grades),
            "sample_count": count,
            "predicted_vulnerable_count": true_positives,
            "recall": None if count == 0 else float(true_positives / count),
            "status": "not_computed" if count == 0 else "computed",
            "reason": (
                "no samples in requested audit grades" if count == 0 else None
            ),
        }

    return {
        "status": "computed",
        "audit_path": str(audit_path.resolve()),
        "population": "prediction rows with dataset_label=true",
        "decision_rule": "vulnerable iff probability_vulnerable >= 0.5",
        "audited_positive_count": int(data.labels.sum()),
        "grade_sample_counts": {
            grade: len(by_grade[grade]) for grade in AUDIT_GRADES
        },
        "recall": cumulative_recall,
        "per_grade_prediction_distribution": per_grade,
        "d_q_prediction_distribution": {
            grade: per_grade[grade] for grade in ("D", "Q")
        },
    }


def _confusion_counts(
    labels: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, int]:
    positives = labels == 1
    predicted_positives = predictions == 1
    return {
        "tp": int(np.sum(positives & predicted_positives)),
        "tn": int(np.sum(~positives & ~predicted_positives)),
        "fp": int(np.sum(~positives & predicted_positives)),
        "fn": int(np.sum(positives & ~predicted_positives)),
    }


def compute_metrics(
    data: BinaryPredictions,
    input_path: Path | None = None,
    audit_records: dict[tuple[type[Any], str | int], AuditRecord] | None = None,
    audit_path: Path | None = None,
) -> dict[str, Any]:
    labels = data.labels
    probabilities = data.scores
    log_odds = data.deltas
    predictions = (probabilities >= DECISION_THRESHOLD).astype(np.int8)
    counts = _confusion_counts(labels, predictions)
    positives = counts["tp"] + counts["fn"]
    negatives = counts["tn"] + counts["fp"]
    fpr = counts["fp"] / negatives
    fnr = counts["fn"] / positives
    low_fpr = {
        "fnr_at_fpr_le_5_percent": curve_fnr_at_fpr(
            labels,
            log_odds,
            0.05,
            score_name="log_odds_vulnerable",
        ),
        "fnr_at_fpr_le_1_percent": curve_fnr_at_fpr(
            labels,
            log_odds,
            0.01,
            score_name="log_odds_vulnerable",
        ),
    }
    if audit_records is None:
        if audit_path is not None:
            raise ValueError("audit_path was supplied without loaded audit records")
        audit_summary: dict[str, Any] = {
            "status": "not_computed",
            "reason": "--audit-jsonl was not provided",
        }
    else:
        if audit_path is None:
            raise ValueError("audit records were supplied without audit_path")
        audit_summary = compute_audit_stratification(
            data,
            audit_records,
            audit_path,
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "input": {
            "predictions_path": (
                None if input_path is None else str(input_path.resolve())
            ),
            "sample_count": data.sample_count,
            "positive_count": positives,
            "negative_count": negatives,
            "positive_prevalence": float(positives / data.sample_count),
        },
        "score_definition": {
            "decision_and_calibration_score": "probability_vulnerable",
            "ranking_score": "log_odds_vulnerable",
            "formula": "sigmoid(logp_positive - logp_negative)",
            "source": "semantic positive/negative class log-probabilities",
            "reason_for_log_odds_ranking": (
                "log odds preserve theoretical ordering when sigmoid saturates "
                "in finite precision"
            ),
        },
        "primary": {
            "average_precision": float(average_precision_score(labels, log_odds)),
            "mcc_at_0_5": float(matthews_corrcoef(labels, predictions)),
            **{f"tpr_at_fpr_le_{r}_percent": low_fpr[f"fnr_at_fpr_le_{r}_percent"]["true_positives"] / positives
               for r in (1, 5)},
        },
        "decision_at_0_5": {
            "threshold": DECISION_THRESHOLD,
            "rule": "probability_vulnerable >= 0.5",
            "confusion_matrix": counts,
            "mcc": float(matthews_corrcoef(labels, predictions)),
            "precision": float(
                precision_score(labels, predictions, zero_division=0)
            ),
            "recall": float(recall_score(labels, predictions, zero_division=0)),
            "f1": float(f1_score(labels, predictions, zero_division=0)),
            "fpr": float(fpr),
            "fnr": float(fnr),
            "balanced_accuracy": float(
                balanced_accuracy_score(labels, predictions)
            ),
            "false_alerts_per_1000_non_vulnerable": float(1000.0 * fpr),
        },
        "ranking": {
            "score": "log_odds_vulnerable",
            "average_precision": float(average_precision_score(labels, log_odds)),
            "auroc": float(roc_auc_score(labels, log_odds)),
        },
        "low_fpr_curve": low_fpr,
        "calibration": {
            "brier_score": float(brier_score_loss(labels, probabilities)),
            "ece_15_equal_frequency": equal_frequency_ece(
                labels,
                probabilities,
                ECE_BIN_COUNT,
            ),
        },
        "generation_scoring_diagnostics": generation_scoring_diagnostics(data),
        "audit_stratification": audit_summary,
        "uncertainty": {
            "status": "not_computed",
            "method_required": "cluster_bootstrap",
            "reason": (
                "cluster assignments were not provided; sample-level bootstrap "
                "is disabled because it would ignore duplicate/lineage dependence"
            ),
        },
        "implementation": {
            "python_module": "diagvul.modeling.eval.binary_metrics",
            "scikit_learn_version": sklearn.__version__,
        },
    }


def compute_selected_metrics(
    data: BinaryPredictions,
    profile: EvaluationProfile,
) -> dict[str, float]:
    return evaluate_binary_profile(
        BinaryBatch(
            labels=data.labels,
            probabilities=data.scores,
            ranking_scores=data.deltas,
        ),
        profile,
    )


def _profile_record(profile: EvaluationProfile) -> dict[str, Any]:
    return {
        "schema_version": profile.schema_version,
        "name": profile.name,
        "path": str(profile.source_path),
        "config_sha256": profile.source_sha256,
        "metric_ids": list(profile.metric_ids),
        "decision_threshold": profile.decision_threshold,
        "fpr_targets": list(profile.fpr_targets),
        "ece_bins": profile.ece_bins,
        "display": list(profile.display),
    }


def write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            temporary_path = Path(handle.name)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def paired_diagnosis(data: BinaryPredictions, metadata: dict, directory: Path) -> dict:
    """Pair a single binary evaluation with its fixed-reference diagnosis scores."""
    from diagvul.inference.config import FIXED_REFERENCE_PROFILE
    from diagvul.inference.fixed_reference import MODE

    manifest = json.loads((directory / "manifest.json").read_bytes())
    if manifest.get("status") != "complete" or manifest.get("profile") != FIXED_REFERENCE_PROFILE:
        raise ValueError("Expected one complete fixed-reference evaluation")

    def bound(name: str) -> bytes:
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["files"][name]:
            raise ValueError(f"Diagnosis checksum mismatch for {name}")
        return raw

    report = json.loads(bound("metrics.json"))
    expected = {"split": metadata["dataset"]["split"], "fingerprint": metadata["dataset"]["fingerprint"],
                "rows": data.sample_count}
    if (report.get("dataset") != expected or report["profile"]["mode"] != MODE
            or report["model"]["model_id"] != metadata["model"]["served_model_name"]
            or report["model"]["model_manifest_sha256"] != metadata["model"]["manifest_sha256"]
            or report["sample_audit"]["sha256"] != manifest["files"]["sample_scores.jsonl"]):
        raise ValueError("Diagnosis scores must use the same model, split and fixed-reference audit")

    hits = {}
    for line in bound("sample_scores.jsonl").splitlines():
        row = json.loads(line)
        key = (row["dataset_index"], row["id"])
        hit = row["diagnosis_rate"]
        if (type(key[0]) is not int or type(key[1]) is not int or key in hits
                or type(hit) is not int or hit not in (0, 1) or row["scoring_mode"] != MODE
                or row["matching"]["status"] == "ambiguous"
                or (hit and not (row["eligible_for_scoring"] and row["cwe_exact_at_1"]))):
            raise ValueError("Invalid, unresolved or duplicate diagnosis record")
        hits[key] = hit
    keys = list(zip(data.dataset_indices, data.ids, strict=True))
    positives = {key for key, label in zip(keys, data.labels, strict=True) if label}
    if not positives or hits.keys() != positives or len(hits) != report["sample_count"]:
        raise ValueError("Diagnosis records must cover all and only positive examples")
    matched = np.asarray([hits.get(key, 0) for key in keys], dtype=bool)
    result = {"diagnosis_rate": int(matched.sum()) / len(hits), "positive_count": len(hits),
              "sample_scores_sha256": report["sample_audit"]["sha256"]}
    for r in (1, 5):
        point = curve_fnr_at_fpr(data.labels, data.deltas, r / 100, score_name="log_odds_vulnerable")
        threshold = point["threshold"]
        count = 0 if threshold is None else int(np.count_nonzero(matched & (data.deltas >= threshold)))
        result[f"at_{r}_percent"] = {"threshold": threshold, "fpr": point["fpr"],
                                    "tpr": point["true_positives"] / len(hits),
                                    "diagnosis_rate": count / len(hits)}
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score semantic binary-vulnerability predictions."
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata-json", type=Path)
    parser.add_argument("--expected-sample-count", type=int, default=13706)
    parser.add_argument("--audit-jsonl", type=Path)
    parser.add_argument("--diagnosis-dir", type=Path,
                        help="Fixed-reference scores for the same model, partition and inference replicate.")
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--profile", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.expected_sample_count <= 0:
        raise ValueError("--expected-sample-count must be positive")
    predictions_sha256_before = file_sha256(args.predictions)
    data = load_predictions(
        args.predictions,
        expected_sample_count=args.expected_sample_count,
    )
    predictions_sha256_after = file_sha256(args.predictions)
    if predictions_sha256_before != predictions_sha256_after:
        raise RuntimeError("predictions file changed during validation")
    metadata_path = args.metadata_json or args.predictions.with_name(
        f"{args.predictions.name}.meta.json"
    )
    evaluation_contract = (
        None
        if args.contract is None
        else load_evaluation_contract(
            _project_config_path(args.contract, kind="evaluation contract"),
            PROJECT_ROOT,
        )
    )
    evaluation_profile = (
        None
        if args.profile is None
        else load_evaluation_profile(
            _project_config_path(args.profile, kind="evaluation profile")
        )
    )
    metadata, metadata_sha256, protocol_validation = load_and_validate_metadata(
        metadata_path,
        expected_sample_count=args.expected_sample_count,
        prediction_count=data.sample_count,
        evaluation_contract=evaluation_contract,
    )
    row_binding = validate_predictions_against_metadata(
        data,
        metadata,
        expected_sample_count=args.expected_sample_count,
        evaluation_contract=evaluation_contract,
    )
    audit_records = None if args.audit_jsonl is None else load_audit(args.audit_jsonl)
    metrics = compute_metrics(
        data,
        args.predictions,
        audit_records=audit_records,
        audit_path=args.audit_jsonl,
    )
    metrics["artifacts"] = {
        "predictions": {
            "path": str(args.predictions.resolve()),
            "sha256": predictions_sha256_after,
        },
        "metadata": {
            "path": str(metadata_path.resolve()),
            "sha256": metadata_sha256,
        },
        "evaluation_contract": {
            key: value
            for key, value in protocol_validation["evaluation_contract"].items()
            if key
            in {
                "schema_version",
                "name",
                "path",
                "config_sha256",
                "identity_sha256",
                "result_schema_version",
            }
        },
    }
    if args.audit_jsonl is not None:
        metrics["artifacts"]["audit"] = {
            "path": str(args.audit_jsonl.resolve()),
            "sha256": file_sha256(args.audit_jsonl),
        }
    if args.diagnosis_dir is not None:
        metrics["diagnosis"] = paired_diagnosis(data, metadata, args.diagnosis_dir)
    metrics["protocol_validation"] = protocol_validation
    metrics["prediction_metadata_binding"] = row_binding
    if evaluation_profile is not None:
        metrics["evaluation_profile"] = _profile_record(evaluation_profile)
        metrics["selected_metrics"] = compute_selected_metrics(
            data,
            evaluation_profile,
        )
    write_json_atomic(metrics, args.output)
    print(
        json.dumps(
            {
                "status": "ok",
                "samples": data.sample_count,
                "output": str(args.output.resolve()),
                "average_precision": metrics["primary"]["average_precision"],
                "mcc_at_0_5": metrics["primary"]["mcc_at_0_5"],
            },
            ensure_ascii=False,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
