from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import load_config, sha256_file, sha256_json
from .metrics import _structured_metrics


PAYLOAD_SCHEMA = "diagvul.gptge-inference-payload.v1"
DERIVED_SCHEMA = "diagvul.gptge-structured-derived-metrics.v1"
BINARY_FAILED_AS_INCORRECT_SCHEMA = (
    "diagvul.gptge-binary-failed-as-incorrect-metrics.v1"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_text(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )


def _role(relative: str) -> str:
    if relative.endswith("predictions.jsonl"):
        return "predictions"
    if relative.endswith("structured_score_audit.jsonl"):
        return "structured_score_audit"
    if relative.endswith("metrics.json"):
        return "metrics"
    if relative.endswith("manifest.json"):
        return "nested_manifest"
    if "/samples/" in f"/{relative}":
        return "complete_sample_io"
    if "/contract_snapshot/" in f"/{relative}":
        return "execution_contract_snapshot"
    if relative.endswith("events.jsonl"):
        return "execution_journal"
    return "supporting_artifact"


def _file_records(root: Path, *, exclude: set[str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            continue
        if path.is_symlink():
            raise ValueError(f"payload may not contain symbolic links: {path}")
        relative = path.relative_to(root).as_posix()
        if relative in exclude:
            continue
        records.append(
            {
                "path": relative,
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "role": _role(relative),
            }
        )
    return records


def seal_payload(root: Path, *, payload_id: str) -> tuple[Path, Path]:
    root = root.resolve()
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"payload root is missing or symbolic: {root}")
    manifest_path = root / "manifest.json"
    checksum_path = root / "SHA256SUMS"
    if manifest_path.exists() or checksum_path.exists():
        verify_payload(root)
        return manifest_path, checksum_path
    runs: list[dict[str, Any]] = []
    for child in sorted(root.iterdir()):
        nested_manifest = child / "manifest.json"
        if not child.is_dir() or not nested_manifest.is_file():
            continue
        raw = json.loads(nested_manifest.read_text(encoding="utf-8"))
        runs.append(
            {
                "run_id": raw.get("run_id", child.name),
                "status": raw.get("status"),
                "selected_count": raw.get("selected_count", raw.get("selection", {}).get("count")),
                "path": child.name,
                "effective_contract_sha256": raw.get("effective_contract_sha256"),
            }
        )
    records = _file_records(root, exclude={"manifest.json", "SHA256SUMS"})
    manifest = {
        "schema_version": PAYLOAD_SCHEMA,
        "payload_id": payload_id,
        "sealed_at": _utc_now(),
        "immutable_after_seal": True,
        "file_count": len(records),
        "total_bytes": sum(record["bytes"] for record in records),
        "files_sha256": sha256_json(records),
        "runs": runs,
        "files": records,
    }
    _atomic_json(manifest_path, manifest)
    checksum_rows = [
        (record["path"], record["sha256"]) for record in records
    ] + [("manifest.json", sha256_file(manifest_path))]
    checksum_rows.sort()
    _atomic_text(
        checksum_path,
        "".join(f"{digest}  {relative}\n" for relative, digest in checksum_rows),
    )
    verify_payload(root)
    return manifest_path, checksum_path


def verify_payload(root: Path) -> dict[str, Any]:
    manifest_path = root / "manifest.json"
    checksum_path = root / "SHA256SUMS"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != PAYLOAD_SCHEMA:
        raise ValueError(f"{manifest_path}: unsupported schema")
    records = manifest.get("files")
    if not isinstance(records, list):
        raise ValueError(f"{manifest_path}: files must be a list")
    expected_paths = {"manifest.json", "SHA256SUMS"}
    total = 0
    for record in records:
        if not isinstance(record, dict) or set(record) != {"path", "sha256", "bytes", "role"}:
            raise ValueError(f"{manifest_path}: invalid file record")
        path = root / record["path"]
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"{path}: missing or symbolic payload file")
        if path.stat().st_size != record["bytes"] or sha256_file(path) != record["sha256"]:
            raise ValueError(f"{path}: size or hash drift")
        expected_paths.add(record["path"])
        total += record["bytes"]
    actual_paths = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() or path.is_symlink()
    }
    if actual_paths != expected_paths:
        raise ValueError(
            f"{root}: closure mismatch missing={sorted(expected_paths-actual_paths)} "
            f"extra={sorted(actual_paths-expected_paths)}"
        )
    if manifest.get("file_count") != len(records) or manifest.get("total_bytes") != total:
        raise ValueError(f"{manifest_path}: aggregate count/bytes drift")
    checksums: dict[str, str] = {}
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        digest, separator, relative = line.partition("  ")
        if not separator or relative in checksums:
            raise ValueError(f"{checksum_path}: invalid or duplicate row")
        checksums[relative] = digest
    if set(checksums) != expected_paths - {"SHA256SUMS"}:
        raise ValueError(f"{checksum_path}: closure mismatch")
    for relative, digest in checksums.items():
        if sha256_file(root / relative) != digest:
            raise ValueError(f"{checksum_path}: digest mismatch for {relative}")
    return manifest


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _binary_hard_label_metrics(confusion: dict[str, int]) -> dict[str, Any]:
    tp = confusion["tp"]
    tn = confusion["tn"]
    fp = confusion["fp"]
    fn = confusion["fn"]
    count = tp + tn + fp + fn
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    specificity = _ratio(tn, tn + fp)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "confusion": confusion,
        "accuracy": _ratio(tp + tn, count),
        "precision": precision,
        "recall": recall,
        "f1": _ratio(2 * precision * recall, precision + recall),
        "mcc": _ratio((tp * tn) - (fp * fn), denominator),
        "balanced_accuracy": (recall + specificity) / 2,
        "specificity": specificity,
        "fpr": _ratio(fp, fp + tn),
        "fnr": _ratio(fn, fn + tp),
        "predicted_positive_rate": _ratio(tp + fp, count),
    }


def project_binary_failures_as_incorrect(
    *,
    project_root: Path,
    run_dir: Path,
    authorization_note: str,
) -> Path:
    """Create an explicit all-row evaluation without fabricating failed labels."""

    if not authorization_note.strip():
        raise ValueError("authorization_note must be non-empty")
    run_dir = run_dir.resolve()
    manifest_path = run_dir / "manifest.json"
    metrics_path = run_dir / "metrics.json"
    source_metrics_path = run_dir / "metrics.unprojected.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "diagvul.gptge-inference-manifest.v1":
        raise ValueError(f"{manifest_path}: unsupported schema")
    if manifest.get("status") != "complete" or manifest.get("metrics_path") != "metrics.json":
        raise ValueError(f"{manifest_path}: binary run must be complete with metrics.json")
    if source_metrics_path.exists():
        raise FileExistsError(source_metrics_path)
    if (
        source_metrics.get("schema_version") != "diagvul.gptge-binary-metrics.v1"
        or source_metrics.get("task") != "binary_semantic"
        or source_metrics.get("run_id") != manifest.get("run_id")
        or source_metrics.get("metrics") is not None
    ):
        raise ValueError(f"{metrics_path}: expected an unprojected binary metrics artifact")
    expected_count = int(manifest["completed_count"])
    if source_metrics.get("sample_count") != expected_count:
        raise ValueError(f"{metrics_path}: sample count does not match run manifest")

    samples = []
    for path in sorted((run_dir / "samples").glob("*.json")):
        sample = json.loads(path.read_text(encoding="utf-8"))
        if sample.get("status") not in {"ok", "invalid_prediction"}:
            raise ValueError(f"{path}: sample is not a terminal model outcome")
        samples.append((path, sample))
    samples.sort(key=lambda item: item[1]["selection_position"])
    if [item[1]["selection_position"] for item in samples] != list(range(expected_count)):
        raise ValueError(f"{run_dir}: sample positions are incomplete")

    confusion = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    failure_rows: list[dict[str, Any]] = []
    model_id: str | None = None
    for path, sample in samples:
        record = sample.get("prediction_record")
        if not isinstance(record, dict):
            raise ValueError(f"{path}: prediction_record must be an object")
        if (
            record.get("run_id") != manifest["run_id"]
            or record.get("selection_position") != sample["selection_position"]
            or record.get("dataset_index") != sample["dataset_index"]
            or record.get("id") != sample["id"]
            or record.get("status") != sample["status"]
        ):
            raise ValueError(f"{path}: prediction identity differs from sample artifact")
        current_model = record.get("model_id")
        if not isinstance(current_model, str) or not current_model:
            raise ValueError(f"{path}: model_id must be a non-empty string")
        if model_id is None:
            model_id = current_model
        elif current_model != model_id:
            raise ValueError(f"{path}: model_id differs within the run")
        gold = record.get("dataset_label")
        if type(gold) is not bool:
            raise ValueError(f"{path}: dataset_label must be boolean")
        if sample["status"] == "ok":
            prediction = record.get("prediction")
            if prediction not in {"VUL", "NOVUL"}:
                raise ValueError(f"{path}: completed prediction is not VUL or NOVUL")
            evaluated = prediction == "VUL"
        else:
            if record.get("prediction") is not None:
                raise ValueError(f"{path}: invalid output unexpectedly has a model label")
            evaluated = not gold
            failure_rows.append(
                {
                    "selection_position": sample["selection_position"],
                    "dataset_index": sample["dataset_index"],
                    "id": sample["id"],
                    "source_id": sample["source_id"],
                    "gold_label": int(gold),
                    "model_hard_label": None,
                    "evaluated_hard_label": int(evaluated),
                    "failure_policy_applied": True,
                    "raw_prediction": record.get("raw_prediction"),
                    "validation_errors": record.get("validation_errors"),
                    "source_sample": path.relative_to(run_dir).as_posix(),
                    "source_sample_sha256": sha256_file(path),
                }
            )
        if gold and evaluated:
            confusion["tp"] += 1
        elif not gold and not evaluated:
            confusion["tn"] += 1
        elif not gold and evaluated:
            confusion["fp"] += 1
        else:
            confusion["fn"] += 1

    if not failure_rows or len(failure_rows) != source_metrics.get("invalid_prediction_count"):
        raise ValueError(
            f"{run_dir}: failed-row count does not match unprojected metrics"
        )
    generated_at = _utc_now()
    projected = {
        "schema_version": BINARY_FAILED_AS_INCORRECT_SCHEMA,
        "generated_at": generated_at,
        "run_id": manifest["run_id"],
        "task": "binary_semantic",
        "model_id": model_id,
        "sample_count": expected_count,
        "completed_prediction_count": expected_count - len(failure_rows),
        "invalid_prediction_count": len(failure_rows),
        "evaluation_row_count": expected_count,
        "evaluation_policy": "failed_as_incorrect",
        "failed_rows_receive_model_prediction": False,
        "probability_complete": False,
        "continuous_metrics_unavailable_reason": (
            "the provider did not expose comparable per-row vulnerability probabilities"
        ),
        "source_metrics": {
            "path": source_metrics_path.name,
            "canonical_sha256": sha256_json(source_metrics),
        },
        "failure_rows": failure_rows,
        "metrics": _binary_hard_label_metrics(confusion),
    }
    _atomic_json(source_metrics_path, source_metrics)
    _atomic_json(metrics_path, projected)
    implementation_path = Path(__file__).resolve()
    manifest["metrics_sha256"] = sha256_json(projected)
    manifest["metrics_projection"] = {
        "schema_version": "diagvul.gptge-binary-evaluation-projection.v1",
        "generated_at": generated_at,
        "policy": "failed_as_incorrect",
        "authorization_note": authorization_note,
        "failed_rows_receive_model_prediction": False,
        "invalid_prediction_count": len(failure_rows),
        "source_metrics_path": source_metrics_path.name,
        "source_metrics_sha256": sha256_file(source_metrics_path),
        "implementation_path": "diagvul/inference/finalize.py",
        "implementation_sha256": sha256_file(implementation_path),
    }
    _atomic_json(manifest_path, manifest)
    return metrics_path


def derive_structured_metrics(
    *,
    project_root: Path,
    config_path: Path,
    run_dir: Path,
    derived_id: str,
) -> Path:
    config = load_config(config_path, project_root=project_root)
    if config.task != "structured_vulnerability":
        raise ValueError("derive-structured requires a structured config")
    run_manifest_path = run_dir / "manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    if run_manifest.get("status") != "complete":
        raise ValueError(f"{run_manifest_path}: run must be complete")
    output_dir = run_dir.parent / "derived" / derived_id
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True)
    samples = []
    for path in sorted((run_dir / "samples").glob("*.json")):
        sample = json.loads(path.read_text(encoding="utf-8"))
        if sample.get("status") not in {"ok", "invalid_prediction"}:
            raise ValueError(f"{path}: incomplete sample")
        samples.append(sample)
    samples.sort(key=lambda row: row["selection_position"])
    expected = int(run_manifest["completed_count"])
    if [row["selection_position"] for row in samples] != list(range(expected)):
        raise ValueError(f"{run_dir}: sample positions are incomplete")
    metrics = _structured_metrics(
        config,
        samples,
        smoke=False,
        run_dir=output_dir,
    )
    _atomic_json(output_dir / "structured_metrics.json", metrics)
    manifest = {
        "schema_version": DERIVED_SCHEMA,
        "derived_id": derived_id,
        "generated_at": _utc_now(),
        "no_inference": True,
        "source_run": {
            "run_id": run_manifest["run_id"],
            "manifest_path": run_manifest_path.relative_to(run_dir.parent).as_posix(),
            "manifest_sha256": sha256_file(run_manifest_path),
            "predictions_sha256": sha256_file(run_dir / "predictions.jsonl"),
        },
        "scoring_implementation": {
            "path": "diagvul/inference/metrics.py",
            "sha256": sha256_file(Path(__file__).with_name("metrics.py")),
            "evaluation_profile": config.raw["evaluation"]["profile"],
        },
        "files": [
            {
                "path": "structured_metrics.json",
                "sha256": sha256_file(output_dir / "structured_metrics.json"),
                "bytes": (output_dir / "structured_metrics.json").stat().st_size,
            },
            {
                "path": "structured_score_audit.jsonl",
                "sha256": sha256_file(output_dir / "structured_score_audit.jsonl"),
                "bytes": (output_dir / "structured_score_audit.jsonl").stat().st_size,
            },
        ],
    }
    _atomic_json(output_dir / "manifest.json", manifest)
    return output_dir


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Finalize and seal GPTGE inference artifacts")
    parser.add_argument("--project-root", type=Path, default=Path.cwd(), help="Workspace for relative input and output paths (default: current directory)")
    subparsers = parser.add_subparsers(dest="command", required=True)
    derive = subparsers.add_parser("derive-structured")
    derive.add_argument("--config", type=Path, required=True)
    derive.add_argument("--run-dir", type=Path, required=True)
    derive.add_argument("--derived-id", required=True)
    project_binary = subparsers.add_parser("project-binary-failures")
    project_binary.add_argument("--run-dir", type=Path, required=True)
    project_binary.add_argument("--authorization-note", required=True)
    seal = subparsers.add_parser("seal")
    seal.add_argument("--payload-root", type=Path, required=True)
    seal.add_argument("--payload-id", required=True)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--payload-root", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    project_root = args.project_root.resolve()
    if args.command == "derive-structured":
        config_path = args.config if args.config.is_absolute() else project_root / args.config
        run_dir = args.run_dir if args.run_dir.is_absolute() else project_root / args.run_dir
        output = derive_structured_metrics(
            project_root=project_root,
            config_path=config_path,
            run_dir=run_dir,
            derived_id=args.derived_id,
        )
        print(output)
    elif args.command == "project-binary-failures":
        run_dir = args.run_dir if args.run_dir.is_absolute() else project_root / args.run_dir
        output = project_binary_failures_as_incorrect(
            project_root=project_root,
            run_dir=run_dir,
            authorization_note=args.authorization_note,
        )
        print(output)
    elif args.command == "seal":
        root = args.payload_root if args.payload_root.is_absolute() else project_root / args.payload_root
        manifest, checksums = seal_payload(root, payload_id=args.payload_id)
        print(manifest)
        print(checksums)
    else:
        root = args.payload_root if args.payload_root.is_absolute() else project_root / args.payload_root
        manifest = verify_payload(root)
        print(
            json.dumps(
                {
                    "payload_id": manifest["payload_id"],
                    "file_count": manifest["file_count"],
                    "total_bytes": manifest["total_bytes"],
                    "status": "verified",
                },
                ensure_ascii=False,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
